"""분석 함수: 분석 노트북(notebooks/01~10)이 부르는 계산을 모두 모았습니다.

노트북은 이 파일의 함수를 불러 계산하고, 결과를 표와 그림으로 보여 줍니다. 목차 (절 번호)
   1 달력                          2 날씨 표와 이상기상 판정          3 카드 매출 배열과 빈 날 처리
   4 여러 검정의 p값 보정(BH)       5 그림 도구                        6 날마다 이상기상 표시와 이어진 기간
   7 분석 칸, 흡수 회귀, 주 단위 클러스터 표준오차                     8 날 설명 변수와 분석 칸 표
   9 기준 기온                      10 평상시 날과 분할표              11 이상기상 도중 매출이 평소와 달랐던 조합
  13 상권 추정 (13-2 팀 모형으로 내는 효과)                            14 상권 정의 목록과 웹페이지 내보내기
  15 경기 자료 (달력, 날씨와 이상기상, 분석 칸)

용어
- 칸: 분석 단위가 되는 조합입니다 (예: 지역 × 업종, 지역 × 업종 × 연령대). 칸마다 184일(2025-07-01~12-31)의 매출이 있습니다.
- 이상기상: 폭염일, 강수일, 강한 비, 고습도일, 한파일. 정의는 settings.md의 weather.episode.events에 있습니다.
- 평상시 날: 이상기상도 공휴일도 아닌 날
- 모형: 효과와 예측은 팀 모델링(code/modeling.py)에서 옵니다. 효과는 업종별 HGAM 하나이고(04 노트북이 저장, 상권 추정은 13-2절),
  기준·다중선형회귀·XGBoost·LightGBM은 성능 비교표에만 있습니다.
  이 파일에 있는 회귀는 03 노트북 1절이 쓰는 탐색용 회귀(7절)뿐입니다.
- 모든 결과는 탐색적입니다. 같은 자료로 여러 조합을 살펴본 결과이므로 검증된 결론으로 쓰지 않습니다.
- 정의값은 settings.md에서 읽습니다(get). 이 파일에는 정의값이 없습니다.
"""
from __future__ import annotations

import io
import json
import platform
import time
import warnings
import zipfile

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import modeling
from common import excluded_industries, get, model_events, paths, processed, sensitivity
from preprocess import read_boundary

warnings.filterwarnings("ignore", message=".*GDAL data files.*")
import geopandas as gpd  # noqa: E402


# ==============================================================================================================
# 1. 달력
#   settings.md의 calendar 항목(공휴일, 추석, 월말, 주 시작 요일)으로 184일의 날짜별 표를 만든다.
# ==============================================================================================================
def calendar_build(cfg: dict) -> pd.DataFrame:
    """
    분석 기간(184일)의 날짜별 달력 표를 만듦
    입력: cfg 설정(settings.md: period, calendar)
    출력: 표 (날 184행, 2025-07-01~12-31) — date, day_idx(0부터), dow(0 = 월요일), month, is_holiday, is_chuseok_break,
       chuseok_day(추석 당일 전후 번호, 아니면 0), is_month_end, is_weekend, is_offday(주말 또는 공휴일), week(월요일 시작 주 번호, 0부터)
    알고리즘
    1. period.start~end를 하루 간격으로 늘어놓고 day_idx·dow·month를 붙임
    2. calendar.holidays·chuseok_break·chuseok_core로 공휴일·추석 연휴·추석 당일 전후 번호를 표시함
    3. 일이 month_end_from_day 이상이면 월말, 토·일이면 주말, 주말 또는 공휴일이면 쉬는 날로 둠
    4. 첫날이 든 주의 월요일부터 7일씩 세어 주 번호를 매김 (calendar.week_start = monday 확인)
    """
    days = pd.date_range(get(cfg, "period.start"), get(cfg, "period.end"), freq="D")
    cal = pd.DataFrame({"date": days})
    cal["day_idx"] = range(len(cal))
    cal["dow"] = cal["date"].dt.dayofweek                      # 0 = 월요일
    cal["month"] = cal["date"].dt.month
    hol = {pd.Timestamp(k): v for k, v in get(cfg, "calendar.holidays").items()}
    cal["is_holiday"] = cal["date"].isin(hol)
    lo, hi = [pd.Timestamp(x) for x in get(cfg, "calendar.chuseok_break")]
    cal["is_chuseok_break"] = cal["date"].between(lo, hi)
    core = {pd.Timestamp(k): v for k, v in get(cfg, "calendar.chuseok_core").items()}
    cal["chuseok_day"] = cal["date"].map(core).fillna(0).astype(int)
    cal["is_month_end"] = cal["date"].dt.day >= get(cfg, "calendar.month_end_from_day")
    cal["is_weekend"] = cal["dow"] >= 5
    cal["is_offday"] = cal["is_weekend"] | cal["is_holiday"]
    # 주 번호 (교차검증에서 한 주씩 빼는 단위, 주 고정효과). calendar.week_start = monday: 월요일에 시작하는 주, 0부터
    ws = get(cfg, "calendar.week_start")
    first = cal["date"].iloc[0] - pd.Timedelta(days=int(cal["dow"].iloc[0]))   # 첫날이 든 주의 월요일
    cal["week"] = ((cal["date"] - first).dt.days // 7).astype(int)
    assert ws == "monday"
    return cal


# ==============================================================================================================
# 2. 날씨 표와 이상기상 판정
#   기상: 관측소 시간자료·일자료를 설정대로 만들고, 6시간 구간/일 단위 변수와 이벤트 판정을 만든다.
#
#   입력은 기상관측 통합자료(dataset/02)의 전처리 결과(wx_hourly, wx_daily, wx_normal)뿐이다.
#   값(관측소, 보완 규칙, 임계값, 시간 구간)은 모두 settings.md에서 읽는다.
#   체감온도: 기상청 여름철 체감온도 식(기상청 기상자료개방포털 체감온도 페이지)과
#             Stull 습구온도 식(Stull, Practical Meteorology v1.02b, 식 4.19)을 쓴다.
# ==============================================================================================================
HOURLY_VARS = ["temp", "rain", "hum"]


# ----------------------------------------------------------------------------- 체감온도
def wet_bulb_stull(ta, rh):
    """
    Stull 식으로 습구온도를 냄
    입력: ta 기온(℃, 배열 또는 수) / rh 상대습도(%, 같은 모양)
    출력: 습구온도 배열(℃, 입력과 같은 모양)
    알고리즘
    1. ta·rh를 실수 배열로 바꿈
    2. Stull 식(Practical Meteorology 식 4.19)을 그대로 계산함 (arctan은 라디안)
    """
    ta = np.asarray(ta, float)
    rh = np.asarray(rh, float)
    return (ta * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(ta + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def apparent_temp_kma_summer(ta, rh):
    """
    기상청 여름철 체감온도를 냄
    입력: ta 기온(℃) / rh 상대습도(%) — 배열 또는 수
    출력: 체감온도 배열(℃, 입력과 같은 모양)
    알고리즘
    1. wet_bulb_stull로 습구온도 tw를 구함
    2. 기상청 식 −0.2442 + 0.55399·tw + 0.45535·ta − 0.0022·tw² + 0.00278·tw·ta + 3.0을 계산함
    """
    tw = wet_bulb_stull(ta, rh)
    ta = np.asarray(ta, float)
    return -0.2442 + 0.55399 * tw + 0.45535 * ta - 0.0022 * tw ** 2 + 0.00278 * tw * ta + 3.0


# ----------------------------------------------------------------------------- 시간자료
def _hour_grid(cfg) -> pd.DatetimeIndex:
    """
    분석 기간의 모든 시각(1시간 간격)을 냄
    입력: cfg 설정(settings.md: period)
    출력: DatetimeIndex (184일 × 24시각 = 4,416개)
    알고리즘
    1. period.start 0시부터 period.end 23시까지 1시간 간격으로 늘어놓음
    """
    start = pd.Timestamp(get(cfg, "period.start"))
    end = pd.Timestamp(get(cfg, "period.end")) + pd.Timedelta(hours=23)
    return pd.date_range(start, end, freq="h")


def hourly(cfg: dict) -> pd.DataFrame:
    """
    지역마다 주 관측소 시간자료를 분석 기간 시각 격자에 맞추고 빈 시각을 보완 관측소로 채움
    입력: cfg 설정(settings.md: weather.stations, weather.continuous.apparent_temp)
    출력: 표 (지역 × 시각, 2지역 × 4,416시각) — region, datetime, stn_id, temp(℃), rain(mm), hum(%), filled_from(보완 관측소, 아니면 빈 값),
       has_row(그 시각에 자료 행이 있는지, 값이 비어도 행이 있으면 참), app(체감온도 ℃, apply_months 밖은 빈 값)
    알고리즘
    1. 전처리 wx_hourly를 읽고 지역마다 주 관측소 행을 시각 격자에 맞춤 (주 관측소가 없으면 오류)
    2. 보완 관측소가 있으면 기온이 빈 시각의 temp·rain·hum을 보완 관측소 값으로 채우고 filled_from에 적음
    3. has_row = 주 관측소 또는 보완 관측소 행이 있는 시각 (weather.missing.no_row_bucket 판단용)
    4. 지역 표를 이어 붙이고 apply_months 달에만 기상청 여름철 체감온도를 붙임
    """
    grid = _hour_grid(cfg)
    wx = processed("wx_hourly")
    have = set(wx["stn_id"])
    out = []
    for region, st in get(cfg, "weather.stations").items():
        primary = st["primary"]
        if primary not in have:
            raise ValueError(f"{region} 관측소 {primary}의 시간자료가 기상관측 통합자료(dataset/02)에 없다")
        h = wx[wx["stn_id"].eq(primary)].set_index("datetime")[HOURLY_VARS].reindex(grid)
        h["filled_from"] = np.nan
        h["has_row"] = grid.isin(wx.loc[wx["stn_id"].eq(primary), "datetime"])
        fill = st["hourly_fill_from"]
        if fill:
            f = wx[wx["stn_id"].eq(fill)].set_index("datetime")[HOURLY_VARS].reindex(grid)
            miss = h["temp"].isna()
            h.loc[miss, HOURLY_VARS] = f.loc[miss, HOURLY_VARS].values
            h.loc[miss, "filled_from"] = fill
            # 주 관측소 행이 없는 시각은 보완 관측소 행으로 채우므로, 보완 관측소 행이 있으면 행이 있다
            h["has_row"] |= grid.isin(wx.loc[wx["stn_id"].eq(fill), "datetime"])
        h["region"] = region
        h["stn_id"] = primary
        out.append(h.rename_axis("datetime").reset_index())
    hr = pd.concat(out, ignore_index=True)
    months = set(get(cfg, "weather.continuous.apparent_temp.apply_months"))
    app = apparent_temp_kma_summer(hr["temp"], hr["hum"])
    hr["app"] = np.where(hr["datetime"].dt.month.isin(months), app, np.nan)
    return hr


def slot_table(cfg: dict, hr: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """
    시간자료를 지역 × 날 × 6시간 구간으로 모음
    입력: cfg 설정(settings.md: time_unit, weather.episode.events.heat) / hr 시간자료(hourly 결과, 지역 × 시각) / cal 달력(calendar_build, 184일)
    출력: 표 (지역 × 날 × 구간, 2 × 184 × 4행) — region, day_idx, slot_idx, slot(구간 이름), tmax_slot·tmin_slot(℃), rain_sum_slot·rain_max1h_slot(mm),
       hum_mean_slot(%), apparent_temp_max_slot(℃), wx_row(구간 안에 자료 행이 있는지), hours_ge33(폭염 기준 이상 시각 수)
    알고리즘
    1. 시각을 slot_hour_bins로 구간 번호에 넣고 달력의 day_idx를 붙임
    2. 지역 × 날 × 구간마다 최고·최저 기온, 강수 합·최댓값, 습도 평균, 체감온도 최고, 행 유무를 모음
    3. 기온이 폭염 기준(heat.value) 이상인 시각 수를 셈
    4. 구간 번호에 slots 이름을 붙임
    """
    slots = get(cfg, "time_unit.slots")
    bins = get(cfg, "time_unit.slot_hour_bins")
    h = hr.copy()
    h["date"] = h["datetime"].dt.normalize()
    h["slot_idx"] = pd.cut(h["datetime"].dt.hour, bins=bins, labels=False)
    h = h.merge(cal[["date", "day_idx"]], on="date", how="inner")
    heat_ref = get(cfg, "weather.episode.events.heat.value")
    g = h.groupby(["region", "day_idx", "slot_idx"])
    t = g.agg(tmax_slot=("temp", "max"), tmin_slot=("temp", "min"), rain_sum_slot=("rain", "sum"),
              rain_max1h_slot=("rain", "max"),     # 구간 안 시간 강수의 최댓값 (강한 비, 6시간 구간 민감도)
              hum_mean_slot=("hum", "mean"), apparent_temp_max_slot=("app", "max"), wx_row=("has_row", "any")).reset_index()
    t["hours_ge33"] = g["temp"].apply(lambda s: int((s >= heat_ref).sum())).values
    t["slot"] = t["slot_idx"].map(dict(enumerate(slots)))
    return t


def daily_record(cfg: dict, cal: pd.DataFrame, hr: pd.DataFrame) -> pd.DataFrame:
    """
    지역마다 일자료로 일최고·최저기온과 일강수량을 만들고 평년 편차를 붙임
    입력: cfg 설정(settings.md: weather.stations, weather.normal.station) / cal 달력(184일) / hr 시간자료(hourly 결과, 지역 × 시각)
    출력: 표 (지역 × 날, 2 × 184행) — region, date, day_idx, tmax_day·tmin_day(℃), rain_day(mm), tmax_anom_day(일최고기온 − 평년값, ℃)
    알고리즘
    1. 전처리 wx_daily를 분석 기간으로 자름
    2. 주 관측소가 일자료에 없으면 시간자료의 최고·최저·합으로 만듦
    3. 있으면 관측 시간이 24시간 미만인 날은 세 값을, 일강수 0인데 1시간 최대가 있는 날은 강수만 보완 관측소 값으로 바꾸고 남은 빈 값도 보완 관측소로 채움
    4. 지역 표를 이어 붙이고 day_idx를 붙임
    5. 평년 관측소의 날짜별 평년 최고기온(wx_normal)을 붙여 편차를 계산함
    """
    wd = processed("wx_daily")
    wd = wd[wd["date"].between(cal["date"].min(), cal["date"].max())]
    out = []
    for region, st in get(cfg, "weather.stations").items():
        primary = st["primary"]
        # 통합자료 일자료에 없는 관측소면 시간자료에서 만든다
        from_hourly = primary not in set(wd["stn_id"])
        if from_hourly:
            h = hr[hr["region"].eq(region)].copy()
            h["date"] = h["datetime"].dt.normalize()
            d = h.groupby("date").agg(tmax=("temp", "max"), tmin=("temp", "min"), rain=("rain", "sum")).reset_index()
        else:
            d = wd[wd["stn_id"].eq(primary)].set_index("date")[["tmax", "tmin", "rain", "rain_1h_max", "obs_hours"]]
            d = d.reindex(cal["date"])
            fill = st["fill_from"]
            if fill:
                f = wd[wd["stn_id"].eq(fill)].set_index("date")[["tmax", "tmin", "rain"]].reindex(cal["date"])
                bad_all = d["obs_hours"].lt(24)                                    # 규칙 1
                bad_rain = d["rain"].eq(0) & d["rain_1h_max"].gt(0)                 # 규칙 2
                for c in ["tmax", "tmin", "rain"]:
                    d.loc[bad_all, c] = f.loc[bad_all, c]
                d.loc[bad_rain & ~bad_all, "rain"] = f.loc[bad_rain & ~bad_all, "rain"]
                for c in ["tmax", "tmin", "rain"]:
                    d[c] = d[c].fillna(f[c])
            d = d[["tmax", "tmin", "rain"]].rename_axis("date").reset_index()
        d = d.rename(columns={"tmax": "tmax_day", "tmin": "tmin_day", "rain": "rain_day"})
        d["region"] = region
        out.append(d)
    dd = pd.concat(out, ignore_index=True).merge(cal[["date", "day_idx"]], on="date")
    # 평년 편차 = 이 설정의 일최고기온 − 지역 평년값 (평년값: 전처리 wx_normal, 관측소는 weather.normal.station)
    wn = processed("wx_normal")
    dd["stn_id"] = dd["region"].map(get(cfg, "weather.normal.station"))
    dd["month"], dd["day"] = dd["date"].dt.month, dd["date"].dt.day
    dd = dd.merge(wn[["stn_id", "month", "day", "tmax_normal"]], on=["stn_id", "month", "day"], how="left")
    dd["tmax_anom_day"] = dd["tmax_day"] - dd["tmax_normal"]
    return dd.drop(columns=["stn_id", "month", "day", "tmax_normal"])


def day_from_hourly(hr: pd.DataFrame, cal: pd.DataFrame, heat_ref: float, cfg: dict | None = None) -> pd.DataFrame:
    """
    시간자료로 지역 × 날의 일 변수를 만듦
    입력: hr 시간자료(hourly 결과, 지역 × 시각) / cal 달력(184일) / heat_ref 폭염 기준 기온(℃) / cfg 설정(주면 강수·습도·열대야 열도 만듦)
    출력: 표 (지역 × 날) — region, day_idx, tmax_day_hourly(℃), apparent_temp_max_day(℃), hours_ge33_day(시간 수).
       cfg를 주면 rain_sum_day(0~23시 합 mm, 시각이 모두 비면 빈 값), rain_max1h_day(mm), hum_mean_day(%), tmin_night_18_09(열대야 창 최저기온 ℃)도 붙음
    알고리즘
    1. 시각에 day_idx를 붙이고 지역 × 날마다 최고기온·최고 체감온도를 냄
    2. 기온이 heat_ref 이상인 시각 수를 셈
    3. cfg가 없으면 여기서 돌려줌
    4. 시간 강수 최댓값, 습도 평균, 강수 합(시각이 모두 비면 빈 값)을 더함
    5. 열대야 창(전날 start시~23시 + 당일 0시~end시)의 최저기온을 창이 끝나는 날에 붙이고, 기온이 있는 시각이 night_min_hours보다 적으면 빈 값으로 둠
    """
    h = hr.copy()
    h["date"] = h["datetime"].dt.normalize()
    h = h.merge(cal[["date", "day_idx"]], on="date")
    g = h.groupby(["region", "day_idx"])
    t = g.agg(tmax_day_hourly=("temp", "max"), apparent_temp_max_day=("app", "max")).reset_index()
    t["hours_ge33_day"] = g["temp"].apply(lambda s: int((s >= heat_ref).sum())).values
    if cfg is None:
        return t
    v = g.agg(rain_max1h_day=("rain", "max"), hum_mean_day=("hum", "mean")).reset_index()
    v["rain_sum_day"] = g["rain"].sum(min_count=1).values
    t = t.merge(v, on=["region", "day_idx"])
    # 열대야 창: 전날 start시~23시 + 당일 0시~end시. 기온이 있는 시각이 night_min_hours보다 적으면 빈 값
    start, end = get(cfg, "weather.derived.night_window_hours")
    hh = hr["datetime"].dt.hour
    n = hr.assign(night_date=np.where(hh >= start, hr["datetime"].dt.normalize() + pd.Timedelta(days=1),
                                      np.where(hh <= end, hr["datetime"].dt.normalize(), pd.NaT)))
    n = n[n["night_date"].notna()].astype({"night_date": "datetime64[ns]"})
    nt = n.groupby(["region", "night_date"])["temp"].agg(tmin_night_18_09="min", night_hours="count").reset_index()
    nt.loc[nt["night_hours"] < get(cfg, "weather.derived.night_min_hours"), "tmin_night_18_09"] = np.nan
    nt = nt.merge(cal[["date", "day_idx"]], left_on="night_date", right_on="date")[["region", "day_idx", "tmin_night_18_09"]]
    return t.merge(nt, on=["region", "day_idx"], how="left")


def sunshine_day(cfg: dict, cal: pd.DataFrame) -> pd.DataFrame:
    """
    지역 × 날의 일조시간을 냄
    입력: cfg 설정(settings.md: weather.derived.sunshine_station, ASOS 관측소. AWS에는 일조가 없음) / cal 달력(184일)
    출력: 표 (지역 × 날, 2 × 184행) — region, day_idx, sunshine_day(시간, 자료가 없으면 빈 값)
    알고리즘
    1. 전처리 wx_daily에서 지역마다 일조 관측소의 sunshine을 달력 날짜에 맞춤
    2. 지역 표를 이어 붙임
    """
    wd = processed("wx_daily")
    out = []
    for region, stn in get(cfg, "weather.derived.sunshine_station").items():
        d = wd[wd["stn_id"].eq(stn)].set_index("date")["sunshine"].reindex(cal["date"])
        out.append(pd.DataFrame({"region": region, "day_idx": cal["day_idx"].values, "sunshine_day": d.values}))
    return pd.concat(out, ignore_index=True)


def _min_run(day_idx: np.ndarray, on: np.ndarray, k: int) -> np.ndarray:
    """
    참이 k일 이상 이어진 날만 참으로 남김
    입력: day_idx 날 번호 배열(한 지역, day_idx 순) / on 참·거짓 배열(같은 길이) / k 최소 연속 일수
    출력: 참·거짓 배열 (on과 같은 길이)
    알고리즘
    1. 앞에서부터 참이 이어진 구간을 찾음 (day_idx가 1씩 늘지 않으면 끊긴 것으로 봄)
    2. 구간 길이가 k 이상이면 그 구간을 참으로 표시함
    """
    out = np.zeros(len(on), dtype=bool)
    i = 0
    while i < len(on):
        if not on[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(on) and on[j + 1] and day_idx[j + 1] == day_idx[j] + 1:
            j += 1
        if j - i + 1 >= k:
            out[i:j + 1] = True
        i = j + 1
    return out


def _cmp(x: pd.Series, op: str, v: float) -> pd.Series:
    """
    열을 비교 연산자로 기준값과 견줌
    입력: x 값 열(Series, 기상 변수 단위) / op 연산자("<=", ">=", "<", ">") / v 기준값(x와 같은 단위)
    출력: 참·거짓 Series (x와 같은 행, 빈 값은 거짓)
    알고리즘
    1. op에 맞는 비교를 하고 빈 값을 거짓으로 채움
    """
    r = {"<=": x <= v, ">=": x >= v, "<": x < v, ">": x > v}[op]
    return r.fillna(False).astype(bool)


class Weather:
    """설정 하나에 대한 기상 표 묶음."""

    def __init__(self, cfg: dict, cal: pd.DataFrame):
        """
        설정 하나로 시간·구간·일 단위 기상 표를 만들어 둠
        입력: cfg 설정(settings.md) / cal 달력(calendar_build, 184일)
        출력: 없음(속성 hr 시간자료(지역 × 시각), slot 구간 표(지역 × 날 × 구간), day 일 표(지역 × 날), regions, n_slot을 채움)
        알고리즘
        1. hourly로 시간자료를, slot_table로 6시간 구간 표를 만듦
        2. daily_record에 day_from_hourly(cfg 포함)와 sunshine_day를 지역 × 날로 붙여 일 표를 만듦
        3. 지역 목록과 구간 수를 적어 둠
        """
        self.cfg, self.cal = cfg, cal
        self.hr = hourly(cfg)
        self.slot = slot_table(cfg, self.hr, cal)
        heat_ref = get(cfg, "weather.episode.events.heat.value")
        self.day = (daily_record(cfg, cal, self.hr)
                    .merge(day_from_hourly(self.hr, cal, heat_ref, cfg), on=["region", "day_idx"], how="left")
                    .merge(sunshine_day(cfg, cal), on=["region", "day_idx"], how="left"))
        self.regions = list(get(cfg, "weather.stations"))
        self.n_slot = len(get(cfg, "time_unit.slots"))

    def grid(self, unit: str) -> pd.DataFrame:
        """
        단위(날 또는 6시간 구간)의 모든 기상 변수 표에 주 기온 열을 붙임
        입력: unit 단위("day" 또는 "slot6h")
        출력: 표 (지역 × 날, slot6h면 지역 × 날 × 구간) — _grid의 열 + temp_main(weather.continuous.temperature_main 열, 일최고기온 ℃)
        알고리즘
        1. _grid로 단위 표를 만듦 (slot6h면 일 변수를 구간마다 복제)
        2. temperature_main이 가리키는 열을 temp_main으로 복사함
        """
        g = self._grid(unit)
        g["temp_main"] = g[get(self.cfg, "weather.continuous.temperature_main")]
        return g

    def _grid(self, unit: str) -> pd.DataFrame:
        """
        단위에 맞춰 구간 변수와 일 변수를 한 표로 합침
        입력: unit 단위("day" 또는 "slot6h")
        출력: 표 (slot6h면 지역 × 날 × 구간, 아니면 지역 × 날) — 구간 변수(tmax_slot 등, ℃·mm·%)와 일 변수(tmax_day 등)
        알고리즘
        1. slot6h면 구간 표에 일 표를 그대로 붙임 (일 변수를 구간마다 복제)
        2. 일 단위면 구간 변수를 하루 안에서 모음 (기온 최고·최저, 강수·습도·체감온도는 구간 최댓값, hours_ge33 합, wx_row는 하나라도 있으면 참)
        3. 모은 값을 일 표에 붙임
        """
        if unit == "slot6h":
            return self.slot.merge(self.day, on=["region", "day_idx"], how="left")
        # 일 단위: 구간 변수는 하루 안의 최댓값/최솟값/합/평균으로 모은다
        # wx_row: 그날 시간자료 행이 하나라도 있으면 True (일 단위 기상 행 판단)
        s = self.slot.groupby(["region", "day_idx"]).agg(
            tmax_slot=("tmax_slot", "max"), tmin_slot=("tmin_slot", "min"), rain_sum_slot=("rain_sum_slot", "max"),
            rain_max1h_slot=("rain_max1h_slot", "max"),
            hum_mean_slot=("hum_mean_slot", "max"), apparent_temp_max_slot=("apparent_temp_max_slot", "max"),
            hours_ge33=("hours_ge33", "sum"), wx_row=("wx_row", "any")).reset_index()
        return self.day.merge(s, on=["region", "day_idx"], how="left")

    def flags(self, unit: str, events: dict | None = None) -> pd.DataFrame:
        """
        단위별로 이상기상 이벤트를 판정함
        입력: unit 단위("day" 또는 "slot6h") / events 판정할 이벤트 dict(없으면 settings.md weather.episode.events 전부)
        출력: 표 (지역 × 날, slot6h면 지역 × 날 × 구간) — region, day_idx[, slot_idx], wx_row, 이벤트마다 참·거짓 열, any_ev(평상시가 아닌지)
        알고리즘
        1. grid(unit)를 만들고 기상 행 유무 wx_row를 붙임
        2. 이벤트마다 variable op value로 판정함 (일 단위에서 구간 변수 조건은 하루 중 한 구간이라도 만족)
        3. min_run_days가 2 이상이면 지역마다 그만큼 이어진 날만 참으로 남김 (일 단위만, 아니면 오류)
        4. all_of 이벤트는 들어 있는 이벤트를 모두 만족할 때 참
        5. 추석 3일(calendar.chuseok_core)에는 rain·rain_strong을 끔
        6. any_ev = model_events(role이 main·secondary·control) 중 하나라도 참, events를 넘겼으면 넘긴 이벤트 중 하나라도 참 (열대야처럼 role이 off인 이벤트는 넣지 않음)
        """
        cfg = self.cfg
        g = self.grid(unit)
        all_events = events is None
        events = get(cfg, "weather.episode.events") if all_events else events
        out = g[["region", "day_idx"] + (["slot_idx"] if unit == "slot6h" else [])].copy()
        # 기상 행 유무. 처리 규칙(weather.missing.no_row_bucket)은 이벤트 스터디 엔진이 적용한다
        out["wx_row"] = g["wx_row"].fillna(False).astype(bool).values
        for name, ev in events.items():
            if "all_of" in ev:
                continue
            on = _cmp(g[ev["variable"]], ev["op"], ev["value"]).to_numpy()
            k = int(ev.get("min_run_days", 1) or 1)
            if k > 1:
                if unit != "day":
                    raise NotImplementedError(f"{name}: min_run_days {k}는 일 단위에서만 구현되어 있다")
                for r in out["region"].unique():
                    m = (out["region"] == r).to_numpy()
                    order = np.argsort(out.loc[m, "day_idx"].to_numpy())
                    idx = np.where(m)[0][order]
                    on[idx] = _min_run(out["day_idx"].to_numpy()[idx], on[idx], k)
            out[name] = on
        for name, ev in events.items():
            if "all_of" in ev:
                out[name] = np.logical_and.reduce([out[x] for x in ev["all_of"]])
        if get(cfg, "calendar.suppress_rain_event_on_chuseok_core"):
            core_days = self.cal.loc[self.cal["chuseok_day"] > 0, "day_idx"]
            for name in ("rain", "rain_strong"):
                if name in out:
                    out.loc[out["day_idx"].isin(core_days), name] = False
        # 모든 이벤트를 판정했으면 평상시 판단은 model_events로, 이벤트를 골라 넘겼으면 넘긴 이벤트로 한다
        names = [n for n in model_events(cfg) if n in out] if all_events else list(events)
        out["any_ev"] = out[names].any(axis=1) if names else False
        return out


# ==============================================================================================================
# 3. 카드 매출 배열과 빈 날 처리
#   카드 데이터1: 설정대로 거른 관측 행과, 분석 단위·결측 처리 방식에 맞춘 배열을 만든다.
#
#   - 관측 행 = card1.parquet에서 is_filled가 아닌 행 (원자료 1,044,710행과 같음)
#   - 결측 처리(card.missing_cell_fill)는 분석 수준(조합 키)에서 적용한다
#     within_observed_span : 조합·구간마다 첫~마지막 관측일 사이의 빈 날만 0
#     full_span            : 한 번이라도 관측된 조합의 모든 날·구간을 0으로 채움
#     keep_nan             : 채우지 않음
# ==============================================================================================================
def observed_rows(cfg: dict) -> pd.DataFrame:
    """
    카드 데이터1에서 분석에 쓰는 관측 행을 고름
    입력: cfg 설정(settings.md: card.corporate, card.age, 분석 제외 업종)
    출력: 표 (카드 행: 날 × 6시간 구간 × 지역 × 업종 × 성별 × 연령대) — card1 열 그대로, age는 묶은 연령대, amount(원)·cnt(건)
    알고리즘
    1. 전처리 card1에서 0으로 채운 행(is_filled)을 뺌
    2. 법인을 빼는 설정이면 법인 코드 행을 뺌
    3. 분석 제외 업종을 뺌
    4. 연령의 빈칸을 지우고(설정 시) group_map으로 연령대를 묶음
    """
    c = processed("card1")
    c = c[~c["is_filled"]].copy()
    if get(cfg, "card.corporate") == "exclude":
        c = c[c["sex"].ne(get(cfg, "card.corporate_code"))]
    c = c[~c["industry"].isin(excluded_industries(cfg))]
    age = c["age"].str.replace(" ", "", regex=False) if get(cfg, "card.age.strip_space") else c["age"]
    gm = get(cfg, "card.age.group_map")
    c["age"] = age.map(lambda a: gm.get(a, a))
    return c


def panel(cfg: dict, rows: pd.DataFrame, keys: list[str], unit: str, cal: pd.DataFrame,
          mode: str | None = None, value: str = "amount"):
    """
    카드 행을 조합 키마다 날 × 구간 배열로 모으고 빈 칸을 결측 처리 방식대로 채움
    입력: cfg 설정(card.missing_cell_fill, time_unit.slots) / rows 카드 행(observed_rows 등) / keys 조합 키 열 목록(예: region, industry) /
       unit "day" 또는 "slot6h" / cal 달력(184일) / mode 결측 처리 방식(없으면 설정값) / value 모을 값 열(amount 원 또는 cnt 건)
    출력: (combos 표: 조합마다 한 행, 키 열 + cid, 배열 A (조합 수, 184일, 구간 수(일 단위면 1)) — value의 합, 빈 칸은 mode대로)
    알고리즘
    1. 행에 day_idx를 붙이고 키 × 날[× 시간대]마다 value를 합함
    2. 나온 조합에 번호 cid를 매김
    3. 빈 값 배열을 만들고 합한 값을 제자리에 넣음
    4. apply_missing으로 빈 칸을 처리함
    """
    mode = mode or get(cfg, "card.missing_cell_fill")
    slots = get(cfg, "time_unit.slots")
    n_day = len(cal)
    n_slot = len(slots) if unit == "slot6h" else 1
    r = rows.merge(cal[["date", "day_idx"]], on="date")
    gk = keys + ["day_idx"] + (["time_gb"] if unit == "slot6h" else [])
    agg = r.groupby(gk, observed=True, as_index=False)[value].sum()
    combos = agg[keys].drop_duplicates().reset_index(drop=True)
    combos["cid"] = np.arange(len(combos))
    agg = agg.merge(combos, on=keys)
    A = np.full((len(combos), n_day, n_slot), np.nan)
    si = agg["time_gb"].map({s: i for i, s in enumerate(slots)}).values if unit == "slot6h" else 0
    A[agg["cid"].values, agg["day_idx"].values, si] = agg[value].values
    A = apply_missing(A, mode)
    return combos, A


def apply_missing(A: np.ndarray, mode: str) -> np.ndarray:
    """
    배열의 빈 칸을 결측 처리 방식대로 채움
    입력: A 배열 (조합 수, 날 수, 구간 수), 값은 금액(원) 또는 건수 / mode "full_span"·"within_observed_span"·"keep_nan"
    출력: 배열 (A와 같은 모양, 복사본)
    알고리즘
    1. full_span: 빈 칸을 모두 0으로 채움
    2. within_observed_span: 조합 × 구간마다 첫~마지막 관측일 사이의 빈 날만 0으로 채움
    3. keep_nan: 그대로 둠, 그 밖의 mode면 오류
    """
    A = A.copy()
    obs = ~np.isnan(A)
    if mode == "full_span":
        A[~obs] = 0.0
    elif mode == "within_observed_span":
        n_day = A.shape[1]
        has = obs.any(axis=1)                                   # [조합, 구간]
        first = obs.argmax(axis=1)
        last = n_day - 1 - obs[:, ::-1, :].argmax(axis=1)
        d = np.arange(n_day)[None, :, None]
        inside = (d >= first[:, None, :]) & (d <= last[:, None, :]) & has[:, None, :]
        A[inside & ~obs] = 0.0
    elif mode != "keep_nan":
        raise ValueError(mode)
    return A


# ----------------------------------------------------------------------------- 효과 추정
# ==============================================================================================================
# 4. 여러 검정의 p값 보정 (Benjamini–Hochberg)
#   검정을 여러 개 하면 우연히 작은 p값이 나올 수 있어, 전체 중 거짓 발견 비율을 기준 이하로 맞춘 q값으로 판단한다.
# ==============================================================================================================
def bh(p: np.ndarray) -> np.ndarray:
    """
    Benjamini–Hochberg q값을 냄
    입력: p p값 배열 (검정 수,), 빈 값 허용
    출력: q값 배열 (같은 길이, 빈 값 자리는 빈 값)
    알고리즘
    1. 빈 값이 아닌 p만 골라 m개로 셈
    2. 작은 순서로 p × m / 순위를 계산함
    3. 뒤에서부터 누적 최솟값을 취하고 1로 자름 (R p.adjust와 같은 처리)
    4. 원래 자리에 되돌려 넣음
    """
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = ok.sum()
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


# ==============================================================================================================
# 5. 그림 도구
#   노트북용 그림 도구와 한국어 이름.
#
#   규칙: 결과 DataFrame을 받아 그리기만 한다. 함수 안에서 새로 계산하지 않는다
#   (표시할 행 고르기·정렬·변환은 호출하는 쪽에서 끝낸 뒤 넘긴다).
#   모든 그림은 탐색적 결과다. 제목에 "탐색적"을 붙인다.
# ==============================================================================================================
FONT = "AppleGothic" if platform.system() == "Darwin" else "Malgun Gothic"   # 맥에는 Malgun Gothic이 없다
# 이벤트 색: 폭염 빨강, 한파 파랑, 강수 초록, 고습도 보라. 하락 파랑, 상승 빨강
COLORS = {"heat": "red", "cold": "blue", "rain": "darkgreen", "humid": "purple", "down": "blue", "up": "red",
          "rain_strong": "black", "tropical_night": "darkorange", "warning_rain": "teal"}
EVENT_KR = {"heat": "폭염", "rain": "강수일", "rain_strong": "강한 비", "humid": "고습도", "cold": "한파",
            "tropical_night": "열대야", "warning_rain": "호우특보"}
# 팀 모형 효과 항의 한국어 이름 (08 노트북 5절 표)
TERM_KR = {"heat": "폭염일", "rain": "강수일", "rain_strong": "강한 비 추가", "rain_with_strong": "강수일 + 강한 비", "humid": "고습도일"}


def use_korean_font():
    """
    그림에 한글 글꼴과 음수 부호 표시를 설정함
    입력: 없음
    출력: 없음(matplotlib 전역 설정 변경)
    알고리즘
    1. font.family를 FONT(윈도우 Malgun Gothic, 맥 AppleGothic)로 둠
    2. axes.unicode_minus를 꺼 음수 부호가 깨지지 않게 함
    """
    mpl.rcParams["font.family"] = FONT
    mpl.rcParams["axes.unicode_minus"] = False


def legend_items(items: list[tuple[str, str, str]], alpha: float = 1.0) -> list:
    """
    범례에 넣을 표시(점·선·띠)를 만듦
    입력: items [(이름, 색, 모양)] 목록, 모양 = "점"(산점도의 점)·"선"·"띠"(색을 칠한 구간이나 막대) / alpha 띠의 투명도(0~1)
    출력: matplotlib 범례 표시 목록 (items와 같은 길이). ax.legend(handles=...)에 넘김
    알고리즘
    1. 점이면 마커만 있는 Line2D, 선이면 선 Line2D, 띠면 색 Patch를 만듦
    2. 다른 모양이면 오류
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    out = []
    for label, color, kind in items:
        if kind == "점":
            out.append(Line2D([], [], marker="o", ls="", color=color, ms=5, label=label))
        elif kind == "선":
            out.append(Line2D([], [], color=color, lw=1.2, label=label))
        elif kind == "띠":
            out.append(Patch(facecolor=color, alpha=alpha, edgecolor="0.5", linewidth=0.5, label=label))
        else:
            raise ValueError(kind)
    return out


def ref_label(ax, value: float, text: str, axis: str = "y", fontsize: int = 8):
    """
    이미 그린 기준선 옆에 이름을 적음
    입력: ax 그림 축 / value 기준선 위치(축의 자료 단위) / text 이름 / axis "y"(가로선) 또는 "x"(세로선) / fontsize 글자 크기(pt)
    출력: 없음(축에 글자 추가)
    알고리즘
    1. 가로선이면 오른쪽 끝 선 위에, 세로선이면 위쪽 끝 선 오른쪽에 회색 글자를 붙임
    """
    if axis == "y":
        ax.annotate(text, xy=(1, value), xycoords=("axes fraction", "data"), xytext=(-4, 3), textcoords="offset points",
                    ha="right", va="bottom", fontsize=fontsize, color="0.25")
    else:
        ax.annotate(text, xy=(value, 1), xycoords=("data", "axes fraction"), xytext=(4, -4), textcoords="offset points",
                    ha="left", va="top", fontsize=fontsize, color="0.25")


def scale_bar(ax, frac: float = 0.2):
    """
    좌표 단위가 m인 지도의 왼쪽 아래에 축척 막대를 그림
    입력: ax 지도 축(축 범위를 정한 뒤에 부름) / frac 막대 길이 상한(가로 폭 대비 비율)
    출력: 없음(축에 막대와 글자 추가, 축 범위는 그대로)
    알고리즘
    1. 가로 폭 × frac 이하에서 가장 큰 1·2·5 × 10^k m를 막대 길이로 고름
    2. 왼쪽 아래 4% 자리에 막대를 긋고 km 또는 m로 길이를 적음
    3. 축 범위를 원래대로 되돌림
    """
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    target = (x1 - x0) * frac
    k = 10 ** np.floor(np.log10(target))
    length = max(m * k for m in (1, 2, 5) if m * k <= target)
    xs, ys = x0 + (x1 - x0) * 0.04, y0 + (y1 - y0) * 0.04
    ax.plot([xs, xs + length], [ys, ys], color="k", lw=2.5, solid_capstyle="butt")
    ax.text(xs + length / 2, ys + (y1 - y0) * 0.015, f"{length / 1000:g}km" if length >= 1000 else f"{length:g}m",
            ha="center", va="bottom", fontsize=8, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)


def event_calendar(fd: pd.DataFrame, events: list[str], title: str = ""):
    """
    지역마다 이상기상이 있는 날을 색 막대로 보이는 달력 그림을 만듦
    입력: fd 날 표시 표(day_indicators, 지역 × 날, date·region·이벤트 참·거짓 열) / events 그릴 이벤트 이름 목록 / title 그림 제목
    출력: matplotlib Figure (지역마다 축 한 줄, x축 = 날짜)
    알고리즘
    1. 지역마다 축 하나를 만듦
    2. 이벤트마다 해당 날에 COLORS 색 막대를 그리고 한국어 이름(EVENT_KR)을 y축에 적음
    3. x축을 월 단위로 표시하고 기간을 적음
    """
    regions = list(fd["region"].unique())
    fig, axes = plt.subplots(len(regions), 1, figsize=(14, 1.0 + 0.42 * len(events) * len(regions)), sharex=True, squeeze=False)
    for ax, r in zip(axes[:, 0], regions):
        q = fd[fd["region"] == r]
        for i, ev in enumerate(events):
            d = q.loc[q[ev], "date"]
            ax.bar(d, 0.8, bottom=len(events) - 1 - i - 0.4, width=1.0, color=COLORS.get(ev, "gray"), align="center")
        ax.set_yticks(range(len(events)))
        ax.set_yticklabels([EVENT_KR.get(e, e) for e in events[::-1]])
        ax.set_ylim(-0.6, len(events) - 0.4)
        ax.set_title(f"{r}", loc="left")
        ax.set_ylabel("이상기상")
        ax.grid(axis="x", alpha=0.3)
    axes[-1, 0].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%m월"))
    axes[-1, 0].set_xlabel(f"날짜 ({fd['date'].min():%Y-%m-%d} ~ {fd['date'].max():%Y-%m-%d}), 색 막대 = 그 이상기상에 해당하는 날")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


# ==============================================================================================================
# 6. 날마다 이상기상 표시와 이어진 기간
#   날씨·달력·기상특보 자료만 쓴다 (매출은 보지 않는다). 02 노트북이 날 수를 세고 달력 그림을 그린다.
# ==============================================================================================================
def event_runs(fd: pd.DataFrame, event: str, cal: pd.DataFrame | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """
    이벤트가 이어진 기간과 날마다의 기간 안 순번을 냄
    입력: fd 날 판정 표(Weather.flags("day") 등, 지역 × 날, region·day_idx·이벤트 열) / event 이벤트 열 이름 / cal 달력(주면 시작·끝 날짜를 붙임)
    출력: (기간 표: 기간마다 한 행 — region, run, start_idx, end_idx, length(일)[, start, end], 순번 배열 (fd 행 수,): 기간 안 몇 번째 날(1부터, 이벤트가 아니면 0))
    알고리즘
    1. 지역마다 행을 day_idx 순으로 정렬함
    2. 참인 날이 전날도 참이고 날이 이어지면 순번을 1 늘리고, 아니면 새 기간을 시작함
    3. 기간의 끝과 길이를 갱신함
    4. cal이 있으면 시작·끝 날짜를 붙임
    """
    pos = np.zeros(len(fd), dtype=int)
    rows = []
    for r in fd["region"].unique():
        m = np.where((fd["region"] == r).to_numpy())[0]
        m = m[np.argsort(fd["day_idx"].to_numpy()[m])]
        on, di = fd[event].to_numpy()[m], fd["day_idx"].to_numpy()[m]
        k, run = 0, 0
        for j in range(len(m)):
            if on[j] and j > 0 and on[j - 1] and di[j] == di[j - 1] + 1:
                k += 1
            elif on[j]:
                k, run = 1, run + 1
                rows.append({"region": r, "run": run, "start_idx": int(di[j])})
            else:
                k = 0
            pos[m[j]] = k
            if on[j]:
                rows[-1].update(end_idx=int(di[j]), length=k)
    runs = pd.DataFrame(rows, columns=["region", "run", "start_idx", "end_idx", "length"])
    if cal is not None:
        d = cal.set_index("day_idx")["date"]
        runs["start"], runs["end"] = runs["start_idx"].map(d).dt.date, runs["end_idx"].map(d).dt.date
    return runs, pos


def day_indicators(cfg: dict, W, cal: pd.DataFrame) -> pd.DataFrame:
    """
    날마다 이상기상 판정에 쉬는 날, 일강수량·일조, 호우특보 발효일을 붙임
    입력: cfg 설정(settings.md) / W 기상 표 묶음(Weather) / cal 달력(184일)
    출력: 표 (지역 × 날, 2 × 184행) — 이상기상 판정 열(Weather.flags("day")), date, is_offday, rain_sum_day(mm), sunshine_day(시간), warning_rain(참·거짓)
    알고리즘
    1. 일 단위 이상기상 판정에 달력의 쉬는 날과 일강수량·일조를 붙임
    2. 전처리 warning_daily의 호우특보 발효일을 붙임 (없으면 거짓)
    """
    fd = W.flags("day").merge(cal[["day_idx", "date", "is_offday"]], on="day_idx")
    fd = fd.merge(W.day[["region", "day_idx", "rain_sum_day", "sunshine_day"]], on=["region", "day_idx"]).sort_values(["region", "day_idx"])
    fd = fd.reset_index(drop=True)
    w = processed("warning_daily")
    w = w[w["type"].eq("호우")][["region", "date", "on"]].rename(columns={"on": "warning_rain"})
    fd = fd.merge(w, on=["region", "date"], how="left")
    fd["warning_rain"] = fd["warning_rain"].fillna(False).astype(bool)
    return fd


# ==============================================================================================================
# 7. 분석 칸, 흡수 회귀, 주 단위 클러스터 표준오차
#   칸: 지역 × 업종, 지역 × 업종 × 연령대 (03 노트북 1절, 이벤트 스터디 11절).
#     10대 칸과 빈 날이 많은 칸은 뺀다 (card.age.teen, card.sparse_cells)
#     빈 날이 많은 칸 = 184일 중 매출이 없는 날(0원이거나 칸 행이 없는 날)의 비중이 card.age.sparse_zero_day_share를 넘는 칸
#   03 노트북 1절의 회귀: 흡수 묶음(업종)마다 [칸 더미 + 달력 더미]로 y와 설명 변수를 먼저 회귀해 뺀 뒤(FWL),
#     남은 값으로 이상기상 항의 공통 계수를 추정한다. 계수는 모든 항을 한꺼번에 넣은 회귀와 같다.
#     표준오차는 주 단위 클러스터(클러스터 수가 적을 때의 보정 G/(G-1)·(n-1)/(n-k), k는 흡수한 모수 포함)이고, 95% 구간은 t분포(자유도 G-1)다.
#   모든 결과는 탐색적이다
# ==============================================================================================================
AGE_ORDER = {"20대": 0, "30대": 1, "40대": 2, "50대": 3, "60대 이상": 4}          # 연령대 순서


def cal_design(cfg: dict, cal: pd.DataFrame, by: str = "month") -> pd.DataFrame:
    """
    달력 더미 설계 행렬을 만듦
    입력: cfg 설정(calendar.control_month_end) / cal 달력(calendar_build 또는 gg_calendar, 날마다 한 행) / by "month" 또는 "week"(월 대신 주 고정효과)
    출력: 표 (날 수 행, day_idx 0부터 차례로 색인) — 요일 더미(월요일 기준), 월 또는 주 더미(첫 값 기준), is_holiday, is_chuseok_break,
       추석 당일 전후 3일 더미, is_month_end(설정이 켜졌을 때). 값은 0/1 실수
    알고리즘
    1. 요일·by 열을 첫 값을 뺀 더미로 만듦
    2. 공휴일·추석 연휴와 추석 당일 전후 번호 더미(0 제외)를 붙임
    3. 월말 통제가 켜져 있으면 월말을 붙임
    4. 색인이 0부터 이어지는지 확인함
    """
    c = cal.set_index("day_idx").sort_index()
    parts = [pd.get_dummies(c["dow"], prefix="dow", drop_first=True), pd.get_dummies(c[by], prefix=by, drop_first=True),
             c[["is_holiday", "is_chuseok_break"]], pd.get_dummies(c["chuseok_day"], prefix="chuseok").drop(columns="chuseok_0")]
    if get(cfg, "calendar.control_month_end"):
        parts.append(c[["is_month_end"]])
    X = pd.concat(parts, axis=1).astype(float)
    assert (X.index.to_numpy() == np.arange(len(X))).all()
    return X


def analysis_rows(cfg: dict) -> pd.DataFrame:
    """
    분석 대상 업종의 카드 행만 남김
    입력: cfg 설정(settings.md: card)
    출력: 표 (카드 행: 날 × 6시간 구간 × 지역 × 업종 × 성별 × 연령대) — observed_rows 중 is_target 행, amount(원)·cnt(건)
    알고리즘
    1. observed_rows로 관측 행을 고름 (법인·분석 제외 업종 빼고 연령 묶음)
    2. 분석 대상 업종(is_target) 행만 남김
    """
    r = observed_rows(cfg)
    return r[r["is_target"]]


def long_panel(cfg: dict, cal: pd.DataFrame, keys: list[str], day_x: pd.DataFrame, rows: pd.DataFrame | None = None,
               unit: str = "day", values: tuple = ("amount",)):
    """
    칸 × 날(× 구간) 긴 표와 뺀 칸 표를 만듦
    입력: cfg 설정(card.missing_cell_fill, card.age.sparse_zero_day_share) / cal 달력(184일) / keys 칸 키 열 목록(예: region, industry[, age]) /
       day_x 날(또는 구간)마다 붙일 설명 변수 표(region, day_idx[, slot_idx] 키) / rows 카드 행(없으면 analysis_rows) /
       unit "day" 또는 "slot6h" / values 모을 값("amount", 주면 "cnt"도)
    출력: (긴 표 (칸 × 날[× 구간] 행) — 키 열, day_idx, slot_idx, amount(원), [cnt(건)], zero_share, cell(키를 '|'로 이은 글자), y(log 원, 0원이면 빈 값),
       day_x 열, week, [industry_group], [age_order], 뺀 칸 표 (칸마다 한 행) — 키, reason, zero_share, amount(184일 합, 원))
    알고리즘
    1. panel로 금액 배열 (칸, 날, 구간)을 만들고 칸 × 구간마다 매출이 없는 날 비중을 셈
    2. 긴 표로 펴고, values에 cnt가 있으면 같은 칸 순서의 건수를 붙임
    3. 빈 날 비중이 기준을 넘는 칸과 10대 칸을 뺀 칸 표로 따로 모음
    4. 남은 행에 y = log(금액)을 만들고 day_x와 주 번호를 붙임
    5. 업종 묶음(industry_group)과 연령순번(age_order)을 있으면 붙임
    """
    assert get(cfg, "card.sparse_cells") == "exclude_from_tests" and get(cfg, "card.age.teen") == "exclude_from_tests"
    assert get(cfg, "card.outcome.main") == "amount" and get(cfg, "normalization.gam_response") == "log_amount_positive"
    rows = analysis_rows(cfg) if rows is None else rows
    combos, A = panel(cfg, rows, keys, unit, cal, value="amount")
    C, D, S = A.shape
    zero = (~(A > 0)).mean(axis=1)                       # [칸, 구간]: 184일 중 매출이 없는 날 비중
    combos = combos.reset_index(drop=True)
    combos["cell0"] = combos[keys].astype(str).agg("|".join, axis=1)
    df = pd.DataFrame({"cid": np.repeat(np.arange(C), D * S), "day_idx": np.tile(np.repeat(np.arange(D), S), C),
                       "slot_idx": np.tile(np.arange(S), C * D), "amount": A.reshape(-1)})
    if "cnt" in values:
        c2, B = panel(cfg, rows, keys, unit, cal, value="cnt")
        assert c2[keys].reset_index(drop=True).equals(combos[keys]), "금액·건수 칸 순서가 다르다"
        df["cnt"] = B.reshape(-1)
    df["zero_share"] = zero[df["cid"].to_numpy(), df["slot_idx"].to_numpy()]
    df = df.merge(combos, on="cid", how="left")
    df["cell"] = df["cell0"] + (("|s" + df["slot_idx"].astype(str)) if unit == "slot6h" else "")
    df["reason"] = np.where(df["zero_share"] > get(cfg, "card.age.sparse_zero_day_share"), "빈 날이 많은 칸", "")
    if "age" in keys:
        df.loc[df["age"].eq("10대"), "reason"] = "10대"
    ck = keys + (["slot_idx"] if unit == "slot6h" else [])
    dropped = df[df["reason"].ne("")].groupby(ck, observed=True).agg(reason=("reason", "first"), zero_share=("zero_share", "first"),
                                                                       amount=("amount", "sum")).reset_index()
    df = df[df["reason"].eq("")].drop(columns=["reason", "cell0", "cid"])
    df["y"] = np.log(df["amount"].where(df["amount"] > 0))
    on = ["region", "day_idx"] + (["slot_idx"] if unit == "slot6h" else [])
    df = df.merge(day_x, on=on, how="left").merge(cal[["day_idx", "week"]], on="day_idx")
    if "industry" in keys and "industry_group" in rows:
        df["industry_group"] = df["industry"].map(rows.groupby("industry")["industry_group"].first())
    if "age" in keys:
        df["age_order"] = df["age"].map(AGE_ORDER).astype(float)
    return df.reset_index(drop=True), dropped


# ----------------------------------------------------------------------------- 흡수 회귀 (배열)
def _split(g: np.ndarray) -> dict:
    """
    묶음 번호마다 그 묶음의 행 번호를 모음
    입력: g 묶음 번호 배열 (행 수,)
    출력: dict {묶음 번호: 행 번호 배열}
    알고리즘
    1. 묶음 번호로 안정 정렬하고 값이 바뀌는 자리에서 나눔
    """
    order = np.argsort(g, kind="stable")
    gs = g[order]
    cuts = np.flatnonzero(np.diff(gs)) + 1
    return dict(zip(gs[np.r_[0, cuts]].tolist(), np.split(order, cuts)))


def _Z(c: np.ndarray, d: np.ndarray, C: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """
    한 흡수 묶음의 [칸 더미 + 달력 더미] 설계 행렬을 만듦
    입력: c 칸 번호 배열 (행 수,) / d 날 번호 배열 (행 수,) / C 달력 더미 배열 (날 수, 달력 항 수) / cells 이 묶음의 칸 번호 목록
    출력: 배열 (행 수, 칸 수 + 달력 항 수), 0/1 실수
    알고리즘
    1. 칸 더미와 그 행 날의 달력 더미를 옆으로 붙임
    """
    return np.column_stack([(c[:, None] == cells[None, :]).astype(float), C[d]])


def _codes(df: pd.DataFrame, group_cols: list[str]):
    """
    긴 표의 행마다 흡수 묶음 번호, 칸 번호, 날 번호를 냄
    입력: df 긴 표(칸 × 날 행, cell·day_idx 열) / group_cols 흡수 묶음 열 목록(보통 industry)
    출력: (묶음 번호 배열, 칸 번호 배열, 날 번호 배열) 모두 (행 수,), 행 순서 그대로
    알고리즘
    1. group_cols로 묶음 번호, cell로 칸 번호를 매기고 day_idx를 꺼냄
    """
    return (df.groupby(group_cols, sort=True).ngroup().to_numpy(), pd.factorize(df["cell"])[0], df["day_idx"].to_numpy())


def _absorb_fit(YU: np.ndarray, g, c, d, C: np.ndarray):
    """
    흡수 묶음마다 [칸 더미 + 달력]으로 YU의 열을 회귀해 잔차를 냄
    입력: YU 배열 (행 수, 열 수), 열 = log 매출과 설명 변수 / g·c·d 묶음·칸·날 번호 배열 (행 수,) / C 달력 더미 배열 (날 수, 달력 항 수)
    출력: (잔차 배열 (행 수, 열 수), 흡수한 모수 수(정수), store dict {묶음 번호: (칸 목록, 쓴 열 마스크, 계수 (쓴 열 수, 열 수))})
    알고리즘
    1. 묶음마다 _Z로 설계 행렬을 만들고 한 번도 0이 아닌 적 없는 열은 뺌
    2. 특잇값 분해로 최소제곱을 풂 (가장 큰 특잇값의 1e-10배보다 작은 방향은 버림, absorber와 같은 기준)
    3. 남은 방향이 하나도 없으면 계산이 잘못된 것이므로 멈춤 (몇몇 환경의 lstsq가 순위 0을 돌려주는 문제를 막음)
    4. 잔차를 채우고 쓴 방향 수를 흡수한 모수 수에 더하고 계수를 store에 둠
    """
    R, k, store = np.empty_like(YU), 0, {}
    for gv, idx in _split(g).items():
        cells = np.unique(c[idx])
        Z = _Z(c[idx], d[idx], C, cells)
        keep = Z.any(axis=0)
        U, s, Vt = np.linalg.svd(Z[:, keep], full_matrices=False)
        ok = s > s[0] * 1e-10
        assert ok.any(), "흡수 회귀의 순위가 0이다"
        coef = Vt[ok].T @ ((U[:, ok].T @ YU[idx]) / s[ok][:, None])
        R[idx] = YU[idx] - Z[:, keep] @ coef
        k += int(ok.sum())
        store[gv] = (cells, keep, coef)
    return R, k, store


def absorb(df: pd.DataFrame, cols: list[str], group_cols: list[str], cal_X: pd.DataFrame):
    """
    흡수 묶음마다 [칸 더미 + 달력 더미]로 cols를 회귀한 잔차를 냄 (FWL)
    입력: df 긴 표(칸 × 날 행) / cols 흡수할 열 목록(y와 설명 변수) / group_cols 흡수 묶음 열 목록 / cal_X 달력 더미(cal_design, 날 수 × 항 수)
    출력: (잔차 배열 (행 수, len(cols)), 흡수한 모수 수(정수))
    알고리즘
    1. _codes로 묶음·칸·날 번호를 얻음
    2. _absorb_fit으로 잔차와 흡수한 모수 수를 냄
    """
    g, c, d = _codes(df, group_cols)
    R, k, _ = _absorb_fit(df[cols].to_numpy(float), g, c, d, cal_X.to_numpy(float))
    return R, k


def ols_cluster(y: np.ndarray, X: np.ndarray, cl, k_abs: int = 0):
    """
    최소제곱 계수와 클러스터 공분산을 냄
    입력: y 결과 배열 (행 수,), 흡수 뒤 log 매출 잔차 / X 설명 변수 배열 (행 수, 열 수) / cl 클러스터 라벨 (행 수,), 보통 주 / k_abs 흡수한 모수 수
    출력: (계수 (열 수,), 공분산 (열 수, 열 수), 잔차 (행 수,), 클러스터 수 G)
    알고리즘
    1. b = (XᵀX)⁺Xᵀy, 잔차 u = y − Xb
    2. 클러스터마다 X·u를 합해 M을 만듦
    3. V = (XᵀX)⁺ MᵀM (XᵀX)⁺ × G/(G−1) × (n−1)/(n−k−k_abs)
    """
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ (X.T @ y)
    u = y - X @ b
    codes, uniq = pd.factorize(np.asarray(cl))
    M = np.zeros((len(uniq), X.shape[1]))
    np.add.at(M, codes, X * u[:, None])
    n, kx, G = X.shape[0], X.shape[1], len(uniq)
    V = XtXi @ (M.T @ M) @ XtXi * G / (G - 1) * (n - 1) / (n - kx - k_abs)
    return b, V, u, G


def lin_test(b: np.ndarray, V: np.ndarray, L: np.ndarray, dof: int | None):
    """
    선형 결합 L·b의 추정값, 표준오차, 양쪽 p값, 95% 구간을 냄
    입력: b 계수 (열 수,), log 단위 / V 공분산 (열 수, 열 수) / L 선형 결합 가중치 (열 수,) / dof t분포 자유도(없으면 정규분포)
    출력: dict — est, se, p(양쪽), lo, hi(95% 구간, est와 같은 단위)
    알고리즘
    1. est = L·b, se = sqrt(LᵀVL)
    2. dof가 있으면 t분포, 없으면 정규분포로 양쪽 p와 97.5% 분위 구간을 계산함
    """
    est, se = float(L @ b), float(np.sqrt(L @ V @ L))
    dist = stats.t(dof) if dof else stats.norm()
    t = est / se if se > 0 else np.nan
    q = dist.ppf(0.975)
    return {"est": est, "se": se, "p": float(2 * dist.sf(abs(t))), "lo": est - q * se, "hi": est + q * se}


# ==============================================================================================================
# 8. 날 설명 변수와 분석 칸 표
#   day_x_table은 03 노트북 1절의 회귀, 08·10 노트북(기준 기온, 이상기상일 수)이 쓰고, day_panels는 03 노트북 1절이 쓴다
# ==============================================================================================================
def day_x_table(cfg: dict, W, cal: pd.DataFrame) -> pd.DataFrame:
    """
    일 단위 설명 변수 표를 만듦 (참·거짓은 0/1 실수)
    입력: cfg 설정(settings.md) / W 기상 표 묶음(Weather) / cal 달력(184일)
    출력: 표 (지역 × 날, 2 × 184행) — region, day_idx, 이상기상 0/1, is_offday, rain_sum_day(mm), sunshine_day(시간), warning_rain(0/1),
       temp_main(일최고기온 ℃). date 열은 뺌
    알고리즘
    1. day_indicators로 날 표시를 만듦
    2. 일 단위 주 기온 temp_main을 붙임
    3. 참·거짓 열을 0/1 실수로 바꾸고 date를 뺌
    """
    fd = day_indicators(cfg, W, cal)
    fd = fd.merge(W.grid("day")[["region", "day_idx", "temp_main"]], on=["region", "day_idx"], how="left")
    for k in fd.columns:
        if fd[k].dtype == bool:
            fd[k] = fd[k].astype(float)
    return fd.drop(columns=["date"])


def day_panels(cfg: dict, cal: pd.DataFrame, W) -> dict:
    """
    지역 × 업종, 지역 × 업종 × 연령대 칸의 날마다 긴 표를 만듦
    입력: cfg 설정(card.cell_keys) / cal 달력(184일) / W 기상 표 묶음(Weather)
    출력: dict — I(지역 × 업종 × 날), IA(지역 × 업종 × 연령대 × 날), dx(일 설명 변수, 지역 × 날), dropped(뺀 칸 표, panel 열로 구분).
       긴 표의 y는 log(원), 날마다 day_x_table 열이 붙음
    알고리즘
    1. day_x_table로 일 설명 변수를 만들고 분석 카드 행을 읽음
    2. long_panel로 I·IA를 만듦 (10대와 빈 날이 많은 칸을 뺌)
    3. 두 표의 뺀 칸을 하나로 모음
    """
    dx = day_x_table(cfg, W, cal)
    rows = analysis_rows(cfg)
    cell_keys = get(cfg, "card.cell_keys")
    industry_cells, dropped_industry = long_panel(cfg, cal, cell_keys["industry"], dx, rows)
    industry_age_cells, dropped_industry_age = long_panel(cfg, cal, cell_keys["industry_age"], dx, rows)
    dropped = pd.concat([dropped_industry.assign(panel="I"), dropped_industry_age.assign(panel="IA")], ignore_index=True)
    return {"I": industry_cells, "IA": industry_age_cells, "dx": dx, "dropped": dropped}


# ==============================================================================================================
# 9. 기준 기온
#   기준 기온(T_기준) = 같은 관측소 7~8월 폭염이 아닌 날 일최고기온의 중앙값. 폭염일 효과를 읽을 때의 비교 기온이다 (13-2절)
# ==============================================================================================================
def heat_reference(cfg: dict, dx: pd.DataFrame, cal: pd.DataFrame):
    """
    폭염일 효과를 읽을 때의 기준 기온 T_기준을 냄 (model.gam.heat_effect_reference)
    입력: cfg 설정(model.gam.heat_effect_reference, weather.normal.station) /
       dx 일 설명 변수(day_x_table, 지역 × 날, 또는 region·day_idx·heat·temp_main이 있는 6시간 구간 표) / cal 달력(184일)
    출력: non_heat_jul_aug_median이면 dict {지역: 기준 기온(℃)}, normal_tmax_day(민감도)면 표 (지역 × 날) — region, day_idx, t_ref(평년 최고기온 ℃)
    알고리즘
    1. non_heat_jul_aug_median: 7~8월 폭염이 아닌 날(구간) temp_main의 지역별 중앙값
    2. normal_tmax_day: 지역마다 평년 관측소의 날짜별 평년 최고기온(wx_normal)을 달력에 붙이고 빈 값이 없는지 확인함
    3. 그 밖의 값이면 오류
    """
    m = get(cfg, "model.gam.heat_effect_reference")
    if m == "non_heat_jul_aug_median":
        d = dx.merge(cal[["day_idx", "month"]], on="day_idx")
        q = d[d["month"].isin([7, 8]) & d["heat"].eq(0)]
        return q.groupby("region")["temp_main"].median().to_dict()
    if m == "normal_tmax_day":
        nm = processed("wx_normal")
        c = cal.assign(m_=cal["date"].dt.month, d_=cal["date"].dt.day)
        out = []
        for region, stn in get(cfg, "weather.normal.station").items():
            q = c.merge(nm[nm["stn_id"].eq(stn)], left_on=["m_", "d_"], right_on=["month", "day"], how="left")
            out.append(pd.DataFrame({"region": region, "day_idx": q["day_idx"], "t_ref": q["tmax_normal"]}))
        out = pd.concat(out, ignore_index=True)
        assert out["t_ref"].notna().all()
        return out
    raise ValueError(m)


# ==============================================================================================================
# 10. 평상시 날과 분할표
#   예측 성능은 팀 모델링(code/modeling.py, 05 노트북)으로 본다
# ==============================================================================================================
def normal_days(dx: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """
    평상시 날(이상기상도 공휴일도 아닌 날)을 표시함
    입력: dx 일 설명 변수(day_x_table, 지역 × 날, any_ev 열 0/1) / cal 달력(184일)
    출력: 표 (지역 × 날, 2 × 184행) — region, day_idx, normal(참·거짓)
    알고리즘
    1. 달력의 공휴일을 붙임
    2. normal = any_ev(model_events 중 하나라도)가 0이고 공휴일이 아님
    """
    d = dx[["region", "day_idx", "any_ev"]].merge(cal[["day_idx", "is_holiday"]], on="day_idx")
    d["normal"] = d["any_ev"].eq(0) & ~d["is_holiday"].astype(bool)
    return d[["region", "day_idx", "normal"]]


def split_table(cfg: dict) -> pd.DataFrame:
    """
    팀 공유용 분할표를 만듦: 날짜마다 성능평가에서 어느 겹(강남·춘천) 또는 학습·시험(경기)에 드는지
    입력: cfg 설정(evaluation.cv_scheme·cv_block, gyeonggi.period.holdout)
    출력: 표 (자료 × 날 행, 강남·춘천 184일 + 경기 736일) — data, date(YYYY-MM-DD), year, dow(월~일), week_start(그 주 월요일),
       cv_fold(강남·춘천만, 1~27), holdout(경기만, 학습·시험)
    알고리즘
    1. 교차검증이 한 주씩 빼기(주 블록)인지 확인함
    2. 강남·춘천: cv_fold = calendar_build의 week + 1 (월요일 시작 주가 한 겹, 두 지역이 같은 분할, k번째 겹에서 시험)
    3. 경기: gg_calendar의 연도가 train_years면 학습, test_years면 시험 (어디에도 들지 않으면 오류)
    4. 연도, 요일 이름, 그 주의 월요일(겹 또는 주 단위 부트스트랩 묶음)을 붙이고 날짜를 글자로 바꿈 (팀 공유 표가 cv_fold·holdout 열을 만들 때 씀)
    """
    assert get(cfg, "evaluation.cv_scheme") == "leave_one_block_out" and get(cfg, "evaluation.cv_block") == "week"
    c = calendar_build(cfg)
    a = pd.DataFrame({"data": "강남·춘천", "date": c["date"], "cv_fold": (c["week"] + 1).astype("Int64"), "holdout": None})
    g = gg_calendar(cfg)
    ho = get(cfg, "gyeonggi.period.holdout")
    role = np.select([g["year"].isin(ho["train_years"]), g["year"].isin(ho["test_years"])], ["학습", "시험"], default="")
    assert (role != "").all(), "경기 주 분석 기간에 학습·시험 어디에도 들지 않는 해가 있음"
    b = pd.DataFrame({"data": "경기", "date": g["date"], "cv_fold": pd.array([pd.NA] * len(g), dtype="Int64"), "holdout": role})
    t = pd.concat([a, b], ignore_index=True)
    t["year"] = t["date"].dt.year
    t["dow"] = np.array(list("월화수목금토일"))[t["date"].dt.dayofweek.to_numpy()]
    t["week_start"] = t["date"] - pd.to_timedelta(t["date"].dt.dayofweek, unit="D")
    for k in ("date", "week_start"):
        t[k] = t[k].dt.strftime("%Y-%m-%d")
    return t[["data", "date", "year", "dow", "week_start", "cv_fold", "holdout"]]


# ==============================================================================================================
# 11. 이상기상 도중 매출이 평소와 달랐던 조합 (이벤트 스터디, 보조)
#   settings.md의 weather.episode(에피소드), baseline(평소 매출), normalization.event_study, screening(조합 수준, 검정, 고르는 기준)을 쓴다.
#   시점 단위는 weather.episode.unit이다: 메인 설정은 하루(day), 민감도 설정 time_unit_slot6h는 6시간 구간(slot6h)
#   1) 에피소드: 같은 이상기상이 이어진 시점 묶음. 앞뒤 window개 시점을 직전·직후로 붙인다
#   2) 평소 매출: 칸마다 같은 요일·같은 시간대의 앞뒤 n_week주 가운데 평상시 시점(이상기상·공휴일이 아닌 시점) 매출의 중앙값
#   3) 평소 대비 차이: log(1 + 매출) − log(1 + 평소 매출). 칸마다 평상시 시점 차이의 중앙값을 0으로 맞춘다
#   4) 칸마다 에피소드별 평균 차이로 단일표본 t검정을 하고, 조합 수준마다 BH 보정한다
#   칸은 03 노트북 1절과 같다(long_panel: 법인·분석 제외 업종 빼고, 10대와 빈 날이 많은 칸(6시간 구간이면 칸 × 시간대) 뺌).
#   결과는 모두 탐색적이다
# ==============================================================================================================
def screening_episodes(cfg: dict, flags: pd.DataFrame) -> pd.DataFrame:
    """
    이상기상 에피소드마다 직전·도중·직후 시점(날 또는 6시간 구간)을 냄
    입력: cfg 설정(settings.md: weather.episode.events의 use_in_episodes, weather.episode.link, weather.missing.no_row_bucket) /
       flags 이상기상 판정(Weather.flags(weather.episode.unit), 지역 × 날[× 구간], region·day_idx·[slot_idx]·wx_row·이벤트 참·거짓 열)
    출력: 표 (에피소드 × 시점 행) — region, event, episode(지역·이상기상 안에서 1부터), phase("pre" 직전·"during" 도중·"post" 직후),
       day_idx, slot_idx(일 단위면 0)
    알고리즘
    1. 지역마다 기상 행이 있는 시점만 시간 순(day_idx, slot_idx)으로 늘어놓고 순번을 매김 (기상 행이 없는 시점은 순번에서 건너뜀)
    2. use_in_episodes가 참인 이상기상마다, 그 시점이 참이고 앞 gap개 순번이 모두 거짓이면 새 에피소드를 시작함
    3. 에피소드의 첫·마지막 참인 시점 사이를 도중, 그 앞뒤 window개 순번을 직전·직후로 둠 (기간 밖은 뺌)
    4. drop_overlapping_prepost가 참이면 직전·직후 가운데 같은 이상기상이 참인 시점을 뺌
    """
    assert get(cfg, "weather.missing.no_row_bucket") == "not_normal_skip"
    gap = get(cfg, "weather.episode.link.gap")
    window = get(cfg, "weather.episode.link.window")
    drop_overlap = get(cfg, "weather.episode.link.drop_overlapping_prepost")
    events = [name for name, ev in get(cfg, "weather.episode.events").items() if ev.get("use_in_episodes")]
    if "slot_idx" not in flags:
        flags = flags.assign(slot_idx=0)
    rows = []
    for region in flags["region"].unique():
        points = flags[flags["region"].eq(region) & flags["wx_row"]].sort_values(["day_idx", "slot_idx"])
        day_of_position = points["day_idx"].to_numpy()
        slot_of_position = points["slot_idx"].to_numpy()
        n_points = len(points)
        for event in events:
            on = points[event].to_numpy(bool)
            recent_on = np.zeros(n_points, dtype=bool)          # 앞 gap개 순번 가운데 참인 시점이 있는지
            for k in range(1, gap + 1):
                recent_on[k:] |= on[:-k]
            episode_of_position = np.cumsum(on & ~recent_on)
            for episode in np.unique(episode_of_position[on]):
                positions = np.where(on & (episode_of_position == episode))[0]
                start, end = positions.min(), positions.max()
                spans = [("pre", range(start - window, start)), ("during", range(start, end + 1)),
                         ("post", range(end + 1, end + 1 + window))]
                for phase, span in spans:
                    for position in span:
                        if not 0 <= position < n_points:
                            continue
                        if phase != "during" and drop_overlap and on[position]:
                            continue
                        rows.append({"region": region, "event": event, "episode": int(episode), "phase": phase,
                                     "day_idx": int(day_of_position[position]), "slot_idx": int(slot_of_position[position])})
    return pd.DataFrame(rows, columns=["region", "event", "episode", "phase", "day_idx", "slot_idx"])


def screening_residuals(cfg: dict, cal: pd.DataFrame, keys: list[str], flags: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """
    칸 × 시점(날 또는 6시간 구간)마다 평소 매출과 평소 대비 차이를 냄
    입력: cfg 설정(settings.md: weather.episode.unit, baseline, normalization.event_study, card) / cal 달력(184일) /
       keys 칸 키 열 목록(예: region, industry, sex) / flags 이상기상 판정(Weather.flags(weather.episode.unit), any_ev·wx_row 열) /
       rows 카드 행(analysis_rows)
    출력: 표 (칸 × 시점 행) — keys 열, slot_idx(일 단위면 0), day_idx, amount(원, 관측 기간 밖은 빈 값), normal(평상시 시점),
       baseline(평소 매출 원, 참고 시점이 모자라면 빈 값), resid(평소 대비 차이, log 단위, 칸의 평상시 중앙값을 0으로 맞춘 값)
    알고리즘
    1. 평상시 시점 = 이상기상(any_ev)도 공휴일도 아니고 기상 행이 있는 시점
    2. long_panel로 칸 × 시점 매출을 만듦 (10대와 빈 날이 많은 칸(6시간 구간이면 칸 × 시간대) 뺌, 빈 칸은 card.missing_cell_fill대로)
    3. 칸 × 시간대마다 같은 요일 앞뒤 1~n_week주(최대 2 × n_week개 시점) 가운데 평상시이고 매출 값이 있는 시점을 참고 시점으로 모음
    4. 참고 시점이 min_ref개 이상이면 그 매출의 baseline.stat(중앙값)을 평소 매출로 둠
    5. 차이 = log(1 + 매출) − log(1 + 평소 매출)
    6. 칸마다(모든 시간대를 함께) 평상시 시점 차이의 중앙값을 빼서 0으로 맞춤 (평상시 차이가 하나도 없는 칸은 모두 빈 값)
    """
    assert get(cfg, "baseline.method") == "same_dow_same_slot_weeks"
    assert get(cfg, "normalization.event_study") == "log1p_ratio_to_baseline"
    assert get(cfg, "baseline.normal_excludes") == ["any_event", "holiday"]
    assert get(cfg, "baseline.no_normal_resid") == "all_na"
    assert get(cfg, "baseline.center_on_normal_median")
    unit = get(cfg, "weather.episode.unit")
    n_week = get(cfg, "baseline.n_week")
    min_ref = get(cfg, "baseline.min_ref")
    summarize = {"median": np.nanmedian, "mean": np.nanmean}[get(cfg, "baseline.stat")]
    point_keys = ["region", "day_idx"] + (["slot_idx"] if unit == "slot6h" else [])
    points = flags.merge(cal[["day_idx", "is_holiday"]], on="day_idx")
    points["normal"] = ~points["any_ev"] & ~points["is_holiday"] & points["wx_row"]
    cells, _ = long_panel(cfg, cal, keys, points[point_keys + ["normal"]], rows=rows, unit=unit)
    cells["normal"] = cells["normal"].fillna(False).astype(bool)
    series = cells.set_index(keys + ["slot_idx", "day_idx"])          # 같은 시간대끼리 견준다 (일 단위면 slot_idx는 0 하나)
    amount = series["amount"].unstack("day_idx").reindex(columns=cal["day_idx"])
    is_normal = series["normal"].unstack("day_idx").reindex(index=amount.index, columns=cal["day_idx"]).fillna(False).to_numpy(bool)
    values = amount.to_numpy(float)
    normal_values = np.where(is_normal, values, np.nan)          # 평상시 시점의 매출만 참고 값이 된다
    references = []
    for weeks in [w for w in range(-n_week, n_week + 1) if w != 0]:
        shift = 7 * weeks
        reference = np.full_like(values, np.nan)
        if shift > 0:
            reference[:, :-shift] = normal_values[:, shift:]
        else:
            reference[:, -shift:] = normal_values[:, :shift]
        references.append(reference)
    references = np.stack(references)
    n_ref = (~np.isnan(references)).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # 참고 값이 하나도 없는 시점의 경고 (그 자리는 빈 값이 된다)
        baseline = np.where(n_ref >= min_ref, summarize(references, axis=0), np.nan)
        resid = np.log1p(values) - np.log1p(baseline)
    n_series, n_days = values.shape
    out = amount.index.to_frame(index=False).loc[np.repeat(np.arange(n_series), n_days)].reset_index(drop=True)
    out["day_idx"] = np.tile(amount.columns.to_numpy(), n_series)
    out["amount"] = values.reshape(-1)
    out["normal"] = is_normal.reshape(-1)
    out["baseline"] = baseline.reshape(-1)
    normal_resid = pd.Series(resid.reshape(-1)).where(out["normal"])
    center = normal_resid.groupby([out[k] for k in keys]).transform("median")          # 칸의 모든 시간대를 함께 본 중앙값
    out["resid"] = resid.reshape(-1) - center.to_numpy()          # center가 빈 값인 칸은 차이가 모두 빈 값
    return out


def screening_effects(cfg: dict, residuals: pd.DataFrame, episodes: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """
    칸 × 이상기상 × 구간(직전·도중·직후)마다 평소 대비 평균 변화와 t검정 p값을 냄
    입력: cfg 설정(settings.md: screening.test, screening.min_episodes_for_test) / residuals 칸 × 시점 차이(screening_residuals) /
       episodes 에피소드 × 시점(screening_episodes) / keys 칸 키 열 목록(region 포함)
    출력: 표 (칸 × 이상기상 × 구간 행) — keys 열, event, phase, n_episodes(차이가 있는 에피소드 수), effect(log 단위 평균), se,
       p(빈 값 = 검정하지 않음), avg_baseline(에피소드 평균 평소 매출의 평균, 원/시점(일 또는 6시간 구간)), pct·pct_lo·pct_hi(평소 대비 %, 95% 구간)
    알고리즘
    1. 칸 × 시점 차이에 같은 지역·시점의 에피소드 시점을 붙임 (한 시점이 두 에피소드의 직후·직전에 함께 들 수 있음)
    2. 칸 × 이상기상 × 에피소드 × 구간마다 차이와 평소 매출의 평균을 냄 (차이가 모두 빈 값이면 뺌)
    3. 칸 × 이상기상 × 구간마다 에피소드 평균들의 평균, 표준오차(표준편차 / √에피소드 수)를 냄
    4. 에피소드가 min_episodes_for_test개 이상이고 값이 모두 같지 않으면 평균이 0인지 단일표본 t검정(자유도 = 에피소드 수 − 1)
    5. (exp(평균) − 1) × 100 %로 바꾸고, 95% 구간도 같은 t분포로 냄
    """
    assert get(cfg, "screening.test") == "one_sample_t_on_episode_means"
    min_episodes = get(cfg, "screening.min_episodes_for_test")
    joined = residuals.merge(episodes, on=["region", "day_idx", "slot_idx"])
    per_episode = (joined.groupby(keys + ["event", "episode", "phase"], observed=True)
                   .agg(resid=("resid", "mean"), baseline=("baseline", "mean")).reset_index())
    per_episode = per_episode[np.isfinite(per_episode["resid"])]
    effects = (per_episode.groupby(keys + ["event", "phase"], observed=True)
               .agg(n_episodes=("resid", "size"), effect=("resid", "mean"), sd=("resid", "std"), avg_baseline=("baseline", "mean"))
               .reset_index())
    n_episodes = effects["n_episodes"].to_numpy(float)
    dof = np.maximum(n_episodes - 1, 1)
    effects["se"] = effects["sd"] / np.sqrt(n_episodes)
    testable = (n_episodes >= min_episodes) & (effects["sd"] > 0).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        t_value = (effects["effect"] / effects["se"]).to_numpy()
    effects["p"] = np.where(testable, 2 * stats.t.sf(np.abs(t_value), dof), np.nan)
    half_width = stats.t.ppf(0.975, dof) * effects["se"]
    effects["pct"] = (np.exp(effects["effect"]) - 1) * 100
    effects["pct_lo"] = (np.exp(effects["effect"] - half_width) - 1) * 100
    effects["pct_hi"] = (np.exp(effects["effect"] + half_width) - 1) * 100
    return effects.drop(columns="sd")


def screening_all(cfg: dict, cal: pd.DataFrame, W, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    조합 수준마다 칸 × 이상기상 × 구간의 평소 대비 변화를 내고 수준 안에서 BH 보정함
    입력: cfg 설정(settings.md: weather.episode.unit, screening.levels, screening.multiple_testing) / cal 달력(184일) /
       W 기상 표 묶음(Weather, cfg와 같은 설정으로 만든 것) / log 진행 출력 함수
    출력: (결과 표 (수준 × 칸 × 이상기상 × 구간 행) — level, region, industry, sex, age(그 수준에 없는 키는 빈 값), event, phase, n_episodes,
       effect, se, p, q, avg_baseline(원/시점), pct·pct_lo·pct_hi(%), 에피소드 표(screening_episodes))
    알고리즘
    1. weather.episode.unit(day 또는 slot6h) 단위의 이상기상 판정으로 에피소드를 만듦
    2. 분석 대상 업종의 카드 행(analysis_rows)을 한 번 읽음
    3. screening.levels의 수준마다 칸 키로 차이(screening_residuals)와 효과(screening_effects)를 냄
    4. 수준 안의 모든 p값(지역·이상기상·구간 전부)을 BH로 보정해 q를 붙이고 수준 표를 이어 붙임
    """
    unit = get(cfg, "weather.episode.unit")
    assert unit in ("day", "slot6h")
    assert get(W.cfg, "weather.episode.unit") == unit, "W를 cfg와 같은 설정으로 만들어야 한다"
    assert get(cfg, "screening.multiple_testing.method") == "BH"
    flags = W.flags(unit)
    episodes = screening_episodes(cfg, flags)
    rows = analysis_rows(cfg)
    tables = []
    for level, keys in get(cfg, "screening.levels").items():
        started = time.time()
        residuals = screening_residuals(cfg, cal, keys, flags, rows)
        effects = screening_effects(cfg, residuals, episodes, keys)
        effects["q"] = bh(effects["p"].to_numpy())
        tables.append(effects.assign(level=level))
        n_cells = residuals.groupby(keys, observed=True).ngroups
        log(f"  {level}: 칸 {n_cells}개, 결과 {len(effects)}행 ({time.time() - started:.0f}초)")
    columns = ["level", "region", "industry", "sex", "age", "event", "phase", "n_episodes", "effect", "se", "p", "q",
               "avg_baseline", "pct", "pct_lo", "pct_hi"]
    return pd.concat(tables, ignore_index=True).reindex(columns=columns), episodes


def screening_hits(cfg: dict, results: pd.DataFrame, ignore_q: bool = False) -> pd.DataFrame:
    """
    이상기상 도중 매출이 평소와 달랐던 조합을 고름
    입력: cfg 설정(settings.md: screening.hit_levels, screening.hits, screening.multiple_testing.q, weather.episode.events의 role) /
       results 결과 표(screening_all) / ignore_q 참이면 q 기준을 빼고 고름 (기준을 통과한 조합이 없는 지역을 참고로 볼 때)
    출력: 표 (고른 조합 행, q 작은 순) — results 열 그대로
    알고리즘
    1. hit_levels 수준의 hits.phase(도중) 행만 남김
    2. 통제 변수(role = control)인 이상기상은 효과를 해석하지 않으므로 뺌
    3. 에피소드 min_episodes개 이상, 평소 매출 min_avg_baseline_won원(시점당) 이상, q < multiple_testing.q(ignore_q면 빼고), |변화| min_abs_pct% 이상인 행만 남김
    4. q가 작은 순으로 정렬함
    """
    rule = get(cfg, "screening.hits")
    control_events = [name for name, ev in get(cfg, "weather.episode.events").items() if ev.get("role") == "control"]
    keep = results["level"].isin(get(cfg, "screening.hit_levels"))
    keep &= results["phase"].eq(rule["phase"])
    keep &= ~results["event"].isin(control_events)
    keep &= results["n_episodes"].ge(rule["min_episodes"])
    keep &= results["avg_baseline"].ge(rule["min_avg_baseline_won"])
    if not ignore_q:
        keep &= results["q"].lt(get(cfg, "screening.multiple_testing.q"))
    keep &= results["pct"].abs().ge(rule["min_abs_pct"])
    return results[keep].sort_values("q", kind="stable").reset_index(drop=True)


def screening_forest(rows: pd.DataFrame, title: str, subtitle: str = ""):
    """
    조합마다 평소 대비 변화와 95% 구간을 가로 점·선으로 그림
    입력: rows 그릴 행(위에서 아래 순서) — label(줄 이름), pct·pct_lo·pct_hi(평소 대비 %) / title 그림 제목 / subtitle 제목 아래 설명
    출력: matplotlib Figure (줄마다 점 하나, 감소 파랑·증가 빨강, x축 = 평소 대비 변화 %)
    알고리즘
    1. 줄 수에 맞춰 그림 높이를 정함
    2. 줄마다 95% 구간 선과 평균 점을 감소·증가 색으로 그림
    3. 0% 세로선, 줄 이름, 범례(그림에 있는 방향만), 제목을 붙임
    """
    n_rows = len(rows)
    fig, ax = plt.subplots(figsize=(9, 1.6 + 0.26 * n_rows))
    y = np.arange(n_rows)[::-1]                                # 첫 행이 맨 위
    is_down = rows["pct"].to_numpy() < 0
    colors = np.where(is_down, COLORS["down"], COLORS["up"])
    directions = []
    if is_down.any():
        directions.append(("감소", COLORS["down"], "점"))
    if (~is_down).any():
        directions.append(("증가", COLORS["up"], "점"))
    ax.hlines(y, rows["pct_lo"], rows["pct_hi"], colors=colors, lw=1.2)
    ax.scatter(rows["pct"], y, c=colors, s=28, zorder=3)
    ax.axvline(0, color="0.4", lw=0.8)
    ax.set_yticks(y, rows["label"], fontsize=8)
    ax.set_ylim(-0.7, n_rows - 0.3)
    ax.set_xlabel("평소 대비 변화 (%)")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(handles=legend_items(directions), loc="lower right", fontsize=8)
    ax.set_title(title + ("\n" + subtitle if subtitle else ""), fontsize=10, loc="left")
    fig.tight_layout()
    return fig


# ==============================================================================================================
# 13. 상권 추정 (settings.md market_area·flow). 모든 상권 값은 추정이고 탐색적이다
#   1) 배분 묶음: 카드 업종 → 묶음 (KSIC 소분류, 471만 세 묶음). 짝이 되는 점포가 없는 업종은 뺀다
#   2) 상권 추정 매출 = Σ_묶음 (지역 묶음 매출 × 상권의 몫). 몫 = 지역 → 행정동(세세분류 점포 무게와 유동인구 변환) × 행정동 → 상권 조각(같은 점포 무게)
#   3) 연령 비중: 지역 묶음 카드 연령 비중 × (상권 유동인구 연령 비중 ÷ 지역 유동인구 연령 비중), 20대 이상
#   4) 취약도(감소율 %) = Σ 추정 매출 비중 × 연령 비중 × 묶음·연령 효과. 효과는 HGAM에서 온다 (13-2절. 연령대별 차이는 없고, 95% 구간은 부트스트랩)
#   5) 금액 = 상권 추정 일평균 매출 × 감소율, 범위 = 감소율 95% 구간 × 점포당 매출 변동 폭
#   6) 날마다: 상권 추정 매출(실제 기반 배분)과 "이상기상이 없었다면" 매출(HGAM의 반사실, 13-2절)
# ==============================================================================================================
MARKET_AGES = ["20대", "30대", "40대", "50대", "60대 이상"]


def market_bundle_map(cfg: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """
    카드 업종을 배분 묶음에 짝지음
    입력: cfg 설정(market_area.allocation·split_bundles·no_store_card_industries·bundle_scope) / rows 카드 행(analysis_rows, industry·industry_group 열)
    출력: 표 (카드 업종마다 한 행) — industry, industry_group(KSIC 소분류), bundle(배분 묶음, 짝이 되는 점포가 없거나 공통 업종에 넣지 않은 업종은 빈 값)
    알고리즘
    1. 업종마다 KSIC 소분류를 하나 고름
    2. 나눈 묶음(split_bundles, 471 종합 소매업의 세 묶음)에 든 업종은 그 묶음으로, 나머지는 소분류로 둠
    3. 점포가 없는 카드 업종과, 팀 공유 표에서 공통 업종에 넣지 않은 카드 업종(bundle_scope = team_tables)은 빈 값으로 둠
    """
    assert get(cfg, "market_area.allocation") == "dong_then_market_piece"
    assert get(cfg, "market_area.bundle_scope") == "team_tables"
    m = rows.groupby("industry")["industry_group"].first().reset_index()
    split = {i: b for b, v in get(cfg, "market_area.split_bundles").items() for i in v["industries"]}
    no_store = set(get(cfg, "market_area.no_store_card_industries"))
    outside_team = modeling.team_excluded_card_industries()
    assert no_store <= set(m["industry"]) and set(split) <= set(m["industry"]) and outside_team <= set(m["industry"])
    m["bundle"] = [("" if i in no_store or i in outside_team else split.get(i, g)) for i, g in zip(m["industry"], m["industry_group"])]
    return m


def market_store_bundles(cfg: dict, stores: pd.DataFrame) -> pd.DataFrame:
    """
    점포를 배분 묶음에 짝지음
    입력: cfg 설정(market_area.main_snapshot·split_bundles·exclude_store_codes·bundle_scope, ksic.analysis_groups, allocation.gyeonggi_validation.store_ksic11)
       / stores 상가정보 점포 표(전처리 stores06, 점포 × 시점 행)
    출력: 표 (main_snapshot 점포마다 한 행) — 점포 열 + bundle(배분 묶음, 분석 소분류가 아니거나 제외 코드 점포, 공통 업종의 범위 밖 세세분류 점포는 빈 값)
    알고리즘
    1. main_snapshot 점포만 남김
    2. 분석 소분류이고 제외 코드가 아닌 점포만 묶음을 줌
    3. 공통 업종 소분류 가운데 store_ksic11에 있는 것은 그 세세분류 점포만 묶음을 줌 (팀 공유 표·경기 배분 학습과 같은 범위, bundle_scope = team_tables)
    4. 나눈 소분류(471)는 세세분류 코드(store_codes)로, 나머지는 KSIC 소분류로 묶음을 정함
    """
    assert get(cfg, "market_area.bundle_scope") == "team_tables"
    s = stores[stores["snapshot"].eq(get(cfg, "market_area.main_snapshot"))].copy()
    sb = get(cfg, "market_area.split_bundles")
    code2b = {c: b for b, v in sb.items() for c in v["store_codes"]}
    split_groups = {b.split("-")[0] for b in sb}
    team_groups = set(modeling.team_industry_table()["ksic_group"])
    narrowed = {group: set(codes) for group, codes in get(cfg, "allocation.gyeonggi_validation")["store_ksic11"].items() if group in team_groups}
    outside_scope = np.array([group in narrowed and code not in narrowed[group] for group, code in zip(s["ksic_group"], s["ksic11"])], dtype=bool)
    ok = s["ksic_group"].isin(get(cfg, "ksic.analysis_groups")) & ~s["ksic11"].isin(get(cfg, "market_area.exclude_store_codes")) & ~outside_scope
    s["bundle"] = np.where(~ok, "", np.where(s["ksic_group"].isin(split_groups), s["ksic11"].map(code2b).fillna(""), s["ksic_group"]))
    return s


# ---- 시·구 매출을 행정동과 상권으로 나누기 (settings.md allocation 절, 경기 학습은 code/allocation/)
#   1) 지역 → 행정동: 묶음의 KSIC 소분류가 공통 업종이면 경기에서 배운 세세분류 무게와 고른 변환(점포 비중 S, 유동인구 변환 V, 요일 비 R)으로,
#      아니면 점포 수 비중으로 날마다 나눈다 (code/allocation/dong_rule.py, 계산은 팀원의 원본 allocation_core.shares)
#   2) 행정동 → 상권 조각: 같은 세세분류 무게의 점포 점수 비중 (행정동 안에는 정답이 없어 유동인구 변환을 쓰지 않음). 상권에 들지 않는 점포의 몫은 "상권 밖"
#   3) 몫은 단위 × 묶음마다 하나: 날마다의 몫을 그 묶음의 184일 지역 매출로 가중 평균한다
ALLOCATION_DIR = "allocation"                     # dataset/results/allocation/ (code/allocation/의 스크립트가 만든다)
LEARN_DIR = "경기_학습"
_DONG_FLOW_CACHE = {}
_SK_FLOW_CACHE = {}


def allocation_result(*parts: str):
    """
    배분 스크립트(code/allocation/)가 만든 결과 파일의 경로를 냄
    입력: parts 결과 폴더 아래의 경로 조각(글자)
    출력: Path (dataset/results/allocation/...)
    알고리즘
    1. results_dir/allocation에 parts를 이어 붙임
    """
    return paths()["results_dir"].joinpath(ALLOCATION_DIR, *parts)


def _allocation_module():
    """
    배분 규칙 모듈 code/allocation/dong_rule.py(원본 allocation_core.py를 감싼 것)를 불러옴
    입력: 없음
    출력: dong_rule 모듈
    알고리즘
    1. code/allocation 폴더가 sys.path에 없으면 앞에 넣음
    2. dong_rule을 import해 돌려줌
    """
    import sys as _sys
    from pathlib import Path as _Path
    folder = str(_Path(__file__).resolve().parent / "allocation")
    if folder not in _sys.path:
        _sys.path.insert(0, folder)
    import dong_rule
    return dong_rule


def allocation_rules(cfg: dict) -> dict:
    """
    공통 업종(KSIC 소분류)마다 강남·춘천에 쓰는 배분 규칙을 읽음
    입력: cfg 설정(allocation.candidates)
    출력: dict {소분류 코드: {industry, method(고른 후보 이름), spec(후보 dict: family, parameters …), weights(세세분류 → 무게 dict, 무게를 쓰지 않으면 None),
       mean_weight(경기 점포 수로 가중 평균한 무게, 무게를 쓰지 않으면 1)}}
    알고리즘
    1. code/allocation/learn_weights.py가 만든 고른_변환.csv를 읽음 (없으면 오류)
    2. 무게_세세분류.csv(경기 8개 시 모든 날로 배운 무게)를 읽음
    3. 업종마다 고른 후보의 설정을 찾고, 무게를 배우는 후보면 세세분류 무게와 점포 수 가중 평균 무게를 붙임
    """
    choice_path = allocation_result(LEARN_DIR, "고른_변환.csv")
    if not choice_path.exists():
        raise FileNotFoundError(f"{choice_path} 가 없습니다. 먼저 배분 규칙을 배우세요: python run_all.py (또는 code/allocation/의 스크립트를 순서대로)")
    candidates = get(cfg, "allocation.candidates")
    choices = pd.read_csv(choice_path, dtype={"g": str})
    weights = pd.read_csv(allocation_result(LEARN_DIR, "무게_세세분류.csv"), dtype={"g": str, "subtype": str})
    rules = {}
    for row in choices.itertuples(index=False):
        spec = candidates[row.chosen]
        learned = weights[weights["g"].eq(row.g)]
        uses_weights = spec["weights"] == "learned"
        mean_weight = float(np.average(learned["weight"], weights=learned["stores_gyeonggi"])) if uses_weights else 1.0
        rules[row.g] = {"industry": row.industry, "method": row.chosen, "spec": dict(spec),
                        "weights": dict(zip(learned["subtype"], learned["weight"])) if uses_weights else None, "mean_weight": mean_weight}
    return rules


def _sk_flow_points(cfg: dict, file_prefix: str, value_columns: dict, key: str) -> pd.DataFrame:
    """
    강남·춘천의 SK텔레콤 유동인구 파일 한 종류를 격자점마다 읽음 (원자료 01 압축 안에서 바로 읽음)
    입력: cfg 설정(flow.dedup, region.flow_block_prefix) / file_prefix 파일 이름 앞부분 (예: "flow_wkdy_pop_") / value_columns 값 열 이름 → 번호 dict
      / key 번호 열 이름 ("dow" 요일, "hour" 시각)
    출력: 표 (달 × 지역 × 격자점 × 번호 행) — month(YYYYMM), region, x, y(격자점 좌표 m), key 번호, pop(인구 수)
    알고리즘
    1. (원자료 경로, 파일 앞부분)마다 한 번만 계산하고 캐시에 둠
    2. 압축 안의 그 파일을 달마다 읽고 완전히 같은 행을 뺌 (12월 파일은 모든 행이 두 번씩 있음, flow.dedup)
    3. 같은 달·소지역·좌표에 값이 다른 행이 없는지 확인함
    4. 소지역 코드 앞 5자리로 강남·춘천을 정하고 다른 지역은 뺌
    5. 값 열을 긴 표로 펴고 달 × 지역 × 격자점 × 번호마다 합함
    """
    raw_path = paths()["raw"]["card"]
    cache_key = (str(raw_path), file_prefix)
    if cache_key in _SK_FLOW_CACHE:
        return _SK_FLOW_CACHE[cache_key]
    from pathlib import Path as _Path
    from common import zip_files
    assert get(cfg, "flow.dedup") == "drop_exact_duplicate_rows"
    block_prefix_to_region = get(cfg, "region.flow_block_prefix")
    monthly_tables = []
    with zipfile.ZipFile(raw_path) as zip_file:
        files = zip_files(zip_file)
        flow_files = sorted(name for name in files if _Path(name).name.startswith(file_prefix) and name.endswith(".csv"))
        assert flow_files, f"원자료 01에 {file_prefix} 파일이 없다"
        for name in flow_files:
            month_table = pd.read_csv(zip_file.open(files[name]), sep="|", dtype={"STD_YM": str, "BLOCK_CD": str})
            monthly_tables.append(month_table.drop_duplicates())          # 12월 파일은 모든 행이 두 번씩 들어 있다
    wide = pd.concat(monthly_tables, ignore_index=True)
    assert not wide.duplicated(["STD_YM", "BLOCK_CD", "X_COORD", "Y_COORD"]).any(), "같은 달·소지역·좌표에 값이 다른 행이 둘 있다"
    wide["region"] = wide["BLOCK_CD"].str[:5].map(block_prefix_to_region)   # 소지역 코드 앞 5자리 → 강남·춘천
    wide = wide[wide["region"].notna()]
    long = wide.melt(id_vars=["STD_YM", "region", "X_COORD", "Y_COORD"], value_vars=list(value_columns), var_name="column", value_name="pop")
    long[key] = long["column"].map(value_columns)
    long = long.rename(columns={"STD_YM": "month", "X_COORD": "x", "Y_COORD": "y"})
    points = long.groupby(["month", "region", "x", "y", key], as_index=False)["pop"].sum()
    _SK_FLOW_CACHE[cache_key] = points
    return points


def flow_weekday_points(cfg: dict) -> pd.DataFrame:
    """
    강남·춘천의 요일별 유동인구를 격자점마다 읽음 (SK텔레콤 요일별 파일)
    입력: cfg 설정(allocation.gangnam_chuncheon.flow_table·flow_weekday_columns)
    출력: 표 (달 × 지역 × 격자점 × 요일 행) — month(YYYYMM), region, x, y(격자점 좌표 m), dow(0 = 월요일), pop(인구 수)
    알고리즘
    1. _sk_flow_points로 요일별 파일의 일곱 요일 열을 읽음
    """
    rules = get(cfg, "allocation.gangnam_chuncheon")
    return _sk_flow_points(cfg, rules["flow_table"] + "_", rules["flow_weekday_columns"], "dow")


def flow_hour_points(cfg: dict) -> pd.DataFrame:
    """
    강남·춘천의 시각별 유동인구를 격자점마다 읽음 (SK텔레콤 시간대 파일, 0~23시)
    입력: cfg 설정(allocation.gangnam_chuncheon.flow_hour_table·flow_hour_column_prefix)
    출력: 표 (달 × 지역 × 격자점 × 시각 행) — month(YYYYMM), region, x, y(격자점 좌표 m), hour(0~23), pop(그 시각 인구 수)
    알고리즘
    1. 시각 열 이름 = flow_hour_column_prefix + 두 자리 시각 (24개)
    2. _sk_flow_points로 시간대 파일을 읽음
    """
    rules = get(cfg, "allocation.gangnam_chuncheon")
    hours = range(_allocation_module().N_HOURS)
    columns = {f"{rules['flow_hour_column_prefix']}{hour:02d}": hour for hour in hours}
    return _sk_flow_points(cfg, rules["flow_hour_table"] + "_", columns, "hour")

def _points_in_units(cfg: dict, points: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """
    격자점을 그 점이 든 단위(상권 또는 행정동)에 짝지음 (flow.overlay = point_in_market)
    입력: cfg 설정(flow.overlay, market_area.crs) / points 격자점 표(region·x·y 열, 좌표 m) / units 단위 표(market_id·region·geometry_wkt)
    출력: 표 (단위 안 격자점마다 한 행) — region, x, y, market_id
    알고리즘
    1. 격자점을 중복 없이 점 도형으로 만듦
    2. 단위 경계와 공간 결합(within)함
    3. 같은 지역끼리만 남기고, 경계선 위의 점은 한 단위에만 둠
    """
    from shapely import wkt as _wkt
    assert get(cfg, "flow.overlay") == "point_in_market"
    crs = get(cfg, "market_area.crs")
    xy = points[["region", "x", "y"]].drop_duplicates()
    points_geo = gpd.GeoDataFrame(xy, geometry=gpd.points_from_xy(xy["x"], xy["y"]), crs=crs)
    units_geo = gpd.GeoDataFrame(units[["market_id", "region"]].copy(), geometry=units["geometry_wkt"].map(_wkt.loads), crs=crs)
    joined = gpd.sjoin(points_geo, units_geo, predicate="within")
    joined = joined[joined["region_left"].eq(joined["region_right"])].rename(columns={"region_left": "region"})
    return joined[["region", "x", "y", "market_id"]].drop_duplicates(["region", "x", "y"])       # 경계선 위의 점은 한 단위에만


def unit_flow_sum(cfg: dict, units: pd.DataFrame, flow_points: pd.DataFrame, key: str) -> pd.Series:
    """
    단위(상권 또는 행정동) × 달 × 번호(요일·시각)의 유동인구를 냄
    입력: cfg 설정 / units 단위 표(market_id·region·geometry_wkt) / flow_points 격자점 유동인구(flow_weekday_points·flow_hour_points 결과)
      / key 번호 열 이름 ("dow" 또는 "hour")
    출력: Series ((market_id, month, key) 색인 → 인구 수 합)
    알고리즘
    1. _points_in_units로 격자점을 단위에 짝지음
    2. 단위 × 달 × 번호마다 pop을 합함
    """
    inside = flow_points.merge(_points_in_units(cfg, flow_points, units), on=["region", "x", "y"])
    return inside.groupby(["market_id", "month", key])["pop"].sum()

def dong_flow(cfg: dict, dong_units_table: pd.DataFrame) -> dict:
    """
    행정동마다 달마다의 유동인구 재료를 만듦 (지역 → 행정동 배분에 씀)
    입력: cfg 설정(allocation.gangnam_chuncheon.young_ages·adult_ages, allocation.sex_age_groups) / dong_units_table 행정동 단위 표(dong_units 결과, 행정동마다 한 행)
    출력: dict {지역: {"dongs": 행정동 id 목록, "area": 면적 배열 (행정동 수,) m², 달(YYYYMM): {"weekday": 배열 (7요일, 행정동 수),
       "flow_mean": (행정동 수,) 일곱 요일 평균, "hourly": (행정동 수, 24) 시각마다 인구, "age_20_39"·"age_20_59": (행정동 수,) 인구 수,
       "sex_age": (행정동 수, 8) 성·연령 8칸 인구 수}}}
    알고리즘
    1. 행정동 목록이 같으면 캐시를 씀
    2. 요일별 유동인구(flow_weekday_points)와 시각별 유동인구(flow_hour_points)를 50m 격자점이 든 행정동 × 달 × 요일·시각으로 모음
    3. 성·연령 유동인구(전처리 flow_age)를 행정동으로 모아 20~39세·20~59세 합과 성·연령 8칸(sex_age_groups의 [성별, 연령대])을 냄
    4. 지역 × 달마다 요일 행렬, 월평균(일곱 요일 평균), 시각 행렬, 연령 인구를 행정동 순서로 채움 (없는 칸은 0)
    """
    key = tuple(sorted(dong_units_table["market_id"]))
    if key in _DONG_FLOW_CACHE:
        return _DONG_FLOW_CACHE[key]
    rules = get(cfg, "allocation.gangnam_chuncheon")
    sex_age_groups = get(cfg, "allocation.sex_age_groups")
    n_hours = _allocation_module().N_HOURS
    weekday = flow_weekday_points(cfg)
    weekday_by_unit = unit_flow_sum(cfg, dong_units_table, weekday, "dow")
    hour_by_unit = unit_flow_sum(cfg, dong_units_table, flow_hour_points(cfg), "hour")
    age = processed("flow_age")
    age = age[age["region"].isin(dong_units_table["region"].unique())]
    age_points = age.groupby(["month", "region", "x", "y", "sex", "age"], observed=True, as_index=False)["pop"].sum()
    age_inside = age_points.merge(_points_in_units(cfg, age_points, dong_units_table), on=["region", "x", "y"])
    young = age_inside[age_inside["age"].isin(rules["young_ages"])].groupby(["market_id", "month"], observed=True)["pop"].sum()
    adult = age_inside[age_inside["age"].isin(rules["adult_ages"])].groupby(["market_id", "month"], observed=True)["pop"].sum()
    by_sex_age = age_inside.groupby(["market_id", "month", "sex", "age"], observed=True)["pop"].sum()
    out = {}
    for region, units in dong_units_table.groupby("region", sort=False):
        dongs = list(units["market_id"])
        by_region = {"dongs": dongs, "area": units["area_m2"].to_numpy(float)}
        for month in sorted(weekday["month"].unique()):
            matrix = np.array([[weekday_by_unit.get((dong, month, day), 0.0) for dong in dongs] for day in range(7)])
            hourly = np.array([[hour_by_unit.get((dong, month, hour), 0.0) for hour in range(n_hours)] for dong in dongs])
            sex_age = np.array([[by_sex_age.get((dong, month, *group["gangnam_chuncheon"]), 0.0) for group in sex_age_groups.values()]
                                for dong in dongs])
            by_region[month] = {"weekday": matrix, "flow_mean": matrix.mean(axis=0), "hourly": hourly,
                                "age_20_39": np.array([young.get((dong, month), 0.0) for dong in dongs]),
                                "age_20_59": np.array([adult.get((dong, month), 0.0) for dong in dongs]), "sex_age": sex_age}
        out[region] = by_region
    _DONG_FLOW_CACHE[key] = out
    return out

def _bundle_coefficients(rule: dict | None, subtypes: list[str]) -> np.ndarray:
    """
    묶음의 세세분류마다 점포 무게를 냄
    입력: rule 공통 업종 배분 규칙(allocation_rules의 한 값, 없으면 None) / subtypes 세세분류 코드 목록
    출력: 무게 배열 (len(subtypes),)
    알고리즘
    1. 규칙이 없거나 무게를 쓰지 않는 묶음(점포 수만)이면 모두 1
    2. 아니면 배운 무게, 경기에서 배우지 못한 세세분류는 업종 평균 무게
    """
    if rule is None or rule["weights"] is None:
        return np.ones(len(subtypes))
    return np.array([rule["weights"].get(subtype, rule["mean_weight"]) for subtype in subtypes])


def dong_bundle_shares(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, stores_b: pd.DataFrame, dong_stores: pd.DataFrame,
                       dong_units_table: pd.DataFrame) -> pd.DataFrame:
    """
    지역 → 행정동의 묶음 몫을 냄 (184일 지역 매출로 가중 평균한 몫 하나)
    입력: cfg 설정(allocation) / rows 카드 행(analysis_rows) / bmap 카드 업종 → 묶음(market_bundle_map) / stores_b 묶음을 붙인 점포(market_store_bundles) /
       dong_stores 점포 → 행정동(dong_units의 점포 배정, 상가업소번호 → market_id) / dong_units_table 행정동 단위 표
    출력: 표 (지역 × 행정동 × 묶음 행) — region, market_id(행정동), bundle, share(지역 묶음 매출 중 이 행정동 몫, 묶음마다 합 1), n_store(점포 수), method(배분 방법)
    알고리즘
    1. 배분 규칙, 달력, 행정동 유동인구 재료를 준비하고 지역 × 묶음 × 날 매출(원)을 모음
    2. 지역 × 묶음마다 행정동 × 세세분류 점포 수와 세세분류 무게를 만듦 (매출이 없는 묶음은 건너뜀)
    3. 공통 업종이 아니면 무게 준 점포 수 비중을 모든 날에 같게 둠 (reference_method)
    4. 공통 업종이면 달마다 dong_rule.block_static·weekday_ratio로 재료를 만들고 고른 후보의 계열로 daily_shares가 날마다의 몫을 냄
    5. 날마다의 몫을 그 묶음의 날마다 지역 매출로 가중 평균하고(매출 합이 0이면 단순 평균) 합이 1인지 확인함
    """
    rule_module = _allocation_module()
    rules = allocation_rules(cfg)
    cal = calendar_build(cfg)
    months = cal["date"].dt.strftime("%Y%m")
    flow = dong_flow(cfg, dong_units_table)
    daily = rows.merge(bmap[["industry", "bundle"]], on="industry")
    daily = daily[daily["bundle"].ne("")].merge(cal[["date", "day_idx"]], on="date")
    daily = daily.groupby(["region", "bundle", "day_idx"])["amount"].sum()
    stores = stores_b[stores_b["bundle"].ne("")].merge(dong_stores[["상가업소번호", "market_id"]], on="상가업소번호")
    with_sales = set(daily.index.droplevel("day_idx").unique())
    out = []
    for region, in_region in stores.groupby("region", sort=False):
        units = flow[region]
        dongs = units["dongs"]
        for bundle, bundle_stores in in_region.groupby("bundle", sort=True):
            if (region, bundle) not in with_sales:
                continue
            rule = rules.get(bundle.split("-")[0])
            subtypes = sorted(bundle_stores["ksic11"].unique())
            counts = bundle_stores.pivot_table(index="market_id", columns="ksic11", values="상가업소번호", aggfunc="count")
            counts = counts.reindex(index=dongs, columns=subtypes).fillna(0).to_numpy(float)
            coefficients = _bundle_coefficients(rule, subtypes)
            if rule is None:
                share_by_day = np.tile(rule_module.normalize(counts @ coefficients), (len(cal), 1))
                method = get(cfg, "allocation.reference_method")
            else:
                blocks, order = [], []
                for month, in_month in cal.groupby(months, sort=True):
                    material = units[month]
                    static = rule_module.block_static(region, month, counts, coefficients, material["flow_mean"], material["hourly"], units["area"],
                                                      material["age_20_39"], material["age_20_59"], material["sex_age"], dongs)
                    day_of_week = in_month["date"].dt.dayofweek.to_numpy()
                    ratio = rule_module.weekday_ratio(material["weekday"], material["flow_mean"], day_of_week)
                    blocks.append((static, ratio, day_of_week))
                    order.append(in_month["day_idx"].to_numpy())
                share_by_day = np.zeros((len(cal), len(dongs)))
                for day_index, shares in zip(order, rule_module.daily_shares(blocks, rule["spec"])):
                    share_by_day[day_index] = shares
                method = rule["method"]
            sales = daily.loc[(region, bundle)].reindex(cal["day_idx"]).fillna(0).to_numpy(float)
            share = share_by_day.T @ sales / sales.sum() if sales.sum() > 0 else share_by_day.mean(axis=0)
            assert np.isclose(share.sum(), 1.0), (region, bundle)
            out.append(pd.DataFrame({"region": region, "market_id": dongs, "bundle": bundle, "share": share,
                                     "n_store": counts.sum(axis=1), "method": method}))
    return pd.concat(out, ignore_index=True)


def piece_bundle_shares(cfg: dict, stores_b: pd.DataFrame, dong_stores: pd.DataFrame, market_stores: pd.DataFrame) -> pd.DataFrame:
    """
    행정동 → 상권 조각(상권 경계 ∩ 행정동)과 상권 밖의 묶음 몫을 냄
    입력: cfg 설정(allocation.gangnam_chuncheon.outside_label, market_area.main_snapshot) / stores_b 묶음을 붙인 점포 / dong_stores 점포 → 행정동 /
       market_stores 점포 → 상권(전처리 market_stores)
    출력: 표 (행정동 × 상권 조각 × 묶음 행) — region, dong_id, piece_id(행정동|상권), market_id(상권 또는 "상권 밖"), bundle, share_in_dong(행정동 안 몫, 합 1), n_store
    알고리즘
    1. 점포를 행정동코드로 행정동에, 상권 점포 표로 상권에 넣음 (상권에 없으면 "상권 밖")
    2. 묶음마다 세세분류 무게(_bundle_coefficients)로 점포 점수를 매김
    3. 조각마다 점수를 합해 행정동 안에서의 비중을 냄 (행정동 안에는 정답이 없어 유동인구 변환을 쓰지 않음)
    """
    rules = allocation_rules(cfg)
    outside = get(cfg, "allocation.gangnam_chuncheon")["outside_label"]
    snap = get(cfg, "market_area.main_snapshot")
    in_market = market_stores[market_stores["snapshot"].eq(snap) & market_stores["market_id"].ne("")][["상가업소번호", "market_id"]]
    stores = stores_b[stores_b["bundle"].ne("")].merge(dong_stores[["상가업소번호", "market_id"]].rename(columns={"market_id": "dong_id"}), on="상가업소번호")
    stores = stores.merge(in_market, on="상가업소번호", how="left")
    stores["market_id"] = stores["market_id"].fillna(outside)
    stores["piece_id"] = stores["dong_id"] + "|" + stores["market_id"]
    out = []
    for bundle, bundle_stores in stores.groupby("bundle", sort=True):
        rule = rules.get(bundle.split("-")[0])
        subtypes = sorted(bundle_stores["ksic11"].unique())
        weight_of = dict(zip(subtypes, _bundle_coefficients(rule, subtypes)))
        scored = bundle_stores.assign(score=bundle_stores["ksic11"].map(weight_of))
        pieces = scored.groupby(["region", "dong_id", "piece_id", "market_id"], as_index=False).agg(score=("score", "sum"), n_store=("score", "size"))
        pieces["share_in_dong"] = pieces["score"] / pieces.groupby("dong_id")["score"].transform("sum")
        out.append(pieces.assign(bundle=bundle).drop(columns="score"))
    return pd.concat(out, ignore_index=True)


def _region_bundle_table(rows: pd.DataFrame, bmap: pd.DataFrame, stores_b: pd.DataFrame) -> pd.DataFrame:
    """
    지역 × 묶음의 7~12월 매출, 점포 수, 점포당 매출을 냄
    입력: rows 카드 행(analysis_rows) / bmap 카드 업종 → 묶음 / stores_b 묶음을 붙인 점포
    출력: 표 (지역 × 묶음 행) — region, bundle, region_sales(184일 합, 원), region_stores(점포 수), per_store(원/점포, 점포가 없으면 빈 값)
    알고리즘
    1. 카드 행에 묶음을 붙여 지역 × 묶음 매출을 합함 (묶음이 없는 업종은 뺌)
    2. 배분할 카드 업종이 있는 묶음의 점포만 지역 × 묶음으로 셈
    3. 두 표를 합치고 점포당 매출을 계산함
    """
    r = rows.merge(bmap[["industry", "bundle"]], on="industry")
    r = r[r["bundle"].ne("")]
    sales = r.groupby(["region", "bundle"])["amount"].sum().rename("region_sales")
    # 배분할 카드 업종이 없는 점포 묶음(예: 591 영화 제작사. 카드 영화/공연은 짝이 없어 뺌)은 쓰지 않는다
    stores_b = stores_b[stores_b["bundle"].isin(set(bmap["bundle"]) - {""})]
    counts = stores_b.groupby(["region", "bundle"]).size().rename("region_stores")
    reg = pd.concat([sales, counts], axis=1).fillna(0).reset_index()
    reg["per_store"] = reg["region_sales"] / reg["region_stores"].where(reg["region_stores"] > 0)
    return reg


def dong_composition(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, stores_b: pd.DataFrame, dong_stores: pd.DataFrame,
                     dong_units_table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    행정동 × 묶음의 몫과 추정 매출을 냄 (09 노트북의 행정동 층이 씀)
    입력: cfg 설정 / rows 카드 행 / bmap 카드 업종 → 묶음 / stores_b 묶음을 붙인 점포 / dong_stores 점포 → 행정동 / dong_units_table 행정동 단위 표
    출력: (행정동 × 묶음 표 — region, market_id, bundle, share(지역 묶음 매출 중 이 행정동 몫), n_store, method, region_sales·region_stores·per_store,
       est_sales(7~12월 합, 원, 신한카드 결제 기준), share_h1(점포 수 비중, 비교용), est_sales_h1, 지역 × 묶음 표(_region_bundle_table))
    알고리즘
    1. 지역 × 묶음 매출·점포 수 표를 만듦
    2. dong_bundle_shares로 지역 → 행정동 몫을 냄
    3. 점포도 몫도 없는 줄을 뺌
    4. 추정 매출 = 지역 묶음 매출 × 몫, 비교용으로 점포 수 비중과 그 매출을 붙임
    """
    reg = _region_bundle_table(rows, bmap, stores_b)
    stores_b = stores_b[stores_b["bundle"].isin(set(bmap["bundle"]) - {""})]
    shares = dong_bundle_shares(cfg, rows, bmap, stores_b, dong_stores, dong_units_table)
    comp = shares.merge(reg, on=["region", "bundle"], how="left")
    comp = comp[comp["n_store"].gt(0) | comp["share"].gt(1e-9)]
    comp["est_sales"] = comp["region_sales"] * comp["share"]
    comp["share_h1"] = (comp["n_store"] / comp["region_stores"].where(comp["region_stores"] > 0)).fillna(0)
    comp["est_sales_h1"] = comp["region_sales"] * comp["share_h1"]
    return comp.reset_index(drop=True), reg


def market_composition(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, stores_b: pd.DataFrame, mstores: pd.DataFrame,
                       markets: pd.DataFrame, return_pieces: bool = False) -> tuple:
    """
    상권 × 묶음의 점포 수, 몫, 추정 매출을 냄
    입력: cfg 설정(market_area.main_snapshot, allocation.gangnam_chuncheon.outside_label) / rows 카드 행 / bmap 카드 업종 → 묶음 / stores_b 묶음을 붙인 점포 /
       mstores 점포 → 상권(전처리 market_stores) / markets 상권 표(전처리 markets) / return_pieces 참이면 행정동 × 상권 조각 표도 돌려줌
    출력: (상권 × 묶음 표 — market_id, region, bundle, share(지역 묶음 매출 중 이 상권 몫), n_store, region_sales·region_stores·per_store,
       est_sales(7~12월 합, 원, 신한카드 결제 기준), share_h1(상권 점포 수 ÷ 지역 점포 수, 비교용), est_sales_h1, method, 지역 × 묶음 표)
       return_pieces면 셋째로 조각 표 — region, dong_id, market_id, bundle, n_store, share(지역 묶음 매출 중 이 조각 몫), est_sales(원). 상권 밖은 빠짐
    알고리즘
    1. dong_units로 행정동 단위와 점포 배정을 만들고 지역 × 묶음 매출 표를 만듦
    2. 지역 → 행정동 몫(dong_bundle_shares)과 행정동 → 상권 조각 몫(piece_bundle_shares)을 냄
    3. 상권 밖 조각을 빼고 몫 = Σ_행정동 (행정동 몫 × 조각 몫)을 상권 × 묶음으로 합함 (상권 밖 몫은 어느 상권에도 가지 않음)
    4. main_snapshot 상권에 지역 묶음 매출을 붙여 추정 매출 = 지역 묶음 매출 × 몫
    5. 비교용 점포 수 비중·그 매출과 묶음의 배분 방법을 붙임
    6. return_pieces면 조각 표에 지역 묶음 매출을 붙여 조각 추정 매출 = 지역 묶음 매출 × 조각 몫을 냄
    """
    snap = get(cfg, "market_area.main_snapshot")
    dong_units_table, dong_stores = dong_units(cfg, stores_b)
    reg = _region_bundle_table(rows, bmap, stores_b)
    stores_b = stores_b[stores_b["bundle"].isin(set(bmap["bundle"]) - {""})]
    dong_share = dong_bundle_shares(cfg, rows, bmap, stores_b, dong_stores, dong_units_table).rename(columns={"market_id": "dong_id", "share": "dong_share"})
    pieces = piece_bundle_shares(cfg, stores_b, dong_stores, mstores)
    outside = get(cfg, "allocation.gangnam_chuncheon")["outside_label"]
    pieces = pieces[pieces["market_id"].ne(outside)].merge(dong_share[["dong_id", "bundle", "dong_share"]], on=["dong_id", "bundle"])
    pieces["share"] = pieces["dong_share"] * pieces["share_in_dong"]
    by_market = pieces.groupby(["market_id", "region", "bundle"], as_index=False).agg(share=("share", "sum"), n_store=("n_store", "sum"))
    mk = markets[markets["snapshot"].eq(snap)][["market_id", "region"]]
    comp = mk.merge(by_market, on=["market_id", "region"], how="left").merge(reg, on=["region", "bundle"], how="left")
    comp = comp[comp["bundle"].notna()].copy()
    comp["est_sales"] = comp["region_sales"] * comp["share"]
    comp["share_h1"] = (comp["n_store"] / comp["region_stores"].where(comp["region_stores"] > 0)).fillna(0)
    comp["est_sales_h1"] = comp["n_store"] * comp["per_store"].fillna(0)
    method = dong_share.drop_duplicates(["region", "bundle"]).set_index(["region", "bundle"])["method"]
    comp["method"] = [method.get((region, bundle)) for region, bundle in zip(comp["region"], comp["bundle"])]
    if not return_pieces:
        return comp.reset_index(drop=True), reg
    piece_out = pieces[["region", "dong_id", "market_id", "bundle", "n_store", "share"]].merge(reg[["region", "bundle", "region_sales"]], on=["region", "bundle"], how="left")
    piece_out["est_sales"] = piece_out["region_sales"] * piece_out["share"]
    return comp.reset_index(drop=True), reg, piece_out.drop(columns="region_sales").reset_index(drop=True)


def market_piece_table(pieces: pd.DataFrame, labels: dict, dong_names: dict) -> pd.DataFrame:
    """
    상권마다 행정동별 조각의 점포 비중과 매출 몫을 한 표로 만듦 (상권이 행정동 경계에서 나뉘는 모습, 08 노트북 2-1절)
    입력: pieces 행정동 × 상권 × 묶음 조각 표(market_composition(return_pieces=True): n_store 점포 수, est_sales 7~12월 추정 매출 원) /
       labels 상권 화면 이름(web_market_labels 결과 {상권 id: (주 행정동, 번호)}) / dong_names {행정동 id: 이름}
    출력: 표 (상권 × 행정동 행) — region, market_id, name(상권 이름), dong_id, dong(행정동 이름), n_store, store_share(상권 안 점포 비중 0~1),
       est_sales(원), sales_share(상권 안 매출 몫 0~1), n_dongs(점포가 있는 행정동 수), second_share(점포가 둘째로 많은 행정동의 점포 비중 0~1)
    알고리즘
    1. 조각을 상권 × 행정동으로 합함 (묶음을 모두 더함)
    2. 상권 안에서 점포 비중과 매출 몫을 냄
    3. 상권마다 점포가 있는 행정동 수와 둘째로 많은 행정동의 점포 비중을 붙이고, 상권 안에서 점포 비중이 큰 행정동부터 놓음
    """
    piece = pieces.groupby(["region", "market_id", "dong_id"], as_index=False)[["n_store", "est_sales"]].sum()
    total = piece.groupby("market_id")[["n_store", "est_sales"]].transform("sum")
    piece["store_share"] = piece["n_store"] / total["n_store"]
    piece["sales_share"] = piece["est_sales"] / total["est_sales"].where(total["est_sales"] > 0)
    piece["name"] = piece["market_id"].map(lambda market_id: f"{labels[market_id][0]} 상권 {labels[market_id][1]}")
    piece["dong"] = piece["dong_id"].map(dong_names)

    def second_largest(shares: pd.Series) -> float:
        ordered = np.sort(shares.to_numpy())[::-1]
        return float(ordered[1]) if len(ordered) > 1 else 0.0

    piece["n_dongs"] = piece.groupby("market_id")["n_store"].transform(lambda n: int((n > 0).sum()))
    piece["second_share"] = piece.groupby("market_id")["store_share"].transform(second_largest)
    piece = piece.sort_values(["region", "market_id", "store_share"], ascending=[True, True, False], ignore_index=True)
    return piece[["region", "market_id", "name", "dong_id", "dong", "n_store", "store_share", "est_sales", "sales_share", "n_dongs", "second_share"]]


PIECE_EXAMPLE_COLORS = ["#2a78d6", "#e34948", "#3a9a5b"]   # 예시 상권 A·B·C (파랑·빨강·초록)
PIECE_ALPHAS = [0.45, 0.25, 0.12]                          # 상권 안 점포 비중이 큰 행정동의 조각부터 진하게


def _shapes(units: pd.DataFrame, region: str) -> dict:
    """
    단위 표에서 한 지역의 경계를 꺼냄
    입력: units 단위 표(market_id·region·geometry_wkt, market_area.crs m 좌표) / region 지역
    출력: dict {단위 id: shapely 경계}
    알고리즘
    1. 지역이 같은 행만 남기고 WKT를 경계로 읽음
    """
    from shapely import wkt as shapely_wkt
    rows = units[units["region"].eq(region)]
    return {market_id: shapely_wkt.loads(text) for market_id, text in zip(rows["market_id"], rows["geometry_wkt"])}


def _fill(ax, geometry, facecolor, edgecolor="none", linewidth=0.0, zorder=1):
    """
    shapely 경계 하나를 축에 칠함
    입력: ax 축 / geometry 면(Polygon·MultiPolygon) / facecolor·edgecolor 색(RGBA 가능) / linewidth 선 굵기 / zorder 그리는 순서
    출력: 없음 (축에 그림)
    알고리즘
    1. 빈 경계는 건너뛰고 GeoSeries.plot으로 칠함
    """
    if geometry.is_empty:
        return
    gpd.GeoSeries([geometry]).plot(ax=ax, facecolor=facecolor, edgecolor=edgecolor, linewidth=linewidth, zorder=zorder)


def plot_piece_example(ax, region: str, market_ids: list, dong_units_table: pd.DataFrame, markets: pd.DataFrame, piece_table: pd.DataFrame,
                       min_share: float = 0.05):
    """
    예시 상권이 행정동 경계에서 조각으로 나뉘는 모습을 한 축에 그림 (08 노트북 2-1절 그림 1)
    입력: ax 축 / region 지역 / market_ids 예시 상권 id 목록(3개까지) / dong_units_table 행정동 단위 표(dong_units, name·geometry_wkt, m 좌표) /
       markets 상권 표(main_snapshot, geometry_wkt) / piece_table market_piece_table 결과 / min_share 글을 붙일 조각의 최소 점포 비중(0~1)
    출력: 없음 (축에 그림)
    알고리즘
    1. 그림 범위 = 예시 상권 경계를 모두 담는 상자에 가로 70%·세로 35% 여백 (가로 여백은 조각 글자 자리)
    2. 행정동은 흰 바탕에 검은 경계로 그리고 이름을 적음
    3. 예시 상권마다 색 하나: 조각(상권 경계 ∩ 행정동)을 상권 안 점포 비중이 큰 행정동부터 진하게 칠하고 상권 전체 테두리를 그음
    4. min_share 이상인 조각의 글 "행정동 쪽 · 점포 % · 매출 %"를 상권마다 왼쪽·오른쪽 가장자리에 세로로 늘어놓고 조각과 선으로 이음.
       상권 위쪽에 상권 이름을 적고 축척 막대를 그림
    """
    assert len(market_ids) <= len(PIECE_EXAMPLE_COLORS), market_ids
    dongs = _shapes(dong_units_table, region)
    dong_name = dong_units_table.set_index("market_id")["name"]
    market_shapes = _shapes(markets, region)
    union = gpd.GeoSeries([market_shapes[m] for m in market_ids]).total_bounds
    pad_x, pad_y = (union[2] - union[0]) * 0.7, (union[3] - union[1]) * 0.35
    view = (union[0] - pad_x, union[1] - pad_y, union[2] + pad_x, union[3] + pad_y)
    notes = []                                                                    # (상권 순서, 조각 대표점, 글, 색)
    for dong_id, shape in dongs.items():
        _fill(ax, shape, "white", "0.15", 1.6, zorder=1)
    for index, market_id in enumerate(market_ids):
        color = PIECE_EXAMPLE_COLORS[index]
        rows = piece_table[piece_table["market_id"].eq(market_id)].reset_index(drop=True)
        for rank, row in rows.iterrows():
            piece = market_shapes[market_id].intersection(dongs[row["dong_id"]])
            _fill(ax, piece, mpl.colors.to_rgba(color, PIECE_ALPHAS[min(rank, len(PIECE_ALPHAS) - 1)]), zorder=2)
            if row["store_share"] >= min_share and not piece.is_empty:
                notes.append((index, piece.representative_point(), f"{row['dong']} 쪽 · 점포 {row['store_share']:.0%} · 매출 {row['sales_share']:.0%}", color))
        _fill(ax, market_shapes[market_id], "none", color, 2.0, zorder=3)
        bounds = market_shapes[market_id].bounds
        ax.text((bounds[0] + bounds[2]) / 2, bounds[3], rows["name"].iloc[0], ha="center", va="bottom", fontsize=10.5, fontweight="bold",
                color=color, zorder=6, bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
    for index in range(len(market_ids)):                                          # 조각 글: 짝수 번째 상권은 왼쪽, 홀수 번째는 오른쪽 가장자리
        mine = sorted([note for note in notes if note[0] == index], key=lambda note: -note[1].y)
        top, bottom = view[3] - (view[3] - view[1]) * 0.12, view[1] + (view[3] - view[1]) * 0.12
        ys = np.linspace(top, bottom, len(mine) + 2)[1:-1] if len(mine) > 1 else [(top + bottom) / 2]
        left = index % 2 == 0
        x_text = view[0] + (view[2] - view[0]) * 0.02 if left else view[2] - (view[2] - view[0]) * 0.02
        for (_, point, text, color), y in zip(mine, ys):
            ax.annotate(text, xy=(point.x, point.y), xytext=(x_text, y), ha="left" if left else "right", va="center", fontsize=9, color=color, zorder=6,
                        bbox=dict(facecolor="white", edgecolor=color, alpha=0.95, pad=2.5, linewidth=0.7),
                        arrowprops=dict(arrowstyle="-", color=color, linewidth=0.9, shrinkA=0, shrinkB=2))
            ax.plot(point.x, point.y, "o", markersize=3.5, color=color, zorder=6)
    for dong_id, shape in dongs.items():
        _fill(ax, shape, "none", "0.1", 1.8, zorder=4)                           # 행정동 경계를 조각 위에 다시 그음
        point = shape.representative_point()
        if view[0] < point.x < view[2] and view[1] < point.y < view[3]:
            ax.text(point.x, point.y, dong_name[dong_id], ha="center", va="center", fontsize=10, color="0.35", zorder=4)
    ax.set_xlim(view[0], view[2])
    ax.set_ylim(view[1], view[3])
    ax.set_aspect("equal")
    ax.set_axis_off()
    scale_bar(ax)
    ax.set_title(f"{region}: 행정동 경계(검은 선)에서 나뉘는 상권", fontsize=11)


def plot_piece_region(ax, region: str, dong_units_table: pd.DataFrame, markets: pd.DataFrame, piece_table: pd.DataFrame, cross_share: float,
                      frame: str):
    """
    지역 전체에서 행정동 경계에 걸친 상권을 그림 (08 노트북 2-1절 그림 2)
    입력: ax 축 / region 지역 / dong_units_table 행정동 단위 표(dong_units) / markets 상권 표(main_snapshot) / piece_table market_piece_table 결과 /
       cross_share 둘째로 많은 행정동의 점포 비중이 이 값 이상이면 "걸친 상권"(0~1) / frame 그림 범위 "dongs"(모든 행정동) 또는 "markets"(모든 상권)
    출력: 없음 (축에 그림)
    알고리즘
    1. 행정동을 흰 바탕으로 그림
    2. 상권을 걸친 상권(주황)과 거의 한 행정동 안의 상권(회색)으로 칠하고 테두리를 그음
    3. 행정동 경계를 위에 다시 긋고 이름을 적음. 그림 범위를 frame대로 맞추고 축척 막대를 그림
    """
    dongs = _shapes(dong_units_table, region)
    dong_name = dong_units_table.set_index("market_id")["name"]
    market_shapes = _shapes(markets, region)
    second = piece_table.drop_duplicates("market_id").set_index("market_id")["second_share"]
    for shape in dongs.values():
        _fill(ax, shape, "white", "none", 0, zorder=1)
    for market_id, shape in market_shapes.items():
        crossing = second.get(market_id, 0.0) >= cross_share
        color = "#d9822b" if crossing else "#8f9a9e"
        _fill(ax, shape, mpl.colors.to_rgba(color, 0.55 if crossing else 0.35), color, 0.6, zorder=2)
    for dong_id, shape in dongs.items():
        _fill(ax, shape, "none", "0.1", 1.3, zorder=3)
    frame_shapes = list(dongs.values()) if frame == "dongs" else list(market_shapes.values())
    bounds = gpd.GeoSeries(frame_shapes).total_bounds
    pad = max(bounds[2] - bounds[0], bounds[3] - bounds[1]) * 0.04
    view = (bounds[0] - pad, bounds[1] - pad, bounds[2] + pad, bounds[3] + pad)
    for dong_id, shape in dongs.items():
        point = shape.representative_point()
        if view[0] < point.x < view[2] and view[1] < point.y < view[3]:
            ax.text(point.x, point.y, dong_name[dong_id], ha="center", va="center", fontsize=7, color="0.3", zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.6, pad=0.5))
    n_cross = int((second.reindex(list(market_shapes)).fillna(0) >= cross_share).sum())
    handles = [mpl.patches.Patch(facecolor=mpl.colors.to_rgba("#d9822b", 0.55), edgecolor="#d9822b", label=f"행정동 경계에 걸친 상권 ({n_cross}개)"),
               mpl.patches.Patch(facecolor=mpl.colors.to_rgba("#8f9a9e", 0.35), edgecolor="#8f9a9e", label=f"거의 한 행정동 안의 상권 ({len(market_shapes) - n_cross}개)"),
               mpl.lines.Line2D([], [], color="0.1", linewidth=1.3, label="행정동 경계")]
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9)
    ax.set_xlim(view[0], view[2])
    ax.set_ylim(view[1], view[3])
    ax.set_aspect("equal")
    ax.set_axis_off()
    scale_bar(ax)
    ax.set_title(f"{region}: 둘째 행정동에도 점포가 {cross_share:.0%} 이상인 상권(주황)", fontsize=11)


def market_flow_ratio(cfg: dict, markets: pd.DataFrame, flow: pd.DataFrame) -> pd.DataFrame:
    """
    단위(상권·행정동)마다 유동인구 연령 비중 ÷ 지역 유동인구 연령 비중을 냄 (20대 이상, 7~12월 합계)
    입력: cfg 설정(flow.overlay, market_area.crs) / markets 단위 표(market_id·region·geometry_wkt) /
       flow 성·연령 유동인구(전처리 flow_age, 달 × 격자점 × 성 × 연령 행, pop 인구 수)
    출력: 표 (단위 × 연령대 행, 5연령대) — market_id, region, age, ratio(비율, 격자점이 없으면 1), n_points(단위 안 격자점 수)
    알고리즘
    1. 20대 이상 연령과 단위가 있는 지역만 남기고 격자점 × 연령으로 합함
    2. 지역마다 연령 비중을 냄
    3. 격자점을 단위 경계 안에 넣고(within, 같은 지역끼리) 단위마다 연령 비중을 냄
    4. ratio = 단위 연령 비중 ÷ 지역 연령 비중, 격자점이 없는 단위는 1
    """
    from shapely import wkt as _wkt
    assert get(cfg, "flow.overlay") == "point_in_market"
    f = flow[flow["age"].isin(MARKET_AGES) & flow["region"].isin(markets["region"].unique())]
    pts = f.groupby(["region", "x", "y", "age"], observed=True)["pop"].sum().reset_index()
    reg_share = pts.groupby(["region", "age"], observed=True)["pop"].sum()
    reg_share = (reg_share / reg_share.groupby(level="region", observed=True).transform("sum")).rename("reg_share")
    xy = pts[["region", "x", "y"]].drop_duplicates()
    g_pts = gpd.GeoDataFrame(xy, geometry=gpd.points_from_xy(xy["x"], xy["y"]), crs=get(cfg, "market_area.crs"))
    g_mk = gpd.GeoDataFrame(markets[["market_id", "region"]].copy(), geometry=markets["geometry_wkt"].map(_wkt.loads),
                            crs=get(cfg, "market_area.crs"))
    j = gpd.sjoin(g_pts, g_mk, predicate="within")
    j = j[j["region_left"].eq(j["region_right"])][["x", "y", "market_id"]]
    pm = pts.merge(j, on=["x", "y"])
    ms = pm.groupby(["market_id", "age"], observed=True)["pop"].sum()
    ms = (ms / ms.groupby(level="market_id", observed=True).transform("sum")).rename("mk_share").reset_index()
    npt = j.groupby("market_id").size().rename("n_points")
    out = markets[["market_id", "region"]].merge(pd.DataFrame({"age": MARKET_AGES}), how="cross")
    out = out.merge(ms, on=["market_id", "age"], how="left").merge(reg_share.reset_index(), on=["region", "age"], how="left")
    out = out.merge(npt, on="market_id", how="left").fillna({"n_points": 0})
    out["ratio"] = np.where(out["n_points"] > 0, out["mk_share"].fillna(0) / out["reg_share"], 1.0)
    return out[["market_id", "region", "age", "ratio", "n_points"]]


def market_age_weights(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, comp: pd.DataFrame, fr: pd.DataFrame,
                       correct: bool = True) -> pd.DataFrame:
    """
    단위 × 묶음 × 연령 가중치 w를 냄 (flow.age_correction)
    입력: cfg 설정 / rows 카드 행(연령대 포함) / bmap 카드 업종 → 묶음 / comp 단위 × 묶음 구성(market_composition 또는 dong_composition, est_sales 원) /
       fr 연령 비율(market_flow_ratio) / correct 유동인구 연령 보정을 할지(False면 지역 카드 연령 그대로)
    출력: 표 (단위 × 묶음 × 연령대 행) — market_id, region, bundle, age, w(단위 안에서 합 1)
    알고리즘
    1. 지역 × 묶음마다 카드 매출의 연령 비중(20대 이상)을 냄
    2. 연령 비중 × 단위의 유동인구 연령 비율(correct일 때)을 묶음 안에서 합 1로 맞춤
    3. w = 단위 안 묶음 추정 매출 비중 × 보정한 연령 비중
    """
    assert get(cfg, "flow.age_correction") == "card_by_bundle_times_flow_ratio"
    r = rows[rows["age"].isin(MARKET_AGES)].merge(bmap[["industry", "bundle"]], on="industry")
    c = r.groupby(["region", "bundle", "age"])["amount"].sum()
    c = (c / c.groupby(level=["region", "bundle"]).transform("sum")).rename("card_share").reset_index()
    w = comp[["market_id", "region", "bundle", "est_sales"]].merge(c, on=["region", "bundle"])
    w = w.merge(fr[["market_id", "age", "ratio"]], on=["market_id", "age"])
    w["v"] = w["card_share"] * (w["ratio"] if correct else 1.0)
    w["v"] = w["v"] / w.groupby(["market_id", "bundle"])["v"].transform("sum")
    tot = comp.groupby("market_id")["est_sales"].sum().rename("mk_sales")
    w = w.merge(tot, on="market_id")
    w["w"] = w["est_sales"] / w["mk_sales"] * w["v"]
    return w[["market_id", "region", "bundle", "age", "w"]]


def market_rates(cfg: dict, W: pd.DataFrame, eff: pd.DataFrame, draws: dict | None, events: list[str]) -> pd.DataFrame:
    """
    단위(상권·행정동) 감소율(%)과 등급·순위를 시나리오마다 냄
    입력: cfg 설정(market_area.amount_range.effect_ci, market_area.vulnerability) / W 단위 × 묶음 × 연령 가중치(market_age_weights) /
       eff 묶음 × 연령 효과(team_bundle_age_effects, effect %) / draws 효과 추출값 {(지역, 묶음, 연령, 시나리오): 배열 (추출 수,)} 또는 None / events 시나리오 이름 목록
    출력: 표 (단위 × 시나리오 행) — market_id, region, event, rate(감소율 %), lo·hi(95% 구간 %, draws가 없으면 빈 값),
       covered(효과가 있는 가중치 비중), grade(지역 안 분위 등급 1~grades), rank(지역 안 순위)
    알고리즘
    1. 시나리오마다 가중치에 묶음 × 연령 효과를 붙임
    2. 단위마다 효과가 있는 칸만 골라 가중치를 합 1로 맞추고 rate = Σ w × 효과
    3. draws가 있으면 추출값을 같은 가중치로 모아 2.5·97.5% 분위를 구간으로 둠
    4. covered = 효과가 있는 칸의 가중치 합 (단위 추정 매출 중 효과로 설명되는 비중)
    5. 지역 × 시나리오 안에서 rate 순위로 등급(qcut)과 순위를 매김
    """
    ci = get(cfg, "market_area.amount_range")["effect_ci"]
    lo_q, hi_q = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    out = []
    for ev in events:
        e = eff[eff["event"].eq(ev)][["region", "bundle", "age", "effect"]]
        x = W.merge(e, on=["region", "bundle", "age"], how="left")
        for (m, reg), q in x.groupby(["market_id", "region"]):
            k = q[q["effect"].notna()]
            wk = k["w"].to_numpy() / k["w"].sum()
            lo, hi = np.nan, np.nan
            if draws is not None:
                d = wk @ np.stack([draws[(reg, b, a, ev)] for b, a in zip(k["bundle"], k["age"])])
                lo, hi = float(np.percentile(d, lo_q)), float(np.percentile(d, hi_q))
            out.append({"market_id": m, "region": reg, "event": ev, "rate": float(wk @ k["effect"].to_numpy()),
                        "lo": lo, "hi": hi, "covered": float(k["w"].sum())})
    R = pd.DataFrame(out)
    vul = get(cfg, "market_area.vulnerability")
    assert vul["grade_within"] == "region"
    R["grade"] = R.groupby(["region", "event"])["rate"].transform(lambda s: pd.qcut(s.rank(method="first"), vul["grades"], labels=False) + 1)
    R["rank"] = R.groupby(["region", "event"])["rate"].rank(method="first").astype(int)
    return R


def per_store_band(cfg: dict, stores: pd.DataFrame) -> tuple[tuple[float, float], pd.DataFrame]:
    """
    점포당 매출 변동 폭을 냄 (market_area.amount_range)
    입력: cfg 설정(market_area.amount_range.band_quarters·band_pairs·band_quantiles, region.dong_renames, paths.raw.sales_dong) / stores 상가정보 점포 표(전처리 stores06)
    출력: ((하한, 상한) 비율 쌍, 행정동 × 서비스 업종 표 — dong, sales(원), stores(점포 수), ratio(점포당 매출 ÷ 강남 전체 점포당 매출), service)
    알고리즘
    1. 공식 데이터셋 04 추정매출 압축에서 2025년 파일을 읽음
    2. 행정동 코드 변경을 맞추고 강남 main_snapshot 점포(데이터셋 06)의 행정동만 남김
    3. band_pairs 업종마다 행정동 매출 합(band_quarters)과 짝 KSIC 코드 점포 수로 점포당 매출 비율을 냄
    4. 업종을 모아 점포 수 가중 분위(band_quantiles)를 하한·상한으로 둠
    """
    ar = get(cfg, "market_area.amount_range")
    z = zipfile.ZipFile(paths()["dataset_dir"] / get(cfg, "paths.raw")["sales_dong"])
    inner = [i for i in z.infolist() if "2025" in i.filename]
    assert len(inner) == 1
    z2 = zipfile.ZipFile(io.BytesIO(z.read(inner[0])))
    d = pd.read_csv(io.BytesIO(z2.read(z2.infolist()[0])), encoding="cp949",
                    usecols=["기준_년분기_코드", "행정동_코드", "서비스_업종_코드_명", "당월_매출_금액"])
    ren = {x["from_adm_cd8_mois"]: x["to_adm_cd8_mois"] for x in get(cfg, "region.dong_renames")}
    d["dong"] = d["행정동_코드"].astype(str).replace(ren)
    s = stores[stores["snapshot"].eq(get(cfg, "market_area.main_snapshot")) & stores["region"].eq("강남")].copy()
    s["dong"] = s["행정동코드"].astype(str).replace(ren)
    d = d[d["기준_년분기_코드"].isin(ar["band_quarters"]) & d["dong"].isin(s["dong"].unique())]
    rows = []
    for svc, codes in ar["band_pairs"].items():
        sales = d[d["서비스_업종_코드_명"].eq(svc)].groupby("dong")["당월_매출_금액"].sum()
        n = s[s["ksic11"].isin(codes)].groupby("dong").size()
        t = pd.concat([sales.rename("sales"), n.rename("stores")], axis=1).dropna()
        t = t[(t["stores"] > 0) & (t["sales"] > 0)]
        t["ratio"] = (t["sales"] / t["stores"]) / (t["sales"].sum() / t["stores"].sum())
        rows.append(t.reset_index().assign(service=svc))
    T = pd.concat(rows, ignore_index=True)
    o = np.argsort(T["ratio"].to_numpy())
    cw = np.cumsum(T["stores"].to_numpy()[o]) / T["stores"].sum()
    q = [float(T["ratio"].to_numpy()[o][np.searchsorted(cw, p)]) for p in ar["band_quantiles"]]
    return (q[0], q[1]), T


def market_amounts(cfg: dict, comp: pd.DataFrame, R: pd.DataFrame, band: tuple[float, float], n_days: int,
                   event_days: pd.DataFrame) -> pd.DataFrame:
    """
    단위의 이상기상일 하루 매출 변화(원)와 범위, 기간 합계를 냄 (모두 추정, 신한카드 결제·배분 가능 매출 기준)
    입력: cfg 설정 / comp 단위 × 묶음 구성(est_sales 7~12월 합, 원) / R 단위 감소율(market_rates) / band 점포당 매출 변동 폭 (하한, 상한) 비율 /
       n_days 기간 날 수(184) / event_days 지역 × 시나리오 이상기상일 수 표(region, event, n_event_days)
    출력: 표 (단위 × 시나리오 행) — R 열 + est_daily(일평균 추정 매출, 원), n_event_days, change_day·change_day_lo·change_day_hi(하루 변화, 원),
       change_period·change_period_lo·change_period_hi(기간 합계, 원)
    알고리즘
    1. 단위 일평균 추정 매출 = 묶음 추정 매출 합 ÷ n_days
    2. 하루 변화 = 일평균 × 감소율 / 100
    3. 범위 = {감소율 구간 두 끝(빈 값이면 감소율)} × {변동 폭 두 끝} 네 조합의 최소~최대
    4. 기간 합계 = 하루 값 × 그 지역 이상기상일 수
    """
    daily = (comp.groupby(["market_id", "region"])["est_sales"].sum() / n_days).rename("est_daily").reset_index()
    A = R.merge(daily, on=["market_id", "region"]).merge(event_days, on=["region", "event"])
    A["change_day"] = A["est_daily"] * A["rate"] / 100
    rate_ends = (A["lo"].fillna(A["rate"]), A["hi"].fillna(A["rate"]))
    combos = np.stack([A["est_daily"] * b * r / 100 for b in band for r in rate_ends], axis=1)
    A["change_day_lo"], A["change_day_hi"] = combos.min(axis=1), combos.max(axis=1)
    for c in ("change_day", "change_day_lo", "change_day_hi"):
        A[c.replace("day", "period")] = A[c] * A["n_event_days"]
    return A


# ==============================================================================================================
# 13-2. 팀 모형(업종별 HGAM)으로 내는 효과
#   팀 모형 = 04 노트북의 업종별 HGAM (modeling.fit_effect_models. 10개 지역으로 맞추고, 04 노트북이 계수와 부트스트랩 추출값을 저장한다).
#   칸 = 지역 × 분석 업종(공통 업종 하나 = KSIC 소분류 하나). 효과는 강남·춘천 2025년 184일에서 읽는다. 연령대는 없다.
#   계수를 꺼내 쓰지 않고, 날씨 값만 바꿔 두 번 예측한 차이를 쓴다. 이상기상일들의 log 차이를 평균한 뒤 %로 바꾼다.
#     폭염일 = 예측(실제 기온) − 예측(기준 기온), 강수일 = 예측(실제 강수량) − 예측(0mm), 강한 비 = 강수일 효과에 더해지는 몫
#   95% 구간: 부트스트랩 추출값마다 같은 계산을 하고 2.5~97.5% 분위를 쓴다 (team_term_effect_draws)
#   배분 묶음(KSIC 소분류. 종합 소매업은 세 묶음)은 묶음 이름의 소분류 코드로 공통 업종을 찾는다.
#   팀 모형에 없는 것(고습도, 분석 업종 밖의 묶음)은 지어내지 않고 비워 둔다. 모든 결과는 탐색적이다
# ==============================================================================================================
TEAM_TERMS = ["heat", "rain", "rain_strong"]                # 팀 모형으로 낼 수 있는 이상기상 항 (고습도는 팀 모형의 입력에 없다)


def bundle_ksic(bundle: pd.Series) -> pd.Series:
    """
    배분 묶음 이름에서 KSIC 소분류 코드를 꺼냄 ('471-편의점' → '471')
    입력: bundle 묶음 이름 Series
    출력: KSIC 소분류 코드 Series (같은 행)
    알고리즘
    1. "-" 앞부분을 취함
    """
    return bundle.str.split("-").str[0]


def team_effect_model(cfg: dict) -> dict:
    """
    04 노트북이 저장한 업종별 HGAM을 읽고 효과를 읽을 강남·춘천 행(다운스케일링 업종만)을 붙임
    입력: cfg 설정(modeling.datasets, weather.stations, modeling.downscaling_excluded_industries)
    출력: dict — model(modeling.HGAMByIndustry, 공통 업종마다 HGAM 하나와 부트스트랩 계수 추출값), scaler(빈 표, HGAM은 원래 단위),
       train(팀 공유 표의 강남·춘천 2025년 행, 날 × 다운스케일링 업종 × 지역). 07~10 노트북과 웹은 train의 업종만 쓴다
    알고리즘
    1. 팀 공유 표에서 다운스케일링 업종을 읽고 첫 자료(강남·춘천) 행만 남김 (지역이 weather.stations와 같은지 확인)
    2. 업종마다 KSIC 소분류가 하나인지 확인함
    3. 저장한 HGAM을 읽고 다운스케일링 업종이 모두 들어 있는지 확인함 (아니면 04 노트북을 다시 돌리라고 알림)
    4. 빈 스케일러와 함께 묶어 돌려줌
    """
    table = modeling.load_table(cfg, downscaling_only=True)
    dataset = modeling.dataset_names(cfg)[0]
    train = table[table["data"].eq(dataset)].reset_index(drop=True)
    assert set(train["region"]) == set(get(cfg, "weather.stations")), "팀 공유 표의 첫 자료가 강남·춘천이 아니다"
    assert train.groupby("industry")["ksic_group"].nunique().eq(1).all()
    model = modeling.load_effect_models(cfg)
    assert set(train["industry"]) <= set(model.models), "저장한 HGAM에 다운스케일링 업종이 다 없다. 04 노트북을 다시 돌리세요"
    return {"model": model, "scaler": modeling.fit_scaler(train, []), "train": train}


def team_predict(fitted: dict, rows: pd.DataFrame) -> np.ndarray:
    """
    팀 모형(HGAM)으로 log(1 + 매출)을 예측함
    입력: fitted 팀 모형 dict(team_effect_model) / rows 팀 공유 표의 행(날 × 업종 × 지역, 날씨 열을 바꿨을 수 있음)
    출력: 예측 배열 (행 수,), log(1 + 원)
    알고리즘
    1. 스케일러를 적용하고(HGAM은 빈 스케일러라 그대로) model.predict를 부름
    """
    return fitted["model"].predict(modeling.apply_scaler(rows, fitted["scaler"]))


def team_without_events(fitted: dict, rows: pd.DataFrame, t_ref: dict) -> pd.DataFrame:
    """
    이상기상이 없었다면의 날씨로 바꾼 행을 만듦
    입력: fitted 팀 모형 dict(본문에서는 쓰지 않음) / rows 팀 공유 표의 행(날 × 업종 × 지역, heat·rain 0/1, tmax_day ℃, rain_sum_day mm, rain_log) /
       t_ref 지역별 기준 기온(℃)
    출력: 표 (rows와 같은 행) — 폭염일의 tmax_day = 그 지역 기준 기온, 강수일의 rain_sum_day·rain_log = 0
    알고리즘
    1. 행을 복사함
    2. 폭염일의 일최고기온을 그 지역의 기준 기온으로 바꿈
    3. 강수일의 강수량과 log(1 + 강수량)을 0으로 바꿈
    """
    changed = rows.copy()
    on_heat_day = changed["heat"].astype(bool).to_numpy()
    on_rain_day = changed["rain"].astype(bool).to_numpy()
    changed.loc[on_heat_day, "tmax_day"] = changed.loc[on_heat_day, "region"].map(t_ref).astype(float)
    changed.loc[on_rain_day, ["rain_sum_day", "rain_log"]] = 0.0
    return changed


def team_term_effects(cfg: dict, fitted: dict, t_ref: dict) -> pd.DataFrame:
    """
    지역 × 업종마다 폭염일·강수일·강한 비의 팀 모형(HGAM) 효과를 냄
    입력: cfg 설정 / fitted 팀 모형(train = 강남·춘천 날 × 업종 × 지역 행, 184일 × 13업종 × 2지역) / t_ref 지역별 기준 기온(℃)
    출력: 표 (지역 × 업종 × 항, 항 = heat·rain·rain_strong) — region, industry, ksic_group, term, log_effect(log 매출 차이), n_days(그 항의 날 수)
    알고리즘
    1. 행마다 3번 예측: 실제 날씨 / 기온만 기준 기온 / 강수만 0mm
    2. 폭염 변화 = 실제 − 기준 기온 예측, 강수 변화 = 실제 − 0mm 예측
    3. 지역 × 업종마다 폭염일 평균 → heat, 강수일 평균 → rain
    4. 강한 비 온 강수일 평균 − 강수일 평균 → rain_strong (강수일 효과에 더해지는 몫)
    5. 그 항의 날이 없는 칸은 줄 없음
    """
    rows = fitted["train"]
    with_actual = team_predict(fitted, rows)
    at_reference_temp = team_predict(fitted, rows.assign(tmax_day=rows["region"].map(t_ref).astype(float)))
    without_rain = team_predict(fitted, modeling.set_weather(rows, "rain_sum_day", 0.0))
    work = rows[["region", "industry", "ksic_group"]].copy()
    work["heat_change"] = with_actual - at_reference_temp
    work["rain_change"] = with_actual - without_rain
    work["on_heat_day"] = rows["heat"].astype(bool).to_numpy()
    work["on_rain_day"] = rows["rain"].astype(bool).to_numpy()
    work["on_strong_rain_day"] = work["on_rain_day"] & rows["rain_strong"].astype(bool).to_numpy()
    out = []
    for (region, industry, ksic_group), cell in work.groupby(["region", "industry", "ksic_group"], sort=False):
        key = {"region": region, "industry": industry, "ksic_group": str(ksic_group)}
        heat_days, rain_days, strong_days = cell[cell["on_heat_day"]], cell[cell["on_rain_day"]], cell[cell["on_strong_rain_day"]]
        if len(heat_days):
            out.append(key | {"term": "heat", "log_effect": float(heat_days["heat_change"].mean()), "n_days": len(heat_days)})
        if len(rain_days):
            out.append(key | {"term": "rain", "log_effect": float(rain_days["rain_change"].mean()), "n_days": len(rain_days)})
        if len(strong_days):
            extra = float(strong_days["rain_change"].mean() - rain_days["rain_change"].mean())
            out.append(key | {"term": "rain_strong", "log_effect": extra, "n_days": len(strong_days)})
    return pd.DataFrame(out)


def team_term_effect_draws(cfg: dict, fitted: dict, t_ref: dict) -> pd.DataFrame:
    """
    team_term_effects와 같은 효과를 HGAM 부트스트랩 계수 추출값마다 냄
    입력: cfg 설정 / fitted 팀 모형 dict(train = 강남·춘천 날 × 업종 × 지역 행, model에 04 노트북의 계수 추출값) / t_ref 지역별 기준 기온(℃)
    출력: 표 (추출 × 지역 × 업종 × 항 행) — draw, region, industry, ksic_group, term(heat·rain·rain_strong), log_effect(log 매출 차이)
    알고리즘
    1. 추출값마다 날씨 몫(weather_part)을 3번 계산함: 실제 날씨 / 기온만 기준 기온 / 강수만 0mm → 배열 (행 수, 추출 수)
    2. 폭염 변화 = 실제 − 기준 기온, 강수 변화 = 실제 − 0mm
    3. 지역 × 업종마다 추출별로 폭염일 평균 → heat, 강수일 평균 → rain, 강한 비 온 강수일 평균 − 강수일 평균 → rain_strong
    4. 그 항의 날이 없는 칸은 줄 없음
    """
    rows = fitted["train"]
    model = fitted["model"]
    actual = model.weather_part(rows, all_draws=True)
    heat_change = actual - model.weather_part(rows.assign(tmax_day=rows["region"].map(t_ref).astype(float)), all_draws=True)
    rain_change = actual - model.weather_part(modeling.set_weather(rows, "rain_sum_day", 0.0), all_draws=True)
    on_heat = rows["heat"].astype(bool).to_numpy()
    on_rain = rows["rain"].astype(bool).to_numpy()
    on_strong = on_rain & rows["rain_strong"].astype(bool).to_numpy()
    n_draws = actual.shape[1]
    out = []
    for (region, industry, ksic_group), index in rows.groupby(["region", "industry", "ksic_group"], sort=False).indices.items():
        key = {"region": region, "industry": industry, "ksic_group": str(ksic_group)}
        heat_rows, rain_rows, strong_rows = index[on_heat[index]], index[on_rain[index]], index[on_strong[index]]
        if len(heat_rows):
            out.append(pd.DataFrame(key | {"draw": np.arange(n_draws), "term": "heat", "log_effect": heat_change[heat_rows].mean(axis=0)}))
        if len(rain_rows):
            rain_mean = rain_change[rain_rows].mean(axis=0)
            out.append(pd.DataFrame(key | {"draw": np.arange(n_draws), "term": "rain", "log_effect": rain_mean}))
            if len(strong_rows):
                out.append(pd.DataFrame(key | {"draw": np.arange(n_draws), "term": "rain_strong",
                                               "log_effect": rain_change[strong_rows].mean(axis=0) - rain_mean}))
    return pd.concat(out, ignore_index=True)


def team_read_at(cfg: dict, fitted: dict) -> pd.DataFrame:
    """
    정해 둔 읽는 조건에서 칸마다 HGAM 효과(%)를 냄 (modeling.read_at: 기온 30→35℃, 강수 0→10mm)
    입력: cfg 설정(modeling.read_at) / fitted 팀 모형 dict(train = 강남·춘천 날 × 업종 × 지역 행)
    출력: 표 (지역 × 업종 × 읽는 기준 행) — region, industry, read(temp·rain), effect_pct(%)
    알고리즘
    1. 지역 × 업종 칸을 한 행씩 고름
    2. 나머지 날씨를 기온 25℃, 강수 0mm로 두고 바꿀 값만 from·to로 둔 두 행을 만듦 (강수는 log(1 + mm))
    3. 두 행의 날씨 몫 차이를 (exp(차이) − 1) × 100으로 바꿈 (날과 상관없는 값)
    """
    read_at = get(cfg, "modeling.read_at")
    cells = fitted["train"][["region", "industry"]].drop_duplicates().reset_index(drop=True)
    model = fitted["model"]
    out = []
    for read, column, value_from, value_to in [("temp", "tmax_day", read_at["temp"]["from"], read_at["temp"]["to"]),
                                               ("rain", "rain_log", np.log1p(read_at["rain"]["from"]), np.log1p(read_at["rain"]["to"]))]:
        rows_from = cells.assign(tmax_day=25.0, rain_log=0.0)
        rows_to = rows_from.copy()
        rows_from[column] = float(value_from)
        rows_to[column] = float(value_to)
        delta = model.weather_part(rows_to) - model.weather_part(rows_from)
        out.append(cells.assign(read=read, effect_pct=np.expm1(delta) * 100))
    return pd.concat(out, ignore_index=True)


def team_bundle_age_effect_draws(rows: pd.DataFrame, bmap: pd.DataFrame, term_draws: pd.DataFrame, scen: dict) -> dict:
    """
    묶음 × 연령대 × 시나리오 효과(%)의 부트스트랩 추출값을 냄 (team_bundle_age_effects와 같은 짝)
    입력: rows 카드 행(analysis_rows, 연령대 포함) / bmap 카드 업종 → 묶음 / term_draws 항 효과 추출값(team_term_effect_draws, 추출 × 지역 × 업종 × 항, log 단위) /
       scen 시나리오 {이름: [이상기상 항]} (market_area.scenarios)
    출력: dict {(지역, 묶음, 연령대, 시나리오): 효과(%) 배열 (추출 수,)}
    알고리즘
    1. (지역, KSIC 소분류, 항)마다 추출 순서대로 log 효과 배열을 모음
    2. 매출이 있는 지역 × 묶음 × 연령대(20대 이상)를 고름
    3. 묶음 이름의 소분류로 항 효과를 찾아 시나리오의 항을 더하고 (exp(합) − 1) × 100으로 바꿈
    4. 항이 하나라도 없으면 그 짝은 넣지 않음
    """
    by_term = {key: group.sort_values("draw")["log_effect"].to_numpy()
               for key, group in term_draws.groupby(["region", "ksic_group", "term"])}
    sold = rows[rows["age"].isin(MARKET_AGES)].merge(bmap[["industry", "bundle"]], on="industry")
    sold = sold[sold["bundle"].ne("")][["region", "bundle", "age"]].drop_duplicates()
    out = {}
    for cell in sold.itertuples(index=False):
        ksic_group = cell.bundle.split("-")[0]
        for name, terms in scen.items():
            parts = [by_term.get((cell.region, ksic_group, term)) for term in terms]
            if any(part is None for part in parts):
                continue
            out[(cell.region, cell.bundle, cell.age, name)] = np.expm1(np.sum(parts, axis=0)) * 100
    return out


def _team_scenario_pct(log_effect: dict, region: str, ksic_group: str, terms: list[str]):
    """
    시나리오(이상기상 항 목록)의 효과(%)를 냄
    입력: log_effect {(지역, KSIC 소분류, 항): log 효과} / region 지역 / ksic_group KSIC 소분류 코드 / terms 항 이름 목록
    출력: 효과(%) 수, 항이 하나라도 없으면 None
    알고리즘
    1. 항마다 log 효과를 찾고 하나라도 없으면 None
    2. 더한 뒤 (exp(합) − 1) × 100으로 바꿈
    """
    values = [log_effect.get((region, ksic_group, term)) for term in terms]
    if any(value is None for value in values):
        return None
    return float(np.expm1(sum(values)) * 100)


def team_bundle_age_effects(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, term_effects: pd.DataFrame, scen: dict) -> pd.DataFrame:
    """
    묶음 × 연령대 × 시나리오 효과(%)를 냄
    입력: cfg 설정 / rows 카드 행(연령대 포함) / bmap 카드 업종 → 묶음 / term_effects 항 효과(team_term_effects, 지역 × 업종 × 항, log 단위) /
       scen 시나리오 {이름: [이상기상 항]} (market_area.scenarios)
    출력: 표 (지역 × 묶음 × 연령대 × 시나리오 행) — region, bundle, age, event, effect(%), ksic_group
    알고리즘
    1. (지역, KSIC 소분류, 항) → log 효과 사전을 만듦
    2. 매출이 있는 지역 × 묶음 × 연령대(20대 이상)를 정렬해 고르고 묶음 이름에서 소분류를 꺼냄
    3. 시나리오마다 _team_scenario_pct로 효과(%)를 냄 (팀 모형에 연령대가 없어 모든 연령대에 같은 값)
    4. 공통 업종에 없는 묶음과 항이 없는 시나리오는 줄을 두지 않음 (95% 구간용 추출값은 team_bundle_age_effect_draws)
    """
    log_effect = {(r.region, r.ksic_group, r.term): r.log_effect for r in term_effects.itertuples(index=False)}
    sold = rows[rows["age"].isin(MARKET_AGES)].merge(bmap[["industry", "bundle"]], on="industry")
    sold = sold[sold["bundle"].ne("")][["region", "bundle", "age"]].drop_duplicates().sort_values(["region", "bundle", "age"])
    sold["ksic_group"] = bundle_ksic(sold["bundle"])
    out = []
    for cell in sold.itertuples(index=False):
        for name, terms in scen.items():
            effect = _team_scenario_pct(log_effect, cell.region, cell.ksic_group, terms)
            if effect is not None:
                out.append({"region": cell.region, "bundle": cell.bundle, "age": cell.age, "event": name, "effect": effect, "ksic_group": cell.ksic_group})
    return pd.DataFrame(out)


def team_filter_effects(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, term_effects: pd.DataFrame, scen: dict,
                        term_draws: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    업종 묶음·연령대별 지역 효과(%)를 지역 × 웹 업종 묶음 × 연령대 × 시나리오로 냄 (08 노트북 10절)
    입력: cfg 설정(market_area.amount_range.effect_ci) / rows 카드 행 / bmap 카드 업종 → 묶음 / term_effects 항 효과(지역 × 업종 × 항, log 단위) /
       scen 시나리오 {이름: [항]} / term_draws 항 효과 추출값(있으면 95% 구간을 냄)
    출력: 표 (지역 × 묶음("전체" 포함) × 연령대("전체" 포함) × 시나리오 행) — region, group, age, event, effect(%), lo·hi(95% 구간 %, 추출값이 없으면 빈 값),
       coverage(효과가 있는 묶음 매출 비중)
    알고리즘
    1. 추출값이 있으면 (지역, 소분류, 항)마다 추출 배열을 모음
    2. 지역 × 연령대마다 묶음별 매출(원)을 합함 (묶음이 빈 업종, 곧 상권 추정 제외 업종은 뺌)
    3. 시나리오마다 묶음 효과 = 그 묶음이 든 공통 업종의 HGAM 효과 (효과가 없는 묶음은 줄 없음), 구간은 추출값의 분위
    4. "전체" = 효과가 있는 묶음을 매출로 가중 평균한 효과, 추출값도 같은 가중치로 모음, coverage = 그 매출 ÷ 묶음 매출 합
    5. 지역 → 묶음("전체" 먼저) → 연령대("전체" 먼저) → 시나리오(설정 순서)로 정렬함
    """
    ci = get(cfg, "market_area.amount_range")["effect_ci"]
    quantiles = [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100]
    by_term = None
    if term_draws is not None:
        by_term = {key: group.sort_values("draw")["log_effect"].to_numpy() for key, group in term_draws.groupby(["region", "ksic_group", "term"])}

    def draws_of(region, ksic_group, terms):
        """
        한 묶음의 시나리오 효과(%) 추출값을 냄
        입력: region 지역 / ksic_group KSIC 소분류 코드 / terms 시나리오의 항 목록
        출력: 효과(%) 배열 (추출 수,), 추출값이 없거나 항이 하나라도 없으면 None
        알고리즘
        1. 항마다 추출 배열을 찾아 더하고 (exp(합) − 1) × 100으로 바꿈
        """
        if by_term is None:
            return None
        parts = [by_term.get((region, ksic_group, term)) for term in terms]
        return None if any(part is None for part in parts) else np.expm1(np.sum(parts, axis=0)) * 100

    def interval(values):
        """
        추출값에서 95% 구간을 냄
        입력: values 효과(%) 추출 배열 (추출 수,) 또는 None
        출력: (하한, 상한) %, values가 None이면 (빈 값, 빈 값)
        알고리즘
        1. effect_ci 양 끝 분위를 계산함
        """
        return (np.nan, np.nan) if values is None else tuple(np.percentile(values, quantiles))

    log_effect = {(r.region, r.ksic_group, r.term): r.log_effect for r in term_effects.itertuples(index=False)}
    sold = rows.merge(bmap[["industry", "bundle"]], on="industry")
    sold = sold[sold["bundle"].ne("")]
    out = []
    for region, in_region in sold.groupby("region"):
        for age in ["전체"] + MARKET_AGES:
            sales = (in_region if age == "전체" else in_region[in_region["age"].eq(age)]).groupby("bundle")["amount"].sum().astype(float)
            for name, terms in scen.items():
                effects = {bundle: _team_scenario_pct(log_effect, region, bundle.split("-")[0], terms) for bundle in sales.index}
                effects = {bundle: effect for bundle, effect in effects.items() if effect is not None}
                if not effects:
                    continue
                bundle_draws = {bundle: draws_of(region, bundle.split("-")[0], terms) for bundle in effects}
                for bundle, effect in effects.items():
                    lo, hi = interval(bundle_draws[bundle])
                    out.append({"region": region, "group": bundle, "age": age, "event": name, "effect": effect, "lo": lo, "hi": hi,
                                "coverage": 1.0})
                covered = sales[list(effects)]
                weights = (covered / covered.sum()).to_numpy()
                whole_draws = None if by_term is None else weights @ np.stack([bundle_draws[bundle] for bundle in covered.index])
                lo, hi = interval(whole_draws)
                out.append({"region": region, "group": "전체", "age": age, "event": name,
                            "effect": float((covered * pd.Series(effects)).sum() / covered.sum()), "lo": lo, "hi": hi,
                            "coverage": float(covered.sum() / sales.sum())})
    table = pd.DataFrame(out)
    # 줄 순서: 지역 → 묶음("전체"가 먼저) → 연령대("전체"가 먼저) → 시나리오(설정에 적힌 순서)
    table["is_bundle"] = table["group"].ne("전체")
    table["age_order"] = table["age"].map({age: position for position, age in enumerate(["전체"] + MARKET_AGES)})
    table["event_order"] = table["event"].map({name: position for position, name in enumerate(scen)})
    table = table.sort_values(["region", "is_bundle", "group", "age_order", "event_order"], kind="stable")
    return table.drop(columns=["is_bundle", "age_order", "event_order"]).reset_index(drop=True)


def team_counterfactual(cfg: dict, fitted: dict, t_ref: dict) -> pd.DataFrame:
    """
    지역 × 공통 업종 × 날의 실제 매출, 팀 모형 적합값, 이상기상이 없었다면의 값을 냄
    입력: cfg 설정 / fitted 팀 모형 dict(train = 강남·춘천 날 × 업종 × 지역 행) / t_ref 지역별 기준 기온(℃)
    출력: 표 (지역 × 업종 × 날 행, train과 같은 행) — cell, region, industry(공통 업종), ksic_group, day_idx(분석 달력 0~183),
       amount(실제, 원), fit(적합값, 원), cf(반사실, 원)
    알고리즘
    1. 실제 날씨로 log(1 + 매출)을 예측함
    2. team_without_events로 폭염일 기온을 기준 기온, 강수일 강수량을 0mm로 바꿔 예측함
    3. 날짜를 분석 달력의 day_idx로 바꿈 (기간 밖 날이 있으면 오류)
    4. 금액 = exp(예측) − 1, 0보다 작으면 0 (팀 모델링과 같이 보정하지 않음)
    """
    rows = fitted["train"]
    fit_log = team_predict(fitted, rows)
    cf_log = team_predict(fitted, team_without_events(fitted, rows, t_ref))
    out = rows[["cell", "region", "industry", "ksic_group", "amount"]].copy()
    out["ksic_group"] = out["ksic_group"].astype(str)
    day_of_date = calendar_build(cfg).set_index("date")["day_idx"]          # 날 번호는 분석 달력(184일)의 것으로 맞춘다
    out.insert(4, "day_idx", rows["date"].map(day_of_date).to_numpy())
    assert out["day_idx"].notna().all(), "팀 공유 표에 분석 기간 밖의 날이 있다"
    out["day_idx"] = out["day_idx"].astype(int)
    out["fit"] = np.maximum(np.expm1(fit_log), 0.0)
    out["cf"] = np.maximum(np.expm1(cf_log), 0.0)
    return out.reset_index(drop=True)


def team_market_daily(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, comp: pd.DataFrame, cf: pd.DataFrame,
                      cal: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    날마다 지역·상권 매출선(실제·모형·반사실)을 만듦
    입력: cfg 설정 / rows 카드 행(analysis_rows) / bmap 카드 업종 → 묶음 / comp 상권 × 묶음 구성(share 열) / cf 반사실 표(team_counterfactual, 지역 × 업종 × 날) /
       cal 달력(184일)
    출력: (지역 표 (지역 × 날) — region, day_idx, amount(실제), fit(모형), cf(반사실), date, 상권 표 (상권 × 날) — market_id, region, day_idx, amount, cf, date). 금액은 원
    알고리즘
    1. 지역 × 날 실제 매출(분석 업종 전체)과 공통 업종의 실제·적합·반사실 합을 모음
    2. 공통 업종 밖 업종의 실제 매출 = 전체 − 공통 업종 실제 (음수가 아닌지 확인)
    3. 지역 모형 = 바깥 실제 + 공통 업종 적합, 지역 반사실 = 바깥 실제 + 공통 업종 반사실
    4. 지역 × 묶음 × 날 실제 매출에 그 묶음이 든 공통 업종의 비 (1 + 반사실)/(1 + 적합)을 곱해 묶음 반사실을 만듦 (공통 업종에 없는 묶음은 비 1)
    5. 상권 몫(share) × 묶음 값을 상권 × 날로 합하고 날짜를 붙임
    """
    daily = rows.merge(cal[["date", "day_idx"]], on="date")
    total = daily.groupby(["region", "day_idx"])["amount"].sum().rename("amount").reset_index()
    modelled = cf.groupby(["region", "day_idx"])[["amount", "fit", "cf"]].sum().add_prefix("team_").reset_index()
    region_line = total.merge(modelled, on=["region", "day_idx"], how="left").fillna({"team_amount": 0.0, "team_fit": 0.0, "team_cf": 0.0})
    outside = region_line["amount"] - region_line["team_amount"]            # 공통 업종 밖 업종의 실제 매출
    assert (outside > -1e-6 * region_line["amount"].max()).all(), "공통 업종의 매출이 지역 전체보다 큰 날이 있다"
    region_line["fit"] = outside + region_line["team_fit"]
    region_line["cf"] = outside + region_line["team_cf"]
    region_line = region_line[["region", "day_idx", "amount", "fit", "cf"]]
    by_bundle = daily.merge(bmap[["industry", "bundle"]], on="industry")
    by_bundle = by_bundle[by_bundle["bundle"].ne("")].groupby(["region", "bundle", "day_idx"])["amount"].sum().reset_index()
    by_bundle["ksic_group"] = bundle_ksic(by_bundle["bundle"])
    ratio = cf[["region", "ksic_group", "day_idx"]].assign(ratio=(1.0 + cf["cf"]) / (1.0 + cf["fit"]))
    by_bundle = by_bundle.merge(ratio, on=["region", "ksic_group", "day_idx"], how="left").fillna({"ratio": 1.0})
    by_bundle["cf"] = by_bundle["amount"] * by_bundle["ratio"]
    market = comp[["market_id", "region", "bundle", "share"]].merge(by_bundle[["region", "bundle", "day_idx", "amount", "cf"]], on=["region", "bundle"])
    market["amount"], market["cf"] = market["amount"] * market["share"], market["cf"] * market["share"]
    market_line = market.groupby(["market_id", "region", "day_idx"])[["amount", "cf"]].sum().reset_index()
    return region_line.merge(cal[["day_idx", "date"]], on="day_idx"), market_line.merge(cal[["day_idx", "date"]], on="day_idx")


def team_weather_curves(fitted: dict, variable: str, values: list[float], refs: dict, all_draws: bool = False) -> dict:
    """
    날씨 값 하나만 바꾼 팀 모형의 log 비율을 칸마다 냄 (일최고기온 곡선 또는 일강수량 곡선)
    입력: fitted 팀 모형 dict(train = 강남·춘천 날 × 업종 × 지역 행) / variable "tmax_day"(일최고기온 ℃) 또는 "rain_sum_day"(일강수량 mm) /
       values 격자 값 목록(℃ 또는 mm) / refs 기준값(web_weather_refs: base_temp·obs_min·obs_max ℃, rain_obs_max mm) /
       all_draws 04 노트북의 부트스트랩 추출값마다 낼지(곡선의 95% 구간용)
    출력: dict {(지역, KSIC 소분류): 배열} — 배열 (len(values),), all_draws면 (len(values), 추출 수). 값은 log(1 + 매출) 차이
       (기온 = 예측(그 기온, 0mm) − 예측(기준 기온, 0mm), 일강수량 = 예측(기준 기온, 그 강수량) − 예측(기준 기온, 0mm))
    알고리즘
    1. 칸(지역 × 업종)마다 한 행만 남김 (날씨 몫은 지역·업종·일최고기온·log(1 + 일강수량)으로만 정해짐)
    2. 기준 조건(지역의 기준 기온, 0mm)의 날씨 몫을 냄
    3. 격자 값마다 그 지역의 2025년 관측 범위로 자른 값(기온 obs_min~obs_max, 일강수량 0~rain_obs_max. 끝값에서 멈춤)을 넣고 기준을 뺌
    4. HGAM은 기온 곡선과 강수 곡선을 더하는 꼴이라, 두 곡선을 따로 내고 화면에서 log 비율을 더함
    """
    assert variable in ("tmax_day", "rain_sum_day"), variable
    model = fitted["model"]
    # 1) 칸마다 한 행
    cells = fitted["train"].drop_duplicates(["region", "industry"]).reset_index(drop=True)
    region_of_cell = cells["region"]
    # 2) 기준 조건의 날씨 몫
    reference = cells.assign(tmax_day=region_of_cell.map(refs["base_temp"]).astype(float), rain_sum_day=0.0, rain_log=0.0)
    reference_part = model.weather_part(reference, all_draws=all_draws)
    # 3) 격자 값마다 관측 범위로 자른 값을 넣은 날씨 몫 − 기준
    changes = []
    for value in values:
        if variable == "tmax_day":
            lowest = region_of_cell.map(refs["obs_min"]).to_numpy(float)
            highest = region_of_cell.map(refs["obs_max"]).to_numpy(float)
            at_value = reference.assign(tmax_day=np.clip(float(value), lowest, highest))
        else:
            rain = np.minimum(float(value), region_of_cell.map(refs["rain_obs_max"]).to_numpy(float))
            at_value = reference.assign(rain_sum_day=rain, rain_log=np.log1p(rain))
        changes.append(model.weather_part(at_value, all_draws=all_draws) - reference_part)
    stacked = np.stack(changes)                                  # [격자 값, 칸] 또는 [격자 값, 칸, 추출]
    cell_keys = zip(cells["region"], cells["ksic_group"].astype(str))
    return {key: stacked[:, position] for position, key in enumerate(cell_keys)}


def team_group_curves(rows: pd.DataFrame, bmap: pd.DataFrame, cell_curves: dict) -> dict:
    """
    칸 곡선을 웹 업종 묶음과 지역 "전체"로 펼침
    입력: rows 카드 행 / bmap 카드 업종 → 묶음 / cell_curves 칸별 log 비율(team_weather_curves, {(지역, 소분류): 배열})
    출력: dict {(지역, 웹 업종 묶음 또는 "전체"): 배열} — 배열 모양은 cell_curves와 같음, 값은 log 비율
    알고리즘
    1. 지역 × 묶음 매출(원, 7~12월 합)을 모음
    2. 묶음 = 그 묶음이 든 분석 업종(KSIC 소분류)의 값 (분석 업종 밖 묶음과 상권 추정 제외 업종은 넣지 않음)
    3. 지역 "전체" = log(Σ 묶음 매출 × exp(log 비율) ÷ Σ 묶음 매출) (값이 있는 묶음만. 효과(%)를 매출로 가중 평균한 것과 같음)
    """
    sold = rows.merge(bmap[["industry", "bundle"]], on="industry")
    sales = sold[sold["bundle"].ne("")].groupby(["region", "bundle"])["amount"].sum().astype(float)
    out = {}
    for region, in_region in sales.groupby(level="region"):
        with_curve = {bundle: amount for (_, bundle), amount in in_region.items() if (region, bundle.split("-")[0]) in cell_curves}
        for bundle in with_curve:
            out[(region, bundle)] = cell_curves[(region, bundle.split("-")[0])]
        if with_curve:
            weights = np.array(list(with_curve.values())) / sum(with_curve.values())
            ratios = np.stack([np.exp(out[(region, bundle)]) for bundle in with_curve])      # [묶음, 격자 값(, 추출)]
            out[(region, WEB_ALL)] = np.log(np.tensordot(weights, ratios, axes=1))
    return out


def team_curve_table(cfg: dict, group_curves: dict, group_draws: dict | None, variable: str, values: list[float],
                     refs: dict) -> pd.DataFrame:
    """
    곡선 표를 만듦 (웹페이지 날짜로 보기가 쓰는 지역 × 웹 업종 묶음의 일최고기온·일강수량 반응)
    입력: cfg 설정(market_area.amount_range.effect_ci, web.model_id) / group_curves 지역 × 묶음 log 비율(team_group_curves) /
       group_draws 같은 계산을 추출값마다 한 값(None이면 구간 없음) / variable "tmax_day" 또는 "rain_sum_day" / values 격자 값(℃ 또는 mm) /
       refs 기준값(obs_min·obs_max ℃, rain_obs_max mm)
    출력: 표 (지역 × 묶음 × 격자 값 행) — region, group, variable("temp"·"rain"), x(℃ 또는 mm), log_ratio, ratio(exp(log_ratio)),
       lo·hi(비율의 95% 구간, 추출값이 없으면 빈 값), beyond_fit(2025년 관측 범위 밖이라 값이 끝값에서 멈춤), model_id
    알고리즘
    1. 지역 × 묶음 × 격자 값마다 log 비율과 비율을 적음
    2. 추출값이 있으면 비율의 분위로 구간을 냄
    3. 관측 범위 밖(기온 obs_min 미만·obs_max 초과, 일강수량 rain_obs_max 초과)이면 beyond_fit으로 표시함
    """
    ci = get(cfg, "market_area.amount_range")["effect_ci"]
    quantiles = [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100]
    name = "temp" if variable == "tmax_day" else "rain"
    table = []
    for (region, group), log_ratio in group_curves.items():
        draws = None if group_draws is None else group_draws.get((region, group))
        for position, value in enumerate(values):
            if draws is None:
                low, high = np.nan, np.nan
            else:
                low, high = np.percentile(np.exp(draws[position]), quantiles)
            if variable == "tmax_day":
                beyond = value < refs["obs_min"][region] or value > refs["obs_max"][region]
            else:
                beyond = value > refs["rain_obs_max"][region]
            table.append({"region": region, "group": group, "variable": name, "x": float(value),
                          "log_ratio": float(log_ratio[position]), "ratio": float(np.exp(log_ratio[position])), "lo": low, "hi": high,
                          "beyond_fit": bool(beyond), "model_id": get(cfg, "web.model_id")})
    return pd.DataFrame(table)


# ==============================================================================================================
# 14. 상권 정의 목록과 웹페이지 내보내기
#   상권 정의 목록: 메인(settings.md market_area.method = greedy_cluster, 밀집 중심) 하나
#   웹페이지 데이터: 날짜로 보기 화면 하나가 쓰는 값만 웹페이지 데이터 파일 하나(web/data/data.js)로 모은다.
#     브라우저에서 모형을 다시 맞추지 않는다. 브라우저는 "지역 업종 묶음의 그날 매출 × 행정동·상권의 몫"과
#     "곡선(바꾼 날씨) − 곡선(그날 실제 날씨)"만 계산한다. 금액 단위는 만 원(반올림). 행정동·상권 값은 모두 추정
# ==============================================================================================================
# 분석 결과 폴더 (dataset/results 아래, 노트북 이름과 같음)
# 노트북 순서: 1 EDA(01~03) → 2 모형(04~06) → 활용(07~10)
RESULT_DIRS = {"data": "01_자료_살펴보기", "weather": "02_이상기상_정의", "propositions": "03_이상기상별_매출_영향",
               "effects": "04_효과_모형", "evaluation": "05_예측_성능",
               "sensitivity": "06_예측_성능_점검", "market_def": "07_상권_정의", "market": "08_상권_취약도와_피해_추정",
               "web": "09_웹페이지_데이터_만들기"}
METHOD_KR = {"greedy_cluster": "밀집 중심"}   # 상권 정의의 이름 (밀집 중심 하나)


def rpath(key: str, name: str):
    """
    분석 결과 파일 경로를 냄
    입력: key RESULT_DIRS의 키(노트북 폴더) / name 파일 이름(하위 폴더 포함 가능)
    출력: Path (dataset/results/<노트북 폴더>/<name>)
    알고리즘
    1. results_dir에 노트북 폴더와 name을 이어 붙임
    """
    return paths()["results_dir"] / RESULT_DIRS[key] / name


def market_definitions(cfg: dict) -> dict:
    """
    상권 정의 목록을 만듦 (밀집 중심 greedy_cluster 하나)
    입력: cfg 설정(market_area.method·greedy·min_stores)
    출력: dict {"main": {cfg, label(화면 이름 "밀집 중심"), desc(설명 글), main(참)}}
    알고리즘
    1. market_area.method가 greedy_cluster인지, 민감도 목록에 상권 정의 설정(market_area.*)이 없는지 확인함 (있으면 오류)
    2. 반경·최소 점포 수로 설명 글을 만듦
    """
    m = get(cfg, "market_area.method")
    assert m == "greedy_cluster", m
    assert not any(k.startswith("market_area.") for s in sensitivity().values() for k in s["overrides"]), "민감도 목록에 상권 정의 설정이 있음"
    g = get(cfg, "market_area.greedy")
    ms = " · ".join(f"{r} {v}" for r, v in get(cfg, "market_area.min_stores").items())
    desc = (f"생활밀착 점포 밀집도의 봉우리를 중심으로 정하고, 주변 점포를 {g['max_radius_m']}m 안의 가장 가까운 중심에 묶어 "
            f"점포가 {ms}개 이상인 군집을 상권으로 봄")
    return {"main": {"cfg": cfg, "label": METHOD_KR[m], "desc": desc, "main": True}}


def _jsonable(x):
    """
    JSON으로 쓸 수 있는 값으로 바꿈
    입력: x 값(dict·list·tuple·numpy 수·float·bool 등, 중첩 가능)
    출력: 같은 구조의 파이썬 값 (dict 키는 글자, 실수는 소수 6자리, NaN·inf는 None)
    알고리즘
    1. dict·list·tuple은 안쪽까지 되풀이함
    2. numpy 정수는 int, 실수는 유한하면 6자리 반올림 아니면 None, numpy bool은 bool로 바꿈
    """
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 6)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _records(df: pd.DataFrame, cols: list[str] | None = None, digits: int = 4) -> list[dict]:
    """
    표를 JSON용 행 목록으로 바꿈
    입력: df 표 / cols 남길 열 목록(없으면 모두) / digits 실수 열 반올림 자리 수
    출력: 행마다 dict인 목록 (df 행 수)
    알고리즘
    1. 열을 고르고 실수 열을 digits 자리로 반올림함
    2. 행 목록으로 바꾼 뒤 _jsonable을 적용함
    """
    d = df[cols] if cols else df
    d = d.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(digits)
    return _jsonable(d.to_dict("records"))


def web_model_groups(cfg: dict, bmap: pd.DataFrame, fitted: dict) -> list[str]:
    """
    웹 업종 묶음 목록을 정함 (web.groups = model_industries)
    입력: cfg 설정(web.groups) / bmap 카드 업종 → 묶음(bundles.csv) / fitted 팀 모형(team_effect_model, train의 ksic_group = 분석 업종의 KSIC 소분류)
    출력: 묶음 목록 (이름 순) — KSIC 소분류가 분석 업종에 드는 묶음 (종합 소매업 471은 세 묶음)
    알고리즘
    1. 팀 모형 학습 행의 KSIC 소분류를 모음
    2. 빈 값이 아닌 묶음 가운데 묶음의 소분류(묶음 이름의 "-" 앞)가 그 안에 드는 것만 남김
    """
    assert get(cfg, "web.groups") == "model_industries"
    model_ksic_groups = set(fitted["train"]["ksic_group"].astype(str))
    all_bundles = sorted(set(bmap["bundle"]) - {""})
    return [bundle for bundle in all_bundles if bundle.split("-")[0] in model_ksic_groups]


def web_group_names(cfg: dict, groups: list[str]) -> dict:
    """
    웹 업종 묶음의 화면 이름을 만듦
    입력: cfg 설정(ksic.groups, market_area.split_bundles의 name) / groups 웹 업종 묶음 목록(web_model_groups)
    출력: dict {묶음: 이름} — 소분류 묶음 "코드 공통 업종 이름"(code/team_tables/common_industries.csv), 나눈 471 묶음 "471 종합 소매업: 체인화 편의점" 식
    알고리즘
    1. 나눈 묶음은 소분류 코드의 KSIC 이름 뒤에 split_bundles의 name을 붙임
    2. 나머지 묶음은 소분류 코드 뒤에 공통 업종 이름(실제 범위를 적은 KSIC 이름)을 붙임
    """
    ksic_names = get(cfg, "ksic.groups")
    team_names = modeling.team_industry_table().set_index("ksic_group")["common_name"]
    split = get(cfg, "market_area.split_bundles")
    out = {}
    for b in groups:
        code = b.split("-")[0]
        out[b] = f"{code} {ksic_names[code]}: {split[b]['name']}" if b in split else f"{code} {team_names[code]}"
    return out


def market_set_tables(cfg: dict, key: str, main: bool) -> dict:
    """
    상권 정의 하나의 경계(전처리 결과)와 상권 × 묶음 구성(08 노트북)을 읽음
    입력: cfg 설정(market_area.main_snapshot) / key 상권 정의 이름(main) / main 메인 정의인지(참이어야 함)
    출력: dict — markets(상권 표, main_snapshot), composition(상권 × 묶음: share, n_store 등)
    알고리즘
    1. 메인 정의인지 확인함 (정의는 밀집 중심 하나)
    2. 전처리 markets를 main_snapshot으로 자르고, 08 노트북 결과 폴더의 key/composition.csv를 읽음 (bundle 열은 글자로)
    """
    assert main, key
    snap = get(cfg, "market_area.main_snapshot")
    markets = processed("markets")
    markets = markets[markets["snapshot"].eq(snap)]
    composition = pd.read_csv(rpath("market", f"{key}/composition.csv"), dtype={"bundle": str})
    return {"markets": markets, "composition": composition}


def web_market_labels(cfg: dict, markets: pd.DataFrame, dong_stores: pd.DataFrame, dong_markets: pd.DataFrame) -> dict:
    """
    상권의 화면 이름 "<주 행정동> 상권 <번호>"를 만듦 (settings.md web.market_label. 화면 이름만이고 상권 id·계산은 그대로)
    입력: cfg 설정(web.market_label, market_area.main_snapshot) / markets 상권 표(main 상권 정의, market_id·n_store(센 점포 수)) /
       dong_stores 점포 → 행정동 배정(dong_units, 상가업소번호·market_id) / dong_markets 행정동 단위 표(market_id·name)
    출력: dict {상권 id: (주 행정동 이름, 번호)} — 모든 상권
    알고리즘
    1. 전처리 상권 배정(market_stores)의 main_snapshot 센 점포를 점포 → 행정동 배정과 이어, 상권 × 행정동 센 점포 수를 셈
    2. 주 행정동 = 그 상권의 센 점포가 가장 많이 든 행정동 (같으면 행정동 id 순)
    3. 번호 = 주 행정동이 같은 상권끼리 센 점포 수(n_store)가 많은 순으로 1부터, 같으면 상권 id 순(경계 무게중심의 서 → 동)
    """
    rule = get(cfg, "web.market_label")
    assert rule["main_dong"] == "most_stores" and rule["order"] == "n_store_desc", rule
    snap = get(cfg, "market_area.main_snapshot")
    assigned = processed("market_stores")
    assigned = assigned[assigned["snapshot"].eq(snap) & assigned["counted"] & assigned["market_id"].ne("")]
    dong_of_store = dong_stores.set_index("상가업소번호")["market_id"]
    counts = (assigned.assign(dong_id=assigned["상가업소번호"].map(dong_of_store)).dropna(subset=["dong_id"])
              .groupby(["market_id", "dong_id"]).size().rename("n").reset_index()
              .sort_values(["market_id", "n", "dong_id"], ascending=[True, False, True]))
    main_dong = counts.drop_duplicates("market_id").set_index("market_id")["dong_id"]
    table = markets[["market_id", "n_store"]].assign(dong_id=markets["market_id"].map(main_dong))
    assert table["dong_id"].notna().all(), "센 점포가 행정동에 하나도 들지 않은 상권이 있다"
    table = table.sort_values(["dong_id", "n_store", "market_id"], ascending=[True, False, True])
    table["rank"] = table.groupby("dong_id").cumcount() + 1
    dong_name = dong_markets.set_index("market_id")["name"]
    return {row.market_id: (dong_name[row.dong_id], int(row.rank)) for row in table.itertuples(index=False)}


def web_market_outlines(cfg: dict, markets: pd.DataFrame) -> dict:
    """
    지역 전체 지도에 그릴 상권 테두리를 만듦 (그림용. 상권 몫·상권 조각은 원래 경계로 계산한다)
    입력: cfg 설정(market_area.crs, web.map.overview_outline: close_m·min_part_m2·simplify_m) / markets 상권 표(market_id·geometry_wkt, market_area.crs)
    출력: dict {상권 id: 경위도 GeoJSON geometry}
    알고리즘
    1. 원래 경계(점포마다 둘레 원을 합친 모양)를 close_m(m)만큼 넓혔다가 다시 좁혀 점포 원 사이의 좁은 틈을 메움
    2. min_part_m2(m²)보다 작은 조각과 구멍을 뺌 (가장 큰 조각은 늘 남김)
    3. simplify_m(m)로 단순화하고 경위도로 바꿈
    """
    from shapely import wkt as shapely_wkt
    from shapely.geometry import MultiPolygon, Polygon, mapping
    spec = get(cfg, "web.map.overview_outline")
    shapes = []
    for geometry_wkt in markets["geometry_wkt"]:
        closed = shapely_wkt.loads(geometry_wkt).buffer(spec["close_m"]).buffer(-spec["close_m"])
        parts = sorted(getattr(closed, "geoms", [closed]), key=lambda part: -part.area)
        kept = [Polygon(part.exterior, [hole for hole in part.interiors if Polygon(hole).area >= spec["min_part_m2"]])
                for position, part in enumerate(parts) if position == 0 or part.area >= spec["min_part_m2"]]
        shapes.append(MultiPolygon(kept).simplify(spec["simplify_m"]))
    lonlat = gpd.GeoSeries(shapes, crs=get(cfg, "market_area.crs")).to_crs("EPSG:4326")
    return {market_id: mapping(shape) for market_id, shape in zip(markets["market_id"], lonlat)}


def _web_units(cfg: dict, units: pd.DataFrame, comp: pd.DataFrame, kind: str, labels: dict | None = None) -> dict:
    """
    단위(상권 또는 행정동)의 경계와 업종 묶음 구성을 웹 모양으로 만듦
    입력: cfg 설정(market_area.crs) / units 단위 표(market_id·region·n_store·geometry_wkt, 행정동이면 name) /
       comp 단위 × 묶음 구성(market_id·bundle·share(지역 묶음 매출 중 몫)·n_store) / kind "market" 또는 "dong"(라벨 = 행정동 이름) /
       labels 상권이면 web_market_labels 결과 (라벨 = "<주 행정동> 상권 <번호>")
    출력: dict — markets_geo(경위도 GeoJSON: market_id·region·n_store·label·name·lon·lat(대표점)), market_comp(단위 → 묶음 → n(점포 수)·share)
    알고리즘
    1. 경계를 경위도로 바꾸고 단순화한 뒤 라벨과 대표점 좌표를 붙임
    2. 단위 × 묶음 구성을 사전으로 만듦 (몫은 소수 9자리)
    """
    from shapely import wkt as shapely_wkt
    units = units.reset_index(drop=True)
    geo = gpd.GeoDataFrame(units[["market_id", "region", "n_store"]].copy(), geometry=units["geometry_wkt"].map(shapely_wkt.loads),
                           crs=get(cfg, "market_area.crs")).to_crs("EPSG:4326")
    geo["geometry"] = geo.geometry.simplify(0.00001)
    if kind == "market":
        geo["label"] = geo["market_id"].map(lambda market_id: f"{labels[market_id][0]} 상권 {labels[market_id][1]}")
        geo["name"] = geo["label"]
    else:
        geo["label"] = units["name"]
        geo["name"] = units["name"]
    point = geo.geometry.representative_point()
    geo["lon"] = point.x.round(6)
    geo["lat"] = point.y.round(6)
    market_comp = {unit: {row.bundle: {"n": int(row.n_store), "share": round(float(row.share), 9)} for row in q.itertuples(index=False)}
                   for unit, q in comp.groupby("market_id")}
    return {"markets_geo": json.loads(geo.to_json(drop_id=True)), "market_comp": market_comp}


def _web_curves(cfg: dict, X: dict) -> dict:
    """
    곡선 표를 웹 모양으로 바꿈 (날짜로 보기의 날씨 조작)
    입력: cfg 설정(web.curves, web.model_id, model.gam.heat_effect_reference) / X web_extra 결과(weather_refs, curves, dummy_fields)
    출력: dict — temp_grid(℃)·rain_grid(mm) 격자, base_temp·obs_min·obs_max(지역 → ℃)·rain_obs_max(지역 → mm) 기준값,
       temp·rain = {lr[지역][묶음](격자마다 log 비율)}, temp_slider_step(℃)·rain_slider_step(mm) 슬라이더 간격, rules, model_id
    알고리즘
    1. 곡선 표를 변수(일최고기온·일강수량) × 지역 × 묶음으로 나눠 격자 순서의 log 비율을 모음 (격자가 기준값의 격자와 같은지 확인)
    2. 기준값·슬라이더 간격·규칙·모형 이름(더미면 "dummy")을 붙임
    """
    refs = X["weather_refs"]
    table = X["curves"]
    round5 = lambda v: None if pd.isna(v) else round(float(v), 5)
    out = {"temp_grid": refs["temp_grid"], "rain_grid": refs["rain_grid"], "base_temp": refs["base_temp"], "obs_min": refs["obs_min"],
           "obs_max": refs["obs_max"], "rain_obs_max": refs["rain_obs_max"]}
    for name, grid_key in (("temp", "temp_grid"), ("rain", "rain_grid")):
        log_ratios = {}
        for (region, group), rows in table[table["variable"].eq(name)].groupby(["region", "group"], sort=False):
            rows = rows.sort_values("x")
            assert np.allclose(rows["x"].to_numpy(), refs[grid_key]), (name, region, group)
            log_ratios.setdefault(region, {})[group] = [round5(v) for v in rows["log_ratio"]]
        out[name] = {"lr": log_ratios}
    d = get(cfg, "web.curves")
    out["temp_slider_step"] = d["temp_slider_step"]
    out["rain_slider_step"] = d["rain_grid"]["step"]
    out["rules"] = {"base_temp": d["base_temp"], "heat_effect_reference": get(cfg, "model.gam.heat_effect_reference")}
    out["model_id"] = DUMMY_ID if "curves" in X["dummy_fields"] else get(cfg, "web.model_id")
    return out


def _web_dong_pieces(cfg: dict, pieces: pd.DataFrame, dong_markets: pd.DataFrame, markets: pd.DataFrame, labels: dict) -> dict:
    """
    행정동마다 그 안의 상권 조각 목록을 웹 모양으로 만듦 (날짜로 보기의 행정동 확대 화면)
    입력: cfg 설정(market_area.crs, web.map.min_piece_m2) / pieces 조각 × 묶음 몫(dong_piece_shares) / dong_markets 행정동 단위 표(geometry_wkt) /
       markets 상권 표(main 상권 정의, geometry_wkt) / labels 상권 화면 이름(web_market_labels 결과)
    출력: dict {행정동 id: [{market_id, label(상권 화면 이름), area_m2, n_store(조각 안 묶음 점포 수), lon·lat(조각 대표점 경위도), share{묶음: 지역 묶음 매출 중 몫}}]}
       — 상권 화면 이름 순(주 행정동, 번호)
    알고리즘
    1. 같은 지역의 행정동 경계와 상권 경계가 min_piece_m2 이상 겹치는 조각과, 점포로 몫을 낸 조각(pieces)을 모음
    2. 조각(경계의 겹침, 겹침이 없으면 상권)의 대표점을 경위도로 바꿈 (화면이 라벨을 놓는 곳)
    3. 조각 몫을 붙임 (점포가 없는 조각은 몫이 비어 있음)
    """
    from shapely import wkt as shapely_wkt
    min_area = get(cfg, "web.map")["min_piece_m2"]
    crs = get(cfg, "market_area.crs")
    dong_shapes = {row.market_id: (row.region, shapely_wkt.loads(row.geometry_wkt)) for row in dong_markets.itertuples(index=False)}
    market_shapes = {row.market_id: (row.region, shapely_wkt.loads(row.geometry_wkt)) for row in markets.itertuples(index=False)}
    share_of = {key: dict(zip(rows["bundle"], rows["share"])) for key, rows in pieces.groupby(["dong_id", "market_id"])}
    stores_of = pieces.groupby(["dong_id", "market_id"])["n_store"].sum().to_dict()
    # 1) 겹치는 조각 + 점포로 몫을 낸 조각
    keys = set(share_of)
    for dong_id, (dong_region, dong_shape) in dong_shapes.items():
        for market_id, (market_region, market_shape) in market_shapes.items():
            if market_region == dong_region and dong_shape.intersection(market_shape).area >= min_area:
                keys.add((dong_id, market_id))
    # 2) 대표점
    found = []
    for dong_id, market_id in sorted(keys, key=lambda key: (key[0], labels[key[1]])):
        overlap = dong_shapes[dong_id][1].intersection(market_shapes[market_id][1])
        point = overlap.representative_point() if not overlap.is_empty else market_shapes[market_id][1].representative_point()
        found.append((dong_id, market_id, float(overlap.area), point))
    lonlat = gpd.GeoSeries([point for *_, point in found], crs=crs).to_crs("EPSG:4326")
    # 3) 조각 몫
    out = {}
    for (dong_id, market_id, area, _), point in zip(found, lonlat):
        key = (dong_id, market_id)
        out.setdefault(dong_id, []).append({"market_id": market_id, "label": f"{labels[market_id][0]} 상권 {labels[market_id][1]}", "area_m2": round(area),
                                            "n_store": int(stores_of.get(key, 0)), "lon": round(point.x, 6), "lat": round(point.y, 6),
                                            "share": {bundle: round(float(value), 9) for bundle, value in share_of.get(key, {}).items()}})
    return out


def web_data(cfg: dict, X: dict) -> dict:
    """
    웹페이지 데이터 사전(web/data/data.js의 내용, "날짜로 보기"와 "월 임대료 부담률" 두 탭)을 만듦
    입력: cfg 설정(market_area, web, weather.stations 등) / X web_extra(cfg) 결과(웹 업종 묶음, 행정동 층·상권 조각, 곡선 표, 더미 필드)
    출력: dict (JSON용) — meta(기간·금액 단위 만 원·화면 필드와 모형 이름·재생·지도 설정), days(184일 날짜), regions, groups(웹 업종 묶음 15개),
       weather(지역 → 날마다 일최고기온 ℃·일강수량 mm·1시간 최대 mm·폭염일·강수일·강한 비·쉬는 날 0/1), region_daily(지역 → 묶음 → 날마다 만 원),
       markets(상권 경계·구성·지역 전체 지도용 테두리 outlines), dongs(행정동 경계·구성·상권 조각 pieces), stores(지역 → 점포 경위도 × 10만·행정동 번호), stations, curves,
       rent(월 임대료 부담률 탭의 임대료 표, web_rent)
    알고리즘
    1. 02 노트북 날씨 표로 지역마다 날마다 기온·강수·이상기상·쉬는 날 목록을 만듦
    2. 카드 행 가운데 웹 업종 묶음(X web_groups)에 드는 행만 묶음별 지역 날마다 매출(만 원)로 만듦
    3. 상권 화면 이름(web_market_labels)을 정하고, 상권(08 노트북의 구성)과 행정동(X의 구성)의 경계·구성을 _web_units로,
       지역 전체 지도용 상권 테두리를 web_market_outlines로, 행정동 안 상권 조각을 _web_dong_pieces로 만듦 (구성과 조각 몫은 웹 업종 묶음만)
    4. 상가정보 main_snapshot 점포의 경위도와 행정동 번호(dongs.markets_geo의 순서, 행정동 확대 화면의 점포 점), 지하철·철도역(web_stations), 곡선 표(_web_curves),
       임대료 표(web_rent)를 붙임
    5. 화면 필드와 모형 이름을 적고 _jsonable로 바꿈
    """
    cal = calendar_build(cfg)
    days = cal["date"].dt.strftime("%Y-%m-%d").tolist()
    snap = get(cfg, "market_area.main_snapshot")
    regions = list(get(cfg, "weather.stations"))
    # 1) 날씨 (02 노트북)
    weather_table = pd.read_csv(rpath("weather", "weather_daily.csv"))
    weather = {}
    for region, q in weather_table.sort_values("day_idx").groupby("region"):
        weather[region] = {"tmax": q["tmax_day"].round(1).tolist(), "rain_mm": q["rain_sum_day"].round(1).tolist(),
                           "rain1h": q["rain_max1h_day"].fillna(0).round(1).tolist(),
                           **{k: q[k].astype(int).tolist() for k in ["heat", "rain", "rain_strong", "is_offday"]}}
    # 2) 지역 날마다 실제 매출: 웹 업종 묶음 (만 원)
    bmap = X["bmap"]
    web_groups = X["web_groups"]
    group_names = web_group_names(cfg, web_groups)
    sold = X["rows"].merge(bmap[["industry", "bundle"]], on="industry").merge(cal[["date", "day_idx"]], on="date")
    sold = sold[sold["bundle"].isin(web_groups)]
    region_daily = {}
    for region, in_region in sold.groupby("region"):
        by_group = in_region.groupby(["bundle", "day_idx"])["amount"].sum()
        region_daily[region] = {group: (by_group.loc[group].reindex(range(len(cal)), fill_value=0) / 1e4).round().astype(int).tolist()
                                for group in sorted(in_region["bundle"].unique())}
    # 3) 상권(밀집 중심, 08 노트북)과 행정동 층·상권 조각. 구성과 조각 몫은 웹 업종 묶음만
    definition = market_definitions(cfg)["main"]
    market_tables = market_set_tables(cfg, "main", definition["main"])
    market_comp = market_tables["composition"]
    market_comp = market_comp[market_comp["bundle"].isin(web_groups)]
    dong_comp = X["dong_comp"][X["dong_comp"]["bundle"].isin(web_groups)]
    dong_pieces = X["pieces"][X["pieces"]["bundle"].isin(web_groups)]
    labels = web_market_labels(cfg, market_tables["markets"], X["dong_stores"], X["dong_markets"])
    markets = {"label": get(cfg, "web.market_names")["main"], **_web_units(cfg, market_tables["markets"], market_comp, "market", labels),
               "outlines": web_market_outlines(cfg, market_tables["markets"])}
    dongs = _web_units(cfg, X["dong_markets"], dong_comp, "dong")
    dongs["pieces"] = _web_dong_pieces(cfg, dong_pieces, X["dong_markets"], market_tables["markets"], labels)
    # 4) 점포 경위도 × 10만(정수)과 행정동 번호 (dongs.markets_geo.features의 순서). 행정동 경계에 없는 점포는 −1
    stores_table = processed("stores06")
    stores_table = stores_table[stores_table["snapshot"].eq(snap)].sort_values(["region"], kind="stable").reset_index(drop=True)
    dong_index = {f["properties"]["market_id"]: position for position, f in enumerate(dongs["markets_geo"]["features"])}
    dong_stores = X["dong_stores"]
    assert dong_stores["상가업소번호"].is_unique
    dong_of_store = dong_stores.set_index("상가업소번호")["market_id"]
    stores = {}
    for region, q in stores_table.groupby("region"):
        stores[region] = {"lon": (q["경도"].astype(float) * 1e5).round().astype(int).tolist(),
                          "lat": (q["위도"].astype(float) * 1e5).round().astype(int).tolist(),
                          "dong": [dong_index.get(dong_id, -1) for dong_id in q["상가업소번호"].map(dong_of_store)]}
    curves = _web_curves(cfg, X)
    # 5) 화면 필드와 모형 이름. 더미로 채운 필드는 model_id = "dummy" (화면에 배너)
    mid = get(cfg, "web.model_id")
    dummy = set(X["dummy_fields"])
    fields = [{"key": "curves", "label": "날씨를 바꾼 매출의 비율 (일최고기온·일강수량 곡선, 지역 × 업종 묶음)",
               "model_id": DUMMY_ID if "curves" in dummy else mid, "source": "09 노트북 (08 노트북과 같은 팀 모형으로 기온·일강수량 격자에서 계산)"}]
    return _jsonable({
        "meta": {"period": [days[0], days[-1]], "snapshot": snap, "n_days": len(days), "unit": "만 원",
                 "amount_unit_note": "금액 단위는 신한카드 데이터 레이아웃 문서에 적혀 있지 않아 확인되지 않았습니다 (원으로 가정)",
                 "model_id": mid, "fields": fields, "dummy_fields": sorted(dummy),
                 "generator": "notebooks/09_웹페이지_데이터_만들기.ipynb, code/analysis.py web_extra·web_data",
                 "curve_missing_cells": X["curve_missing_cells"], "date_view": get(cfg, "web.date_view"), "map": get(cfg, "web.map")},
        "days": days, "regions": regions,
        "groups": [{"id": k, "name": v} for k, v in group_names.items()],
        "weather": weather, "region_daily": region_daily, "markets": markets, "dongs": dongs, "stores": stores,
        "stations": web_stations(cfg, X["dong_markets"]), "curves": curves, "rent": web_rent(cfg, market_tables["markets"]),
    })


def web_stations(cfg: dict, dong_markets: pd.DataFrame) -> dict:
    """
    지하철·철도역 위치를 지역마다 모음 (공식 데이터셋 15, OpenStreetMap 2025-12-31 자료, 확대한 지도에 표시)
    입력: cfg 설정(web.stations.merge_same_name_m·max_outside_m, region.boundary_sgg_map, market_area.crs) /
       dong_markets 행정동 단위 표(region·geometry_wkt, market_area.crs) — 지역 경계 = 그 지역 행정동 전체
    출력: dict {지역: [{name, lon, lat(경위도, 소수 6자리), n(합친 점 수)}]} — 이름·경도 순. 자료가 있는 지역은 강남·춘천뿐(경기 9개 시는 없음)
    알고리즘
    1. 압축 안의 시군구별 GeoJSON을 읽어 점을 EPSG:5179(m)로 바꿈
    2. 이름이 같은 점을 merge_same_name_m(m) 안이면 한 무리로 묶음 (OpenStreetMap은 같은 역을 노선·승강장마다 따로 찍음)
    3. 무리마다 평균 위치를 구하고, 지역 경계에서 max_outside_m(m)보다 먼 역은 뺌 (경계 도로 위 역은 남고 강 건너 역은 빠짐)
    4. 경위도로 되돌리고 점 수를 셈
    """
    from pyproj import Transformer
    from shapely import wkt as shapely_wkt
    from shapely.geometry import Point
    from shapely.ops import unary_union
    d = get(cfg, "web.stations.merge_same_name_m")
    max_outside = get(cfg, "web.stations.max_outside_m")
    sgg = get(cfg, "region.boundary_sgg_map")
    assert get(cfg, "market_area.crs") == "EPSG:5179", "역 거리는 EPSG:5179(m)에서 잰다"
    areas = {region: unary_union([shapely_wkt.loads(w) for w in q["geometry_wkt"]]) for region, q in dong_markets.groupby("region")}
    to, back = Transformer.from_crs(4326, 5179, always_xy=True), Transformer.from_crs(5179, 4326, always_xy=True)
    out = {}
    with zipfile.ZipFile(paths()["raw"]["stations"]) as zf:
        for name in sorted(zf.namelist()):
            region = sgg[name.split("_")[0]]
            feats = json.loads(zf.read(name))["features"]
            pts = {}
            for f in feats:
                x, y = to.transform(*f["geometry"]["coordinates"])
                pts.setdefault(f["properties"].get("name") or "역명 미확인", []).append((x, y))
            rows = []
            for nm, xy in pts.items():
                groups = []                                    # 이름이 같아도 merge_same_name_m보다 멀면 다른 역으로 둔다
                for p_ in xy:
                    g = next((g for g in groups if np.hypot(*(np.mean(g, axis=0) - np.array(p_))) <= d), None)
                    (g.append(p_) if g is not None else groups.append([p_]))
                for g in groups:
                    x, y = np.mean(g, axis=0)
                    if areas[region].distance(Point(x, y)) > max_outside:
                        continue
                    lon, lat = back.transform(x, y)
                    rows.append({"name": nm, "lon": round(float(lon), 6), "lat": round(float(lat), 6), "n": len(g)})
            out[region] = sorted(rows, key=lambda r: (r["name"], r["lon"]))
    return out


RENT_SOURCE = ("한국부동산원 부동산통계정보시스템(R-ONE) 「임대동향 지역별 임대료(2024년3분기~)_소규모 상가」, 1층 기준 ㎡당 임대료(천원/㎡). "
               "부가 데이터셋 17")


def web_rent(cfg: dict, markets: pd.DataFrame) -> dict:
    """
    웹 "월 임대료 부담률" 탭의 임대료 표를 만듦 (부가 데이터셋 17, 한국부동산원 소규모 상가 1층 ㎡당 임대료)
    입력: cfg 설정(paths.raw.rent, web.rent, weather.episode.events.rain·heat.value, web.curves.rain_grid·temp_grid) /
       markets 상권 표(main 상권 정의, market_id·region)
    출력: dict (JSON용) — links[{market_id, region, name(한국부동산원 상권), rent(달 → ㎡당 임대료, 천원/㎡)}], month_quarter(달 → 분기 이름),
       pyeong(평수 슬라이더 {min, max, step, start}, 평), m2_per_pyeong(㎡/평), scenario(가정 시나리오 처음 값: rain_mm·rain_days·temp_c·heat_days),
       scenario_range(rain_mm·temp_c 슬라이더 [최소, 최대]), source(출처 글)
    알고리즘
    1. 임대료 표(cp949, 머리글 3줄: 분기 / "임대료" / "천원/㎡")를 읽어 web.rent.area의 시도·권역 행만 남김 (권역 전체 행은 뺌)
    2. 연결(web.rent.links)마다 상권 id가 상권 표에 있는지, 한국부동산원 상권 이름이 그 행에 한 번씩 있는지 확인함
    3. 달마다 그 달 분기(web.rent.month_quarter) 열의 값을 붙임
    4. 슬라이더 범위: 일강수량 = 강수일 기준 ~ 일강수량 곡선 격자 끝, 일최고기온 = 폭염 기준 ~ 기온 곡선 격자 끝
    """
    rent_cfg = get(cfg, "web.rent")
    path = paths()["raw"]["rent"]
    header = path.read_text(encoding="cp949").splitlines()[0].split(",")
    table = pd.read_csv(path, encoding="cp949", header=None, skiprows=3)
    table.columns = ["no", "sido", "area", "name"] + header[4:]
    area = rent_cfg["area"]
    rows = table[table["sido"].eq(area["sido"]) & table["area"].eq(area["region"]) & table["name"].ne(area["region"])]
    assert rows["name"].is_unique, "임대료 표의 상권 이름이 겹친다"
    rows = rows.set_index("name")
    region_of = markets.set_index("market_id")["region"]
    links = []
    for market_id, name in rent_cfg["links"].items():
        assert market_id in region_of.index, f"상권 표에 없는 상권 id: {market_id}"
        assert name in rows.index, f"임대료 표({area['sido']} {area['region']})에 없는 상권 이름: {name}"
        links.append({"market_id": market_id, "region": region_of[market_id], "name": name,
                      "rent": {str(month): float(rows.loc[name, quarter]) for month, quarter in rent_cfg["month_quarter"].items()}})
    return {"links": links, "month_quarter": {str(month): quarter for month, quarter in rent_cfg["month_quarter"].items()},
            "pyeong": rent_cfg["pyeong"], "m2_per_pyeong": rent_cfg["m2_per_pyeong"], "scenario": rent_cfg["scenario"],
            "scenario_range": {"rain_mm": [get(cfg, "weather.episode.events.rain.value"), get(cfg, "web.curves.rain_grid")["max"]],
                               "temp_c": [get(cfg, "weather.episode.events.heat.value"), get(cfg, "web.curves.temp_grid")["max"]]},
            "source": RENT_SOURCE}


# ==============================================================================================================
# 웹 "월 임대료 부담률" 탭의 계산을 파이썬으로 다시 함 (09 노트북 점검. 웹 app.js와 같은 식을 같은 data.js 값으로. 10 노트북 5절의 2·3차 선정도 이 식을 씀)
#   상권 m, 달 M, 웹 업종 묶음 b. 금액: data.js는 만 원, 임대료는 천원/㎡
#   실제 이상기상: S_b = 그 달 실제 매출, S0_b = 이상기상이 없었다면의 매출(폭염일 일최고기온 → 기준 기온, 강수일 일강수량 → 0mm),
#     r = Σ_b w_b × r_b (w_b = S0_b ÷ Σ S0, r_b = S_b ÷ S0_b − 1), c = 한 달 임대료 ÷ (Σ S0 ÷ 점포 수) × 100, c_s = c ÷ (1 + r)
#   가정 시나리오: 실제 그 달에 일강수량 X mm인 날 n일, 일최고기온 T℃인 날 m일을 더한 기댓값 (비는 강수일이 아닌 날, 더위는 폭염일이 아닌 날에서 먼저 고름)
# ==============================================================================================================
WON_PER_MANWON = 10_000           # 만 원 → 원
WON_PER_THOUSAND = 1_000          # 천원 → 원


def _rent_curve_log(data: dict, region: str, group: str, temp: float, rain: float) -> float:
    """
    업종 묶음의 날씨 곡선 값 (app.js weatherLog와 같은 식)
    입력: data 웹 데이터 사전 / region 지역 / group 업종 묶음 / temp 일최고기온(℃) / rain 일강수량(mm)
    출력: 기온 곡선 + 강수 곡선 (log 비율, 격자 사이 선형 보간, 격자 밖은 끝값)
    알고리즘
    1. 기온 격자와 강수 격자에서 각 곡선을 선형 보간해 더함
    """
    curves = data["curves"]
    return float(np.interp(temp, curves["temp_grid"], curves["temp"]["lr"][region][group])
                 + np.interp(rain, curves["rain_grid"], curves["rain"]["lr"][region][group]))


def _rent_month_days(data: dict, month: int) -> list[int]:
    """
    그 달의 날 번호 목록
    입력: data 웹 데이터 사전 / month 달(7~12)
    출력: 날 번호(0~183) 목록
    알고리즘
    1. 날짜 글자의 달이 month인 날의 번호를 모음
    """
    return [i for i, day in enumerate(data["days"]) if int(day[5:7]) == month]


def _rent_market_inputs(data: dict, link: dict) -> tuple[dict, list[str], int]:
    """
    연결 상권의 웹 업종 묶음 구성, 몫이 있는 묶음, 점포 수
    입력: data 웹 데이터 사전 / link 임대료 표의 연결 하나(web_rent links)
    출력: (구성 {묶음: {n, share}}, 몫이 있는 곡선 묶음 목록, 곡선 묶음의 점포 수 합)
    알고리즘
    1. 곡선이 있는 웹 업종 묶음 가운데 상권 몫이 0보다 큰 묶음을 고름
    2. 점포 수는 곡선이 있는 묶음의 점포 수를 더함 (매출과 같은 묶음 범위)
    """
    region = link["region"]
    composition = data["markets"]["market_comp"][link["market_id"]]
    curve_groups = [g["id"] for g in data["groups"] if g["id"] in data["curves"]["temp"]["lr"][region]]
    groups = [g for g in curve_groups if composition.get(g, {}).get("share", 0) > 0]
    stores = sum(c["n"] for g, c in composition.items() if g in curve_groups)
    return composition, groups, stores


def _market_month_sums(data: dict, market_id: str, region: str, month: int) -> tuple[dict, list[str], int, dict, dict, dict]:
    """
    상권 하나의 그 달 업종 묶음별 실제 매출과 이상기상이 없었다면의 매출 (app.js monthBurden의 앞부분과 같은 식)
    입력: data 웹 데이터 사전 / market_id 상권 / region 지역 / month 달(7~12)
    출력: (구성 {묶음: {n, share}}, 몫이 있는 곡선 묶음 목록, 곡선 묶음의 점포 수 합,
       실제 매출 {묶음: 만 원}, 이상기상이 없었다면의 매출 {묶음: 만 원}, 날짜별 {날 번호: (실제, 없었다면) 만 원})
    알고리즘
    1. 묶음 b·날 d마다 실제 매출 = 지역 묶음 매출 × 상권 몫
    2. 이상기상이 없었다면 = 실제 × exp(곡선(폭염일이면 기준 기온, 강수일이면 0mm) − 곡선(그날 실제 날씨))
    3. 묶음마다, 날마다 더함
    """
    weather = data["weather"][region]
    base_temp = data["curves"]["base_temp"][region]
    composition, groups, stores = _rent_market_inputs(data, {"market_id": market_id, "region": region})
    actual = {g: 0.0 for g in groups}
    no_event = {g: 0.0 for g in groups}
    per_day = {}
    for day in _rent_month_days(data, month):
        quiet_temp = base_temp if weather["heat"][day] else weather["tmax"][day]
        quiet_rain = 0.0 if weather["rain"][day] else weather["rain_mm"][day]
        day_actual = day_no_event = 0.0
        for g in groups:
            sales = data["region_daily"][region][g][day] * composition[g]["share"]
            ratio = np.exp(_rent_curve_log(data, region, g, quiet_temp, quiet_rain) - _rent_curve_log(data, region, g, weather["tmax"][day], weather["rain_mm"][day]))
            actual[g] += sales
            no_event[g] += sales * ratio
            day_actual += sales
            day_no_event += sales * ratio
        per_day[day] = (day_actual, day_no_event)
    return composition, groups, stores, actual, no_event, per_day


def _market_group_table(composition: dict, groups: list[str], actual: dict, no_event: dict) -> pd.DataFrame:
    """
    상권 하나의 업종 묶음별 매출 비중·변화율·기여
    입력: composition 구성 {묶음: {n, share}} / groups 몫이 있는 곡선 묶음 / actual·no_event 묶음별 실제 매출과 이상기상이 없었다면의 매출(만 원)
    출력: 표 (group 행) — stores(점포 수), w(이상기상이 없었다면의 매출 비중), r_b(S_b ÷ S0_b − 1), S0_b(만 원), contrib(w × r_b, 더하면 상권의 r)
    알고리즘
    1. 이상기상이 없었다면의 매출이 0보다 큰 묶음만 남김
    2. w = S0_b ÷ Σ S0, r_b = S_b ÷ S0_b − 1, contrib = w × r_b
    """
    total_no_event = sum(no_event.values())
    table = pd.DataFrame([{"group": g, "stores": composition[g]["n"], "w": no_event[g] / total_no_event, "r_b": actual[g] / no_event[g] - 1, "S0_b": no_event[g]}
                          for g in groups if no_event[g] > 0]).set_index("group")
    table["contrib"] = table["w"] * table["r_b"]
    return table


def market_month_change(data: dict, month: int) -> tuple[pd.DataFrame, dict]:
    """
    모든 상권의 그 달 실제 이상기상에 따른 매출 변화율과 업종 묶음별 기여를 냄 (임대료가 연결되지 않은 상권도)
    입력: data 웹 데이터 사전 / month 달(7~12)
    출력: (상권 표 — market_id 행: region, S·S0(만 원), stores(점포 수), r / 상권 → 업종 묶음별 표(group 행: stores, w, r_b, S0_b, contrib))
    알고리즘
    1. 상권마다 rent_month_table과 같은 식으로 묶음별 실제 매출과 이상기상이 없었다면의 매출을 냄
    2. r = Σ_b w_b × r_b (w_b = S0_b ÷ Σ S0, r_b = S_b ÷ S0_b − 1)
    """
    region_of = {f["properties"]["market_id"]: f["properties"]["region"] for f in data["markets"]["markets_geo"]["features"]}
    rows, group_tables = [], {}
    for market_id in data["markets"]["market_comp"]:
        region = region_of[market_id]
        composition, groups, stores, actual, no_event, _ = _market_month_sums(data, market_id, region, month)
        assert sum(no_event.values()) > 0, f"그 달 매출이 없는 상권: {market_id}"
        group_table = _market_group_table(composition, groups, actual, no_event)
        group_tables[market_id] = group_table
        rows.append({"market_id": market_id, "region": region, "S": sum(actual.values()), "S0": sum(no_event.values()),
                     "stores": stores, "r": group_table["contrib"].sum()})
    return pd.DataFrame(rows).set_index("market_id"), group_tables


def rent_month_table(data: dict, month: int, pyeong: float) -> tuple[pd.DataFrame, dict, dict]:
    """
    연결 상권마다 그 달 실제 이상기상의 부담률을 냄 (app.js monthBurden과 같은 식)
    입력: data 웹 데이터 사전(rent 포함) / month 달(7~12) / pyeong 평수
    출력: (상권 표 — market_id 행, S·S0(만 원), stores(점포 수 N), rent_won(한 달 임대료 R, 원), r, r_total(Σ S ÷ Σ S0 − 1), c·c_s(%), c_s_direct(실제 매출로 바로 낸 부담률 %),
       heat·rain·both(폭염만·강수만·둘 다 온 날의 기여 합), day_sum(날짜별 기여 합), burden_sum(날짜별 부담률 기여 합 %p) /
       상권 → 날짜별 표(day 행: kind, contrib, burden_contrib) / 상권 → 업종 묶음별 표(group 행: stores, w, r_b, contrib, c_b, c_s_b))
    알고리즘
    1. 묶음 b·날 d마다 실제 매출과 이상기상이 없었다면의 매출(폭염일 기온 → 기준 기온, 강수일 강수량 → 0mm)을 모음
    2. r = Σ_b w_b × r_b, c = 한 달 임대료 ÷ (Σ S0 ÷ 점포 수) × 100, c_s = c ÷ (1 + r)
    3. 날짜별 기여 e_d = (S_d − S0_d) ÷ Σ S0, 부담률 기여 = −c × e_d ÷ (1 + r)
    """
    rent = data["rent"]
    rows, day_tables, group_tables = [], {}, {}
    for link in rent["links"]:
        region = link["region"]
        weather = data["weather"][region]
        composition, groups, stores, actual, no_event, per_day = _market_month_sums(data, link["market_id"], region, month)

        def kind_of(day):
            """
            그날의 이상기상 종류
            입력: day 날 번호
            출력: "both"(폭염일이면서 강수일) / "heat"(폭염만) / "rain"(강수만) / 이상기상이 아니면 None
            알고리즘
            1. 지역 날씨의 폭염일·강수일 표시를 봄
            """
            if weather["heat"][day] and weather["rain"][day]:
                return "both"
            return "heat" if weather["heat"][day] else "rain" if weather["rain"][day] else None

        total_actual, total_no_event = sum(actual.values()), sum(no_event.values())
        change_rate = sum(no_event[g] / total_no_event * (actual[g] / no_event[g] - 1) for g in groups if no_event[g] > 0)
        monthly_rent = pyeong * rent["m2_per_pyeong"] * link["rent"][str(month)] * WON_PER_THOUSAND
        burden = monthly_rent / (total_no_event * WON_PER_MANWON / stores) * 100
        day_table = pd.DataFrame([{"day": day, "kind": kind_of(day), "contrib": (a - q) / total_no_event,
                                   "burden_contrib": -burden * ((a - q) / total_no_event) / (1 + change_rate)}
                                  for day, (a, q) in per_day.items() if kind_of(day)], columns=["day", "kind", "contrib", "burden_contrib"]).set_index("day")
        group_table = _market_group_table(composition, groups, actual, no_event)
        group_table["c_b"] = monthly_rent / (group_table["S0_b"] * WON_PER_MANWON / group_table["stores"].where(group_table["stores"] > 0)) * 100
        group_table["c_s_b"] = group_table["c_b"] / (1 + group_table["r_b"])
        day_tables[link["market_id"]], group_tables[link["market_id"]] = day_table, group_table
        rows.append({"market_id": link["market_id"], "region": region, "rent_name": link["name"], "month": month, "S": total_actual, "S0": total_no_event,
                     "stores": stores, "rent_won": monthly_rent, "r": change_rate, "r_total": total_actual / total_no_event - 1, "c": burden, "c_s": burden / (1 + change_rate),
                     "c_s_direct": monthly_rent / (total_actual * WON_PER_MANWON / stores) * 100,
                     **{kind: day_table.loc[day_table["kind"].eq(kind), "contrib"].sum() for kind in ("heat", "rain", "both")},
                     "day_sum": sum((a - q) / total_no_event for a, q in per_day.values()), "burden_sum": day_table["burden_contrib"].sum()})
    return pd.DataFrame(rows).set_index("market_id"), day_tables, group_tables


def _rent_pick_chance(days: list[int], is_event, count: int) -> dict:
    """
    가정 시나리오에서 날마다 뽑힐 확률 (app.js pickChance와 같은 규칙)
    입력: days 그 달 날 번호 / is_event 날 → 이미 그 이상기상인지 / count 더하는 날 수
    출력: dict {날: 확률} — 이상기상이 아닌 날에서 먼저 count일, 넘치면 남은 수만큼 이상기상인 날에서 (고르게 무작위)
    알고리즘
    1. 이상기상이 아닌 날은 min(count, 그 날 수) ÷ 그 날 수
    2. count가 그보다 많으면 이상기상인 날은 (count − 이상기상이 아닌 날 수) ÷ 이상기상인 날 수, 아니면 0
    """
    plain = [d for d in days if not is_event(d)]
    already = [d for d in days if is_event(d)]
    chance = {d: min(count, len(plain)) / len(plain) for d in plain}
    chance.update({d: (count - len(plain)) / len(already) if count > len(plain) else 0.0 for d in already})
    return chance


def rent_scenario_table(data: dict, month: int, scenario: dict, pyeong: float) -> tuple[pd.DataFrame, dict]:
    """
    연결 상권마다 가정 시나리오의 부담률을 냄 (app.js scenarioBurden과 같은 식)
    입력: data 웹 데이터 사전(rent 포함) / month 달 / scenario {rain_mm X, rain_days n, temp_c T, heat_days m} / pyeong 평수
    출력: (상권 표 — market_id 행, S·S_scenario(만 원), r_s, c(실제 그 달 부담률 %), c_s(%) / 상권 → 업종 묶음별 표(group 행: w, r_b, contrib))
    알고리즘
    1. 비 n일·더위 m일이 뽑힐 날마다의 확률 p_d (비와 더위는 따로 고름)
    2. S'_{d,b} = S_{d,b} × (1 + p_d^비 × (ρ^비 − 1)) × (1 + p_d^더위 × (ρ^더위 − 1)), ρ = exp(바꾼 날씨의 곡선 − 그날 실제 날씨의 곡선)
    3. r_s = Σ_b w_b(실제 매출 비중) × (Σ_d S' ÷ Σ_d S − 1), c = 한 달 임대료 ÷ (Σ S ÷ 점포 수) × 100, c_s = c ÷ (1 + r_s)
    """
    rent = data["rent"]
    days = _rent_month_days(data, month)
    rows, group_tables = [], {}
    for link in rent["links"]:
        region = link["region"]
        weather = data["weather"][region]
        rain_chance = _rent_pick_chance(days, lambda d: weather["rain"][d], min(scenario["rain_days"], len(days)))
        heat_chance = _rent_pick_chance(days, lambda d: weather["heat"][d], min(scenario["heat_days"], len(days)))
        composition, groups, stores = _rent_market_inputs(data, link)
        actual = {g: 0.0 for g in groups}
        changed = {g: 0.0 for g in groups}
        for day in days:
            for g in groups:
                sales = data["region_daily"][region][g][day] * composition[g]["share"]
                now = _rent_curve_log(data, region, g, weather["tmax"][day], weather["rain_mm"][day])
                rain_ratio = np.exp(_rent_curve_log(data, region, g, weather["tmax"][day], scenario["rain_mm"]) - now)
                heat_ratio = np.exp(_rent_curve_log(data, region, g, scenario["temp_c"], weather["rain_mm"][day]) - now)
                actual[g] += sales
                changed[g] += sales * (1 + rain_chance[day] * (rain_ratio - 1)) * (1 + heat_chance[day] * (heat_ratio - 1))
        total = sum(actual.values())
        live = [g for g in groups if actual[g] > 0]
        change_rate = sum(actual[g] / total * (changed[g] / actual[g] - 1) for g in live)
        monthly_rent = pyeong * rent["m2_per_pyeong"] * link["rent"][str(month)] * WON_PER_THOUSAND
        burden = monthly_rent / (total * WON_PER_MANWON / stores) * 100
        group_table = pd.DataFrame([{"group": g, "w": actual[g] / total, "r_b": changed[g] / actual[g] - 1} for g in live]).set_index("group")
        group_table["contrib"] = group_table["w"] * group_table["r_b"]
        group_tables[link["market_id"]] = group_table
        rows.append({"market_id": link["market_id"], "S": total, "S_scenario": sum(changed[g] for g in live), "r_s": change_rate,
                     "c": burden, "c_s": burden / (1 + change_rate)})
    return pd.DataFrame(rows).set_index("market_id"), group_tables


def rent_scenario_monte_carlo(data: dict, month: int, market_id: str, scenario: dict, draws: int = 4000, seed: int = 0) -> tuple[float, float]:
    """
    가정한 날을 실제로 무작위로 골라 r_s를 여러 번 내고 평균함 (rent_scenario_table 기댓값 식 점검용)
    입력: data 웹 데이터 사전 / month 달 / market_id 연결 상권 / scenario {rain_mm, rain_days, temp_c, heat_days} / draws 횟수 / seed 난수 시작값
    출력: (r_s 평균, 평균의 표준오차)
    알고리즘
    1. 날마다 실제 매출, 비만 바꾼 매출, 더위만 바꾼 매출, 둘 다 바꾼 매출(Σ_b)을 미리 냄
    2. 매번 이상기상이 아닌 날에서 먼저(넘치면 이상기상인 날에서) 비 n일과 더위 m일을 따로 뽑아 그 달 매출을 냄
    """
    link = next(link for link in data["rent"]["links"] if link["market_id"] == market_id)
    region = link["region"]
    weather = data["weather"][region]
    days = _rent_month_days(data, month)
    composition, groups, _ = _rent_market_inputs(data, link)
    by_day = {}
    for day in days:
        base = rain_only = heat_only = both = 0.0
        for g in groups:
            sales = data["region_daily"][region][g][day] * composition[g]["share"]
            now = _rent_curve_log(data, region, g, weather["tmax"][day], weather["rain_mm"][day])
            rain_ratio = np.exp(_rent_curve_log(data, region, g, weather["tmax"][day], scenario["rain_mm"]) - now)
            heat_ratio = np.exp(_rent_curve_log(data, region, g, scenario["temp_c"], weather["rain_mm"][day]) - now)
            base += sales
            rain_only += sales * rain_ratio
            heat_only += sales * heat_ratio
            both += sales * rain_ratio * heat_ratio
        by_day[day] = (base, rain_only, heat_only, both)
    total = sum(v[0] for v in by_day.values())
    rng = np.random.default_rng(seed)

    def draw(is_event, count):
        """
        가정한 날을 한 번 무작위로 고름
        입력: is_event 날 → 이미 그 이상기상인지 / count 고를 날 수
        출력: 고른 날 번호 집합
        알고리즘
        1. 이상기상이 아닌 날에서 count일을 뽑고, 모자라면 그 날을 모두 넣고 이상기상인 날에서 남은 수를 뽑음
        """
        plain = [d for d in days if not is_event(d)]
        already = [d for d in days if is_event(d)]
        if count <= len(plain):
            return set(rng.choice(plain, size=count, replace=False).tolist()) if count else set()
        return set(plain) | set(rng.choice(already, size=count - len(plain), replace=False).tolist())

    results = []
    for _ in range(draws):
        rain_days = draw(lambda d: weather["rain"][d], min(scenario["rain_days"], len(days)))
        heat_days = draw(lambda d: weather["heat"][d], min(scenario["heat_days"], len(days)))
        month_total = sum(v[3] if (d in rain_days and d in heat_days) else v[1] if d in rain_days else v[2] if d in heat_days else v[0]
                          for d, v in by_day.items())
        results.append(month_total / total - 1)
    results = np.array(results)
    return float(results.mean()), float(results.std(ddof=1) / np.sqrt(draws))


def rent_burden_checks(data: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    웹 "월 임대료 부담률" 탭의 식을 점검하고 달 × 연결 상권 표를 냄 (평수 = 화면의 처음 평수 web.rent.pyeong.start)
    입력: data 웹 데이터 사전(web_data 결과, rent 포함)
    출력: (점검 표 — 항목, 결과, 통과(참/거짓) / 부담률 표 — 연결 상권 × 달: region, rent_name, month, r, c, c_s, heat·rain·both(종류별 기여))
    알고리즘
    1. 달마다 rent_month_table로 c, r, c_s와 날짜별·업종별 표를 냄
    2. c_s = c ÷ (1 + r)가 실제 매출로 바로 낸 부담률과 같은지, r = Σ_b w_b × r_b = Σ S ÷ Σ S0 − 1인지,
       날짜별·종류별·업종별 기여의 합이 r(부담률 기여의 합이 c_s − c)인지, 같은 업종의 r_b가 연결 상권 사이에 같은지 봄
    3. 이상기상일이 없는 달은 r = 0인지 봄
    4. 08 노트북 반사실 비율 (1 + 반사실)/(1 + 적합값)로 낸 r과 견줌 (웹은 같은 비를 격자로 보간한 곡선으로 냄)
    5. 가정 시나리오: 더한 날이 없으면 r_s = 0, 기준 c = 실제 부담률, 기댓값 식 = 무작위로 날을 골라 낸 평균(표준오차 4배 안)인지 봄
    """
    rent = data["rent"]
    pyeong = rent["pyeong"]["start"]
    months = sorted({int(day[5:7]) for day in data["days"]})
    results = {month: rent_month_table(data, month, pyeong) for month in months}
    checks = []

    def add(item, value, passed):
        """
        점검 한 줄을 더함
        입력: item 항목 글 / value 결과 글 / passed 통과 여부
        출력: 없음 (바깥 checks 목록에 덧붙임)
        알고리즘
        1. 사전 하나로 만들어 덧붙임
        """
        checks.append({"항목": item, "결과": value, "통과": bool(passed)})

    tables = {month: table for month, (table, _, _) in results.items()}
    formula_gap = max((t["c_s"] / t["c_s_direct"] - 1).abs().max() for t in tables.values())
    weight_gap = max((t["r"] - t["r_total"]).abs().max() for t in tables.values())
    day_gap = max((t["day_sum"] - t["r"]).abs().max() for t in tables.values())
    kind_gap = max((t["heat"] + t["rain"] + t["both"] - t["r"]).abs().max() for t in tables.values())
    burden_gap = max((t["burden_sum"] - (t["c_s"] - t["c"])).abs().max() for t in tables.values())
    group_gap = max(abs(groups[m]["contrib"].sum() - table.loc[m, "r"]) for table, _, groups in results.values() for m in table.index)
    spread = max(pd.concat({m: g["r_b"] for m, g in groups.items()}, axis=1).pipe(lambda x: (x.max(axis=1) - x.min(axis=1)).max())
                 for _, _, groups in results.values())
    add("c_s = c ÷ (1 + r)가 실제 매출로 바로 낸 부담률과 같음 (상대 차이 최댓값)", f"{formula_gap:.1e}", formula_gap < 1e-12)
    add("r = Σ_b w_b × r_b = Σ S ÷ Σ S0 − 1 (차이 최댓값)", f"{weight_gap:.1e}", weight_gap < 1e-12)
    add("날짜별·종류별 기여의 합 = r, 날짜별 부담률 기여의 합 = c_s − c (차이 최댓값)", f"{max(day_gap, kind_gap):.1e}, {burden_gap:.1e}",
        max(day_gap, kind_gap) < 1e-12 and burden_gap < 1e-12)
    add("업종 기여(w_b × r_b)의 합 = r, 같은 업종의 r_b는 연결 상권 사이에 같음 (차이 최댓값)", f"{group_gap:.1e}, {spread:.1e}", group_gap < 1e-12 and spread < 1e-12)
    quiet = [month for month in months if not any(data["weather"][region]["heat"][d] or data["weather"][region]["rain"][d]
                                                  for region in {link["region"] for link in rent["links"]} for d in _rent_month_days(data, month))]
    if quiet:
        zero = max(tables[month]["r"].abs().max() for month in quiet)
        add(f"이상기상일이 없는 달({', '.join(f'{m}월' for m in quiet)})은 r = 0", f"{zero:.1e}", zero < 1e-15)
    counterfactual = pd.read_csv(rpath("market", "cell_counterfactual.csv"), dtype={"ksic_group": str}, encoding="utf-8-sig")
    ratio_of = {(r, k, int(d)): (1 + cf) / (1 + fit) for r, k, d, cf, fit in
                zip(counterfactual["region"], counterfactual["ksic_group"], counterfactual["day_idx"], counterfactual["cf"], counterfactual["fit"])}
    worst = 0.0
    for month in months:
        for link in rent["links"]:
            region = link["region"]
            composition, groups, _ = _rent_market_inputs(data, link)
            actual = no_event = 0.0
            for day in _rent_month_days(data, month):
                for g in groups:
                    sales = data["region_daily"][region][g][day] * composition[g]["share"]
                    actual += sales
                    no_event += sales * ratio_of.get((region, g.split("-")[0], day), 1.0)
            worst = max(worst, abs(actual / no_event - 1 - tables[month].loc[link["market_id"], "r"]))
    add("08 노트북 반사실 비율로 낸 r과의 차이 (최댓값, 웹은 곡선을 격자로 보간)", f"{worst * 100:.3f}%p", worst < 1e-3)
    scenario = rent["scenario"]
    zero_gap = max(rent_scenario_table(data, month, {**scenario, "rain_days": 0, "heat_days": 0}, pyeong)[0]["r_s"].abs().max() for month in months)
    base_gap = max((rent_scenario_table(data, month, scenario, pyeong)[0]["c"] / tables[month]["c_s"] - 1).abs().max() for month in months)
    add("가정 시나리오: 더한 날이 없으면 r_s = 0, 기준 c = 실제 이상기상 보기의 실제 부담률", f"{zero_gap:.1e}, {base_gap:.1e}", zero_gap < 1e-15 and base_gap < 1e-12)
    market = rent["links"][0]["market_id"]
    for month, setting in [(months[0], scenario), (months[0], {"rain_mm": 80, "rain_days": 28, "temp_c": 37, "heat_days": 20})]:
        expected = rent_scenario_table(data, month, setting, pyeong)[0].loc[market, "r_s"]
        mean, se = rent_scenario_monte_carlo(data, month, market, setting)
        add(f"가정 시나리오 기댓값 식 = 날을 4,000번 무작위로 골라 낸 평균 ({month}월, {setting})", f"식 {expected * 100:.4f}%, 평균 {mean * 100:.4f}% (표준오차 {se * 100:.4f}%p)",
            abs(expected - mean) <= 4 * se + 1e-12)
    burden_table = pd.concat([t[["region", "rent_name", "month", "r", "c", "c_s", "heat", "rain", "both"]] for t in tables.values()]).reset_index()
    return pd.DataFrame(checks), burden_table


def write_web_data(d: dict, path) -> object:
    """
    웹 데이터 사전을 브라우저가 바로 읽는 스크립트 파일로 씀
    입력: d 웹 데이터 사전(web_data 결과) / path 쓸 파일 경로(web/data/data.js)
    출력: path (파일 저장: window.WEB_DATA = {...};)
    알고리즘
    1. 폴더를 만들고 사전을 공백 없는 JSON으로 바꿈 (NaN 금지)
    2. window.WEB_DATA = ...; 형태로 UTF-8 저장함 (파일을 브라우저로 바로 열어도 읽히도록 JSON 대신 스크립트)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text("window.WEB_DATA = " + txt + ";\n", encoding="utf-8")
    return path


def read_web_data(path) -> dict:
    """
    write_web_data가 쓴 웹 데이터 파일을 사전으로 다시 읽음 (09 노트북이 만든 값을 10 노트북이 그대로 쓰도록)
    입력: path 웹 데이터 파일 경로(web/data/data.js)
    출력: 웹 데이터 사전 (web_data 결과와 같은 값)
    알고리즘
    1. "window.WEB_DATA = " 뒤부터 끝의 ";" 앞까지를 JSON으로 읽음
    """
    prefix = "window.WEB_DATA = "
    text = path.read_text(encoding="utf-8").rstrip()
    assert text.startswith(prefix) and text.endswith(";"), f"웹 데이터 파일 형식이 아니다: {path}"
    return json.loads(text[len(prefix):-1])


# ----------------------------------------------------------------------------- 웹페이지의 행정동 층·상권 조각·곡선 표
#   여기서 만드는 것은 세 가지다.
#   1) 행정동 층: 상권 결과를 합치지 않고, 행정동 안의 모든 생활밀착 점포로 지역 매출을 따로 배분한다 (상권 추정과 같은 함수)
#   2) 행정동 안 상권 조각의 몫: 행정동 몫 × 행정동 안 조각 몫 (상권 추정이 상권으로 더하기 전의 값)
#   3) 곡선 표: 일최고기온 격자와 일강수량 격자에서 팀 모형의 효과를 따로 낸다 (13-2절의 team_weather_curves. 화면이 log 비율을 더함)
#   값을 얻지 못한 필드만 더미(make_dummy_curve_table)로 채우고 model_id = "dummy"를 붙인다 (settings.md web.dummy)
WEB_ALL = "전체"
DUMMY_ID = "dummy"


def dong_units(cfg: dict, stores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    행정동 층의 단위 표와 점포 배정을 상권 표와 같은 모양으로 만듦
    입력: cfg 설정(market_area.main_snapshot·crs, web.dong.simplify_m) / stores 상가정보 점포 표(전처리 stores06)
    출력: (단위 표 (행정동마다 한 행) — market_id(지역_dong_행정동코드), region, snapshot, name, adm_cd2, n_store(분석 대상 점포 수), area_m2(m²),
       geometry_wkt(market_area.crs, 단순화), 점포 배정 (점포마다 한 행) — 상가업소번호, market_id, snapshot, counted(분석 대상 점포인지))
    알고리즘
    1. 공식 데이터셋 08 경계에서 분석 지역 행정동을 읽어 market_area.crs로 바꾸고 simplify_m로 단순화함
    2. main_snapshot 점포의 행정동코드(8자리, 경계 adm_cd2 10자리의 앞 8자리)로 행정동에 넣음 (경계에 없는 코드면 오류)
    3. 분석 대상 점포 수와 면적을 붙임
    """
    snap, crs = get(cfg, "market_area.main_snapshot"), get(cfg, "market_area.crs")
    b = read_boundary(cfg).to_crs(crs)
    b["market_id"] = b["region"] + "_dong_" + b["adm_cd8_mois"]
    b["geometry"] = b.geometry.simplify(get(cfg, "web.dong.simplify_m"), preserve_topology=True)
    s = stores[stores["snapshot"].eq(snap)].copy()
    s["market_id"] = s["행정동코드"].astype(str).map(dict(zip(b["adm_cd8_mois"], b["market_id"])))
    miss = s["market_id"].isna()
    assert not miss.any(), f"경계에 없는 행정동코드: {sorted(s.loc[miss, '행정동코드'].astype(str).unique())[:5]}"
    ms = pd.DataFrame({"상가업소번호": s["상가업소번호"], "market_id": s["market_id"], "snapshot": snap, "counted": s["is_target"].astype(bool)})
    n = s[s["is_target"].astype(bool)].groupby("market_id").size()
    mk = pd.DataFrame({"market_id": b["market_id"], "region": b["region"], "snapshot": snap, "name": b["dong"], "adm_cd2": b["adm_cd2"],
                       "n_store": b["market_id"].map(n).fillna(0).astype(int), "area_m2": b.geometry.area, "geometry_wkt": b.geometry.to_wkt()})
    return mk.reset_index(drop=True), ms.reset_index(drop=True)


def web_weather_refs(cfg: dict, dx: pd.DataFrame, cal: pd.DataFrame, fitted: dict) -> dict:
    """
    웹페이지 날씨 조작의 기준값과 곡선 격자를 만듦 (settings.md web.curves)
    입력: cfg 설정(web.curves, model.gam.heat_effect_reference) / dx 일 설명 변수(day_x_table, 지역 × 날) / cal 달력(184일) /
       fitted 팀 모형 dict(train = 강남·춘천 날 × 업종 × 지역 행, 일강수량 rain_sum_day mm)
    출력: dict — base_temp(지역 → 기준 기온 ℃), obs_min·obs_max(지역 → 2025년 관측 일최고기온의 최저·최고 ℃),
       rain_obs_max(지역 → 2025년 관측 최대 일강수량 mm), temp_grid(기온 곡선 격자 ℃), rain_grid(일강수량 곡선 격자 mm)
    알고리즘
    1. 기준 기온 = heat_reference(프리셋 폭염 효과의 기준)이고 지역마다 한 값인지 확인함
    2. 일최고기온의 지역별 최저·최고와, 팀 모형에 넣은 일강수량의 지역별 최대(곡선이 멈추는 끝값)를 냄
    3. 기온 격자 = temp_grid(min~max, step) + 지역마다 관측 최저·최고·기준 기온 (끝값과 기준이 격자 점이라 화면의 선형 보간이 그 점에서 정확함)
    4. 일강수량 격자 = rain_grid(min~max, step) + 지역마다 관측 최대
    """
    d = get(cfg, "web.curves")
    assert d["base_temp"] == "model_heat_reference"
    t_ref = heat_reference(cfg, dx, cal)
    assert isinstance(t_ref, dict), "기준 기온이 날마다 달라지는 설정(normal_tmax_day)은 웹페이지 날씨 조작에 쓰지 않는다"
    base_temp = {region: float(value) for region, value in t_ref.items()}
    obs_min = {region: float(value) for region, value in dx.groupby("region")["temp_main"].min().items()}
    obs_max = {region: float(value) for region, value in dx.groupby("region")["temp_main"].max().items()}
    days = fitted["train"].drop_duplicates(["region", "date"])
    rain_obs_max = {region: float(value) for region, value in days.groupby("region")["rain_sum_day"].max().items()}
    temp_spec = d["temp_grid"]
    temp_grid = {round(float(v), 6) for v in np.arange(temp_spec["min"], temp_spec["max"] + temp_spec["step"] / 2, temp_spec["step"])}
    temp_grid |= set(obs_min.values()) | set(obs_max.values()) | set(base_temp.values())
    rain_spec = d["rain_grid"]
    rain_grid = {round(float(v), 6) for v in np.arange(rain_spec["min"], rain_spec["max"] + rain_spec["step"] / 2, rain_spec["step"])}
    rain_grid |= set(rain_obs_max.values())
    return {"base_temp": base_temp, "obs_min": obs_min, "obs_max": obs_max, "rain_obs_max": rain_obs_max,
            "temp_grid": sorted(temp_grid), "rain_grid": sorted(rain_grid)}


def _dummy_log_ratio(cfg: dict, variable: str, values: list[float], base_temp: float) -> np.ndarray:
    """
    더미 곡선의 log 비율을 냄 (화면 확인용, 실제 결과 아님)
    입력: cfg 설정(web.dummy: temp_knee, temp_slope_pct_per_c, rain_pct_at_10mm) / variable "tmax_day" 또는 "rain_sum_day" /
       values 격자 값(℃ 또는 mm) / base_temp 기준 기온(℃)
    출력: log 비율 배열 (len(values),)
    알고리즘
    1. 기온: temp_knee℃ 위 1℃마다 log(1 + slope%)만큼 오르는 꺾인 직선에서 기준 기온의 값을 뺌
    2. 일강수량: log(1 + rain_pct_at_10mm%) × log(1 + mm) ÷ log(1 + 10)
    """
    dummy = get(cfg, "web.dummy")
    values = np.asarray(values, float)
    if variable == "tmax_day":
        step = np.log1p(dummy["temp_slope_pct_per_c"] / 100)
        return step * (np.maximum(0.0, values - dummy["temp_knee"]) - max(0.0, base_temp - dummy["temp_knee"]))
    return np.log1p(dummy["rain_pct_at_10mm"] / 100) * np.log1p(values) / np.log1p(10.0)


def make_dummy_curve_table(cfg: dict, regions: list[str], groups: list[str], variable: str, values: list[float], refs: dict) -> pd.DataFrame:
    """
    더미 곡선 표를 만듦 (화면 확인용, 실제 결과 아님)
    입력: cfg 설정(web.dummy) / regions 지역 목록 / groups 웹 업종 묶음 목록 / variable "tmax_day" 또는 "rain_sum_day" / values 격자 값 /
       refs 기준값(base_temp)
    출력: 표 (지역 × 묶음 × 격자 값 행) — team_curve_table과 같은 열, lo·hi 빈 값, beyond_fit 거짓, model_id = "dummy"
    알고리즘
    1. 지역마다 _dummy_log_ratio를 내고 모든 묶음에 같은 값을 둠
    """
    name = "temp" if variable == "tmax_day" else "rain"
    table = []
    for region in regions:
        log_ratio = _dummy_log_ratio(cfg, variable, values, refs["base_temp"][region])
        for group in groups:
            table += [{"region": region, "group": group, "variable": name, "x": float(value), "log_ratio": float(one), "ratio": float(np.exp(one)),
                       "lo": np.nan, "hi": np.nan, "beyond_fit": False, "model_id": DUMMY_ID} for value, one in zip(values, log_ratio)]
    return pd.DataFrame(table)


def dong_piece_shares(cfg: dict, bmap: pd.DataFrame, stores_b: pd.DataFrame, dong_stores: pd.DataFrame, dong_comp: pd.DataFrame) -> pd.DataFrame:
    """
    행정동 안 상권 조각(상권 경계 ∩ 행정동)의 지역 묶음 매출 몫을 냄 (웹페이지의 행정동 확대 화면)
    입력: cfg 설정(allocation.gangnam_chuncheon.outside_label, market_area.main_snapshot) / bmap 카드 업종 → 묶음 /
       stores_b 묶음을 붙인 점포(market_store_bundles) / dong_stores 점포 → 행정동(dong_units의 점포 배정) /
       dong_comp 행정동 × 묶음 구성(dong_composition, share = 지역 묶음 매출 중 행정동 몫)
    출력: 표 (행정동 × 상권 × 묶음 행) — region, dong_id, market_id, bundle, share(지역 묶음 매출 중 이 조각 몫), n_store(조각 안 점포 수)
    알고리즘
    1. 행정동 → 상권 조각 몫(piece_bundle_shares, 행정동 안 점포 점수 비중)을 내고 상권 밖 조각을 뺌
    2. 조각 몫 = 행정동 몫 × 행정동 안 조각 몫 (market_composition이 상권으로 더하기 전의 값. 상권마다 더하면 상권 몫)
    """
    stores_b = stores_b[stores_b["bundle"].isin(set(bmap["bundle"]) - {""})]
    outside = get(cfg, "allocation.gangnam_chuncheon")["outside_label"]
    pieces = piece_bundle_shares(cfg, stores_b, dong_stores, processed("market_stores"))
    pieces = pieces[pieces["market_id"].ne(outside)]
    dong_share = dong_comp[["market_id", "bundle", "share"]].rename(columns={"market_id": "dong_id", "share": "dong_share"})
    pieces = pieces.merge(dong_share, on=["dong_id", "bundle"])
    pieces["share"] = pieces["dong_share"] * pieces["share_in_dong"]
    return pieces[["region", "dong_id", "market_id", "bundle", "share", "n_store"]].reset_index(drop=True)


def web_extra(cfg: dict, log=print, curve_tables: dict | None = None) -> dict:
    """
    웹페이지(날짜로 보기)에 필요한 계산을 모두 함 (09 노트북, 앞 노트북 결과·전처리 결과·팀 공유 표를 읽음)
    입력: cfg 설정 / log 진행 출력 함수 / curve_tables 미리 계산한 표 {"curves"}(주면 계산 대신 씀)
    출력: dict — cal, rows, bmap, web_groups(웹 업종 묶음 15개), dong_markets·dong_stores·dong_comp·dong_region(행정동 층, 모든 묶음),
       pieces(행정동 안 상권 조각 × 묶음 몫, 모든 묶음), weather_refs(기준값·격자), curves(곡선 표: 일최고기온·일강수량 × 지역 × 웹 업종 묶음),
       curve_missing_cells(곡선 값이 없는 지역 × 웹 업종 묶음 칸), dummy_fields, seconds(걸린 초)
    알고리즘
    1. 달력·카드 행·묶음표·점포·기상 표를 준비하고 04 노트북이 저장한 팀 모형(HGAM)을 읽음.
       웹 업종 묶음 = KSIC 소분류가 팀 모형의 분석 업종에 드는 묶음 (web_model_groups)
    2. 행정동 층: 지역 → 행정동 몫(배분 규칙, 08 노트북과 같은 함수)과 추정 매출을 만듦
    3. 곡선 표: 일최고기온 격자와 일강수량 격자에서 따로 지역 × 웹 업종 묶음 효과와 부트스트랩 95% 구간을 냄
       (기준 = 프리셋 폭염 효과의 기준 기온·0mm, 실패하면 그 필드만 더미), 추정 불가 칸을 적음
    4. 행정동 안 상권 조각의 몫을 냄 (행정동 몫 × 행정동 안 조각 몫)
    """
    started = time.time()
    # 1) 재료와 팀 모형
    cal = calendar_build(cfg)
    rows = analysis_rows(cfg)
    bmap = pd.read_csv(rpath("market", "bundles.csv"), dtype={"industry_group": str, "bundle": str}).fillna({"bundle": ""})
    stores = processed("stores06")
    store_bundles = market_store_bundles(cfg, stores)
    dx = day_x_table(cfg, Weather(cfg, cal), cal)
    fitted = team_effect_model(cfg)
    web_groups = web_model_groups(cfg, bmap, fitted)
    # 2) 행정동 층 (08 노트북의 상권 추정과 같은 규칙)
    dong_markets, dong_stores = dong_units(cfg, stores)
    dong_comp, dong_region = dong_composition(cfg, rows, bmap, store_bundles, dong_stores, dong_markets)
    log(f"  행정동 층: 행정동 {len(dong_markets)}개, {time.time() - started:.0f}초")
    # 3) 곡선 표: 일최고기온 곡선과 일강수량 곡선을 따로, 지역 × 웹 업종 묶음, 부트스트랩 95% 구간
    refs = web_weather_refs(cfg, dx, cal, fitted)
    ext = curve_tables or {}
    dummy_fields = []
    groups = web_groups + [WEB_ALL]
    regions = list(get(cfg, "weather.stations"))
    grids = (("tmax_day", "temp_grid"), ("rain_sum_day", "rain_grid"))
    if "curves" in ext:
        CT = ext["curves"]
    else:
        try:
            parts = []
            for variable, grid_key in grids:
                values = refs[grid_key]
                point = team_group_curves(rows, bmap, team_weather_curves(fitted, variable, values, refs))
                draws = team_group_curves(rows, bmap, team_weather_curves(fitted, variable, values, refs, all_draws=True))
                parts.append(team_curve_table(cfg, point, draws, variable, values, refs))
            CT = pd.concat(parts, ignore_index=True)
        except Exception as e:                                 # 더미 규칙: 값을 얻지 못한 필드만 더미
            log(f"  곡선 표를 만들지 못해 더미로 채움: {type(e).__name__}: {e}")
            CT = pd.concat([make_dummy_curve_table(cfg, regions, groups, variable, refs[grid_key], refs) for variable, grid_key in grids],
                           ignore_index=True)
            dummy_fields.append("curves")
    missing_cells = sorted(set(f"{r}|{g}" for r in regions for g in groups) - set(CT["region"] + "|" + CT["group"]))
    log(f"  곡선 표: {len(CT)}행, 추정 불가 칸 {len(missing_cells)}개, {time.time() - started:.0f}초")
    # 4) 행정동 안 상권 조각의 몫 (행정동 확대 화면)
    pieces = dong_piece_shares(cfg, bmap, store_bundles, dong_stores, dong_comp)
    log(f"  행정동 안 상권 조각: {pieces[['dong_id', 'market_id']].drop_duplicates().shape[0]}개, {time.time() - started:.0f}초")
    return {"cal": cal, "rows": rows, "bmap": bmap, "web_groups": web_groups, "dong_markets": dong_markets, "dong_stores": dong_stores, "dong_comp": dong_comp,
            "dong_region": dong_region, "pieces": pieces, "weather_refs": refs, "curves": CT, "curve_missing_cells": missing_cells,
            "dummy_fields": dummy_fields, "seconds": time.time() - started}


# ==============================================================================================================
# 15. 경기 자료 (공식 데이터셋 12·13)
#   settings.md gyeonggi 절과 메인 이상기상 기준(weather.episode.events)을 쓴다. 전처리 결과는 preprocess.py 단계 8·9가 만든다
#   gg_weather   날마다 날씨와 이상기상 (전체 기간)       gg_calendar  주 분석 기간 736일의 달력
#   gg_card      경기 카드 표 읽기 (날짜 형식 맞춤)       gg_excluded  경기 분석에서 빼는 업종 코드
# ==============================================================================================================
def gg_weather(cfg: dict) -> pd.DataFrame:
    """
    경기 8개 시의 날마다 날씨와 이상기상을 만듦 (2022년 1월~2026년 3월 전체 기간)
    입력: cfg 설정(gyeonggi, weather.episode.events, weather.continuous.temperature_main, calendar)
    출력: 표 (시 × 날 행) — 전처리 gg_weather_daily 열 + temp_main(℃), 이상기상 참·거짓, any_ev, is_holiday, is_offday(토·일·공휴일)
    알고리즘
    1. 전처리 gg_weather_daily를 읽고 주 기온 temp_main을 붙임
    2. model_events마다 메인 기준으로 판정함 (min_run_days는 1이어야 함), 추석 3일의 강수 이벤트는 끔 (메인과 같음)
    3. any_ev(이상기상 중 하나라도), 공휴일, 쉬는 날을 붙임
    """
    G = get(cfg, "gyeonggi")
    wd = processed("gg_weather_daily").copy()
    wd["date"] = pd.to_datetime(wd["date"])
    wd["temp_main"] = wd[get(cfg, "weather.continuous.temperature_main")]
    evd = get(cfg, "weather.episode.events")
    E = list(model_events(cfg))
    for e in E:
        assert int(evd[e].get("min_run_days", 1) or 1) == 1
        wd[e] = _cmp(wd[evd[e]["variable"]], evd[e]["op"], evd[e]["value"])
    core = [pd.Timestamp(k) for v in G["calendar"]["chuseok_core"].values() for k in v]
    assert get(cfg, "calendar.suppress_rain_event_on_chuseok_core")
    for e in ("rain", "rain_strong"):
        wd.loc[wd["date"].isin(core), e] = False
    wd["any_ev"] = wd[E].any(axis=1)
    wd = wd.sort_values(["region", "date"]).reset_index(drop=True)
    wd["is_holiday"] = wd["date"].isin(pd.to_datetime(list(G["calendar"]["holidays"])))
    assert get(cfg, "calendar.offday") == "weekend_or_holiday"
    wd["is_offday"] = wd["date"].dt.dayofweek.ge(5) | wd["is_holiday"]
    return wd


def gg_calendar(cfg: dict) -> pd.DataFrame:
    """
    경기 주 분석 기간의 달력을 만듦 (gyeonggi.period: 2022~2025년 7~12월, 736일)
    입력: cfg 설정(gyeonggi.period·calendar, calendar.week_start·month_end_from_day)
    출력: 표 (날 736행) — date, day_idx(0부터), dow, month, year, is_holiday, is_chuseok_break, chuseok_day, is_month_end, week(월요일 시작 주 번호, 해를 넘어 이어짐)
    알고리즘
    1. supplementary 기간 날짜에서 main_months·main_years만 남김
    2. 요일·월·연도·공휴일·추석 연휴·추석 당일 전후 번호·월말을 붙임
    3. 첫날이 든 주의 월요일부터 7일씩 세어 주 번호를 매김
    """
    G = get(cfg, "gyeonggi")
    assert get(cfg, "calendar.week_start") == "monday"
    s, e = G["period"]["supplementary"]
    days = pd.date_range(s, e)
    days = days[days.month.isin(G["period"]["main_months"]) & days.year.isin(G["period"]["main_years"])]
    cal = pd.DataFrame({"date": days})
    cal["day_idx"] = range(len(cal))
    cal["dow"], cal["month"], cal["year"] = cal["date"].dt.dayofweek, cal["date"].dt.month, cal["date"].dt.year
    cal["is_holiday"] = cal["date"].isin(pd.to_datetime(list(G["calendar"]["holidays"])))
    cal["is_chuseok_break"] = False
    for y, (a, b) in G["calendar"]["chuseok_break"].items():
        cal.loc[cal["date"].between(a, b), "is_chuseok_break"] = True
    cal["chuseok_day"] = cal["date"].map({pd.Timestamp(k): v for d_ in G["calendar"]["chuseok_core"].values() for k, v in d_.items()}).fillna(0).astype(int)
    cal["is_month_end"] = cal["date"].dt.day >= get(cfg, "calendar.month_end_from_day")
    origin = days[0] - pd.Timedelta(days=int(days[0].dayofweek))                  # 첫날이 든 주의 월요일
    cal["week"] = ((cal["date"] - origin).dt.days // 7).astype(int)
    return cal


def gg_card(name: str, columns: list[str] | None = None, filters=None) -> pd.DataFrame:
    """
    경기 카드 전처리 표를 읽고 날짜를 datetime으로 바꿈
    입력: name 전처리 표 이름(gg_day_city_ind 등) / columns 읽을 열 목록 / filters parquet 행 거르기 조건(큰 표를 줄여 읽음)
    출력: 표 (시 × 업종[× 시간대·연령대] × 날 행, 표마다 다름) — date는 datetime, amt(원)·cnt(건)
    알고리즘
    1. processed 폴더의 parquet을 columns·filters로 읽음
    2. date를 datetime으로 바꿈
    """
    import pyarrow.parquet as pq
    d = pq.read_table(paths()["processed_dir"] / f"{name}.parquet", columns=columns, filters=filters).to_pandas()
    d["date"] = pd.to_datetime(d["date"])
    return d


def gg_excluded(cfg: dict) -> list[str]:
    """
    경기 분석 제외 업종 코드를 펼친 목록으로 냄
    입력: cfg 설정(gyeonggi.industry.exclude, 사유 → 코드 목록)
    출력: 업종 코드 목록
    알고리즘
    1. 사유별 목록을 하나로 이어 붙임
    """
    return [c for v in get(cfg, "gyeonggi.industry.exclude").values() for c in v]




