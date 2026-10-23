"""분석 함수: 분석 노트북(notebooks/01~15)이 부르는 계산을 모두 모았습니다.

노트북은 이 파일의 함수를 불러 계산하고, 결과를 표와 그림으로 보여 줍니다. 목차 (절 번호)
   1 달력                          2 날씨 표와 이상기상 판정          3 카드 매출 배열과 빈 날 처리
   4 여러 검정의 p값 보정(BH)       5 그림 도구                        6 가설 항이 작동하는 날
   7 분석 칸, 흡수 회귀, 부트스트랩, 교차검증                          8 가설 검정의 재료 (8-2 날씨 연속값으로 보는 가설 검정)
   9 기준 기온과 보조 표            10 평상시 날과 분할표              11 이상기상 도중 매출이 평소와 달랐던 조합
  13 상권 추정 (13-2 팀 모형으로 내는 효과)                            14 상권 정의 목록과 웹페이지 내보내기
  15 경기 자료 (달력, 날씨와 이상기상, 분석 칸)

용어
- 칸: 분석 단위가 되는 조합입니다 (예: 지역 × 업종, 지역 × 업종 × 연령대). 칸마다 184일(2025-07-01~12-31)의 매출이 있습니다.
- 이상기상: 폭염일, 강수일, 강한 비, 고습도일, 한파일. 정의는 settings.md의 weather.episode.events에 있습니다.
- 평상시 날: 이상기상도 공휴일도 아닌 날
- 모형: 효과와 예측은 팀 모델링(code/modeling.py)에서 옵니다. 효과는 업종별 HGAM 하나이고(08 노트북이 저장, 상권 추정은 13-2절),
  기준·다중선형회귀·XGBoost·LightGBM은 성능 비교표에만 있습니다.
  이 파일에 있는 모형은 가설 검정 모형(8절)뿐입니다.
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
import zlib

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
        6. any_ev = model_events(role이 main·secondary·control) 중 하나라도 참, events를 넘겼으면 넘긴 이벤트 중 하나라도 참 (열대야 같은 가설 전용 이벤트는 넣지 않음)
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
# 6. 가설 항이 작동하는 날
#   날씨·달력·기상특보 자료만 쓴다 (매출은 보지 않는다). 0/1 가설 항이 켜지는 날이 얼마나 되는지 본다 (02 노트북 6절).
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


# 대회 가설 검정 39줄(04 노트북 0절)의 작동하는 날 규칙: (검정 ID, 지역 범위, 규칙). 지역 범위: 각 = 지역마다 한 검정 / 합 = 두 지역을 합친 한 검정 / 춘천
HYP_TESTS = [("H1a", "각", "heat"), ("H1b", "각", "rain"), ("H2-R", "각", "rain"), ("H2-H", "각", "heat"),
             ("H3", "각", "heat_spell_2plus"), ("H4", "각", "rain_prev"), ("H6", "합", "rain"), ("H7", "각", "humid"),
             ("N1", "각", "heat_offday"), ("N2a", "춘천", "rain"), ("N2b", "춘천", "rain"), ("N3a", "각", "rain"),
             ("N3b", "각", "rain"), ("N4", "각", "rain_slot_18_vs_12"), ("N5", "각", "heat"), ("N6", "각", "heat"),
             ("N7", "각", "rain_next"), ("N8", "각", "weak_rain"), ("N9", "각", "sunshine"), ("N10", "각", "warning_rain"),
             ("N14", "각", "tropical_night")]
HYP_RULE_KR = {"heat": "폭염일", "rain": "강수일", "humid": "고습도일", "heat_spell_2plus": "폭염 기간의 2번째 날 이후",
               "rain_prev": "전날이 강수일인 날", "rain_next": "다음 날이 강수일인 날", "heat_offday": "쉬는 날인 폭염일",
               "weak_rain": "약한 비 날", "sunshine": "일조 자료가 있는 날", "warning_rain": "호우특보 발효일",
               "tropical_night": "열대야가 끝난 날", "rain_slot_18_vs_12": "강수 구간 수 (18~23시와 12~17시 중 적은 쪽)"}


def day_indicators(cfg: dict, W, cal: pd.DataFrame) -> pd.DataFrame:
    """
    가설 항이 작동하는 날 표시를 지역 × 날로 만듦
    입력: cfg 설정(weather.derived.weak_rain_mm) / W 기상 표 묶음(Weather) / cal 달력(184일)
    출력: 표 (지역 × 날, 2 × 184행) — 이상기상 판정 열, date, is_offday, rain_sum_day(mm), sunshine_day(시간), heat_pos(폭염 기간 순번),
       heat_spell_2plus, heat_offday, rain_prev, rain_next, weak_rain, sunshine, warning_rain (참·거짓)
    알고리즘
    1. 일 단위 이상기상 판정에 달력의 쉬는 날과 일강수량·일조를 붙임
    2. 폭염 기간 순번(event_runs)으로 2번째 날 이후를 표시하고, 쉬는 날인 폭염일을 표시함
    3. 지역마다 전날·다음 날 강수일을 표시함
    4. 일강수량이 weak_rain_mm 구간이면 약한 비, 일조 자료가 있으면 sunshine
    5. 전처리 warning_daily의 호우특보 발효일을 붙임 (없으면 거짓)
    """
    fd = W.flags("day").merge(cal[["day_idx", "date", "is_offday"]], on="day_idx")
    fd = fd.merge(W.day[["region", "day_idx", "rain_sum_day", "sunshine_day"]], on=["region", "day_idx"]).sort_values(["region", "day_idx"])
    fd = fd.reset_index(drop=True)
    fd["heat_pos"] = event_runs(fd, "heat")[1]
    fd["heat_spell_2plus"] = fd["heat"] & fd["heat_pos"].ge(2)
    fd["heat_offday"] = fd["heat"] & fd["is_offday"]
    fd["rain_prev"] = fd.groupby("region")["rain"].shift(1, fill_value=False).astype(bool)
    fd["rain_next"] = fd.groupby("region")["rain"].shift(-1, fill_value=False).astype(bool)
    lo, hi = get(cfg, "weather.derived.weak_rain_mm")
    fd["weak_rain"] = fd["rain_sum_day"].ge(lo) & fd["rain_sum_day"].lt(hi)
    fd["sunshine"] = fd["sunshine_day"].notna()
    w = processed("warning_daily")
    w = w[w["type"].eq("호우")][["region", "date", "on"]].rename(columns={"on": "warning_rain"})
    fd = fd.merge(w, on=["region", "date"], how="left")
    fd["warning_rain"] = fd["warning_rain"].fillna(False).astype(bool)
    return fd


def active_days(cfg: dict, fd: pd.DataFrame, fs: pd.DataFrame) -> pd.DataFrame:
    """
    처음 적은 0/1 가설 항이 작동하는 날 수를 검정 × 지역마다 셈
    입력: cfg 설정(hypotheses.min_active_days, time_unit.slots) / fd 날 표시(day_indicators, 지역 × 날) /
       fs 6시간 구간 판정(민감도 설정 time_unit_slot6h의 Weather.flags("slot6h"), 지역 × 날 × 구간, 가설 N4용)
    출력: 표 (검정 × 지역, 39행) — 검정, 지역, 작동하는 날 규칙, 작동하는 날 수(일), 최소 기준, 기준 이상(참·거짓)
    알고리즘
    1. 지역마다 규칙별로 참인 날 수를 셈
    2. N4 규칙은 18~23시와 12~17시 강수 구간 수 중 적은 쪽으로 셈
    3. HYP_TESTS마다 지역 범위(각·합·춘천)에 맞춰 줄을 만듦 (합은 두 지역 중 적은 날 수)
    4. 최소 기준과 기준 이상 여부를 붙임
    """
    k = get(cfg, "hypotheses.min_active_days")
    slots = get(cfg, "time_unit.slots")
    ev, af = slots.index("18_23"), slots.index("12_17")
    count = {}
    for r in fd["region"].unique():
        q = fd[fd["region"] == r]
        count[r] = {rule: int(q[rule].sum()) for rule in set(HYP_RULE_KR) - {"rain_slot_18_vs_12"}}
        s = fs[fs["region"] == r]
        count[r]["rain_slot_18_vs_12"] = int(min(s.loc[s["slot_idx"] == ev, "rain"].sum(), s.loc[s["slot_idx"] == af, "rain"].sum()))
    rows = []
    for tid, scope, rule in HYP_TESTS:
        regions = list(count) if scope in ("각", "합") else [scope]
        if scope == "합":
            n = min(count[r][rule] for r in regions)
            rows.append({"검정": tid, "지역": "두 지역", "작동하는 날 규칙": HYP_RULE_KR[rule], "작동하는 날 수": n})
        else:
            for r in regions:
                rows.append({"검정": tid, "지역": r, "작동하는 날 규칙": HYP_RULE_KR[rule], "작동하는 날 수": count[r][rule]})
    out = pd.DataFrame(rows)
    out["최소 기준"] = k
    out["기준 이상"] = out["작동하는 날 수"] >= k
    return out


# ==============================================================================================================
# 7. 분석 칸, 흡수 회귀, 주 단위 클러스터 표준오차, 부트스트랩, 교차검증
#   칸: 지역 × 업종(I), 지역 × 업종 × 연령대(IA), 지역 × 업종 × 6시간 구간(S), 거주 구분 × 업종(카드 데이터2).
#     10대 칸과 빈 날이 많은 칸은 뺀다 (card.age.teen, card.sparse_cells)
#     빈 날이 많은 칸 = 184일 중 매출이 없는 날(0원이거나 칸 행이 없는 날)의 비중이 card.age.sparse_zero_day_share를 넘는 칸
#   P(검정 모형): 흡수 묶음(보통 업종)마다 [칸 더미 + 달력 더미]로 y와 설명 변수를 먼저 회귀해 뺀 뒤(FWL),
#     남은 값으로 이상기상·가설 항의 공통 계수를 추정한다. 계수는 모든 항을 한꺼번에 넣은 회귀와 같다.
#     표준오차는 주 단위 클러스터(클러스터 수가 적을 때의 보정 G/(G-1)·(n-1)/(n-k), k는 흡수한 모수 포함).
#     p값과 95% 구간은 주 단위 wild 클러스터 부트스트랩(wild_t, wild_het)으로 구하고, t분포(자유도 G-1) p값은 참고로만 남긴다
#   교차검증(cv_compare): 한 주씩 빼고 맞춘 뒤 뺀 주를 예측해, 가설 항을 넣은 모형과 뺀 모형의 오차를 비교한다
#   모든 결과는 탐색적이다
# ==============================================================================================================
AGE_ORDER = {"20대": 0, "30대": 1, "40대": 2, "50대": 3, "60대 이상": 4}          # 연령순번 (04 노트북 0절)
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])   # Webb 6점 가중치 (확률 1/6씩)


def rng_for(cfg: dict, key: str) -> np.random.Generator:
    """
    이름으로 정해지는 난수 생성기를 만듦
    입력: cfg 설정(model.random_seed) / key 난수 이름(글자)
    출력: numpy Generator (같은 시드·이름이면 실행 순서와 상관없이 같은 난수)
    알고리즘
    1. [시드, crc32(이름)]으로 default_rng를 만듦
    """
    return np.random.default_rng([get(cfg, "model.random_seed"), zlib.crc32(key.encode("utf-8"))])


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


def card2_rows(cfg: dict) -> pd.DataFrame:
    """
    카드 데이터2 관측 행에 거주 구분(현지인·외지인)을 붙임
    입력: cfg 설정(card.corporate, region.card2_local_sido, card.outsider.unknown_residence)
    출력: 표 (카드 데이터2 행: 날 × 지역 × 업종 × 성별 × 연령대 × 거주 시도) — card2 열 + resid_grp("현지인"·"외지인"), amount(원)
    알고리즘
    1. 전처리 card2에서 0으로 채운 행을 빼고 분석 대상 업종만 남김
    2. 법인을 빼는 설정이면 법인 행을 뺌
    3. 거주 시도가 region.card2_local_sido[지역]과 같으면 현지인, 정보없음이면 빈 값, 나머지는 외지인
    4. 거주 정보가 없는 행을 뺌
    """
    c = processed("card2")
    c = c[~c["is_filled"] & c["is_target"]].copy()
    if get(cfg, "card.corporate") == "exclude":
        c = c[c["sex"].ne(get(cfg, "card.corporate_code"))]
    local = c["region"].map(get(cfg, "region.card2_local_sido"))
    unknown = get(cfg, "card.outsider.unknown_residence")
    c["resid_grp"] = np.where(c["residence"].eq(local), "현지인", np.where(c["residence"].eq(unknown), "", "외지인"))
    return c[c["resid_grp"].ne("")]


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


def absorber(df: pd.DataFrame, group_cols: list[str], cal_X: pd.DataFrame):
    """
    같은 흡수(묶음마다 칸 더미 + 달력)를 여러 열에 빠르게 다시 적용하는 함수를 만듦
    입력: df 긴 표(칸 × 날 행) / group_cols 흡수 묶음 열 목록 / cal_X 달력 더미(날 수 × 항 수)
    출력: 함수 f(Y) → 잔차 (Y는 (행 수, 열 수) 배열, df 행 순서)
    알고리즘
    1. 묶음마다 _Z를 특잇값 분해하고 가장 큰 특잇값의 1e-10배보다 큰 방향의 정규직교 기저 Q를 저장함
    2. f는 묶음마다 Y − Q(QᵀY)를 계산함
    """
    g, c, d = _codes(df, group_cols)
    C = cal_X.to_numpy(float)
    parts = []
    for gv, idx in _split(g).items():
        Z = _Z(c[idx], d[idx], C, np.unique(c[idx]))
        U, s, _ = np.linalg.svd(Z[:, Z.any(axis=0)], full_matrices=False)
        parts.append((idx, U[:, s > s[0] * 1e-10]))

    def f(Y):
        """
        저장한 사영으로 Y를 흡수한 잔차를 냄
        입력: Y 배열 (행 수, 열 수), df 행 순서 (원래 또는 부트스트랩 log 매출)
        출력: 잔차 배열 (Y와 같은 모양)
        알고리즘
        1. 묶음마다 Y − Q(QᵀY)를 계산함 (Q = 칸 더미 + 달력의 정규직교 기저)
        """
        R = np.empty_like(Y)
        for idx, Q in parts:
            R[idx] = Y[idx] - Q @ (Q.T @ Y[idx])
        return R
    return f


def wild_t(y: np.ndarray, X: np.ndarray, L: np.ndarray, cl, k_abs: int, resid_fn, reps: int, rng, chunk: int = 100,
           ci: bool = True) -> dict:
    """
    선형 결합 L·β를 wild 클러스터 부트스트랩-t(Webb 가중치, model.coef_test)로 검정함
    입력: y 흡수 뒤 log 매출 잔차 (행 수,) / X 흡수 뒤 설명 변수 잔차 (행 수, 열 수) / L 선형 결합 가중치 (열 수,) / cl 주 클러스터 라벨 (행 수,) /
       k_abs 흡수한 모수 수 / resid_fn 같은 흡수를 다시 적용하는 함수(absorber) / reps 부트스트랩 횟수(model.coef_test.reps) / rng 난수 생성기 /
       chunk 한 번에 뽑는 횟수 / ci 95% 구간을 낼지
    출력: dict — est(L·b, log 단위), se_t(주 클러스터 표준오차), p(부트스트랩 p), lo·hi(95% 구간, ci일 때)
    알고리즘
    1. b = (XᵀX)⁺Xᵀy, w = X(XᵀX)⁺L로 L·b = w·y를 만듦
    2. 주 클러스터 표준오차(소표본 보정 G/(G−1)·(n−1)/(n−k−k_abs))와 t = L·b/se를 계산함
    3. 귀무 L·β = 0을 넣은 제한 계수로 적합값을 만들고, draws로 t*를 reps개 뽑음
    4. p = (1 + |t*| ≥ |t| 개수) / (1 + reps) (클러스터가 적고 이상기상 주가 몇 개뿐일 때 t분포 p가 너무 작아지는 문제를 줄임)
    5. ci면 비제한 적합값으로 t* = (L·b* − L·b)/se*를 뽑아 |t*|의 95% 백분위 q로 L·b ± q·se를 냄
    """
    A = np.linalg.pinv(X.T @ X)
    b = A @ (X.T @ y)
    AL = A @ L
    w = X @ AL                                              # L·b = w·y
    codes, uniq = pd.factorize(np.asarray(cl))
    n, G = len(y), len(uniq)
    corr = G / (G - 1) * (n - 1) / (n - X.shape[1] - k_abs)
    Wg = np.zeros((G, n))
    Wg[codes, np.arange(n)] = 1.0

    def num_se(Y):
        """
        열마다 L·b와 주 클러스터 표준오차를 냄
        입력: Y 배열 (행 수, 열 수), 열 = 원래 또는 부트스트랩 y (흡수 뒤, log 매출)
        출력: (L·b 배열 (열 수,), 표준오차 배열 (열 수,))
        알고리즘
        1. 잔차 U = Y − X(XᵀX)⁺XᵀY
        2. 주마다 w·U를 합하고 제곱합 × 소표본 보정의 제곱근을 표준오차로 둠
        3. L·b = w·Y
        """
        U = Y - X @ (A @ (X.T @ Y))
        s = Wg @ (w[:, None] * U)
        return w @ Y, np.sqrt((s ** 2).sum(axis=0) * corr)

    est, se = num_se(y[:, None])
    est, se = float(est[0]), float(se[0])
    t_obs = est / se

    def draws(fit, center):
        """
        부트스트랩 t* 값을 reps개 뽑음
        입력: fit 적합값 배열 (행 수,), log 매출 / center t*의 중심(제한 모형이면 0, 비제한이면 L·b 추정값)
        출력: t* 배열 (reps,)
        알고리즘
        1. 잔차 = y − fit
        2. chunk개씩 주마다 Webb 가중치를 뽑아 y* = fit + 잔차 × 가중치를 만듦
        3. resid_fn으로 다시 흡수하고 num_se로 (L·b* − center)/se*를 계산함
        4. reps개가 될 때까지 이어 붙임
        """
        res, out, done = y - fit, [], 0
        while done < reps:
            m = min(chunk, reps - done)
            v = rng.choice(WEBB, size=(G, m))[codes]
            nm, sd = num_se(resid_fn(fit[:, None] + res[:, None] * v))
            out.append((nm - center) / sd)
            done += m
        return np.concatenate(out)

    br = b - AL * (L @ b) / (L @ AL)
    t0 = draws(X @ br, 0.0)
    r = {"est": est, "se_t": se, "p": float((1 + (np.abs(t0) >= abs(t_obs)).sum()) / (1 + reps))}
    if ci:
        q = float(np.percentile(np.abs(draws(X @ b, est)), 95))
        r.update(lo=est - q * se, hi=est + q * se)
    return r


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


def wild_het(y: np.ndarray, Xu: np.ndarray, het_idx: list[int], Xr: np.ndarray, com_idx: int, cl, reps: int, rng, chunk: int = 100,
             scale: float = 1.0):
    """
    업종 사이 이질성을 제한 wild 클러스터 부트스트랩으로 검정함 (model.heterogeneity_test)
    입력: y log 매출 (행 수,), 흡수 뒤 잔차여도 됨 / Xu 업종별 항 모형의 설명 변수 (행 수, 열 수) / het_idx Xu에서 업종별 항의 열 번호 목록 /
       Xr 공통 효과 모형의 설명 변수 (행 수, 열 수) / com_idx Xr에서 공통 항의 열 번호 / cl 주 클러스터 라벨 (행 수,) / reps 부트스트랩 횟수 /
       rng 난수 생성기 / chunk 한 번에 뽑는 횟수 / scale 잔차 배율(흡수로 작아진 잔차를 되돌리는 sqrt(n/(n−k)))
    출력: (S(log 계수 차이 제곱합), p, 업종별 계수 배열 (업종 수,), 공통 계수(수))
    알고리즘
    1. 두 모형의 사영 행렬로 업종별 계수와 공통 계수를 구함
    2. S = Σ(업종별 계수 − 공통 계수)²
    3. 귀무(공통 효과) 모형의 적합값과 잔차 × scale을 만듦 (S가 표준화되지 않은 통계량이라 배율을 되돌림)
    4. chunk개씩 주마다 같은 Webb 가중치로 y*를 만들어 S*를 계산함
    5. p = (1 + S* ≥ S 개수) / (1 + reps)
    """
    Pu = np.linalg.pinv(Xu.T @ Xu) @ Xu.T
    Pr = np.linalg.pinv(Xr.T @ Xr) @ Xr.T
    bu, br = Pu @ y, Pr @ y
    S = float(((bu[het_idx] - br[com_idx]) ** 2).sum())
    fr = Xr @ br
    ur = (y - fr) * scale
    codes, uniq = pd.factorize(np.asarray(cl))
    ge, done = 0, 0
    while done < reps:
        m = min(chunk, reps - done)
        v = rng.choice(WEBB, size=(len(uniq), m))[codes]
        Ys = fr[:, None] + ur[:, None] * v
        s = (((Pu @ Ys)[het_idx] - (Pr @ Ys)[com_idx]) ** 2).sum(axis=0)
        ge += int((s >= S).sum())
        done += m
    return S, (1 + ge) / (1 + reps), bu[het_idx], float(br[com_idx])


def cv_compare(df: pd.DataFrame, ycol: str, cols_with: list[str], cols_without: list[str], group_cols: list[str],
               cal_X: pd.DataFrame, active: str, block: str = "week") -> dict:
    """
    블록(주)을 하나씩 빼는 교차검증으로 가설 항을 넣은 모형과 뺀 모형의 예측 오차를 비교함
    입력: df 긴 표(칸 × 날 행) / ycol 결과 열(log 매출) / cols_with 가설 항을 넣은 모형의 열 / cols_without 뺀 모형의 열 / group_cols 흡수 묶음 열 /
       cal_X 달력 더미(날 수 × 항 수) / active 작동하는 날 열(0/1) / block 블록 열(evaluation.cv_block, 주)
    출력: dict — mae_with·mae_without(log 매출 절대오차 평균), cv_n(비교한 행 수), cv_unpredictable(예측할 수 없어 뺀 행 수), cv_improved(넣은 모형이 더 작은지)
    알고리즘
    1. 두 모형의 열을 합친 목록을 만들고 묶음·칸·날 번호를 얻음
    2. 블록마다 그 블록을 뺀 학습 행으로 y와 X를 흡수(_absorb_fit)하고, 잔차로 두 모형의 계수를 최소제곱으로 구함
    3. 뺀 블록의 작동하는 날 행에서 흡수 부분 예측 + (X − 흡수 부분의 X 예측) × 계수로 y를 예측함
    4. 학습에 없는 칸이나 학습에 한 번도 없던 달력 항이 필요한 행은 두 모형 모두에서 뺌
    5. 절대오차를 모아 평균을 비교함
    """
    U = list(dict.fromkeys(cols_with + cols_without))
    jw = [U.index(x) for x in cols_with]
    jo = [U.index(x) for x in cols_without]
    g, c, d = _codes(df, group_cols)
    C = cal_X.to_numpy(float)
    y = df[ycol].to_numpy(float)
    X = df[U].to_numpy(float)
    act = df[active].to_numpy(bool)
    w = df[block].to_numpy()
    ew, eo, n_bad = [], [], 0
    for wk in np.unique(w):
        tr, te = np.flatnonzero(w != wk), np.flatnonzero((w == wk) & act)
        if len(te) == 0:
            continue
        R, _, store = _absorb_fit(np.column_stack([y[tr], X[tr]]), g[tr], c[tr], d[tr], C)
        bw = np.linalg.lstsq(R[:, 1:][:, jw], R[:, 0], rcond=None)[0]
        bo = np.linalg.lstsq(R[:, 1:][:, jo], R[:, 0], rcond=None)[0]
        pw, po = np.full(len(te), np.nan), np.full(len(te), np.nan)
        for gv, ii in _split(g[te]).items():
            if gv not in store:
                continue
            cells, keep, coef = store[gv]
            rows = te[ii]
            Z = _Z(c[rows], d[rows], C, cells)
            ok = ~(Z[:, ~keep] != 0).any(axis=1) & np.isin(c[rows], cells)
            base = Z[:, keep] @ coef                       # [행, 1 + 열]: 흡수 부분의 y 예측과 X 예측
            pw[ii] = np.where(ok, base[:, 0] + (X[rows][:, jw] - base[:, 1:][:, jw]) @ bw, np.nan)
            po[ii] = np.where(ok, base[:, 0] + (X[rows][:, jo] - base[:, 1:][:, jo]) @ bo, np.nan)
        ok = ~np.isnan(pw) & ~np.isnan(po)
        n_bad += int((~ok).sum())
        ew.append(np.abs(y[te][ok] - pw[ok]))
        eo.append(np.abs(y[te][ok] - po[ok]))
    ew, eo = np.concatenate(ew), np.concatenate(eo)
    return {"mae_with": float(ew.mean()), "mae_without": float(eo.mean()), "cv_n": int(len(ew)), "cv_unpredictable": n_bad,
            "cv_improved": bool(ew.mean() < eo.mean())}



# ==============================================================================================================
# 8. 가설 검정의 재료: 날 표, 계수 검정과 이질성 검정, 분석 표. 모든 결과는 탐색적이다
#   coef_test(계수 검정)와 het_test(업종 사이 이질성 검정)는 (자료, 모형의 열, 검정할 선형 결합, 작동하는 날)을 받아 돌린다.
#   검정마다 무엇을 넣는지는 8-2절에 있다. 채택·기각 판정은 하지 않는다. 가설의 목록과 방향은 HYP_TESTS, HYP_DIR에 있다
# ==============================================================================================================
HYP_DIR = {"H1a": 0, "H1b": 0, "H2-R": -1, "H2-H": -1, "H3": 0, "H4": 0, "H6": -1, "H7": -1, "N1": -1, "N2a": -1, "N2b": -1,
           "N3a": -1, "N3b": 1, "N4": -1, "N5": 1, "N6": 1, "N7": -1, "N8": -1, "N9": 1, "N10": -1, "N14": 0}   # 가설마다 처음 적은 방향
HEAT_CHECK = {"H1a", "H2-H", "H3", "N1", "N5", "N6"}       # 폭염 항이 든 검정: 달력의 월을 주로 바꾼 모형으로도 맞춘다
HET_TESTS = {"H1a", "H1b", "H4"}
HYP_CELL_KR = {"I": "지역 × 업종", "IA": "지역 × 업종 × 연령대", "S": "지역 × 업종 × 6시간 구간", "R": "거주 구분 × 업종",
               "K": "지역 × 업종 × 결과 종류", "T": "춘천 외지인 방문자 (날마다 하나)"}
HYP_TERM_KR = {"H1a": "폭염 × 업종", "H1b": "강수일 × 업종", "H2-R": "강수일 × 연령순번", "H2-H": "폭염 × 연령순번",
               "H3": "폭염 × (폭염 기간의 몇 번째 날 − 1)", "H4": "전날 강수일 × 업종", "H6": "강수일 × 춘천", "H7": "고습도",
               "N1": "폭염 × 쉬는 날", "N2a": "강수일 (외지인 방문자)", "N2b": "강수일 × 외지인", "N3a": "강수일: 건수 − 건당 금액",
               "N3b": "강수일 (건당 금액, 편의점)", "N4": "강수: 18~23시 − 12~17시", "N5": "폭염일: 06~11시 − 12~17시",
               "N6": "폭염 (백화점·쇼핑몰·면세점)", "N7": "다음 날 강수일", "N8": "약한 비", "N9": "일조시간 (여가형)",
               "N10": "호우특보 (일강수량 통제)", "N14": "열대야"}


def day_x_table(cfg: dict, W, cal: pd.DataFrame) -> pd.DataFrame:
    """
    일 단위 설명 변수 표를 만듦 (참·거짓은 0/1 실수)
    입력: cfg 설정(weather.derived.spell_day_cap) / W 기상 표 묶음(Weather) / cal 달력(184일)
    출력: 표 (지역 × 날, 2 × 184행) — region, day_idx, 이상기상 0/1, 가설 항 재료(day_indicators 열), heat_spell_n(폭염 기간 순번 − 1, cap까지),
       temp_main(일최고기온 ℃), rain_sum_day(mm), sunshine_day(시간). date 열은 뺌
    알고리즘
    1. day_indicators로 날 표시를 만듦
    2. heat_spell_n = 폭염일이면 min(순번, spell_day_cap) − 1, 아니면 0
    3. 일 단위 주 기온 temp_main을 붙임
    4. 참·거짓 열을 0/1 실수로 바꾸고 date를 뺌
    """
    fd = day_indicators(cfg, W, cal)
    cap = get(cfg, "weather.derived.spell_day_cap")
    fd["heat_spell_n"] = np.where(fd["heat"], np.minimum(fd["heat_pos"], cap) - 1, 0).astype(float)
    fd = fd.merge(W.grid("day")[["region", "day_idx", "temp_main"]], on=["region", "day_idx"], how="left")
    for k in fd.columns:
        if fd[k].dtype == bool:
            fd[k] = fd[k].astype(float)
    return fd.drop(columns=["date"])


def slot_x_table(cfg6: dict, W6, fdx: pd.DataFrame) -> pd.DataFrame:
    """
    6시간 구간 설명 변수 표를 만듦
    입력: cfg6 6시간 구간 민감도 설정(time_unit_slot6h) / W6 그 설정의 기상 표 묶음(Weather) / fdx 일 단위 설명 변수(day_x_table, 지역 × 날)
    출력: 표 (지역 × 날 × 구간, 2 × 184 × 4행) — region, day_idx, slot_idx, 구간 기준 이상기상(model_events, 0/1 실수), heat_day(일 단위 폭염일 0/1)
    알고리즘
    1. W6.flags("slot6h")에서 model_events 열만 남기고 0/1 실수로 바꿈
    2. 일 단위 폭염일을 heat_day로 붙임
    """
    fs = W6.flags("slot6h")
    fs = fs[["region", "day_idx", "slot_idx"] + list(model_events(cfg6))].copy()
    for k in model_events(cfg6):
        fs[k] = fs[k].astype(float)
    return fs.merge(fdx[["region", "day_idx", "heat"]].rename(columns={"heat": "heat_day"}), on=["region", "day_idx"], how="left")


def subset_industries(cfg: dict, tid: str, rows: pd.DataFrame) -> list[str]:
    """
    가설의 부분 업종 목록을 냄
    입력: cfg 설정(hypotheses.subsets) / tid 가설 ID(예: N3b, N6, N9) / rows 카드 행(analysis_rows, industry·industry_group 열)
    출력: 업종 이름 목록 (정렬)
    알고리즘
    1. subsets[tid]의 업종 이름과, 그 KSIC 소분류(groups)에 드는 분석 대상 업종을 합침
    2. 설정의 업종 이름이 카드 업종에 없으면 오류
    """
    s = get(cfg, "hypotheses.subsets")[tid]
    inds = set(s["industries"]) | set(rows.loc[rows["industry_group"].isin(s["groups"]), "industry"])
    missing = set(s["industries"]) - set(rows["industry"])
    assert not missing, f"{tid}: 카드 업종에 없는 이름 {missing}"
    return sorted(inds)


def coef_test(cfg: dict, d: pd.DataFrame, ycol: str, cols: list[str], L: dict, cols_without: list[str], active: str,
              group_cols: list[str], cal_X: pd.DataFrame, rng, cal_Xw: pd.DataFrame | None = None, cv: bool = True) -> tuple[dict, pd.Series]:
    """
    흡수 회귀 검정 모형에서 선형 결합 L을 검정함
    입력: cfg 설정(model.coef_test, model.se_pooled) / d 긴 표(칸 × 날 행) / ycol 결과 열(log 매출) / cols 모형의 열 / L 검정할 결합 {열 이름: 가중치} /
       cols_without 가설 항을 뺀 모형의 열(교차검증용) / active 작동하는 날 열 / group_cols 흡수 묶음 열 / cal_X 달력 더미(날 수 × 항 수) / rng 난수 생성기 /
       cal_Xw 주 고정효과 달력 더미(주면 점검) / cv 교차검증을 할지
    출력: (결과 dict — est(log 단위), se_t, p(부트스트랩), lo·hi, p_t·lo_t·hi_t(t분포 참고), method, n(행 수), n_cell, G(주 수), n_active,
       [est_week, p_week], [cv 결과] 또는 status, 계수 Series (cols 순서, log 단위))
    알고리즘
    1. 설정이 wild 클러스터 부트스트랩-t·주 클러스터·Webb인지 확인함
    2. 쓰는 열에 빈 값이 있는 행을 뺌. 행이 없으면 "검정할 칸 없음", 검정할 항이 모형에 없으면 "해당 없음"으로 돌려줌
    3. absorb로 y와 cols를 흡수하고 ols_cluster로 계수와 주 클러스터 공분산을 구함
    4. lin_test로 t분포(자유도 G − 1) 참고 p를, wild_t로 부트스트랩 p와 95% 구간을 냄
    5. cal_Xw가 있으면 주 고정효과로 다시 흡수해 같은 결합을 계산함
    6. cv면 cv_compare 결과를 더함
    """
    ct = get(cfg, "model.coef_test")
    assert ct["method"] == "wild_cluster_bootstrap_t" and ct["cluster"] == "week" and ct["weights"] == "webb"
    assert ct["ci"] == "unrestricted_symmetric_t" and get(cfg, "model.se_pooled") == "cluster_week"
    need = list(dict.fromkeys([ycol] + cols + cols_without))
    d = d[d[need].notna().all(axis=1)].reset_index(drop=True)
    if d.empty:                                              # 검정할 칸이 없음 (예: 그 지역에 해당 업종 매출이 없거나 빈 날이 많은 칸뿐)
        return {"est": np.nan, "p": np.nan, "n": 0, "n_cell": 0, "status": "검정할 칸 없음"}, pd.Series(dtype=float)
    if not any(x in cols for x in L):                        # 검정할 항이 모형에 없음 (예: 민감도 설정 no_humid의 H7)
        return {"est": np.nan, "p": np.nan, "n": len(d), "n_cell": d["cell"].nunique(), "status": "해당 없음 (검정할 항이 모형에 없음)"},             pd.Series(dtype=float)
    R, k = absorb(d, [ycol] + cols, group_cols, cal_X)
    b, V, _, G = ols_cluster(R[:, 0], R[:, 1:], d["week"], k)
    Lv = np.array([L.get(x, 0.0) for x in cols])
    lt = lin_test(b, V, Lv, G - 1)
    res = wild_t(R[:, 0], R[:, 1:], Lv, d["week"], k, absorber(d, group_cols, cal_X), ct["reps"], rng)
    res.update(p_t=lt["p"], lo_t=lt["lo"], hi_t=lt["hi"], method=f"wild 클러스터 부트스트랩-t {ct['reps']}회",
               n=len(d), n_cell=d["cell"].nunique(), G=G, n_active=int(d[active].astype(bool).sum()))
    if cal_Xw is not None:
        Rw, kw = absorb(d, [ycol] + cols, group_cols, cal_Xw)
        bw, Vw, _, Gw = ols_cluster(Rw[:, 0], Rw[:, 1:], d["week"], kw)
        t = lin_test(bw, Vw, Lv, Gw - 1)
        res.update(est_week=t["est"], p_week=t["p"])
    if cv:
        res.update(cv_compare(d, ycol, cols, cols_without, group_cols, cal_X, active))
    return res, pd.Series(b, index=cols)


def het_test(cfg: dict, d: pd.DataFrame, ycol: str, base: list[str], het: str, active: str, group_cols: list[str],
             cal_X: pd.DataFrame, rng, cal_Xw: pd.DataFrame | None = None, rng_w=None, cv: bool = True) -> tuple[dict, pd.DataFrame]:
    """
    업종 사이 이질성을 검정함: het 항을 업종마다 따로 둔 모형과 공통 효과 하나인 모형을 비교
    입력: cfg 설정(model.heterogeneity_test) / d 긴 표(칸 × 날 행, industry 열) / ycol 결과 열(log 매출) / base 공통 모형의 열(het 포함) / het 업종마다 나눌 항 /
       active 작동하는 날 열 / group_cols 흡수 묶음 열 / cal_X 달력 더미 / rng 난수 생성기 / cal_Xw 주 고정효과 달력 더미(주면 점검) /
       rng_w 주 고정효과 점검용 난수 생성기 / cv 교차검증을 할지
    출력: (결과 dict — est(S, 업종별 계수와 공통 계수 차이 제곱합), p, method, n, n_cell, G, n_active, common(공통 계수, log 단위), n_industry,
       sd_industry(업종별 계수 표준편차), [est_week, p_week], [cv 결과], 업종별 계수 표 (업종마다 한 행) — industry, coef, common)
    알고리즘
    1. 설정을 확인하고 쓰는 열에 빈 값이 있는 행을 뺌
    2. het가 0이 아닌 날이 있는 업종마다 het × 업종 열을 만듦
    3. 가설 항을 넣은 모형 = het × 업종 + (base − het), 뺀 모형 = base
    4. run으로 흡수 뒤 wild_het을 돌려 S·p·계수를 냄
    5. cal_Xw가 있으면 주 고정효과로 한 번 더 돌림
    6. cv면 두 모형의 cv_compare 결과를 더함
    """
    ht = get(cfg, "model.heterogeneity_test")
    assert ht["method"] == "restricted_wild_cluster_bootstrap" and ht["cluster"] == "week" and ht["weights"] == "webb"
    assert ht["statistic"] == "sum_sq_dev_from_common"
    d = d[d[[ycol] + base].notna().all(axis=1)].reset_index(drop=True)
    inds = [i for i in sorted(d["industry"].unique()) if d.loc[d["industry"].eq(i), het].ne(0).any()]
    hcols = [f"{het}__{i}" for i in inds]
    d = pd.concat([d, pd.DataFrame({h: d[het].to_numpy() * d["industry"].eq(i).to_numpy() for h, i in zip(hcols, inds)})], axis=1)
    rest = [x for x in base if x != het]
    cols_u = hcols + rest

    assert ht["residual_scale"] == "dof"

    def run(cX, g):
        """
        주어진 달력으로 흡수한 뒤 이질성 부트스트랩을 돌림
        입력: cX 달력 더미(날 수 × 항 수) / g 난수 생성기
        출력: (S, p, 업종별 계수 배열 (업종 수,), 공통 계수) — wild_het 결과, log 단위
        알고리즘
        1. y·업종별 항·base 열을 함께 흡수함
        2. 업종별 모형 열 Xu와 공통 모형 열 Xr을 잔차에서 고름
        3. 잔차 배율 sqrt(n/(n − k − Xr 열 수))를 구해 wild_het을 부름
        """
        R, k = absorb(d, [ycol] + hcols + base, group_cols, cX)
        names = hcols + base
        Xu = R[:, [1 + names.index(x) for x in cols_u]]
        Xr = R[:, [1 + names.index(x) for x in base]]
        scale = np.sqrt(len(d) / (len(d) - k - Xr.shape[1]))
        return wild_het(R[:, 0], Xu, list(range(len(hcols))), Xr, base.index(het), d["week"], ht["reps"], g, scale=scale)

    S, p, bi, bc = run(cal_X, rng)
    res = {"est": S, "p": p, "method": f"제한 wild 클러스터 부트스트랩 {ht['reps']}회 (잔차 자유도 보정)", "n": len(d), "n_cell": d["cell"].nunique(),
           "G": d["week"].nunique(), "n_active": int(d[active].astype(bool).sum()), "common": bc, "n_industry": len(inds),
           "sd_industry": float(np.std(bi, ddof=1))}
    if cal_Xw is not None:
        Sw, pw, _, _ = run(cal_Xw, rng_w)
        res.update(est_week=Sw, p_week=pw)
    if cv:
        res.update(cv_compare(d, ycol, cols_u, base, group_cols, cal_X, active))
    return res, pd.DataFrame({"industry": inds, "coef": bi, "common": bc})


def hyp_panels(cfg: dict, cal: pd.DataFrame, W, cfg6: dict, W6) -> dict:
    """
    가설 검정에 쓰는 긴 표를 모두 만듦
    입력: cfg 설정(card.cell_keys) / cal 달력(184일) / W 기상 표 묶음(Weather) / cfg6 6시간 구간 민감도 설정 / W6 그 설정의 기상 표 묶음
    출력: dict — I(지역 × 업종 × 날, 건수 포함), IA(지역 × 업종 × 연령대 × 날, 건수 포함), S(지역 × 업종 × 6시간 구간 × 날),
       R(지역 × 업종 × 거주 구분 × 날, 카드 데이터2), T(춘천 외지인 방문자 × 날, y = log 방문자 수, 한국관광데이터랩),
       rows(분석 카드 행), dx(일 설명 변수, 지역 × 날), dropped(뺀 칸 표, panel 열로 구분). 긴 표의 y는 log(원)
    알고리즘
    1. day_x_table로 일 설명 변수를 만들고 분석 카드 행을 읽음
    2. long_panel로 I·IA(금액·건수), S(6시간 구간, slot_x_table), R(card2_rows의 거주 구분)을 만듦
    3. 전처리 tour_daily에서 춘천 외지인 방문자 수를 골라 날 표와 y = log(방문자 수)를 만듦
    4. 각 표의 뺀 칸을 하나로 모음
    """
    dx = day_x_table(cfg, W, cal)
    rows = analysis_rows(cfg)
    ck = get(cfg, "card.cell_keys")
    I, dI = long_panel(cfg, cal, ck["industry"], dx, rows, values=("amount", "cnt"))
    IA, dIA = long_panel(cfg, cal, ck["industry_age"], dx, rows, values=("amount", "cnt"))
    S, dS = long_panel(cfg, cal, ck["industry"], slot_x_table(cfg6, W6, dx), rows, unit="slot6h")
    r2 = card2_rows(cfg)
    R, dR = long_panel(cfg, cal, ["region", "industry", "resid_grp"], dx, r2)
    t = processed("tour_daily")
    t = t[t["visitor_type"].eq("외지인") & t["region"].eq("춘천")].merge(cal[["date", "day_idx", "week"]], on="date")
    t = t.merge(dx, on=["region", "day_idx"], how="left")
    t["y"] = np.log(t["visitors"].where(t["visitors"] > 0))
    t["cell"] = "춘천|외지인 방문자"
    dropped = pd.concat([dI.assign(panel="I"), dIA.assign(panel="IA"), dS.assign(panel="S"), dR.assign(panel="R")], ignore_index=True)
    return {"I": I, "IA": IA, "S": S, "R": R, "T": t, "rows": rows, "dx": dx, "dropped": dropped}


# ==============================================================================================================
# 8-2. 날씨 연속값으로 보는 가설 검정 (settings.md hypotheses.continuous)
#   팀 모델링은 날씨를 이상기상 0/1이 아니라 연속값(일최고기온, log(1 + 일강수량))으로 넣는다. 가설 검정도 같은 입력으로 한다:
#   검정 모형 = 칸 기본값 + 업종마다 달력 + 일최고기온 + log(1 + 일강수량) + [가설 항]. 주 단위 부트스트랩은 그대로다.
#   채택·기각 판정을 하지 않는다. 효과의 크기와 95% 구간, p를 적는다 (여러 검정을 보정하지 않는다). 모든 결과는 탐색적이다.
#   기온·강수 연속값으로 옮길 수 없는 가설(hypotheses.continuous.skipped)은 처음 정한 0/1 항 그대로 돌린다 (event_term_*)
# ==============================================================================================================
TEMP_C, RAIN_LOG = "temp_c", "rain_log"                               # 일최고기온(℃), log(1 + 일강수량 mm)
RAIN_LOG_PREV, RAIN_LOG_NEXT = "rain_log_prev", "rain_log_next"       # 전날·다음 날의 log(1 + 일강수량)
EVERY_DAY = "every_day"                                               # 연속값 항은 모든 날에 작동한다 (작동하는 행을 세는 열)
CONTINUOUS_DAY_COLUMNS = [TEMP_C, RAIN_LOG, RAIN_LOG_PREV, RAIN_LOG_NEXT, EVERY_DAY]
MAIN_TEMP, MAIN_RAIN = "기온", "강수"                                  # 날씨 주효과 (처음 적은 가설 목록에는 없다)
HOW_REPLACED = "가설 항을 연속값으로 바꿈"
HOW_CONTROLS = "가설 항은 그대로, 통제 항만 연속값으로 바꿈"
HOW_AS_DEFINED = "가설 항과 통제 항 모두 이상기상 0/1 정의 그대로"       # 날씨 연속값으로 옮길 수 없는 가설 (hypotheses.continuous.skipped)
# 검정 → (바꾼 방법, 연속값 가설 항, 효과를 읽는 기준: temp = 기온, rain = 강수, unit = 가설 항 1 단위)
CONTINUOUS_TESTS = {
    MAIN_TEMP: (HOW_REPLACED, "일최고기온", "temp"),
    MAIN_RAIN: (HOW_REPLACED, "강수량", "rain"),
    "H1a": (HOW_REPLACED, "일최고기온 × 업종", "temp"),
    "H1b": (HOW_REPLACED, "강수량 × 업종", "rain"),
    "H2-R": (HOW_REPLACED, "강수량 × 연령순번", "rain"),
    "H2-H": (HOW_REPLACED, "일최고기온 × 연령순번", "temp"),
    "H4": (HOW_REPLACED, "전날 강수량 × 업종", "rain"),
    "H6": (HOW_REPLACED, "강수량 × 춘천", "rain"),
    "N1": (HOW_REPLACED, "일최고기온 × 쉬는 날", "temp"),
    "N2a": (HOW_REPLACED, "강수량 (외지인 방문자)", "rain"),
    "N2b": (HOW_REPLACED, "강수량 × 외지인", "rain"),
    "N3a": (HOW_REPLACED, "강수량: 건수 − 건당 금액", "rain"),
    "N3b": (HOW_REPLACED, "강수량 (건당 금액, 편의점)", "rain"),
    "N6": (HOW_REPLACED, "일최고기온 (백화점·쇼핑몰·면세점)", "temp"),
    "N7": (HOW_REPLACED, "다음 날 강수량", "rain"),
    "N9": (HOW_CONTROLS, "일조시간 (여가형)", "unit"),
    "N10": (HOW_CONTROLS, "호우특보 (강수량 통제)", "unit"),
}
# 검정하는 문장: 가설 항을 날씨 연속값으로 옮긴 뒤의 문장. 처음 적은 문장(폭염일, 강수일)은 07 노트북 4절에 있다
SAME_AS_WRITTEN = "처음 적은 문장과 같음"
TESTED_SENTENCE_KR = {
    MAIN_RAIN: "하루 강수량이 많은 날일수록 카드 결제 금액이 적다",
    MAIN_TEMP: "일최고기온이 높은 날일수록 카드 결제 금액이 달라진다",
    "H1a": "일최고기온에 따른 카드 결제 금액의 변화가 업종마다 다르다",
    "H1b": "하루 강수량에 따른 카드 결제 금액의 변화가 업종마다 다르다",
    "H2-R": "하루 강수량이 많을수록 줄어드는 카드 결제 금액이, 고객의 연령대가 높을수록 더 크다",
    "H2-H": "일최고기온이 높을수록 달라지는 카드 결제 금액이, 고객의 연령대가 높을수록 더 준다",
    "H4": "전날 강수량에 따른 카드 결제 금액의 변화가 업종마다 다르다",
    "H6": "하루 강수량이 많을수록 줄어드는 카드 결제 금액이 강남보다 춘천에서 크다",
    "N1": "일최고기온이 높을수록 달라지는 카드 결제 금액이, 평일보다 쉬는 날에 더 준다",
    "N2a": "하루 강수량이 많은 날일수록 춘천을 찾은 외지인 방문자 수가 적다",
    "N2b": "하루 강수량이 많을수록 춘천에서 외지인 고객의 카드 결제 금액이 현지인 고객보다 더 준다",
    "N3a": "하루 강수량이 많을수록 카드 결제 건수가 건당 결제 금액보다 더 준다",
    "N3b": "하루 강수량이 많은 날일수록 편의점의 건당 카드 결제 금액이 크다",
    "N6": "일최고기온이 높은 날일수록 백화점·쇼핑몰·면세점의 카드 결제 금액이 많다",
    "N7": "다음 날 강수량이 많을수록 그 전날의 카드 결제 금액이 적다",
    "N9": SAME_AS_WRITTEN,
    "N10": SAME_AS_WRITTEN,
}
# 처음 적은 문장에서 달라지는 점 (효과를 읽는 기준마다). unit = 가설 항을 바꾸지 않은 검정
MEANING_NOTE_KR = {
    "temp": "폭염일만의 효과가 아니라 7~12월 전체에서 더운 날의 기울기를 본다. 폭염일에만 나타나는 변화는 이 검정으로 볼 수 없다",
    "rain": "강수일인지 아닌지가 아니라 강수량 전체를 본다. 뜻은 거의 같다",
    "unit": "가설 항은 처음 적은 그대로다",
}
CONTINUOUS_DIR = HYP_DIR | {MAIN_TEMP: 0, MAIN_RAIN: -1}             # 방향. 주효과: 기온은 정하지 않음(명제 R04), 강수는 −(경기 K1)
CONTINUOUS_WEEK_CHECK = {MAIN_TEMP, "H1a", "H2-H", "N1", "N6"}        # 기온 항: 달력의 월을 주로 바꿔도 같은 방향인지 (대회 자료만)
CONTINUOUS_COLS_KR = {"test": "검정", "region": "지역", "term": "가설 항", "how": "넣은 방법", "read_label": "읽는 기준",
                      "kind": "종류", "sign": "방향(요구)", "effect_pct": "효과(%)", "lo_pct": "효과 95% 하한(%)",
                      "hi_pct": "효과 95% 상한(%)", "p": "p", "p_t": "t분포 p (참고)", "sign_ok": "방향 맞음",
                      "interval_excludes_zero": "95% 구간이 0을 벗어남", "week_pct": "주 고정효과 효과(%)", "p_week": "주 고정효과 p",
                      "week_same_sign": "주 고정효과에서도 같은 방향",
                      "common_pct": "공통 효과(%)", "n_industry": "업종 수", "n_cell": "칸 수", "n": "행 수", "method": "p값 방법",
                      "status": "상태"}


def add_continuous_weather(cfg: dict, days: pd.DataFrame, day_order: str) -> pd.DataFrame:
    """
    날 표에 연속값 날씨 열을 더함
    입력: cfg 설정(hypotheses.continuous.weather, modeling.inputs.weather_continuous) /
       days 날 표(지역 × 날, region·day_order·temp_main(℃)·rain_sum_day(mm) 열, 날이 지역마다 빠짐없이 이어짐) / day_order 날 순서 열 이름(day_idx 또는 date)
    출력: 표 (지역 × 날, region·day_order 순) — days 열 + temp_c(℃), rain_log(log(1 + mm)), rain_log_prev·rain_log_next(전날·다음 날 rain_log), every_day(1)
    알고리즘
    1. 가설 검정의 날씨 입력이 팀 모델링과 같고 주 기온이 일최고기온인지 확인함
    2. 지역 × 날 순으로 정렬하고 날 간격이 한 가지뿐인지(빠진 날 없음) 확인함
    3. temp_c = temp_main, rain_log = log(1 + rain_sum_day)
    4. 지역마다 rain_log를 앞뒤로 밀어 전날·다음 날 값을 만듦 (표의 첫날·마지막 날은 0, 0/1 방식의 전날·다음 날 강수일과 같은 처리)
    5. every_day = 1. 추석 3일의 강수량은 끄지 않고 그대로 둠 (팀 모델링의 rain_log와 같음)
    """
    weather = get(cfg, "hypotheses.continuous.weather")
    assert weather == get(cfg, "modeling.inputs.weather_continuous"), "팀 모델링의 날씨 입력과 달라졌다"
    assert get(cfg, "weather.continuous.temperature_main") == weather[0], "주 기온(temp_main)이 일최고기온이 아니다"
    days = days.sort_values(["region", day_order]).reset_index(drop=True)
    step = days.groupby("region")[day_order].diff().dropna()
    assert step.nunique() == 1, "날이 빠진 곳이 있다 (전날·다음 날 강수량을 만들 수 없음)"
    days[TEMP_C] = days["temp_main"].astype(float)
    days[RAIN_LOG] = np.log1p(days["rain_sum_day"].astype(float))
    rain_by_region = days.groupby("region")[RAIN_LOG]
    days[RAIN_LOG_PREV] = rain_by_region.shift(1, fill_value=0.0)
    days[RAIN_LOG_NEXT] = rain_by_region.shift(-1, fill_value=0.0)
    days[EVERY_DAY] = 1.0
    return days


def continuous_read_steps(cfg: dict) -> dict:
    """
    효과(%)를 읽는 기준마다 모형 값의 변화 크기와 이름을 냄
    입력: cfg 설정(hypotheses.continuous.read_at: 기온 30→35℃, 강수 0→10mm)
    출력: dict {"temp"·"rain"·"unit": (모형 값 변화 크기, 이름)} — temp는 ℃ 차, rain은 log(1 + mm) 차, unit은 1(가설 항 1 단위: 일조 1시간, 특보가 내린 날)
    알고리즘
    1. 기온 to − from(℃)을 temp 크기로 둠
    2. 강수 log1p(to) − log1p(from)을 rain 크기로 둠
    3. unit은 1로 둠 (효과(%) = (exp(계수 × 크기) − 1) × 100에 씀)
    """
    read_at = get(cfg, "hypotheses.continuous.read_at")
    temp, rain = read_at["temp"], read_at["rain"]
    return {"temp": (float(temp["to"] - temp["from"]), f"기온 {temp['from']}→{temp['to']}℃"),
            "rain": (float(np.log1p(rain["to"]) - np.log1p(rain["from"])), f"강수 {rain['from']}→{rain['to']}mm"),
            "unit": (1.0, "가설 항 1 단위")}


def continuous_panels(cfg: dict, panels: dict) -> dict:
    """
    가설 검정 긴 표에 연속값 날씨 열을 붙임
    입력: cfg 설정 / panels hyp_panels 결과 dict (I·IA·R·T 긴 표, dx 일 설명 변수(지역 × 날), rows)
    출력: dict — I·IA·R·T(각 긴 표 + temp_c·rain_log·rain_log_prev·rain_log_next·every_day), rows. 6시간 구간 표 S는 넣지 않음
    알고리즘
    1. dx에 add_continuous_weather로 연속값 열을 만듦
    2. I·IA·R·T에 지역 × 날로 붙임 (N4·N5는 연속값으로 보지 않아 S는 뺌)
    3. rows를 그대로 넣음
    """
    days = add_continuous_weather(cfg, panels["dx"], "day_idx")[["region", "day_idx"] + CONTINUOUS_DAY_COLUMNS]
    with_weather = {name: panels[name].merge(days, on=["region", "day_idx"], how="left") for name in ("I", "IA", "R", "T")}
    with_weather["rows"] = panels["rows"]
    return with_weather


def count_and_ticket_table(cells: pd.DataFrame, weather: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """
    N3a용으로 log(건수)와 log(건당 금액)을 쌓은 표를 만듦
    입력: cells 지역 × 업종 긴 표(칸 × 날 행, amount(원)·cnt(건)·cell·날씨 열) / weather 결과 종류마다 나눌 날씨 열 목록
    출력: (쌓은 표 (칸 × 날 × 결과 종류 행, cells의 2배) — kind("cnt"·"ticket"), yk(log 건수 또는 log 원/건), cell(뒤에 |종류), 날씨 × 종류 열,
       날씨 × 결과 종류 열 이름 목록)
    알고리즘
    1. 건수가 있는 날에 log(건수)와, 금액도 있으면 log(금액 / 건수)를 만듦
    2. 두 결과를 kind로 표시해 아래로 쌓고, 칸 이름 뒤에 종류를 붙여 칸을 종류마다 따로 둠
    3. 날씨 열마다 종류별로 날씨 × (kind가 그 종류) 열을 만듦
    """
    has_count = cells["cnt"] > 0
    outcomes = {"cnt": np.log(cells["cnt"].where(has_count)),
                "ticket": np.log((cells["amount"] / cells["cnt"]).where(has_count & (cells["amount"] > 0)))}
    stacked = pd.concat([cells.assign(kind=kind, yk=values) for kind, values in outcomes.items()], ignore_index=True)
    stacked["cell"] = stacked["cell"] + "|" + stacked["kind"]
    weather_by_kind = []
    for column in weather:
        for kind in outcomes:
            stacked[f"{column}__{kind}"] = stacked[column] * stacked["kind"].eq(kind)
            weather_by_kind.append(f"{column}__{kind}")
    return stacked, weather_by_kind


def single_series_coef(cfg: dict, series: pd.DataFrame, columns: list[str], term: str, cal_X: pd.DataFrame) -> tuple[dict, pd.Series]:
    """
    날마다 값이 하나인 자료(춘천 외지인 방문자 등)의 계수를 검정함
    입력: cfg 설정(model.se_single_series, model.hac_maxlags) / series 날 표(날마다 한 행, y(log 값)와 설명 변수 열) / columns 날씨 등 설명 변수 열 /
       term 검정할 열 이름 / cal_X 달력 더미(날 수 × 항 수)
    출력: (결과 dict — est(log 단위), se_t, p(정규분포), lo·hi, method, n(날 수), n_cell(1), G(빈 값), n_active(날 수), 계수 Series (const·달력·columns))
    알고리즘
    1. 빈 값이 없는 날만 남김
    2. y = 상수 + 달력 + columns로 최소제곱을 맞추고 Newey–West 표준오차(hac_maxlags일)를 씀
    3. term 하나의 계수를 lin_test(정규분포)로 검정함
    """
    import statsmodels.api as sm
    assert get(cfg, "model.se_single_series") == "hac"
    max_lags = get(cfg, "model.hac_maxlags")
    rows = series[series[["y"] + columns].notna().all(axis=1)].reset_index(drop=True)
    design, names = _cell_X(rows, cal_X, columns)
    fit = sm.OLS(rows["y"].to_numpy(), design).fit(cov_type="HAC", cov_kwds={"maxlags": max_lags})
    combination = np.array([1.0 if name == term else 0.0 for name in names])
    result = lin_test(np.asarray(fit.params), np.asarray(fit.cov_params()), combination, None)
    result["se_t"] = result.pop("se")
    result.update(method=f"Newey–West {max_lags}일 (정규분포)", n=len(rows), n_cell=1, G=np.nan, n_active=len(rows))
    return result, pd.Series(np.asarray(fit.params), index=names)


def continuous_one(cfg: dict, test_id: str, region: str, panels: dict, cal_X: pd.DataFrame, cal_Xw: pd.DataFrame) -> tuple[dict, object]:
    """
    대회 검정 하나를 날씨 연속값으로 한 지역에서 돌림 (판정 없음)
    입력: cfg 설정 / test_id 검정 ID(CONTINUOUS_TESTS 키: 기온·강수·H1a 등) / region 지역(강남·춘천) / panels continuous_panels 결과 /
       cal_X 달력 더미(날 수 × 항 수) / cal_Xw 주 고정효과 달력 더미(기온 항 검정 CONTINUOUS_WEEK_CHECK에만 씀)
    출력: (결과 dict(coef_test·het_test·single_series_coef 결과), 계수 Series 또는 업종별 계수 표)
    알고리즘
    1. 난수 이름 "연속|검정|지역"으로 rng를 만들고 그 지역의 I·IA 표를 고름
    2. 기온·강수 주효과: 일최고기온과 log(1 + 강수량)을 넣고 그 계수를 검정함
    3. H1a·H1b·H4: het_test로 업종 사이 이질성을 봄 (H4는 전날 강수량을 더함)
    4. H2-R·H2-H: 강수 또는 기온 × 연령순번, N1: 기온 × 쉬는 날, N2b: 강수 × 외지인, N7: 다음 날 강수, N9·N10: 일조·호우특보 항을 더해 검정함
    5. H6: 두 지역을 합쳐 기온은 지역마다, 강수는 공통 + 이 지역 몫으로 넣고 지역 × 업종으로 흡수함
    6. N2a: 외지인 방문자 날 표로 single_series_coef, N3a: 건수 − 건당 금액, N3b: 편의점 건당 금액, N6: 백화점·쇼핑몰·면세점 업종만
    7. 목록에 없는 ID면 오류
    """
    weather = [TEMP_C, RAIN_LOG]
    rng = rng_for(cfg, f"연속|{test_id}|{region}")
    week_calendar = cal_Xw if test_id in CONTINUOUS_WEEK_CHECK else None
    by_industry = ["industry"]
    industry_cells = panels["I"][panels["I"]["region"].eq(region)]
    age_cells = panels["IA"][panels["IA"]["region"].eq(region)]

    def coefficient(table, columns, combination, outcome="y", groups=by_industry):
        """
        이 검정의 공통 설정으로 coef_test를 부름
        입력: table 긴 표(칸 × 날 행) / columns 모형의 열 / combination 검정할 결합 {열: 가중치} / outcome 결과 열(log 매출 등) / groups 흡수 묶음 열
        출력: (결과 dict, 계수 Series) — coef_test 결과
        알고리즘
        1. combination에 없는 열을 뺀 모형의 열로 두고, every_day를 작동하는 날로 coef_test를 부름 (교차검증 없음)
        """
        without = [column for column in columns if column not in combination]
        return coef_test(cfg, table, outcome, columns, combination, without, EVERY_DAY, groups, cal_X, rng, week_calendar, cv=False)

    def only_industries(table, subset_name):
        """
        표에서 가설의 부분 업종 행만 남김
        입력: table 긴 표(칸 × 날 행) / subset_name 가설 ID(N3b·N6·N9)
        출력: 표 (table의 부분 업종 행)
        알고리즘
        1. subset_industries로 업종 목록을 얻어 그 업종 행만 고름
        """
        return table[table["industry"].isin(subset_industries(cfg, subset_name, panels["rows"]))]

    if test_id == MAIN_TEMP:
        return coefficient(industry_cells, weather, {TEMP_C: 1})
    if test_id == MAIN_RAIN:
        return coefficient(industry_cells, weather, {RAIN_LOG: 1})
    if test_id in HET_TESTS:
        varying, base = {"H1a": (TEMP_C, weather), "H1b": (RAIN_LOG, weather), "H4": (RAIN_LOG_PREV, weather + [RAIN_LOG_PREV])}[test_id]
        return het_test(cfg, industry_cells, "y", base, varying, EVERY_DAY, by_industry, cal_X, rng, week_calendar,
                        rng_for(cfg, f"연속|{test_id}|{region}|week"), cv=False)
    if test_id in ("H2-R", "H2-H"):
        varying = RAIN_LOG if test_id == "H2-R" else TEMP_C
        table = age_cells.assign(x=age_cells[varying] * age_cells["age_order"])
        return coefficient(table, weather + ["x"], {"x": 1})
    if test_id == "H6":                                              # 두 지역을 합친다. 기온은 지역마다 따로, 강수는 공통 + 춘천에서 더해지는 몫
        table = panels["I"].copy()
        temp_by_region = []
        for name in sorted(table["region"].unique()):
            table[f"{TEMP_C}__{name}"] = table[TEMP_C] * table["region"].eq(name)
            temp_by_region.append(f"{TEMP_C}__{name}")
        table["x"] = table[RAIN_LOG] * table["region"].eq(region)
        return coefficient(table, temp_by_region + [RAIN_LOG, "x"], {"x": 1}, groups=["region", "industry"])
    if test_id == "N1":
        table = industry_cells.assign(x=industry_cells[TEMP_C] * industry_cells["is_offday"])
        return coefficient(table, weather + ["x"], {"x": 1})
    if test_id == "N2a":
        return single_series_coef(cfg, panels["T"], weather, RAIN_LOG, cal_X)
    if test_id == "N2b":
        residents = panels["R"][panels["R"]["region"].eq(region)]
        table = residents.assign(x=residents[RAIN_LOG] * residents["resid_grp"].eq("외지인"))
        return coefficient(table, weather + ["x"], {"x": 1})
    if test_id == "N3a":
        table, weather_by_kind = count_and_ticket_table(industry_cells, weather)
        return coefficient(table, weather_by_kind, {f"{RAIN_LOG}__cnt": 1, f"{RAIN_LOG}__ticket": -1}, outcome="yk", groups=["industry", "kind"])
    if test_id == "N3b":
        table = only_industries(age_cells, "N3b").copy()
        table["yt"] = np.log((table["amount"] / table["cnt"]).where((table["cnt"] > 0) & (table["amount"] > 0)))
        return coefficient(table, weather, {RAIN_LOG: 1}, outcome="yt")
    if test_id == "N6":
        return coefficient(only_industries(industry_cells, "N6"), weather, {TEMP_C: 1})
    if test_id == "N7":
        return coefficient(industry_cells, weather + [RAIN_LOG_NEXT], {RAIN_LOG_NEXT: 1})
    if test_id == "N9":
        return coefficient(only_industries(industry_cells, "N9"), weather + ["sunshine_day"], {"sunshine_day": 1})
    if test_id == "N10":
        return coefficient(industry_cells, weather + ["warning_rain"], {"warning_rain": 1})
    raise KeyError(test_id)


def continuous_all(cfg: dict, panels: dict, cal_X: pd.DataFrame, cal_Xw: pd.DataFrame, log=print) -> tuple[pd.DataFrame, dict]:
    """
    대회 검정을 날씨 연속값으로 모두 돌림 (CONTINUOUS_TESTS 순서, 판정 없음)
    입력: cfg 설정(hypotheses.continuous.skipped) / panels continuous_panels 결과 / cal_X 달력 더미 / cal_Xw 주 고정효과 달력 더미 / log 진행 출력 함수
    출력: (결과 표 (검정 × 지역 행) — 검정 결과 열 + test, region, term, how, read, sign, kind, extras dict {(검정, 지역): 계수 Series 또는 업종별 계수 표})
    알고리즘
    1. 연속값 검정과 skipped를 합치면 처음 적은 검정 항목 21개와 같은지 확인함
    2. 검정마다 지역 범위에 맞춰 지역을 고름 (각 = 두 지역, 합(H6)·춘천(N2a·N2b) = 춘천)
    3. continuous_one을 돌리고 검정 정보(가설 항, 넣은 방법, 읽는 기준, 방향, 종류)를 붙임
    4. 걸린 시간과 p를 log로 적음
    """
    skipped = set(get(cfg, "hypotheses.continuous.skipped"))
    registered = {test_id for test_id, _, _ in HYP_TESTS}
    assert skipped | (set(CONTINUOUS_TESTS) - {MAIN_TEMP, MAIN_RAIN}) == registered, "연속값으로 보는 검정과 보지 않는 검정을 합치면 21개여야 한다"
    assert not skipped & set(CONTINUOUS_TESTS)
    scope_of = {test_id: scope for test_id, scope, _ in HYP_TESTS} | {MAIN_TEMP: "각", MAIN_RAIN: "각"}
    regions = sorted(panels["I"]["region"].unique())
    results, extras = [], {}
    for test_id, (how, term, read) in CONTINUOUS_TESTS.items():
        scope = scope_of[test_id]
        targets = regions if scope == "각" else ["춘천"]              # 합(H6)은 강수 × 춘천 하나, 춘천(N2a·N2b)은 춘천만
        for region in targets:
            started = time.time()
            result, extra = continuous_one(cfg, test_id, region, panels, cal_X, cal_Xw)
            result.update(test=test_id, region=("두 지역" if scope == "합" else region), term=term, how=how, read=read,
                          sign=CONTINUOUS_DIR[test_id], kind=("이질성" if test_id in HET_TESTS else "계수"))
            results.append(result)
            extras[(test_id, region)] = extra
            log(f"{test_id} {region}: " + (result.get("status") or f"p={result['p']:.4f}") + f" ({time.time() - started:.1f}s)")
    return pd.DataFrame(results), extras


def event_term_one(cfg: dict, test_id: str, region: str, panels: dict, cal_X: pd.DataFrame, cal_Xw: pd.DataFrame) -> tuple[dict, pd.Series]:
    """
    날씨 연속값으로 옮길 수 없는 대회 검정 하나를 0/1 항 그대로 한 지역에서 돌림 (판정 없음)
    입력: cfg 설정(model.heat_week_fe_check, time_unit.slots) / test_id 검정 ID(H3·H7·N4·N5·N8·N14) / region 지역 / panels hyp_panels 결과 /
       cal_X 달력 더미(날 수 × 항 수) / cal_Xw 주 고정효과 달력 더미(폭염 항 검정에만)
    출력: (coef_test 결과 dict, 계수 Series (log 단위))
    알고리즘
    1. 통제 항은 이상기상 0/1 다섯 개(model_events), 난수 이름은 "검정|지역"
    2. H3: 폭염 기간 순번 − 1 항, H7: 고습도 항(뺀 모형은 고습도 없음), N8·N14: 약한 비·열대야 항을 더해 검정함
    3. N4·N5: 6시간 구간 표에서 이벤트를 구간마다 나눈 뒤 두 구간 계수의 차이를 검정함 (N4 강수 18~23시 − 12~17시, N5 폭염 06~11시 − 12~17시)
    4. 폭염 항이 든 검정(H3·N5)은 heat_week_fe_check가 켜져 있으면 달력의 월을 주로 바꾼 모형으로도 맞춤
    5. 목록에 없는 ID면 오류
    """
    events = list(model_events(cfg))
    rng = rng_for(cfg, f"{test_id}|{region}")
    week_calendar = cal_Xw if (test_id in HEAT_CHECK and get(cfg, "model.heat_week_fe_check")) else None
    by_industry = ["industry"]
    industry_cells = panels["I"][panels["I"]["region"].eq(region)]
    if test_id == "H3":
        return coef_test(cfg, industry_cells, "y", events + ["heat_spell_n"], {"heat_spell_n": 1}, events, "heat_spell_2plus", by_industry,
                         cal_X, rng, week_calendar, cv=False)
    if test_id == "H7":
        without_humid = [event for event in events if event != "humid"]
        return coef_test(cfg, industry_cells, "y", events, {"humid": 1}, without_humid, "humid", by_industry, cal_X, rng, cv=False)
    if test_id in ("N4", "N5"):                                      # 6시간 구간 칸: 두 구간의 계수 차이
        slot_cells = panels["S"][panels["S"]["region"].eq(region)].copy()
        if test_id == "N4":
            event, first_slot, second_slot, replaced_event = "rain", "18_23", "12_17", "rain"
        else:
            event, first_slot, second_slot, replaced_event = "heat_day", "06_11", "12_17", "heat"
        other_events = [name for name in events if name != replaced_event]
        event_by_slot = []
        for position, slot_name in enumerate(get(cfg, "time_unit.slots")):
            slot_cells[f"{event}__{slot_name}"] = slot_cells[event] * slot_cells["slot_idx"].eq(position)
            event_by_slot.append(f"{event}__{slot_name}")
        combination = {f"{event}__{first_slot}": 1, f"{event}__{second_slot}": -1}
        return coef_test(cfg, slot_cells, "y", other_events + event_by_slot, combination, other_events + [event], event, by_industry,
                         cal_X, rng, week_calendar, cv=False)
    if test_id in ("N8", "N14"):
        term = {"N8": "weak_rain", "N14": "tropical_night"}[test_id]
        return coef_test(cfg, industry_cells, "y", events + [term], {term: 1}, events, term, by_industry, cal_X, rng, cv=False)
    raise KeyError(test_id)


def event_term_all(cfg: dict, panels: dict, cal_X: pd.DataFrame, cal_Xw: pd.DataFrame, log=print) -> tuple[pd.DataFrame, dict]:
    """
    날씨 연속값으로 옮길 수 없는 대회 검정을 모두 돌림 (hypotheses.continuous.skipped 순서, 지역마다)
    입력: cfg 설정 / panels hyp_panels 결과 / cal_X 달력 더미 / cal_Xw 주 고정효과 달력 더미 / log 진행 출력 함수
    출력: (결과 표 (검정 × 지역 행, continuous_all과 같은 열, read = unit), extras dict {(검정, 지역): 계수 Series})
    알고리즘
    1. skipped 검정이 모두 지역마다 따로 보는 검정인지 확인함
    2. 검정 × 지역마다 event_term_one을 돌림
    3. 가설 항 이름, 넣은 방법(0/1 그대로), 읽는 기준(가설 항 1 단위: 그 항이 켜진 날, H3은 폭염이 하루 더 이어질 때), 방향, 종류를 붙임
    4. 걸린 시간과 p를 log로 적음
    """
    scope_of = {test_id: scope for test_id, scope, _ in HYP_TESTS}
    regions = sorted(panels["I"]["region"].unique())
    results, extras = [], {}
    for test_id in get(cfg, "hypotheses.continuous.skipped"):
        assert scope_of[test_id] == "각", test_id
        for region in regions:
            started = time.time()
            result, extra = event_term_one(cfg, test_id, region, panels, cal_X, cal_Xw)
            result.update(test=test_id, region=region, term=HYP_TERM_KR[test_id], how=HOW_AS_DEFINED, read="unit",
                          sign=HYP_DIR[test_id], kind="계수")
            results.append(result)
            extras[(test_id, region)] = extra
            log(f"{test_id} {region}: " + (result.get("status") or f"p={result['p']:.4f}") + f" ({time.time() - started:.1f}s)")
    return pd.DataFrame(results), extras


def contest_test_list(cfg: dict) -> pd.DataFrame:
    """
    대회 자료의 검정 목록 표를 만듦 (04·05 노트북)
    입력: cfg 설정(hypotheses.continuous.read_at·skipped)
    출력: 표 (검정마다 한 행, 연속값 검정 다음에 0/1 검정) — 검정, 지역 범위(각 = 두 지역 따로, 합 = 두 지역을 합친 하나, 춘천 = 춘천만), 가설 항,
       넣은 방법, 읽는 기준, 방향, 종류, 검정하는 문장(가설 항을 연속값으로 옮긴 뒤의 문장), 처음 적은 문장에서 달라지는 점
    알고리즘
    1. CONTINUOUS_TESTS마다 가설 항, 읽는 기준 이름, 방향 표시(+·−·없음), 종류, 문장을 적음
    2. skipped 검정마다 0/1 그대로의 정보를 적음
    """
    read_steps = continuous_read_steps(cfg)
    direction_mark = {1: "+", -1: "−", 0: "없음"}
    scope_of = {test_id: scope for test_id, scope, _ in HYP_TESTS} | {MAIN_TEMP: "각", MAIN_RAIN: "각"}
    rows = []
    for test_id, (how, term, read) in CONTINUOUS_TESTS.items():
        rows.append({"검정": test_id, "지역 범위": scope_of[test_id], "가설 항": term, "넣은 방법": how, "읽는 기준": read_steps[read][1],
                     "방향": direction_mark[CONTINUOUS_DIR[test_id]], "종류": "이질성" if test_id in HET_TESTS else "계수",
                     "검정하는 문장": TESTED_SENTENCE_KR[test_id], "처음 적은 문장에서 달라지는 점": MEANING_NOTE_KR[read]})
    for test_id in get(cfg, "hypotheses.continuous.skipped"):
        rows.append({"검정": test_id, "지역 범위": scope_of[test_id], "가설 항": HYP_TERM_KR[test_id], "넣은 방법": HOW_AS_DEFINED,
                     "읽는 기준": read_steps["unit"][1], "방향": direction_mark[HYP_DIR[test_id]], "종류": "계수",
                     "검정하는 문장": SAME_AS_WRITTEN, "처음 적은 문장에서 달라지는 점": MEANING_NOTE_KR["unit"]})
    return pd.DataFrame(rows)


def continuous_report(cfg: dict, results: pd.DataFrame) -> pd.DataFrame:
    """
    검정 결과 표를 보고용 한국어 표로 바꿈 (판정 없음)
    입력: cfg 설정(hypotheses.continuous.read_at) / results 결과 표(continuous_all·event_term_all 또는 같은 열의 경기 결과, 검정 × 지역 행)
    출력: 표 (results와 같은 행) — 한국어 열 이름(CONTINUOUS_COLS_KR): 효과(%)·95% 하한·상한(%), p, 방향 맞음, 95% 구간이 0을 벗어남,
       주 고정효과 효과(%)·p·같은 방향, 공통 효과(%) 등. 모두 빈 열은 뺌
    알고리즘
    1. 없는 열을 빈 값으로 채우고 읽는 기준의 크기와 이름을 붙임
    2. 계수 검정만 효과(%) = (exp(계수 × 크기) − 1) × 100으로 바꿈 (이질성 검정은 추정값이 업종별 계수의 흩어짐이라 대신 공통 효과(%)를 적음)
    3. 방향 맞음 = 추정값 부호가 가설 방향과 같음(방향이 없으면 참), 구간이 0을 벗어남 = 두 끝의 부호가 같음
    4. 주 고정효과 값(기온 항만)이 있으면 같은 방향인지 적음 (기온은 계절을 따라 움직여, 같은 주 안 날끼리도 방향이 같은지 봄)
    5. 방향을 기호로 바꾸고, 쓰지 않은 열을 빼고 한국어 이름으로 바꿈
    """
    steps = continuous_read_steps(cfg)
    report = results.copy()
    for column in ("lo", "hi", "est_week", "p_week", "common", "n_industry", "p_t", "status"):
        if column not in report:
            report[column] = np.nan
    step = report["read"].map(lambda read: steps[read][0])
    report["read_label"] = report["read"].map(lambda read: steps[read][1])
    is_coefficient = report["kind"].eq("계수")
    to_percent = lambda log_change: (np.exp(log_change * step) - 1) * 100
    for source, target in (("est", "effect_pct"), ("lo", "lo_pct"), ("hi", "hi_pct"), ("est_week", "week_pct")):
        report[target] = np.where(is_coefficient, to_percent(report[source].astype(float)), np.nan)
    report["common_pct"] = to_percent(report["common"].astype(float))
    tested = report["p"].notna()
    report["sign_ok"] = ((report["sign"] == 0) | (np.sign(report["est"]) == report["sign"])).where(tested)
    report["interval_excludes_zero"] = (is_coefficient & ((report["lo"] > 0) | (report["hi"] < 0))).where(tested)
    has_week_estimate = is_coefficient & report["est_week"].notna()
    report["week_same_sign"] = (np.sign(report["est_week"]) == np.sign(report["est"])).where(has_week_estimate)
    report["sign"] = report["sign"].map({1: "+", -1: "−", 0: "없음"})
    unused = [column for column in ("week_pct", "p_week", "week_same_sign", "common_pct", "n_industry", "status") if report[column].isna().all()]
    id_columns = [column for column in report.columns if column.endswith("검정")]          # 경기 결과의 "경기 검정" (K1 등)
    keep = id_columns + [column for column in CONTINUOUS_COLS_KR if column in report and column not in unused]
    return report[keep].rename(columns=CONTINUOUS_COLS_KR)


def continuous_industry_effects(cfg: dict, extras: dict, results: pd.DataFrame) -> pd.DataFrame:
    """
    이질성 검정의 업종별 계수를 효과(%)로 바꾼 표를 만듦
    입력: cfg 설정(hypotheses.continuous.read_at) / extras {(검정, 지역): 업종별 계수 표 또는 계수 Series} / results 결과 표(검정마다 read 열)
    출력: 표 (이질성 검정 × 지역 × 업종 행) — industry, coef, common(log 단위), test, region, read_label, effect_pct·common_pct(%)
    알고리즘
    1. 업종별 계수 표(DataFrame)인 것만 고름
    2. 검정의 읽는 기준 크기로 (exp(계수 × 크기) − 1) × 100을 업종별·공통 계수에 계산함
    3. 표를 이어 붙임
    """
    steps = continuous_read_steps(cfg)
    read_of = results.drop_duplicates("test").set_index("test")["read"]
    tables = []
    for (test_id, region), extra in extras.items():
        if not isinstance(extra, pd.DataFrame):
            continue
        step, label = steps[read_of[test_id]]
        tables.append(extra.assign(test=test_id, region=region, read_label=label,
                                   effect_pct=(np.exp(extra["coef"] * step) - 1) * 100,
                                   common_pct=(np.exp(extra["common"] * step) - 1) * 100))
    return pd.concat(tables, ignore_index=True)


# ==============================================================================================================
# 9. 기준 기온과 보조 표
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


def _cell_X(sub: pd.DataFrame, cal_X: pd.DataFrame, wx: list[str]) -> tuple[np.ndarray, list[str]]:
    """
    날 표의 [상수 + 달력 + 설명 변수] 설계 행렬을 만듦
    입력: sub 날 표(날마다 한 행, day_idx와 wx 열) / cal_X 달력 더미(날 수 × 항 수) / wx 설명 변수 열 목록
    출력: (설계 배열 (행 수, 1 + 쓴 달력 항 수 + len(wx)), 열 이름 목록 ["const", 달력 항..., wx...])
    알고리즘
    1. 행의 날에 맞는 달력 더미를 고르고 이 행들에서 한 번도 없는 달력 항은 뺌
    2. 상수, 달력, wx 열을 옆으로 붙임
    """
    C = cal_X.loc[sub["day_idx"].to_numpy()]
    C = C.loc[:, C.to_numpy().any(axis=0)]                   # 이 칸에 한 번도 없는 달력 항은 뺀다
    X = np.column_stack([np.ones(len(sub)), C.to_numpy(), sub[wx].to_numpy(float)])
    return X, ["const"] + list(C.columns) + wx


def support_subway(cfg: dict, cal: pd.DataFrame, dx: pd.DataFrame, cal_X: pd.DataFrame) -> pd.DataFrame:
    """
    지하철 승하차 보조 표를 만듦: 지역마다 log(승하차 인원) = 달력 + 이상기상 (검정 묶음에는 넣지 않음)
    입력: cfg 설정(model.hac_maxlags) / cal 달력(184일) / dx 일 설명 변수(day_x_table, 지역 × 날) / cal_X 달력 더미(날 수 × 항 수)
    출력: 표 (지역 × 이상기상 행) — region, event, n(날 수), effect(%), lo·hi(95% 구간 %), p
    알고리즘
    1. 전처리 subway_daily(공식 데이터셋 05)에 달력과 날 설명 변수를 붙임
    2. 지역마다 승하차가 0보다 큰 날로 log(승하차) = 상수 + 달력 + 이상기상을 맞추고 Newey–West 표준오차를 씀
    3. 이상기상마다 계수를 (exp(b) − 1) × 100과 ±1.96 표준오차 구간(%)으로 바꿈
    """
    import statsmodels.api as sm
    E = list(model_events(cfg))
    s = processed("subway_daily").merge(cal[["date", "day_idx"]], on="date").merge(dx, on=["region", "day_idx"])
    out = []
    for r, d in s.groupby("region"):
        d = d[d["riders"] > 0].reset_index(drop=True)
        X, names = _cell_X(d, cal_X, E)
        fit = sm.OLS(np.log(d["riders"].to_numpy(float)), X).fit(cov_type="HAC", cov_kwds={"maxlags": get(cfg, "model.hac_maxlags")})
        for e in E:
            j = names.index(e)
            b, se = fit.params[j], fit.bse[j]
            out.append({"region": r, "event": e, "n": len(d), "effect": (np.exp(b) - 1) * 100,
                        "lo": (np.exp(b - 1.96 * se) - 1) * 100, "hi": (np.exp(b + 1.96 * se) - 1) * 100, "p": fit.pvalues[j]})
    return pd.DataFrame(out)


# ==============================================================================================================
# 10. 평상시 날과 분할표
#   예측 성능은 팀 모델링(code/modeling.py, 09 노트북)으로 본다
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
#   칸은 가설 검정과 같다(long_panel: 법인·분석 제외 업종 빼고, 10대와 빈 날이 많은 칸(6시간 구간이면 칸 × 시간대) 뺌).
#   결과는 모두 탐색적이고 가설 판단에 쓰지 않는다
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
    입력: cfg 설정(market_area.allocation·split_bundles·no_store_card_industries) / rows 카드 행(analysis_rows, industry·industry_group 열)
    출력: 표 (카드 업종마다 한 행) — industry, industry_group(KSIC 소분류), bundle(배분 묶음, 짝이 되는 점포가 없는 업종은 빈 값)
    알고리즘
    1. 업종마다 KSIC 소분류를 하나 고름
    2. 나눈 묶음(split_bundles, 471 종합 소매업의 세 묶음)에 든 업종은 그 묶음으로, 나머지는 소분류로 둠
    3. 점포가 없는 카드 업종은 빈 값으로 둠
    """
    assert get(cfg, "market_area.allocation") == "dong_then_market_piece"
    m = rows.groupby("industry")["industry_group"].first().reset_index()
    split = {i: b for b, v in get(cfg, "market_area.split_bundles").items() for i in v["industries"]}
    no_store = set(get(cfg, "market_area.no_store_card_industries"))
    assert no_store <= set(m["industry"]) and set(split) <= set(m["industry"])
    m["bundle"] = [("" if i in no_store else split.get(i, g)) for i, g in zip(m["industry"], m["industry_group"])]
    return m


def market_store_bundles(cfg: dict, stores: pd.DataFrame) -> pd.DataFrame:
    """
    점포를 배분 묶음에 짝지음
    입력: cfg 설정(market_area.main_snapshot·split_bundles·exclude_store_codes, ksic.analysis_groups) / stores 상가정보 점포 표(전처리 stores06, 점포 × 시점 행)
    출력: 표 (main_snapshot 점포마다 한 행) — 점포 열 + bundle(배분 묶음, 분석 소분류가 아니거나 제외 코드 점포는 빈 값)
    알고리즘
    1. main_snapshot 점포만 남김
    2. 분석 소분류이고 제외 코드가 아닌 점포만 묶음을 줌
    3. 나눈 소분류(471)는 세세분류 코드(store_codes)로, 나머지는 KSIC 소분류로 묶음을 정함
    """
    s = stores[stores["snapshot"].eq(get(cfg, "market_area.main_snapshot"))].copy()
    sb = get(cfg, "market_area.split_bundles")
    code2b = {c: b for b, v in sb.items() for c in v["store_codes"]}
    split_groups = {b.split("-")[0] for b in sb}
    ok = s["ksic_group"].isin(get(cfg, "ksic.analysis_groups")) & ~s["ksic11"].isin(get(cfg, "market_area.exclude_store_codes"))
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
_FLOW_WEEKDAY_CACHE = {}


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
    출력: dict {소분류 코드: {industry, method(고른 후보 이름), parameters(설정 11개 목록), weights(세세분류 → 무게 dict, 무게를 쓰지 않으면 None),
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
        rules[row.g] = {"industry": row.industry, "method": row.chosen, "parameters": list(spec["parameters"]),
                        "weights": dict(zip(learned["subtype"], learned["weight"])) if uses_weights else None, "mean_weight": mean_weight}
    return rules


def flow_weekday_points(cfg: dict) -> pd.DataFrame:
    """
    강남·춘천의 요일별 유동인구를 격자점마다 읽음 (SK텔레콤 요일별 파일, 원자료 01 압축 안에서 바로 읽음)
    입력: cfg 설정(flow.dedup, allocation.gangnam_chuncheon.flow_table·flow_weekday_columns, region.flow_block_prefix)
    출력: 표 (달 × 지역 × 격자점 × 요일 행) — month(YYYYMM), region, x, y(격자점 좌표 m), dow(0 = 월요일), pop(인구 수)
    알고리즘
    1. 원자료 경로마다 한 번만 계산하고 캐시에 둠
    2. 압축 안의 요일별 파일을 달마다 읽고 완전히 같은 행을 뺌 (12월 파일은 모든 행이 두 번씩 있음, flow.dedup)
    3. 같은 달·소지역·좌표에 값이 다른 행이 없는지 확인함
    4. 소지역 코드 앞 5자리로 강남·춘천을 정하고 다른 지역은 뺌
    5. 요일 열을 긴 표로 펴고 달 × 지역 × 격자점 × 요일마다 합함
    """
    raw_path = paths()["raw"]["card"]
    if str(raw_path) in _FLOW_WEEKDAY_CACHE:
        return _FLOW_WEEKDAY_CACHE[str(raw_path)]
    from pathlib import Path as _Path
    from common import zip_files
    assert get(cfg, "flow.dedup") == "drop_exact_duplicate_rows"
    rules = get(cfg, "allocation.gangnam_chuncheon")
    weekday_columns = rules["flow_weekday_columns"]
    file_prefix = rules["flow_table"] + "_"
    block_prefix_to_region = get(cfg, "region.flow_block_prefix")
    monthly_tables = []
    with zipfile.ZipFile(raw_path) as zip_file:
        files = zip_files(zip_file)
        flow_files = sorted(name for name in files if _Path(name).name.startswith(file_prefix) and name.endswith(".csv"))
        for name in flow_files:
            month_table = pd.read_csv(zip_file.open(files[name]), sep="|", dtype={"STD_YM": str, "BLOCK_CD": str})
            monthly_tables.append(month_table.drop_duplicates())          # 12월 파일은 모든 행이 두 번씩 들어 있다
    wide = pd.concat(monthly_tables, ignore_index=True)
    assert not wide.duplicated(["STD_YM", "BLOCK_CD", "X_COORD", "Y_COORD"]).any(), "같은 달·소지역·좌표에 값이 다른 행이 둘 있다"
    wide["region"] = wide["BLOCK_CD"].str[:5].map(block_prefix_to_region)   # 소지역 코드 앞 5자리 → 강남·춘천
    wide = wide[wide["region"].notna()]
    long = wide.melt(id_vars=["STD_YM", "region", "X_COORD", "Y_COORD"], value_vars=list(weekday_columns), var_name="column", value_name="pop")
    long["dow"] = long["column"].map(weekday_columns)
    long = long.rename(columns={"STD_YM": "month", "X_COORD": "x", "Y_COORD": "y"})
    points = long.groupby(["month", "region", "x", "y", "dow"], as_index=False)["pop"].sum()
    _FLOW_WEEKDAY_CACHE[str(raw_path)] = points
    return points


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


def unit_weekday_flow(cfg: dict, units: pd.DataFrame, flow_points: pd.DataFrame) -> pd.Series:
    """
    단위(상권 또는 행정동) × 달 × 요일의 유동인구를 냄
    입력: cfg 설정 / units 단위 표(market_id·region·geometry_wkt) / flow_points 요일별 유동인구 격자점(flow_weekday_points 결과)
    출력: Series ((market_id, month, dow) 색인 → 인구 수 합)
    알고리즘
    1. _points_in_units로 격자점을 단위에 짝지음
    2. 단위 × 달 × 요일마다 pop을 합함
    """
    inside = flow_points.merge(_points_in_units(cfg, flow_points, units), on=["region", "x", "y"])
    return inside.groupby(["market_id", "month", "dow"])["pop"].sum()


def dong_flow(cfg: dict, dong_units_table: pd.DataFrame) -> dict:
    """
    행정동마다 달마다의 유동인구 재료를 만듦 (지역 → 행정동 배분에 씀)
    입력: cfg 설정(allocation.gangnam_chuncheon.young_ages·adult_ages) / dong_units_table 행정동 단위 표(dong_units 결과, 행정동마다 한 행)
    출력: dict {지역: {"dongs": 행정동 id 목록, "area": 면적 배열 (행정동 수,) m², 달(YYYYMM): {"weekday": 배열 (7요일, 행정동 수),
       "flow_mean": (행정동 수,) 일곱 요일 평균, "age_20_39"·"age_20_59": (행정동 수,) 인구 수}}}
    알고리즘
    1. 행정동 목록이 같으면 캐시를 씀
    2. 요일별 유동인구(flow_weekday_points)를 행정동 × 달 × 요일로 모음
    3. 성·연령 유동인구(전처리 flow_age)를 50m 격자점이 든 행정동으로 모아 20~39세·20~59세 합을 냄
    4. 지역 × 달마다 요일 행렬, 월평균(일곱 요일 평균), 연령 인구를 행정동 순서로 채움 (시각별 유동인구는 쓰는 후보가 없어 만들지 않음)
    """
    key = tuple(sorted(dong_units_table["market_id"]))
    if key in _DONG_FLOW_CACHE:
        return _DONG_FLOW_CACHE[key]
    rules = get(cfg, "allocation.gangnam_chuncheon")
    weekday = flow_weekday_points(cfg)
    weekday_by_unit = unit_weekday_flow(cfg, dong_units_table, weekday)
    age = processed("flow_age")
    age = age[age["region"].isin(dong_units_table["region"].unique())]
    age_points = age.groupby(["month", "region", "x", "y", "age"], observed=True, as_index=False)["pop"].sum()
    age_inside = age_points.merge(_points_in_units(cfg, age_points, dong_units_table), on=["region", "x", "y"])
    young = age_inside[age_inside["age"].isin(rules["young_ages"])].groupby(["market_id", "month"], observed=True)["pop"].sum()
    adult = age_inside[age_inside["age"].isin(rules["adult_ages"])].groupby(["market_id", "month"], observed=True)["pop"].sum()
    out = {}
    for region, units in dong_units_table.groupby("region", sort=False):
        dongs = list(units["market_id"])
        by_region = {"dongs": dongs, "area": units["area_m2"].to_numpy(float)}
        for month in sorted(weekday["month"].unique()):
            matrix = np.array([[weekday_by_unit.get((dong, month, day), 0.0) for dong in dongs] for day in range(7)])
            by_region[month] = {"weekday": matrix, "flow_mean": matrix.mean(axis=0),
                                "age_20_39": np.array([young.get((dong, month), 0.0) for dong in dongs]),
                                "age_20_59": np.array([adult.get((dong, month), 0.0) for dong in dongs])}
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
    4. 공통 업종이면 달마다 dong_rule.block_static·weekday_ratio로 재료를 만들고 daily_shares로 날마다의 몫을 냄 (시각별 유동인구를 쓰는 후보면 오류)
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
                assert not rule_module.parameter_uses_hourly(rule["parameters"]), "시각별 유동인구를 쓰는 후보는 강남·춘천에 만들지 않았다"
                blocks, order = [], []
                for month, in_month in cal.groupby(months, sort=True):
                    material = units[month]
                    hourly = np.tile(material["flow_mean"][:, None], (1, rule_module.N_HOURS))   # 쓰지 않는 자리 (위 확인)
                    static = rule_module.block_static(region, month, counts, coefficients, material["flow_mean"], hourly, units["area"],
                                                      material["age_20_39"], material["age_20_59"], dongs)
                    ratio = rule_module.weekday_ratio(material["weekday"], material["flow_mean"], in_month["date"].dt.dayofweek.to_numpy())
                    blocks.append((static, ratio))
                    order.append(in_month["day_idx"].to_numpy())
                share_by_day = np.zeros((len(cal), len(dongs)))
                for day_index, shares in zip(order, rule_module.daily_shares(blocks, rule["parameters"])):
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
    행정동 × 묶음의 몫과 추정 매출을 냄 (13 노트북의 행정동 층과 15 노트북이 씀)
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
                       markets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    상권 × 묶음의 점포 수, 몫, 추정 매출을 냄
    입력: cfg 설정(market_area.main_snapshot, allocation.gangnam_chuncheon.outside_label) / rows 카드 행 / bmap 카드 업종 → 묶음 / stores_b 묶음을 붙인 점포 /
       mstores 점포 → 상권(전처리 market_stores) / markets 상권 표(전처리 markets)
    출력: (상권 × 묶음 표 — market_id, region, bundle, share(지역 묶음 매출 중 이 상권 몫), n_store, region_sales·region_stores·per_store,
       est_sales(7~12월 합, 원, 신한카드 결제 기준), share_h1(상권 점포 수 ÷ 지역 점포 수, 비교용), est_sales_h1, method, 지역 × 묶음 표)
    알고리즘
    1. dong_units로 행정동 단위와 점포 배정을 만들고 지역 × 묶음 매출 표를 만듦
    2. 지역 → 행정동 몫(dong_bundle_shares)과 행정동 → 상권 조각 몫(piece_bundle_shares)을 냄
    3. 상권 밖 조각을 빼고 몫 = Σ_행정동 (행정동 몫 × 조각 몫)을 상권 × 묶음으로 합함 (상권 밖 몫은 어느 상권에도 가지 않음)
    4. main_snapshot 상권에 지역 묶음 매출을 붙여 추정 매출 = 지역 묶음 매출 × 몫
    5. 비교용 점포 수 비중·그 매출과 묶음의 배분 방법을 붙임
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
    return comp.reset_index(drop=True), reg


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
#   팀 모형 = 08 노트북의 업종별 HGAM (modeling.fit_effect_models. 10개 지역으로 맞추고, 08 노트북이 계수와 부트스트랩 추출값을 저장한다).
#   칸 = 지역 × 분석 업종(공통 업종 13개, 공통 업종 하나 = KSIC 소분류 하나). 효과는 강남·춘천 2025년 184일에서 읽는다. 연령대는 없다.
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
    08 노트북이 저장한 업종별 HGAM을 읽고 효과를 읽을 강남·춘천 행을 붙임
    입력: cfg 설정(modeling.datasets, weather.stations)
    출력: dict — model(modeling.HGAMByIndustry, 업종마다 HGAM 하나와 부트스트랩 계수 추출값), scaler(빈 표, HGAM은 원래 단위),
       train(팀 공유 표의 강남·춘천 2025년 행, 날 × 업종 × 지역, 184일 × 13업종 × 2지역)
    알고리즘
    1. 팀 공유 표를 읽고 첫 자료(강남·춘천) 행만 남김 (지역이 weather.stations와 같은지 확인)
    2. 업종마다 KSIC 소분류가 하나인지 확인함
    3. 저장한 HGAM을 읽고 업종이 분석 업종과 같은지 확인함 (다르면 08 노트북을 다시 돌리라고 알림)
    4. 빈 스케일러와 함께 묶어 돌려줌
    """
    table = modeling.load_table(cfg)
    dataset = modeling.dataset_names(cfg)[0]
    train = table[table["data"].eq(dataset)].reset_index(drop=True)
    assert set(train["region"]) == set(get(cfg, "weather.stations")), "팀 공유 표의 첫 자료가 강남·춘천이 아니다"
    assert train.groupby("industry")["ksic_group"].nunique().eq(1).all()
    model = modeling.load_effect_models(cfg)
    assert set(model.models) == set(train["industry"]), "저장한 HGAM의 업종이 분석 업종과 다르다. 08 노트북을 다시 돌리세요"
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
    입력: cfg 설정 / fitted 팀 모형 dict(train = 강남·춘천 날 × 업종 × 지역 행, model에 08 노트북의 계수 추출값) / t_ref 지역별 기준 기온(℃)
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
    05 노트북 검정과 같은 읽는 조건에서 칸마다 HGAM 효과(%)를 냄 (hypotheses.continuous.read_at: 기온 30→35℃, 강수 0→10mm)
    입력: cfg 설정(hypotheses.continuous.read_at) / fitted 팀 모형 dict(train = 강남·춘천 날 × 업종 × 지역 행)
    출력: 표 (지역 × 업종 × 읽는 기준 행) — region, industry, read(temp·rain), effect_pct(%)
    알고리즘
    1. 지역 × 업종 칸을 한 행씩 고름
    2. 나머지 날씨를 기온 25℃, 강수 0mm로 두고 바꿀 값만 from·to로 둔 두 행을 만듦 (강수는 log(1 + mm))
    3. 두 행의 날씨 몫 차이를 (exp(차이) − 1) × 100으로 바꿈 (날과 상관없는 값)
    """
    read_at = get(cfg, "hypotheses.continuous.read_at")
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


def team_filter_effects(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, term_effects: pd.DataFrame, scen: dict, other: str,
                        term_draws: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    웹페이지 탭 1 필터용 지역 효과(%)를 지역 × 웹 업종 묶음 × 연령대 × 시나리오로 냄
    입력: cfg 설정(market_area.amount_range.effect_ci) / rows 카드 행 / bmap 카드 업종 → 묶음 / term_effects 항 효과(지역 × 업종 × 항, log 단위) /
       scen 시나리오 {이름: [항]} / other 상권 추정 제외 업종 묶음 이름(본문에서는 쓰지 않음) / term_draws 항 효과 추출값(있으면 95% 구간을 냄)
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


RAIN_LEVELS = ["none", "rain", "rain_with_strong"]          # 웹페이지 강수 격자의 세 단계 (web.direct.rain_to_terms)


def team_rain_levels(fitted: dict) -> dict:
    """
    강수 단계마다 그 단계의 날에 온 log(1 + 일강수량)의 평균을 냄 (13 노트북이 보여 주는 설명용 값, 계산에는 쓰지 않음)
    입력: fitted 팀 모형 dict(train = 강남·춘천 날 × 업종 × 지역 행)
    출력: dict {지역: {단계: log(1 + mm) 평균}} — none = 0, rain = 강수일, rain_with_strong = 강한 비가 함께 온 강수일 (그 날이 없으면 단계 없음)
    알고리즘
    1. 지역 × 날마다 한 행만 남김
    2. 지역마다 강수일·강한 비 온 강수일의 rain_log 평균을 냄
    """
    days = fitted["train"].drop_duplicates(["region", "date"])
    levels = {}
    for region, in_region in days.groupby("region"):
        on_rain_day = in_region["rain"].astype(bool)
        on_strong_rain_day = on_rain_day & in_region["rain_strong"].astype(bool)
        levels[region] = {"none": 0.0}
        if on_rain_day.any():
            levels[region]["rain"] = float(in_region.loc[on_rain_day, "rain_log"].mean())
        if on_strong_rain_day.any():
            levels[region]["rain_with_strong"] = float(in_region.loc[on_strong_rain_day, "rain_log"].mean())
    return levels


def _team_rain_level_parts(fitted: dict, all_draws: bool) -> dict:
    """
    칸(지역 × KSIC 소분류)마다 강수 단계별 강수 효과(log)를 냄
    입력: fitted 팀 모형 dict(train = 강남·춘천 날 × 업종 × 지역 행) / all_draws 부트스트랩 추출값마다 낼지
    출력: dict {(지역, KSIC 소분류): {단계: 값}} — 값은 log 차이 수, all_draws면 배열 (추출 수,). none = 0
    알고리즘
    1. 행마다 날씨 몫 차이 = 예측(실제 강수량) − 예측(0mm)을 계산함
    2. 칸마다 강수일 평균 → rain, 강한 비 온 강수일 평균 → rain_with_strong
    3. team_term_effects의 강수일·강한 비와 같은 날·같은 평균이라, 기준 기온에서의 강수 단계 효과 = 프리셋의 강수 효과
    4. 그 단계의 날이 없으면 단계를 두지 않음
    """
    rows = fitted["train"]
    model = fitted["model"]
    change = model.weather_part(rows, all_draws=all_draws) - model.weather_part(modeling.set_weather(rows, "rain_sum_day", 0.0), all_draws=all_draws)
    on_rain = rows["rain"].astype(bool).to_numpy()
    on_strong = on_rain & rows["rain_strong"].astype(bool).to_numpy()
    out = {}
    for cell, index in rows.groupby([rows["region"], rows["ksic_group"].astype(str)], sort=False).indices.items():
        parts = {"none": np.zeros(change.shape[1:])}
        rain_rows, strong_rows = index[on_rain[index]], index[on_strong[index]]
        if len(rain_rows):
            parts["rain"] = change[rain_rows].mean(axis=0)
        if len(strong_rows):
            parts["rain_with_strong"] = change[strong_rows].mean(axis=0)
        out[cell] = parts
    return out


def team_curve_log_ratios(fitted: dict, temps: list[float], refs: dict, all_draws: bool = False) -> dict:
    """
    기온 격자 × 강수 단계에서 팀 모형의 log 비율을 칸마다 냄
    입력: fitted 팀 모형 dict(train = 강남·춘천 날 × 업종 × 지역 행) / temps 기온 격자(℃) 목록 / refs 기준값(web_direct_refs: base_temp, obs_min, obs_max) /
       all_draws 08 노트북의 부트스트랩 추출값마다 낼지(곡선 표의 95% 구간용)
    출력: dict {(지역, KSIC 소분류): {단계: 배열}} — 배열 (len(temps) + 1,), 마지막 = 기준 기온. all_draws면 (len(temps) + 1, 추출 수). 값은 log 비율
    알고리즘
    1. 기준(기준 기온, 강수 0mm)의 날씨 몫을 계산함
    2. 격자 기온마다 그 지역의 관측 범위(obs_min~obs_max)로 자른 기온(끝값에서 멈춤), 강수 0mm로 날씨 몫을 계산하고 기준을 뺀 뒤 칸마다 평균 → 기온 부분
    3. _team_rain_level_parts로 강수 단계별 강수 부분을 냄
    4. HGAM은 기온 곡선과 강수 곡선을 더하는 꼴이라 log 비율 = 기온 부분 + 강수 부분 (그 단계가 있는 칸만)
    """
    rows = fitted["train"]
    model = fitted["model"]
    base_temp = refs["base_temp"]
    region_of_row = rows["region"]
    no_rain = {"rain_sum_day": 0.0, "rain_log": 0.0}
    baseline = model.weather_part(rows.assign(tmax_day=region_of_row.map(base_temp).astype(float), **no_rain), all_draws=all_draws)
    cell_keys = [rows["region"].to_numpy(), rows["ksic_group"].astype(str).to_numpy()]      # 칸 = 지역 × KSIC 소분류
    temp_parts = []
    for position in range(len(temps) + 1):
        if position < len(temps):
            temp_of_region = {region: float(np.clip(temps[position], refs["obs_min"][region], refs["obs_max"][region])) for region in base_temp}
        else:
            temp_of_region = base_temp
        change = model.weather_part(rows.assign(tmax_day=region_of_row.map(temp_of_region).astype(float), **no_rain), all_draws=all_draws) - baseline
        temp_parts.append(pd.DataFrame(change).groupby(cell_keys, sort=False).mean())
    rain_parts = _team_rain_level_parts(fitted, all_draws)
    out = {}
    for cell in temp_parts[0].index:
        temp_part = np.stack([one.loc[cell].to_numpy(float) for one in temp_parts])
        if not all_draws:
            temp_part = temp_part[:, 0]
        for level in RAIN_LEVELS:
            if level in rain_parts[cell]:
                out.setdefault(cell, {})[level] = temp_part + rain_parts[cell][level]
    return out


def _weighted_percent(arrays: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """
    배열들을 가중 평균함
    입력: arrays 같은 모양의 배열 목록(1차원 또는 추출값 축이 붙은 2차원, 효과 %) / weights 가중치 목록(매출 원)
    출력: 배열 (arrays 하나와 같은 모양)
    알고리즘
    1. 가중치를 합 1로 맞추고 배열을 쌓아 가중 합을 냄
    """
    return np.tensordot(np.array(weights, float) / np.sum(weights), np.stack(arrays), axes=1)


def team_direct_tables(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, log_ratios: dict, keys_ba: list) -> tuple[dict, dict]:
    """
    직접 조정 효과(%)를 묶음 × 연령대와 지역 × 웹 업종 묶음으로 펼침
    입력: cfg 설정 / rows 카드 행 / bmap 카드 업종 → 묶음 / log_ratios 칸별 log 비율(team_curve_log_ratios, {(지역, 소분류): {단계: 배열}}) /
       keys_ba (지역, 묶음, 연령대) 키 목록
    출력: (dict {(지역, 묶음, 연령대): {단계: 효과 % 배열}}, dict {(지역, 웹 업종 묶음 또는 "전체"): {단계: 효과 % 배열}}) — 배열 모양은 log_ratios와 같음
    알고리즘
    1. log 비율을 (exp − 1) × 100으로 바꿈
    2. 묶음 × 연령대 = 그 묶음이 든 공통 업종의 값 (모든 연령대에 같은 값)
    3. 지역 × 묶음 매출(원)을 모으고 값이 있는 묶음을 그대로 넣음
    4. 지역 "전체" = 단계마다 값이 있는 묶음을 매출로 가중 평균함
    5. 공통 업종에 없는 묶음과 상권 추정 제외 업종 묶음은 넣지 않음 (화면은 추정 불가로 둠)
    """
    percent = {cell: {level: np.expm1(values) * 100 for level, values in by_level.items()} for cell, by_level in log_ratios.items()}
    by_bundle_age = {key: percent[(key[0], key[1].split("-")[0])] for key in keys_ba if (key[0], key[1].split("-")[0]) in percent}
    sold = rows.merge(bmap[["industry", "bundle"]], on="industry")
    sales = sold[sold["bundle"].ne("")].groupby(["region", "bundle"])["amount"].sum().astype(float)
    by_group = {}
    for region, in_region in sales.groupby(level="region"):
        with_effect = {bundle: amount for (_, bundle), amount in in_region.items() if (region, bundle.split("-")[0]) in percent}
        for bundle in with_effect:
            by_group[(region, bundle)] = percent[(region, bundle.split("-")[0])]
        whole = {}
        for level in RAIN_LEVELS:
            having = [bundle for bundle in with_effect if level in percent[(region, bundle.split("-")[0])]]
            if having:
                whole[level] = _weighted_percent([percent[(region, bundle.split("-")[0])][level] for bundle in having],
                                                 [with_effect[bundle] for bundle in having])
        if whole:
            by_group[(region, WEB_ALL)] = whole
    return by_bundle_age, by_group


def team_curve_tables(cfg: dict, direct_by_group: dict, refs: dict, n_days: int,
                      draws_by_group: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    탭 3·4의 곡선 표와 강수 효과 요약을 만듦
    입력: cfg 설정(market_area.amount_range.effect_ci, web.model_id) / direct_by_group 곡선 격자에서 낸 지역 × 웹 업종 묶음 효과(team_direct_tables의 둘째 값, %) /
       refs 기준값(curve_grid, base_temp, obs_min, obs_max) / n_days 기간 날 수 /
       draws_by_group 같은 계산을 추출값마다 한 값(team_curve_log_ratios(all_draws=True) → team_direct_tables, 있으면 95% 구간을 냄)
    출력: (곡선 표 (지역 × 묶음 × 강수 단계 × 기온 행) — region, group, temp(℃), is_base, rain_level, ratio(1 + 효과/100), lo·hi(비율, 추출값이 없으면 빈 값),
       beyond_fit(관측 범위 밖), model_id, 요약 표 (지역 × 묶음 행) — n, tmin·tmax(관측 범위 ℃), rain_pct·rain_with_strong_pct·rain_strong_pct(%),
       beta_rain·beta_rain_strong(log), 각 %의 _lo·_hi)
    알고리즘
    1. 지역 × 묶음 × 단계마다 곡선 격자 + 기준 기온의 효과를 비율로 바꾸고, 추출값이 있으면 분위로 구간을 냄
    2. 관측 기온 범위 밖이면 beyond_fit으로 표시함
    3. 기준 기온에서의 강수일 효과와 log 계수, 강한 비가 더하는 몫(log 차이)과 그 %를 요약에 적음
    4. 추출값이 있으면 같은 값들의 95% 구간을 요약에 붙임
    """
    grid = refs["curve_grid"]
    ci = get(cfg, "market_area.amount_range")["effect_ci"]
    quantiles = [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100]
    table, summary = [], []
    for (region, group), by_level in direct_by_group.items():
        temps = np.r_[grid, refs["base_temp"][region]]
        for level, percent in by_level.items():
            draws = None if draws_by_group is None else draws_by_group.get((region, group), {}).get(level)
            for position, temp in enumerate(temps):
                lo, hi = (np.nan, np.nan) if draws is None else np.percentile(draws[position], quantiles)
                table.append({"region": region, "group": group, "temp": float(temp), "is_base": position == len(grid), "rain_level": level,
                              "ratio": 1.0 + percent[position] / 100, "lo": 1.0 + lo / 100, "hi": 1.0 + hi / 100,
                              "beyond_fit": bool(temp < refs["obs_min"][region] or temp > refs["obs_max"][region]),
                              "model_id": get(cfg, "web.model_id")})
        one = {"region": region, "group": group, "n": n_days, "tmin": refs["obs_min"][region], "tmax": refs["obs_max"][region]}
        at_base = {level: float(percent[-1]) for level, percent in by_level.items()}      # 기준 기온에서의 강수 단계 효과(%)
        if "rain" in at_base:
            one.update({"rain_pct": at_base["rain"], "beta_rain": float(np.log1p(at_base["rain"] / 100))})
        if "rain" in at_base and "rain_with_strong" in at_base:
            extra = np.log1p(at_base["rain_with_strong"] / 100) - np.log1p(at_base["rain"] / 100)
            one.update({"rain_with_strong_pct": at_base["rain_with_strong"], "beta_rain_strong": float(extra), "rain_strong_pct": float(np.expm1(extra) * 100)})
        group_draws = {} if draws_by_group is None else draws_by_group.get((region, group), {})
        base_draws = {level: values[-1] for level, values in group_draws.items()}           # 기준 기온에서의 강수 단계 효과(%)의 추출값
        if "rain" in base_draws and "rain" in at_base:
            one["rain_lo"], one["rain_hi"] = np.percentile(base_draws["rain"], quantiles)
        if "rain_with_strong" in base_draws and "rain_with_strong" in at_base:
            one["rain_with_strong_lo"], one["rain_with_strong_hi"] = np.percentile(base_draws["rain_with_strong"], quantiles)
            if "rain" in base_draws:
                extra_draws = np.expm1(np.log1p(base_draws["rain_with_strong"] / 100) - np.log1p(base_draws["rain"] / 100)) * 100
                one["rain_strong_lo"], one["rain_strong_hi"] = np.percentile(extra_draws, quantiles)
        summary.append(one)
    return pd.DataFrame(table), pd.DataFrame(summary)


# ==============================================================================================================
# 14. 상권 정의 목록과 웹페이지 내보내기
#   상권 정의 목록: 메인(settings.md market_area.method = greedy_cluster, 밀집 중심) 하나
#   웹페이지 데이터: 분석 결과(dataset/results)와 전처리 결과를 웹페이지 데이터 파일 하나(web/data/data.js)로 모은다.
#     브라우저에서 모형을 계산하지 않는다. 브라우저는 이 값을 보여 주고, 상권 × 업종 묶음 × 연령대를 고를 때만
#     "상권 점포 비중 × 지역 일별 매출 × 연령 보정 계수"를 곱한다 (12 노트북의 배분 규칙과 같음).
#     금액 단위는 만 원(반올림). 비율은 %. 상권 값은 모두 추정
# ==============================================================================================================
# 분석 결과 폴더 (dataset/results 아래, 노트북 이름과 같음)
# 노트북 순서: 1 EDA·명제(01~03) → 2 가설(04) → 3 검정(05·06) → 4 정리(07) → 5 모형(08~10) → 활용(11~15)
RESULT_DIRS = {"data": "01_자료_살펴보기", "weather": "02_이상기상_정의", "propositions": "03_분석_명제",
               "hypotheses": "04_가설_세우기", "tests": "05_가설_검정_대회", "tests_gg": "06_가설_검정_경기", "test_summary": "07_검정_결과_정리",
               "effects": "08_효과_모형", "evaluation": "09_예측_성능",
               "sensitivity": "10_예측_성능_점검", "market_def": "11_상권_정의", "market": "12_상권_취약도와_피해_추정",
               "web": "13_웹페이지_데이터_만들기"}
METHOD_KR = {"greedy_cluster": "밀집 중심"}   # 상권 정의의 이름 (밀집 중심 하나)
WEB_EVENT_KR = {"heat": "폭염일", "rain": "강수일", "rain_strong": "강한 비 추가", "rain_with_strong": "강수일 + 강한 비", "humid": "고습도일"}
WEB_OTHER = "상권 추정 제외 업종"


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


def web_group_names(cfg: dict, bmap: pd.DataFrame) -> dict:
    """
    웹 업종 묶음의 화면 이름을 만듦
    입력: cfg 설정(ksic.groups, market_area.no_store_card_industries) / bmap 카드 업종 → 묶음(bundles.csv)
    출력: dict {묶음: 이름} — 소분류 묶음 "코드 이름", 나눈 471 묶음 "471 종합 소매업: 편의점" 식, 마지막에 상권 추정 제외 업종 묶음
    알고리즘
    1. 빈 값이 아닌 묶음마다 소분류 코드의 KSIC 이름을 붙이고, 나눈 묶음은 뒤 이름을 덧붙임
    2. 상권 추정 제외 업종 묶음 이름에 업종 수를 적어 더함
    """
    names = get(cfg, "ksic.groups")
    out = {}
    for b in sorted(set(bmap["bundle"]) - {""}):
        code = b.split("-")[0]
        out[b] = f"{code} {names[code]}" + (f": {b.split('-', 1)[1]}" if "-" in b else "")
    out[WEB_OTHER] = WEB_OTHER + f" (백화점·쇼핑몰 등 {len(get(cfg, 'market_area.no_store_card_industries'))}개)"
    return out


def _web_market_set(cfg: dict, mk: pd.DataFrame, asg: pd.DataFrame, comp: pd.DataFrame, W: pd.DataFrame, V: pd.DataFrame, A: pd.DataFrame,
                    ML: pd.DataFrame, E: pd.DataFrame, cshare: pd.DataFrame, st: pd.DataFrame, n_days: int, label: str, desc: str) -> dict:
    """
    상권 정의(또는 행정동) 하나의 웹 데이터 묶음을 만듦
    입력: cfg 설정(market_area.crs) / mk 단위 표(market_id·region·n_store·area_m2·geometry_wkt) / asg 점포 → 단위 배정 / comp 단위 × 묶음 구성(share, n_store, est_sales 원) /
       W 단위 × 묶음 × 연령 가중치 / V 취약도(market_rates, 단위 × 이상기상) / A 시나리오 금액(market_amounts) / ML 날마다 단위 매출(원) / E 묶음 × 연령 효과(%) /
       cshare 지역 × 묶음 × 연령 카드 비중(c) / st 상가정보 점포 표 / n_days 기간 날 수 / label 화면 이름 / desc 설명 글
    출력: dict — label, desc, summary(지역마다 단위 수·센 점포 중 단위 안 비율 %·면적 km²), markets_geo(경위도 GeoJSON, 일평균 추정 매출 만 원·라벨·대표점),
       market_comp(단위 → 묶음 → n·share·est(만 원)·k(연령 보정 계수)), market_age(단위 × 연령 가중치), vulnerability, amounts, contrib(묶음 기여 %p),
       market_daily(단위 → 날마다 만 원), stores_t(점포 종류 2 = 센 점포·단위 안, 1 = 센 점포·단위 밖, 0 = 세지 않는 점포), store_counts, market_cover_pct(%)
    알고리즘
    1. 경계를 경위도로 바꾸고 단순화한 뒤 일평균 추정 매출(만 원), 라벨, 대표점 좌표를 붙임
    2. 묶음 안 연령 가중 v를 지역 카드 연령 비중 c로 나눈 연령 보정 계수 k를 만들고 단위 × 묶음 구성을 사전으로 만듦
    3. 단위 × 연령 가중치와, 시나리오마다 묶음 기여(w × 효과 ÷ 단위 가중치 합)를 모음
    4. 점포마다 종류 t를 정하고 지역마다 단위에 배분된 추정 매출 ÷ 지역 묶음 매출(%)을 냄
    5. 요약과 표들을 JSON용으로 바꿔 묶음
    """
    from shapely import wkt as _wkt
    mk = mk.reset_index(drop=True)
    g = gpd.GeoDataFrame(mk[["market_id", "region", "n_store", "area_m2"]], geometry=mk["geometry_wkt"].map(_wkt.loads),
                         crs=get(cfg, "market_area.crs")).to_crs("EPSG:4326")
    g["geometry"] = g.geometry.simplify(0.00001)
    est = comp.groupby("market_id")["est_sales"].sum()
    g["est_daily_manwon"] = (g["market_id"].map(est) / n_days / 1e4).round(1)
    g["label"] = g["market_id"].str.split("_").str[-1].astype(int).map(lambda i: f"{i + 1}")
    cen = g.geometry.representative_point()
    g["lon"], g["lat"] = cen.x.round(6), cen.y.round(6)
    W = W.copy()
    W["v"] = W["w"] / W.groupby(["market_id", "bundle"])["w"].transform("sum")
    Wk = W.merge(cshare, on=["region", "bundle", "age"])
    Wk["k"] = Wk["v"] / Wk["c"]
    market_comp = {}
    for m, q in comp.groupby("market_id"):
        kq = Wk[Wk["market_id"].eq(m)]
        market_comp[m] = {b: {"n": int(x["n_store"]), "share": round(float(x["share"]), 9),
                              "est": round(float(x["est_sales"] / 1e4), 1),
                              "k": {a: round(float(v), 4) for a, v in kq[kq["bundle"].eq(b)].set_index("age")["k"].items()}}
                          for b, x in q.set_index("bundle").iterrows()}
    market_age = W.groupby(["market_id", "age"])["w"].sum().unstack().round(4)
    x = W.merge(E, on=["region", "bundle", "age"])
    x["c_norm"] = x["w"] * x["effect"] / x.groupby(["market_id", "event"])["w"].transform("sum")     # 상권 감소율에 대한 묶음 기여(%p)
    contrib = x.groupby(["market_id", "event", "bundle"]).agg(w=("w", "sum"), contrib=("c_norm", "sum")).reset_index()
    a = st[["상가업소번호", "region", "is_target"]].merge(asg[["상가업소번호", "market_id"]], on="상가업소번호", how="left")
    inm = a["market_id"].fillna("").ne("")
    a["t"] = np.where(~a["is_target"].astype(bool), 0, np.where(inm, 2, 1))
    cover = (comp.groupby("region")["est_sales"].sum() / comp.drop_duplicates(["region", "bundle"]).groupby("region")["region_sales"].sum() * 100)
    counted = a[a["is_target"].astype(bool)]
    return {"label": label, "desc": desc,
            "summary": {reg: {"n_market": int((mk["region"] == reg).sum()), "counted_inside_pct": round(float(q["t"].eq(2).mean() * 100), 1),
                              "area_km2": round(float(mk.loc[mk["region"].eq(reg), "area_m2"].sum() / 1e6), 2)} for reg, q in counted.groupby("region")},
            "markets_geo": json.loads(g.to_json(drop_id=True)), "market_comp": market_comp,
            "market_age": {m: row.dropna().to_dict() for m, row in market_age.iterrows()},
            "vulnerability": _records(V), "amounts": _records(A), "contrib": _records(contrib[contrib["w"] > 0.0005]),
            "market_daily": {m: (q.sort_values("day_idx")["amount"] / 1e4).round().astype(int).tolist() for m, q in ML.groupby("market_id")},
            "stores_t": {reg: q["t"].astype(int).tolist() for reg, q in a.groupby("region")},
            "store_counts": {reg: {str(k): int(v) for k, v in q["t"].value_counts().items()} for reg, q in a.groupby("region")},
            "market_cover_pct": cover.round(1).to_dict()}


def market_set_tables(cfg: dict, key: str, main: bool) -> dict:
    """
    상권 정의 하나의 표를 읽음: 경계·점포 배정(전처리 결과)과 상권 추정 결과(12 노트북)
    입력: cfg 설정(market_area.main_snapshot) / key 상권 정의 이름(main) / main 메인 정의인지(참이어야 함)
    출력: dict — markets(상권 표), market_stores(점포 → 상권), composition(상권 × 묶음), age_weights(상권 × 묶음 × 연령), vulnerability, amounts, market_daily(상권 × 날)
    알고리즘
    1. 메인 정의인지 확인함 (정의는 밀집 중심 하나)
    2. 전처리 markets·market_stores를 main_snapshot으로 자름
    3. 12 노트북 결과 폴더의 key/ 아래 csv 다섯 개를 읽음 (composition·age_weights의 bundle 열은 글자로)
    """
    assert main, key
    snap = get(cfg, "market_area.main_snapshot")
    mk, ms = processed("markets"), processed("market_stores")
    mk, ms = mk[mk["snapshot"].eq(snap)], ms[ms["snapshot"].eq(snap)]
    rd = lambda k: pd.read_csv(rpath("market", f"{key}/{k}.csv"), **({"dtype": {"bundle": str}} if k in ("composition", "age_weights") else {}))
    return {"markets": mk, "market_stores": ms, **{k: rd(k) for k in ["composition", "age_weights", "vulnerability", "amounts", "market_daily"]}}


def _web_unit_bundle(ub: pd.DataFrame) -> dict:
    """
    단위 × 묶음 × 시나리오 표를 웹 모양으로 줄임
    입력: ub 단위 × 묶음 × 시나리오 표(unit_bundle_rates, rate·lo·hi %, change_day 원)
    출력: dict {단위: {묶음: {시나리오: [변화율 %, 하한, 상한, 하루 변화 만 원, 하한, 상한]}}}
    알고리즘
    1. 행마다 변화율은 소수 3자리, 금액은 만 원으로 바꿔 소수 1자리로 넣음
    """
    out = {}
    for r in ub.itertuples(index=False):
        out.setdefault(r.market_id, {}).setdefault(r.bundle, {})[r.event] = [
            round(r.rate, 3), round(r.lo, 3), round(r.hi, 3), round(r.change_day / 1e4, 1), round(r.change_day_lo / 1e4, 1), round(r.change_day_hi / 1e4, 1)]
    return out


def _web_direct(cfg: dict, X: dict, cshare: pd.DataFrame) -> tuple[dict, dict]:
    """
    직접 조정 효과와 곡선 표를 웹 모양으로 바꿈
    입력: cfg 설정(web.direct, web.model_id, model.gam.heat_effect_reference, web.record_presets) /
       X web_extra 결과(direct_refs, direct_ba, direct_grp, curves, curve_summary, dummy_fields) / cshare 지역 × 묶음 × 연령 카드 비중(c)
    출력: (direct dict — grid, rain_grid, rain_level, rain_days_ge, base_temp, obs_max, obs_min, rules, records, model_id,
       ba[지역][묶음][연령]·grp[지역][묶음] = 강수 격자 값마다 [기온 격자 + 기준 기온(마지막) 효과 %] (단계가 없으면 null), cshare[지역][묶음][연령](연령 가중 = k × cshare),
       curves dict — grid, base_temp, obs_max, lr[지역][묶음](곡선 격자 log 비율, 강수 없음), band[지역][묶음]([비율, 하한, 상한] × 곡선 격자),
       beta(강수 log 계수), summ(강수 효과 %·구간, 관측 범위, 날 수), model_id)
    알고리즘
    1. 강수 격자의 단계마다 효과 배열을 소수 4자리로 줄여 묶음 × 연령과 지역 묶음 사전을 만듦 (추정 불가 칸은 키 없음)
    2. 카드 연령 비중을 지역 → 묶음 → 연령 사전으로 만듦
    3. 기준값과 규칙, 프리셋 기록, 모형 이름(더미면 "dummy")을 붙여 direct를 만듦
    4. 곡선 표의 강수 없음 줄에서 기온 순 log 비율과 [비율, 하한, 상한]을 모음 (격자가 refs와 같은지 확인)
    5. 요약 표에서 강수 log 계수와 강수 효과 요약을 모아 curves를 만듦
    """
    refs = X["direct_refs"]
    rl = refs["rain_level"]
    r4 = lambda a: [None if not np.isfinite(v) else round(float(v), 4) for v in a]
    ex = lambda d: [r4(d[lev]) if lev in d else None for lev in rl]
    ba, grp = {}, {}
    for (reg, b, a), d in X["direct_ba"].items():
        ba.setdefault(reg, {}).setdefault(b, {})[a] = ex(d)
    for (reg, g), d in X["direct_grp"].items():
        grp.setdefault(reg, {})[g] = ex(d)
    cs = {}
    for r in cshare.itertuples(index=False):
        cs.setdefault(r.region, {}).setdefault(r.bundle, {})[r.age] = round(float(r.c), 6)
    d = get(cfg, "web.direct")
    mid_d = DUMMY_ID if "direct" in X["dummy_fields"] else get(cfg, "web.model_id")
    direct = {"grid": refs["grid"], "rain_grid": refs["rain_grid"], "rain_level": rl, "rain_days_ge": refs["rain_days_ge"],
              "base_temp": refs["base_temp"], "obs_max": refs["obs_max"], "obs_min": refs["obs_min"],
              "rules": {"base_temp": d["base_temp"], "heat_effect_reference": get(cfg, "model.gam.heat_effect_reference"), "unit": d["unit"],
                        "weights": d["weights"], "rain_to_terms": d["rain_to_terms"], "rain_rare_mmh": d["rain_rare_mmh"],
                        "curve_heat_term": d["curve_heat_term"]},
              "records": get(cfg, "web.record_presets"), "ba": ba, "grp": grp, "cshare": cs, "model_id": mid_d}
    CT, CS = X["curves"], X["curve_summary"]
    r5 = lambda v: None if pd.isna(v) else round(float(v), 5)
    lr, bandd = {}, {}
    for (reg, g), q in CT[CT["rain_level"].eq("none")].groupby(["region", "group"], sort=False):
        q = q[~q["is_base"]].sort_values("temp")
        assert np.allclose(q["temp"].to_numpy(), refs["curve_grid"])
        lr.setdefault(reg, {})[g] = [r5(np.log(v)) for v in q["ratio"]]
        bandd.setdefault(reg, {})[g] = [[r5(a), r5(b), r5(c)] for a, b, c in zip(q["ratio"], q["lo"], q["hi"])]
    beta, summ = {}, {}
    for s in CS.to_dict("records"):
        beta.setdefault(s["region"], {})[s["group"]] = {e: r5(s.get(f"beta_{e}", np.nan)) for e in ("rain", "rain_strong")}
        dd = {e: [r5(s.get(f"{e}_pct", np.nan)), r5(s.get(f"{e}_lo", np.nan)), r5(s.get(f"{e}_hi", np.nan))]
              for e in ("rain", "rain_strong", "rain_with_strong")}
        dd.update({"fit_range": [s.get("tmin"), s.get("tmax")], "n": s.get("n")})
        summ.setdefault(s["region"], {})[s["group"]] = dd
    mid = sorted(CT["model_id"].unique())
    curves = {"grid": refs["curve_grid"], "base_temp": refs["base_temp"], "obs_max": refs["obs_max"], "lr": lr, "band": bandd,
              "beta": beta, "summ": summ, "model_id": mid[0] if len(mid) == 1 else mid}
    return direct, curves


def web_data(cfg: dict, X: dict) -> dict:
    """
    웹페이지 데이터 사전(web/data/data.js의 내용)을 만듦
    입력: cfg 설정(market_area, web, weather.stations 등) / X web_extra(cfg) 결과(행정동 층, 단위 × 묶음 프리셋, 직접 조정·곡선 표, 더미 필드)
    출력: dict (JSON용) — meta(기간·금액 단위 만 원·시나리오·등급·변동 폭·기준 기온·필드 목록 등), days(184일 날짜), regions, bounds, ages, groups,
       weather(지역 → 날마다 기온 ℃·강수 mm·이상기상 0/1), region_daily(지역 → "묶음|연령" → 날마다 만 원), region_lines(실제·적합·반사실, 만 원),
       filter_effects, region_geo, region_box, stores(점포 경위도 × 10만), stations, market_sets(main), default_set, dong_set, direct, curves,
       response_cards, tests, model_scores, weather_contribution, holdout_scores, modeling_meta
    알고리즘
    1. 02 노트북 날씨 표로 지역마다 날마다 기온·강수·이상기상·평상시·쉬는 날 목록을 만듦
    2. 카드 행을 웹 업종 묶음(제외 업종 포함) × 연령대("전체" 포함)로 나눠 지역 날마다 매출(만 원)을 만듦
    3. 12 노트북의 지역 매출선·지역 효과를 읽고, 행정동 경계(공식 데이터셋 08)를 합친 지역 경계와 상가정보 점포 좌표를 만듦
    4. 상권 정의마다 12 노트북 표로 _web_market_set과 단위 × 묶음 프리셋을 만들고, 행정동 층도 같은 모양으로 만듦
    5. _web_direct로 직접 조정과 곡선을 웹 모양으로 바꿈
    6. 지역 박스 = 효과가 있는 묶음의 지역 일평균 실제 매출 × 지역 전체 효과(%)·구간 (효과가 없는 묶음 매출에는 곱하지 않음)
    7. 04~07 노트북의 검정 표(대회·경기), 제외 업종 비중, 행정동 배분 몫, 화면 필드와 모형 이름, 09·10 노트북 성능 표, 대응 카드를 모아 _jsonable로 바꿈
    """
    rd = lambda key, name, **k: pd.read_csv(rpath(key, name), **k)
    cal = calendar_build(cfg)
    days = cal["date"].dt.strftime("%Y-%m-%d").tolist()
    snap = get(cfg, "market_area.main_snapshot")
    regions = list(get(cfg, "weather.stations"))
    # ---- 날씨 (02)
    wd = rd("weather", "weather_daily.csv").merge(cal[["day_idx", "is_holiday"]], on="day_idx")
    wd["normal"] = ~wd["any_ev"].astype(bool) & ~wd["is_holiday"].astype(bool)
    weather = {}
    for r, q in wd.sort_values("day_idx").groupby("region"):
        weather[r] = {"tmax": q["tmax_day"].round(1).tolist(), "rain_mm": q["rain_sum_day"].round(1).tolist(),
                      "rain1h": q["rain_max1h_day"].fillna(0).round(1).tolist(),
                      **{k: q[k].astype(int).tolist() for k in ["heat", "rain", "rain_strong", "humid", "normal", "is_offday"]}}
    # ---- 지역 일별 실제 매출: 웹 업종 묶음 × 연령대 (만 원)
    rows = analysis_rows(cfg)
    bmap = rd("market", "bundles.csv", dtype={"industry_group": str, "bundle": str}).fillna({"bundle": ""})
    gnames = web_group_names(cfg, bmap)
    r = rows.merge(bmap[["industry", "bundle"]], on="industry").merge(cal[["date", "day_idx"]], on="date")
    r["wg"] = r["bundle"].replace("", WEB_OTHER)
    ages = MARKET_AGES
    region_daily = {}
    for reg, q in r.groupby("region"):
        out = {}
        for grp in ["전체"] + sorted(q["wg"].unique()):
            qg = q if grp == "전체" else q[q["wg"].eq(grp)]
            for age in ["전체"] + ages:
                qa = qg if age == "전체" else qg[qg["age"].eq(age)]
                s = qa.groupby("day_idx")["amount"].sum().reindex(range(len(cal)), fill_value=0)
                out[f"{grp}|{age}"] = (s / 1e4).round().astype(int).tolist()
        region_daily[reg] = out
    reg_tot = rows.groupby("region")["amount"].sum()
    # ---- 지역 매출선 (실제·팀 모형 적합값·이상기상이 없었다면, 12 노트북)
    rl = rd("market", "region_daily.csv")
    region_lines = {reg: {k: (q.sort_values("day_idx")[k] / 1e4).round().astype(int).tolist() for k in ["amount", "fit", "cf"]}
                    for reg, q in rl.groupby("region")}
    # ---- 지역 효과 (탭 1·2, 12 노트북)
    FE = rd("market", "filter_effects.csv", dtype={"group": str})
    # ---- 지역 경계 (행정동 경계 합침)
    dong = read_boundary(cfg)
    outline = dong.dissolve(by="region")[["geometry"]].to_crs("EPSG:4326")
    outline["geometry"] = outline.geometry.simplify(0.0002)
    region_geo = json.loads(outline.reset_index().to_json(drop_id=True))
    bounds = {reg: [round(v, 5) for v in outline.loc[reg].geometry.bounds] for reg in outline.index}
    # ---- 점포 좌표 (탭 1·2 확인용 점): 상가정보 main_snapshot의 모든 점포. 경위도 × 10만(정수). 종류 t는 상권 정의마다 다름(아래 묶음)
    st = processed("stores06")
    st = st[st["snapshot"].eq(snap)].sort_values(["region"], kind="stable").reset_index(drop=True)
    stores = {reg: {"lon": (q["경도"].astype(float) * 1e5).round().astype(int).tolist(),
                    "lat": (q["위도"].astype(float) * 1e5).round().astype(int).tolist()} for reg, q in st.groupby("region")}
    # ---- 상권 묶음: 메인(밀집 중심) 하나. data.js의 market_sets.main
    E = rd("market", "bundle_age_effects.csv", dtype={"bundle": str})
    ra = rows[rows["age"].isin(ages)].merge(bmap[["industry", "bundle"]], on="industry")
    cshare = ra.groupby(["region", "bundle", "age"])["amount"].sum()
    cshare = (cshare / cshare.groupby(level=["region", "bundle"]).transform("sum")).rename("c").reset_index()
    sets = {}
    mnames = get(cfg, "web.market_names")                 # 화면 이름 (settings.md web.market_names)
    for key, dfn in market_definitions(cfg).items():
        T = market_set_tables(cfg, key, dfn["main"])
        sets[key] = _web_market_set(cfg, T["markets"], T["market_stores"], T["composition"], T["age_weights"], T["vulnerability"],
                                    T["amounts"], T["market_daily"], E, cshare, st, len(cal), mnames.get(key, dfn["label"]), dfn["desc"])
        sets[key]["bundle_rates"] = _web_unit_bundle(X["unit_bundle"][key])
        sets[key].pop("market_daily")          # 날마다 단위 매출은 브라우저가 지역 묶음 매출 × 점포 비중으로 만든다 (쓰는 화면 없음)
    # ---- 행정동 층: 상권과 같은 모양. 날마다 추정 매출선과 점포 종류는 쓰지 않아 넣지 않는다
    mk_d = X["dong_markets"]
    dong = _web_market_set(cfg, mk_d, X["dong_stores"], X["dong_comp"], X["dong_age_weights"], X["dong_vulnerability"], X["dong_amounts"],
                           pd.DataFrame(columns=["market_id", "day_idx", "amount"]), E, cshare, st, len(cal), "행정동",
                           "행정동 안의 모든 생활밀착 점포로 지역 매출을 배분 (상권 결과를 합친 값이 아님)")
    for k in ("stores_t", "store_counts", "market_daily"):
        dong.pop(k)
    nm = dict(zip(mk_d["market_id"], mk_d["name"]))
    for f in dong["markets_geo"]["features"]:
        f["properties"]["label"] = f["properties"]["name"] = nm[f["properties"]["market_id"]]
    dong["summary"] = {reg: {"n_market": int(q["market_id"].nunique()), "area_km2": round(float(q["area_m2"].sum() / 1e6), 2)}
                       for reg, q in mk_d.groupby("region")}
    dong["bundle_rates"] = _web_unit_bundle(X["unit_bundle"]["dong"])
    direct, curves = _web_direct(cfg, X, cshare)
    # 지역 박스(탭 1·2): 효과가 있는 업종 묶음의 지역 일평균 실제 매출 × 지역 전체 효과.
    #   팀 모형의 효과가 없는 묶음(공통 업종 밖, 상권 추정 제외 업종)의 매출에는 효과를 곱하지 않는다 (coverage = 효과가 있는 묶음 ÷ 배분 가능 매출)
    A = rd("market", "main/amounts.csv")
    allocatable = r[r["bundle"].ne("")].groupby("region")["amount"].sum()
    region_box = {}
    for reg in regions:
        region_box[reg] = {}
        for sc in get(cfg, "market_area.scenarios"):
            f_ = FE[FE["region"].eq(reg) & FE["group"].eq("전체") & FE["age"].eq("전체") & FE["event"].eq(sc)].iloc[0]
            nd = int(A.loc[A["region"].eq(reg) & A["event"].eq(sc), "n_event_days"].iloc[0])
            covered_sales = float(allocatable[reg] * f_["coverage"])
            daily = covered_sales / len(cal)
            region_box[reg][sc] = {"daily_manwon": round(daily / 1e4, 1), "covered_share_pct": round(covered_sales / float(reg_tot[reg]) * 100, 1),
                                   "effect": f_["effect"], "lo": f_["lo"], "hi": f_["hi"],
                                   "change_day_manwon": round(daily * f_["effect"] / 100 / 1e4, 1),
                                   "change_day_lo_manwon": round(daily * f_["lo"] / 100 / 1e4, 1),
                                   "change_day_hi_manwon": round(daily * f_["hi"] / 100 / 1e4, 1), "n_event_days": nd}
    # ---- 방법 페이지 표 (04~07)
    test_columns = ["검정", "지역", "가설 항", "넣은 방법", "읽는 기준", "종류", "방향(요구)", "효과(%)", "효과 95% 하한(%)", "효과 95% 상한(%)", "p",
                    "공통 효과(%)"]
    contest_tests = rd("tests", "tests.csv").assign(자료="대회", **{"경기 검정": ""})
    gg_tests = rd("tests_gg", "tests.csv").assign(자료="경기")
    tests = pd.concat([contest_tests, gg_tests], ignore_index=True)[["자료", "경기 검정"] + test_columns]
    consts = json.loads(rpath("market", "constants.json").read_text(encoding="utf-8"))
    excl = rows.merge(bmap, on=["industry", "industry_group"])
    excl_share = (excl[excl["bundle"].eq("")].groupby("region")["amount"].sum() / reg_tot * 100).round(1).to_dict()
    # 행정동 배분 몫: 행정동 추정 매출 합 ÷ 지역 분석 업종 매출 (나머지 = 짝이 되는 점포가 없는 업종 + 지역에 점포가 없는 묶음)
    dsum = X["dong_comp"].groupby("region")["est_sales"].sum()
    dong_alloc = (dsum / reg_tot * 100).round(2).to_dict()
    nostore = X["dong_region"][(X["dong_region"]["region_stores"] == 0) & (X["dong_region"]["region_sales"] > 0)]
    nostore_share = (nostore.groupby("region")["region_sales"].sum() / reg_tot * 100).reindex(regions).fillna(0).round(2).to_dict()
    mid = get(cfg, "web.model_id")
    dmy = set(X["dummy_fields"])
    fields = [  # 화면 필드와 모형 이름. 더미로 채운 필드는 model_id = "dummy" (탭마다 배너)
        {"key": "presets", "label": "프리셋 시나리오 결과 (변화율·등급·하루 변화 금액·묶음 기여)", "model_id": mid, "tabs": ["t1", "t2"],
         "source": "12 노트북 (상권), 13 노트북 (행정동·묶음별)"},
        {"key": "direct", "label": "직접 조정 효과 (기온 격자 × 강수 단계에서 팀 모형의 효과, 프리셋과 같은 기준)", "model_id": DUMMY_ID if "direct" in dmy else mid,
         "tabs": ["t1", "t2"], "source": "13 노트북 (12 노트북과 같은 팀 모형으로 기온·강수 격자에서 계산)"},
        {"key": "curves", "label": "업종 반응 곡선·강수 효과, 날짜로 보기 시나리오 비율", "model_id": DUMMY_ID if "curves" in dmy else mid, "tabs": ["t3", "t4"],
         "source": "13 노트북 (지역 × 업종 묶음, 12 노트북과 같은 팀 모형)"},
        {"key": "region_fit", "label": "지역 매출선의 팀 모형 적합값", "model_id": mid, "tabs": ["t3"], "source": "12 노트북 region_daily.csv"},
        {"key": "filter_effects", "label": "지역 효과 (업종 묶음별)", "model_id": mid, "tabs": ["t2"], "source": "12 노트북 filter_effects.csv"},
        {"key": "cv", "label": "예측 성능 비교 (기준·다중선형회귀·HGAM·XGBoost·LightGBM), 날씨 기여, 경기 떼어 둔 해",
         "model_id": get(cfg, "web.performance_id"), "tabs": ["t3", "t5"],
         "source": "09 노트북 model_summary.csv, 10 노트북 weather_contribution.csv·holdout_vs_cv.csv"},
    ]
    model_tables = modeling.web_tables(cfg, rd)           # 팀 모델링(09·10 노트북)의 결과를 웹 표로 바꾼 것
    groups_all = [k for k in gnames]
    return _jsonable({
        "meta": {"period": [days[0], days[-1]], "snapshot": snap, "n_days": len(days), "unit": "만 원",
                 "amount_unit_note": "금액 단위는 신한카드 데이터 레이아웃 문서에 적혀 있지 않아 확인되지 않았습니다 (원으로 가정)",
                 "event_kr": WEB_EVENT_KR, "scenarios": list(get(cfg, "market_area.scenarios")), "preset_order": get(cfg, "web.preset_order"),
                 "vulnerability_events": get(cfg, "market_area.vulnerability")["events"], "grades": get(cfg, "market_area.vulnerability")["grades"],
                 "per_store_band": consts["per_store_band"], "t_ref": consts["t_ref"], "excluded_share_pct": excl_share,
                 "dong_alloc_pct": dong_alloc, "dong_nostore_share_pct": nostore_share,
                 "min_stores": get(cfg, "market_area.min_stores"), "market_method": get(cfg, "market_area.method"),
                 "greedy": get(cfg, "market_area.greedy"), "market_note": market_algorithm_note(cfg), "model_id": mid, "fields": fields,
                 "dummy_fields": sorted(dmy), "generator": "notebooks/13_웹페이지_데이터_만들기.ipynb, code/analysis.py web_extra·web_data",
                 "direct_missing_cells": X["direct_missing_cells"], "effect_ci": get(cfg, "market_area.amount_range")["effect_ci"],
                 "date_view": get(cfg, "web.date_view")},
        "days": days, "regions": regions, "bounds": bounds, "ages": ages,
        "groups": [{"id": k, "name": v, "market": k != WEB_OTHER} for k, v in gnames.items()],
        "weather": weather, "region_daily": region_daily, "region_lines": region_lines,
        "filter_effects": _records(FE, ["region", "group", "age", "event", "effect", "lo", "hi"]),
        "region_geo": region_geo, "region_box": region_box, "stores": stores, "stations": web_stations(cfg), "market_sets": sets, "default_set": "main",
        "dong_set": dong, "direct": direct, "curves": curves, "response_cards": read_response_cards(cfg, groups_all),
        "tests": _records(tests),
        # 예측 성능 비교, 날씨 기여, 경기 떼어 둔 해 (09·10 노트북)
        # 소수 여섯째 자리까지 둔다: 넷째 자리에서 한 번 반올림한 값을 화면이 다시 반올림하면 노트북의 표와 끝자리가 달라질 수 있다
        "model_scores": _records(model_tables["model_scores"], digits=6),
        "weather_contribution": _records(model_tables["weather_contribution"], digits=6),
        "holdout_scores": _records(model_tables["holdout_scores"], digits=6),
        "modeling_meta": model_tables["meta"],
    })


def web_stations(cfg: dict) -> dict:
    """
    지하철·철도역 위치를 지역마다 모음 (공식 데이터셋 15, OpenStreetMap 2025-12-31 자료, 모든 지도에 표시)
    입력: cfg 설정(web.stations.merge_same_name_m, region.boundary_sgg_map)
    출력: dict {지역: [{name, lon, lat(경위도, 소수 6자리), n(합친 점 수)}]} — 이름·경도 순. 자료가 있는 지역은 강남·춘천뿐(경기 9개 시는 없음)
    알고리즘
    1. 압축 안의 시군구별 GeoJSON을 읽어 점을 EPSG:5179(m)로 바꿈
    2. 이름이 같은 점을 merge_same_name_m(m) 안이면 한 무리로 묶음 (OpenStreetMap은 같은 역을 노선·승강장마다 따로 찍음)
    3. 무리마다 평균 위치를 경위도로 되돌리고 점 수를 셈
    """
    from pyproj import Transformer
    d = get(cfg, "web.stations.merge_same_name_m")
    sgg = get(cfg, "region.boundary_sgg_map")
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
                    lon, lat = back.transform(*np.mean(g, axis=0))
                    rows.append({"name": nm, "lon": round(float(lon), 6), "lat": round(float(lat), 6), "n": len(g)})
            out[region] = sorted(rows, key=lambda r: (r["name"], r["lon"]))
    return out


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


# ----------------------------------------------------------------------------- 상권 정의 설명 (웹 탭 5)
def market_algorithm_note(cfg: dict) -> dict:
    """
    웹 탭 5의 상권 정의 설명을 만듦
    입력: cfg 설정(market_area.greedy·min_stores·gyeonggi_markets, web.market_names)
    출력: dict — name, idea, steps(단계 글 목록), pros, cons, repro, data (값은 settings.md에서 채움)
    알고리즘
    1. 밀집도 감쇠·반경·문턱·최소 점포 수 값을 설정에서 읽음
    2. 그 값을 넣어 단계·장점·단점 글을 만듦
    """
    ma = get(cfg, "market_area")
    g = ma["greedy"]
    ms = " · ".join(f"{r} {v}" for r, v in ma["min_stores"].items()) + f"개 (경기 9개 시 {ma['gyeonggi_markets']['min_stores']}개)"
    return {"name": get(cfg, "web.market_names")["main"],
            "idea": "점포가 가장 몰린 봉우리를 중심으로 정하고, 주변 점포를 가장 가까운 중심에 묶음",
            "steps": [f"생활밀착 점포마다 밀집도 A = Σ exp(−{g['gamma_per_km']} × 거리 km) ({g['cutoff_m']}m 밖은 무시)",
                      f"반경 {g['peak_radius_m']}m 안에서 A가 가장 크고 A ≥ {g['peak_min_effective']}인 점포 = 중심",
                      f"A ≥ {g['member_min_effective']}인 점포를 {g['max_radius_m']}m 안의 가장 가까운 중심에 배정",
                      f"점포가 {ms} 미만인 군집은 버린다",
                      f"경계 = 중심끼리 나눈 칸 ∩ 점포 주변 {g['boundary_buffer_m']}m ∩ 중심에서 {g['max_radius_m']}m 원"],
            "pros": ["논문 방식 (Choi 외 2025·Yu 외 2026, 서울 적용 사례)", "생활밀착 점포 대부분이 상권 안에 든다", "학습이 없어 어느 PC에서나 같은 결과",
                     "공식 데이터만 쓴다"],
            "cons": [f"논문에 없는 세부({g['peak_radius_m']}m, 문턱 {g['peak_min_effective']}·{g['member_min_effective']})는 우리가 정함",
                     "원래 방법(Hidalgo 외 2020)은 가장 가까운 '배정된 점포'를 따라 붙이지만, 우리는 논문 문장대로 가장 가까운 '중심'에 배정",
                     f"반경 {g['max_radius_m']}m라 상권이 크고 적다", "이웃한 두 상권은 중심끼리 나눈 칸의 경계에서 곧은 선으로 나뉜다"],
            "repro": "같은 자료면 언제나 같은 결과", "data": "상가정보 (공식 데이터셋 06, 경기는 14)"}


# ----------------------------------------------------------------------------- 웹페이지의 행정동 층·직접 조정·프리셋 표
#   여기서 만드는 것은 세 가지다.
#   1) 행정동 층: 상권 결과를 합치지 않고, 행정동 안의 모든 생활밀착 점포로 지역 매출을 따로 배분한다 (상권 추정과 같은 함수)
#   2) 직접 조정 표와 곡선 표: 기온 격자 × 강수 단계에서 팀 모형의 효과를 낸다 (13-2절의 team_curve_log_ratios)
#   3) 단위 × 묶음 프리셋: 상권·행정동마다 업종 묶음 하나의 시나리오 변화율(묶음 × 연령 효과를 단위의 연령 가중으로 모음)
#   값을 얻지 못한 필드만 더미(make_dummy_*)로 채우고 model_id = "dummy"를 붙인다 (settings.md web.dummy)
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


def unit_bundle_rates(cfg: dict, W: pd.DataFrame, E: pd.DataFrame, draws: dict | None, events: list[str], comp: pd.DataFrame,
                      band: tuple[float, float], n_days: int) -> pd.DataFrame:
    """
    단위(상권·행정동) × 업종 묶음 × 시나리오의 변화율과 하루 변화 금액을 냄
    입력: cfg 설정(market_area.amount_range.effect_ci) / W 단위 × 묶음 × 연령 가중치 / E 묶음 × 연령 효과(%) / draws 효과 추출값 dict 또는 None / events 시나리오 이름 목록 /
       comp 단위 × 묶음 구성(est_sales 7~12월 합, 원) / band 점포당 매출 변동 폭 (하한, 상한) 비율 / n_days 기간 날 수
    출력: 표 (단위 × 묶음 × 시나리오 행) — market_id, region, bundle, event, rate(%), lo·hi(95% 구간 %, draws가 없으면 빈 값), est_daily(원),
       change_day·change_day_lo·change_day_hi(원)
    알고리즘
    1. 단위의 묶음 안 연령 가중 v(합 1)를 만들고 단위 × 묶음 일평균 추정 매출을 냄
    2. 시나리오마다 효과가 있는 연령만 골라 v를 합 1로 맞추고 rate = Σ v × 효과
    3. draws가 있으면 추출값을 같은 가중치로 모아 구간을 냄 (market_rates와 같은 근사)
    4. 하루 변화 = 일평균 × 변화율, 범위 = {구간 두 끝(없으면 변화율)} × {변동 폭 두 끝}의 최소~최대 (market_amounts와 같은 규칙)
    """
    ci = get(cfg, "market_area.amount_range")["effect_ci"]
    lo_q, hi_q = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    Wb = W.copy()
    Wb["v"] = Wb["w"] / Wb.groupby(["market_id", "bundle"])["w"].transform("sum")
    daily = (comp.set_index(["market_id", "bundle"])["est_sales"] / n_days).to_dict()
    out = []
    for ev in events:
        x = Wb.merge(E[E["event"].eq(ev)][["region", "bundle", "age", "effect"]], on=["region", "bundle", "age"], how="left")
        x = x[x["effect"].notna()]
        for (m, reg, b), q in x.groupby(["market_id", "region", "bundle"], sort=False):
            wk = q["v"].to_numpy() / q["v"].sum()
            rate = float(wk @ q["effect"].to_numpy())
            lo, hi = np.nan, np.nan
            if draws is not None:
                d = wk @ np.stack([draws[(reg, b, a, ev)] for a in q["age"]])
                lo, hi = float(np.percentile(d, lo_q)), float(np.percentile(d, hi_q))
            est = float(daily.get((m, b), 0.0))
            rate_ends = (rate, rate) if draws is None else (lo, hi)
            combos = [est * f * r / 100 for f in band for r in rate_ends]
            out.append({"market_id": m, "region": reg, "bundle": b, "event": ev, "rate": rate, "lo": lo, "hi": hi, "est_daily": est,
                        "change_day": est * rate / 100, "change_day_lo": min(combos), "change_day_hi": max(combos)})
    return pd.DataFrame(out)


def rain_level(cfg: dict, mmh: float) -> str:
    """
    1시간 최대 강수량을 강수 단계로 바꿈 (화면의 강수 격자를 없음·강수일·강수일 + 강한 비로 읽음)
    입력: cfg 설정(web.direct.rain_to_terms) / mmh 1시간 최대 강수량(mm/h)
    출력: 단계 이름 "none"·"rain"·"rain_with_strong"
    알고리즘
    1. rain_strong 문턱 이상이면 rain_with_strong, rain 문턱 이상이면 rain, 아니면 none
    """
    t = get(cfg, "web.direct.rain_to_terms")
    return "rain_with_strong" if mmh >= t["rain_strong"] else "rain" if mmh >= t["rain"] else "none"


def web_direct_refs(cfg: dict, dx: pd.DataFrame, cal: pd.DataFrame, Wx) -> dict:
    """
    직접 조정(탭 1·2)과 날짜로 보기(탭 4)의 기준값을 만듦 (settings.md web.direct)
    입력: cfg 설정(web.direct, model.gam.heat_effect_reference) / dx 일 설명 변수(day_x_table, 지역 × 날) / cal 달력(184일) / Wx 기상 표 묶음(Weather)
    출력: dict — grid(기온 격자 ℃, 추가 점 포함), curve_grid(곡선 격자 ℃, 탭 3·4), base_temp(지역 → 기준 기온 ℃), obs_max·obs_min(지역 → 2025년 관측 일최고기온의 최고·최저 ℃),
       rain_grid(1시간 최대 강수 격자 mm/h), rain_level(격자마다 강수 단계), rain_days_ge(지역 → 격자 값 이상인 날 수 목록)
    알고리즘
    1. 기준 기온 = heat_reference(프리셋 폭염 효과의 기준)이고 지역마다 한 값인지 확인함
    2. temp_grid(min~max, step, extra)와 curve_grid를 만듦
    3. 일최고기온의 지역별 최고·최저(곡선이 멈추는 끝값)를 냄
    4. 강수 격자를 단계로 바꾸고 지역마다 1시간 최대 강수량이 격자 값 이상인 날을 셈
    """
    d = get(cfg, "web.direct")
    assert d["base_temp"] == "model_heat_reference"
    t_ref = heat_reference(cfg, dx, cal)
    assert isinstance(t_ref, dict), "기준 기온이 날마다 달라지는 설정(normal_tmax_day)은 직접 조정에 쓰지 않는다"
    g = d["temp_grid"]
    grid = sorted({float(v) for v in np.arange(g["min"], g["max"] + g["step"] / 2, g["step"])} | {float(v) for v in g.get("extra", [])})
    cg = d["curve_grid"]
    curve_grid = [float(v) for v in np.arange(cg["min"], cg["max"] + cg["step"] / 2, cg["step"])]
    rg = [float(v) for v in d["rain_grid_mmh"]]
    day = Wx.grid("day")
    return {"grid": grid, "curve_grid": curve_grid, "base_temp": {k: float(v) for k, v in t_ref.items()},
            "obs_max": {k: float(v) for k, v in dx.groupby("region")["temp_main"].max().items()},
            "obs_min": {k: float(v) for k, v in dx.groupby("region")["temp_main"].min().items()},
            "rain_grid": rg, "rain_level": [rain_level(cfg, v) for v in rg],
            "rain_days_ge": {r: [int((q["rain_max1h_day"] >= v).sum()) for v in rg] for r, q in day.groupby("region")}}


def _dummy_log_ratio(cfg: dict, t: np.ndarray, t0: float, lev: str) -> np.ndarray:
    """
    더미 효과의 log 비율을 냄 (화면 확인용, 실제 결과 아님)
    입력: cfg 설정(web.dummy: temp_knee, temp_slope_pct_per_c, rain_pct, rain_strong_pct) / t 기온 배열(℃) / t0 기준 기온(℃) / lev 강수 단계
    출력: log 비율 배열 (t와 같은 모양)
    알고리즘
    1. temp_knee℃ 위 1℃마다 log(1 + slope%)만큼 오르는 꺾인 직선에서 기준 기온의 값을 뺌
    2. 강수 단계면 log(1 + rain_pct%)를, 강한 비 단계면 log(1 + rain_strong_pct%)도 더함
    """
    dm = get(cfg, "web.dummy")
    step = np.log1p(dm["temp_slope_pct_per_c"] / 100)
    lr = step * (np.maximum(0.0, t - dm["temp_knee"]) - max(0.0, t0 - dm["temp_knee"]))
    if lev in ("rain", "rain_with_strong"):
        lr = lr + np.log1p(dm["rain_pct"] / 100)
    if lev == "rain_with_strong":
        lr = lr + np.log1p(dm["rain_strong_pct"] / 100)
    return lr


def make_dummy_direct(cfg: dict, keys_ba: list, keys_grp: list, refs: dict) -> tuple[dict, dict]:
    """
    더미 직접 조정 효과를 만듦 (화면 확인용, 실제 결과 아님)
    입력: cfg 설정(web.dummy) / keys_ba (지역, 묶음, 연령대) 키 목록 / keys_grp (지역, 묶음) 키 목록 / refs 기준값(grid, base_temp)
    출력: (dict {(지역, 묶음, 연령대): {단계: 효과 % 배열}}, dict {(지역, 묶음): {단계: 효과 % 배열}}) — team_direct_tables와 같은 모양, 배열 (len(grid) + 1,)
    알고리즘
    1. 지역마다 기온 격자 + 기준 기온에서 _dummy_log_ratio를 (exp − 1) × 100으로 바꿈
    2. 같은 지역의 모든 키에 같은 값을 둠
    """
    def one(reg):
        """
        한 지역의 더미 효과를 강수 단계마다 냄
        입력: reg 지역
        출력: dict {단계: 효과 % 배열 (len(grid) + 1,)}
        알고리즘
        1. 기온 격자 + 기준 기온에서 _dummy_log_ratio를 계산해 (exp − 1) × 100으로 바꿈
        """
        t0 = refs["base_temp"][reg]
        t = np.r_[refs["grid"], t0]
        return {lev: (np.exp(_dummy_log_ratio(cfg, t, t0, lev)) - 1) * 100 for lev in RAIN_LEVELS}
    return {k: one(k[0]) for k in keys_ba}, {k: one(k[0]) for k in keys_grp}


def make_dummy_curves(cfg: dict, regions: list[str], groups: list[str], refs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    더미 곡선 표와 요약을 만듦 (화면 확인용, 실제 결과 아님)
    입력: cfg 설정(web.dummy) / regions 지역 목록 / groups 웹 업종 묶음 목록 / refs 기준값(curve_grid, base_temp)
    출력: (곡선 표 (지역 × 묶음 × 강수 단계 × 기온 행, team_curve_tables와 같은 열, lo·hi 빈 값, model_id = "dummy"),
       요약 표 (지역 × 묶음 행) — rain_pct·rain_strong_pct·rain_with_strong_pct(%), beta_rain·beta_rain_strong(log))
    알고리즘
    1. 지역 × 묶음 × 단계마다 곡선 격자 + 기준 기온의 비율 exp(_dummy_log_ratio)를 줄로 만듦
    2. 요약에 더미 강수 효과(%)와 log 계수를 적음
    """
    dm = get(cfg, "web.dummy")
    rows_, summ = [], []
    for reg in regions:
        t0 = refs["base_temp"][reg]
        temps = np.r_[refs["curve_grid"], t0]
        for grp in groups:
            for lev in RAIN_LEVELS:
                r = np.exp(_dummy_log_ratio(cfg, temps, t0, lev))
                rows_ += [{"region": reg, "group": grp, "temp": float(t), "is_base": i == len(temps) - 1, "rain_level": lev, "ratio": v,
                           "lo": np.nan, "hi": np.nan, "beyond_fit": False, "model_id": DUMMY_ID} for i, (t, v) in enumerate(zip(temps, r))]
            summ.append({"region": reg, "group": grp, "rain_pct": dm["rain_pct"], "rain_strong_pct": dm["rain_strong_pct"],
                         "rain_with_strong_pct": ((1 + dm["rain_pct"] / 100) * (1 + dm["rain_strong_pct"] / 100) - 1) * 100,
                         "beta_rain": np.log1p(dm["rain_pct"] / 100), "beta_rain_strong": np.log1p(dm["rain_strong_pct"] / 100)})
    return pd.DataFrame(rows_), pd.DataFrame(summ)


def read_response_cards(cfg: dict, groups: list[str]) -> list[dict]:
    """
    대응 카드 표를 읽음 (settings.md web.response_cards)
    입력: cfg 설정(web.response_cards) / groups 웹 업종 묶음 목록
    출력: 행마다 dict인 목록 — industry_group, title, text, status (모두 글자)
    알고리즘
    1. 저장소의 csv를 글자로 읽고 빈 값을 빈 글자로 채움
    2. 열이 네 개 그대로인지, 묶음이 겹치지 않고 모든 웹 업종 묶음이 한 줄씩 있는지 확인함
    """
    p = paths()["web_dir"].parent / get(cfg, "web.response_cards")
    c = pd.read_csv(p, dtype=str, encoding="utf-8-sig").fillna("")
    assert list(c.columns) == ["industry_group", "title", "text", "status"], f"대응 카드 열: {list(c.columns)}"
    assert c["industry_group"].is_unique and set(groups) <= set(c["industry_group"]), "대응 카드에 없는 업종 묶음이 있다"
    return c.to_dict("records")


def web_extra(cfg: dict, log=print, direct_tables: dict | None = None) -> dict:
    """
    웹페이지에 필요한 계산을 모두 함 (13 노트북, 앞 노트북 결과·전처리 결과·팀 공유 표를 읽음)
    입력: cfg 설정 / log 진행 출력 함수 / direct_tables 미리 계산한 표 {"direct_ba", "direct_grp", "curves", "curve_summary"} 중 준 것(주면 계산 대신 씀)
    출력: dict — cal, rows, bmap, dx, E(묶음 × 연령 효과 %), term_effects, rain_levels, dong_markets·dong_stores·dong_comp·dong_region·dong_flow_ratio·dong_age_weights·
       dong_vulnerability·dong_amounts(행정동 층), unit_bundle(정의 → 단위 × 묶음 × 시나리오 표), direct_refs, direct_ba, direct_grp, curves, curve_summary,
       direct_missing_cells, dummy_fields, event_days, band, seconds(걸린 초)
    알고리즘
    1. 달력·카드 행·묶음표·점포·기상 표·기준 기온을 준비함
    2. 08 노트북의 HGAM으로 12 노트북과 같은 묶음 × 연령 효과와 부트스트랩 추출값을 만듦 (12 노트북의 bundle_age_effects.csv와 같아야 함)
    3. 12 노트북의 점포당 매출 변동 폭과 시나리오별 이상기상일 수를 준비함
    4. 행정동 층: 구성(배분 규칙, 12·15 노트북과 같은 함수), 연령 가중, 취약도, 시나리오 금액을 만듦
    5. 상권 정의마다와 행정동의 단위 × 묶음 프리셋을 만듦
    6. 직접 조정 효과(탭 1·2): 기온 격자 × 강수 단계에서 HGAM 효과를 냄 (프리셋과 같은 기준 기온, 구간 없음, 실패하면 그 필드만 더미)
    7. 곡선 표(탭 3·4): 곡선 격자에서 지역 × 웹 업종 묶음 효과와 부트스트랩 95% 구간을 냄 (실패하면 더미), 추정 불가 칸을 적음
    """
    started = time.time()
    cal = calendar_build(cfg)
    rows = analysis_rows(cfg)
    bmap = pd.read_csv(rpath("market", "bundles.csv"), dtype={"industry_group": str, "bundle": str}).fillna({"bundle": ""})
    stores = processed("stores06")
    sb = market_store_bundles(cfg, stores)
    Wx = Weather(cfg, cal)
    dx = day_x_table(cfg, Wx, cal)
    t_ref = heat_reference(cfg, dx, cal)
    scen = get(cfg, "market_area.scenarios")
    ev_vul = get(cfg, "market_area.vulnerability")["events"]
    # 1) 팀 모형(HGAM)과 묶음 × 연령 효과 (12 노트북과 같은 계산)
    fitted = team_effect_model(cfg)
    term_effects = team_term_effects(cfg, fitted, t_ref)
    E = team_bundle_age_effects(cfg, rows, bmap, term_effects, scen)
    E_draws = team_bundle_age_effect_draws(rows, bmap, team_term_effect_draws(cfg, fitted, t_ref), scen)
    log(f"  팀 모형과 묶음 × 연령 효과: {len(E)}행, {time.time() - started:.0f}초")
    # 공통 재료: 금액 폭, 시나리오별 이상기상일 수
    consts = json.loads(rpath("market", "constants.json").read_text(encoding="utf-8"))
    band = tuple(consts["per_store_band"])
    ed = pd.concat([dx[evs].gt(0).all(axis=1).groupby(dx["region"]).sum().rename("n_event_days").reset_index().assign(event=name)
                    for name, evs in scen.items()], ignore_index=True)
    n_days = len(cal)
    # 2) 행정동 층 (12 노트북의 상권 추정과 같은 규칙. 지역 → 행정동 몫은 15 노트북과 같은 함수)
    mk_d, ms_d = dong_units(cfg, stores)
    comp_d, reg_d = dong_composition(cfg, rows, bmap, sb, ms_d, mk_d)
    fr_d = market_flow_ratio(cfg, mk_d, processed("flow_age"))
    W_d = market_age_weights(cfg, rows, bmap, comp_d, fr_d)
    V_d = market_rates(cfg, W_d, E, E_draws, ev_vul)
    RS_d = market_rates(cfg, W_d, E, E_draws, list(scen))
    A_d = market_amounts(cfg, comp_d, RS_d, band, n_days, ed)
    log(f"  행정동 층: 행정동 {len(mk_d)}개, {time.time() - started:.0f}초")
    # 3) 단위 × 묶음 프리셋 (상권 정의마다 12 노트북 결과의 구성·연령 가중 + 행정동)
    ub = {}
    for key, dfn in market_definitions(cfg).items():
        T = market_set_tables(cfg, key, dfn["main"])
        ub[key] = unit_bundle_rates(cfg, T["age_weights"], E, E_draws, list(scen), T["composition"], band, n_days)
    ub["dong"] = unit_bundle_rates(cfg, W_d, E, E_draws, list(scen), comp_d, band, n_days)
    log(f"  단위 × 묶음 프리셋: {sum(len(v) for v in ub.values())}행, {time.time() - started:.0f}초")
    refs = web_direct_refs(cfg, dx, cal, Wx)
    ext = direct_tables or {}
    dummy_fields = []
    keys_ba = sorted({(r, b, a) for r, b, a in E[["region", "bundle", "age"]].itertuples(index=False)})
    groups = sorted(set(bmap["bundle"]) - {""}) + [WEB_OTHER, WEB_ALL]
    regions = list(get(cfg, "weather.stations"))
    keys_grp = [(r, g) for r in regions for g in groups]
    # 4) 직접 조정 효과 (탭 1·2): 기온 격자 + 기준 기온 × 강수 단계
    if "direct_ba" in ext:
        DBA, DGR = ext["direct_ba"], ext["direct_grp"]
    else:
        try:
            DBA, DGR = team_direct_tables(cfg, rows, bmap, team_curve_log_ratios(fitted, refs["grid"], refs), keys_ba)
        except Exception as e:                                 # 더미 규칙: 값을 얻지 못한 필드만 더미
            log(f"  직접 조정 효과를 만들지 못해 더미로 채움: {type(e).__name__}: {e}")
            DBA, DGR = make_dummy_direct(cfg, keys_ba, keys_grp, refs)
            dummy_fields.append("direct")
    log(f"  직접 조정 효과: 묶음 × 연령 {len(DBA)}개, 지역 묶음 {len(DGR)}개, {time.time() - started:.0f}초")
    # 5) 곡선 표 (탭 3·4): 곡선 격자 + 기준 기온 × 강수 단계, 지역 × 웹 업종 묶음
    if "curves" in ext:
        CT, CS = ext["curves"], ext["curve_summary"]
    else:
        try:
            _, curve_by_group = team_direct_tables(cfg, rows, bmap, team_curve_log_ratios(fitted, refs["curve_grid"], refs), keys_ba)
            _, curve_draws_by_group = team_direct_tables(cfg, rows, bmap, team_curve_log_ratios(fitted, refs["curve_grid"], refs, all_draws=True), keys_ba)
            CT, CS = team_curve_tables(cfg, curve_by_group, refs, n_days, curve_draws_by_group)
        except Exception as e:
            log(f"  곡선 표를 만들지 못해 더미로 채움: {type(e).__name__}: {e}")
            CT, CS = make_dummy_curves(cfg, regions, groups, refs)
            dummy_fields.append("curves")
    missing_cells = sorted(set(f"{r}|{g}" for r in regions for g in groups) - set(CS["region"] + "|" + CS["group"]))
    log(f"  곡선 표: {len(CT)}행, 칸 {len(CS)}개, 추정 불가 칸 {len(missing_cells)}개, {time.time() - started:.0f}초")
    return {"cal": cal, "rows": rows, "bmap": bmap, "dx": dx, "E": E, "term_effects": term_effects, "rain_levels": team_rain_levels(fitted),
            "dong_markets": mk_d, "dong_stores": ms_d,
            "dong_comp": comp_d, "dong_region": reg_d, "dong_flow_ratio": fr_d, "dong_age_weights": W_d, "dong_vulnerability": V_d,
            "dong_amounts": A_d, "unit_bundle": ub, "direct_refs": refs, "direct_ba": DBA, "direct_grp": DGR, "curves": CT, "curve_summary": CS,
            "direct_missing_cells": missing_cells, "dummy_fields": dummy_fields, "event_days": ed, "band": band, "seconds": time.time() - started}


# ==============================================================================================================
# 15. 경기 자료 (공식 데이터셋 12·13)
#   settings.md gyeonggi 절과 메인 이상기상 기준(weather.episode.events)을 쓴다. 전처리 결과는 preprocess.py 단계 8·9가 만든다
#   gg_weather   날마다 날씨와 이상기상 (전체 기간)       gg_calendar  주 분석 기간 736일의 달력
#   gg_design    달력 더미 (연도 더미 포함)                gg_card      경기 카드 표 읽기 (날짜 형식 맞춤)
#   gg_panel     (시, 업종[, 시간대·연령대]) × 날 분석 칸 (빈 날 0원, 빈 날이 많은 칸 제외, y = log 매출)
# ==============================================================================================================
GG_DAY_TERMS = ["warning_rain", "rain_next", "is_offday", "weak_rain", "heat_offday"]    # 이상기상 밖의 날 단위 항 (0/1)
GG_EXTRA = ["rain_prev", "heat_spell_n", "heat_spell_2plus", "tropical_night", "sunshine_day"]   # 경기 검정 K8~K12에 쓰는 날 단위 항 (04 노트북 3절)


def gg_weather(cfg: dict) -> pd.DataFrame:
    """
    경기 8개 시의 날마다 날씨와 이상기상을 만듦 (2022년 1월~2026년 3월 전체 기간)
    입력: cfg 설정(gyeonggi, weather.episode.events, weather.derived, calendar)
    출력: 표 (시 × 날 행) — 전처리 gg_weather_daily 열 + temp_main(℃), 이상기상 참·거짓, any_ev, rain_next, is_holiday, is_offday(토·일·공휴일),
       weak_rain, heat_offday, rain_prev, heat_pos, heat_spell_n, heat_spell_2plus, tmin_night_18_09(℃), tropical_night
    알고리즘
    1. 전처리 gg_weather_daily를 읽고 주 기온 temp_main을 붙임
    2. model_events마다 메인 기준으로 판정함 (min_run_days는 1이어야 함), 추석 3일의 강수 이벤트는 끔 (메인과 같음)
    3. any_ev, 다음 날 강수일, 공휴일, 쉬는 날, 약한 비(weak_rain_mm), 쉬는 날 폭염일을 붙임
    4. 경기 검정용 항: 전날 강수일, 폭염 기간 순번(event_runs)과 min(순번, spell_day_cap) − 1, 2번째 날 이후
    5. 전처리 gg_weather_hourly로 열대야 창(전날 start시~23시 + 당일 0시~end시) 최저기온을 내고(시각이 night_min_hours보다 적으면 빈 값) 열대야를 판정함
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
    wd["rain_next"] = wd.groupby("region")["rain"].shift(-1, fill_value=False).astype(bool)
    wd["is_holiday"] = wd["date"].isin(pd.to_datetime(list(G["calendar"]["holidays"])))
    assert get(cfg, "calendar.offday") == "weekend_or_holiday"
    wd["is_offday"] = wd["date"].dt.dayofweek.ge(5) | wd["is_holiday"]
    lo, hi = get(cfg, "weather.derived.weak_rain_mm")
    wd["weak_rain"] = wd["rain_sum_day"].ge(lo) & wd["rain_sum_day"].lt(hi)
    wd["heat_offday"] = wd["heat"] & wd["is_offday"]
    # 대회 가설을 경기에서 검정할 때 쓰는 항 (04 노트북 3절). 정의는 메인 day_indicators·hourly_features와 같다
    wd["rain_prev"] = wd.groupby("region")["rain"].shift(1, fill_value=False).astype(bool)     # 전날 강수일 (H4)
    wd["day_idx"] = (wd["date"] - wd["date"].min()).dt.days                                  # 전체 기간 날 번호 (폭염 기간 순번을 셀 때만 씀)
    wd["heat_pos"] = event_runs(wd, "heat")[1]                                               # 폭염 기간의 몇 번째 날 (H3)
    wd["heat_spell_n"] = np.where(wd["heat"], np.minimum(wd["heat_pos"], get(cfg, "weather.derived.spell_day_cap")) - 1, 0).astype(float)
    wd["heat_spell_2plus"] = wd["heat"] & wd["heat_pos"].ge(2)
    wd = wd.drop(columns="day_idx")
    # 열대야 (N14): 전날 start시~23시 + 당일 0시~end시의 최저기온. 기온이 있는 시각이 night_min_hours보다 적으면 빈 값
    h = processed("gg_weather_hourly")[["region", "time", "temp"]].copy()
    h["time"] = pd.to_datetime(h["time"])
    start, end = get(cfg, "weather.derived.night_window_hours")
    hh = h["time"].dt.hour
    n = h.assign(night_date=np.where(hh >= start, h["time"].dt.normalize() + pd.Timedelta(days=1),
                                     np.where(hh <= end, h["time"].dt.normalize(), pd.NaT)))
    n = n[n["night_date"].notna()].astype({"night_date": "datetime64[ns]"})
    nt = n.groupby(["region", "night_date"])["temp"].agg(tmin_night_18_09="min", night_hours="count").reset_index()
    nt.loc[nt["night_hours"] < get(cfg, "weather.derived.night_min_hours"), "tmin_night_18_09"] = np.nan
    wd = wd.merge(nt.rename(columns={"night_date": "date"})[["region", "date", "tmin_night_18_09"]], on=["region", "date"], how="left")
    tn = get(cfg, "weather.episode.events.tropical_night")
    wd["tropical_night"] = _cmp(wd[tn["variable"]], tn["op"], tn["value"])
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


def gg_design(cfg: dict, cal: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    경기 달력 더미를 만듦 (메인 cal_design과 같은 항 + 연도 더미)
    입력: cfg 설정 / cal 경기 달력(gg_calendar, 736일)
    출력: (cal_X 달력 더미 (736행, 요일·월·공휴일·추석·월말, 0/1 실수), cal_XY cal_X + 연도 더미(첫 해 기준))
    알고리즘
    1. cal_design으로 달력 더미를 만듦
    2. 연도 더미를 붙인 표를 하나 더 만듦
    """
    cal_X = cal_design(cfg, cal)
    cal_XY = pd.concat([cal_X, pd.get_dummies(cal.set_index("day_idx")["year"], prefix="year", drop_first=True).astype(float)], axis=1)
    return cal_X, cal_XY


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


def gg_panel(cfg: dict, src: pd.DataFrame, keys: list[str], cal: pd.DataFrame, wm: pd.DataFrame,
             cnt: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    경기 주 분석 기간의 (시, 업종[, 시간대·연령대]) × 날 표와 뺀 칸 표를 만듦
    입력: cfg 설정(gyeonggi.cities.main, card.age.sparse_zero_day_share) / src 경기 카드 표(gg_card, 시 × 업종[× ...] × 날, amt 원·cnt 건) /
       keys 칸 키(card_tpbuz_cd 등) / cal 경기 달력(736일) / wm 주 분석 기간의 gg_weather 행(시 × 날) / cnt 건수도 더할지
    출력: (긴 표 (칸 × 날 행) — region(시), industry, keys 나머지, date, amount(원), [cnt(건)], industry_group, y(log 원, 0원이면 빈 값), day_idx, week, year,
       이상기상·GG_DAY_TERMS·GG_EXTRA(0/1 실수, sunshine_day는 시간), temp_main(℃), rain_sum_day(mm), cell(시|업종),
       뺀 칸 표 (칸마다 한 행) — city, keys, zero_share)
    알고리즘
    1. 주 분석 시·분석 업종·기간 행만 남기고 칸 × 날로 합함
    2. 한 번이라도 나온 칸 × 모든 날로 펴고 행이 없는 날은 0원으로 채움 (경기 자료는 적은 건수를 가리지 않음)
    3. 매출 0인 날 비중이 sparse_zero_day_share를 넘는 칸을 뺌 (메인과 같은 기준, cnt가 있어도 기준은 금액)
    4. 열 이름을 바꾸고 업종 이름(industry_group), y = log(매출), 달력과 날씨를 붙임
    5. 0/1 항을 실수로 바꾸고 칸 이름을 만듦
    """
    G = get(cfg, "gyeonggi")
    E = list(model_events(cfg))
    nm1 = processed("gg_industries").set_index("card_tpbuz_cd")["card_tpbuz_nm_1"]
    wcols = ["region", "date", "temp_main", "rain_sum_day"] + GG_DAY_TERMS + GG_EXTRA + E
    vals = ["amt", "cnt"] if cnt else ["amt"]
    s = src[src["city"].isin(G["cities"]["main"]) & ~src["card_tpbuz_cd"].isin(gg_excluded(cfg)) & src["date"].isin(cal["date"])]
    s = s.groupby(["city"] + keys + ["date"], as_index=False)[vals].sum()
    full = s[["city"] + keys].drop_duplicates().merge(cal[["date"]], how="cross")
    p = full.merge(s, on=["city"] + keys + ["date"], how="left").fillna({v: 0 for v in vals})
    zs = p.groupby(["city"] + keys)["amt"].apply(lambda a: float((a <= 0).mean())).rename("zero_share").reset_index()
    cut = get(cfg, "card.age.sparse_zero_day_share")
    drop = zs[zs["zero_share"] > cut]
    p = p.merge(zs, on=["city"] + keys)
    p = p[p["zero_share"] <= cut].drop(columns="zero_share")
    p = p.rename(columns={"city": "region", "card_tpbuz_cd": "industry", "amt": "amount"})
    p["industry_group"] = p["industry"].map(nm1)
    p["y"] = np.log(p["amount"].where(p["amount"] > 0))
    p = p.merge(cal[["date", "day_idx", "week", "year"]], on="date").merge(wm[wcols], on=["region", "date"], how="left")
    for e in E + GG_DAY_TERMS + GG_EXTRA:
        p[e] = p[e].astype(float)
    p["cell"] = p["region"] + "|" + p["industry"]
    return p.reset_index(drop=True), drop


# 경기 검정 (8-2절과 같은 방식. settings.md hypotheses.continuous). (경기 검정, 대회 가설) 순서쌍
#   K1~K12는 결과를 보기 전에 적은 번호, "사후"는 그 뒤에 더한 것이다. 확인됨·확인 안 됨 판정은 하지 않는다.
#   대회 가설이 hypotheses.continuous.skipped에 든 경기 검정(K2·K7·K8·K10, 사후 H7·N4)은 0/1 항 그대로 돌린다 (gg_event_term_all)
GG_CONTINUOUS_TESTS = [("K1", MAIN_RAIN), ("사후", MAIN_TEMP), ("K3", "N7"), ("K4", "H2-R"), ("K5", "H2-H"), ("K6", "N1"), ("K9", "H4"),
                       ("K11", "N3a"), ("K12", "N9"), ("사후", "H1a"), ("사후", "H1b"), ("사후", "N10")]
GG_CONTINUOUS_WEEK_CHECK = {MAIN_TEMP, "H2-H", "N1"}      # 기온 계수 검정: 달력의 월을 주로 바꿔도 같은 방향인지
GG_EVENT_TERM_TESTS = [("K2", "N5"), ("K7", "N8"), ("K8", "H3"), ("K10", "N14"), ("사후", "H7"), ("사후", "N4")]
GG_EVENT_TERM_KR = {"N5": "폭염일: 07~10시 − 13~16시", "N4": "구간 강수: 19~23시 − 13~16시"}   # 경기의 시간대는 대회와 다르다 (gyeonggi.slots, slots_n4)


def gg_continuous_days(cfg: dict, weather_all_days: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """
    경기 주 분석 기간의 연속값 날씨 열을 만듦
    입력: cfg 설정 / weather_all_days gg_weather의 전체 기간 표(시 × 날) / cal 경기 달력(736일)
    출력: 표 (시 × 주 분석 기간 날 행) — region, date, temp_c(℃), rain_log(log(1 + mm)), rain_log_prev, rain_log_next, every_day
    알고리즘
    1. 전체 기간으로 add_continuous_weather를 돌림 (그래서 7월 1일의 전날 6월 30일 값도 실제 값)
    2. 주 분석 기간 날만 남김
    """
    days = add_continuous_weather(cfg, weather_all_days, "date")
    return days.loc[days["date"].isin(cal["date"]), ["region", "date"] + CONTINUOUS_DAY_COLUMNS].reset_index(drop=True)


def gg_continuous_all(cfg: dict, industry_cells: pd.DataFrame, age_cells: pd.DataFrame, cal_X: pd.DataFrame, cal_Xw: pd.DataFrame,
                      log=print) -> tuple[pd.DataFrame, dict]:
    """
    경기 검정을 날씨 연속값으로 모두 돌림 (GG_CONTINUOUS_TESTS 순서, 판정 없음)
    입력: cfg 설정(gyeonggi, hypotheses.continuous.skipped) / industry_cells 시 × 업종 × 연도 칸의 긴 표(칸 × 날 행, 건수 포함, gg_continuous_days 열 붙음) /
       age_cells 시 × 업종 × 연령대 × 연도 칸의 긴 표(age_order 포함) / cal_X 달력 더미(업종마다 흡수) / cal_Xw 주 고정효과 달력 더미 / log 진행 출력 함수
    출력: (결과 표 (경기 검정마다 한 행) — 검정 결과 열 + 경기 검정, test, region("경기 8개 시"), term, how, read, sign, kind,
       extras dict {(대회 가설, "경기 8개 시"): 계수 Series 또는 업종별 계수 표})
    알고리즘
    1. 연속값 경기 검정에 skipped 가설이 없는지 확인함
    2. 검정마다 난수 이름 "경기|연속|경기 검정|대회 가설"로 rng를 만들고, 기온 항 검정이면 주 고정효과 달력도 씀
    3. 대회 가설에 맞춰 coef_test 또는 het_test를 돌림 (강수·기온 주효과, H1a·H1b·H4 이질성, H2-R·H2-H 연령순번, N1 쉬는 날, N7 다음 날 강수,
       N3a 건수 − 건당 금액, N9 여가형 업종 일조, N10 호우특보 자료가 있는 날까지)
    4. 검정 정보를 붙이고 걸린 시간과 p를 log로 적음 (칸 × 연도 기본값과 업종마다 달력은 표와 cal_X에 들어 있음)
    """
    G = get(cfg, "gyeonggi")
    skipped = set(get(cfg, "hypotheses.continuous.skipped"))
    assert not skipped & {contest_id for _, contest_id in GG_CONTINUOUS_TESTS}
    weather = [TEMP_C, RAIN_LOG]
    by_industry = ["industry"]
    results, extras = [], {}
    for gg_id, contest_id in GG_CONTINUOUS_TESTS:
        started = time.time()
        how, term, read = CONTINUOUS_TESTS[contest_id]
        rng = rng_for(cfg, f"경기|연속|{gg_id}|{contest_id}")
        week_calendar = cal_Xw if contest_id in GG_CONTINUOUS_WEEK_CHECK else None

        def coefficient(table, columns, combination, outcome="y", groups=by_industry):
            """
            이 경기 검정의 공통 설정으로 coef_test를 부름
            입력: table 긴 표(칸 × 날 행) / columns 모형의 열 / combination 검정할 결합 {열: 가중치} / outcome 결과 열(log 매출 등) / groups 흡수 묶음 열
            출력: (결과 dict, 계수 Series) — coef_test 결과
            알고리즘
            1. combination에 없는 열을 뺀 모형의 열로 두고, every_day를 작동하는 날로 coef_test를 부름 (교차검증 없음)
            """
            without = [column for column in columns if column not in combination]
            return coef_test(cfg, table, outcome, columns, combination, without, EVERY_DAY, groups, cal_X, rng, week_calendar, cv=False)

        if contest_id == MAIN_RAIN:
            result, extra = coefficient(industry_cells, weather, {RAIN_LOG: 1})
        elif contest_id == MAIN_TEMP:
            result, extra = coefficient(industry_cells, weather, {TEMP_C: 1})
        elif contest_id in HET_TESTS:
            varying, base = {"H1a": (TEMP_C, weather), "H1b": (RAIN_LOG, weather), "H4": (RAIN_LOG_PREV, weather + [RAIN_LOG_PREV])}[contest_id]
            result, extra = het_test(cfg, industry_cells, "y", base, varying, EVERY_DAY, by_industry, cal_X, rng, cv=False)
        elif contest_id in ("H2-R", "H2-H"):
            varying = RAIN_LOG if contest_id == "H2-R" else TEMP_C
            result, extra = coefficient(age_cells.assign(x=age_cells[varying] * age_cells["age_order"]), weather + ["x"], {"x": 1})
        elif contest_id == "N1":
            result, extra = coefficient(industry_cells.assign(x=industry_cells[TEMP_C] * industry_cells["is_offday"]), weather + ["x"], {"x": 1})
        elif contest_id == "N7":
            result, extra = coefficient(industry_cells, weather + [RAIN_LOG_NEXT], {RAIN_LOG_NEXT: 1})
        elif contest_id == "N3a":
            stacked, weather_by_kind = count_and_ticket_table(industry_cells, weather)
            result, extra = coefficient(stacked, weather_by_kind, {f"{RAIN_LOG}__cnt": 1, f"{RAIN_LOG}__ticket": -1}, outcome="yk",
                                        groups=["industry", "kind"])
        elif contest_id == "N9":
            leisure = industry_cells[industry_cells["industry"].isin(G["subsets"]["N9"]["industries"])]
            result, extra = coefficient(leisure, weather + ["sunshine_day"], {"sunshine_day": 1})
        elif contest_id == "N10":                                    # 호우특보 자료가 있는 날까지
            with_warning = industry_cells[industry_cells["date"] <= pd.Timestamp(G["warnings_until"])]
            result, extra = coefficient(with_warning, weather + ["warning_rain"], {"warning_rain": 1})
        else:
            raise KeyError(contest_id)
        result.update({"경기 검정": gg_id}, test=contest_id, region="경기 8개 시", term=term, how=how, read=read,
                      sign=CONTINUOUS_DIR[contest_id], kind=("이질성" if contest_id in HET_TESTS else "계수"))
        results.append(result)
        extras[(contest_id, "경기 8개 시")] = extra
        log(f"{gg_id} {contest_id}: p={result['p']:.4f} ({time.time() - started:.0f}초)")
    return pd.DataFrame(results), extras


def gg_event_term_all(cfg: dict, industry_cells: pd.DataFrame, morning_afternoon_cells: pd.DataFrame, afternoon_evening_cells: pd.DataFrame,
                      cal_X: pd.DataFrame, log=print) -> tuple[pd.DataFrame, dict]:
    """
    날씨 연속값으로 옮길 수 없는 경기 검정을 0/1 항 그대로 모두 돌림 (GG_EVENT_TERM_TESTS 순서, 판정 없음)
    입력: cfg 설정(gyeonggi.slots_n4) / industry_cells 시 × 업종 × 연도 칸의 긴 표 / morning_afternoon_cells 시 × 업종 × 시간대(아침·오후) × 연도 칸(heat__am, heat__pm 열) /
       afternoon_evening_cells 시 × 업종 × 구간(오후·저녁) × 연도 칸(rain_slot, 구간마다 rain__이름 열) / cal_X 달력 더미 / log 진행 출력 함수
    출력: (결과 표 (경기 검정마다 한 행, gg_continuous_all과 같은 열), extras dict {(대회 가설, "경기 8개 시"): 계수 Series})
    알고리즘
    1. 통제 항(이상기상 0/1)과 거기서 폭염·강수·고습도를 하나씩 뺀 목록, N4 구간 열 이름을 만듦
    2. 대회 가설마다 (자료, 모형의 열, 검정할 결합, 뺀 모형의 열, 작동하는 날, 난수 이름)을 정함
       (N5 아침 − 오후 폭염, N8 약한 비, H3 폭염 순번, N14 열대야, H7 고습도, N4 저녁 − 오후 강수)
    3. 검정마다 coef_test를 돌리고 가설 항 이름(경기 시간대 이름 우선), 넣은 방법(0/1 그대로), 방향 등을 붙임
    4. 걸린 시간과 p를 log로 적음
    """
    events = list(model_events(cfg))
    without_heat = [event for event in events if event != "heat"]
    without_rain = [event for event in events if event != "rain"]
    without_humid = [event for event in events if event != "humid"]
    rain_by_slot = [f"rain__{slot_name}" for slot_name in get(cfg, "gyeonggi")["slots_n4"]]
    # 대회 가설 → (자료, 모형의 열, 검정할 선형 결합, 가설 항을 뺀 모형의 열, 작동하는 날, 난수 이름)
    specs = {
        "N5": (morning_afternoon_cells, without_heat + ["heat__am", "heat__pm"], {"heat__am": 1, "heat__pm": -1}, without_heat + ["heat"], "heat", "경기|K2"),
        "N8": (industry_cells, events + ["weak_rain"], {"weak_rain": 1}, events, "weak_rain", "경기|K7"),
        "H3": (industry_cells, events + ["heat_spell_n"], {"heat_spell_n": 1}, events, "heat_spell_2plus", "경기|K8|H3"),
        "N14": (industry_cells, events + ["tropical_night"], {"tropical_night": 1}, events, "tropical_night", "경기|K10|N14"),
        "H7": (industry_cells, events, {"humid": 1}, without_humid, "humid", "경기|사후|H7"),
        "N4": (afternoon_evening_cells, without_rain + rain_by_slot, {"rain__eve": 1, "rain__pm": -1}, without_rain + ["rain_slot"], "rain_slot", "경기|사후|N4"),
    }
    results, extras = [], {}
    for gg_id, contest_id in GG_EVENT_TERM_TESTS:
        started = time.time()
        table, columns, combination, without, active, rng_name = specs[contest_id]
        result, extra = coef_test(cfg, table, "y", columns, combination, without, active, ["industry"], cal_X, rng_for(cfg, rng_name), cv=False)
        result.update({"경기 검정": gg_id}, test=contest_id, region="경기 8개 시", term=GG_EVENT_TERM_KR.get(contest_id, HYP_TERM_KR[contest_id]),
                      how=HOW_AS_DEFINED, read="unit", sign=HYP_DIR[contest_id], kind="계수")
        results.append(result)
        extras[(contest_id, "경기 8개 시")] = extra
        log(f"{gg_id} {contest_id}: p={result['p']:.4f} ({time.time() - started:.0f}초)")
    return pd.DataFrame(results), extras


def gg_test_list(cfg: dict) -> pd.DataFrame:
    """
    경기 자료의 검정 목록 표를 만듦 (04·06 노트북)
    입력: cfg 설정(hypotheses.continuous.read_at)
    출력: 표 (경기 검정마다 한 행, 연속값 검정 다음에 0/1 검정) — 경기 검정(K1~K12 = 결과를 보기 전에 적은 번호, 사후 = 그 뒤에 더한 것), 대회 가설, 가설 항,
       넣은 방법, 읽는 기준, 방향, 종류, 검정하는 문장, 처음 적은 문장에서 달라지는 점
    알고리즘
    1. GG_CONTINUOUS_TESTS마다 대회 가설의 연속값 정보와 문장을 적음
    2. GG_EVENT_TERM_TESTS마다 0/1 그대로의 정보를 적음 (가설 항은 경기 시간대 이름 우선)
    """
    read_steps = continuous_read_steps(cfg)
    direction_mark = {1: "+", -1: "−", 0: "없음"}
    rows = []
    for gg_id, contest_id in GG_CONTINUOUS_TESTS:
        how, term, read = CONTINUOUS_TESTS[contest_id]
        rows.append({"경기 검정": gg_id, "대회 가설": contest_id, "가설 항": term, "넣은 방법": how, "읽는 기준": read_steps[read][1],
                     "방향": direction_mark[CONTINUOUS_DIR[contest_id]], "종류": "이질성" if contest_id in HET_TESTS else "계수",
                     "검정하는 문장": TESTED_SENTENCE_KR[contest_id], "처음 적은 문장에서 달라지는 점": MEANING_NOTE_KR[read]})
    for gg_id, contest_id in GG_EVENT_TERM_TESTS:
        rows.append({"경기 검정": gg_id, "대회 가설": contest_id, "가설 항": GG_EVENT_TERM_KR.get(contest_id, HYP_TERM_KR[contest_id]),
                     "넣은 방법": HOW_AS_DEFINED, "읽는 기준": read_steps["unit"][1], "방향": direction_mark[HYP_DIR[contest_id]], "종류": "계수",
                     "검정하는 문장": SAME_AS_WRITTEN, "처음 적은 문장에서 달라지는 점": MEANING_NOTE_KR["unit"]})
    return pd.DataFrame(rows)
