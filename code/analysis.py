"""분석 함수: 분석 노트북(notebooks/01~14, 5단계 판)이 부르는 계산을 모두 모았습니다.

노트북은 이 파일의 함수를 불러 계산하고, 결과를 표와 그림으로 보여 줍니다. 목차 (절 번호)
   1 달력                          2 날씨 표와 이상기상 판정          3 카드 매출 배열과 빈 날 처리
   4 여러 검정의 p값 보정(BH)       5 그림 도구                        6 가설 항이 작동하는 날
   7 분석 칸, 흡수 회귀, 부트스트랩, 교차검증                          8 가설 검정 39개
   9 칸별 효과표 (주 모형 M3)       10 예측 성능 비교 (M0~M3)          11 매출 급감일 분류 (M4)
  12 민감도 분석                    13 상권 추정                       14 상권 정의 목록과 웹페이지 내보내기
  15 경기 자료 (달력, 날씨와 이상기상, 분석 칸)

용어
- 칸: 분석 단위가 되는 조합입니다 (예: 지역 × 업종, 지역 × 업종 × 연령대). 칸마다 184일(2025-07-01~12-31)의 매출이 있습니다.
- 이상기상: 폭염일, 강수일, 강한 비, 고습도일, 한파일. 정의는 settings.md의 weather.episode.events에 있습니다.
- 평상시 날: 이상기상도 공휴일도 아닌 날
- 모형: M0 같은 요일 평균 / M1 달력 / M2 달력 + 이상기상 0·1 / M3 달력 + 기온 곡선(GAM) + 강수일 등 (주 모형) / M4 급감일 분류(로지스틱)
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
    """날짜별 달력: date, day_idx(0부터), dow(0 = 월요일), month, is_holiday, is_chuseok_break, chuseok_day(추석 당일 전후 번호),
    is_month_end, is_weekend, is_offday(주말 또는 공휴일), week(월요일에 시작하는 주 번호, 0부터)."""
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
    """Stull 습구온도 (℃). ta: 기온 ℃, rh: 상대습도 %, arctan은 라디안."""
    ta = np.asarray(ta, float)
    rh = np.asarray(rh, float)
    return (ta * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(ta + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def apparent_temp_kma_summer(ta, rh):
    """기상청 여름철 체감온도 (2022-06-02부터 쓰인 식)."""
    tw = wet_bulb_stull(ta, rh)
    ta = np.asarray(ta, float)
    return -0.2442 + 0.55399 * tw + 0.45535 * ta - 0.0022 * tw ** 2 + 0.00278 * tw * ta + 3.0


# ----------------------------------------------------------------------------- 시간자료
def _hour_grid(cfg) -> pd.DatetimeIndex:
    start = pd.Timestamp(get(cfg, "period.start"))
    end = pd.Timestamp(get(cfg, "period.end")) + pd.Timedelta(hours=23)
    return pd.date_range(start, end, freq="h")


def hourly(cfg: dict) -> pd.DataFrame:
    """region, datetime, temp, rain, hum, filled_from (보완한 시각 표시),
    has_row (그 시각의 자료 행이 있는지. 값이 비어 있어도 행이 있으면 True. weather.missing.no_row_bucket 판단용)."""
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
    """6시간 구간 집계: region, day_idx, slot_idx, tmax_slot, tmin_slot, rain_sum_slot, hum_mean_slot,
    apparent_temp_max_slot, hours_ge33, wx_row (구간 안에 자료 행이 하나라도 있는지)."""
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
    """일자료 기반 일 변수: region, day_idx, tmax_day, tmin_day, rain_day, tmax_anom_day(있으면).
    관측소가 통합자료 일자료에 없으면 시간자료에서 최고·최저·합계로 만든다."""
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
    """시간자료로 만드는 일 변수: tmax_day_hourly, apparent_temp_max_day, hours_ge33_day.
    cfg를 주면: rain_sum_day(0~23시 시간 강수의 합, 시각이 모두 비면 빈 값), rain_max1h_day(시간 강수의 최댓값),
    hum_mean_day(시간 상대습도의 평균), tmin_night_18_09(열대야 창의 최저기온, 창이 끝나는 날에 붙임)."""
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
    """일조시간(시간): region, day_idx, sunshine_day. 관측소는 weather.derived.sunshine_station (ASOS. AWS에는 일조가 없음)."""
    wd = processed("wx_daily")
    out = []
    for region, stn in get(cfg, "weather.derived.sunshine_station").items():
        d = wd[wd["stn_id"].eq(stn)].set_index("date")["sunshine"].reindex(cal["date"])
        out.append(pd.DataFrame({"region": region, "day_idx": cal["day_idx"].values, "sunshine_day": d.values}))
    return pd.concat(out, ignore_index=True)


def _min_run(day_idx: np.ndarray, on: np.ndarray, k: int) -> np.ndarray:
    """on(참/거짓, day_idx 순서)에서 참이 k일 이상 이어진 날만 참으로 남긴다. 날짜가 비면(day_idx가 이어지지 않으면) 끊긴 것으로 본다."""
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
    r = {"<=": x <= v, ">=": x >= v, "<": x < v, ">": x > v}[op]
    return r.fillna(False).astype(bool)


class Weather:
    """설정 하나에 대한 기상 표 묶음."""

    def __init__(self, cfg: dict, cal: pd.DataFrame):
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
        """unit 단위의 모든 기상 변수 (slot 단위면 일 변수를 구간에 복제).
        temp_main: 기온 곡선(GAM)에 쓰는 주 기온 = weather.continuous.temperature_main이 가리키는 열."""
        g = self._grid(unit)
        g["temp_main"] = g[get(self.cfg, "weather.continuous.temperature_main")]
        return g

    def _grid(self, unit: str) -> pd.DataFrame:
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
        """이벤트 판정 (True/False).
        - events를 주지 않으면 settings의 모든 이상기상을 판정한다.
        - min_run_days가 2 이상이면, 조건을 만족한 날이 그만큼 이어질 때만 참 (일 단위에서만 구현).
        - 추석 3일(calendar.chuseok_core)에는 강수 이벤트(rain, rain_strong)를 끈다.
        - any_ev: 평상시가 아닌 구간 = model_events(role이 main·secondary·control) 중 하나라도 참. 가설 전용 이벤트(열대야)는 넣지 않는다.
        일 단위에서 구간 변수 조건은 '하루 중 한 구간이라도 만족'이다 (위 grid의 일 집계)."""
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
        # 모든 이벤트를 판정했으면 평상시 판단은 model_events로, 이벤트를 골라 넘겼으면(v0 방식) 넘긴 이벤트로 한다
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
    """조합 키별 배열 A[조합, 날, 구간] (일 단위면 구간 축 길이 1). 반환: (combos DataFrame, A)."""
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
    """Benjamini–Hochberg q값. NaN은 제외하고 NaN으로 둔다 (R p.adjust와 같은 처리)."""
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
    """한글 그림 글꼴(윈도우 Malgun Gothic, 맥 AppleGothic)과 음수 부호 표시."""
    mpl.rcParams["font.family"] = FONT
    mpl.rcParams["axes.unicode_minus"] = False


def legend_items(items: list[tuple[str, str, str]], alpha: float = 1.0) -> list:
    """범례에 넣을 표시를 만든다. items = [(이름, 색, 모양)], 모양은 "점"(산점도의 점), "선", "띠"(색을 칠한 구간이나 막대).
    그림에 이미 그린 색의 뜻을 제목 대신 범례로 보일 때 쓴다: ax.legend(handles=legend_items([...]))."""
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
    """이미 그린 기준선의 이름을 선 옆에 적는다. axis = "y"면 가로선(오른쪽 끝, 선 위), "x"면 세로선(위쪽 끝, 선 오른쪽)."""
    if axis == "y":
        ax.annotate(text, xy=(1, value), xycoords=("axes fraction", "data"), xytext=(-4, 3), textcoords="offset points",
                    ha="right", va="bottom", fontsize=fontsize, color="0.25")
    else:
        ax.annotate(text, xy=(value, 1), xycoords=("data", "axes fraction"), xytext=(4, -4), textcoords="offset points",
                    ha="left", va="top", fontsize=fontsize, color="0.25")


def scale_bar(ax, frac: float = 0.2):
    """좌표 단위가 m인 지도의 왼쪽 아래에 축척 막대를 그린다. 길이는 가로 폭의 frac 이하에서 가장 큰 1·2·5 × 10^k m.
    축 범위를 정한 뒤에 부른다 (막대를 그려도 범위는 그대로 둔다)."""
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
    """이상기상 달력: 지역마다 한 줄씩, 이벤트별로 해당 날에 색 막대. fd = day_indicators (date, region, 이벤트 열)."""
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
#   날씨·달력·기상특보 자료만 쓴다 (매출은 보지 않는다). preregistration.md 4.1절 "판단 불가" 판정에 쓴다.
# ==============================================================================================================
def event_runs(fd: pd.DataFrame, event: str, cal: pd.DataFrame | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """이벤트가 이어진 기간. fd = Weather.flags("day").
    반환: (기간 표: region, run, start_idx, end_idx, length[, start, end], 날마다 기간 안 순번 pos(1부터, 이벤트가 아니면 0, fd 행 순서))"""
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


# 사전 등록 4.2절 검정 39개의 작동하는 날 규칙: (검정 ID, 지역 범위, 규칙). 지역 범위: 각 = 지역마다 한 검정 / 합 = 두 지역을 합친 한 검정 / 춘천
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
    """가설 항이 작동하는 날 표시(일 단위): 이상기상 판정 + 쉬는 날, 폭염 기간 순번, 전날·다음 날 강수일, 약한 비, 일조, 호우특보."""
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
    """사전 등록 검정 39개의 작동하는 날 수와 판정 (hypotheses.min_active_days 미만이면 '판단 불가').
    fd = day_indicators, fs = 6시간 구간 민감도 설정(time_unit_slot6h)의 Weather.flags("slot6h") (가설 N4)."""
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
    out["판정"] = np.where(out["작동하는 날 수"] >= k, "검정", "판단 불가")
    return out


# ==============================================================================================================
# 7. 분석 칸, 흡수 회귀, 주 단위 클러스터 표준오차, 부트스트랩, 교차검증 (preregistration.md 3절)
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
AGE_ORDER = {"20대": 0, "30대": 1, "40대": 2, "50대": 3, "60대 이상": 4}          # 연령순번 (사전 등록 4.2절)
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])   # Webb 6점 가중치 (확률 1/6씩)


def rng_for(cfg: dict, key: str) -> np.random.Generator:
    """난수 생성기: 설정의 시드(model.random_seed)와 이름으로 정한다. 실행 순서가 바뀌어도 같은 이름이면 같은 난수가 나온다."""
    return np.random.default_rng([get(cfg, "model.random_seed"), zlib.crc32(key.encode("utf-8"))])


def cal_design(cfg: dict, cal: pd.DataFrame, by: str = "month") -> pd.DataFrame:
    """달력 더미 (day_idx 색인, 0부터 차례로): 요일(월요일 기준), 월 또는 주(첫 달·첫 주 기준), 공휴일, 추석 연휴,
    추석 당일 전후 3일, 월말(calendar.control_month_end)."""
    c = cal.set_index("day_idx").sort_index()
    parts = [pd.get_dummies(c["dow"], prefix="dow", drop_first=True), pd.get_dummies(c[by], prefix=by, drop_first=True),
             c[["is_holiday", "is_chuseok_break"]], pd.get_dummies(c["chuseok_day"], prefix="chuseok").drop(columns="chuseok_0")]
    if get(cfg, "calendar.control_month_end"):
        parts.append(c[["is_month_end"]])
    X = pd.concat(parts, axis=1).astype(float)
    assert (X.index.to_numpy() == np.arange(len(X))).all()
    return X


def analysis_rows(cfg: dict) -> pd.DataFrame:
    """분석 대상 카드 행: 카드 데이터1 관측 행에서 법인·분석 제외 업종을 빼고 연령을 묶은 것 (observed_rows) 중 분석 대상 업종(is_target)."""
    r = observed_rows(cfg)
    return r[r["is_target"]]


def card2_rows(cfg: dict) -> pd.DataFrame:
    """카드 데이터2 관측 행 + 거주 구분(resid_grp: 현지인 / 외지인). 거주 시도 '정보없음'은 뺀다 (card.outsider).
    현지인 = 거주 시도가 region.card2_local_sido[지역]과 같음."""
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
    """칸 × 날(× 구간) 긴 표와 뺀 칸 표. y = log(금액) (0원이면 빈 값). 결측 처리는 card.missing_cell_fill.
    day_x: 날(또는 구간)마다 붙일 표 (region, day_idx[, slot_idx] 키). 칸 이름(cell)은 키(와 구간)를 '|'로 이은 글자."""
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
    """묶음 번호 → 행 번호 배열."""
    order = np.argsort(g, kind="stable")
    gs = g[order]
    cuts = np.flatnonzero(np.diff(gs)) + 1
    return dict(zip(gs[np.r_[0, cuts]].tolist(), np.split(order, cuts)))


def _Z(c: np.ndarray, d: np.ndarray, C: np.ndarray, cells: np.ndarray) -> np.ndarray:
    return np.column_stack([(c[:, None] == cells[None, :]).astype(float), C[d]])


def _codes(df: pd.DataFrame, group_cols: list[str]):
    """흡수 묶음 번호, 칸 번호, 날 번호 (행 순서 그대로)."""
    return (df.groupby(group_cols, sort=True).ngroup().to_numpy(), pd.factorize(df["cell"])[0], df["day_idx"].to_numpy())


def _absorb_fit(YU: np.ndarray, g, c, d, C: np.ndarray):
    """흡수 묶음마다 [칸 더미 + 달력]으로 YU의 열을 회귀한다. 반환: (잔차, 흡수한 모수 수, 묶음별 (칸 목록, 쓴 열, 계수))."""
    R, k, store = np.empty_like(YU), 0, {}
    for gv, idx in _split(g).items():
        cells = np.unique(c[idx])
        Z = _Z(c[idx], d[idx], C, cells)
        keep = Z.any(axis=0)
        coef, _, rank, _ = np.linalg.lstsq(Z[:, keep], YU[idx], rcond=None)
        R[idx] = YU[idx] - Z[:, keep] @ coef
        k += int(rank)
        store[gv] = (cells, keep, coef)
    return R, k, store


def absorb(df: pd.DataFrame, cols: list[str], group_cols: list[str], cal_X: pd.DataFrame):
    """흡수 묶음마다 [칸 더미 + 달력 더미]로 cols를 회귀한 잔차 (FWL). 반환: (잔차 배열 [행, 열], 흡수한 모수 수)."""
    g, c, d = _codes(df, group_cols)
    R, k, _ = _absorb_fit(df[cols].to_numpy(float), g, c, d, cal_X.to_numpy(float))
    return R, k


def ols_cluster(y: np.ndarray, X: np.ndarray, cl, k_abs: int = 0):
    """최소제곱과 클러스터 표준오차. 반환: (계수, 공분산, 잔차, 클러스터 수)."""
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
    """같은 흡수(묶음마다 칸 더미 + 달력)를 여러 열에 빠르게 다시 적용하는 함수를 돌려준다: f(Y [행, r]) → 잔차."""
    g, c, d = _codes(df, group_cols)
    C = cal_X.to_numpy(float)
    parts = []
    for gv, idx in _split(g).items():
        Z = _Z(c[idx], d[idx], C, np.unique(c[idx]))
        U, s, _ = np.linalg.svd(Z[:, Z.any(axis=0)], full_matrices=False)
        parts.append((idx, U[:, s > s[0] * 1e-10]))

    def f(Y):
        R = np.empty_like(Y)
        for idx, Q in parts:
            R[idx] = Y[idx] - Q @ (Q.T @ Y[idx])
        return R
    return f


def wild_t(y: np.ndarray, X: np.ndarray, L: np.ndarray, cl, k_abs: int, resid_fn, reps: int, rng, chunk: int = 100,
           ci: bool = True) -> dict:
    """wild 클러스터 부트스트랩-t (Webb 가중치, model.coef_test). y·X는 흡수 뒤 잔차, resid_fn은 같은 흡수를 다시 적용하는 함수.
    - p값 (제한): 귀무 L·β = 0을 넣은 모형의 잔차를 클러스터마다 같은 가중치로 곱해 y*를 만들고, 흡수를 다시 적용한 뒤
      주 클러스터 t*를 계산한다. p = (1 + |t*| ≥ |t| 개수) / (1 + reps)
    - 95% 구간 (비제한, 대칭): 추정 모형의 잔차로 같은 방식의 y*를 만들고 |t* − 0| (t* = (L·b* − L·b)/se*)의 95% 백분위 q로
      L·b ± q·se
    클러스터가 적고 이상기상 주가 몇 개뿐일 때 t분포 p값이 너무 작게 나오는 문제를 줄인다 (preregistration.md 10절 2026-09-28)."""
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
        U = Y - X @ (A @ (X.T @ Y))
        s = Wg @ (w[:, None] * U)
        return w @ Y, np.sqrt((s ** 2).sum(axis=0) * corr)

    est, se = num_se(y[:, None])
    est, se = float(est[0]), float(se[0])
    t_obs = est / se

    def draws(fit, center):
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
    """선형 결합 L·b의 추정값, 표준오차, 양쪽 p값, 95% 구간. dof가 있으면 t분포, 없으면 정규분포."""
    est, se = float(L @ b), float(np.sqrt(L @ V @ L))
    dist = stats.t(dof) if dof else stats.norm()
    t = est / se if se > 0 else np.nan
    q = dist.ppf(0.975)
    return {"est": est, "se": se, "p": float(2 * dist.sf(abs(t))), "lo": est - q * se, "hi": est + q * se}


def wild_het(y: np.ndarray, Xu: np.ndarray, het_idx: list[int], Xr: np.ndarray, com_idx: int, cl, reps: int, rng, chunk: int = 100,
             scale: float = 1.0):
    """제한 wild 클러스터 부트스트랩 (이질성 검정, model.heterogeneity_test).
    귀무(공통 효과) 모형의 잔차에 scale을 곱하고 클러스터마다 같은 Webb 가중치로 곱해 y*를 만들고, S = Σ(업종별 계수 − 공통 계수)²이
    실제 S 이상인 비율로 p = (1 + 개수)/(1 + reps). y·X는 흡수 뒤 잔차여도 된다(흡수 사영이 X 쪽에 이미 들어 있어 결과가 같음).
    scale: S가 표준화되지 않은 통계량이라, 흡수로 작아진 잔차를 sqrt(n / (n − k))로 되돌린다 (residual_scale = dof).
    반환: (S, p, 업종별 계수, 공통 계수)."""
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
    """블록(주)을 하나씩 빼고 맞춘 뒤 그 블록을 예측해, 가설 항을 넣은 모형과 뺀 모형의 log 매출 절대오차 평균을
    active 행(가설 항이 작동하는 날)에서 비교한다 (hypotheses.require_cv_improvement, evaluation.cv_block).
    예측할 수 없는 행(학습에 없는 칸, 학습에 한 번도 없는 달력 항이 필요한 행)은 두 모형 모두에서 뺀다."""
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
# 8. 가설 검정 39개 (preregistration.md 4절). 모든 결과는 탐색적이다
#   검정마다 (자료, 가설 항을 넣은 모형의 열, 검정할 선형 결합, 가설 항을 뺀 모형의 열, 작동하는 날)을 정하고
#   coef_test(계수 검정) 또는 het_test(업종 사이 이질성 검정)로 돌린다.
#   폭염 항이 들어간 검정(HEAT_CHECK)은 달력의 월 더미를 주 더미로 바꾼 P_week로 한 번 더 맞춘다 (model.heat_week_fe_check)
# ==============================================================================================================
HYP_DIR = {"H1a": 0, "H1b": 0, "H2-R": -1, "H2-H": -1, "H3": 0, "H4": 0, "H6": -1, "H7": -1, "N1": -1, "N2a": -1, "N2b": -1,
           "N3a": -1, "N3b": 1, "N4": -1, "N5": 1, "N6": 1, "N7": -1, "N8": -1, "N9": 1, "N10": -1, "N14": 0}   # 사전 등록 4.2절 방향
HEAT_CHECK = {"H1a", "H2-H", "H3", "N1", "N5", "N6"}                                                      # 4.1절 4번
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
    """일 단위 설명 변수 (region, day_idx): 이상기상 0/1, 가설 항 재료, 주 기온(temp_main). 참/거짓은 0/1 실수로."""
    fd = day_indicators(cfg, W, cal)
    cap = get(cfg, "weather.derived.spell_day_cap")
    fd["heat_spell_n"] = np.where(fd["heat"], np.minimum(fd["heat_pos"], cap) - 1, 0).astype(float)
    fd = fd.merge(W.grid("day")[["region", "day_idx", "temp_main"]], on=["region", "day_idx"], how="left")
    for k in fd.columns:
        if fd[k].dtype == bool:
            fd[k] = fd[k].astype(float)
    return fd.drop(columns=["date"])


def slot_x_table(cfg6: dict, W6, fdx: pd.DataFrame) -> pd.DataFrame:
    """6시간 구간 설명 변수 (region, day_idx, slot_idx): 구간 기준 이상기상(민감도 설정 time_unit_slot6h) + 일 단위 폭염일(heat_day)."""
    fs = W6.flags("slot6h")
    fs = fs[["region", "day_idx", "slot_idx"] + list(model_events(cfg6))].copy()
    for k in model_events(cfg6):
        fs[k] = fs[k].astype(float)
    return fs.merge(fdx[["region", "day_idx", "heat"]].rename(columns={"heat": "heat_day"}), on=["region", "day_idx"], how="left")


def subset_industries(cfg: dict, tid: str, rows: pd.DataFrame) -> list[str]:
    """hypotheses.subsets[tid]: 업종 이름 + 그 KSIC 소분류에 드는 분석 대상 업종."""
    s = get(cfg, "hypotheses.subsets")[tid]
    inds = set(s["industries"]) | set(rows.loc[rows["industry_group"].isin(s["groups"]), "industry"])
    missing = set(s["industries"]) - set(rows["industry"])
    assert not missing, f"{tid}: 카드 업종에 없는 이름 {missing}"
    return sorted(inds)


def coef_test(cfg: dict, d: pd.DataFrame, ycol: str, cols: list[str], L: dict, cols_without: list[str], active: str,
              group_cols: list[str], cal_X: pd.DataFrame, rng, cal_Xw: pd.DataFrame | None = None, cv: bool = True) -> tuple[dict, pd.Series]:
    """P에서 선형 결합 L(열 이름 → 가중치)을 검정한다: wild 클러스터 부트스트랩-t p값·95% 구간(model.coef_test),
    참고용 주 클러스터 t분포 p값(p_t), 블록 교차검증, (cal_Xw가 있으면) 주 고정효과 점검."""
    ct = get(cfg, "model.coef_test")
    assert ct["method"] == "wild_cluster_bootstrap_t" and ct["cluster"] == "week" and ct["weights"] == "webb"
    assert ct["ci"] == "unrestricted_symmetric_t" and get(cfg, "model.se_pooled") == "cluster_week"
    need = list(dict.fromkeys([ycol] + cols + cols_without))
    d = d[d[need].notna().all(axis=1)].reset_index(drop=True)
    if d.empty:                                              # 검정할 칸이 없음 (예: 그 지역에 해당 업종 매출이 없거나 빈 날이 많은 칸뿐)
        return {"est": np.nan, "p": np.nan, "n": 0, "n_cell": 0, "status": "판단 불가 (검정할 칸 없음)"}, pd.Series(dtype=float)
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
    """업종 사이 이질성 검정: base(het 포함)에서 het를 업종마다 따로 둔 모형과 비교한다 (wild_het).
    가설 항을 넣은 모형 = het × 업종 + (base − het), 뺀 모형 = base (공통 효과 하나)."""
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


def hyp_one(cfg: dict, tid: str, region: str, P: dict, cal_X: pd.DataFrame, cal_Xw: pd.DataFrame) -> tuple[dict, object]:
    """검정 하나 (사전 등록 4.2절 표의 한 줄 × 지역). P: hyp_panels 결과. 반환: (결과 사전, 계수 표 또는 업종별 계수)."""
    E = list(model_events(cfg))
    rg = rng_for(cfg, f"{tid}|{region}")
    Xw = cal_Xw if (tid in HEAT_CHECK and get(cfg, "model.heat_week_fe_check")) else None
    I = P["I"][P["I"]["region"].eq(region)]
    ind = ["industry"]
    sub_I = lambda t: I[I["industry"].isin(subset_industries(cfg, t, P["rows"]))]
    if tid in HET_TESTS:
        het, base, act = {"H1a": ("heat", E, "heat"), "H1b": ("rain", E, "rain"),
                          "H4": ("rain_prev", E + ["rain_prev"], "rain_prev")}[tid]
        return het_test(cfg, I, "y", base, het, act, ind, cal_X, rng_for(cfg, f"{tid}|{region}"), Xw,
                        rng_for(cfg, f"{tid}|{region}|week"))
    if tid in ("H2-R", "H2-H"):
        e = "rain" if tid == "H2-R" else "heat"
        d = P["IA"][P["IA"]["region"].eq(region)].copy()
        d["x"] = d[e] * d["age_order"]
        return coef_test(cfg, d, "y", E + ["x"], {"x": 1}, E, e, ind, cal_X, rg, Xw)
    if tid == "H3":
        return coef_test(cfg, I, "y", E + ["heat_spell_n"], {"heat_spell_n": 1}, E, "heat_spell_2plus", ind, cal_X, rg, Xw)
    if tid == "H6":
        d = P["I"].copy()
        regs = sorted(d["region"].unique())
        cols = []
        for e in E:
            if e == "rain":
                continue
            for r in regs:
                d[f"{e}__{r}"] = d[e] * d["region"].eq(r)
                cols.append(f"{e}__{r}")
        d["x"] = d["rain"] * d["region"].eq(region)
        return coef_test(cfg, d, "y", cols + ["rain", "x"], {"x": 1}, cols + ["rain"], "rain", ["region", "industry"], cal_X, rg)
    if tid == "H7":
        return coef_test(cfg, I, "y", E, {"humid": 1}, [e for e in E if e != "humid"], "humid", ind, cal_X, rg)
    if tid == "N1":
        d = I.assign(x=I["heat"] * I["is_offday"])
        return coef_test(cfg, d, "y", E + ["x"], {"x": 1}, E, "heat_offday", ind, cal_X, rg, Xw)
    if tid == "N2a":
        return tour_test(cfg, P["T"], E, cal_X)
    if tid == "N2b":
        d = P["R"][P["R"]["region"].eq(region)].copy()
        d["x"] = d["rain"] * d["resid_grp"].eq("외지인")
        return coef_test(cfg, d, "y", E + ["x"], {"x": 1}, E, "rain", ind, cal_X, rg)
    if tid == "N3a":
        a = I.copy()
        kinds = {"cnt": np.log(a["cnt"].where(a["cnt"] > 0)),
                 "ticket": np.log((a["amount"] / a["cnt"]).where((a["cnt"] > 0) & (a["amount"] > 0)))}
        d = pd.concat([a.assign(kind=k, yk=v) for k, v in kinds.items()], ignore_index=True)
        d["cell"] = d["cell"] + "|" + d["kind"]
        cols = []
        for e in E:
            for k in kinds:
                d[f"{e}__{k}"] = d[e] * d["kind"].eq(k)
                cols.append(f"{e}__{k}")
        without = [x for x in cols if not x.startswith("rain__")] + ["rain"]
        return coef_test(cfg, d, "yk", cols, {"rain__cnt": 1, "rain__ticket": -1}, without, "rain", ["industry", "kind"], cal_X, rg)
    if tid == "N3b":
        d = P["IA"][P["IA"]["region"].eq(region)]
        d = d[d["industry"].isin(subset_industries(cfg, "N3b", P["rows"]))].copy()
        d["yt"] = np.log((d["amount"] / d["cnt"]).where((d["cnt"] > 0) & (d["amount"] > 0)))
        return coef_test(cfg, d, "yt", E, {"rain": 1}, [e for e in E if e != "rain"], "rain", ind, cal_X, rg)
    if tid in ("N4", "N5"):
        d = P["S"][P["S"]["region"].eq(region)].copy()
        slots = get(cfg, "time_unit.slots")
        e, a, b, act = ("rain", "18_23", "12_17", "rain") if tid == "N4" else ("heat_day", "06_11", "12_17", "heat_day")
        rest = [x for x in E if x != ("rain" if tid == "N4" else "heat")]
        xs = []
        for i, s in enumerate(slots):
            d[f"{e}__{s}"] = d[e] * d["slot_idx"].eq(i)
            xs.append(f"{e}__{s}")
        return coef_test(cfg, d, "y", rest + xs, {f"{e}__{a}": 1, f"{e}__{b}": -1}, rest + [e], act, ind, cal_X, rg, Xw)
    if tid == "N6":
        return coef_test(cfg, sub_I("N6"), "y", E, {"heat": 1}, [e for e in E if e != "heat"], "heat", ind, cal_X, rg, Xw)
    one = {"N7": ("rain_next", "rain_next"), "N8": ("weak_rain", "weak_rain"), "N14": ("tropical_night", "tropical_night")}
    if tid in one:
        x, act = one[tid]
        return coef_test(cfg, I, "y", E + [x], {x: 1}, E, act, ind, cal_X, rg)
    if tid == "N9":
        return coef_test(cfg, sub_I("N9"), "y", E + ["sunshine_day"], {"sunshine_day": 1}, E, "sunshine", ind, cal_X, rg)
    if tid == "N10":
        return coef_test(cfg, I, "y", E + ["rain_sum_day", "warning_rain"], {"warning_rain": 1}, E + ["rain_sum_day"], "warning_rain",
                         ind, cal_X, rg)
    raise KeyError(tid)


def tour_test(cfg: dict, t: pd.DataFrame, E: list[str], cal_X: pd.DataFrame) -> tuple[dict, pd.Series]:
    """N2a: log(춘천 외지인 방문자_d) = 달력 + 이상기상 (Newey–West, model.hac_maxlags). 강수일 계수를 검정한다 (정규분포 p)."""
    import statsmodels.api as sm
    assert get(cfg, "model.se_single_series") == "hac"
    d = t[t["y"].notna()].reset_index(drop=True)
    X, names = _cell_X(d, cal_X, E)
    fit = sm.OLS(d["y"].to_numpy(), X).fit(cov_type="HAC", cov_kwds={"maxlags": get(cfg, "model.hac_maxlags")})
    L = np.array([1.0 if x == "rain" else 0.0 for x in names])
    res = lin_test(np.asarray(fit.params), np.asarray(fit.cov_params()), L, None)
    res["se_t"] = res.pop("se")
    res.update(method=f"Newey–West {get(cfg, 'model.hac_maxlags')}일 (정규분포)", n=len(d), n_cell=1, G=np.nan,
               n_active=int(d["rain"].astype(bool).sum()))
    res.update(cv_compare(d, "y", E, [e for e in E if e != "rain"], ["region"], cal_X, "rain"))
    return res, pd.Series(np.asarray(fit.params), index=names)


def hyp_panels(cfg: dict, cal: pd.DataFrame, W, cfg6: dict, W6) -> dict:
    """가설 검정에 쓰는 긴 표 모음: I(지역 × 업종, 건수 포함), IA(지역 × 업종 × 연령대, 건수 포함), S(6시간 구간),
    R(카드 데이터2 거주 구분 × 업종), T(한국관광데이터랩 춘천 외지인 방문자), 뺀 칸 표(dropped)."""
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


def hyp_all(cfg: dict, P: dict, cal_X: pd.DataFrame, cal_Xw: pd.DataFrame, log=print) -> tuple[pd.DataFrame, dict]:
    """사전 등록 검정 39개를 모두 돌린다 (HYP_TESTS 순서). 반환: (검정 표, 검정별 계수·업종별 계수)."""
    regions = sorted(P["I"]["region"].unique())
    out, extra = [], {}
    for tid, scope, _ in HYP_TESTS:
        targets = regions if scope in ("각", "합") else [scope]
        if scope == "합":
            targets = [r for r in regions if r == "춘천"]          # H6: 강수일 × 춘천 하나
        for r in targets:
            t0 = time.time()
            res, ex = hyp_one(cfg, tid, r, P, cal_X, cal_Xw)
            res.update(test=tid, region=("두 지역" if scope == "합" else r), term=HYP_TERM_KR[tid], sign=HYP_DIR[tid],
                       kind=("이질성" if tid in HET_TESTS else "계수"), heat_check=tid in HEAT_CHECK)
            out.append(res)
            extra[(tid, r)] = ex
            log(f"{tid} {r}: " + (res.get("status") or f"p={res['p']:.4f}") + f" ({time.time() - t0:.1f}s)")
    return pd.DataFrame(out), extra


def hyp_adopt(cfg: dict, T: pd.DataFrame) -> pd.DataFrame:
    """채택 규칙 (사전 등록 4.1절): BH q < 기준, 방향 같음, 블록 교차검증 개선, 폭염 항 검정은 주 고정효과 점검 통과.
    주 고정효과 점검: 계수 검정은 P_week 추정값의 부호가 P와 같음, 이질성 검정(H1a)은 P_week p < model.heat_week_fe_het_p.
    p값이 없는 검정(검정할 칸 없음)은 BH 묶음에서 빼고 '판단 불가'로 둔다 (사전 등록 4.1절)."""
    mt = get(cfg, "hypotheses.multiple_testing")
    assert mt["method"] == "BH" and mt["family"] == "all_prespecified_tests"
    assert get(cfg, "hypotheses.require_same_sign") and get(cfg, "hypotheses.require_cv_improvement")
    T = T.copy()
    T["q"] = bh(T["p"].to_numpy())
    T["sign_ok"] = (T["sign"] == 0) | (np.sign(T["est"]) == T["sign"])
    het = T["kind"].eq("이질성")
    wk = np.where(het, T["p_week"] < get(cfg, "model.heat_week_fe_het_p"), np.sign(T["est_week"]) == np.sign(T["est"]))
    T["week_ok"] = np.where(T["heat_check"], wk, True).astype(bool)
    T["adopt"] = (T["q"] < mt["q"]) & T["sign_ok"] & T["cv_improved"].eq(True) & T["week_ok"]
    T["decision"] = np.where(T["p"].isna(), T.get("status", pd.Series("판단 불가", index=T.index)).fillna("판단 불가"),
                             np.where(T["adopt"], "채택", "기각"))
    return T


HYP_COLS_KR = {"test": "검정", "region": "지역", "term": "가설 항", "kind": "종류", "n_cell": "칸 수", "n": "행 수",
               "n_active": "작동하는 행 수", "sign": "방향(요구)", "est": "추정값", "effect_pct": "효과(%)", "lo": "95% 하한", "hi": "95% 상한",
               "p": "p", "q": "q (BH)", "p_t": "t분포 p (참고)", "method": "p값 방법", "mae_with": "교차검증 오차 (항 있음)",
               "mae_without": "교차검증 오차 (항 없음)", "cv_improved": "교차검증 개선", "cv_n": "교차검증 행 수",
               "cv_unpredictable": "예측 못 한 행", "heat_check": "주 고정효과 점검 대상", "est_week": "주 고정효과 추정값",
               "p_week": "주 고정효과 p", "week_ok": "주 고정효과 점검 통과", "sign_ok": "방향 맞음", "adopt": "채택",
               "sd_industry": "업종별 계수 표준편차", "common": "공통 계수", "n_industry": "업종 수"}


def hyp_report(T: pd.DataFrame) -> pd.DataFrame:
    """hyp_adopt 결과를 보고용 표로: 효과(%) = (exp(추정값) − 1) × 100 (계수 검정만. 가설 항 1 단위당), 방향은 +, −, 없음, 판정 글자."""
    R = T.copy()
    coef = R["kind"].eq("계수")
    for c in ("est", "lo", "hi"):
        R[c + "_pct"] = np.where(coef, (np.exp(R[c]) - 1) * 100, np.nan)
    R["effect_pct"] = R["est_pct"]
    R["sign"] = R["sign"].map({1: "+", -1: "−", 0: "없음"})
    R["판정"] = R["decision"]
    keep = [c for c in HYP_COLS_KR if c in R] + ["lo_pct", "hi_pct", "판정"]
    return R[keep].rename(columns=HYP_COLS_KR | {"lo_pct": "효과 95% 하한(%)", "hi_pct": "효과 95% 상한(%)"})


# ==============================================================================================================
# 9. 칸별 효과표: M2(이상기상 0/1)와 주 모형 M3(GAM) (preregistration.md 3.1절, 5절). 모든 결과는 탐색적이다
#   M2: log(매출) ~ 1 + 달력 + 이상기상 0/1 (Newey–West, model.hac_maxlags)
#   M3: log(매출) ~ 1 + 달력 + 강수일·강한 비·고습도·한파 + f(기온) (GAM, 3차 B-스플라인, 벌점 GCV)
#       폭염 효과 = exp(칸 자료의 폭염일 평균[f(T_d) − f(T_기준)]) − 1. T_기준 = 같은 관측소 7~8월 폭염이 아닌 날 일최고기온 중앙값
# ==============================================================================================================
def heat_reference(cfg: dict, dx: pd.DataFrame, cal: pd.DataFrame):
    """T_기준 (model.gam.heat_effect_reference). dx = day_x_table (또는 6시간 구간 표: region, day_idx, heat, temp_main).
    - non_heat_jul_aug_median: 지역마다 한 값 = 7~8월 폭염이 아닌 날(구간) temp_main의 중앙값 → {지역: 값}
    - normal_tmax_day (민감도): 날마다 그날의 평년 최고기온 (weather.normal.station 관측소, wx_normal) → 표 (region, day_idx, t_ref)"""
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
    C = cal_X.loc[sub["day_idx"].to_numpy()]
    C = C.loc[:, C.to_numpy().any(axis=0)]                   # 이 칸에 한 번도 없는 달력 항은 뺀다
    X = np.column_stack([np.ones(len(sub)), C.to_numpy(), sub[wx].to_numpy(float)])
    return X, ["const"] + list(C.columns) + wx


def cell_effects(cfg: dict, df: pd.DataFrame, cal_X: pd.DataFrame, t_ref: dict, rng) -> tuple[pd.DataFrame, dict]:
    """칸마다 M2·M3 효과(%)와 95% 구간. df = long_panel (y, 이상기상 열, temp_main 포함).
    반환: (칸마다 한 행, 효과 추출값 {(칸, 이상기상): log 효과 1,000개}). M3 폭염은 곡선 대비, 나머지는 계수.
    t_ref: heat_reference 결과 ({지역: 값} 또는 날마다의 표)."""
    import statsmodels.api as sm
    from statsmodels.gam.api import GLMGam, BSplines
    assert get(cfg, "model.se_single_series") == "hac"
    wx = list(model_events(cfg))
    wx3 = [e for e in wx if e != "heat"]
    gcfg = get(cfg, "model.gam")
    ndraw = gcfg["heat_effect_ci_draws"]
    pct = lambda v: (np.exp(v) - 1) * 100
    rows, draws = [], {}
    for cell, sub in df[df["y"].notna()].groupby("cell", sort=True):
        r = {"cell": cell, "n": len(sub)}
        for k in ("region", "industry", "industry_group", "age"):
            if k in sub:
                r[k] = sub[k].iloc[0]
        y = sub["y"].to_numpy()
        ev_c = [e for e in wx if sub[e].to_numpy().any()]    # 이 칸(행)에 한 번도 없는 이상기상 항은 뺀다 (효과는 빈 값. 예: 6시간 구간 칸의 오후 한파)
        X, names = _cell_X(sub, cal_X, ev_c)
        fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": get(cfg, "model.hac_maxlags")})
        for e in ev_c:
            j = names.index(e)
            b, se = fit.params[j], fit.bse[j]
            r[f"m2_{e}"], r[f"m2_{e}_lo"], r[f"m2_{e}_hi"], r[f"m2_{e}_p"] = pct(b), pct(b - 1.96 * se), pct(b + 1.96 * se), fit.pvalues[j]
        ev3_c = [e for e in wx3 if e in ev_c]
        X3, names3 = _cell_X(sub, cal_X, ev3_c)
        T = sub[["temp_main"]].to_numpy(float)
        bs = BSplines(T, df=[gcfg["spline_df"]], degree=[gcfg["spline_degree"]])
        m = GLMGam(y, exog=X3, smoother=bs)
        m.scale, m.scaletype = None, None                     # statsmodels select_penweight가 맞추기 전 속성을 찾는 문제 우회
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            alpha = m.select_penweight(criterion=gcfg["penalty_select"], method=gcfg["penalty_optimizer"], disp=False)[0]
            g = GLMGam(y, exog=X3, smoother=bs, alpha=alpha).fit()
        par, cov = np.asarray(g.params), np.asarray(g.cov_params())
        k = X3.shape[1]
        for e in ev3_c:
            j = names3.index(e)
            b, se = par[j], np.sqrt(cov[j, j])
            dr = rng.normal(b, se, ndraw)
            draws[(cell, e)] = dr
            r[f"m3_{e}"] = pct(b)
            r[f"m3_{e}_lo"], r[f"m3_{e}_hi"] = np.percentile(pct(dr), [2.5, 97.5])
        hot = sub["heat"].to_numpy() > 0
        r["n_heat"] = int(hot.sum())
        if hot.any():
            if isinstance(t_ref, dict):                         # 지역마다 한 값
                Tr = np.array([[t_ref[r["region"]]]])
            else:                                               # 날마다 다른 기준 (평년값 민감도)
                Tr = sub.loc[hot, ["region", "day_idx"]].merge(t_ref, on=["region", "day_idx"], how="left")[["t_ref"]].to_numpy(float)
            c = bs.transform(T[hot]).mean(axis=0) - bs.transform(Tr).mean(axis=0)
            est, se = float(c @ par[k:]), float(np.sqrt(c @ cov[k:, k:] @ c))
            dr = rng.normal(est, se, ndraw)
            draws[(cell, "heat")] = dr
            r["m3_heat"] = pct(est)
            r["m3_heat_lo"], r["m3_heat_hi"] = np.percentile(pct(dr), [2.5, 97.5])
        r["gam_alpha"] = float(np.ravel(alpha)[0])
        rows.append(r)
    return pd.DataFrame(rows), draws


def group_effects(cfg: dict, eff: pd.DataFrame, draws: dict, weights: pd.DataFrame, by: list[str], events: list[str]) -> pd.DataFrame:
    """칸 효과(M3)를 KSIC 소분류로 모은다: 칸 매출(2025년 7~12월 합계) 가중 평균 (model.group_effect_weight).
    구간은 칸마다 뽑은 값을 같은 가중치로 모아 만든다 (칸 사이 추정 오차를 독립으로 보는 근사). weights: cell, amount."""
    assert get(cfg, "model.group_effect_weight") == "sales_share"
    e = eff.merge(weights[["cell", "amount"]], on="cell")
    out = []
    for key, q in e.groupby(by):
        for ev in events:
            qq = q[q["cell"].map(lambda c: (c, ev) in draws)]
            if qq.empty:
                continue
            w = qq["amount"].to_numpy(float) / qq["amount"].sum()
            agg = w @ np.stack([(np.exp(draws[(c, ev)]) - 1) * 100 for c in qq["cell"]])
            out.append(dict(zip(by, key if isinstance(key, tuple) else (key,))) |
                       {"event": ev, "n_cell": len(qq), "effect": float(w @ qq[f"m3_{ev}"].to_numpy()),
                        "lo": float(np.percentile(agg, 2.5)), "hi": float(np.percentile(agg, 97.5))})
    return pd.DataFrame(out)


CAL_KIND_KR = {"dow": "요일", "month": "월", "is_holiday": "공휴일", "is_chuseok_break": "추석 연휴", "chuseok": "추석 당일 전후",
               "is_month_end": "월말"}


def calendar_terms(cfg: dict, cal: pd.DataFrame, cal_X: pd.DataFrame) -> pd.DataFrame:
    """달력 항(cal_design의 열)마다 종류(kind), 읽기 쉬운 이름(label), 그 항이 켜지는 날 수(n_day). 날짜와 기준일은 settings.md calendar에서 읽는다.
    요일은 월요일, 월은 분석 기간의 첫 달이 기준이다 (cal_design이 첫 범주를 뺀다)."""
    md = lambda d: f"{d.month}/{d.day}"
    lo, hi = [pd.Timestamp(x) for x in get(cfg, "calendar.chuseok_break")]
    core = {int(v): pd.Timestamp(k) for k, v in get(cfg, "calendar.chuseok_core").items()}
    first_month = int(cal["month"].iloc[0])
    rows = []
    for name in cal_X.columns:
        head, _, tail = name.rpartition("_")
        if head == "dow":
            kind, label = "dow", f"{'월화수목금토일'[int(tail)]}요일 (월요일 대비)"
        elif head == "month":
            kind, label = "month", f"{int(tail)}월 ({first_month}월 대비)"
        elif head == "chuseok":
            kind, label = "chuseok", f"추석 당일 전후 {md(core[int(tail)])} (공휴일·추석 연휴 효과에 더해지는 몫)"
        elif name == "is_holiday":
            kind, label = name, "공휴일 (공휴일이 아닌 날 대비)"
        elif name == "is_chuseok_break":
            kind, label = name, f"추석 연휴 {md(lo)}~{md(hi)} (연휴가 아닌 날 대비)"
        elif name == "is_month_end":
            kind, label = name, f"월말 {get(cfg, 'calendar.month_end_from_day')}일부터 (그 전 날 대비)"
        else:
            raise ValueError(f"모르는 달력 항: {name}")
        rows.append({"term": name, "kind": CAL_KIND_KR[kind], "label": label, "n_day": int(cal_X[name].sum())})
    return pd.DataFrame(rows)


def calendar_effects(cfg: dict, df: pd.DataFrame, cal_X: pd.DataFrame, rng) -> tuple[pd.DataFrame, dict]:
    """칸마다 주 모형 M3의 달력 항 계수를 효과(%)로 바꾼다 (탐색적). cell_effects와 같은 사양이다(m3_cell_fit: 같은 설계 행렬·스플라인·벌점 선택).
    반환: (칸마다 한 행: cell, n, gam_alpha, m3_<달력 항>, 같은 사양인지 보는 m3_rain, 추출값 {(칸, 달력 항): log 효과 1,000개}).
    group_effects에 그대로 넣어 매출 가중 평균과 95% 구간을 만든다. 칸마다 따로 다시 맞추므로 cell_effects의 결과는 바뀌지 않는다."""
    ndraw = get(cfg, "model.gam")["heat_effect_ci_draws"]
    pct = lambda v: (np.exp(v) - 1) * 100
    rows, draws = [], {}
    for cell, sub in df[df["y"].notna()].groupby("cell", sort=True):
        f = m3_cell_fit(cfg, sub, cal_X)
        r = {"cell": cell, "n": f["n"], "gam_alpha": f["alpha"]}
        for k in ("region", "industry", "industry_group", "age"):
            if k in sub:
                r[k] = sub[k].iloc[0]
        for j, name in enumerate(f["names"]):
            if name in cal_X.columns:
                b, se = f["par"][j], float(np.sqrt(f["cov"][j, j]))
                draws[(cell, name)] = rng.normal(b, se, ndraw)
                r[f"m3_{name}"] = pct(b)
            elif name == "rain":
                r["m3_rain"] = pct(f["par"][j])
        rows.append(r)
    return pd.DataFrame(rows), draws


def calendar_effect_table(cfg: dict, cal: pd.DataFrame, cal_X: pd.DataFrame, eff: pd.DataFrame, draws: dict, weights: pd.DataFrame,
                          by: list[str]) -> pd.DataFrame:
    """calendar_effects의 칸 효과를 group_effects와 같은 방식(칸 매출 가중 평균, 추출값으로 95% 구간)으로 모으고 달력 항 이름을 붙인다.
    반환 열: by, term, kind, label, n_day(그 항이 켜지는 날 수), n_cell, effect, lo, hi (효과와 구간은 %)."""
    g = group_effects(cfg, eff, draws, weights, by, list(cal_X.columns)).rename(columns={"event": "term"})
    g = g.merge(calendar_terms(cfg, cal, cal_X), on="term")
    order = {t: i for i, t in enumerate(cal_X.columns)}
    g = g.sort_values(by + ["term"], key=lambda s: s.map(order) if s.name == "term" else s, kind="stable").reset_index(drop=True)
    return g[by + ["term", "kind", "label", "n_day", "n_cell", "effect", "lo", "hi"]]


def support_subway(cfg: dict, cal: pd.DataFrame, dx: pd.DataFrame, cal_X: pd.DataFrame) -> pd.DataFrame:
    """지하철 승하차(공식 데이터셋 05) 보조 표: 지역마다 log(승하차_d) = 달력 + 이상기상 (Newey–West). 검정 묶음에는 넣지 않는다."""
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
# 10. 예측 성능 비교 M0~M3 (preregistration.md 6절)와 N11 모형 비교 (4.2절). 모든 결과는 탐색적이다
#   칸(지역 × 업종)마다 주를 하나씩 빼고 맞춘 뒤 뺀 주를 예측한다. 네 모형이 모두 예측한 행에서 log 매출 절대오차 평균을 잰다
#   주 지표: 이상기상일(evaluation.event_days: 폭염 또는 강수일), 보조 지표: 전체 날
# ==============================================================================================================
def normal_days(dx: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """평상시 날 (region, day_idx, normal): 이상기상(model_events 중 하나라도)도 공휴일도 아닌 날 (사전 등록 3.1절)."""
    d = dx[["region", "day_idx", "any_ev"]].merge(cal[["day_idx", "is_holiday"]], on="day_idx")
    d["normal"] = d["any_ev"].eq(0) & ~d["is_holiday"].astype(bool)
    return d[["region", "day_idx", "normal"]]


def m0_predict(cfg: dict, df: pd.DataFrame, normal: pd.DataFrame) -> pd.Series:
    """M0: 같은 요일, 앞뒤 n_week주의 평상시 날 매출(금액) 평균의 log (evaluation.m0). df 행 순서의 예측값 (없으면 빈 값).
    참고하는 날은 모두 다른 주라서 주를 하나씩 빼는 교차검증에서 뺀 주의 값을 쓰지 않는다."""
    m0 = get(cfg, "evaluation.m0")
    assert m0["stat"] == "mean" and m0["normal_days_only"]
    D = int(df["day_idx"].max()) + 1
    cells = sorted(df["cell"].unique())
    ci = df["cell"].map({c: i for i, c in enumerate(cells)}).to_numpy()
    A = np.full((len(cells), D), np.nan)
    A[ci, df["day_idx"].to_numpy()] = df["amount"].to_numpy(float)
    reg = df.groupby("cell")["region"].first().reindex(cells).to_numpy()
    nm = normal.pivot(index="region", columns="day_idx", values="normal").reindex(columns=range(D)).fillna(False)
    N = np.stack([nm.loc[r].to_numpy(bool) for r in reg])            # [칸, 날] 평상시 날
    S, K = np.zeros_like(A), np.zeros_like(A)
    for k in range(1, m0["n_week"] + 1):
        for sh in (7 * k, -7 * k):
            ref = np.full_like(A, np.nan)
            ok = np.full(A.shape, False)
            if sh > 0:
                ref[:, :-sh], ok[:, :-sh] = A[:, sh:], N[:, sh:]
            else:
                ref[:, -sh:], ok[:, -sh:] = A[:, :sh], N[:, :sh]
            use = ok & ~np.isnan(ref)
            S += np.where(use, ref, 0.0)
            K += use
    mean = np.where(K >= m0["min_ref"], S / np.maximum(K, 1), np.nan)
    pred = np.log(np.where(mean > 0, mean, np.nan))
    return pd.Series(pred[ci, df["day_idx"].to_numpy()], index=df.index)


def split_table(cfg: dict) -> pd.DataFrame:
    """팀 공유용 분할표: 날짜마다 성능평가에서 어느 겹(강남·춘천) 또는 학습·시험(경기)에 드는지.
    2026-10-11 전에는 09 노트북 1-1절이 split_table.csv로 저장했다. 지금은 팀 공유 표(code/team_tables/make_team_tables.py)가 이 함수로 cv_fold·holdout 열을 만든다.
    - 강남·춘천 (period 184일): 월요일 시작 주가 한 겹 (evaluation.cv_block·cv_scheme: 한 주씩 빼기, 27겹). 두 지역이 같은 분할을 쓴다.
      cv_fold가 k인 날은 k번째 겹에서 시험, 나머지 겹에서는 학습. cv_fold = calendar_build의 week + 1
    - 경기 (gyeonggi.period 주 분석 기간 736일): holdout = 학습(holdout.train_years) 또는 시험(holdout.test_years, 한 번만 예측)
    - week_start = 그날이 든 주의 월요일. 강남·춘천은 겹, 경기는 시험 해 오차 구간을 구하는 주 단위 부트스트랩의 묶음과 같다
    열: data, date, year, dow, week_start, cv_fold(강남·춘천만), holdout(경기만)"""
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


def cell_cv(cfg: dict, df: pd.DataFrame, cal_X: pd.DataFrame, models=("m1", "m2", "m3"), temp_col: str = "temp_main",
            block: str = "week", log=None, alpha_fixed: dict | None = None) -> pd.DataFrame:
    """칸마다 블록(주) 하나씩 빼고 M1·M2·M3를 맞춰 뺀 주를 예측한다 (evaluation.cv_scheme). 반환: 칸 × 날 예측 표 (y가 있는 행).
    - 학습에 한 번도 없는 달력 항이 필요한 시험 행은 예측할 수 없음(빈 값). 학습에 없는 이상기상 항은 효과 0으로 본다
    - M3: 기온 곡선의 매듭은 칸 전체 기간의 기온으로 정하고(기온만 씀), 벌점 크기는 학습 주들 안에서 GCV로 다시 고른다.
      alpha_fixed({칸: 벌점})를 주면 다시 고르지 않고 그 값을 쓴다 (민감도 분석, preregistration.md 6절·10절)"""
    import statsmodels.api as sm
    from statsmodels.gam.api import GLMGam, BSplines
    from statsmodels.gam.smooth_basis import get_knots_bsplines
    assert get(cfg, "evaluation.cv_scheme") == "leave_one_block_out" and get(cfg, "evaluation.cv_block") == block
    E = list(model_events(cfg))
    E3 = [e for e in E if e != "heat"]
    g = get(cfg, "model.gam")
    C = cal_X.to_numpy(float)
    out = []
    for n_done, (cell, sub) in enumerate(df[df["y"].notna()].groupby("cell", sort=True)):
        sub = sub.reset_index(drop=True)
        y, Cs, wk = sub["y"].to_numpy(), C[sub["day_idx"].to_numpy()], sub[block].to_numpy()
        Ev, Ev3, T = sub[E].to_numpy(float), sub[E3].to_numpy(float), sub[temp_col].to_numpy(float)
        knots = get_knots_bsplines(T, df=g["spline_df"], degree=g["spline_degree"]) if "m3" in models else None
        pred = {m: np.full(len(sub), np.nan) for m in models}
        for w in np.unique(wk):
            tr, te = wk != w, np.flatnonzero(wk == w)
            keep = Cs[tr].any(axis=0)
            te = te[~(Cs[te][:, ~keep] != 0).any(axis=1)]
            if len(te) == 0:
                continue
            X1 = np.column_stack([np.ones(len(sub)), Cs[:, keep]])
            if "m1" in models:
                pred["m1"][te] = X1[te] @ np.linalg.lstsq(X1[tr], y[tr], rcond=None)[0]
            if "m2" in models:
                X2 = np.column_stack([X1, Ev[:, Ev[tr].any(axis=0)]])
                pred["m2"][te] = X2[te] @ np.linalg.lstsq(X2[tr], y[tr], rcond=None)[0]
            if "m3" in models:
                X3 = np.column_stack([X1, Ev3[:, Ev3[tr].any(axis=0)]])
                bs = BSplines(T[tr][:, None], df=[g["spline_df"]], degree=[g["spline_degree"]], knot_kwds=[{"all_knots": knots}])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if alpha_fixed is None:
                        m = GLMGam(y[tr], exog=X3[tr], smoother=bs)
                        m.scale, m.scaletype = None, None           # statsmodels select_penweight 우회 (effects와 같음)
                        alpha = m.select_penweight(criterion=g["penalty_select"], method=g["penalty_optimizer"], disp=False)[0]
                    else:
                        alpha = alpha_fixed[cell]
                    par = np.asarray(GLMGam(y[tr], exog=X3[tr], smoother=bs, alpha=alpha).fit().params)
                k = X3.shape[1]
                pred["m3"][te] = X3[te] @ par[:k] + bs.transform(T[te][:, None]) @ par[k:]
        keep_cols = ["cell", "region", "industry", "day_idx", "week", "y"] + [c for c in ("heat", "rain") if c in sub]
        out.append(sub[keep_cols].assign(**pred))
        if log and (n_done + 1) % 20 == 0:
            log(f"칸 {n_done + 1}개")
    return pd.concat(out, ignore_index=True)


def cv_metrics(cfg: dict, P: pd.DataFrame, models: list[str], by: list[str] = ["region"]) -> pd.DataFrame:
    """모든 모형이 예측한 행에서 log 매출 절대오차 평균: 주 지표(이상기상일), 보조 지표(전체 날). 모형별 예측 못 한 행 수도 센다."""
    ev = get(cfg, "evaluation.event_days")
    P = P.copy()
    P["event_day"] = P[ev].astype(bool).any(axis=1)
    common = P[models].notna().all(axis=1)
    rows = []
    for key, q in P.groupby(by):
        c = common.loc[q.index]
        r = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        r.update(n_rows=len(q), n_common=int(c.sum()), n_common_event=int((c & q["event_day"]).sum()))
        for m in models:
            e = (q.loc[c, "y"] - q.loc[c, m]).abs()
            r[f"{m}_event"] = float(e[q.loc[c, "event_day"]].mean())
            r[f"{m}_all"] = float(e.mean())
            r[f"{m}_unpredictable"] = int(q[m].isna().sum())
        rows.append(r)
    return pd.DataFrame(rows)


# ==============================================================================================================
# 11. 분류 모델 M4 "매출 급감일" (preregistration.md 7절). 모든 결과는 탐색적이다
#   라벨: 실제 매출 < label_ratio × (평상시 날로만 맞춘 칸별 M1 예측, Duan 보정). 관측 구간 안의 0원 날은 급감
#   M4: 지역마다 로지스틱. 날씨 상호작용은 KSIC 소분류와 연령순번 (classification.interactions)
#   평가: 주 하나씩 빼는 교차검증, 평균 정밀도(PR-AUC). 비교 기준 = 날씨 항을 뺀 M4
# ==============================================================================================================
def crash_labels(cfg: dict, df: pd.DataFrame, cal_X: pd.DataFrame, normal: pd.DataFrame) -> pd.DataFrame:
    """급감일 라벨(crash)과 보완 라벨(crash_alt). df = 지역 × 업종 × 연령대 긴 표(long_panel). 금액이 빈 행(관측 구간 밖)은 뺀다.
    칸마다 평상시 날(매출 > 0)로 log(매출) ~ 1 + 달력을 맞추고(M1), 모든 날을 예측해 exp(예측) × mean(exp(잔차))와 비교한다.
    평상시 날에 없는 달력 항(공휴일, 추석)은 M1에 없으므로 그런 날은 그 항 없이 예측한다."""
    assert get(cfg, "classification.label_reference") == "m1_normal_days_full_period"
    assert get(cfg, "classification.retransform") == "duan_smearing"
    ratio = get(cfg, "classification.label_ratio")
    d = df[df["amount"].notna()].merge(normal, on=["region", "day_idx"]).reset_index(drop=True)
    C = cal_X.to_numpy(float)
    expct = np.full(len(d), np.nan)
    for _, idx in d.groupby("cell").indices.items():
        sub = d.iloc[idx]
        fit = (sub["normal"] & sub["y"].notna()).to_numpy()
        Cs = C[sub["day_idx"].to_numpy()]
        keep = Cs[fit].any(axis=0)
        X = np.column_stack([np.ones(len(sub)), Cs[:, keep]])
        b = np.linalg.lstsq(X[fit], sub["y"].to_numpy()[fit], rcond=None)[0]
        duan = np.mean(np.exp(sub["y"].to_numpy()[fit] - X[fit] @ b))
        expct[idx] = np.exp(X @ b) * duan
    d["expected"] = expct
    d["crash"] = (d["amount"] < ratio * d["expected"]).astype(float)
    # 보완 라벨 (사후 추가, 탐색적. classification.label_alt): 칸마다 평상시 날의 (실제 / 기준값) 비율 중 하위 quantile 값보다 낮은 날
    alt = get(cfg, "classification.label_alt")
    assert alt["method"] == "normal_day_ratio_quantile"
    d["ratio"] = d["amount"] / d["expected"]
    cut = d[d["normal"]].groupby("cell")["ratio"].quantile(alt["quantile"])
    d["crash_alt"] = (d["ratio"] < d["cell"].map(cut)).astype(float)
    return d


def m4_design(cfg: dict, d: pd.DataFrame, cal_X: pd.DataFrame, weather: bool = True) -> tuple[np.ndarray, list[str], np.ndarray]:
    """M4 설계 행렬: 1 + 달력 + 업종 + 연령 [+ 이상기상 + 이상기상 × 소분류 + 이상기상 × 연령순번].
    반환: (X, 열 이름, 달력 열 여부)."""
    assert get(cfg, "classification.model") == "logistic" and get(cfg, "classification.unit") == "industry_age"
    Cd = cal_X.loc[d["day_idx"].to_numpy()].reset_index(drop=True)
    parts = [pd.DataFrame({"const": np.ones(len(d))}), Cd,
             pd.get_dummies(d["industry"], prefix="ind", drop_first=True).astype(float).reset_index(drop=True),
             pd.get_dummies(d["age"], prefix="age", drop_first=True).astype(float).reset_index(drop=True)]
    if weather:
        E = list(model_events(cfg))
        parts.append(d[E].reset_index(drop=True).astype(float))
        groups = sorted(d["industry_group"].unique())[1:]            # 첫 소분류가 기준
        inter = {}
        for term in get(cfg, "classification.interactions"):
            ev, by = term.split(":")
            if by == "group":
                for gname in groups:
                    inter[f"{ev}:g{gname}"] = d[ev].to_numpy(float) * d["industry_group"].eq(gname).to_numpy()
            elif by == "age_order":
                inter[f"{ev}:age_order"] = d[ev].to_numpy(float) * d["age_order"].to_numpy(float)
            else:
                raise ValueError(term)
        parts.append(pd.DataFrame(inter))
    X = pd.concat(parts, axis=1)
    is_cal = np.isin(X.columns, cal_X.columns)
    return X.to_numpy(float), list(X.columns), is_cal


def _logit_fit(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    import statsmodels.api as sm
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(sm.GLM(y, X, family=sm.families.Binomial()).fit(maxiter=100).params)


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """평균 정밀도 (PR 곡선 아래 넓이의 계단 합). 같은 점수는 한 문턱으로 묶는다."""
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last]
    prec = tp / (last + 1)
    rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def m4_cv(cfg: dict, d: pd.DataFrame, cal_X: pd.DataFrame, block: str = "week", label: str = "crash") -> pd.DataFrame:
    """지역마다 주 하나씩 빼고 M4(날씨 포함)와 비교 기준(날씨 항 뺌)을 맞춰 뺀 주의 급감 확률을 예측한다.
    학습에 없는 달력 항이 필요한 시험 행은 예측하지 않는다. 학습에서 모두 0인 다른 열은 뺀다(효과 0)."""
    assert get(cfg, "classification.metric") == "average_precision"
    out = []
    for r, q in d.groupby("region"):
        q = q.reset_index(drop=True)
        wk = q[block].to_numpy()
        y = q[label].to_numpy()
        res = q[["region", "cell", "industry", "industry_group", "age", "day_idx", "week", "heat", "rain", label]].copy()
        for name, weather in (("p_m4", True), ("p_base", False)):
            X, _, is_cal = m4_design(cfg, q, cal_X, weather)
            p = np.full(len(q), np.nan)
            for w in np.unique(wk):
                tr, te = wk != w, np.flatnonzero(wk == w)
                keep = X[tr].any(axis=0)
                te = te[~(X[te][:, ~keep & is_cal] != 0).any(axis=1)]
                b = _logit_fit(y[tr], X[tr][:, keep])
                p[te] = 1 / (1 + np.exp(-(X[te][:, keep] @ b)))
            res[name] = p
        out.append(res)
    return pd.concat(out, ignore_index=True)


def m4_scores(cfg: dict, cv: pd.DataFrame, label: str = "crash") -> pd.DataFrame:
    """지역마다 두 모형이 모두 예측한 행의 평균 정밀도와 급감일 비율. 전체 날(주 지표)과 이상기상일(참고)."""
    ev = get(cfg, "evaluation.event_days")
    rows = []
    for r, q in cv.groupby("region"):
        q = q[q[["p_m4", "p_base"]].notna().all(axis=1)]
        for part, m in (("전체 날", np.full(len(q), True)), ("이상기상일", q[ev].astype(bool).any(axis=1).to_numpy())):
            qq = q[m]
            rows.append({"label": label, "region": r, "days": part, "n": len(qq), "crash_rate": float(qq[label].mean()),
                         "ap_m4": average_precision(qq[label].to_numpy(), qq["p_m4"].to_numpy()),
                         "ap_base": average_precision(qq[label].to_numpy(), qq["p_base"].to_numpy()),
                         "n_unpredictable": int(cv.loc[cv["region"].eq(r), ["p_m4", "p_base"]].isna().any(axis=1).sum())})
    return pd.DataFrame(rows)


def m4_group_probs(cfg: dict, d: pd.DataFrame, cal_X: pd.DataFrame, label: str = "crash") -> tuple[pd.DataFrame, pd.DataFrame]:
    """전체 기간으로 M4를 맞춘 뒤, 소분류 × 연령대마다 폭염일(강수일)의 평균 급감 확률과, 같은 날에서 폭염(강수) 항을 0으로 둔 확률.
    강수는 강수일과 강한 비를 함께 0으로 둔다. 반환: (확률 표, 계수 표)."""
    out, coefs = [], []
    zero = {"heat": ["heat"], "rain": ["rain", "rain_strong"]}
    for r, q in d.groupby("region"):
        q = q.reset_index(drop=True)
        X, names, _ = m4_design(cfg, q, cal_X, True)
        keep = X.any(axis=0)
        b = np.zeros(X.shape[1])
        b[keep] = _logit_fit(q[label].to_numpy(), X[:, keep])
        coefs.append(pd.DataFrame({"label": label, "region": r, "term": names, "coef": b, "used": keep}))
        p = 1 / (1 + np.exp(-(X @ b)))
        for ev, zs in zero.items():
            cols = [i for i, n in enumerate(names) if n in zs or n.split(":")[0] in zs]
            X0 = X.copy()
            X0[:, cols] = 0.0
            p0 = 1 / (1 + np.exp(-(X0 @ b)))
            on = q[ev].to_numpy() > 0
            t = pd.DataFrame({"industry_group": q["industry_group"], "age": q["age"], "p": p, "p0": p0, "crash": q[label]})[on]
            g = t.groupby(["industry_group", "age"]).agg(n=("p", "size"), p_event=("p", "mean"), p_no_event=("p0", "mean"),
                                                        crash_rate=("crash", "mean")).reset_index()
            out.append(g.assign(label=label, region=r, event=ev, diff=g["p_event"] - g["p_no_event"]))
    return pd.concat(out, ignore_index=True), pd.concat(coefs, ignore_index=True)


# ==============================================================================================================
# 12. 민감도 분석 (preregistration.md 8절). 모든 결과는 탐색적이고, 채택 규칙에 넣지 않는다
#   설정마다 메인 설정에서 한 항목만 바꿔(settings.md 민감도 목록) 다시 계산한다
#   - 효과표: 지역 × 업종 칸 M2·M3와 KSIC 소분류 효과 (연령대 칸은 계산 시간 때문에 뺀다)
#   - 가설 검정 39개: p값과 방향만 (판정 없음). 6시간 구간 검정(N4·N5)의 구간 이상기상은 time_unit_slot6h 정의 그대로
#   - 성능평가: M0~M3 블록 교차검증. M3 벌점은 칸마다 전체 자료로 한 번 고른 값으로 고정 (계산 시간 때문, preregistration.md 6절·10절)
#     메인 설정도 같은 방식으로 한 번 더 계산해 비교 기준으로 쓴다
#   - time_unit_slot6h: 이상기상과 매출을 6시간 구간으로 보는 설정이라 효과표만 계산하고(지역 × 업종 × 구간 칸),
#     구간 매출 비중으로 가중 평균해 지역 × 업종·소분류 효과로 모은다. 가설 검정과 성능평가는 단위가 달라 비교하지 않는다
#   - model.gam.* 만 바꾸는 설정(GAM 기준 기온)은 효과표만 달라지므로 가설 검정과 성능평가를 다시 계산하지 않는다
# ==============================================================================================================
SENS_EVENTS = ["heat", "rain", "rain_strong", "humid"]


def sens_run(cfg: dict, cal: pd.DataFrame, cfg6: dict, W6, parts=("effects", "tests", "evaluation")) -> dict:
    """설정 하나의 민감도 계산 (일 단위). 반환: effects(칸), groups(소분류), tests(검정 39개), metrics(성능평가), event_days."""
    t0 = time.time()
    W = Weather(cfg, cal)
    P = hyp_panels(cfg, cal, W, cfg6, W6)
    cal_X, cal_Xw = cal_design(cfg, cal), cal_design(cfg, cal, by="week")
    out = {"event_days": P["dx"].groupby("region")[[e for e in SENS_EVENTS if e in P["dx"]]].sum().reset_index()}
    effI, drI = cell_effects(cfg, P["I"], cal_X, heat_reference(cfg, P["dx"], cal), rng_for(cfg, "effects|industry"))
    w = P["rows"].groupby(["region", "industry"], as_index=False)["amount"].sum()
    w["cell"] = w["region"] + "|" + w["industry"]
    ev = [e for e in SENS_EVENTS if e in model_events(cfg)]
    out["effects"], out["groups"] = effI, group_effects(cfg, effI, drI, w, ["region", "industry_group"], ev)
    if "tests" in parts:
        out["tests"] = hyp_all(cfg, P, cal_X, cal_Xw, log=lambda m: None)[0]
    if "evaluation" in parts:
        I = P["I"].copy()
        I["m0"] = m0_predict(cfg, I, normal_days(P["dx"], cal))
        PC = cell_cv(cfg, I, cal_X, alpha_fixed=dict(zip(effI["cell"], effI["gam_alpha"])))
        PC = PC.merge(I[["cell", "day_idx", "m0"]], on=["cell", "day_idx"], how="left")
        out["metrics"] = cv_metrics(cfg, PC, ["m0", "m1", "m2", "m3"])
    out["sec"] = round(time.time() - t0)
    return out


def sens_run_slot(cfg6: dict, cal: pd.DataFrame, W6) -> dict:
    """time_unit_slot6h: 지역 × 업종 × 6시간 구간 칸마다 M2·M3 (구간 기준 이상기상, 기온 곡선 변수 = 구간 최고기온).
    구간 칸 효과를 구간 매출로 가중 평균해 지역 × 업종(industry_level)과 소분류(groups) 효과로 모은다."""
    t0 = time.time()
    E = list(model_events(cfg6))
    fs = W6.flags("slot6h")[["region", "day_idx", "slot_idx"] + E]
    fs = fs.merge(W6.grid("slot6h")[["region", "day_idx", "slot_idx", "temp_main"]], on=["region", "day_idx", "slot_idx"])
    for k in E:
        fs[k] = fs[k].astype(float)
    rows = analysis_rows(cfg6)
    S, _ = long_panel(cfg6, cal, get(cfg6, "card.cell_keys")["industry"], fs, rows, unit="slot6h")
    cal_X = cal_design(cfg6, cal)
    eff, dr = cell_effects(cfg6, S, cal_X, heat_reference(cfg6, fs, cal), rng_for(cfg6, "effects|industry_slot"))
    w = S.groupby("cell", as_index=False)["amount"].sum()
    ev = [e for e in SENS_EVENTS if e in E]
    ind = group_effects(cfg6, eff, dr, w, ["region", "industry"], ev)
    grp = group_effects(cfg6, eff, dr, w, ["region", "industry_group"], ev)
    fd = fs.groupby(["region", "day_idx"])[[e for e in SENS_EVENTS if e in fs]].max().groupby("region").sum().reset_index()
    return {"effects_slot": eff, "industry_level": ind, "groups": grp, "event_days": fd, "sec": round(time.time() - t0)}


def sens_effect_summary(main: dict, R: dict) -> pd.DataFrame:
    """설정별 효과 요약: 지역 × 이상기상마다 칸 M3 효과의 중앙값, 메인과의 칸 상관, 소분류 중 95% 구간이 0을 넘지 않는 수·메인과 부호가 같은 비율."""
    rows = []
    for name, r in [("main", main)] + list(R.items()):
        if "groups" not in r:                                # 상권 정의 설정 등 효과표를 다시 계산하지 않은 설정
            continue
        if "effects" in r:
            e = r["effects"].melt(id_vars=["cell", "region"], value_vars=[f"m3_{x}" for x in SENS_EVENTS if f"m3_{x}" in r["effects"]],
                                  var_name="event", value_name="effect")
        else:                                                # 6시간 구간 설정: 지역 × 업종으로 모은 값
            e = r["industry_level"].assign(cell=lambda q: q["region"] + "|" + q["industry"], event=lambda q: "m3_" + q["event"])
        e["event"] = e["event"].str[3:]
        m = main["effects"].melt(id_vars=["cell"], value_vars=[f"m3_{x}" for x in SENS_EVENTS], var_name="event", value_name="main")
        m["event"] = m["event"].str[3:]
        e = e.merge(m, on=["cell", "event"], how="left")
        g = r["groups"].merge(main["groups"][["region", "industry_group", "event", "effect"]].rename(columns={"effect": "g_main"}),
                              on=["region", "industry_group", "event"], how="left")
        for (reg, ev), q in e.groupby(["region", "event"]):
            gq = g[g["region"].eq(reg) & g["event"].eq(ev)]
            rows.append({"setting": name, "region": reg, "event": ev, "n_cell": int(q["effect"].notna().sum()),
                         "median_effect": float(q["effect"].median()), "corr_main": float(q["effect"].corr(q["main"])),
                         "groups": len(gq), "groups_ci_excl_0": int(((gq["lo"] > 0) | (gq["hi"] < 0)).sum()),
                         "groups_same_sign": float((np.sign(gq["effect"]) == np.sign(gq["g_main"])).mean()) if len(gq) else np.nan})
    return pd.DataFrame(rows)


def sens_test_summary(main_tests: pd.DataFrame, R: dict) -> pd.DataFrame:
    """검정마다: 메인 추정값·p, 다시 계산한 설정 수(p가 나온 설정만), 그중 메인과 방향이 같고 p < 0.05인 설정 수, p의 최소·최대
    (사전 등록 4.1절 보고 항목)."""
    long = pd.concat([r["tests"].assign(setting=n) for n, r in R.items() if "tests" in r], ignore_index=True)
    m = main_tests[["test", "region", "est", "p"]].rename(columns={"est": "est_main", "p": "p_main"})
    long = long.merge(m, on=["test", "region"])
    long["keep"] = (np.sign(long["est"]) == np.sign(long["est_main"])) & (long["p"] < 0.05)
    s = long.groupby(["test", "region"]).agg(n_settings=("p", "count"), n_same_sign_p05=("keep", "sum"),
                                             p_min=("p", "min"), p_max=("p", "max")).reset_index()
    return m.merge(s, on=["test", "region"], how="left")


def sens_metric_summary(main: dict, R: dict) -> pd.DataFrame:
    """설정별 성능평가 주 지표(이상기상일 오차)와 가장 나은 모형."""
    rows = []
    for name, r in [("main", main)] + list(R.items()):
        if "metrics" not in r:
            continue
        for _, q in r["metrics"].iterrows():
            e = {m: q[f"{m}_event"] for m in ["m0", "m1", "m2", "m3"]}
            rows.append({"setting": name, "region": q["region"], **{f"{m}_event": v for m, v in e.items()},
                         "best": min(e, key=e.get), "n_common_event": q["n_common_event"]})
    return pd.DataFrame(rows)


# ==============================================================================================================
# 13. 상권 추정 (preregistration.md 9절, settings.md market_area·flow). 모든 상권 값은 추정이고 탐색적이다
#   1) 배분 묶음: 카드 업종 → 묶음 (KSIC 소분류, 471만 세 묶음). 짝이 되는 점포가 없는 업종은 뺀다
#   2) 상권 추정 매출 = Σ_묶음 (지역 묶음 매출 × 상권의 몫). 몫 = 점포 비중과 유동인구 비중을 α로 섞은 값 (2026-10-11. 그전에는 점포 비중만)
#   3) 연령 비중: 지역 묶음 카드 연령 비중 × (상권 유동인구 연령 비중 ÷ 지역 유동인구 연령 비중), 20대 이상
#   4) 취약도(감소율 %) = Σ 추정 매출 비중 × 연령 비중 × 묶음·연령 M3 효과. 95% 구간은 칸 효과 추출값을 같은 가중치로 모음
#   5) 금액 = 상권 추정 일평균 매출 × 감소율, 범위 = 감소율 구간 × 점포당 매출 변동 폭
#   6) 날마다: 상권 추정 매출(실제 기반 배분)과 "이상기상이 없었다면" 매출(M3 반사실, 사전 등록 5절)
# ==============================================================================================================
MARKET_AGES = ["20대", "30대", "40대", "50대", "60대 이상"]


def market_bundle_map(cfg: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """카드 업종 → 배분 묶음 (industry, industry_group, bundle). 짝이 되는 점포가 없는 업종은 bundle이 빈 값."""
    assert get(cfg, "market_area.allocation") in ("store_count_within_bundle", "store_and_flow_alpha")
    m = rows.groupby("industry")["industry_group"].first().reset_index()
    split = {i: b for b, v in get(cfg, "market_area.split_bundles").items() for i in v["industries"]}
    no_store = set(get(cfg, "market_area.no_store_card_industries"))
    assert no_store <= set(m["industry"]) and set(split) <= set(m["industry"])
    m["bundle"] = [("" if i in no_store else split.get(i, g)) for i, g in zip(m["industry"], m["industry_group"])]
    return m


def market_store_bundles(cfg: dict, stores: pd.DataFrame) -> pd.DataFrame:
    """점포(main_snapshot) → 배분 묶음. 나눈 소분류(471)는 store_codes로, 나머지는 KSIC 소분류로. exclude_store_codes 점포와
    분석 소분류가 아닌 점포는 bundle이 빈 값."""
    s = stores[stores["snapshot"].eq(get(cfg, "market_area.main_snapshot"))].copy()
    sb = get(cfg, "market_area.split_bundles")
    code2b = {c: b for b, v in sb.items() for c in v["store_codes"]}
    split_groups = {b.split("-")[0] for b in sb}
    ok = s["ksic_group"].isin(get(cfg, "ksic.analysis_groups")) & ~s["ksic11"].isin(get(cfg, "market_area.exclude_store_codes"))
    s["bundle"] = np.where(~ok, "", np.where(s["ksic_group"].isin(split_groups), s["ksic11"].map(code2b).fillna(""), s["ksic_group"]))
    return s


def market_composition(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, stores_b: pd.DataFrame, mstores: pd.DataFrame,
                       markets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """상권 × 묶음 점포 수, 몫(share), 추정 매출(7~12월 합계, 신한카드 결제 기준). 반환: (상권 × 묶음 표, 지역 × 묶음 표).
    몫 = 지역 묶음 매출 가운데 이 상권에 가는 비율. market_area.allocation이 store_count_within_bundle이면 상권 점포 수 ÷ 지역 점포 수,
    store_and_flow_alpha면 유동인구 비중을 섞은 값이다 (alpha_composition. 2026-10-11)."""
    r = rows.merge(bmap[["industry", "bundle"]], on="industry")
    r = r[r["bundle"].ne("")]
    S = r.groupby(["region", "bundle"])["amount"].sum().rename("region_sales")
    # 배분할 카드 업종이 없는 점포 묶음(예: 591 영화 제작사. 카드 영화/공연은 짝이 없어 뺌)은 쓰지 않는다
    stores_b = stores_b[stores_b["bundle"].isin(set(bmap["bundle"]) - {""})]
    N = stores_b.groupby(["region", "bundle"]).size().rename("region_stores")
    reg = pd.concat([S, N], axis=1).fillna(0).reset_index()
    reg["per_store"] = reg["region_sales"] / reg["region_stores"].where(reg["region_stores"] > 0)
    snap = get(cfg, "market_area.main_snapshot")
    ms = mstores[mstores["snapshot"].eq(snap)][["상가업소번호", "market_id"]]
    st = stores_b[stores_b["bundle"].ne("")].merge(ms, on="상가업소번호")
    n = st.groupby(["market_id", "region", "bundle"]).size().rename("n_store").reset_index()
    mk = markets[markets["snapshot"].eq(snap)][["market_id", "region"]]
    comp = mk.merge(n, on=["market_id", "region"], how="left").merge(reg, on=["region", "bundle"], how="left")
    comp = comp[comp["bundle"].notna()]
    comp["share"] = (comp["n_store"] / comp["region_stores"].where(comp["region_stores"] > 0)).fillna(0)
    comp["est_sales"] = comp["n_store"] * comp["per_store"].fillna(0)
    if get(cfg, "market_area.allocation") == "store_and_flow_alpha":
        comp = alpha_composition(cfg, comp, reg, rows, bmap, markets[markets["snapshot"].eq(snap)])
    return comp, reg


# ---- 상권 배분 가중치 α (2026-10-11에 experiments/allocation_alpha에서 옮김. settings.md allocation_alpha)
#   구·시 매출을 단위(상권 또는 행정동)에 나눌 때 점포 비중 p와 유동인구 비중 q를 섞는다: w = α·p + (1 − α)·q
#   α는 경기 9개 시의 행정동 실제 매출로 검증해 업종마다 고른 값이다 (code/allocation/validate_gyeonggi.py)
ALLOCATION_DIR = "allocation"                     # dataset/results/allocation/ (code/allocation/의 스크립트가 만든다)
ALPHA_VALIDATION_DIR = "경기_검증"
_FLOW_WEEKDAY_CACHE = {}


def store_and_flow_shares(store_count: np.ndarray, usual_flow: np.ndarray, rules: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """점포 비중 p와 유동인구 비중 q. 경기 검증(행정동)과 강남·춘천 적용(상권, 행정동)이 이 함수 하나를 쓴다.

    store_count [단위, 업종] 점포 수, usual_flow [단위, 날] 평소 유동인구, rules = settings.md allocation_alpha.flow_share
    반환: p [단위, 업종], q [단위, 업종, 날], q를 만들 수 있었는지 [업종, 날]
    """
    assert rules["only_units_with_stores"] is True
    assert rules["no_store_in_region"] == {"p": "equal", "q": "all_units"}
    n_units = len(store_count)

    # 그 업종 점포가 지역에 하나도 없으면 p는 모든 단위에 똑같이 나눈다
    stores_total = store_count.sum(axis=0)
    industry_has_store = stores_total > 0
    safe_stores_total = np.where(industry_has_store, stores_total, 1)        # 0으로 나누지 않게
    store_share = np.where(industry_has_store, store_count / safe_stores_total, 1.0 / n_units)

    # q는 그 업종 점포가 있는 단위끼리만 계산한다. 점포가 없는 단위는 사람이 많아도 0
    unit_is_counted = np.where(industry_has_store, store_count > 0, True)
    flow_counted = usual_flow[:, None, :] * unit_is_counted[:, :, None]
    flow_total = flow_counted.sum(axis=0, keepdims=True)
    safe_flow_total = np.where(flow_total > 0, flow_total, 1)
    flow_share = np.where(flow_total > 0, flow_counted / safe_flow_total, 0.0)
    flow_ok = flow_total[0] > 0
    return store_share, flow_share, flow_ok


def allocation_result(*parts: str):
    """α 검증 스크립트가 만든 결과 파일의 경로 (dataset/results/allocation/…)."""
    return paths()["results_dir"].joinpath(ALLOCATION_DIR, *parts)


def allocation_alpha_table(cfg: dict) -> pd.DataFrame:
    """경기 검증이 고른 업종별 α. 한 줄 = 공통 업종 하나(ksic_group = 바탕이 되는 KSIC 소분류), alpha_used = 쓰는 값.
    code/allocation/validate_gyeonggi.py가 만든 알파_업종별.csv를 읽는다. 맨 아래 "모든 업종" 줄은 뺀다."""
    path = allocation_result(ALPHA_VALIDATION_DIR, "알파_업종별.csv")
    if not path.exists():
        raise FileNotFoundError(f"{path} 가 없습니다. 먼저 α 검증을 돌리세요: python run_all.py (또는 code/allocation/의 스크립트를 순서대로)")
    table = pd.read_csv(path, dtype={"ksic_group": str})
    table = table[table["ksic_group"].notna()].reset_index(drop=True)
    assert table["alpha_used"].between(0, 1).all() and table["ksic_group"].is_unique
    return table


def flow_weekday_points(cfg: dict) -> pd.DataFrame:
    """강남·춘천의 요일별 유동인구 (SK텔레콤 요일별 파일. 달마다 격자점 × 요일의 값이 하나). 원자료 01의 압축 안에서 바로 읽는다.
    반환: month(YYYYMM), region, x, y, dow(0 = 월요일), pop. 완전히 같은 행은 한 번만 쓴다 (settings.md flow.dedup)."""
    raw_path = paths()["raw"]["card"]
    if str(raw_path) in _FLOW_WEEKDAY_CACHE:
        return _FLOW_WEEKDAY_CACHE[str(raw_path)]
    from pathlib import Path as _Path
    from common import zip_files
    assert get(cfg, "flow.dedup") == "drop_exact_duplicate_rows"
    rules = get(cfg, "allocation_alpha.gangnam_chuncheon")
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


def unit_weekday_flow(cfg: dict, units: pd.DataFrame, flow_points: pd.DataFrame) -> pd.Series:
    """단위(상권 또는 행정동) × 달 × 요일의 유동인구. 격자점이 단위 안에 있으면 그 단위의 것으로 본다 (settings.md flow.overlay).
    units: market_id, region, geometry_wkt. 반환: (market_id, month, dow) → 인구수 합."""
    from shapely import wkt as _wkt
    assert get(cfg, "flow.overlay") == "point_in_market"
    crs = get(cfg, "market_area.crs")
    xy = flow_points[["region", "x", "y"]].drop_duplicates()
    points_geo = gpd.GeoDataFrame(xy, geometry=gpd.points_from_xy(xy["x"], xy["y"]), crs=crs)
    units_geo = gpd.GeoDataFrame(units[["market_id", "region"]].copy(), geometry=units["geometry_wkt"].map(_wkt.loads), crs=crs)
    joined = gpd.sjoin(points_geo, units_geo, predicate="within")
    joined = joined[joined["region_left"].eq(joined["region_right"])]         # 같은 지역끼리만
    point_to_unit = joined.rename(columns={"region_left": "region"})[["region", "x", "y", "market_id"]]
    point_to_unit = point_to_unit.drop_duplicates(["region", "x", "y"])       # 경계선 위의 점은 한 단위에만 넣는다
    inside = flow_points.merge(point_to_unit, on=["region", "x", "y"])
    return inside.groupby(["market_id", "month", "dow"])["pop"].sum()


def alpha_composition(cfg: dict, comp: pd.DataFrame, reg: pd.DataFrame, rows: pd.DataFrame, bmap: pd.DataFrame,
                      units: pd.DataFrame) -> pd.DataFrame:
    """단위 × 묶음의 몫(share)을 점포 비중과 유동인구 비중을 섞은 값으로 바꾼다 (market_area.allocation = store_and_flow_alpha).

    두 단계로 나눈다 (settings.md allocation_alpha.gangnam_chuncheon.stages).
      1) 단위 전체의 몫 = 그 묶음 점포 가운데 단위 안에 있는 비중 (α를 쓰지 않는다. 상권이면 상권 밖 점포의 몫이 빠진다)
      2) 단위끼리는 날마다 w = α·p + (1 − α)·q. p = 단위 점포 수 ÷ 단위 안 점포 수, q = 그 묶음 점포가 있는 단위끼리의 유동인구 비중
    몫은 단위 × 묶음마다 하나로 둔다: 날마다의 w를 그 묶음의 지역 일별 매출로 가중 평균한다 (allocation_alpha.unit_share).
    α는 묶음의 KSIC 소분류로 찾고, α가 없는 묶음은 점포 비중만 쓴다 (α = 1, allocation_alpha.bundles_without_alpha).
    반환: comp와 같은 줄. share·est_sales가 새 값이고 share_h1·est_sales_h1(점포 비중만 쓴 값), alpha, inside_share 열이 더 있다.
    """
    rules = get(cfg, "allocation_alpha")
    assert rules["unit_share"] == "sales_weighted_period_mean" and rules["bundles_without_alpha"] == "store_share_only"
    assert rules["gangnam_chuncheon"]["stages"] == "inside_share_by_stores_then_alpha_within_markets"
    assert rules["gangnam_chuncheon"]["no_flow"] == "use_p"
    alpha_by_group = allocation_alpha_table(cfg).set_index("ksic_group")["alpha_used"].to_dict()
    cal = calendar_build(cfg)
    day_month = cal["date"].dt.strftime("%Y%m").tolist()
    day_dow = cal["date"].dt.dayofweek.tolist()
    flow_points = flow_weekday_points(cfg)
    assert sorted(set(day_month)) == sorted(flow_points["month"].unique()), "유동인구의 달이 분석 기간의 달과 다르다"
    unit_flow = unit_weekday_flow(cfg, units, flow_points)

    # 지역 × 묶음 × 날 매출 (몫을 평균할 때의 가중치)
    daily = rows.merge(bmap[["industry", "bundle"]], on="industry")
    daily = daily[daily["bundle"].ne("")].merge(cal[["date", "day_idx"]], on="date")
    daily = daily.groupby(["region", "bundle", "day_idx"])["amount"].sum()

    parts = []
    for region, region_comp in comp.groupby("region", sort=False):
        unit_ids = list(units.loc[units["region"].eq(region), "market_id"])
        bundles = sorted(region_comp["bundle"].unique())
        region_table = reg[reg["region"].eq(region)].set_index("bundle").reindex(bundles)
        # [단위, 묶음] 점포 수
        store_count = region_comp.pivot(index="market_id", columns="bundle", values="n_store")
        store_count = store_count.reindex(index=unit_ids, columns=bundles).fillna(0).to_numpy(float)
        inside_share = store_count.sum(axis=0) / region_table["region_stores"].to_numpy(float)      # 1단계
        # [단위, 날] 평소 유동인구: 그 달 그 요일의 값
        usual_flow = np.array([[unit_flow.get((unit_id, month, dow), 0.0) for month, dow in zip(day_month, day_dow)]
                               for unit_id in unit_ids])
        store_share, flow_share, flow_ok = store_and_flow_shares(store_count, usual_flow, rules["flow_share"])
        alpha = np.array([alpha_by_group.get(bundle.split("-")[0], 1.0) for bundle in bundles])
        mixed = alpha[None, :, None] * store_share[:, :, None] + (1 - alpha[None, :, None]) * flow_share
        weight = np.where(flow_ok[None], mixed, store_share[:, :, None])                            # [단위, 묶음, 날]. 2단계
        # [묶음, 날] 지역 매출로 가중 평균한 몫 하나
        bundle_sales = daily.loc[region].unstack("day_idx").reindex(index=bundles, columns=cal["day_idx"]).fillna(0).to_numpy(float)
        sales_total = bundle_sales.sum(axis=1)
        safe_total = np.where(sales_total > 0, sales_total, 1)
        mean_weight = np.where(sales_total[None, :] > 0, (weight * bundle_sales[None]).sum(axis=2) / safe_total[None, :], store_share)
        share = inside_share[None, :] * mean_weight                                                # [단위, 묶음]
        assert np.allclose(share.sum(axis=0), inside_share), f"{region}: 단위 몫의 합이 단위 전체의 몫과 다르다"

        unit_position = {unit_id: position for position, unit_id in enumerate(unit_ids)}
        bundle_position = {bundle: position for position, bundle in enumerate(bundles)}
        updated = region_comp.copy()
        row_units = updated["market_id"].map(unit_position).to_numpy()
        row_bundles = updated["bundle"].map(bundle_position).to_numpy()
        updated["share_h1"] = updated["share"]
        updated["est_sales_h1"] = updated["est_sales"]
        updated["alpha"] = alpha[row_bundles]
        updated["inside_share"] = inside_share[row_bundles]
        updated["share"] = share[row_units, row_bundles]
        updated["est_sales"] = updated["region_sales"] * updated["share"]
        parts.append(updated)
    result = pd.concat(parts).loc[comp.index]
    # 묶음마다 단위에 간 매출의 합은 점포 비중만 쓴 때와 같다 (단위 전체의 몫은 α를 쓰지 않으므로)
    totals = result.groupby(["region", "bundle"])[["est_sales", "est_sales_h1"]].sum()
    assert np.allclose(totals["est_sales"], totals["est_sales_h1"]), "α를 섞은 뒤 묶음 합계가 달라졌다"
    return result


def market_flow_ratio(cfg: dict, markets: pd.DataFrame, flow: pd.DataFrame) -> pd.DataFrame:
    """상권마다 유동인구 연령 비중 ÷ 지역 유동인구 연령 비중 (20대 이상, 7~12월 합계). 격자점이 상권 안에 있으면 그 상권 (flow.overlay).
    반환: market_id, region, age, ratio, n_points (격자점이 없는 상권은 ratio 1, n_points 0)."""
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
    """상권 × 묶음 × 연령 가중치 w = 상권 묶음 추정 매출 비중 × 연령 비중 (flow.age_correction). correct=False면 지역 카드 연령 그대로.
    반환: market_id, region, bundle, age, w (상권 안에서 합 1)."""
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


def _cell_pct(p_tab: pd.DataFrame, draws: dict, cell: str, evs: list[str]):
    """칸 하나의 효과(%)와 추출값: 여러 항(예: 강수일 + 강한 비)이면 log 효과를 더한 뒤 %로 바꾼다. 없으면 None."""
    if cell not in p_tab.index or any((cell, e) not in draws or pd.isna(p_tab.loc[cell, f"m3_{e}"]) for e in evs):
        return None
    point = (np.prod([1 + p_tab.loc[cell, f"m3_{e}"] / 100 for e in evs]) - 1) * 100
    return point, (np.exp(np.sum([draws[(cell, e)] for e in evs], axis=0)) - 1) * 100


def bundle_age_effects(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, effI: pd.DataFrame, drI: dict, effIA: pd.DataFrame,
                       drIA: dict, scen: dict) -> tuple[pd.DataFrame, dict]:
    """묶음 × 연령 효과(%): 묶음 안 업종의 칸 M3 효과를 지역 매출(업종 × 연령)로 가중 평균. 지역 × 업종 × 연령대 칸이 없으면
    지역 × 업종 칸 효과를 쓰고, 둘 다 없으면 그 업종은 뺀다(coverage에 표시).
    scen: {이름: [이상기상 항]} (market_area.scenarios). 항이 여럿이면 칸마다 log 효과를 더한다(예: 강수일 + 강한 비).
    반환: (표: region, bundle, age, event, effect, coverage, n_industry), 추출값 {(region, bundle, age, event): % 효과 1,000개}."""
    r = rows[rows["age"].isin(MARKET_AGES)].merge(bmap[["industry", "bundle"]], on="industry")
    r = r[r["bundle"].ne("")]
    wt = r.groupby(["region", "bundle", "age", "industry"])["amount"].sum().reset_index()
    pIA, pI = effIA.set_index("cell"), effI.set_index("cell")
    out, draws = [], {}
    for (reg, b, a), q in wt.groupby(["region", "bundle", "age"]):
        for name, evs in scen.items():
            ws, pts, drs = [], [], []
            for ind, amt in zip(q["industry"], q["amount"]):
                x = _cell_pct(pIA, drIA, f"{reg}|{ind}|{a}", evs) or _cell_pct(pI, drI, f"{reg}|{ind}", evs)
                if x is None:
                    continue
                pts.append(x[0]); drs.append(x[1])
                ws.append(float(amt))                          # 실수로 (Windows numpy는 정수 목록을 32비트로 더해 넘칠 수 있음)
            if not ws:
                continue
            w = np.array(ws) / np.sum(ws)
            draws[(reg, b, a, name)] = w @ np.stack(drs)
            out.append({"region": reg, "bundle": b, "age": a, "event": name, "effect": float(w @ np.array(pts)),
                        "coverage": float(np.sum(ws) / q["amount"].astype(float).sum()), "n_industry": len(ws)})
    return pd.DataFrame(out), draws


def filter_effects(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, effI: pd.DataFrame, drI: dict, effIA: pd.DataFrame,
                   drIA: dict, scen: dict, other: str) -> pd.DataFrame:
    """웹페이지 탭 1 필터용 지역 효과(%): 지역 × 웹 업종 묶음(전체 포함) × 연령대(전체 포함) × 이상기상.
    웹 업종 묶음 = 배분 묶음, 상권 추정에서 뺀 업종은 other 한 묶음. "전체" 연령은 지역 × 업종 칸(모든 연령)을 업종 매출로,
    연령대는 지역 × 업종 × 연령대 칸(없으면 지역 × 업종 칸)을 업종 × 연령 매출로 가중 평균. 95% 구간은 추출값을 같은 가중치로 모음.
    scen: {이름: [이상기상 항]} (항이 여럿이면 칸마다 log 효과를 더함)."""
    g = rows.merge(bmap[["industry", "bundle"]], on="industry")
    g["wg"] = g["bundle"].replace("", other)
    pIA, pI = effIA.set_index("cell"), effI.set_index("cell")
    out = []
    for reg, q in g.groupby("region"):
        for grp in ["전체"] + sorted(q["wg"].unique()):
            qg = q if grp == "전체" else q[q["wg"].eq(grp)]
            for age in ["전체"] + MARKET_AGES:
                if age == "전체":
                    wt = qg.groupby("industry")["amount"].sum()
                    cells = [(f"{reg}|{i}", None) for i in wt.index]
                else:
                    wt = qg[qg["age"].eq(age)].groupby("industry")["amount"].sum()
                    cells = [(f"{reg}|{i}|{age}", f"{reg}|{i}") for i in wt.index]
                for ev, evs in scen.items():
                    ws, pts, drs = [], [], []
                    for (c1, c2), amt in zip(cells, wt.to_numpy()):
                        x = _cell_pct(pIA, drIA, c1, evs) if c2 else _cell_pct(pI, drI, c1, evs)
                        if x is None and c2:
                            x = _cell_pct(pI, drI, c2, evs)
                        if x is None:
                            continue
                        pts.append(x[0]); drs.append(x[1]); ws.append(float(amt))
                    if not ws:
                        continue
                    w = np.array(ws) / np.sum(ws)
                    d = w @ np.stack(drs)
                    out.append({"region": reg, "group": grp, "age": age, "event": ev, "effect": float(w @ np.array(pts)),
                                "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
                                "coverage": float(np.sum(ws) / wt.astype(float).sum())})
    return pd.DataFrame(out)


def market_rates(cfg: dict, W: pd.DataFrame, eff: pd.DataFrame, draws: dict, events: list[str]) -> pd.DataFrame:
    """상권 감소율(%) = Σ w × 묶음·연령 효과 ÷ Σ w (효과가 있는 칸만). 95% 구간은 추출값을 같은 가중치로 모음.
    covered = 효과가 있는 가중치 비중 (상권 추정 매출 중 효과로 설명되는 비중)."""
    ci = get(cfg, "market_area.amount_range")["effect_ci"]
    lo_q, hi_q = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    out = []
    for ev in events:
        e = eff[eff["event"].eq(ev)][["region", "bundle", "age", "effect"]]
        x = W.merge(e, on=["region", "bundle", "age"], how="left")
        for (m, reg), q in x.groupby(["market_id", "region"]):
            k = q[q["effect"].notna()]
            wk = k["w"].to_numpy() / k["w"].sum()
            D = np.stack([draws[(reg, b, a, ev)] for b, a in zip(k["bundle"], k["age"])])
            d = wk @ D
            out.append({"market_id": m, "region": reg, "event": ev, "rate": float(wk @ k["effect"].to_numpy()),
                        "lo": float(np.percentile(d, lo_q)), "hi": float(np.percentile(d, hi_q)), "covered": float(k["w"].sum())})
    R = pd.DataFrame(out)
    vul = get(cfg, "market_area.vulnerability")
    assert vul["grade_within"] == "region"
    R["grade"] = R.groupby(["region", "event"])["rate"].transform(lambda s: pd.qcut(s.rank(method="first"), vul["grades"], labels=False) + 1)
    R["rank"] = R.groupby(["region", "event"])["rate"].rank(method="first").astype(int)
    return R


def per_store_band(cfg: dict, stores: pd.DataFrame) -> tuple[tuple[float, float], pd.DataFrame]:
    """점포당 매출 변동 폭 (market_area.amount_range): 강남 행정동마다 04 추정매출 ÷ 06 점포 수를 강남 전체 점포당 매출로 나눈 비율의
    분위(점포 수 가중, band_pairs 업종을 모아서). 반환: ((하한, 상한), 행정동 × 업종 표)."""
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
    """상권 이상기상일 하루 매출 변화(원) = 상권 추정 일평균 매출 × 감소율. 범위 = {감소율 구간} × {점포당 매출 변동 폭} 조합의 최소~최대.
    기간 합계 = 하루 값 × 그 지역 이상기상일 수. 모두 추정, 신한카드 결제 기준, 상권에 배분할 수 있는 매출 기준."""
    daily = (comp.groupby(["market_id", "region"])["est_sales"].sum() / n_days).rename("est_daily").reset_index()
    A = R.merge(daily, on=["market_id", "region"]).merge(event_days, on=["region", "event"])
    A["change_day"] = A["est_daily"] * A["rate"] / 100
    combos = np.stack([A["est_daily"] * b * r / 100 for b in band for r in (A["lo"], A["hi"])], axis=1)
    A["change_day_lo"], A["change_day_hi"] = combos.min(axis=1), combos.max(axis=1)
    for c in ("change_day", "change_day_lo", "change_day_hi"):
        A[c.replace("day", "period")] = A[c] * A["n_event_days"]
    return A


def cell_counterfactual(cfg: dict, df: pd.DataFrame, cal_X: pd.DataFrame, t_ref: dict) -> pd.DataFrame:
    """칸(지역 × 업종)마다 M3를 전체 기간으로 맞춰(effects와 같은 벌점 선택) 날마다 모형 값과 반사실 값을 금액으로 돌려준다 (사전 등록 5절).
    반사실: 폭염일의 기온을 T_기준으로, 강수일·강한 비·고습도 항을 0으로 (한파는 통제 변수라 그대로). log → 금액은 Duan 보정.
    반환: cell, region, industry, day_idx, amount(실제), fit, cf."""
    from statsmodels.gam.api import GLMGam, BSplines
    assert get(cfg, "model.gam.heat_effect_reference") == "non_heat_jul_aug_median"
    wx3 = [e for e in model_events(cfg) if e != "heat"]
    zero = [e for e in wx3 if get(cfg, f"weather.episode.events.{e}.role") != "control"]
    g = get(cfg, "model.gam")
    out = []
    for cell, sub in df.groupby("cell", sort=True):
        fit_rows = sub["y"].notna().to_numpy()
        ev_c = [e for e in wx3 if sub.loc[fit_rows, e].to_numpy().any()]
        C = cal_X.loc[sub["day_idx"].to_numpy()]
        keep = C.to_numpy()[fit_rows].any(axis=0)
        X = np.column_stack([np.ones(len(sub)), C.to_numpy()[:, keep], sub[ev_c].to_numpy(float)])
        T = sub[["temp_main"]].to_numpy(float)
        bs = BSplines(T[fit_rows], df=[g["spline_df"]], degree=[g["spline_degree"]])
        y = sub["y"].to_numpy()[fit_rows]
        m = GLMGam(y, exog=X[fit_rows], smoother=bs)
        m.scale, m.scaletype = None, None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            alpha = m.select_penweight(criterion=g["penalty_select"], method=g["penalty_optimizer"], disp=False)[0]
            par = np.asarray(GLMGam(y, exog=X[fit_rows], smoother=bs, alpha=alpha).fit().params)
        k = X.shape[1]
        lo, hi = T[fit_rows].min(), T[fit_rows].max()
        Tc = np.clip(T, lo, hi)                                   # 학습 범위 밖 기온(매출 0인 날만 해당)은 끝값으로
        pred = X @ par[:k] + bs.transform(Tc) @ par[k:]
        duan = float(np.mean(np.exp(y - pred[fit_rows])))
        Xc = X.copy()
        for e in zero:
            if e in ev_c:
                Xc[:, 1 + int(keep.sum()) + ev_c.index(e)] = 0.0
        Tcf = np.where(sub[["heat"]].to_numpy() > 0, t_ref[sub["region"].iloc[0]], Tc)
        pcf = Xc @ par[:k] + bs.transform(np.clip(Tcf, lo, hi)) @ par[k:]
        out.append(pd.DataFrame({"cell": cell, "region": sub["region"].iloc[0], "industry": sub["industry"].iloc[0],
                                 "day_idx": sub["day_idx"].to_numpy(), "amount": sub["amount"].to_numpy(),
                                 "fit": np.exp(pred) * duan, "cf": np.exp(pcf) * duan}))
    return pd.concat(out, ignore_index=True)


def market_daily(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, comp: pd.DataFrame, cf: pd.DataFrame, cal: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """날마다 지역·상권 매출선. 지역: 실제, 모형(칸 예측 + 뺀 칸 실제), 반사실(칸 반사실 + 뺀 칸 실제).
    상권: 묶음마다 상권의 몫(comp의 share) × 지역 묶음 일별 값 (실제·반사실). 반환: (지역 표, 상권 표)."""
    d = rows.merge(cal[["date", "day_idx"]], on="date").groupby(["region", "industry", "day_idx"])["amount"].sum().reset_index()
    x = d.merge(cf[["region", "industry", "day_idx", "fit", "cf"]], on=["region", "industry", "day_idx"], how="left")
    x["fit"], x["cf"] = x["fit"].fillna(x["amount"]), x["cf"].fillna(x["amount"])     # 뺀 칸(빈 날이 많은 칸)은 실제 그대로
    reg_line = x.groupby(["region", "day_idx"])[["amount", "fit", "cf"]].sum().reset_index()
    xb = x.merge(bmap[["industry", "bundle"]], on="industry")
    xb = xb[xb["bundle"].ne("")].groupby(["region", "bundle", "day_idx"])[["amount", "cf"]].sum().reset_index()
    sh = comp[["market_id", "region", "bundle", "share"]]
    mk = sh.merge(xb, on=["region", "bundle"])
    mk["amount"], mk["cf"] = mk["amount"] * mk["share"], mk["cf"] * mk["share"]
    mk_line = mk.groupby(["market_id", "region", "day_idx"])[["amount", "cf"]].sum().reset_index()
    return reg_line.merge(cal[["day_idx", "date"]], on="day_idx"), mk_line.merge(cal[["day_idx", "date"]], on="day_idx")


def market_crash(W: pd.DataFrame, GP: pd.DataFrame, bmap: pd.DataFrame) -> pd.DataFrame:
    """참고 지표: 상권의 이상기상일 급감 확률 증가(%p) = Σ w × (소분류 × 연령 급감 확률 증가). 분류 모델의 날씨 상호작용이
    소분류 단위라 471 세 묶음은 같은 값(471)을 쓴다."""
    g = W.copy()
    g["industry_group"] = g["bundle"].str.split("-").str[0]
    x = g.merge(GP[["region", "industry_group", "age", "event", "diff"]], on=["region", "industry_group", "age"])
    x["wd"] = x["w"] * x["diff"]
    t = x.groupby(["market_id", "region", "event"]).agg(wd=("wd", "sum"), w=("w", "sum")).reset_index()
    t["crash_diff_pp"] = t["wd"] / t["w"] * 100
    return t[["market_id", "region", "event", "crash_diff_pp"]]


# ==============================================================================================================
# 14. 상권 정의 목록과 웹페이지 내보내기
#   상권 정의 목록: 메인(settings.md market_area.method = greedy_cluster, 밀집 중심) 하나 (2026-10-05 팀 결정)
#   웹페이지 데이터: 분석 결과(dataset/results)와 전처리 결과를 웹페이지 데이터 파일 하나(web/data/data.js)로 모은다.
#     브라우저에서 모형을 계산하지 않는다. 브라우저는 이 값을 보여 주고, 상권 × 업종 묶음 × 연령대를 고를 때만
#     "상권 점포 비중 × 지역 일별 매출 × 연령 보정 계수"를 곱한다 (13 노트북의 배분 규칙과 같음).
#     금액 단위는 만 원(반올림). 비율은 %. 상권 값은 모두 추정
# ==============================================================================================================
# 분석 결과 폴더 (dataset/results 아래, 노트북 이름과 같음)
# 5단계 판의 노트북 순서: 1 EDA·명제(01~03) → 2 가설(04) → 3 검정(05·06) → 4 채택(07) → 5 모형(08~10) → 점검(11) → 활용(12~14)
RESULT_DIRS = {"data": "01_자료_살펴보기", "weather": "02_이상기상_정의", "propositions": "03_분석_명제",
               "hypotheses": "04_가설_세우기", "tests": "05_가설_검정_대회", "tests_gg": "06_가설_검정_경기", "adoption": "07_채택",
               "effects": "08_효과_모형", "evaluation": "09_예측_성능", "classification": "10_매출_급감일_분류",
               "sensitivity": "11_기준을_바꿔도_같은가", "market_def": "12_상권_정의", "market": "13_상권_취약도와_피해_추정",
               "web": "14_웹페이지_데이터_만들기"}
METHOD_KR = {"greedy_cluster": "밀집 중심"}   # 상권 정의의 이름 (2026-10-05부터 밀집 중심 하나)
WEB_EVENT_KR = {"heat": "폭염일", "rain": "강수일", "rain_strong": "강한 비 추가", "rain_with_strong": "강수일 + 강한 비", "humid": "고습도일"}
WEB_OTHER = "상권 추정 제외 업종"


def rpath(key: str, name: str):
    """분석 결과 파일 경로: dataset/results/<노트북 폴더>/<name>. key는 RESULT_DIRS의 키."""
    return paths()["results_dir"] / RESULT_DIRS[key] / name


def market_definitions(cfg: dict) -> dict:
    """상권 정의 목록 {"main": {cfg, label, desc, main}}. 2026-10-05 팀 결정으로 밀집 중심(greedy_cluster) 하나다.
    (그전에는 민감도 목록의 상권 정의 설정을 비교용으로 더했다. 민감도 목록에 market_area.* 설정이 다시 생기면 오류로 알린다)"""
    m = get(cfg, "market_area.method")
    assert m == "greedy_cluster", m
    assert not any(k.startswith("market_area.") for s in sensitivity().values() for k in s["overrides"]), "민감도 목록에 상권 정의 설정이 있음"
    g = get(cfg, "market_area.greedy")
    ms = " · ".join(f"{r} {v}" for r, v in get(cfg, "market_area.min_stores").items())
    desc = (f"생활밀착 점포 밀집도의 봉우리를 중심으로 정하고, 주변 점포를 {g['max_radius_m']}m 안의 가장 가까운 중심에 묶어 "
            f"점포가 {ms}개 이상인 군집을 상권으로 봄")
    return {"main": {"cfg": cfg, "label": METHOD_KR[m], "desc": desc, "main": True}}


def _jsonable(x):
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
    d = df[cols] if cols else df
    d = d.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(digits)
    return _jsonable(d.to_dict("records"))


def web_group_names(cfg: dict, bmap: pd.DataFrame) -> dict:
    """웹 업종 묶음 이름: 소분류 코드 → "코드 이름", 471 묶음 → "471 종합 소매업: 편의점" 식, 제외 업종 묶음."""
    names = get(cfg, "ksic.groups")
    out = {}
    for b in sorted(set(bmap["bundle"]) - {""}):
        code = b.split("-")[0]
        out[b] = f"{code} {names[code]}" + (f": {b.split('-', 1)[1]}" if "-" in b else "")
    out[WEB_OTHER] = WEB_OTHER + f" (백화점·쇼핑몰 등 {len(get(cfg, 'market_area.no_store_card_industries'))}개)"
    return out


def _web_market_set(cfg: dict, mk: pd.DataFrame, asg: pd.DataFrame, comp: pd.DataFrame, W: pd.DataFrame, V: pd.DataFrame, A: pd.DataFrame,
                    ML: pd.DataFrame, E: pd.DataFrame, cshare: pd.DataFrame, st: pd.DataFrame, n_days: int, label: str, desc: str) -> dict:
    """상권 정의 하나의 웹 묶음: 경계(경위도), 구성(점포 비중·연령 보정 계수), 연령, 취약도, 시나리오 금액, 기여도, 날마다 추정 매출,
    점포 종류 t(2 = 센 점포·상권 안, 1 = 센 점포·상권 밖, 0 = 세지 않는 점포), 요약."""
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
    """상권 정의 하나의 표: 경계·점포 배정(전처리 결과)과 상권 추정 결과(13 노트북). 2026-10-05부터 정의는 메인(밀집 중심) 하나다."""
    assert main, key
    snap = get(cfg, "market_area.main_snapshot")
    mk, ms = processed("markets"), processed("market_stores")
    mk, ms = mk[mk["snapshot"].eq(snap)], ms[ms["snapshot"].eq(snap)]
    rd = lambda k: pd.read_csv(rpath("market", f"{key}/{k}.csv"), **({"dtype": {"bundle": str}} if k in ("composition", "age_weights") else {}))
    return {"markets": mk, "market_stores": ms, **{k: rd(k) for k in ["composition", "age_weights", "vulnerability", "amounts", "market_daily"]}}


def _web_unit_bundle(ub: pd.DataFrame) -> dict:
    """단위 × 묶음 × 시나리오 표를 {단위: {묶음: {시나리오: [변화율 %, 하한, 상한, 하루 변화 만 원, 하한, 상한]}}}로 줄인다."""
    out = {}
    for r in ub.itertuples(index=False):
        out.setdefault(r.market_id, {}).setdefault(r.bundle, {})[r.event] = [
            round(r.rate, 3), round(r.lo, 3), round(r.hi, 3), round(r.change_day / 1e4, 1), round(r.change_day_lo / 1e4, 1), round(r.change_day_hi / 1e4, 1)]
    return out


def _web_direct(cfg: dict, X: dict, cshare: pd.DataFrame) -> tuple[dict, dict]:
    """직접 조정 효과와 곡선 표를 웹 모양으로 (web/DATA_CONTRACT.md).
    direct: ba[지역][묶음][연령] · grp[지역][묶음] = [강수 격자 값마다 [기온 격자 + 기준 기온(마지막) 효과 %]] (강수 단계가 없으면 null),
            cshare[지역][묶음][연령] = 지역 카드 연령 비중 (연령 가중 = 연령 보정 계수 k × cshare).
    curves: lr[지역][묶음] = 곡선 격자 log 비율(강수 없음), band[지역][묶음] = [[비율, 하한, 상한] × 곡선 격자], beta = 강수 log 계수, summ = 강수 효과 요약.
    추정 불가 칸은 키를 두지 않는다."""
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
    """웹페이지 데이터 사전. 읽는 것: dataset/results의 02·04~13 노트북 결과, 전처리 결과(card1, stores06, markets, market_stores),
    행정동 경계(공식 데이터셋 08), 대응 카드(web.response_cards). X = web_extra(cfg)의 결과(행정동 층, 직접 조정 표, 묶음별 프리셋)."""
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
    # ---- 지역 매출선 (실제·모형·이상기상이 없었다면, 09)
    rl = rd("market", "region_daily.csv")
    region_lines = {reg: {k: (q.sort_values("day_idx")[k] / 1e4).round().astype(int).tolist() for k in ["amount", "fit", "cf"]}
                    for reg, q in rl.groupby("region")}
    # ---- 지역 효과 (탭 1·3, 09)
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
    # ---- 상권 묶음: 메인(밀집 중심) 하나. data.js의 market_sets.main (키 모양은 정의가 여럿이던 때와 같음)
    E = rd("market", "bundle_age_effects.csv", dtype={"bundle": str})
    ra = rows[rows["age"].isin(ages)].merge(bmap[["industry", "bundle"]], on="industry")
    cshare = ra.groupby(["region", "bundle", "age"])["amount"].sum()
    cshare = (cshare / cshare.groupby(level=["region", "bundle"]).transform("sum")).rename("c").reset_index()
    sets = {}
    mnames = get(cfg, "web.market_names")                 # 화면 이름 (settings.md web.market_names, 2026-10-03)
    for key, dfn in market_definitions(cfg).items():
        T = market_set_tables(cfg, key, dfn["main"])
        sets[key] = _web_market_set(cfg, T["markets"], T["market_stores"], T["composition"], T["age_weights"], T["vulnerability"],
                                    T["amounts"], T["market_daily"], E, cshare, st, len(cal), mnames.get(key, dfn["label"]), dfn["desc"])
        sets[key]["bundle_rates"] = _web_unit_bundle(X["unit_bundle"][key])
        sets[key].pop("market_daily")          # 날마다 단위 매출은 브라우저가 지역 묶음 매출 × 점포 비중으로 만든다 (쓰는 화면 없음, 2026-10-01 2차)
    # ---- 행정동 층 (웹페이지 개편): 상권과 같은 모양. 날마다 추정 매출선과 점포 종류는 쓰지 않아 넣지 않는다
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
    # 지역 박스(탭 3): 지역 일평균 실제 매출(분석 업종 전체) × 지역 전체 효과
    A = rd("market", "main/amounts.csv")
    region_box = {}
    for reg in regions:
        daily = float(reg_tot[reg] / len(cal))
        region_box[reg] = {}
        for sc in get(cfg, "market_area.scenarios"):
            f_ = FE[FE["region"].eq(reg) & FE["group"].eq("전체") & FE["age"].eq("전체") & FE["event"].eq(sc)].iloc[0]
            nd = int(A.loc[A["region"].eq(reg) & A["event"].eq(sc), "n_event_days"].iloc[0])
            region_box[reg][sc] = {"daily_manwon": round(daily / 1e4, 1), "effect": f_["effect"], "lo": f_["lo"], "hi": f_["hi"],
                                   "change_day_manwon": round(daily * f_["effect"] / 100 / 1e4, 1),
                                   "change_day_lo_manwon": round(daily * f_["lo"] / 100 / 1e4, 1),
                                   "change_day_hi_manwon": round(daily * f_["hi"] / 100 / 1e4, 1), "n_event_days": nd}
    # ---- 방법 페이지 표 (04~07)
    tests = rd("tests", "tests.csv")
    tcols = ["검정", "지역", "가설 항", "방향(요구)", "작동하는 날 수", "효과(%)", "효과 95% 하한(%)", "효과 95% 상한(%)", "추정값", "p", "q (BH)",
             "교차검증 개선", "주 고정효과 점검 통과", "판정"]
    consts = json.loads(rpath("market", "constants.json").read_text(encoding="utf-8"))
    excl = rows.merge(bmap, on=["industry", "industry_group"])
    excl_share = (excl[excl["bundle"].eq("")].groupby("region")["amount"].sum() / reg_tot * 100).round(1).to_dict()
    # 행정동 배분 몫: 행정동 추정 매출 합 ÷ 지역 분석 업종 매출 (나머지 = 짝이 되는 점포가 없는 업종 + 지역에 점포가 없는 묶음)
    dsum = X["dong_comp"].groupby("region")["est_sales"].sum()
    dong_alloc = (dsum / reg_tot * 100).round(2).to_dict()
    nostore = X["dong_region"][(X["dong_region"]["region_stores"] == 0) & (X["dong_region"]["region_sales"] > 0)]
    nostore_share = (nostore.groupby("region")["region_sales"].sum() / reg_tot * 100).reindex(regions).fillna(0).round(2).to_dict()
    mid, cid = get(cfg, "web.model_id"), get(cfg, "web.classifier_id")
    dmy = set(X["dummy_fields"])
    fields = [  # 화면 필드와 모형 이름. 더미로 채운 필드는 model_id = "dummy" (탭마다 배너)
        {"key": "presets", "label": "프리셋 시나리오 결과 (변화율·95% 구간·등급·하루 변화 금액·묶음 기여)", "model_id": mid, "tabs": ["t1", "t2"],
         "source": "13 노트북 (상권), 14 노트북 (행정동·묶음별)"},
        {"key": "crash", "label": "급감 확률 증가 (분류 모델, 보완 라벨)", "model_id": cid, "tabs": ["t1"], "source": "10 노트북 group_probs.csv"},
        {"key": "direct", "label": "직접 조정 효과 (업종 × 연령 칸의 기온 곡선 × 강수 항, 프리셋과 같은 기준)", "model_id": DUMMY_ID if "direct" in dmy else mid,
         "tabs": ["t1", "t2"], "source": "14 노트북 (13 노트북과 같은 사양으로 칸 계수를 다시 얻어 기온·강수 격자에서 계산)"},
        {"key": "curves", "label": "업종 반응 곡선·강수 효과, 날짜로 보기 시나리오 비율", "model_id": DUMMY_ID if "curves" in dmy else mid, "tabs": ["t3", "t4"],
         "source": "14 노트북 (지역 × 업종 묶음 칸, 13 노트북과 같은 사양)"},
        {"key": "region_fit", "label": "지역 매출선 M3 적합값", "model_id": mid, "tabs": ["t3"], "source": "13 노트북 region_daily.csv"},
        {"key": "filter_effects", "label": "지역 효과 (업종 묶음별)", "model_id": mid, "tabs": ["t2"], "source": "13 노트북 filter_effects.csv"},
        {"key": "cv", "label": "예측 성능 비교 (기준·다중선형회귀·HGAM·XGBoost·LightGBM), 날씨 기여, 경기 떼어 둔 해",
         "model_id": get(cfg, "web.performance_id"), "tabs": ["t3", "t5"],
         "source": "09 노트북 model_summary.csv, 11 노트북 weather_contribution.csv·holdout_vs_cv.csv"},
    ]
    model_tables = modeling.web_tables(cfg, rd)           # 팀 모델링(09·11 노트북)의 결과를 웹 표로 바꾼 것 (2026-10-11)
    groups_all = [k for k in gnames]
    return _jsonable({
        "meta": {"period": [days[0], days[-1]], "snapshot": snap, "n_days": len(days), "unit": "만 원",
                 "amount_unit_note": "금액 단위는 신한카드 데이터 레이아웃 문서에 적혀 있지 않아 확인되지 않았습니다 (원으로 가정)",
                 "event_kr": WEB_EVENT_KR, "scenarios": list(get(cfg, "market_area.scenarios")), "preset_order": get(cfg, "web.preset_order"),
                 "vulnerability_events": get(cfg, "market_area.vulnerability")["events"], "grades": get(cfg, "market_area.vulnerability")["grades"],
                 "per_store_band": consts["per_store_band"], "t_ref": consts["t_ref"], "excluded_share_pct": excl_share,
                 "dong_alloc_pct": dong_alloc, "dong_nostore_share_pct": nostore_share,
                 "min_stores": get(cfg, "market_area.min_stores"), "market_method": get(cfg, "market_area.method"),
                 "greedy": get(cfg, "market_area.greedy"), "market_note": market_algorithm_note(cfg), "model_id": mid, "classifier_id": cid, "fields": fields,
                 "dummy_fields": sorted(dmy), "generator": "notebooks/14_웹페이지_데이터_만들기.ipynb (5단계 판), code/analysis.py web_extra·web_data",
                 "direct_missing_cells": X["direct_missing_cells"], "effect_ci": get(cfg, "market_area.amount_range")["effect_ci"],
                 "direct_spec_diff_pp": X["direct_spec_diff_pp"], "curve_spec_diff_pp": X["curve_spec_diff_pp"],
                 "date_view": get(cfg, "web.date_view")},
        "days": days, "regions": regions, "bounds": bounds, "ages": ages,
        "groups": [{"id": k, "name": v, "market": k != WEB_OTHER} for k, v in gnames.items()],
        "weather": weather, "region_daily": region_daily, "region_lines": region_lines,
        "filter_effects": _records(FE, ["region", "group", "age", "event", "effect", "lo", "hi"]),
        "region_geo": region_geo, "region_box": region_box, "stores": stores, "stations": web_stations(cfg), "market_sets": sets, "default_set": "main",
        "dong_set": dong, "direct": direct, "curves": curves, "response_cards": read_response_cards(cfg, groups_all),
        "tests": _records(tests[tcols]),
        "classification": _records(rd("classification", "cv_scores.csv")),
        # 예측 성능 비교, 날씨 기여, 경기 떼어 둔 해 (09·11 노트북). 2026-10-11 전에는 metrics·n11·sens_tests·sens_effects·sens_metrics였다
        # 소수 여섯째 자리까지 둔다: 넷째 자리에서 한 번 반올림한 값을 화면이 다시 반올림하면 노트북의 표와 끝자리가 달라질 수 있다
        "model_scores": _records(model_tables["model_scores"], digits=6),
        "weather_contribution": _records(model_tables["weather_contribution"], digits=6),
        "holdout_scores": _records(model_tables["holdout_scores"], digits=6),
        "modeling_meta": model_tables["meta"],
    })


def web_stations(cfg: dict) -> dict:
    """지하철·철도역 위치 (공식 데이터셋 15, OpenStreetMap 2025-12-31) → {지역: [{name, lon, lat, n}]}. 모든 지도에 표시 (2026-10-03).
    OpenStreetMap은 같은 역을 노선·승강장마다 따로 찍으므로, 이름이 같고 web.stations.merge_same_name_m 안에 있는 점을 하나로 합쳐 평균 위치에 둔다.
    n = 합친 점 수. 자료가 있는 지역은 강남·춘천뿐이다(경기 9개 시는 없음)."""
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
    """window.WEB_DATA = {...}; 파일로 쓴다 (파일을 브라우저로 바로 열어도 읽히도록 JSON 대신 스크립트)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.write_text("window.WEB_DATA = " + txt + ";\n", encoding="utf-8")
    return path


# ----------------------------------------------------------------------------- 상권 정의 설명 (웹 탭 5, 2026-10-05)
#   2026-10-03~10-04의 탭 6(상권 정의 비교)과 그 데이터(web/data/compare/)는 2026-10-05 팀 결정으로 상권 정의를 밀집 중심 하나로 정하면서 뺐다
#   (코드는 팀 내부 작업 기록 market_greedy_main_2026-10-05/before/code/analysis.py의 web_compare_all·market_algorithm_notes)
def market_algorithm_note(cfg: dict) -> dict:
    """웹 탭 5의 상권 정의 설명 {name, idea, steps, pros, cons, repro, data}. 값은 settings.md에서 읽는다."""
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


# ----------------------------------------------------------------------------- 웹페이지 개편 (2026-10-01)
#   모형 사양은 바꾸지 않는다. 새로 만드는 것은 세 가지다.
#   1) 행정동 층: 상권 결과를 합치지 않고, 행정동 안의 모든 생활밀착 점포로 지역 매출을 따로 배분한다 (상권 추정과 같은 함수)
#   2) 직접 조정 표: M3를 cell_effects와 같은 사양으로 지역 × 웹 업종 묶음 칸에 다시 맞춰, 기온 곡선과 강수 항으로 비율을 만든다
#   3) 단위 × 묶음 프리셋: 상권·행정동마다 업종 묶음 하나의 시나리오 변화율(묶음 × 연령 효과를 단위의 연령 가중으로 모음)
#   값을 얻지 못한 필드만 더미(make_dummy_*)로 채우고 model_id = "dummy"를 붙인다 (settings.md web.dummy)
WEB_ALL = "전체"
DUMMY_ID = "dummy"


def dong_units(cfg: dict, stores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """행정동 층의 단위: 공식 데이터셋 08 경계에서 분석 지역 행정동만 뽑아 상권 표와 같은 모양으로 만든다.
    반환: (단위 표: market_id, region, snapshot, name, adm_cd2, n_store, area_m2, geometry_wkt[market_area.crs, web.dong.simplify_m로 단순화]),
          점포 배정: 상가업소번호, market_id, snapshot, counted). 점포 행정동코드(8자리) = 경계 adm_cd2(10자리)의 앞 8자리."""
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


def unit_bundle_rates(cfg: dict, W: pd.DataFrame, E: pd.DataFrame, draws: dict, events: list[str], comp: pd.DataFrame,
                      band: tuple[float, float], n_days: int) -> pd.DataFrame:
    """단위(상권·행정동) × 업종 묶음 × 시나리오: 변화율(%) = Σ_연령 v × 묶음·연령 효과 (v = 단위의 묶음 안 연령 가중, 합 1, 효과가 있는 연령만).
    95% 구간은 추출값을 같은 가중치로 모음 (market_rates와 같은 근사). 하루 변화(원) = 단위 묶음 추정 일평균 매출 × 변화율,
    범위 = {구간} × {점포당 매출 변동 폭} 조합의 최소~최대 (market_amounts와 같은 규칙)."""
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
            d = wk @ np.stack([draws[(reg, b, a, ev)] for a in q["age"]])
            rate = float(wk @ q["effect"].to_numpy())
            lo, hi = float(np.percentile(d, lo_q)), float(np.percentile(d, hi_q))
            est = float(daily.get((m, b), 0.0))
            combos = [est * f * r / 100 for f in band for r in (lo, hi)]
            out.append({"market_id": m, "region": reg, "bundle": b, "event": ev, "rate": rate, "lo": lo, "hi": hi, "est_daily": est,
                        "change_day": est * rate / 100, "change_day_lo": min(combos), "change_day_hi": max(combos)})
    return pd.DataFrame(out)


def web_bundle_panel(cfg: dict, cal: pd.DataFrame, dx: pd.DataFrame, rows: pd.DataFrame, bmap: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """지역 × 웹 업종 묶음 칸의 긴 표 (long_panel과 같은 규칙: y = log 금액, 빈 날이 많은 칸은 뺌).
    웹 업종 묶음 = 배분 묶음 + 상권 추정 제외 업종 묶음(WEB_OTHER) + 전체(WEB_ALL, 분석 업종 모두). 칸 이름 = '지역|묶음'."""
    r = rows.merge(bmap[["industry", "bundle"]], on="industry")
    r["wg"] = r["bundle"].replace("", WEB_OTHER)
    r = pd.concat([r, r.assign(wg=WEB_ALL)], ignore_index=True)
    return long_panel(cfg, cal, ["region", "wg"], dx, r)


def m3_cell_fit(cfg: dict, sub: pd.DataFrame, cal_X: pd.DataFrame) -> dict:
    """칸 하나에 주 모형 M3를 cell_effects와 같은 사양으로 맞춘다 (같은 설계 행렬, 3차 B-스플라인, GCV 벌점 선택, y가 있는 날만).
    반환: 계수(par), 공분산(cov, GLMGam이 내주는 값 그대로 = 자기상관 반영 안 함), 항 이름, 선형 항 수(k), 스플라인(bs), 학습 기온 범위."""
    from statsmodels.gam.api import GLMGam, BSplines
    sub = sub[sub["y"].notna()]
    wx = list(model_events(cfg))
    ev_c = [e for e in wx if sub[e].to_numpy().any()]
    ev3_c = [e for e in wx if e != "heat" and e in ev_c]
    X3, names3 = _cell_X(sub, cal_X, ev3_c)
    g = get(cfg, "model.gam")
    T = sub[["temp_main"]].to_numpy(float)
    y = sub["y"].to_numpy()
    bs = BSplines(T, df=[g["spline_df"]], degree=[g["spline_degree"]])
    m = GLMGam(y, exog=X3, smoother=bs)
    m.scale, m.scaletype = None, None                          # cell_effects와 같은 우회
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alpha = m.select_penweight(criterion=g["penalty_select"], method=g["penalty_optimizer"], disp=False)[0]
        fit = GLMGam(y, exog=X3, smoother=bs, alpha=alpha).fit()
    return {"par": np.asarray(fit.params), "cov": np.asarray(fit.cov_params()), "names": names3, "k": X3.shape[1], "bs": bs,
            "tmin": float(T.min()), "tmax": float(T.max()), "alpha": float(np.ravel(alpha)[0]), "n": len(sub)}


RAIN_TERMS = {"none": [], "rain": ["rain"], "rain_with_strong": ["rain", "rain_strong"]}   # 강수 단계 → M3 강수 항 (weather.episode.events 이름)


def rain_level(cfg: dict, mmh: float) -> str:
    """1시간 최대 강수량(mm/h) → 지금 모형의 강수 단계 (web.direct.rain_to_terms). M3의 강수 항은 이벤트(0/1)형이라 세 단계뿐이다."""
    t = get(cfg, "web.direct.rain_to_terms")
    return "rain_with_strong" if mmh >= t["rain_strong"] else "rain" if mmh >= t["rain"] else "none"


def web_direct_refs(cfg: dict, dx: pd.DataFrame, cal: pd.DataFrame, Wx) -> dict:
    """직접 조정(탭 1·2)과 날짜로 보기(탭 4)의 기준값 (settings.md web.direct):
    기온 격자(추가 점 포함), 곡선 격자(탭 3·4), 기준 기온(= 프리셋 폭염 효과의 기준 model.gam.heat_effect_reference),
    2025년 관측 최고기온(곡선이 멈추는 끝값), 강수 격자와 강수 단계, 강수 격자 값 이상인 날 수(1시간 최대 강수량 기준)."""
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


def _curve_eval(cfg: dict, f: dict, temps: np.ndarray, t0: float, z: float | None = None) -> dict:
    """맞춘 칸(m3_cell_fit 결과)에서 강수 단계마다 log 비율 = f(t) − f(t0) + 강수 항 계수 합과 (z를 주면) 표준오차를 계산한다.
    t는 칸의 학습 기온 범위 안으로 자른다(끝값에서 멈춤, cell_counterfactual과 같은 규칙). t0는 자르지 않는다(cell_effects의 폭염 효과와 같음).
    강수 단계에 필요한 항이 칸에 없으면(그 칸에 그 이벤트 날이 없음) 그 단계는 빈 값."""
    par, cov, k, bs = f["par"], f["cov"], f["k"], f["bs"]
    B = bs.transform(np.clip(temps, f["tmin"], f["tmax"])[:, None]) - bs.transform(np.array([[t0]]))[0]
    out = {}
    for lev, evs in RAIN_TERMS.items():
        if not all(e in f["names"] for e in evs):
            continue
        L = np.zeros((len(temps), len(par)))
        L[:, k:] = B
        for e in evs:
            L[:, f["names"].index(e)] += 1.0
        est = L @ par
        out[lev] = (est, np.sqrt(np.einsum("ij,jk,ik->i", L, cov, L)) if z is not None else None)
    return out


def cell_curve_effects(cfg: dict, df: pd.DataFrame, cal_X: pd.DataFrame, refs: dict, deadline: float | None = None) -> tuple[dict, pd.DataFrame]:
    """직접 조정용 칸 효과: 칸(업종 또는 업종 × 연령)마다 M3를 cell_effects와 같은 사양으로 맞춰(m3_cell_fit, 저장된 계수가 없어 같은 사양으로 다시 얻음)
    기온 격자 + 기준 기온(마지막 한 칸) × 강수 단계의 칸 효과(%) = exp(log 비율) − 1을 만든다.
    반환: ({칸: {단계: 배열}}, 점검표: 칸마다 강수일·강한 비 계수 %, cell_effects의 m3_rain·m3_rain_strong과 같아야 함)."""
    out, chk = {}, []
    for cell, sub in df[df["y"].notna()].groupby("cell", sort=True):
        if deadline is not None and time.time() > deadline:
            raise TimeoutError("직접 조정 칸 효과: 시간 한도를 넘김")
        reg = sub["region"].iloc[0]
        f = m3_cell_fit(cfg, sub, cal_X)
        t0 = refs["base_temp"][reg]
        ev = _curve_eval(cfg, f, np.r_[refs["grid"], t0], t0)
        out[cell] = {lev: (np.exp(est) - 1) * 100 for lev, (est, _) in ev.items()}
        c = {"cell": cell}
        for e in ("rain", "rain_strong"):
            c[e] = (np.exp(f["par"][f["names"].index(e)]) - 1) * 100 if e in f["names"] else np.nan
        chk.append(c)
    return out, pd.DataFrame(chk)


def direct_bundle_age(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, CI: dict, CIA: dict) -> dict:
    """묶음 × 연령 직접 조정 효과(%): bundle_age_effects와 같은 가중(지역 매출)과 같은 대체 규칙(업종 × 연령 칸이 없으면 업종 칸,
    둘 다 없으면 그 업종을 뺌)으로 칸 효과를 모은다. 강수 단계마다 효과가 있는 칸만 모은다(프리셋과 같음). 반환 {(지역, 묶음, 연령): {단계: 배열}}."""
    r = rows[rows["age"].isin(MARKET_AGES)].merge(bmap[["industry", "bundle"]], on="industry")
    r = r[r["bundle"].ne("")]
    wt = r.groupby(["region", "bundle", "age", "industry"])["amount"].sum().reset_index()
    out = {}
    for (reg, b, a), q in wt.groupby(["region", "bundle", "age"]):
        res = {}
        for lev in RAIN_TERMS:
            ws, arrs = [], []
            for ind, amt in zip(q["industry"], q["amount"]):
                x = CIA.get(f"{reg}|{ind}|{a}", {}).get(lev)
                if x is None:
                    x = CI.get(f"{reg}|{ind}", {}).get(lev)
                if x is None:
                    continue
                ws.append(float(amt)); arrs.append(x)
            if ws:
                res[lev] = (np.array(ws) / np.sum(ws)) @ np.stack(arrs)
        if res:
            out[(reg, b, a)] = res
    return out


def direct_region_groups(cfg: dict, rows: pd.DataFrame, bmap: pd.DataFrame, CI: dict) -> dict:
    """지역 × 웹 업종 묶음(전체 포함) 직접 조정 효과(%): filter_effects의 "전체" 연령과 같은 가중(업종 매출, 업종 칸)으로 모은다.
    반환 {(지역, 묶음): {단계: 배열}}."""
    g = rows.merge(bmap[["industry", "bundle"]], on="industry")
    g["wg"] = g["bundle"].replace("", WEB_OTHER)
    out = {}
    for reg, q in g.groupby("region"):
        for grp in [WEB_ALL] + sorted(q["wg"].unique()):
            wt = (q if grp == WEB_ALL else q[q["wg"].eq(grp)]).groupby("industry")["amount"].sum()
            res = {}
            for lev in RAIN_TERMS:
                ws, arrs = [], []
                for ind, amt in wt.items():
                    x = CI.get(f"{reg}|{ind}", {}).get(lev)
                    if x is not None:
                        ws.append(float(amt)); arrs.append(x)
                if ws:
                    res[lev] = (np.array(ws) / np.sum(ws)) @ np.stack(arrs)
            if res:
                out[(reg, grp)] = res
    return out


def web_curve_table(cfg: dict, df: pd.DataFrame, cal_X: pd.DataFrame, refs: dict, deadline: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """탭 3·4의 지역 × 웹 업종 묶음 곡선 표: 곡선 격자 + 기준 기온(마지막 한 줄) × 강수 단계 → 비율, 하한, 상한.
    비율 = exp(f(t) − f(기준 기온) + 강수 항 계수 합), 구간은 M3 공분산 그대로(자기상관 반영 안 함). 칸 요약에는 강수일·강한 비·둘을 더한 효과(%)와 구간,
    log 계수(beta_rain, beta_rain_strong), 학습 기온 범위를 둔다. deadline(time.time 기준)을 넘기면 멈춘다."""
    z = stats.norm.ppf((1 + get(cfg, "market_area.amount_range")["effect_ci"]) / 2)
    grid = np.array(refs["curve_grid"])
    rows_, summ = [], []
    for cell, sub in df[df["y"].notna()].groupby("cell", sort=True):
        if deadline is not None and time.time() > deadline:
            raise TimeoutError("곡선 표: 시간 한도를 넘김")
        reg, grp = sub["region"].iloc[0], sub["wg"].iloc[0]
        f = m3_cell_fit(cfg, sub, cal_X)
        t0 = refs["base_temp"][reg]
        temps = np.r_[grid, t0]
        for lev, (est, se) in _curve_eval(cfg, f, temps, t0, z).items():
            for i, t in enumerate(temps):
                rows_.append({"region": reg, "group": grp, "temp": float(t), "is_base": i == len(grid), "rain_level": lev,
                              "ratio": np.exp(est[i]), "lo": np.exp(est[i] - z * se[i]), "hi": np.exp(est[i] + z * se[i]),
                              "beyond_fit": bool(t < f["tmin"] or t > f["tmax"]), "model_id": get(cfg, "web.model_id")})
        s = {"region": reg, "group": grp, "n": f["n"], "tmin": f["tmin"], "tmax": f["tmax"], "alpha": f["alpha"]}
        base = _curve_eval(cfg, f, np.array([t0]), t0, z)
        for lev, name in (("rain", "rain"), ("rain_with_strong", "rain_with_strong")):
            if lev in base:
                e_, se = base[lev][0][0], base[lev][1][0]
                s.update({f"{name}_pct": (np.exp(e_) - 1) * 100, f"{name}_lo": (np.exp(e_ - z * se) - 1) * 100, f"{name}_hi": (np.exp(e_ + z * se) - 1) * 100})
        for e in ("rain", "rain_strong"):
            if e in f["names"]:
                j = f["names"].index(e)
                b, se = f["par"][j], np.sqrt(f["cov"][j, j])
                s[f"beta_{e}"] = b
                if e == "rain_strong":
                    s.update({"rain_strong_pct": (np.exp(b) - 1) * 100, "rain_strong_lo": (np.exp(b - z * se) - 1) * 100,
                              "rain_strong_hi": (np.exp(b + z * se) - 1) * 100})
        summ.append(s)
    return pd.DataFrame(rows_), pd.DataFrame(summ)


def _dummy_log_ratio(cfg: dict, t: np.ndarray, t0: float, lev: str) -> np.ndarray:
    dm = get(cfg, "web.dummy")
    step = np.log1p(dm["temp_slope_pct_per_c"] / 100)
    lr = step * (np.maximum(0.0, t - dm["temp_knee"]) - max(0.0, t0 - dm["temp_knee"]))
    if lev in ("rain", "rain_with_strong"):
        lr = lr + np.log1p(dm["rain_pct"] / 100)
    if lev == "rain_with_strong":
        lr = lr + np.log1p(dm["rain_strong_pct"] / 100)
    return lr


def make_dummy_direct(cfg: dict, keys_ba: list, keys_grp: list, refs: dict) -> tuple[dict, dict]:
    """더미 직접 조정 효과 (화면 확인용, 실제 결과 아님): settings.md web.dummy 모양(temp_knee℃ 위 1℃마다 temp_slope_pct_per_c %,
    강수일 rain_pct %, 강한 비 추가 rain_strong_pct %). 반환 (묶음 × 연령, 지역 묶음) = direct_bundle_age·direct_region_groups와 같은 모양."""
    def one(reg):
        t0 = refs["base_temp"][reg]
        t = np.r_[refs["grid"], t0]
        return {lev: (np.exp(_dummy_log_ratio(cfg, t, t0, lev)) - 1) * 100 for lev in RAIN_TERMS}
    return {k: one(k[0]) for k in keys_ba}, {k: one(k[0]) for k in keys_grp}


def make_dummy_curves(cfg: dict, regions: list[str], groups: list[str], refs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """더미 곡선 표와 요약 (화면 확인용, 실제 결과 아님). web_curve_table과 같은 열, 구간은 빈 값, model_id = "dummy"."""
    dm = get(cfg, "web.dummy")
    rows_, summ = [], []
    for reg in regions:
        t0 = refs["base_temp"][reg]
        temps = np.r_[refs["curve_grid"], t0]
        for grp in groups:
            for lev in RAIN_TERMS:
                r = np.exp(_dummy_log_ratio(cfg, temps, t0, lev))
                rows_ += [{"region": reg, "group": grp, "temp": float(t), "is_base": i == len(temps) - 1, "rain_level": lev, "ratio": v,
                           "lo": np.nan, "hi": np.nan, "beyond_fit": False, "model_id": DUMMY_ID} for i, (t, v) in enumerate(zip(temps, r))]
            summ.append({"region": reg, "group": grp, "rain_pct": dm["rain_pct"], "rain_strong_pct": dm["rain_strong_pct"],
                         "rain_with_strong_pct": ((1 + dm["rain_pct"] / 100) * (1 + dm["rain_strong_pct"] / 100) - 1) * 100,
                         "beta_rain": np.log1p(dm["rain_pct"] / 100), "beta_rain_strong": np.log1p(dm["rain_strong_pct"] / 100)})
    return pd.DataFrame(rows_), pd.DataFrame(summ)


def read_response_cards(cfg: dict, groups: list[str]) -> list[dict]:
    """대응 카드 (settings.md web.response_cards, 열 industry_group·title·text·status). 모든 웹 업종 묶음이 한 줄씩 있어야 한다."""
    p = paths()["web_dir"].parent / get(cfg, "web.response_cards")
    c = pd.read_csv(p, dtype=str, encoding="utf-8-sig").fillna("")
    assert list(c.columns) == ["industry_group", "title", "text", "status"], f"대응 카드 열: {list(c.columns)}"
    assert c["industry_group"].is_unique and set(groups) <= set(c["industry_group"]), "대응 카드에 없는 업종 묶음이 있다"
    return c.to_dict("records")


def web_extra(cfg: dict, log=print, time_limit_s: float = 3600, direct_tables: dict | None = None) -> dict:
    """웹페이지에 필요한 계산을 모두 한다 (14 노트북). 앞 노트북 결과(08·10·13)와 전처리 결과를 읽는다.
    1) 칸 효과를 13 노트북과 같은 난수로 다시 구해 묶음 × 연령 효과와 추출값을 만든다 (저장된 bundle_age_effects.csv와 같아야 함)
    2) 행정동 층: 구성, 연령 가중, 취약도(+ 급감 확률 증가), 시나리오 금액
    3) 상권 정의마다와 행정동의 단위 × 묶음 프리셋
    4) 직접 조정 효과 (탭 1·2): 업종 × 연령 칸 곡선을 묶음 × 연령으로 모음 (프리셋과 같은 기준 기온·칸·가중)
    5) 곡선 표 (탭 3·4): 지역 × 웹 업종 묶음 칸 곡선
    4)·5)가 실패하거나 time_limit_s를 넘기면 그 필드만 더미로 채운다.
    direct_tables = {"direct_ba", "direct_grp", "curves", "curve_summary"} 중 준 것은 계산 대신 그 값을 쓴다 (팀원 모형 결과, web/DATA_CONTRACT.md)"""
    t0 = time.time()
    deadline = t0 + time_limit_s
    cal = calendar_build(cfg)
    rows = analysis_rows(cfg)
    bmap = pd.read_csv(rpath("market", "bundles.csv"), dtype={"industry_group": str, "bundle": str}).fillna({"bundle": ""})
    stores = processed("stores06")
    sb = market_store_bundles(cfg, stores)
    Wx = Weather(cfg, cal)
    dx = day_x_table(cfg, Wx, cal)
    cal_X = cal_design(cfg, cal)
    t_ref = heat_reference(cfg, dx, cal)
    ck = get(cfg, "card.cell_keys")
    scen = get(cfg, "market_area.scenarios")
    ev_vul = get(cfg, "market_area.vulnerability")["events"]
    # 1) 칸 효과 (13 노트북과 같은 난수 이름)
    I, _ = long_panel(cfg, cal, ck["industry"], dx, rows)
    IA, _ = long_panel(cfg, cal, ck["industry_age"], dx, rows)
    effI, drI = cell_effects(cfg, I, cal_X, t_ref, rng_for(cfg, "effects|industry"))
    effIA, drIA = cell_effects(cfg, IA, cal_X, t_ref, rng_for(cfg, "effects|industry_age"))
    E, drE = bundle_age_effects(cfg, rows, bmap, effI, drI, effIA, drIA, scen)
    log(f"  칸 효과와 묶음 × 연령 효과: {len(E)}행, {time.time() - t0:.0f}초")
    # 공통 재료: 급감 확률(10 노트북 결과, 보완 라벨), 금액 폭, 시나리오별 이상기상일 수
    GP = pd.read_csv(rpath("classification", "group_probs.csv"), dtype={"industry_group": str})
    GP = GP[GP["label"].eq("crash_alt")]
    consts = json.loads(rpath("market", "constants.json").read_text(encoding="utf-8"))
    band = tuple(consts["per_store_band"])
    ed = pd.concat([dx[evs].gt(0).all(axis=1).groupby(dx["region"]).sum().rename("n_event_days").reset_index().assign(event=name)
                    for name, evs in scen.items()], ignore_index=True)
    n_days = len(cal)
    # 2) 행정동 층 (13 노트북의 상권 추정과 같은 함수, 단위만 행정동)
    mk_d, ms_d = dong_units(cfg, stores)
    comp_d, reg_d = market_composition(cfg, rows, bmap, sb, ms_d, mk_d)
    fr_d = market_flow_ratio(cfg, mk_d, processed("flow_age"))
    W_d = market_age_weights(cfg, rows, bmap, comp_d, fr_d)
    V_d = market_rates(cfg, W_d, E, drE, ev_vul).merge(market_crash(W_d, GP, bmap), on=["market_id", "region", "event"], how="left")
    RS_d = market_rates(cfg, W_d, E, drE, list(scen))
    A_d = market_amounts(cfg, comp_d, RS_d, band, n_days, ed)
    log(f"  행정동 층: 행정동 {len(mk_d)}개, {time.time() - t0:.0f}초")
    # 3) 단위 × 묶음 프리셋 (상권 정의마다 13 노트북 결과의 구성·연령 가중 + 행정동)
    ub = {}
    for key, dfn in market_definitions(cfg).items():
        T = market_set_tables(cfg, key, dfn["main"])
        ub[key] = unit_bundle_rates(cfg, T["age_weights"], E, drE, list(scen), T["composition"], band, n_days)
    ub["dong"] = unit_bundle_rates(cfg, W_d, E, drE, list(scen), comp_d, band, n_days)
    log(f"  단위 × 묶음 프리셋: {sum(len(v) for v in ub.values())}행, {time.time() - t0:.0f}초")
    refs = web_direct_refs(cfg, dx, cal, Wx)
    ext = direct_tables or {}
    dummy_fields = []
    # 4) 직접 조정 효과 (탭 1·2): 프리셋과 같은 업종 × 연령 칸
    keys_ba = sorted({(r, b, a) for r, b, a in E[["region", "bundle", "age"]].itertuples(index=False)})
    groups = sorted(set(bmap["bundle"]) - {""}) + [WEB_OTHER, WEB_ALL]
    regions = list(get(cfg, "weather.stations"))
    keys_grp = [(r, g) for r in regions for g in groups]
    spec_direct = np.nan
    if "direct_ba" in ext:
        DBA, DGR = ext["direct_ba"], ext["direct_grp"]
    else:
        try:
            CI, chkI = cell_curve_effects(cfg, I, cal_X, refs, deadline)
            CIA, chkIA = cell_curve_effects(cfg, IA, cal_X, refs, deadline)
            m = pd.concat([chkI.merge(effI[["cell", "m3_rain", "m3_rain_strong"]], on="cell"),
                           chkIA.merge(effIA[["cell", "m3_rain", "m3_rain_strong"]], on="cell")], ignore_index=True)
            spec_direct = float(np.nanmax(np.abs(np.r_[m["rain"] - m["m3_rain"], m["rain_strong"] - m["m3_rain_strong"]])))
            DBA, DGR = direct_bundle_age(cfg, rows, bmap, CI, CIA), direct_region_groups(cfg, rows, bmap, CI)
        except Exception as e:                                 # 더미 규칙: 값을 얻지 못한 필드만 더미
            log(f"  직접 조정 효과를 만들지 못해 더미로 채움: {type(e).__name__}: {e}")
            DBA, DGR = make_dummy_direct(cfg, keys_ba, keys_grp, refs)
            dummy_fields.append("direct")
    log(f"  직접 조정 효과: 묶음 × 연령 {len(DBA)}개, 지역 묶음 {len(DGR)}개, 칸 계수 차이(최대, %p) {spec_direct}, {time.time() - t0:.0f}초")
    # 5) 곡선 표 (탭 3·4): 지역 × 웹 업종 묶음 칸
    P, dropped = web_bundle_panel(cfg, cal, dx, rows, bmap)
    spec_curve = np.nan
    if "curves" in ext:
        CT, CS = ext["curves"], ext["curve_summary"]
    else:
        try:
            CT, CS = web_curve_table(cfg, P, cal_X, refs, deadline)
            chk, _ = cell_effects(cfg, P, cal_X, t_ref, rng_for(cfg, "web|bundle_check"))
            m = CS.assign(cell=CS["region"] + "|" + CS["group"]).merge(chk[["cell", "m3_rain", "m3_rain_strong"]], on="cell")
            spec_curve = float(np.nanmax(np.abs(np.r_[m["rain_pct"] - m["m3_rain"], m["rain_strong_pct"] - m["m3_rain_strong"]])))
        except Exception as e:
            log(f"  곡선 표를 만들지 못해 더미로 채움: {type(e).__name__}: {e}")
            CT, CS = make_dummy_curves(cfg, regions, groups, refs)
            dummy_fields.append("curves")
    missing_cells = sorted(set(f"{r}|{g}" for r in regions for g in groups) - set(CS["region"] + "|" + CS["group"]))
    log(f"  곡선 표: {len(CT)}행, 칸 {len(CS)}개, 추정 불가 칸 {missing_cells}, cell_effects와 계수 차이(최대, %p) {spec_curve}, {time.time() - t0:.0f}초")
    return {"cal": cal, "rows": rows, "bmap": bmap, "dx": dx, "E": E, "dong_markets": mk_d, "dong_stores": ms_d, "dong_comp": comp_d,
            "dong_region": reg_d, "dong_flow_ratio": fr_d, "dong_age_weights": W_d, "dong_vulnerability": V_d, "dong_amounts": A_d,
            "unit_bundle": ub, "direct_refs": refs, "direct_ba": DBA, "direct_grp": DGR, "curves": CT, "curve_summary": CS,
            "direct_dropped": dropped, "direct_missing_cells": missing_cells, "direct_spec_diff_pp": spec_direct, "curve_spec_diff_pp": spec_curve,
            "dummy_fields": dummy_fields, "event_days": ed, "band": band, "seconds": time.time() - t0}


# ==============================================================================================================
# 15. 경기 자료 (공식 데이터셋 12·13, 5단계 판에서 노트북 11의 준비 코드를 옮김)
#   settings.md gyeonggi 절과 메인 이상기상 기준(weather.episode.events)을 쓴다. 전처리 결과는 preprocess.py 단계 8·9가 만든다
#   gg_weather   날마다 날씨와 이상기상 (전체 기간)       gg_calendar  주 분석 기간 736일의 달력
#   gg_design    달력 더미 (연도 더미 포함)                gg_card      경기 카드 표 읽기 (날짜 형식 맞춤)
#   gg_panel     (시, 업종[, 시간대·연령대]) × 날 분석 칸 (빈 날 0원, 빈 날이 많은 칸 제외, y = log 매출)
# ==============================================================================================================
GG_DAY_TERMS = ["warning_rain", "rain_next", "is_offday", "weak_rain", "heat_offday"]    # 이상기상 밖의 날 단위 항 (0/1)
GG_EXTRA = ["rain_prev", "heat_spell_n", "heat_spell_2plus", "tropical_night", "sunshine_day"]   # 세 번째 확인 검정용 (11.9절)


def gg_weather(cfg: dict) -> pd.DataFrame:
    """경기 8개 시의 날마다 날씨와 이상기상 (2022-01 ~ 2026-03). 전처리 결과 gg_weather_daily에 메인 이상기상 기준을 적용한다.
    추석 3일의 강수는 끈다(메인과 같음). 더하는 열: 이상기상 0/1, any_ev, rain_next(다음 날 강수일), is_holiday, is_offday(토·일·공휴일),
    weak_rain(약한 비: weather.derived.weak_rain_mm), heat_offday(쉬는 날 폭염일)."""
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
    # 대회 가설을 경기에서 검정할 때 쓰는 항 (preregistration.md 11.9절). 정의는 메인 day_indicators·hourly_features와 같다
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
    """경기 주 분석 기간(gyeonggi.period: 2022~2025년 7~12월, 736일)의 달력. 요일, 월, 연도, 공휴일, 추석 연휴·당일 전후 3일, 월말,
    week(월요일 시작 주 번호, 해를 넘어 이어짐)."""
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
    """(달력 더미 cal_X, 연도 더미를 더한 cal_XY). 달력 더미는 메인 cal_design과 같다 (요일·월·공휴일·추석·월말)."""
    cal_X = cal_design(cfg, cal)
    cal_XY = pd.concat([cal_X, pd.get_dummies(cal.set_index("day_idx")["year"], prefix="year", drop_first=True).astype(float)], axis=1)
    return cal_X, cal_XY


def gg_card(name: str, columns: list[str] | None = None, filters=None) -> pd.DataFrame:
    """경기 카드 전처리 표(gg_day_city_ind 등)를 읽고 날짜를 datetime으로 바꾼다. 큰 표는 columns·filters로 줄여 읽는다."""
    import pyarrow.parquet as pq
    d = pq.read_table(paths()["processed_dir"] / f"{name}.parquet", columns=columns, filters=filters).to_pandas()
    d["date"] = pd.to_datetime(d["date"])
    return d


def gg_excluded(cfg: dict) -> list[str]:
    """경기 분석 제외 업종 코드 (사유별 사전을 펼친 목록)."""
    return [c for v in get(cfg, "gyeonggi.industry.exclude").values() for c in v]


def gg_panel(cfg: dict, src: pd.DataFrame, keys: list[str], cal: pd.DataFrame, wm: pd.DataFrame,
             cnt: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """주 분석 기간의 (시, 업종[, 시간대·연령대]) × 날 표와 뺀 칸 표. src 행이 없는 날은 0원(경기 자료는 적은 건수를 가리지 않음).
    매출 0인 날이 card.age.sparse_zero_day_share를 넘는 칸은 뺀다(메인과 같은 기준). y = log(매출), 0원이면 빈 값.
    wm = 주 분석 기간의 gg_weather 행. 붙이는 열: 이상기상, temp_main, rain_sum_day, GG_DAY_TERMS·GG_EXTRA (0/1 실수, sunshine_day는 시간).
    cnt면 건수(cnt)도 더한다 (칸을 빼는 기준은 금액 그대로)."""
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
