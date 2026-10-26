"""예상 피해 규모와 우선 지원 대상 선정 (노트북 10이 부른다).

이상기상의 피해 규모를 구간과 함께 내고, 그 결과로 우선 지원 대상을 1차 지역 × 업종 → 2차 상권 → 3차 상권 안 업종 순서로 고른다.
범위: 기상현상이 매출에 주는 단기 영향만 다룬다. 물가(원가) 경로는 범위에서 뺐다.

- 피해율: 08 노트북과 같은 업종별 HGAM(04 노트북이 저장한 것)을 쓰고, 95% 구간은 04 노트북의 주 단위 블록 부트스트랩 추출값에서 낸다.
- 피해액: 이상기상일의 실제 매출 × (exp(기준 날씨 예측 − 실제 날씨 예측) − 1). 08 노트북 8절의 반사실과 같은 규칙이다.
- 순피해: HGAM에 전날·다음 날 log(1 + 강수량)의 업종 공통 곡선을 더해 경기(2022~2024년)로 맞춰, 강수일 손실 가운데 앞뒤 날에 되돌아오는 몫을 잰다.
- 기대피해: 장기 관측(서울 ASOS 108, 춘천 ASOS 101)으로 하반기 강수일의 평년 빈도와 강수량 분포를 구해 HGAM의 강수 곡선에 넣는다.
- 선정: 1차는 효과의 95% 구간이 0보다 작은 칸의 하반기 기대피해, 2차는 월 임대료 부담률 상승분(임대료가 연결된 상권) 또는 매출 변화율(나머지 상권),
  3차는 상권 매출 변화에 대한 업종 묶음의 기여로 고른다. 2·3차 값은 09 노트북의 웹 데이터와 같은 식이다(analysis.rent_month_table, market_month_change).

근거 표시: [우리 자료] 공식 데이터셋으로 계산, [문헌 인용] 문헌 값 그대로, [문헌 적용] 문헌 값을 우리 지역·업종에 옮겨 계산, [추론] 정성 판단.
모든 결과는 탐색적이고 인과를 뜻하지 않는다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import analysis
import common
import modeling
from common import get

TERM_KR = {"heat": "폭염일", "rain": "강수일", "rain_strong": "강한 비 추가", "rain_with_strong": "강수일 + 강한 비"}


# ==============================================================================================================
# 1. 피해율의 95% 구간: 주 단위 블록 부트스트랩
# ==============================================================================================================
def fit_hgam(cfg: dict, rows: pd.DataFrame, extra_weather: tuple = (), lag_k: int | None = None) -> dict:
    """
    업종별 HGAM을 rows로 새로 맞춤 (앞뒤 날 날씨 같은 업종 공통 곡선을 더할 수 있음)
    입력: cfg 설정(settings.md) / rows 팀 공유 표 행 (지역 × 업종 × 날) / extra_weather 업종 공통 곡선으로 더 넣는 열 이름들 (예: rain_log_prev)
        / lag_k 그 곡선의 기저 크기 (없으면 support.net_damage.lag_k)
    출력: dict {"model": 맞춘 HGAMByIndustry, "scaler": 빈 표준화 표 (HGAM은 원래 단위)}
    알고리즘
    1. lag_k가 없으면 support.net_damage.lag_k를 씀
    2. modeling.hgam 설정과 extra_weather 열마다 (열, lag_k) 곡선으로 HGAMByIndustry를 만들고 rows로 업종마다 맞춤
    3. 빈 scaler와 함께 dict로 돌려줌
    """
    if lag_k is None:
        lag_k = get(cfg, "support.net_damage.lag_k")
    model = modeling.HGAMByIndustry(get(cfg, "modeling.hgam"), extra_smooths=tuple((name, lag_k) for name in extra_weather)).fit(rows)
    return {"model": model, "scaler": modeling.fit_scaler(rows, [])}


def predict(fitted: dict, rows: pd.DataFrame) -> np.ndarray:
    """
    맞춘 모형으로 행마다 log 매출을 예측함
    입력: fitted 맞춘 모형 dict (model, scaler) / rows 팀 공유 표 행 (지역 × 업종 × 날)
    출력: 배열 (행 수,) — 예측 log(1 + 매출)
    알고리즘
    1. scaler를 적용한 행을 model.predict에 넣음
    """
    return fitted["model"].predict(modeling.apply_scaler(rows, fitted["scaler"]))


def _weather_variants(rows: pd.DataFrame, t_ref: dict) -> dict:
    """
    날씨만 바꾼 행 6벌을 만듦 (효과와 날씨 기울기 계산용)
    입력: rows 팀 공유 표 행 (지역 × 업종 × 날) / t_ref 지역별 기준 기온(℃)
    출력: dict {이름: rows와 같은 모양의 표}, 이름 = actual·at_ref·no_rain·one_log·zero_log·plus_one
    알고리즘
    1. actual: 그대로
    2. at_ref: 일최고기온을 그 지역 기준 기온으로
    3. no_rain: 일강수량 0mm (rain_log도 0)
    4. one_log·zero_log: log(1 + 강수량)을 1과 0으로
    5. plus_one: 일최고기온 +1℃
    """
    return {"actual": rows,
            "at_ref": rows.assign(tmax_day=rows["region"].map(t_ref).astype(float)),
            "no_rain": modeling.set_weather(rows, "rain_sum_day", 0.0),
            "one_log": rows.assign(rain_log=1.0),
            "zero_log": rows.assign(rain_log=0.0),
            "plus_one": rows.assign(tmax_day=rows["tmax_day"] + 1.0)}


def _change_frame(rows: pd.DataFrame, parts: dict) -> pd.DataFrame:
    """
    날씨를 바꾼 예측끼리의 차이를 행마다 열로 붙인 표를 만듦
    입력: rows 팀 공유 표 행 (지역 × 업종 × 날) / parts {이름: 행마다 예측 또는 날씨 몫 배열 (행 수,), log}, 이름은 _weather_variants와 같음
    출력: 표 (rows와 같은 행) — 식별·매출·날씨 열 + heat_change·rain_change·rain_coef·temp_coef (log 매출 차이)
    알고리즘
    1. region·industry·ksic_group·cell·date·amount, 이상기상 표시, 일강수량·일최고기온 열만 복사
    2. heat_change = actual − at_ref, rain_change = actual − no_rain
    3. rain_coef = one_log − zero_log, temp_coef = plus_one − actual
    """
    out = rows[["region", "industry", "ksic_group", "cell", "date", "amount", "heat", "rain", "rain_strong", "rain_sum_day", "tmax_day"]].copy()
    out["heat_change"] = parts["actual"] - parts["at_ref"]
    out["rain_change"] = parts["actual"] - parts["no_rain"]
    out["rain_coef"] = parts["one_log"] - parts["zero_log"]
    out["temp_coef"] = parts["plus_one"] - parts["actual"]
    return out


def weather_changes(fitted: dict, rows: pd.DataFrame, t_ref: dict) -> pd.DataFrame:
    """
    행마다 이상기상이 매출에 준 log 변화와 날씨 기울기를 냄 (점추정)
    입력: fitted 맞춘 모형 dict / rows 팀 공유 표 행 (지역 × 업종 × 날) / t_ref 지역별 기준 기온(℃)
    출력: 표 (rows와 같은 행) — heat_change(실제 − 기준 기온 예측), rain_change(실제 − 0mm 예측), rain_coef(log(1 + 강수량) 0 → 1),
        temp_coef(기온 +1℃), 모두 log 매출 차이
    알고리즘
    1. _weather_variants로 날씨만 바꾼 행 6벌을 만듦
    2. 벌마다 predict로 log 매출을 예측함
    3. _change_frame으로 차이를 열로 붙임 (HGAM은 곡선이라 같은 칸도 날마다 값이 다름)
    """
    return _change_frame(rows, {name: predict(fitted, changed) for name, changed in _weather_variants(rows, t_ref).items()})


def weather_change_draws(fitted: dict, rows: pd.DataFrame, t_ref: dict) -> dict:
    """
    부트스트랩 추출값마다 날씨만 바꾼 행의 날씨 몫을 냄
    입력: fitted 맞춘 모형 dict (model에 부트스트랩 계수 있음) / rows 팀 공유 표 행 (지역 × 업종 × 날) / t_ref 지역별 기준 기온(℃)
    출력: dict {이름: 배열 (행 수, 추출 수)} — 날씨 몫(log), 이름은 _weather_variants와 같음
    알고리즘
    1. _weather_variants로 날씨만 바꾼 행 6벌을 만듦
    2. 벌마다 model.weather_part(all_draws=True)로 모든 추출의 날씨 몫을 냄 (같은 행에서 날씨만 바꾼 예측 차이 = 날씨 몫 차이)
    """
    model = fitted["model"]
    return {name: model.weather_part(changed, all_draws=True) for name, changed in _weather_variants(rows, t_ref).items()}


def cell_effects(changes: pd.DataFrame) -> pd.DataFrame:
    """
    지역 × 업종마다 이상기상일 효과(log)와 하루 피해액(원)을 냄 (점추정 하나 또는 추출 하나)
    입력: changes 행마다 log 변화 표 (지역 × 업종 × 날, weather_changes·_change_frame 결과)
    출력: 표 (지역 × 업종, 강남·춘천이면 26행) — n_heat·n_rain·n_strong(날 수), log_heat·log_rain·log_rain_strong(log 매출 차이),
        loss_heat·loss_rain·loss_strong_day(하루 피해액, 원, 양수 = 손실), sales_day(하루 평균 매출, 원), rain_coef·temp_coef(칸 안 날들 평균, log)
    알고리즘
    1. 행마다 피해액 = 실제 매출 × (exp(−log 변화) − 1)을 폭염·강수 따로 계산
    2. 지역 × 업종마다 폭염일, 강수일, 강한 비가 온 강수일을 고름
    3. log_heat·log_rain = 그 날들의 log 변화 평균 (08 노트북 팀 효과와 같은 정의), log_rain_strong = 강한 비 날 평균 − 강수일 평균
    4. loss_heat·loss_rain·loss_strong_day = 그 날들의 하루 피해액 평균, 그 날이 없으면 빈 값
    5. 칸의 하루 평균 매출과 rain_coef·temp_coef의 날 평균을 붙임
    """
    c = changes.copy()
    c["loss_heat"] = c["amount"] * (np.exp(-c["heat_change"]) - 1)
    c["loss_rain"] = c["amount"] * (np.exp(-c["rain_change"]) - 1)
    rows = []
    for (region, industry, ksic), g in c.groupby(["region", "industry", "ksic_group"], sort=False):
        heat, rain = g[g["heat"].astype(bool)], g[g["rain"].astype(bool)]
        strong = rain[rain["rain_strong"].astype(bool)]
        rows.append({
            "region": region, "industry": industry, "ksic_group": str(ksic),
            "n_heat": len(heat), "n_rain": len(rain), "n_strong": len(strong),
            "log_heat": heat["heat_change"].mean() if len(heat) else np.nan,
            "log_rain": rain["rain_change"].mean() if len(rain) else np.nan,
            "log_rain_strong": (strong["rain_change"].mean() - rain["rain_change"].mean()) if len(strong) else np.nan,
            "loss_heat": heat["loss_heat"].mean() if len(heat) else np.nan,
            "loss_rain": rain["loss_rain"].mean() if len(rain) else np.nan,
            "loss_strong_day": strong["loss_rain"].mean() if len(strong) else np.nan,
            "sales_day": g["amount"].mean(),
            "rain_coef": g["rain_coef"].mean(),
            "temp_coef": g["temp_coef"].mean(),
        })
    return pd.DataFrame(rows)


def bootstrap_cell_effects(cfg: dict, fitted: dict, t_ref: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    강남·춘천 칸 효과의 점추정과 부트스트랩 추출값마다의 효과를 냄
    입력: cfg 설정(settings.md, 여기서는 안 씀) / fitted 맞춘 모형 dict (train = 강남·춘천 날 × 업종 × 지역 행, 184일 × 13업종 × 2지역)
        / t_ref 지역별 기준 기온(℃)
    출력: 튜플 (point 표: 지역 × 업종 26행, cell_effects 열 / draws 표: 추출 × 지역 × 업종, 같은 열 + draw)
    알고리즘
    1. train 행으로 weather_changes → cell_effects 해서 점추정을 냄
    2. weather_change_draws로 모든 추출의 날씨 몫을 한 번에 냄 (04 노트북이 저장한 주 단위 블록 부트스트랩 계수, modeling.hgam.bootstrap)
    3. 추출마다 그 열로 _change_frame → cell_effects 하고 draw 번호를 붙임
    4. 추출 표를 이어 붙임 (날은 강남·춘천의 원래 날 그대로, 계수의 불확실성만 반영)
    """
    train = fitted["train"]
    point = cell_effects(weather_changes(fitted, train, t_ref))
    parts = weather_change_draws(fitted, train, t_ref)
    n_draws = fitted["model"].n_draws()
    draws = [cell_effects(_change_frame(train, {name: values[:, draw] for name, values in parts.items()})).assign(draw=draw)
             for draw in range(n_draws)]
    return point, pd.concat(draws, ignore_index=True)


def interval(draws: pd.DataFrame, keys: list[str], value: str, ci: list[float]) -> pd.DataFrame:
    """
    추출값 표에서 묶음마다 값의 분위 구간을 냄
    입력: draws 추출값 표 (추출 × keys) / keys 묶을 열 이름 / value 구간을 낼 열 / ci 하한·상한 백분위 (예: [2.5, 97.5])
    출력: 표 (keys 조합마다 1행) — keys + <value>_lo, <value>_hi (value와 같은 단위)
    알고리즘
    1. keys로 묶어 value의 ci 백분위 두 개를 냄
    2. 열 이름을 <value>_lo·<value>_hi로 바꿈
    """
    q = draws.groupby(keys)[value].quantile([ci[0] / 100, ci[1] / 100]).unstack()
    q.columns = [f"{value}_lo", f"{value}_hi"]
    return q.reset_index()


def effect_table(point: pd.DataFrame, draws: pd.DataFrame, ci: list[float]) -> pd.DataFrame:
    """
    지역 × 업종 × 이상기상 항마다 효과(%)와 구간을 냄
    입력: point 점추정 표 (지역 × 업종 26행, cell_effects 열) / draws 추출값 표 (추출 × 지역 × 업종) / ci 하한·상한 백분위
    출력: 표 (지역 × 업종 × 항 4개 = heat·rain·rain_strong·rain_with_strong) — effect_pct(%), lo·hi(%), ci_excludes_zero(구간이 0을 품지 않는지)
    알고리즘
    1. 항마다 log 효과를 고름 (rain_with_strong = 강수일 + 강한 비 추가 = log_rain + log_rain_strong)
    2. 점추정과 추출값을 각각 (exp(log) − 1) × 100 %로 바꿈
    3. 추출값의 ci 분위로 lo·hi를 내 점추정에 붙임
    4. 네 항을 이어 붙이고, lo > 0 또는 hi < 0이면 ci_excludes_zero = True
    """
    keys = ["region", "industry", "ksic_group"]
    rows = []
    for term in ["heat", "rain", "rain_strong", "rain_with_strong"]:
        def log_of(t):
            """
            지금 항(term)의 log 효과 열을 고름
            입력: t 효과 표 (지역 × 업종 점추정, 또는 추출 × 지역 × 업종)
            출력: 열 (t와 같은 행) — log 매출 차이
            알고리즘
            1. term이 rain_with_strong이면 log_rain + log_rain_strong, 아니면 log_<term> 열
            """
            return t["log_rain"] + t["log_rain_strong"] if term == "rain_with_strong" else t[f"log_{term}"]
        pt = point[keys].assign(term=term, effect_pct=np.expm1(log_of(point)) * 100)
        dr = draws[keys + ["draw"]].assign(v=np.expm1(log_of(draws)) * 100)
        q = interval(dr, keys, "v", ci).rename(columns={"v_lo": "lo", "v_hi": "hi"})
        rows.append(pt.merge(q, on=keys))
    out = pd.concat(rows, ignore_index=True)
    out["ci_excludes_zero"] = (out["lo"] > 0) | (out["hi"] < 0)
    return out


def region_effects(point: pd.DataFrame, draws: pd.DataFrame, ci: list[float]) -> pd.DataFrame:
    """
    지역 전체의 폭염일·강수일 효과(%)와 구간을 냄
    입력: point 점추정 표 (지역 × 업종 26행) / draws 추출값 표 (추출 × 지역 × 업종) / ci 하한·상한 백분위
    출력: 표 (지역 × 항 2개 = heat·rain) — effect_pct(%), lo·hi(%)
    알고리즘
    1. 지역마다 칸 효과를 %로 바꿔 칸의 하루 평균 매출(184일 매출에 비례)로 가중 평균 → 점추정 (08 노트북 5-2절과 같은 가중)
    2. 지역 × 추출마다 같은 가중 평균
    3. 지역마다 추출값의 ci 분위로 lo·hi를 냄
    """
    def agg(t):
        """
        한 지역(또는 지역 × 추출)의 칸 효과를 매출로 가중 평균함
        입력: t 칸 효과 표 (한 지역의 업종 행, sales_day 원·log_heat·log_rain log)
        출력: Series {heat, rain} — 지역 효과(%)
        알고리즘
        1. 항마다 (exp(log) − 1) × 100을 sales_day로 가중 평균
        """
        w = t["sales_day"]
        return pd.Series({term: np.average(np.expm1(t[f"log_{term}"]) * 100, weights=w) for term in ["heat", "rain"]})
    pt = point.groupby("region").apply(agg, include_groups=False)
    dr = draws.groupby(["region", "draw"]).apply(agg, include_groups=False).reset_index()
    out = []
    for term in ["heat", "rain"]:
        q = dr.groupby("region")[term].quantile([ci[0] / 100, ci[1] / 100]).unstack()
        out.append(pd.DataFrame({"region": pt.index, "term": term, "effect_pct": pt[term].to_numpy(),
                                 "lo": q.loc[pt.index].iloc[:, 0].to_numpy(), "hi": q.loc[pt.index].iloc[:, 1].to_numpy()}))
    return pd.concat(out, ignore_index=True)


# ==============================================================================================================
# 2. 순피해: 강수일 전후 날의 되돌아옴 (경기 2022~2024년)
# ==============================================================================================================
def add_neighbor_rain(table: pd.DataFrame) -> pd.DataFrame:
    """
    행마다 전날·다음 날 일강수량과 그 log(1 + mm)을 붙임
    입력: table 팀 공유 표 행 (지역 × 업종 × 날, rain_sum_day mm)
    출력: 표 (table과 같은 행) — rain_prev·rain_next(mm), rain_log_prev·rain_log_next(log(1 + mm)), 표에 없는 날은 빈 값
    알고리즘
    1. 지역 × 날마다 일강수량 하나를 뽑음
    2. 날을 −1일·+1일 옮긴 키로 찾아 rain_prev·rain_next를 붙임 (기간의 첫날·끝날은 빈 값)
    3. table에 합치고 log(1 + mm) 열 두 개를 더함
    """
    d = table[["region", "date", "rain_sum_day"]].drop_duplicates(["region", "date"])
    look = d.set_index(["region", "date"])["rain_sum_day"]
    for name, shift in (("rain_prev", -1), ("rain_next", 1)):
        key = pd.MultiIndex.from_arrays([d["region"], d["date"] + pd.Timedelta(days=shift)])
        d[name] = look.reindex(key).to_numpy()
    out = table.merge(d[["region", "date", "rain_prev", "rain_next"]], on=["region", "date"])
    out["rain_log_prev"] = np.log1p(out["rain_prev"])
    out["rain_log_next"] = np.log1p(out["rain_next"])
    return out


def add_neighbor_temperature(table: pd.DataFrame) -> pd.DataFrame:
    """
    행마다 전날·다음 날 일최고기온을 붙임
    입력: table 팀 공유 표 행 (지역 × 업종 × 날, tmax_day ℃)
    출력: 표 (table과 같은 행) — tmax_prev·tmax_next(℃), 표에 없는 날은 빈 값
    알고리즘
    1. 지역 × 날마다 일최고기온 하나를 뽑음
    2. 날을 −1일·+1일 옮긴 키로 찾아 tmax_prev·tmax_next를 붙임 (기간의 첫날·끝날은 빈 값)
    3. table에 합침
    """
    d = table[["region", "date", "tmax_day"]].drop_duplicates(["region", "date"])
    look = d.set_index(["region", "date"])["tmax_day"]
    for name, shift in (("tmax_prev", -1), ("tmax_next", 1)):
        key = pd.MultiIndex.from_arrays([d["region"], d["date"] + pd.Timedelta(days=shift)])
        d[name] = look.reindex(key).to_numpy()
    return table.merge(d[["region", "date", "tmax_prev", "tmax_next"]], on=["region", "date"])


def reference_temperature(table: pd.DataFrame, dataset: str) -> dict:
    """
    지역마다 폭염 효과의 기준 기온을 냄
    입력: table 팀 공유 표 (지역 × 업종 × 날) / dataset 자료 이름 ("강남·춘천" 또는 "경기")
    출력: dict {지역: 기준 기온(℃)}
    알고리즘
    1. dataset 행에서 지역 × 날 하나씩 남김
    2. 7~8월이면서 폭염일이 아닌 날만 고름
    3. 지역마다 일최고기온 중앙값 (강남·춘천 폭염일 효과의 기준 기온과 같은 규칙, model.gam.heat_effect_reference)
    """
    days = table[table["data"].eq(dataset)].drop_duplicates(["region", "date"])
    summer_non_heat = days[days["month"].isin([7, 8]) & days["heat"].eq(0)]
    return summer_non_heat.groupby("region")["tmax_day"].median().to_dict()


def neighbor_day_shares(cfg: dict, table: pd.DataFrame, dataset: str, years: list[int] | None, event: str = "rain") -> pd.DataFrame:
    """
    칸마다 이상기상일 당일 손실과 그 앞뒤 날의 되돌아옴(원)을 합침
    입력: cfg 설정(settings.md) / table 팀 공유 표 (지역 × 업종 × 날) / dataset 자료 이름 (보통 "경기") / years 쓸 연도 목록 (None이면 모두)
        / event "rain"(강수일) 또는 "heat"(폭염일)
    출력: 표 (지역 × 업종, 경기면 8개 시 × 13업종) — loss_same(당일 손실 합, 원), gain_next(다음 날 늘어난 매출 합, 원),
        gain_prev(전날 늘어난 매출 합, 원, 음수면 전날도 줄어듦)
    알고리즘
    1. dataset 행에 전날·다음 날 날씨 열을 붙임 (강수: log(1 + 강수량), 폭염: 일최고기온)
    2. 앞뒤 날 값이 모두 있는 행과 years 행만 남김
    3. 앞뒤 날 두 열을 업종 공통 곡선으로 더한 HGAM을 맞춤 (기저 크기: 강수 lag_k, 폭염 heat_lag_k)
    4. 당일 변화 = 예측(실제) − 예측(그날 0mm 또는 기준 기온), 다음 날 변화 = 예측(실제) − 예측(전날 값을 0 또는 기준 기온), 전날 변화는 다음 날 값으로 같게
    5. 기준 기온은 reference_temperature (강수일의 0mm 자리)
    6. 당일 손실은 이상기상일에만, 다음 날 변화는 전날이 이상기상일인 날만, 전날 변화는 다음 날이 이상기상일인 날만 셈
       (강수: rain_day_mm 이상, 폭염: weather.episode.events.heat 이상)
    7. 손실 = 매출 × (exp(−변화) − 1), 되돌아옴 = 매출 × (1 − exp(−변화))로 원 단위로 바꿔 지역 × 업종마다 합함
    """
    rows = table[table["data"].eq(dataset)]
    if event == "rain":
        rows = add_neighbor_rain(rows)
        neighbor_columns = ("rain_log_prev", "rain_log_next")
        lag_k = get(cfg, "support.net_damage.lag_k")
    else:
        rows = add_neighbor_temperature(rows)
        neighbor_columns = ("tmax_prev", "tmax_next")
        lag_k = get(cfg, "support.net_damage.heat_lag_k")
    rows = rows[rows[neighbor_columns[0]].notna() & rows[neighbor_columns[1]].notna()]
    if years is not None:
        rows = rows[rows["year"].isin(years)]
    rows = rows.reset_index(drop=True)
    f = fit_hgam(cfg, rows, extra_weather=neighbor_columns, lag_k=lag_k)
    base = predict(f, rows)
    if event == "rain":
        mm = get(cfg, "support.net_damage.rain_day_mm")
        same = base - predict(f, rows.assign(rain_log=0.0))
        nxt = base - predict(f, rows.assign(rain_log_prev=0.0))
        prv = base - predict(f, rows.assign(rain_log_next=0.0))
        on_event_day = rows["rain"].astype(bool)
        after_event_day = rows["rain_prev"].ge(mm)
        before_event_day = rows["rain_next"].ge(mm)
    else:
        heat_threshold = get(cfg, "weather.episode.events.heat")["value"]
        reference = rows["region"].map(reference_temperature(table, dataset)).astype(float)
        same = base - predict(f, rows.assign(tmax_day=reference))
        nxt = base - predict(f, rows.assign(tmax_prev=reference))
        prv = base - predict(f, rows.assign(tmax_next=reference))
        on_event_day = rows["heat"].astype(bool)
        after_event_day = rows["tmax_prev"].ge(heat_threshold)
        before_event_day = rows["tmax_next"].ge(heat_threshold)
    amount = rows["amount"].to_numpy(float)
    work = rows[["region", "industry", "ksic_group"]].copy()
    work["loss_same"] = np.where(on_event_day, amount * (np.exp(-same) - 1), 0.0)
    work["gain_next"] = np.where(after_event_day, amount * (1 - np.exp(-nxt)), 0.0)
    work["gain_prev"] = np.where(before_event_day, amount * (1 - np.exp(-prv)), 0.0)
    out = work.groupby(["region", "industry", "ksic_group"], as_index=False)[["loss_same", "gain_next", "gain_prev"]].sum()
    out["ksic_group"] = out["ksic_group"].astype(str)
    return out


def net_ratio_clipped(cfg: dict, ratios: pd.DataFrame) -> pd.DataFrame:
    """
    금액에 쓰는 업종별 순피해 비율을 정함 (0~1로 자름)
    입력: cfg 설정(settings.md) / ratios 업종별 순피해 표 (13업종, net_ratio_by_industry 결과: loss_same·gain_next·gain_prev 원, net_ratio)
    출력: 표 (분석 업종마다 한 행) — ksic_group, industry, net_ratio, net_ratio_used(쓰는 비율 0~1), rule(고른 규칙 글); attrs["pooled"] = 전체 비율 (잴 수 없으면 NaN)
    알고리즘
    1. 전체 비율 = (당일 손실 합 − 다음 날 합 − 전날 합) ÷ 당일 손실 합, 당일 손실 합이 0 이하면 잴 수 없어 NaN
    2. 업종의 당일 손실이 0 이하면 대체값: 전체 비율, 전체도 잴 수 없으면(예: 폭염일에 경기 매출이 대체로 늘어남) clip_ratio 위 끝(1 = 당일 피해 그대로)
    3. 나머지 업종은 net_ratio를 support.net_damage.clip_ratio 범위로 자름
    4. rule에 대체값·위로 자름·아래로 자름·업종 값 가운데 무엇인지 적음
    """
    lo, hi = get(cfg, "support.net_damage.clip_ratio")
    tot = ratios[["loss_same", "gain_next", "gain_prev"]].sum()
    pooled_measurable = tot["loss_same"] > 0
    pooled = float((tot["loss_same"] - tot["gain_next"] - tot["gain_prev"]) / tot["loss_same"]) if pooled_measurable else np.nan
    out = ratios[["ksic_group", "industry", "net_ratio"]].copy()
    bad = ratios["loss_same"].le(0)
    fallback = pooled if pooled_measurable else hi
    fallback_rule = "당일 손실이 없어 전체 비율" if pooled_measurable else f"당일 손실이 없고 전체로도 없어 되돌아옴을 잴 수 없음 → {hi:g}(당일 피해 그대로)"
    out["net_ratio_used"] = np.where(bad, fallback, out["net_ratio"].clip(lo, hi))
    out["rule"] = np.select([bad, out["net_ratio"].gt(hi), out["net_ratio"].lt(lo)],
                            [fallback_rule, f"{hi:g}보다 커서 {hi:g}", f"{lo:g}보다 작아 {lo:g}"], "업종 값")
    out.attrs["pooled"] = pooled
    return out


def net_ratio_by_industry(cells: pd.DataFrame) -> pd.DataFrame:
    """
    업종마다 순피해 비율과 시별 범위를 냄
    입력: cells 칸별 앞뒤 날 표 (시 × 업종, neighbor_day_shares 결과, 원)
    출력: 표 (분석 업종마다 한 행) — loss_same·gain_next·gain_prev·net(원 합), next_share·prev_share(당일 손실 대비), net_ratio, city_min·city_max(시별 비율 범위),
        n_cities(시 수), n_cities_below_1(비율이 1보다 작은 = 되돌아옴이 있는 시 수)
    알고리즘
    1. 칸마다 순피해 = 당일 손실 − 다음 날 되돌아옴 − 전날 변화, 시별 비율 = 순피해 ÷ 당일 손실
    2. 업종마다 시를 합친 금액으로 next_share·prev_share·net_ratio를 냄
    3. 시별 비율의 최솟값·최댓값, 시 수, 1보다 작은 시 수를 붙임
    """
    c = cells.assign(net=cells["loss_same"] - cells["gain_next"] - cells["gain_prev"])
    c["ratio_city"] = c["net"] / c["loss_same"]
    g = c.groupby(["industry", "ksic_group"])
    out = g[["loss_same", "gain_next", "gain_prev", "net"]].sum()
    out["next_share"] = out["gain_next"] / out["loss_same"]
    out["prev_share"] = out["gain_prev"] / out["loss_same"]
    out["net_ratio"] = out["net"] / out["loss_same"]
    out["city_min"] = g["ratio_city"].min()
    out["city_max"] = g["ratio_city"].max()
    out["n_cities"] = g.size()
    out["n_cities_below_1"] = g["ratio_city"].apply(lambda s: int((s < 1).sum()))
    return out.reset_index()


# ==============================================================================================================
# 3. 기대피해: 장기 관측의 하반기 이상기상 빈도
# ==============================================================================================================
def station_days(cfg: dict) -> pd.DataFrame:
    """
    장기 관측소의 하반기 날마다 강수·기온과 이상기상 표시를 만듦
    입력: cfg 설정(settings.md: support.climatology 관측소·달, weather.episode.events 기준)
    출력: 표 (지역 × 날, 관측 기간 전체의 하반기 달) — region, stn_id, date, year, rain_sum_day(mm), rain_max1h_day(mm), n_hours, n_rain_obs,
        tmax_day(℃), heat·rain·rain_strong(참/거짓)
    알고리즘
    1. 시간 관측(wx_hourly)에서 support.climatology.stations 관측소 행만 남김
    2. 날마다 0~23시 강수 합(일강수량), 1시간 최대 강수, 시간 수, 강수 관측 수를 냄
    3. 일 관측(wx_daily)의 일최고기온을 붙이고 지역·연도를 달고 support.climatology.months 달만 남김
    4. weather.episode.events 기준(모두 이상, 강수일 10mm, 강한 비 1시간 15mm, 폭염 33℃)으로 폭염·강수일·강한 비를 표시
    5. 강한 비는 강수일 안에서만 참 (모형의 추가 항과 같음)
    """
    p = get(cfg, "support.climatology")
    ev = get(cfg, "weather.episode.events")
    stations = {int(v): k for k, v in p["stations"].items()}
    h = common.processed("wx_hourly")
    h = h[h["stn_id"].isin(stations)].copy()
    h["date"] = h["datetime"].dt.normalize()
    day = h.groupby(["stn_id", "date"]).agg(rain_sum_day=("rain", "sum"), rain_max1h_day=("rain", "max"),
                                            n_hours=("rain", "size"), n_rain_obs=("rain", "count")).reset_index()
    d = common.processed("wx_daily")
    d = d[d["stn_id"].isin(stations)][["stn_id", "date", "tmax"]].rename(columns={"tmax": "tmax_day"})
    day = day.merge(d, on=["stn_id", "date"], how="left")
    day["region"] = day["stn_id"].map(stations)
    day["year"] = day["date"].dt.year
    day = day[day["date"].dt.month.isin(p["months"])]
    for name in ("heat", "rain", "rain_strong"):
        e = ev[name]
        assert e["op"] == ">="
        day[name] = day[e["variable"]].ge(e["value"])
    day["rain_strong"] = day["rain_strong"] & day["rain"]          # 강한 비는 강수일 안의 추가 항 (모형과 같음)
    return day.reset_index(drop=True)


def event_counts(days: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """
    연도 범위의 하반기 연평균 이상기상일 수를 냄
    입력: days 관측소 날 표 (지역 × 날, station_days 결과) / years [첫해, 끝해]
    출력: 표 (지역 행) — heat·rain·rain_strong 연평균 일수
    알고리즘
    1. years 범위의 날만 남김
    2. 지역 × 연도마다 폭염일·강수일·강한 비 날 수를 셈
    3. 지역마다 연도 평균을 냄
    """
    q = days[days["year"].between(years[0], years[1])]
    per_year = q.groupby(["region", "year"])[["heat", "rain", "rain_strong"]].sum()
    return per_year.groupby("region").mean()


def rain_curves(fitted: dict, cells: pd.DataFrame, max_mm: float, n_points: int = 400) -> dict:
    """
    칸(지역 × 업종)마다 HGAM의 강수 곡선을 격자로 냄 (점추정과 부트스트랩 추출값)
    입력: fitted 맞춘 모형 dict / cells 지역 × 업종 표 (26행, region·industry 열) / max_mm 격자 끝 일강수량(mm) / n_points 격자 점 수
    출력: dict {(지역, 업종): {"grid": log(1 + mm) 격자 (점 수,), "point": 곡선 (점 수,) log, "draws": (점 수, 추출 수) log 또는 None}}
    알고리즘
    1. 0mm와 0.1~max_mm의 로그 간격 점으로 격자를 만들고 log(1 + mm)로 바꿈
    2. 칸 × 격자 행을 만듦 (기온은 25℃로 고정, 강수 곡선은 기온과 따로 더해져 값은 상관없음)
    3. 곡선 = 날씨 몫(그 강수량) − 날씨 몫(0mm), 추출값이 있으면 모든 추출로도 냄
    4. 칸마다 격자 행을 나눠 담음
    """
    grid_mm = np.unique(np.r_[0.0, np.geomspace(0.1, max_mm, n_points)])
    grid_log = np.log1p(grid_mm)
    keys = cells[["region", "industry"]].drop_duplicates()
    rows = keys.merge(pd.DataFrame({"rain_log": grid_log}), how="cross").assign(tmax_day=25.0)
    dry = rows.assign(rain_log=0.0)
    model = fitted["model"]
    point = model.weather_part(rows) - model.weather_part(dry)
    draws = model.weather_part(rows, all_draws=True) - model.weather_part(dry, all_draws=True) if model.n_draws() else None
    out = {}
    for key, index in rows.groupby(["region", "industry"]).indices.items():
        out[key] = {"grid": grid_log, "point": point[index], "draws": draws[index] if draws is not None else None}
    return out


def heat_curves(fitted: dict, cells: pd.DataFrame, reference: dict, max_temp: float, n_points: int = 400) -> dict:
    """
    칸(지역 × 업종)마다 HGAM의 기온 곡선을 격자로 냄 (점추정과 부트스트랩 추출값)
    입력: fitted 맞춘 모형 dict / cells 지역 × 업종 표 (26행, region·industry 열) / reference 지역별 기준 기온(℃, 폭염일 효과의 기준과 같음)
        / max_temp 격자 끝 일최고기온(℃) / n_points 격자 점 수
    출력: dict {(지역, 업종): {"grid": 일최고기온 격자(℃) (점 수,), "point": 곡선 (점 수,) log, "draws": (점 수, 추출 수) log 또는 None}}
    알고리즘
    1. 가장 낮은 기준 기온부터 max_temp까지 같은 간격 격자를 만듦
    2. 칸 × 격자 행을 만듦 (강수 log 0 = 0mm)
    3. 곡선 = 날씨 몫(그 기온) − 날씨 몫(그 지역 기준 기온), 추출값이 있으면 모든 추출로도 냄
    4. 칸마다 격자 행을 나눠 담음
    """
    grid = np.linspace(min(reference.values()), max_temp, n_points)
    keys = cells[["region", "industry"]].drop_duplicates()
    rows = keys.merge(pd.DataFrame({"tmax_day": grid}), how="cross").assign(rain_log=0.0)
    at_reference = rows.assign(tmax_day=rows["region"].map(reference).astype(float))
    model = fitted["model"]
    point = model.weather_part(rows) - model.weather_part(at_reference)
    draws = model.weather_part(rows, all_draws=True) - model.weather_part(at_reference, all_draws=True) if model.n_draws() else None
    out = {}
    for key, index in rows.groupby(["region", "industry"]).indices.items():
        out[key] = {"grid": grid, "point": point[index], "draws": draws[index] if draws is not None else None}
    return out


EVENT_DAY_VALUE = {"rain": "rain_sum_day", "heat": "tmax_day"}       # 기대피해에서 이상기상일마다 곡선에 넣는 값


def expected_damage(cells: pd.DataFrame, days: pd.DataFrame, years: list[int], max_observed: dict, curves: dict,
                    event: str = "rain") -> pd.DataFrame:
    """
    칸마다 장기 관측 빈도로 하반기 기대피해(원/년)를 냄
    입력: cells 지역 × 업종 표 (점추정 26행 또는 추출 × 지역 × 업종, sales_day 하루 평균 매출 원) / days 관측소 날 표 (station_days 결과)
        / years [첫해, 끝해] / max_observed 지역별 2025년 관측 최댓값(mm 또는 ℃) / curves rain_curves 또는 heat_curves 결과
        / event "rain"(강수일) 또는 "heat"(폭염일)
    출력: 표 (cells와 같은 행) — draw·region·industry·ksic_group + expected(하반기 기대피해, 원/년), extrapolated_share(관측 최댓값을 넘는 날의 피해 몫, 0~1),
        <event>_days_per_year(연평균 이상기상일 수)
    알고리즘
    1. years 범위의 이상기상일만 남김
    2. 지역마다 그날 값(강수: log(1 + mm), 강한 비도 강수량에 담김 / 폭염: ℃)을 칸의 곡선 격자에 선형 보간 (draw 열이 있으면 그 추출의 곡선)
    3. 칸 × 날 피해 = 하루 평균 매출 × (1 − exp(곡선 값))
    4. 날을 합해 연도 수로 나눔 → expected
    5. 그날 값이 max_observed를 넘는 날의 피해 ÷ 전체 피해 → extrapolated_share
    """
    q = days[days["year"].between(years[0], years[1]) & days[event]]
    n_years = years[1] - years[0] + 1
    keys = [k for k in ["draw", "region", "industry", "ksic_group"] if k in cells.columns]
    out = []
    for region, rd in q.groupby("region"):
        day_values = rd[EVENT_DAY_VALUE[event]].to_numpy()
        curve_input = np.log1p(day_values) if event == "rain" else day_values
        beyond = day_values > max_observed[region]
        c = cells[cells["region"].eq(region)]
        changes = []
        for row in c.itertuples(index=False):
            curve = curves[(region, row.industry)]
            values = curve["point"] if "draw" not in c.columns else curve["draws"][:, int(row.draw)]
            changes.append(np.interp(curve_input, curve["grid"], values))
        frac = 1 - np.exp(np.array(changes))                                      # 칸 × 이상기상일
        damage = c["sales_day"].to_numpy()[:, None] * frac
        out.append(c[keys].assign(expected=damage.sum(axis=1) / n_years,
                                  extrapolated_share=np.where(damage.sum(axis=1) != 0, damage[:, beyond].sum(axis=1) / damage.sum(axis=1), np.nan),
                                  **{f"{event}_days_per_year": len(rd) / n_years}))
    return pd.concat(out, ignore_index=True)


# ==============================================================================================================
# 4. 우선 지원 대상 선정: 1차 지역 × 업종 → 2차 상권 → 3차 상권 안 업종
# ==============================================================================================================
def select_cells(cells: pd.DataFrame, effects: pd.DataFrame) -> pd.DataFrame:
    """
    1차 지원 대상: 지역 × 업종을 하반기 기대피해로 고름
    입력: cells 지역 × 업종 표 (region·industry·ksic_group, expected·expected_heat = 강수일·폭염일 하반기 기대피해, 원/년, 평년 빈도)
        / effects 칸 효과 표 (effect_table 결과: region·industry·term·hi, %)
    출력: 표 (고른 칸마다 한 행, 기대피해가 큰 순) — rank, region, industry, ksic_group, rain_selected·heat_selected(그 이상기상의 효과 95% 구간 상한 < 0),
        expected_rain·expected_heat(고른 이상기상의 기대피해만, 고르지 않은 쪽은 0, 원/년), expected_selected(둘의 합, 원/년)
    알고리즘
    1. 강수일·폭염일마다 효과의 95% 구간 상한이 0보다 작은 칸에 표시함 (구간이 0을 포함하면 그 이상기상에 피해가 있다고 말하기 어려움)
    2. 칸마다 표시된 이상기상의 기대피해만 더함
    3. 하나라도 표시된 칸을 지역을 섞어 기대피해 합이 큰 순으로 세움
    """
    keys = ["region", "industry"]
    table = cells[keys + ["ksic_group", "expected", "expected_heat"]].rename(columns={"expected": "expected_rain"})
    cell_index = pd.MultiIndex.from_frame(table[keys])
    for event in ("rain", "heat"):
        below_zero = effects.loc[effects["term"].eq(event) & effects["hi"].lt(0), keys]
        selected = cell_index.isin(pd.MultiIndex.from_frame(below_zero))
        table[f"{event}_selected"] = selected
        table[f"expected_{event}"] = table[f"expected_{event}"].where(selected, 0.0)
    table["expected_selected"] = table["expected_rain"] + table["expected_heat"]
    table = table[table["rain_selected"] | table["heat_selected"]].sort_values("expected_selected", ascending=False)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table.reset_index(drop=True)


def select_markets(rent_month: pd.DataFrame, change: pd.DataFrame, top_markets: int) -> pd.DataFrame:
    """
    2차 지원 대상: 상권을 월 임대료 부담률 상승분(임대료가 연결된 상권) 또는 매출 변화율(나머지 상권)로 고름
    입력: rent_month 임대료가 연결된 상권의 그 달 부담률 표 (analysis.rent_month_table 결과, market_id 행: region, r, c·c_s %)
        / change 모든 상권의 그 달 매출 변화 표 (analysis.market_month_change 결과, market_id 행: region, r) / top_markets 순위마다 고르는 상권 수
    출력: 표 (상권마다 한 행) — market_id, region, basis("부담률 상승분" 또는 "매출 변화율"), rank(순위 안 순번), selected, r,
        c·c_s(%, 연결 상권만), rise(c_s − c, %p, 연결 상권만)
    알고리즘
    1. 연결 상권: 상승분 = c_s − c = c × (−r) ÷ (1 + r)를 큰 순으로 세우고 위 top_markets곳을 고름
       (매출 감소율이 같아도 기준 부담률 c가 높은 상권일수록 더 오른다)
    2. 나머지 상권(임대료가 연결되지 않음): 지역마다 r이 작은 순(매출이 많이 준 순)으로 세우고 위 top_markets곳을 고름
       (지역마다 날씨와 업종 효과가 달라 r의 크기가 다르므로 지역 안에서 견줌)
    3. 순위들을 이어 붙임
    """
    linked = rent_month[["region", "r", "c", "c_s"]].assign(rise=rent_month["c_s"] - rent_month["c"], basis="부담률 상승분")
    others = change.loc[~change.index.isin(rent_month.index), ["region", "r"]].assign(basis="매출 변화율")
    parts = [linked.sort_values("rise", ascending=False)] + [part.sort_values("r") for _, part in others.groupby("region")]
    ranked = []
    for part in parts:
        part = part.assign(rank=np.arange(1, len(part) + 1))
        ranked.append(part.assign(selected=part["rank"].le(top_markets)))
    return pd.concat(ranked).rename_axis("market_id").reset_index()


def select_groups(group_tables: dict, markets: pd.DataFrame, first: pd.DataFrame, top_groups: int) -> pd.DataFrame:
    """
    3차 지원 대상: 2차에서 고른 상권마다 상권 매출을 가장 많이 줄인 업종 묶음을 고름
    입력: group_tables 상권 → 업종 묶음별 표 (group 행: stores, w, r_b, contrib. 연결 상권이면 c_b·c_s_b %도, analysis.rent_month_table·market_month_change 결과)
        / markets 2차 표 (select_markets 결과) / first 1차 표 (select_cells 결과: region·ksic_group) / top_groups 상권마다 고르는 묶음 수
    출력: 표 (고른 상권 × 고른 묶음마다 한 행) — market_id, region, basis, group, rank(상권 안 순위), stores, w, r_b, contrib, c_b·c_s_b(연결 상권만),
        in_first(그 지역 1차 칸의 업종인지)
    알고리즘
    1. 2차에서 고른 상권마다 업종 묶음을 기여 w_b × r_b가 작은 순(상권 매출 변화 r을 가장 많이 끌어내린 순)으로 세우고 위 top_groups개를 고름
    2. 묶음의 KSIC 소분류(묶음 이름의 "-" 앞)가 같은 지역의 1차 칸에 들면 in_first = True
    """
    first_keys = set(zip(first["region"], first["ksic_group"].astype(str)))
    rows = []
    for market in markets[markets["selected"]].itertuples(index=False):
        groups = group_tables[market.market_id].sort_values("contrib").head(top_groups)
        for rank, (group, values) in enumerate(groups.iterrows(), start=1):
            rows.append({"market_id": market.market_id, "region": market.region, "basis": market.basis, "group": group, "rank": rank,
                         "stores": values["stores"], "w": values["w"], "r_b": values["r_b"], "contrib": values["contrib"],
                         "c_b": values.get("c_b", np.nan), "c_s_b": values.get("c_s_b", np.nan),
                         "in_first": (market.region, group.split("-")[0]) in first_keys})
    return pd.DataFrame(rows)
