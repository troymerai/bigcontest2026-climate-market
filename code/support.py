"""지원 대상 선정과 대응 (노트북 14가 부른다).

이상기상의 피해 규모를 구간과 함께 내고, 문헌(한국은행 BOK 이슈노트 ①~⑥)의 수치를 붙여
"지역 × 업종"(1차)과 "상권"(2차)마다 단기 쿠폰 감쇄와 장기 대응을 한 줄씩 묶는다.
범위: 기상현상이 매출에 주는 단기 영향만 다룬다. 물가(원가) 경로는 범위에서 뺐다.

- 피해율: 12 노트북과 같은 업종별 HGAM(08 노트북이 저장한 것)을 쓰고, 95% 구간은 08 노트북의 주 단위 블록 부트스트랩 추출값에서 낸다.
- 피해액: 이상기상일의 실제 매출 × (exp(기준 날씨 예측 − 실제 날씨 예측) − 1). 12 노트북 8절의 반사실과 같은 규칙이다.
- 순피해: HGAM에 전날·다음 날 log(1 + 강수량)의 업종 공통 곡선을 더해 경기(2022~2024년)로 맞춰, 강수일 손실 가운데 앞뒤 날에 되돌아오는 몫을 잰다.
- 기대피해: 장기 관측(서울 ASOS 108, 춘천 ASOS 101)으로 하반기 강수일의 평년 빈도와 강수량 분포를 구해 HGAM의 강수 곡선에 넣는다.
- 쿠폰·장기 대응: 문헌 수치는 settings.md support 절에 있다.
- 경기 백테스트: 2022~2024년 자료로 고른 순위가 2025년 실제 감소와 맞는지 본다(업종 순위, 행정동 순위).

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
TYPE_KR = {1: "1유형: 피해 큼 · 회복력 낮음", 2: "2유형: 피해 큼 · 회복력 높음", 3: "3유형: 피해 작음 · 회복력 낮음", 4: "4유형: 피해 작음 · 회복력 높음"}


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
    3. log_heat·log_rain = 그 날들의 log 변화 평균 (12 노트북 팀 효과와 같은 정의), log_rain_strong = 강한 비 날 평균 − 강수일 평균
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
    2. weather_change_draws로 모든 추출의 날씨 몫을 한 번에 냄 (08 노트북이 저장한 주 단위 블록 부트스트랩 계수, modeling.hgam.bootstrap)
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
    1. 지역마다 칸 효과를 %로 바꿔 칸의 하루 평균 매출(184일 매출에 비례)로 가중 평균 → 점추정 (12 노트북 5-2절과 같은 가중)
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


def net_ratio_for_cards(cfg: dict, ratios: pd.DataFrame) -> pd.DataFrame:
    """
    카드와 금액에 쓰는 업종별 순피해 비율을 정함
    입력: cfg 설정(settings.md) / ratios 업종별 순피해 표 (13업종, net_ratio_by_industry 결과: loss_same·gain_next·gain_prev 원, net_ratio)
    출력: 표 (업종 13행) — ksic_group, industry, net_ratio, net_ratio_used(쓰는 비율 0~1), rule(고른 규칙 글); attrs["pooled"] = 전체 비율 (잴 수 없으면 NaN)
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
    출력: 표 (업종 13행) — loss_same·gain_next·gain_prev·net(원 합), next_share·prev_share(당일 손실 대비), net_ratio, city_min·city_max(시별 비율 범위),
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
# 4. 쿠폰 감쇄 (⑤)
# ==============================================================================================================
def coupon_table(cfg: dict, cells: pd.DataFrame) -> pd.DataFrame:
    """
    지역 × 업종마다 소비쿠폰 근거 등급과 감쇄율을 정함
    입력: cfg 설정(settings.md support.coupon, 문헌 ⑤의 값) / cells 지역 × 업종 표 (26행, region·industry·ksic_group)
    출력: 표 (지역 × 업종 26행) — region_class, coupon_category, map_confidence, grade(A·B·C·X), basis(근거 글),
        offset_point·offset_low·offset_high(감쇄율 0~1, A·B만), usable_note(사용처 주의 글)
    알고리즘
    1. 지역 분류(수도권·비수도권)와 업종의 ⑤ 업종 대응·확신을 찾음
    2. 업종 값이 음(−)이고 유의하면 X (쿠폰을 권하지 않음)
    3. 아니고 지역 × 업종 값이 양(+)이면 A, 업종 대응 확신이 낮으면 B로 낮춤
    4. 아니고 지역 전체 값이 유의한 양(+)이면 B
    5. 나머지는 C (근거 없음: 수도권이고 업종 값이 없거나 전국 업종 값뿐)
    6. A·B에만 감쇄율 = pass_through(재정 투입 대비 사용처 추가 매출 비율) 점·하한·상한을 붙임 (피해액만큼 쿠폰을 쓰면 손실의 p를 메움) [문헌 적용]
    """
    c = get(cfg, "support.coupon")
    p = c["pass_through"]
    rows = []
    for cell in cells[["region", "industry", "ksic_group"]].drop_duplicates().itertuples(index=False):
        cls = c["region_class"][cell.region]
        reg = c["region_effect"][cls]
        m = c["industry_map"].get(str(cell.ksic_group))
        cat = m["category"] if m else None
        conf = m["confidence"] if m else None
        ind = c["industry_effect"].get(cat) if cat else None
        regind = c["region_industry_effect"].get(cls, {}).get(cat) if cat else None
        if ind is not None and ind["value"] < 0 and ind["significant"]:
            grade, basis = "X", f"⑤ {cat} 사용처 매출 {ind['value'] * 100:+.2f}% (유의한 감소)"
        elif regind is not None and regind > 0:
            grade, basis = "A", f"⑤ {cls} {cat} 사용처 매출 {regind * 100:+.1f}%"
            if conf == "낮음":
                grade, basis = "B", basis + " (업종 대응 확신 낮음)"
        elif reg["significant"] and reg["value"] > 0:
            grade, basis = "B", f"⑤ {cls} 전체 사용처 매출 {reg['value'] * 100:+.2f}%" + (f", {cat} {ind['value'] * 100:+.2f}%" if ind else ", 업종 값 없음")
        else:
            grade = "C"
            basis = f"⑤ {cls} 전체 {reg['value'] * 100:+.2f}%(유의하지 않음)" + (f", {cat} 전국 {ind['value'] * 100:+.2f}%뿐" if ind else ", 업종 값 없음")
        rows.append({"region": cell.region, "industry": cell.industry, "ksic_group": str(cell.ksic_group), "region_class": cls,
                     "coupon_category": cat or "", "map_confidence": conf or "", "grade": grade, "basis": basis,
                     "offset_point": p["point"] if grade in ("A", "B") else np.nan,
                     "offset_low": p["low"] if grade in ("A", "B") else np.nan,
                     "offset_high": p["high"] if grade in ("A", "B") else np.nan,
                     "usable_note": c["usable_notes"].get(str(cell.ksic_group), "")})
    return pd.DataFrame(rows)


# ==============================================================================================================
# 5. 회복력 부족 지수와 4유형
# ==============================================================================================================
def closure_rates(cfg: dict, biz: pd.DataFrame) -> pd.DataFrame:
    """
    폐업률을 셀 대상 사업장을 고르고 기간 중 폐업 여부를 표시함 (폐업률 = 기간 중 폐업 ÷ (기간 시작에 영업 중 + 기간 중 개업))
    입력: cfg 설정(settings.md support.closure.years, bizreg.temp_closure_days) / biz 인허가 사업장 표 (사업장 행, open_date·close_date·status)
    출력: 표 (대상 사업장 행) — biz 열 + closed(기간 중 폐업, 참/거짓)
    알고리즘
    1. 기간 = support.closure.years 첫해 1월 1일 ~ 끝해 12월 31일
    2. 영업 temp_closure_days일 이내에 폐업한 사업장은 뺌
    3. 기간 끝까지 개업했고 기간 시작에 살아 있던(폐업일 없음 또는 시작 뒤 폐업) 사업장만 남김
    4. 기간 안에 폐업했으면 closed = True
    """
    lo, hi = get(cfg, "support.closure.years")
    start, end = pd.Timestamp(f"{lo}-01-01"), pd.Timestamp(f"{hi}-12-31")
    temp = get(cfg, "bizreg.temp_closure_days")
    b = biz.copy()
    life = (b["close_date"] - b["open_date"]).dt.days
    b = b[~(b["status"].eq("폐업") & life.le(temp))]
    opened_before_end = b["open_date"].le(end)
    alive_at_start = b["close_date"].isna() | b["close_date"].ge(start)
    b = b[opened_before_end & alive_at_start]
    b["closed"] = b["status"].eq("폐업") & b["close_date"].between(start, end)
    return b


def percentile_within(s: pd.Series, by: pd.Series) -> pd.Series:
    """
    묶음 안에서 값의 백분위 순위를 냄
    입력: s 값 열 / by 묶음 열 (s와 같은 행)
    출력: 열 (s와 같은 행) — 묶음 안 백분위 (0~1, 클수록 큼)
    알고리즘
    1. by로 묶어 rank(pct=True)
    """
    return s.groupby(by).rank(pct=True)


def cell_closure(cfg: dict, biz: pd.DataFrame) -> pd.DataFrame:
    """
    지역 × 업종(KSIC 소분류)의 폐업률을 냄
    입력: cfg 설정(settings.md support.closure.years) / biz 인허가 사업장 표 (사업장 행, region·card_group)
    출력: 표 (지역 × 업종, 인허가 업종이 없는 소분류는 줄 없음) — region, ksic_group, n_base(대상 사업장 수), n_closed(폐업 수), closure_rate(0~1)
    알고리즘
    1. closure_rates로 대상 사업장과 폐업 표시를 냄
    2. 지역 × card_group마다 대상 수·폐업 수를 세고 비율을 냄
    3. card_group 열 이름을 ksic_group으로 바꿈
    """
    b = closure_rates(cfg, biz)
    g = b.groupby(["region", "card_group"]).agg(n_base=("closed", "size"), n_closed=("closed", "sum")).reset_index()
    g["closure_rate"] = g["n_closed"] / g["n_base"]
    return g.rename(columns={"card_group": "ksic_group"})


def market_closure(cfg: dict, biz: pd.DataFrame, markets: pd.DataFrame) -> pd.DataFrame:
    """
    상권(또는 행정동) 경계 안 인허가 사업장의 폐업률을 냄
    입력: cfg 설정(settings.md) / biz 인허가 사업장 표 (사업장 행, x·y 좌표) / markets 경계 표 (market_id, region, geometry_wkt; 상권 또는 행정동)
    출력: 표 (경계 행, 대상 사업장이 없는 경계는 줄 없음) — market_id, n_base, n_closed, closure_rate(0~1)
    알고리즘
    1. closure_rates로 대상 사업장을 고르고 좌표가 있는 것만 남김
    2. 좌표를 bizreg.coord_crs에서 상권 좌표계 market_area.crs로 바꿔 점으로 만듦
    3. 경계 안의 점을 공간 결합하고 사업장 지역과 경계 지역이 같은 것만 남김
    4. 경계마다 대상 수·폐업 수·비율을 냄
    """
    import geopandas as gpd
    from shapely import wkt
    b = closure_rates(cfg, biz)
    b = b[b["x"].notna() & b["y"].notna()]
    pts = gpd.GeoDataFrame(b[["region", "closed"]], geometry=gpd.points_from_xy(b["x"].astype(float), b["y"].astype(float)),
                           crs=get(cfg, "bizreg.coord_crs")).to_crs(get(cfg, "market_area.crs"))
    poly = gpd.GeoDataFrame(markets[["market_id", "region"]].rename(columns={"region": "m_region"}),
                            geometry=markets["geometry_wkt"].map(wkt.loads), crs=get(cfg, "market_area.crs"))
    j = gpd.sjoin(pts, poly, how="inner", predicate="within")
    j = j[j["region"].eq(j["m_region"])]
    g = j.groupby("market_id").agg(n_base=("closed", "size"), n_closed=("closed", "sum")).reset_index()
    g["closure_rate"] = g["n_closed"] / g["n_base"]
    return g


def capacity_index(frame: pd.DataFrame, group_col: str = "region") -> pd.Series:
    """
    회복력 부족 지수(0~1, 클수록 취약)를 냄
    입력: frame 단위 표 (지역 × 업종, 상권, 행정동 등; per_store_sales 원, closure_rate 0~1) / group_col 백분위를 낼 묶음 열 (기본 region)
    출력: 열 (frame과 같은 행) — 지수 0~1
    알고리즘
    1. 점포당 매출 작음 = 1 − 묶음 안 백분위 + 1 ÷ 묶음 안 개수 (가장 작은 것이 1)
    2. 폐업률 높음 = 묶음 안 백분위
    3. 두 값의 평균 (폐업률이 없으면 점포당 매출만)
    """
    small = 1 - percentile_within(frame["per_store_sales"], frame[group_col]) + 1 / frame.groupby(group_col)["per_store_sales"].transform("count")
    closure = percentile_within(frame["closure_rate"], frame[group_col])
    return pd.concat([small, closure], axis=1).mean(axis=1, skipna=True)


def assign_types(frame: pd.DataFrame, damage_col: str, capacity_col: str, share: float, group_col: str = "region") -> pd.Series:
    """
    지역 안 피해 상위와 회복력 부족 상위로 4유형을 나눔
    입력: frame 단위 표 (지역 × 업종 또는 상권) / damage_col 피해 열 (순기대피해율 등, 0~1) / capacity_col 회복력 부족 열 (0~1)
        / share 상위 비율 (예: 0.3) / group_col 묶음 열 (기본 region)
    출력: 열 (frame과 같은 행) — 유형 1~4 (1 피해 큼·회복력 낮음, 2 피해 큼·회복력 높음, 3 피해 작음·회복력 낮음, 4 피해 작음·회복력 높음)
    알고리즘
    1. 묶음 안에서 피해·회복력 부족을 큰 순으로 순위 매김 (같은 값은 먼저 나온 순)
    2. k = ceil(묶음 안 개수 × share)
    3. 순위 k 안이면 상위, 둘 다 상위 1, 피해만 2, 회복력 부족만 3, 나머지 4
    """
    dmg = frame[damage_col].groupby(frame[group_col]).rank(ascending=False, method="first")
    cap = frame[capacity_col].groupby(frame[group_col]).rank(ascending=False, method="first")
    n = frame.groupby(group_col)[damage_col].transform("count")
    k = np.ceil(n * share)
    high_d, high_c = dmg.le(k), cap.le(k)
    return pd.Series(np.select([high_d & high_c, high_d & ~high_c, ~high_d & high_c], [1, 2, 3], 4), index=frame.index)


# ==============================================================================================================
# 6. 상권(2차): 지역 × 업종 값을 상권의 업종 구성으로 나눈다
# ==============================================================================================================
def market_values(composition: pd.DataFrame, cell_rate: pd.DataFrame) -> pd.DataFrame:
    """
    상권마다 하반기 기대피해를 업종 구성으로 나눠 냄
    입력: composition 상권 × 묶음 표 (market_id, region, bundle, est_sales 184일 추정 매출 원, n_store)
        / cell_rate 지역 × 업종 기대피해율 표 (region, ksic_group, rate = 기대피해 ÷ 184일 매출; draw 열이 있으면 추출 × 지역 × 업종)
    출력: 표 (상권 행, draw가 있으면 상권 × 추출) — expected(하반기 기대피해, 원), est_sales(추정 매출 합, 원), covered_sales(rate가 있는 묶음의 매출 합, 원)
    알고리즘
    1. 묶음 이름에서 KSIC 소분류(ksic_group)를 뽑음
    2. 지역 × 업종 rate를 붙이고 피해 = 추정 매출 × rate (rate가 없으면 0)
    3. 상권(과 추출)마다 피해 합, 매출 합, rate가 있는 묶음의 매출 합을 냄
    """
    comp = composition.copy()
    comp["ksic_group"] = analysis.bundle_ksic(comp["bundle"])
    keys = ["region", "ksic_group"] + (["draw"] if "draw" in cell_rate.columns else [])
    m = comp.merge(cell_rate, on=["region", "ksic_group"], how="left")
    m["damage"] = m["est_sales"] * m["rate"].fillna(0.0)
    by = ["market_id", "region"] + (["draw"] if "draw" in cell_rate.columns else [])
    return m.groupby(by, as_index=False).agg(expected=("damage", "sum"), est_sales=("est_sales", "sum"),
                                             covered_sales=("est_sales", lambda s: s[m.loc[s.index, "rate"].notna()].sum()))


def allocation_noise(cfg: dict) -> pd.DataFrame:
    """
    경기에서 잰 행정동 배분 오차를 행정동 × 업종 표로 냄 (상권·행정동 배분의 오차를 가늠하는 데 씀)
    입력: cfg 설정(settings.md, 여기서는 안 씀)
    출력: 표 (경기 행정동 × 업종, 그 업종 점포가 있는 행정동만) — city, dong, g(업종), amt(실제, 원), allocated(나눈 값, 원), log_ratio(log(실제 ÷ 나눈 값))
    알고리즘
    1. 배분 규칙 시험(code/allocation/learn_weights.py, 그 시를 빼고 배운 고른 방식)의 기간 오차 표를 읽음 (2025년 7~12월 매달 22일~말일 합계)
    2. 경기 학습 입력의 점포 수를 행정동 × 업종마다 합쳐 붙임
    3. 점포가 없는 행정동은 뺌 (강남·춘천의 상권 × 묶음 추정 매출은 점포가 있는 곳에만 있고, 점포가 없으면 나눈 값이 0원에 가까워 비가 수억 배로 커짐)
    4. 열 이름을 amt·allocated로 바꿔 돌려줌
    """
    period = pd.read_parquet(analysis.allocation_result(analysis.LEARN_DIR, "기간_오차.parquet"))
    stores = pd.read_parquet(analysis.allocation_result("경기_학습_입력", "stores.parquet"))
    store_count = stores.groupby(["city", "dong", "g"], as_index=False)["n"].sum()
    period = period.merge(store_count, on=["city", "dong", "g"], how="left")
    period = period[period["n"].fillna(0).gt(0)]
    return period.rename(columns={"actual": "amt", "prediction": "allocated"})[["city", "dong", "g", "amt", "allocated", "log_ratio"]].reset_index(drop=True)


def market_type_draws(cfg: dict, composition: pd.DataFrame, rate_draws: pd.DataFrame, closure: pd.DataFrame,
                      noise: pd.DataFrame) -> pd.DataFrame:
    """
    상권 4유형을 추출마다 다시 내 안정성을 잼
    입력: cfg 설정(settings.md support.priority) / composition 상권 × 묶음 표 (est_sales 원, n_store) / rate_draws 추출값 표 (추출 × 지역 × 업종, rate 0~1)
        / closure 상권 폐업률 표 (market_id, closure_rate) / noise 경기 행정동 × 업종 배분 오차 표 (allocation_noise 결과, log_ratio)
    출력: 표 (추출 × 상권, support.priority.n_draws번) — market_id, region, draw, type(1~4)
    알고리즘
    1. 업종마다 배분 오차 배율 exp(log_ratio) 모음을 만듦 (그 업종 값이 없으면 전체 모음)
    2. 추출 b마다 효과 추출값 하나를 차례로 고름 (b를 추출값 수로 나눈 나머지)
    3. 상권 × 묶음 추정 매출에 같은 업종 배율을 하나씩 복원추출해 곱함
    4. 피해 = 매출 × 업종 rate, 상권마다 합해 기대피해율과 점포당 매출을 냄
    5. 폐업률을 붙여 capacity_index, assign_types(top_share)로 유형을 냄
    """
    p = get(cfg, "support.priority")
    rng = np.random.default_rng(p["seed"])
    comp = composition.copy()
    comp["ksic_group"] = analysis.bundle_ksic(comp["bundle"])
    ratio_by_g = {g: np.exp(s.to_numpy()) for g, s in noise.groupby("g")["log_ratio"]}
    pooled = np.exp(noise["log_ratio"].to_numpy())
    draw_ids = np.sort(rate_draws["draw"].unique())
    rates = {d: r.set_index(["region", "ksic_group"])["rate"] for d, r in rate_draws.groupby("draw")}
    stores = comp.groupby("market_id")["n_store"].sum()
    out = []
    for b in range(p["n_draws"]):
        r = rates[draw_ids[b % len(draw_ids)]]
        mult = np.array([rng.choice(ratio_by_g.get(g, pooled)) for g in comp["ksic_group"]])
        sales = comp["est_sales"].to_numpy() * mult
        rate = r.reindex(pd.MultiIndex.from_frame(comp[["region", "ksic_group"]])).fillna(0.0).to_numpy()
        f = pd.DataFrame({"market_id": comp["market_id"], "region": comp["region"], "sales": sales, "damage": sales * rate})
        m = f.groupby(["market_id", "region"], as_index=False)[["sales", "damage"]].sum()
        m["exp_rate"] = m["damage"] / m["sales"]
        m["per_store_sales"] = m["sales"] / m["market_id"].map(stores)
        m = m.merge(closure[["market_id", "closure_rate"]], on="market_id", how="left")
        m["capacity"] = capacity_index(m)
        m["type"] = assign_types(m, "exp_rate", "capacity", p["top_share"])
        out.append(m[["market_id", "region", "type"]].assign(draw=b))
    return pd.concat(out, ignore_index=True)


def stability_label(cfg: dict, p_type1: pd.Series) -> pd.Series:
    """
    1유형에 드는 비율로 안정성 글을 붙임
    입력: cfg 설정(settings.md support.priority.stable) / p_type1 1유형 비율 열 (0~1)
    출력: 열 (p_type1과 같은 행) — "확정"·"검토"·"보류"
    알고리즘
    1. confirm 이상이면 확정, review 이상이면 검토, 그 밑은 보류
    """
    s = get(cfg, "support.priority.stable")
    return pd.Series(np.select([p_type1 >= s["confirm"], p_type1 >= s["review"]], ["확정", "검토"], "보류"), index=p_type1.index)


# ==============================================================================================================
# 7. 경기 백테스트
# ==============================================================================================================
def gyeonggi_t_ref(table: pd.DataFrame) -> dict:
    """
    경기 시마다 기준 기온을 냄
    입력: table 팀 공유 표 (지역 × 업종 × 날)
    출력: dict {시: 기준 기온(℃)}
    알고리즘
    1. reference_temperature를 "경기" 자료로 부름 (강남·춘천과 같은 규칙: 7~8월 폭염이 아닌 날 일최고기온의 중앙값)
    """
    return reference_temperature(table, "경기")


def observed_event_rate(sales: pd.DataFrame, days: pd.DataFrame, keys: list[str], event: str = "rain") -> pd.DataFrame:
    """
    모형 없이 이상기상일 매출 변화(%)와 감소액(원)을 잼
    입력: sales 매출 표 (keys × 날, city·date·amt 원) / days 시 × 날 표 (city, date, month, offday 쉬는 날, normal 평상시, <event> 표시)
        / keys 묶을 열 / event "rain" 또는 "heat"
    출력: 표 (keys 조합마다 1행) — event_sales(이상기상일 매출 합, 원), base_sales(기준 합, 원), n_event_days, observed_pct(%), observed_loss(기준 − 실제, 원)
    알고리즘
    1. 매출에 날 정보를 붙임
    2. 기준 = keys × 달 × 날 유형(평일/쉬는 날)마다 평상시 날 매출 평균
    3. 이상기상일 행에 기준을 붙여 keys마다 실제 합·기준 합·날 수를 냄
    4. observed_pct = (실제 합 ÷ 기준 합 − 1) × 100, observed_loss = 기준 합 − 실제 합
    """
    s = sales.merge(days[["city", "date", "month", "offday", "normal", event]], on=["city", "date"])
    base = s[s["normal"].astype(bool)].groupby(keys + ["month", "offday"])["amt"].mean().rename("base").reset_index()
    ev = s[s[event].astype(bool)].merge(base, on=keys + ["month", "offday"], how="inner")
    out = ev.groupby(keys).agg(event_sales=("amt", "sum"), base_sales=("base", "sum"), n_event_days=("date", "nunique")).reset_index()
    out["observed_pct"] = (out["event_sales"] / out["base_sales"] - 1) * 100
    out["observed_loss"] = out["base_sales"] - out["event_sales"]
    return out


def precision_at(pred: pd.Series, obs: pd.Series, share: float) -> float:
    """
    예측 상위 share 가운데 실제로도 상위 share에 든 비율을 냄
    입력: pred 예측 값 열 (클수록 위) / obs 실제 값 열 (같은 index, 클수록 위) / share 상위 비율 (0~1)
    출력: 실수 0~1
    알고리즘
    1. k = ceil(개수 × share), 최소 1
    2. 예측·실제 각각 큰 순 상위 k개의 index를 고름
    3. 겹친 개수 ÷ k
    """
    k = max(1, int(np.ceil(len(pred) * share)))
    top_pred = set(pred.sort_values(ascending=False).index[:k])
    top_obs = set(obs.sort_values(ascending=False).index[:k])
    return len(top_pred & top_obs) / k


def gyeonggi_predicted_effects(cfg: dict, table: pd.DataFrame) -> pd.DataFrame:
    """
    경기 학습 해로 HGAM을 맞춰 시 × 업종 효과와 하루 피해액을 냄
    입력: cfg 설정(settings.md support.backtest) / table 팀 공유 표 (지역 × 업종 × 날)
    출력: 표 (경기 시 × 업종, 8개 시 × 13업종) — cell_effects와 같은 열 (log_rain·log_heat 등 log, loss_* 하루 원)
    알고리즘
    1. support.backtest.dataset 자료의 학습 해(train_years) 행만 남김
    2. fit_hgam으로 맞춤
    3. 경기 기준 기온(gyeonggi_t_ref)으로 weather_changes → cell_effects
    """
    years = get(cfg, "support.backtest.train_years")
    rows = table[table["data"].eq(get(cfg, "support.backtest.dataset")) & table["year"].isin(years)].reset_index(drop=True)
    f = fit_hgam(cfg, rows)
    return cell_effects(weather_changes(f, rows, gyeonggi_t_ref(table)))


def backtest(cfg: dict, table: pd.DataFrame, alloc_sales: pd.DataFrame, alloc_days: pd.DataFrame, event: str = "rain",
             predicted: pd.DataFrame | None = None) -> dict:
    """
    학습 해로 고른 업종·행정동 순위가 시험 해의 실제 이상기상일 감소와 맞는지 시마다 잼
    입력: cfg 설정(settings.md support.backtest) / table 팀 공유 표 / alloc_sales 경기 시 × 행정동 × 업종 × 날 매출 표 (city, dong, g, date, amt 원)
        / alloc_days 경기 시 × 날 표 (month, offday, normal, rain·heat) / event "rain"(강수일) 또는 "heat"(폭염일)
        / predicted gyeonggi_predicted_effects 결과 (없으면 여기서 맞춤, 같은 모형을 두 번 맞추지 않으려고 넘김)
    출력: dict {"industry": 시별 지표 표 (n, spearman, precision_top), "industry_rows": 시 × 업종 행,
        "dong": 시별 지표 표 (n, spearman_rate, precision_rate, spearman_loss, precision_loss, precision_loss_size_only), "dong_rows": 시 × 행정동 행}
    알고리즘
    1. 예측 효과(%) = (exp(log_<event>) − 1) × 100, 매출을 학습 해·시험 해로 나눔
    2. 업종: 시험 해 시 × 업종 관측 변화율(observed_event_rate)과 예측을 맞대고, 시마다 스피어만 상관과 상위 top_share 적중률(감소가 큰 쪽)
    3. 행정동 예측 변화율 = 학습 해 행정동 안 업종 매출 비중으로 시 업종 예측을 가중 평균
    4. 시험 해 행정동 관측 변화율·감소액을 붙이고, 시 매출 비중이 min_dong_sales_share보다 작은 행정동은 뺌
    5. 예측 감소액 = −예측 변화율 × 학습 해 매출
    6. 시마다 변화율·감소액의 스피어만 상관과 적중률, 기준선 "학습 해 매출 규모 순"의 감소액 적중률을 냄 (변화율 기준선은 무작위 = top_share)
    """
    p = get(cfg, "support.backtest")
    pred = (gyeonggi_predicted_effects(cfg, table) if predicted is None else predicted).copy()
    pred["pred_pct"] = np.expm1(pred[f"log_{event}"]) * 100
    sales = alloc_sales.copy()
    sales["year"] = sales["date"].dt.year
    days = alloc_days.copy()
    days["date"] = pd.to_datetime(days["date"])
    cities = sorted(set(pred["region"]))
    test = sales[sales["year"].eq(p["test_year"]) & sales["city"].isin(cities)]
    train = sales[sales["year"].isin(p["train_years"]) & sales["city"].isin(cities)]
    # 업종
    obs_g = observed_event_rate(test.rename(columns={"g": "ksic_group"}), days, ["city", "ksic_group"], event)
    ind = obs_g.merge(pred.rename(columns={"region": "city"})[["city", "ksic_group", "pred_pct"]], on=["city", "ksic_group"])
    ind_rows, dong_rows = [], []
    for city, g in ind.groupby("city"):
        g = g.set_index("ksic_group")
        ind_rows.append({"city": city, "n": len(g), "spearman": g["pred_pct"].corr(g["observed_pct"], method="spearman"),
                         "precision_top": precision_at(-g["pred_pct"], -g["observed_pct"], p["top_share"])})
    # 행정동
    w = train.groupby(["city", "dong", "g"])["amt"].sum().rename("amt").reset_index()
    w["share"] = w["amt"] / w.groupby(["city", "dong"])["amt"].transform("sum")
    w = w.merge(pred.rename(columns={"region": "city", "ksic_group": "g"})[["city", "g", "pred_pct"]], on=["city", "g"])
    dpred = w.groupby(["city", "dong"]).apply(lambda q: np.average(q["pred_pct"], weights=q["share"]), include_groups=False).rename("pred_pct").reset_index()
    size = train.groupby(["city", "dong"])["amt"].sum().rename("train_sales").reset_index()
    size["city_share"] = size["train_sales"] / size.groupby("city")["train_sales"].transform("sum")
    obs_d = observed_event_rate(test.groupby(["city", "dong", "date"], as_index=False)["amt"].sum(), days, ["city", "dong"], event)
    dd = obs_d.merge(dpred, on=["city", "dong"]).merge(size, on=["city", "dong"])
    dd = dd[dd["city_share"].ge(p["min_dong_sales_share"])]
    dd["pred_loss"] = -dd["pred_pct"] * dd["train_sales"]
    for city, g in dd.groupby("city"):
        g = g.set_index("dong")
        dong_rows.append({"city": city, "n": len(g),
                          "spearman_rate": g["pred_pct"].corr(g["observed_pct"], method="spearman"),
                          "precision_rate": precision_at(-g["pred_pct"], -g["observed_pct"], p["top_share"]),
                          "spearman_loss": g["pred_loss"].corr(g["observed_loss"], method="spearman"),
                          "precision_loss": precision_at(g["pred_loss"], g["observed_loss"], p["top_share"]),
                          "precision_loss_size_only": precision_at(g["train_sales"], g["observed_loss"], p["top_share"])})
    return {"industry": pd.DataFrame(ind_rows), "dong": pd.DataFrame(dong_rows), "industry_rows": ind, "dong_rows": dd}


# ==============================================================================================================
# 8. 카드 문장
# ==============================================================================================================
def won(x: float) -> str:
    """
    원 금액을 만 원·억 원 글로 바꿈
    입력: x 금액(원)
    출력: 글 (예: "3.2억 원", "1,250만 원", 빈 값이면 "—")
    알고리즘
    1. 빈 값이면 "—"
    2. 절댓값이 1억 이상이면 억 원(소수 한 자리), 아니면 만 원(정수, 천 단위 쉼표)
    """
    if pd.isna(x):
        return "—"
    a = abs(x)
    if a >= 1e8:
        return f"{x / 1e8:,.1f}억 원"
    return f"{x / 1e4:,.0f}만 원"


def pct(x: float, digits: int = 1) -> str:
    """
    퍼센트 값을 부호 붙은 글로 바꿈
    입력: x 값(%) / digits 소수 자리 수
    출력: 글 (예: "+3.1%", 빈 값이면 "—")
    알고리즘
    1. 빈 값이면 "—", 아니면 부호와 digits 자리로 적고 % 붙임
    """
    return "—" if pd.isna(x) else f"{x:+.{digits}f}%"


LONG_TERM = {
    1: ("재난 직후 짧고 집중된 유동성 지원. 소액(2천만원 미만)·장기 반복 지원은 효과가 없었고 2천만원 이상 지원에서 매출 +14.4% (④ 22쪽) [문헌 인용]. "
        "피해가 되풀이돼 구조적 부진으로 굳은 사업주는 사업이 아니라 사람을 보호(자영업자 고용보험 가입 확대·재기 지원, ④ 27쪽) [문헌 인용]"),
    2: ("예방형: 강수 예보와 연동한 안내(금·토요일 비에 감소폭이 더 큼, ① 6쪽), 배달·온라인 판로(전자상거래는 날씨 영향이 유의하지 않음. 다만 결제대행사가 있는 서울·경기 기준, ① 4쪽) [문헌 인용]. "
        "비 오는 날 영업을 돕는 시설 개선(차양·출입구 등) [제안]"),
    3: ("기후 피해보다 구조적 취약이 큼: 기후 재난 지원이 아니라 상시 안전망으로(사람 보호, ④ 27쪽). "
        "저생산성 업체에 대한 금융지원은 지역 안 다른 업체 매출을 줄였다(④ 24쪽) [문헌 인용]"),
    4: "지켜보기: 예보 연동 안내만 [제안]",
}


def cell_card(r) -> dict:
    """
    지역 × 업종 카드 한 장의 항목 글을 만듦 (항목마다 근거 표시)
    입력: r 14 노트북 cells 표의 한 행 (지역 × 업종; 효과 %, 피해 원, 순피해 비율, 자격, 유형, 쿠폰 열)
    출력: dict {title, damage, select, coupon, long_term, heat} — 글
    알고리즘
    1. damage: 강수일·폭염일을 같은 단계로 하루 효과(구간), 하루 피해액, 하반기 기대피해(구간), 하루 순피해와 순피해 비율을 적음
    2. 자격이 있으면 지원 판단에 넣는 하반기 순기대피해(비·폭염)를, 큰 매장 몫이 있으면 소상공인 피해는 더 작다는 주의를 덧붙임
    3. select: 자격 미달이면 "자격 미달" 글, 아니면 유형과 1유형 확률·안정성
    4. coupon: 등급 X면 권하지 않음 / 자격 미달이면 계산 안 함 / A·B인데 쿠폰 적용 아님이면 순피해 0 / A·B면 메우는 금액·비율과 필요 예산 배수
       / 나머지는 근거 없음; 사용처 주의가 있으면 붙임
    5. long_term: 자격이 있으면 그 유형의 장기 대응, 없으면 1·3유형은 3유형 문장, 2·4유형은 4유형 문장
    6. heat: 폭염일 효과(구간)와 피해 금액에 넣는지
    """
    title = f"{r['region']} · {r['industry']}"
    rain_part = (f"강수일 하루 매출 {pct(r['rain_pct'])} (95% 구간 {pct(r['rain_lo'])}~{pct(r['rain_hi'])}), 하루 {won(r['loss_rain'])}, "
                 f"하반기 기대피해 {won(r['expected'])} (구간 {won(r['exp_lo'])}~{won(r['exp_hi'])}), 다음 날 되돌아옴을 뺀 하루 순피해 {won(r['net_loss_day'])} "
                 f"(순피해 비율 {r['net_ratio_used']:.2f})")
    heat_part = (f"폭염일 하루 매출 {pct(r['heat_pct'])} (95% 구간 {pct(r['heat_lo'])}~{pct(r['heat_hi'])}), 하루 {won(r['loss_heat'])}, "
                 f"하반기 기대피해 {won(r['expected_heat'])} (구간 {won(r['exp_heat_lo'])}~{won(r['exp_heat_hi'])}), 하루 순피해 {won(r['net_loss_day_heat'])} "
                 f"(순피해 비율 {r['net_ratio_heat']:.2f})")
    damage = (f"{rain_part}. {heat_part} [우리 자료, 신한카드 결제 기준. 순피해 비율은 추론: 경기 2022~2024년 업종 비율]")
    if r["eligible"]:
        damage += (f". 지원 판단에 넣는 하반기 순기대피해 {won(r['net_expected'])} (비 {won(r['net_expected_rain'])}, 폭염 {won(r['net_expected_heat'])}. "
                   f"효과의 95% 구간이 0을 포함하는 쪽은 0)")
    if r.get("big_store_share", 0) and r["big_store_share"] > 0:
        damage += f". 이 칸 매출의 {r['big_store_share']:.0%}는 백화점·쇼핑몰·면세점 몫 [우리 자료: 업종 대응표]이라 소상공인 피해는 이보다 작음 [추론]"
    if not r["eligible"]:
        select = "자격 미달: 강수일·폭염일 효과의 95% 구간이 모두 0을 포함 → 피해가 있다고 말할 수 없음 [우리 자료]"
    else:
        stable = f", {r['stability']}" if r["stability"] else ""
        select = f"{TYPE_KR[r['type']]} (1유형 확률 {r['p_type1']:.0%}{stable}) [우리 자료]"
    if r["grade"] == "X":
        coupon = f"쿠폰은 권하지 않음: {r['basis']} [문헌 인용]"
    elif not r["eligible"]:
        coupon = f"피해가 있다고 말할 수 없어 감쇄를 계산하지 않음 (참고: 쿠폰 근거 {r['grade']}, {r['basis']}) [문헌 인용]"
    elif r["grade"] in ("A", "B") and not r["coupon_applies"]:
        coupon = (f"순피해 0: 경기에서 이 업종의 손실은 다음 날 모두 되돌아옴 → 쿠폰으로 메울 손실이 없음, 예보 연동 안내로 충분 [추론]. "
                  f"(참고: 쿠폰 근거 {r['grade']}, {r['basis']} [문헌 인용])")
    elif r["grade"] in ("A", "B"):
        coupon = (f"근거 {r['grade']}: {r['basis']} [문헌 인용]. 하반기 순기대피해 {won(r['net_expected'])}와 같은 예산의 쿠폰을 사용처를 이 업종으로 묶어 쓰면 "
                  f"약 {won(r['offset_amount_point'])}({won(r['offset_amount_low'])}~{won(r['offset_amount_high'])}), 곧 손실의 약 {r['offset_point']:.0%}"
                  f"({r['offset_low']:.0%}~{r['offset_high']:.0%})를 메움. 손실을 모두 메우려면 순피해의 약 {1 / r['offset_point']:.1f}배 예산 "
                  f"[문헌 적용: ⑤의 전국 재정 투입 대비 사용처 추가 매출 비율, 지역·업종별 값은 원문에 없음]")
    else:
        coupon = f"쿠폰 감쇄 근거 없음: {r['basis']} [문헌 인용] → 예방형 대응과 유동성 지원으로"
    if r["usable_note"]:
        coupon += f". 주의: {r['usable_note']}"
    long_term = LONG_TERM[r["type"]] if r["eligible"] else LONG_TERM[3 if r["type"] in (1, 3) else 4]
    heat_state = "피해 금액과 선정에 넣음" if r["eligible_heat"] else "95% 구간이 0을 포함해 피해 금액에 넣지 않음 (강수일과 같은 자격 규칙)"
    heat = f"폭염일 매출 {pct(r['heat_pct'])} (95% 구간 {pct(r['heat_lo'])}~{pct(r['heat_hi'])}): {heat_state} [우리 자료]"
    return {"title": title, "damage": damage, "select": select, "coupon": coupon, "long_term": long_term, "heat": heat}


LONG_TERM_SHORT = {
    1: "재난 직후 짧고 집중된 유동성 지원(2천만원 이상에서 효과, ④ 22쪽), 피해가 되풀이된 사업주는 사람 보호(④ 27쪽) [문헌 인용]",
    2: "예방형: 강수 예보 연동 안내(① 6쪽), 배달·온라인 판로(① 4쪽) [문헌 인용], 비 오는 날 영업을 돕는 시설 개선 [제안]",
    3: "기후 재난 지원보다 상시 안전망(④ 27쪽) [문헌 인용]",
    4: "지켜보기: 예보 연동 안내만 [제안]",
}
TYPE_SHORT = {1: "1유형(피해 큼 · 회복력 낮음, 우선 지원)", 2: "2유형(피해 큼 · 회복력 높음, 예방형)",
              3: "3유형(피해 작음 · 회복력 낮음)", 4: "4유형(피해 작음 · 회복력 높음, 지켜보기)"}


def response_card_text(r) -> str:
    """
    웹페이지 대응 카드의 지역 한 줄(HTML)을 만듦
    입력: r 14 노트북 cells 표의 한 행 (지역 × 업종, cell_card와 같은 열)
    출력: 글 (HTML, "<b>지역</b>: 머리<br>· 단기: ...<br>· 장기: ...")
    알고리즘
    1. 머리: 자격 미달이면 효과의 95% 구간이 모두 0을 포함한다는 글, 아니면 유형·안정성·효과·하반기 순기대피해
    2. 단기: 등급 X면 권하지 않음 / 자격 미달이면 계산 안 함 / A·B인데 쿠폰 적용 아님이면 순피해 0 / A·B면 메우는 금액·비율 / 나머지는 근거 없음
    3. 장기: 자격이 있으면 그 유형의 짧은 대응, 없으면 1·3유형은 3유형 문장, 2·4유형은 4유형 문장
    """
    effects = (f"강수일 {pct(r['rain_pct'])} (95% 구간 {pct(r['rain_lo'])}~{pct(r['rain_hi'])}) · "
               f"폭염일 {pct(r['heat_pct'])} (95% 구간 {pct(r['heat_lo'])}~{pct(r['heat_hi'])})")
    if not r["eligible"]:
        head = f"자격 미달: {effects}의 95% 구간이 모두 0을 포함 [우리 자료]"
    else:
        stable = f", {r['stability']}" if r["stability"] else ""
        head = f"{TYPE_SHORT[r['type']]}{stable} · {effects} · 하반기 순기대피해 {won(r['net_expected'])} [우리 자료]"
    if r["grade"] == "X":
        coupon = "쿠폰 권하지 않음(⑤ 병·의원 사용처 매출 감소) [문헌 인용]"
    elif not r["eligible"]:
        coupon = "피해가 불확실해 쿠폰 감쇄를 계산하지 않음"
    elif r["grade"] in ("A", "B") and not r["coupon_applies"]:
        coupon = "순피해 0(경기에서 다음 날 모두 되돌아옴) → 쿠폰으로 메울 손실 없음 [추론]"
    elif r["grade"] in ("A", "B"):
        coupon = (f"쿠폰(근거 {r['grade']}): 순기대피해와 같은 예산이면 약 {won(r['offset_amount_point'])}, 곧 손실의 {r['offset_point']:.0%}"
                  f"({r['offset_low']:.0%}~{r['offset_high']:.0%}) 메움 [문헌 적용]")
    else:
        coupon = "쿠폰 근거 없음(⑤에 이 지역·업종의 양(+)의 값이 없음) [문헌 인용]"
    long_term = LONG_TERM_SHORT[r["type"]] if r["eligible"] else LONG_TERM_SHORT[3 if r["type"] in (1, 3) else 4]
    return f"<b>{r['region']}</b>: {head}<br>· 단기: {coupon}<br>· 장기: {long_term}"


def response_cards(template: pd.DataFrame, cells: pd.DataFrame, big_share: dict) -> pd.DataFrame:
    """
    웹페이지 대응 카드 표를 14 노트북 결과로 채운 초안을 만듦
    입력: template 지금의 response_cards.csv (업종 묶음 행, industry_group·title) / cells 지역 × 업종 표 (26행)
        / big_share {지역: 종합 소매(471) 매출 가운데 백화점·쇼핑몰·면세점 몫 0~1}
    출력: 표 (template와 같은 행) — industry_group, title(그대로), text(HTML), status("draft_14")
    알고리즘
    1. 묶음마다 앞 세 자리 KSIC 소분류로 cells의 강남·춘천 행을 찾음
    2. 없으면 "상권 추정 제외 업종"은 그 설명 글, 나머지는 분석 업종(공통 업종 13개) 밖이라 판정하지 않는다는 글
    3. 있으면 지역마다 response_card_text 한 줄
    4. 471이면 종합 소매 전체 값이라는 주의, 강남 큰 매장 몫이 있으면 그 비중과 소상공인 피해가 더 작다는 글을 덧붙임
    5. 계산 방식 주석 한 줄을 붙이고 줄을 <br>로 이음
    """
    out = template[["industry_group", "title"]].copy()
    texts = []
    for g in out["industry_group"]:
        k = g.split("-")[0]
        sub = cells[cells["ksic_group"].eq(k)].sort_values("region")
        if sub.empty:
            if g == "상권 추정 제외 업종":
                texts.append("상가정보에 짝이 되는 점포가 없어 상권 추정에서 빠진 카드 업종 7개(백화점·면세점·쇼핑몰·택시·고속버스/철도/여객선·주차장·영화/공연)입니다. "
                             "상권 단위로는 판정하지 않습니다. 백화점·면세점·쇼핑몰은 HGAM에서 종합 소매(471)에 들어 있어 그 카드를 봅니다. "
                             "백화점·면세점은 소비쿠폰 사용불가 업종입니다(⑤ 3쪽 각주 2) [문헌 인용].")
            else:
                texts.append("분석 업종(공통 업종 13개) 밖의 업종이라 효과를 내지 않았고, 지원 대상 판정을 하지 않습니다.")
            continue
        lines = [response_card_text(r) for r in sub.to_dict("records")]
        if k == "471":
            note = "종합 소매(471) 전체의 값입니다. 편의점·슈퍼·할인점·기타를 나눈 효과는 없습니다."
            if big_share.get("강남", 0) > 0:
                note += (f" 강남 종합 소매 매출의 {big_share['강남']:.0%}는 백화점·쇼핑몰·면세점 몫입니다 [우리 자료]. 백화점·면세점은 소비쿠폰 사용불가 업종(⑤ 3쪽 각주 2)이고 [문헌 인용], "
                         f"이 매장들은 대부분 소상공인 지원 대상이 아니라 소상공인 피해는 이보다 작습니다 [추론].")
            lines.append(note)
        lines.append("<small>강수일과 폭염일을 같은 방식으로 셈. 순피해는 경기 2022~2024년 업종 비율을 옮긴 값 [추론]. 자세한 근거는 14 노트북</small>")
        texts.append("<br>".join(lines))
    out["text"] = texts
    out["status"] = "draft_14"
    return out


# ==============================================================================================================
# 9. 상황별 정책표 (지역 × 업종마다 "어떤 상황에서 어떤 정책을 쓰는가")
# ==============================================================================================================
PREVENTION_TEXT = {"delivery": "배달·포장 판촉", "online": "온라인 주문·배송 판로",
                   "reschedule": "예약·방문을 맑은 날로 옮기도록 알림", "none": "대체 판로 없음"}


def situations(cfg: dict) -> pd.DataFrame:
    """
    상황 네 가지(비 예보, 비 온 뒤, 해마다 되풀이, 폭염)의 정의 표를 만듦 (기상현상의 단기 매출 영향만 다룸)
    입력: cfg 설정(settings.md weather.episode.events 기준값)
    출력: 표 (4행) — no, situation, when(언제, 기준값 mm·℃ 포함), horizon(시간 범위), basis(근거 표시)
    알고리즘
    1. 강수일·강한 비·폭염 기준값을 읽음
    2. 네 상황의 글에 기준값을 넣어 표로 만듦
    """
    ev = get(cfg, "weather.episode.events")
    rain, strong, heat = ev["rain"]["value"], ev["rain_strong"]["value"], ev["heat"]["value"]
    return pd.DataFrame([
        {"no": 1, "situation": "비 예보", "when": f"다음 날 일강수량 {rain}mm 이상 예보 (금·토요일이면 더 앞당겨)", "horizon": "비 오기 전 (예방)",
         "basis": "① 4·6쪽 [문헌 인용], 예방 수단은 [제안]"},
        {"no": 2, "situation": "비 온 뒤", "when": f"일강수량 {rain}mm 이상인 날이 이어진 기간(장마·집중호우)이 끝난 직후. 1시간 {strong}mm 이상 강한 비가 함께 오면 피해가 더 큼",
         "horizon": "단기 (1~2개월)", "basis": "피해는 [우리 자료], 쿠폰 상쇄는 ⑤ [문헌 적용]"},
        {"no": 3, "situation": "비·폭염 피해가 해마다 되풀이될 때", "when": "해마다 하반기에 비·폭염 피해가 쌓이는 칸. 순기대피해율(비 + 폭염)과 회복력 부족이 지역 안 상위 30%에 드는지로 4유형을 나눔",
         "horizon": "장기 (해마다)", "basis": "유형은 [우리 자료], 대응은 ④ [문헌 인용]"},
        {"no": 4, "situation": "폭염", "when": f"일최고기온 {heat}℃ 이상인 날이 이어진 기간이 끝난 직후", "horizon": "단기 (1~2개월)",
         "basis": "피해는 [우리 자료], 쿠폰 상쇄는 ⑤ [문헌 적용]. 폭염일 아침(06~11시) 매출이 오후에 견줘 약 10% 많은 것(07 노트북 N5)은 영업시간 조정의 참고로만 씀"},
    ])


def _after_event_row(r: dict, event: str) -> tuple:
    """
    상황 2(비 온 뒤)·4(폭염)의 정책 한 줄을 고름 (두 상황이 같은 규칙)
    입력: r 14 노트북 cells 표의 한 행 (지역 × 업종, + strong_pct·strong_lo·strong_hi %) / event "rain" 또는 "heat"
    출력: 튜플 (status, policy, numbers, basis, short) — 글 5개
    알고리즘
    1. event에 맞는 효과(%)·구간·자격·쿠폰 적용·하루 순피해(원)·하반기 순피해(원)를 고르고 수치 글을 만듦 (강수면 강한 비 효과도)
    2. 자격 없음: 구간 하한 > 0이면 "매출 지원 아님"(매출이 늘어남), 아니면 "해당 없음"
    3. 등급 X: "권하지 않음"
    4. 등급 A·B인데 쿠폰 적용 아님: "지원 불필요"(손실이 다음 날 되돌아옴)
    5. 쿠폰 적용: "적용", 하루·하반기 순피해와 감쇄율 p로 메우는 금액을 적음
    6. 나머지: "쿠폰 근거 없음", 대신 1유형이면 3번 유동성 지원, 아니면 비는 1번 예방·폭염은 예보 안내
    """
    if event == "rain":
        label, period, effect, lo, hi = "강수일", "강수 기간", r["rain_pct"], r["rain_lo"], r["rain_hi"]
        eligible, coupon, net_day, net_half = r["eligible_rain"], r["coupon_rain"], r["net_loss_day"], r["net_expected_rain"]
        strong_txt = f"; 강한 비가 함께 온 날 {pct(r['strong_pct'])} ({pct(r['strong_lo'])}~{pct(r['strong_hi'])})" if pd.notna(r.get("strong_pct")) else ""
    else:
        label, period, effect, lo, hi = "폭염일", "폭염 기간", r["heat_pct"], r["heat_lo"], r["heat_hi"]
        eligible, coupon, net_day, net_half = r["eligible_heat"], r["coupon_heat"], r["net_loss_day_heat"], r["net_expected_heat"]
        strong_txt = ""
    nums = f"{label} 하루 매출 {pct(effect)} (95% 구간 {pct(lo)}~{pct(hi)}){strong_txt}; 하루 순피해 {won(net_day)}"
    p = r["offset_point"]
    if not eligible:
        if lo > 0:
            return ("매출 지원 아님", f"매출 지원 대상 아님 ({label} 매출이 오히려 늘어남)", nums, "[우리 자료]", f"매출 지원 아님({pct(effect)})")
        return ("해당 없음", f"조치 없음: {label} 피해가 확인되지 않음", nums, "[우리 자료]", "—")
    if r["grade"] == "X":
        return ("권하지 않음", f"소비쿠폰은 권하지 않음: {r['basis']}", nums, "[문헌 인용]", "쿠폰 권하지 않음")
    if r["grade"] in ("A", "B") and not coupon:
        return ("지원 불필요", "지원 불필요: 손실이 다음 날 되돌아옴 (경기 순피해 비율 0)", nums, "[우리 자료], 되돌아옴은 [추론: 경기 비율]", "불필요(다음 날 회복)")
    if coupon:
        day_off = net_day * p
        return ("적용", (f"{period}이 끝난 직후, 그 기간 순피해만큼 소비쿠폰을 이 업종 사용처로 묶어 한시 지급 (효과는 1~2개월 안에 사라짐, ⑤ 11쪽). "
                         f"{label} 하루치 순피해 {won(net_day)}마다 같은 금액의 쿠폰이면 {won(day_off)}을 메움 "
                         f"(손실의 {p:.0%}, {r['offset_low']:.0%}~{r['offset_high']:.0%}). 하반기 전체: 순피해 {won(net_half)} → {won(net_half * p)}"
                         f". 근거 {r['grade']}: {r['basis']}"),
                nums, "피해는 [우리 자료], 상쇄는 [문헌 적용: ⑤ 전국 비율]", f"쿠폰: 하루 {won(net_day)} → {won(day_off)} 상쇄")
    fallback = "3번의 유동성 지원으로" if r["type"] == 1 else ("1번의 예방만" if event == "rain" else "폭염 예보 안내만")
    return ("쿠폰 근거 없음", f"소비쿠폰 근거 없음 ({r['basis']}) → {fallback}", nums, "[문헌 인용]", "쿠폰 근거 없음")


def policy_rows(cfg: dict, r: dict) -> list:
    """
    지역 × 업종 한 칸의 상황 1~4 정책 행을 만듦
    입력: cfg 설정(settings.md support.prevention) / r 14 노트북 cells 표의 한 행 (지역 × 업종, + strong_pct·strong_lo·strong_hi %)
    출력: list (dict 4개) — region, industry, ksic_group, type, eligible, no(1~4), status, policy, numbers, basis, short
    알고리즘
    1. 상황 1(비 예보): 강수 자격이 없으면 해당 없음 / 순피해 비율이 weak_net_ratio보다 작으면 안내만 / 아니면 예보 안내 + 업종 예방 수단(배달·온라인·예약 조정)
    2. 상황 2(비 온 뒤): _after_event_row(rain)
    3. 상황 3(해마다 되풀이, 비 + 폭염 순기대피해): 자격 있으면 유형별 장기 대응(1·2 적용, 3 상시 안전망, 4 지켜보기)
       / 자격 없고 1·3유형이면 상시 안전망 / 나머지 해당 없음
    4. 상황 4(폭염): _after_event_row(heat)
    5. 네 줄에 칸 정보와 번호를 붙임
    """
    prev = get(cfg, "support.prevention")
    ch = prev["channels"].get(str(r["ksic_group"]), "none")
    weak = r["net_ratio_used"] < prev["weak_net_ratio"]
    elig = bool(r["eligible"])
    rain_elig = bool(r["eligible_rain"])
    rain_txt = f"강수일 하루 매출 {pct(r['rain_pct'])} (95% 구간 {pct(r['rain_lo'])}~{pct(r['rain_hi'])})"
    out = []
    # 1. 비 예보
    if not rain_elig:
        out.append(("해당 없음", "조치 없음: 비 피해가 확인되지 않음", rain_txt, "[우리 자료]", "—"))
    elif weak:
        out.append(("가벼운 조치", f"예보 안내와 재고·인력 조정만: 손실의 {1 - r['net_ratio_used']:.0%}가 다음 날 되돌아옴",
                    f"{rain_txt}, 순피해 비율 {r['net_ratio_used']:.2f}", "[우리 자료], 되돌아옴은 [추론: 경기 비율]", "안내만"))
    else:
        tool = PREVENTION_TEXT[ch]
        policy = (f"예보 연동 안내 + {tool}" if ch != "none" else "예보 안내만 (대체 판로 없음)") + \
                 ". 금·토요일 비 예보면 더 앞당겨 안내 (① 6쪽: 금·토 비에 카드사용액 −8%, 다른 요일 −6%)"
        out.append(("적용", policy, f"{rain_txt}, 비 온 날 하루 순피해 {won(r['net_loss_day'])}",
                    "[제안], 수치는 [우리 자료]·[문헌 인용]", "안내+" + {"delivery": "배달·포장", "online": "온라인", "reschedule": "예약 조정", "none": ""}[ch] if ch != "none" else "안내만"))
    # 2. 비 온 뒤
    out.append(_after_event_row(r, "rain"))
    # 3. 해마다 되풀이 (비와 폭염을 합친 순기대피해)
    stable = f", {r['stability']}" if isinstance(r.get("stability"), str) and r["stability"] else ""
    nums3 = (f"하반기 순기대피해 {won(r['net_expected'])} (비 {won(r['net_expected_rain'])}, 폭염 {won(r['net_expected_heat'])}; "
             f"평년 강수일 {r['rain_days_per_year']:.1f}일, 폭염일 {r['heat_days_per_year']:.1f}일), 순기대피해율 {r['net_rate']:.2%}, "
             f"점포당 184일 매출 {won(r['per_store_sales'])}" + (f", 폐업률 {r['closure_rate']:.0%}" if pd.notna(r.get("closure_rate")) else ""))
    if elig:
        out.append(("적용" if r["type"] in (1, 2) else ("상시 안전망" if r["type"] == 3 else "지켜보기"),
                    f"{TYPE_SHORT[r['type']]}{stable}: {LONG_TERM_SHORT[r['type']]}", nums3, "유형은 [우리 자료]",
                    {1: "집중 유동성 지원", 2: "예방 투자", 3: "상시 안전망", 4: "지켜보기"}[r["type"]]))
    elif r["type"] in (1, 3):
        out.append(("상시 안전망", "기후 지원 대상은 아님. 회복력 부족(점포당 매출이 낮고 폐업률이 높음)은 상시 안전망으로 (④ 27쪽) [문헌 인용]",
                    nums3, "[우리 자료]", "상시 안전망(기후 무관)"))
    else:
        out.append(("해당 없음", "조치 없음", nums3, "[우리 자료]", "—"))
    # 4. 폭염 (2번과 같은 규칙. 폭염일 아침 매출이 많은 것은 영업시간 조정의 참고로 상황 정의에 적음)
    out.append(_after_event_row(r, "heat"))
    rows = []
    for no, (status, policy, numbers, basis, short) in enumerate(out, start=1):
        rows.append({"region": r["region"], "industry": r["industry"], "ksic_group": r["ksic_group"], "type": r["type"], "eligible": elig,
                     "no": no, "status": status, "policy": policy, "numbers": numbers, "basis": basis, "short": short})
    return rows


def policy_playbook(cfg: dict, cells: pd.DataFrame) -> pd.DataFrame:
    """
    모든 칸의 상황별 정책표(긴 표)를 만듦
    입력: cfg 설정(settings.md) / cells 지역 × 업종 표 (26행)
    출력: 표 (지역 × 업종 × 상황 = 26 × 4행) — policy_rows 열 + situation, when
    알고리즘
    1. 칸마다 policy_rows로 네 줄을 만들어 이음
    2. 상황 번호로 상황 이름과 "언제"를 붙임
    """
    sit = situations(cfg).set_index("no")
    rows = [x for r in cells.to_dict("records") for x in policy_rows(cfg, r)]
    pb = pd.DataFrame(rows)
    pb.insert(5, "situation", pb["no"].map(sit["situation"]))
    pb.insert(6, "when", pb["no"].map(sit["when"]))
    return pb


def region_policy_summary(cells: pd.DataFrame, region_eff: pd.DataFrame) -> dict:
    """
    지역마다 정책 방향 문장 목록을 만듦
    입력: cells 지역 × 업종 표 (26행) / region_eff 지역 효과 표 (지역 × 항, region_effects 결과, %)
    출력: dict {지역: [문장]}
    알고리즘
    1. 지역 전체 강수일·폭염일 효과(구간)
    2. 비·폭염 피해가 확인된 업종 수와 하반기 순기대피해 합계(원)
    3. 1유형·2유형 업종 이름 (순기대피해 큰 순)
    4. 소비쿠폰: 수도권이면 쿠폰보다 유동성 지원·예방이 중심, 비수도권이면 메우는 금액과 함께 한시 쿠폰이 맞는 지역
    5. 폭염: 피해 업종이 있으면 업종과 금액, 없으면 매출 지원 없음; 아침 매출 참고 글을 덧붙임
    """
    out = {}
    for region, g in cells.groupby("region"):
        re_ = region_eff.set_index(["region", "term"])
        rain = re_.loc[(region, "rain")]
        heat = re_.loc[(region, "heat")]
        el = g[g["eligible"]]
        rain_el = g[g["eligible_rain"]]
        heat_el = g[g["eligible_heat"]]
        cp = g[g["coupon_applies"]]
        t1 = el[el["type"].eq(1)].sort_values("net_expected", ascending=False)
        t2 = el[el["type"].eq(2)].sort_values("net_expected", ascending=False)
        cls = g["region_class"].iloc[0]
        lines = [
            f"강수일 지역 전체 매출 {pct(rain['effect_pct'])} (95% 구간 {pct(rain['lo'])}~{pct(rain['hi'])}), 폭염일 {pct(heat['effect_pct'])} "
            f"(95% 구간 {pct(heat['lo'])}~{pct(heat['hi'])}) [우리 자료]",
            f"비 피해가 확인된 업종 {len(rain_el)}개, 폭염 피해가 확인된 업종 {len(heat_el)}개 / {len(g)}개. "
            f"하반기 순기대피해 합계 {won(el['net_expected'].sum())} (비 {won(g['net_expected_rain'].sum())}, 폭염 {won(g['net_expected_heat'].sum())}) [우리 자료, 순피해는 추론]",
            f"우선 지원(1유형): {', '.join(t1['industry']) if len(t1) else '없음'} → 피해가 되풀이되면 집중 유동성 지원",
            f"예방형(2유형): {', '.join(t2['industry']) if len(t2) else '없음'} → 예보 때 예방 수단과 시설 개선",
        ]
        if cls == "수도권":
            lines.append(f"소비쿠폰: ⑤에서 수도권 전체 효과가 유의하지 않음(−0.36%). 상쇄를 붙일 수 있는 업종 {len(cp)}개({', '.join(cp['industry'])})뿐이라 "
                         f"강남의 단기 대응은 쿠폰보다 1유형 유동성 지원과 예방이 중심 [문헌 인용·추론]")
        else:
            lines.append(f"소비쿠폰: ⑤에서 비수도권 효과가 유의함(+6.37%). 상쇄를 붙일 수 있는 업종 {len(cp)}개. 하반기 순피해 {won(cp['net_expected'].sum())}만큼 쿠폰이면 "
                         f"{won(cp['offset_amount_point'].sum())}을 메움 → 춘천은 강수·폭염 기간 뒤 한시 쿠폰이 맞는 지역 [문헌 적용]")
        if len(heat_el):
            heat_line = (f"폭염: 피해가 확인된 업종 {len(heat_el)}개({', '.join(heat_el['industry'])}), 하반기 순기대피해 {won(g['net_expected_heat'].sum())} "
                         "→ 4번 상황(폭염 기간 뒤 단기 대응)")
        else:
            heat_line = "폭염: 피해가 확인된 업종이 없음 → 매출 지원 없음"
        lines.append(f"{heat_line}. 폭염일에는 아침(06~11시) 매출이 오후에 견줘 약 10% 많아 영업시간 조정의 참고로만 씀(07 노트북 N5) [우리 자료]")
        out[region] = lines
    return out


def playbook_markdown(cfg: dict, pb: pd.DataFrame, cells: pd.DataFrame, summary: dict, markets: pd.DataFrame) -> str:
    """
    상황별 정책표를 사람이 읽는 Markdown 문서로 만듦
    입력: cfg 설정(settings.md) / pb 정책표 (지역 × 업종 × 상황, policy_playbook 결과) / cells 지역 × 업종 표 (26행)
        / summary 지역별 문장 (region_policy_summary 결과) / markets 상권 카드 표 (상권 행, p_type1·stability 등)
    출력: 글 (Markdown 한 문서)
    알고리즘
    1. 머리말: 근거 표시, 범위, 상황 네 가지 표, 쿠폰 상쇄율 설명
    2. 지역마다 방향 문장, 한눈에 보기 표(자격 있는 칸 유형 순, 그 안은 순기대피해 큰 순), 업종별 상황 1~4 자세히 (471은 큰 매장 주의)
    3. 상권 표 (지역, 1유형 확률 큰 순)
    4. 쓰지 않는 것 목록
    """
    sit = situations(cfg)
    order_type = {1: 0, 2: 1, 3: 2, 4: 3}
    L = ["# 지역 × 업종 상황별 정책표", "",
         "14 노트북(지원 대상과 대응)의 결과로 만든 표입니다. 지역 × 업종마다 **어떤 상황에서 어떤 정책을 쓰는가**를 적습니다. "
         "금액은 모두 신한카드 결제 기준이고, 모든 결과는 탐색적입니다.", "",
         "근거 표시: [우리 자료] 공식 데이터셋으로 계산, [문헌 인용] 한국은행 BOK 이슈노트 ①~⑥의 값·문장, [문헌 적용] 문헌 값을 우리 지역·업종에 옮겨 계산, "
         "[추론] 자료로 확인하지 않은 판단, [제안] 우리가 제안하는 대응.", "",
         "범위: 기상현상이 매출에 주는 **단기 영향**만 다룹니다. 극한기상이 물가(원가)를 올리는 경로는 지원 범위에서 뺐습니다.", "",
         "## 상황 네 가지", "", "| 번호 | 상황 | 언제 | 시간 범위 | 근거 |", "|---|---|---|---|---|"]
    for s in sit.to_dict("records"):
        L.append(f"| {s['no']} | {s['situation']} | {s['when']} | {s['horizon']} | {s['basis']} |")
    L += ["", "소비쿠폰 상쇄율 = p × B ÷ L (p: 재정 투입 대비 사용처 추가 매출 비율 0.309, 범위 0.161~0.398, ⑤ 13쪽 / B: 쿠폰 예산 / L: 순피해). "
          "B = L이면 상쇄율 = p = 약 31%입니다. p는 전국 값 하나라 지역·업종마다 같고, 지역·업종의 차이는 근거 등급과 금액에서 납니다.", ""]
    for region in sorted(pb["region"].unique()):
        L += [f"## {region}", "", "**지역의 방향**", ""] + [f"- {x}" for x in summary[region]] + [""]
        g = cells[cells["region"].eq(region)].copy()
        g["_o"] = np.where(g["eligible"], g["type"].map(order_type), 9)
        g = g.sort_values(["_o", "net_expected"], ascending=[True, False])
        L += ["### 한눈에 보기", "", "| 업종 | 유형 | 1 비 예보 | 2 비 온 뒤 | 3 해마다 되풀이 | 4 폭염 |", "|---|---|---|---|---|---|"]
        for r in g.to_dict("records"):
            s = pb[pb["region"].eq(region) & pb["industry"].eq(r["industry"])].set_index("no")["short"]
            typ = (TYPE_SHORT[r["type"]].split("(")[0] + (f" {r['stability']}" if isinstance(r.get("stability"), str) and r["stability"] else "")) if r["eligible"] else "자격 미달"
            L.append(f"| {r['industry']} | {typ} | {s[1]} | {s[2]} | {s[3]} | {s[4]} |")
        L += ["", "### 업종별 자세히", ""]
        for r in g.to_dict("records"):
            head = TYPE_SHORT[r["type"]] if r["eligible"] else "자격 미달 (강수일·폭염일 효과의 95% 구간이 모두 0을 포함)"
            L += [f"#### {region} · {r['industry']} — {head}", ""]
            for x in pb[pb["region"].eq(region) & pb["industry"].eq(r["industry"])].sort_values("no").to_dict("records"):
                L.append(f"- **{x['no']}. {x['situation']}** ({x['status']}): {x['policy']}  ")
                L.append(f"  수치: {x['numbers']}. 근거: {x['basis']}")
            if r["ksic_group"] == "471" and r.get("big_store_share", 0) > 0:
                L.append(f"- 주의: 이 칸 매출의 {r['big_store_share']:.0%}는 백화점·쇼핑몰·면세점 몫 [우리 자료]. 소상공인 피해는 이보다 작음 [추론]")
            L.append("")
    L += ["## 상권 (2차)", "",
          "상권 값은 지역 × 업종 값을 상권의 업종 구성으로 나눈 추정입니다. 경기에서 이 배분의 오차가 커서(14 노트북 8절), 1유형으로 확정되는 상권은 없습니다. "
          "그래서 **상권 단위로 따로 지원 대상을 고르지 않고, 위 지역 × 업종 정책을 상권 지도에 펼쳐 보는 데 씁니다.** "
          "\"검토\" 상권은 1유형 업종 정책을 먼저 적용해 볼 후보입니다.", "",
          "| 상권 | 행정동 | 하반기 순기대피해 | 순기대피해율 | 점포 | 폐업률 | 유형 | 1유형 확률 | 안정성 | 피해 큰 업종 |", "|---|---|---|---|---|---|---|---|---|---|"]
    m = markets.sort_values(["region", "p_type1"], ascending=[True, False])
    for r in m.to_dict("records"):
        cr = f"{r['closure_rate']:.0%}" if pd.notna(r["closure_rate"]) else "—"
        L.append(f"| {r['market_id']} | {r['dong']} | {won(r['expected'])} | {r['exp_rate']:.2%} | {int(r['n_store'])} | {cr} | {int(r['type'])} | {r['p_type1']:.0%} | {r['stability']} | {r['top_industries']} |")
    L += ["", "## 쓰지 않는 것", "",
          "- ①의 −7%를 빌린 폭염 시나리오 B: 14 노트북 부록(10절)에만 둡니다. 본문의 폭염 피해는 우리 모형(HGAM)의 값입니다.",
          "- 물가(원가) 경로: 극한기상이 식재료·운영비·인건비를 올리는 경로(③)는 기상현상의 단기 매출 영향이 아니고 우리 자료로 확인하지 않아 지원 범위에서 뺐습니다.",
          "- 분석 업종(공통 업종 13개) 밖의 업종 묶음(452·453·473·475·551·752·861·902·952·969, 상권 추정 제외 업종)은 판정하지 않습니다. "
          "473·475·551·952는 하루 매출이 크게 흔들려 분석에서 뺀 업종입니다.", ""]
    return "\n".join(L)


# ==============================================================================================================
# 10. 예산 배분: 지역(시·구) → 행정동 → 상권 조각 (노트북 15)
#   몫 = 필요액 ÷ 지역 필요액 합. 필요액 N_u = Σ 묶음 b (단위 u의 추정 매출_b × 순기대피해율_b)
#   추정 매출: 지역 → 행정동은 세세분류 점포 무게와 유동인구 변환(analysis.dong_composition), 행정동 → 상권 조각은 같은 점포 무게
# ==============================================================================================================
def budget_pieces(cfg: dict, dong_mk: pd.DataFrame, dong_ms: pd.DataFrame, markets: pd.DataFrame, mstores: pd.DataFrame
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    행정동 안의 상권 조각(상권 경계 ∩ 행정동 경계)과 행정동마다 "상권 밖" 조각을 만들고 점포를 조각에 넣음
    입력: cfg 설정(settings.md market_area.main_snapshot, support.budget.outside_label)
        / dong_mk 행정동 경계 표 (market_id = 행정동 id, region, name, geometry_wkt) / dong_ms 점포 → 행정동 배정 표 (상가업소번호, market_id = 행정동 id)
        / markets 상권 경계 표 (snapshot, market_id, region, geometry_wkt) / mstores 상권 점포 표 (snapshot, 상가업소번호, market_id)
    출력: 튜플 (조각 표: 조각 행 — piece_id, region, dong_id, dong_name, market_id, geometry_wkt
        / 점포 표: 점포 행 — 상가업소번호, piece_id, dong_id, market_id)
    알고리즘
    1. 기준 시점의 상권과 상권 점포만 남김
    2. 점포에 행정동(dong_ms, 행정동코드)과 상권(mstores)을 붙이고, 상권이 없으면 "상권 밖", piece_id = 행정동|상권
    3. 지역마다 행정동 경계 ∩ 상권 경계(넓이 > 0)를 상권 조각으로, 행정동 − 그 지역 모든 상권 합집합을 "상권 밖" 조각으로 (유동인구 격자점은 이 경계로 넣음)
    4. 점포는 있는데 경계가 겹치지 않는 조각(단순화한 행정동 경계 때문)은 빈 경계로 더함 (유동인구 0, 점포 비중은 그대로)
    """
    from shapely import wkt
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    snap = get(cfg, "market_area.main_snapshot")
    outside = get(cfg, "support.budget.outside_label")
    mk = markets[markets["snapshot"].eq(snap)]
    ms = mstores[mstores["snapshot"].eq(snap) & mstores["market_id"].ne("")][["상가업소번호", "market_id"]]
    st = dong_ms[["상가업소번호", "market_id"]].rename(columns={"market_id": "dong_id"}).merge(ms, on="상가업소번호", how="left")
    st["market_id"] = st["market_id"].fillna(outside)
    st["piece_id"] = st["dong_id"] + "|" + st["market_id"]
    rows = []
    for region, dm in dong_mk.groupby("region"):
        mgeo = {r.market_id: wkt.loads(r.geometry_wkt) for r in mk[mk["region"].eq(region)].itertuples()}
        union = unary_union(list(mgeo.values()))
        for d in dm.itertuples():
            g = wkt.loads(d.geometry_wkt)
            for m, mg in mgeo.items():
                if g.intersects(mg):
                    inter = g.intersection(mg)
                    if inter.area > 0:
                        rows.append({"piece_id": f"{d.market_id}|{m}", "region": region, "dong_id": d.market_id, "dong_name": d.name,
                                     "market_id": m, "geometry_wkt": inter.wkt})
            rows.append({"piece_id": f"{d.market_id}|{outside}", "region": region, "dong_id": d.market_id, "dong_name": d.name,
                         "market_id": outside, "geometry_wkt": g.difference(union).wkt})
    pieces = pd.DataFrame(rows)
    # 점포가 있는데 경계가 겹치지 않는 조각(단순화한 행정동 경계 때문)은 빈 경계로 더한다: 유동인구는 0, 점포 비중은 그대로
    names = dong_mk.set_index("market_id")["name"]
    extra = st.loc[~st["piece_id"].isin(pieces["piece_id"]), ["piece_id", "dong_id", "market_id"]].drop_duplicates()
    if len(extra):
        extra = extra.assign(region=extra["dong_id"].str.split("_").str[0], dong_name=extra["dong_id"].map(names),
                             geometry_wkt=Polygon().wkt)
        pieces = pd.concat([pieces, extra[pieces.columns]], ignore_index=True)
    return pieces, st[["상가업소번호", "piece_id", "dong_id", "market_id"]]


def piece_composition(cfg: dict, dong_comp: pd.DataFrame, store_bundles: pd.DataFrame, dong_stores: pd.DataFrame,
                      market_stores: pd.DataFrame) -> pd.DataFrame:
    """
    행정동 × 묶음 추정 매출을 그 행정동의 조각으로 나눔
    입력: cfg 설정(settings.md) / dong_comp 행정동 × 묶음 표 (market_id = 행정동, region, bundle, est_sales 원) / store_bundles 점포 × 묶음 표
        / dong_stores 점포 → 행정동 배정 표 / market_stores 상권 점포 표
    출력: 표 (조각 × 묶음, 몫 > 0만) — piece_id, dong_id, region, bundle, n_store, share(행정동 안 몫 0~1), est_sales(원)
    알고리즘
    1. 상권 밖 이름이 support.budget과 allocation 절에서 같은지 확인
    2. analysis.piece_bundle_shares로 같은 세세분류 무게로 센 점포 점수의 행정동 안 몫을 냄 (행정동 안에는 정답이 없어 유동인구 변환은 안 씀)
    3. 매출이 있는 행정동 × 묶음에 붙여 조각 매출 = 행정동 매출 × 몫
    4. 묶음마다 조각 합이 행정동 값과 같은지 확인
    """
    assert get(cfg, "support.budget.outside_label") == get(cfg, "allocation.gangnam_chuncheon")["outside_label"], "상권 밖 이름이 두 절에서 다르다"
    pieces = analysis.piece_bundle_shares(cfg, store_bundles, dong_stores, market_stores)
    dc = dong_comp[dong_comp["est_sales"].gt(0)].rename(columns={"market_id": "dong_id"})[["dong_id", "region", "bundle", "est_sales"]]
    pc = pieces.merge(dc.rename(columns={"est_sales": "dong_sales"}), on=["dong_id", "region", "bundle"])
    pc["share"] = pc["share_in_dong"]
    pc["est_sales"] = pc["dong_sales"] * pc["share"]
    pc = pc[pc["share"] > 0][["piece_id", "dong_id", "region", "bundle", "n_store", "share", "est_sales"]].reset_index(drop=True)
    # 묶음마다 조각 합 = 행정동 값 (점포가 있는 묶음만)
    chk = pc.groupby(["dong_id", "bundle"])["est_sales"].sum()
    ref = dc.set_index(["dong_id", "bundle"])["est_sales"].reindex(chk.index)
    assert np.allclose(chk, ref), "조각으로 나눈 뒤 행정동 × 묶음 합계가 달라졌다"
    return pc


def budget_rates(cells: pd.DataFrame) -> pd.DataFrame:
    """
    배정에 쓰는 지역 × 업종 순기대피해율을 냄
    입력: cells 지역 × 업종 표 (26행, net_rate 0~1, eligible)
    출력: 표 (26행) — region, ksic_group, rate (자격이 없으면 0)
    알고리즘
    1. 자격이 있으면 net_rate, 없으면 0
    """
    r = cells[["region", "ksic_group", "net_rate", "eligible"]].copy()
    r["ksic_group"] = r["ksic_group"].astype(str)
    r["rate"] = np.where(r["eligible"], r["net_rate"], 0.0)
    return r[["region", "ksic_group", "rate"]]


def budget_allocate(cfg: dict, piece_comp: pd.DataFrame, rates: pd.DataFrame, weight: pd.Series | None = None) -> pd.DataFrame:
    """
    조각 × 묶음의 필요액과 배정액을 냄
    입력: cfg 설정(settings.md support.budget.total_won) / piece_comp 조각 × 묶음 표 (est_sales 원) / rates 지역 × 업종 순기대피해율 표 (26행)
        / weight 행정동 id → 필요액에 곱하는 가중 (민감도, 없으면 가중 없음)
    출력: 표 (piece_comp와 같은 행) — piece_comp 열 + ksic_group, rate, need(필요액, 원), budget(배정액, 원)
    알고리즘
    1. 묶음에서 ksic_group을 뽑아 rate를 붙임 (없으면 0)
    2. 필요액 = 추정 매출 × rate, weight가 있으면 행정동 가중을 곱함 (가중이 없는 행정동은 1)
    3. 배정액 = 지역 예산 B × 필요액 ÷ 지역 필요액 합
    """
    B = get(cfg, "support.budget.total_won")
    pc = piece_comp.copy()
    pc["ksic_group"] = analysis.bundle_ksic(pc["bundle"])
    pc = pc.merge(rates, on=["region", "ksic_group"], how="left").fillna({"rate": 0.0})
    pc["need"] = pc["est_sales"] * pc["rate"]
    if weight is not None:
        pc["need"] = pc["need"] * pc["dong_id"].map(weight).fillna(1.0)
    pc["budget"] = B * pc["need"] / pc.groupby("region")["need"].transform("sum")
    return pc


def budget_units(alloc: pd.DataFrame, level: str) -> pd.DataFrame:
    """
    배정을 행정동 또는 상권 조각 단위로 모음
    입력: alloc 조각 × 묶음 배정 표 (budget_allocate 결과, 원) / level "dong"(행정동) 또는 "piece"(상권 조각과 상권 밖)
    출력: 표 (행정동 또는 조각 행) — region, dong_id(, piece_id), est_sales·need·budget(원 합), share(지역 안 배정 몫 0~1)
    알고리즘
    1. level에 따라 지역·행정동(·조각)으로 묶어 합함
    2. 지역 안 배정 몫을 냄
    """
    key = ["region", "dong_id"] if level == "dong" else ["region", "dong_id", "piece_id"]
    u = alloc.groupby(key, as_index=False).agg(est_sales=("est_sales", "sum"), need=("need", "sum"), budget=("budget", "sum"))
    u["share"] = u["budget"] / u.groupby("region")["budget"].transform("sum")
    return u


def budget_draws(cfg: dict, piece_comp: pd.DataFrame, rate_draws: pd.DataFrame, noise: pd.DataFrame) -> pd.DataFrame:
    """
    배정액의 불확실성을 보려고 추출마다 배정액을 다시 냄
    입력: cfg 설정(settings.md support.budget) / piece_comp 조각 × 묶음 표 (share 0~1, est_sales 원) / rate_draws 추출값 표 (추출 × 지역 × 업종, rate 0~1)
        / noise 경기 행정동 × 업종 배분 오차 표 (allocation_noise 결과, log_ratio)
    출력: 표 (추출 × 조각, support.budget.n_draws번) — draw, region, dong_id, piece_id, budget(원)
    알고리즘
    1. 업종마다 배분 오차 배율 exp(log_ratio) 모음을 만듦 (그 업종 값이 없으면 전체 모음)
    2. 추출 b마다 효과 추출값 하나를 차례로 고름 (b를 추출값 수로 나눈 나머지)
    3. 행정동 × 묶음 추정 매출에 업종 배율을 복원추출해 곱함
    4. 조각 몫에도 같은 분포의 배율을 곱하고 행정동 × 묶음 안에서 합이 1이 되게 다시 맞춤
    5. 필요액 = 매출 × rate, 배정액 = 지역 예산 × 필요액 ÷ 지역 필요액 합, 조각마다 합함
    """
    p = get(cfg, "support.budget")
    rng = np.random.default_rng(p["seed"])
    pc = piece_comp.copy()
    pc["ksic_group"] = analysis.bundle_ksic(pc["bundle"])
    ratio_by_g = {g: np.exp(s.to_numpy()) for g, s in noise.groupby("g")["log_ratio"]}
    pooled = np.exp(noise["log_ratio"].to_numpy())
    db = pc[["dong_id", "bundle", "ksic_group"]].drop_duplicates().reset_index(drop=True)
    db_pos = pd.MultiIndex.from_frame(pc[["dong_id", "bundle"]]).map(dict(zip(zip(db["dong_id"], db["bundle"]), db.index)))
    draw_ids = np.sort(rate_draws["draw"].unique())
    rates = {d: r.set_index(["region", "ksic_group"])["rate"] for d, r in rate_draws.groupby("draw")}
    key = pd.MultiIndex.from_frame(pc[["region", "ksic_group"]])
    out = []
    def sample(groups: pd.Series) -> np.ndarray:
        """
        줄마다 그 업종의 경기 배분 오차 배율을 복원추출함
        입력: groups 업종 열 (줄마다 KSIC 소분류)
        출력: 배열 (줄 수,) — 배율 exp(log_ratio)
        알고리즘
        1. 업종마다 그 업종 배율 모음(없으면 전체 모음)에서 줄 수만큼 복원추출해 그 자리에 넣음
        """
        out_ = np.empty(len(groups))
        for g, idx in groups.groupby(groups).indices.items():
            out_[idx] = rng.choice(ratio_by_g.get(g, pooled), size=len(idx))
        return out_
    for b in range(p["n_draws"]):
        dong_mult = sample(db["ksic_group"])[np.asarray(db_pos)]
        piece_mult = sample(pc["ksic_group"].reset_index(drop=True))
        share = pc["share"].to_numpy() * piece_mult
        share = share / pd.Series(share).groupby([pc["dong_id"].to_numpy(), pc["bundle"].to_numpy()]).transform("sum").to_numpy()
        dong_sales = (pc["est_sales"] / pc["share"]).to_numpy()                    # 행정동 × 묶음 추정 매출
        sales = dong_sales * dong_mult * share
        rate = rates[draw_ids[b % len(draw_ids)]].reindex(key).fillna(0.0).to_numpy()
        need = sales * rate
        f = pd.DataFrame({"region": pc["region"], "dong_id": pc["dong_id"], "piece_id": pc["piece_id"], "need": need})
        f["budget"] = p["total_won"] * f["need"] / f.groupby("region")["need"].transform("sum")
        out.append(f.groupby(["region", "dong_id", "piece_id"], as_index=False)["budget"].sum().assign(draw=b))
    return pd.concat(out, ignore_index=True)


def budget_intervals(draws: pd.DataFrame, level: str, q: tuple) -> pd.DataFrame:
    """
    추출값으로 단위마다 배정액 구간을 냄
    입력: draws 추출 × 조각 배정 표 (budget_draws 결과, 원) / level "dong"(행정동) 또는 "piece"(조각) / q 하한·상한 백분위 (예: [5, 95])
    출력: 표 (행정동 또는 조각 행) — region, dong_id(, piece_id), budget_lo, budget_hi (원)
    알고리즘
    1. 추출마다 단위 배정액을 합함
    2. 단위마다 q 분위 두 개를 냄
    """
    key = ["region", "dong_id"] if level == "dong" else ["region", "dong_id", "piece_id"]
    s = draws.groupby(key + ["draw"])["budget"].sum()
    return s.groupby(level=key).quantile([q[0] / 100, q[1] / 100]).unstack().set_axis(["budget_lo", "budget_hi"], axis=1).reset_index()


ALGORITHM = "알고리즘(새 배분)"


def gyeonggi_dong_shares() -> pd.DataFrame:
    """
    경기 8개 시의 행정동 × 업종 배분 몫을 냄 (배분 규칙의 시험)
    입력: 없음
    출력: 표 (경기 행정동 × 업종) — city, dong, g, share (시 × 업종 안 몫 0~1)
    알고리즘
    1. 시험 예측 표에서 "고른 방식"(그 시를 빼고 배운 규칙)만 남김
    2. 2025년 7~12월 매달 22일~말일 예측을 행정동 × 업종마다 합함
    3. 시 × 업종 합으로 나눔
    """
    test = pd.read_parquet(analysis.allocation_result(analysis.LEARN_DIR, "시험_예측.parquet"))
    chosen = test[test["method"].eq("고른 방식")].groupby(["city", "dong", "g"], as_index=False)["prediction"].sum()
    chosen["share"] = chosen["prediction"] / chosen.groupby(["city", "g"])["prediction"].transform("sum")
    return chosen[["city", "dong", "g", "share"]]


def budget_backtest(cfg: dict, table: pd.DataFrame, alloc_sales: pd.DataFrame, alloc_stores: pd.DataFrame, alloc_days: pd.DataFrame) -> dict:
    """
    경기에서 행정동 배정 몫이 시험 해 실제 강수일 손실 몫과 얼마나 겹치는지 방법별로 잼
    입력: cfg 설정(settings.md support.budget.backtest) / table 팀 공유 표 / alloc_sales 경기 시 × 행정동 × 업종 × 날 매출 표 (amt 원)
        / alloc_stores 경기 시 × 행정동 × 업종 점포 수 표 (stores) / alloc_days 경기 시 × 날 표 (month, offday, normal, rain)
    출력: dict {"city": 시별 겹침 표 (8개 시 행, 방법 열), "mean": 방법별 8개 시 평균 겹침 (0~1), "dong": 시 × 행정동 몫 표 (actual_share와 방법별 몫)}
    알고리즘
    1. 업종 피해율 = 학습 해 HGAM의 시 × 업종 강수일 효과(gyeonggi_predicted_effects)의 손실 쪽 (−효과, 0보다 작으면 0)
    2. 시마다 학습 해 행정동 × 업종 매출과 점포 수 표, 시 매출 비중이 min_dong_sales_share 이상인 행정동만 비교
    3. 방법별 행정동 값: 알고리즘(새 배분) = 배분 몫 × 시 업종 매출 × 피해율, 알고리즘(점포 비중만) = 점포 비중 × 시 업종 매출 × 피해율,
       균등, 점포 수 비례, 학습 해 실제 매출 비례(참고), HGAM × 학습 해 실제 업종 매출(참고: 배분 오차가 없을 때)
    4. 배분 몫(gyeonggi_dong_shares)은 2025년의 점포·유동인구로 나눈 것이라 시험 해의 정보가 조금 들어 있음
    5. 실제 손실 = 시험 해 행정동 강수일 평상시 기준 − 실제 매출(observed_event_rate), 0보다 작으면 0, 몫으로 바꿈
    6. 겹침 = Σ 행정동 min(방법 몫, 실제 손실 몫) (1이면 완전히 같음)
    """
    p = get(cfg, "support.budget.backtest")
    pred = gyeonggi_predicted_effects(cfg, table)
    pred["rate"] = np.clip(-np.expm1(pred["log_rain"]), 0, None)
    new_shares = gyeonggi_dong_shares()
    sales = alloc_sales.copy()
    sales["year"] = sales["date"].dt.year
    days = alloc_days.copy()
    days["date"] = pd.to_datetime(days["date"])
    cities = sorted(set(pred["region"]))
    city_rows, dong_rows = [], []
    for city in cities:
        tr = sales[sales["city"].eq(city) & sales["year"].isin(p["train_years"])]
        te = sales[sales["city"].eq(city) & sales["year"].eq(p["test_year"])]
        gs = sorted(set(pred.loc[pred["region"].eq(city), "ksic_group"]))
        dsales = tr.groupby(["dong", "g"])["amt"].sum().unstack().reindex(columns=gs).fillna(0)
        size = dsales.sum(axis=1)
        keep = size[size / size.sum() >= p["min_dong_sales_share"]].index
        st = alloc_stores[alloc_stores["city"].eq(city)].pivot_table(index="dong", columns="g", values="stores", aggfunc="sum")
        dongs = sorted(set(dsales.index) | set(st.index))
        st = st.reindex(index=dongs, columns=gs).fillna(0)
        dsales = dsales.reindex(dongs).fillna(0)
        city_g = dsales.sum(axis=0)                                        # 시 × 업종 학습 해 매출 (나눌 금액)
        pshare = np.where(st.sum(axis=0).to_numpy() > 0, st.to_numpy() / np.where(st.sum(axis=0).to_numpy() > 0, st.sum(axis=0).to_numpy(), 1), 1 / len(dongs))
        nshare = (new_shares[new_shares["city"].eq(city)].pivot(index="dong", columns="g", values="share")
                  .reindex(index=dongs, columns=gs).fillna(0).to_numpy())
        rate = pred[pred["region"].eq(city)].set_index("ksic_group")["rate"].reindex(gs).fillna(0).to_numpy()
        est_new = nshare * city_g.to_numpy()
        est_store = pshare * city_g.to_numpy()
        methods = {ALGORITHM: (est_new * rate).sum(axis=1), "알고리즘(점포 비중만)": (est_store * rate).sum(axis=1),
                   "균등": np.ones(len(dongs)), "점포 수 비례": st.sum(axis=1).to_numpy(),
                   "참고: 학습 해 실제 매출 비례": dsales.sum(axis=1).to_numpy(),
                   "참고: HGAM × 실제 업종 매출": (dsales.to_numpy() * rate).sum(axis=1)}
        obs = observed_event_rate(te.groupby(["city", "dong", "date"], as_index=False)["amt"].sum(), days, ["city", "dong"])
        obs = obs.set_index("dong")["observed_loss"].reindex(dongs)
        mask = np.isin(dongs, keep) & obs.notna().to_numpy()
        actual = np.clip(obs.to_numpy()[mask], 0, None)
        actual = actual / actual.sum()
        row = {"city": city, "n_dong": int(mask.sum())}
        for name, v in methods.items():
            s = v[mask] / v[mask].sum()
            row[name] = float(np.minimum(s, actual).sum())
        city_rows.append(row)
        dong_rows.append(pd.DataFrame({"city": city, "dong": np.array(dongs)[mask], "actual_share": actual,
                                       **{name: v[mask] / v[mask].sum() for name, v in methods.items()}}))
    per_city = pd.DataFrame(city_rows)
    return {"city": per_city, "mean": per_city.drop(columns=["city", "n_dong"]).mean(), "dong": pd.concat(dong_rows, ignore_index=True)}


def budget_tool(cells: pd.DataFrame) -> pd.Series:
    """
    지역 × 업종에 배정한 돈을 쓰는 정책 이름을 짧게 정함 (14 노트북 11절 정책표의 2·3번 상황을 짧게)
    입력: cells 지역 × 업종 표 (26행, eligible, coupon_applies, type)
    출력: Series (index = (region, ksic_group)) — 정책 글 (예: "소비쿠폰 + 유동성 지원", 없으면 "—")
    알고리즘
    1. 자격이 있고 쿠폰 적용이면 소비쿠폰
    2. 자격이 있으면 유형별 정책(1 유동성 지원, 2 예방 투자, 3 상시 안전망, 4 예보 안내)을 더함, 단 3·4유형은 소비쿠폰이 이미 있으면 더하지 않음
    3. " + "로 이음
    """
    out = {}
    for r in cells.to_dict("records"):
        tools = []
        if r["eligible"] and r["coupon_applies"]:
            tools.append("소비쿠폰")
        if r["eligible"]:
            tools.append({1: "유동성 지원", 2: "예방 투자", 3: "상시 안전망", 4: "예보 안내"}[r["type"]] if not (r["type"] in (3, 4) and tools) else "")
        out[(r["region"], str(r["ksic_group"]))] = " + ".join(t for t in tools if t) or "—"
    return pd.Series(out)


def budget_tables(cfg: dict, alloc: pd.DataFrame, alloc_w: pd.DataFrame, draws: pd.DataFrame, pieces: pd.DataFrame, cells: pd.DataFrame) -> dict:
    """
    예산 배분의 행정동 표와 상권 조각 표를 만듦
    입력: cfg 설정(settings.md support.budget) / alloc 조각 × 묶음 배정 표 (원) / alloc_w 회복력 가중 민감도의 배정 표 (원)
        / draws 추출 × 조각 배정 표 (budget_draws 결과) / pieces 조각 표 (budget_pieces 결과) / cells 지역 × 업종 표 (26행)
    출력: dict {"dong": 행정동 표 (budget·budget_lo·budget_hi·budget_resilience 원, share, outside_share, top_industries),
        "piece": 조각 표 (budget·구간 원, market_id, share_of_dong), "dong_industry": 행정동 × 업종 배정 표 (budget 원, industry, tool)}
    알고리즘
    1. 행정동 단위 배정에 구간, 행정동 이름, 회복력 가중 배정액을 붙임
    2. 조각 단위 배정에 구간, 이름, 상권 id, 행정동 안 몫을 붙이고, 행정동마다 상권 밖 몫을 냄
    3. 행정동 × 업종 배정(0 초과)에 업종 이름과 정책(budget_tool)을 붙임
    4. 행정동마다 배정 상위 3개 업종을 "업종 금액(정책)" 글로 붙임
    5. 행정동은 지역·배정액 큰 순, 조각은 지역·행정동·배정액 큰 순으로 정렬
    """
    outside = get(cfg, "support.budget.outside_label")
    q = get(cfg, "support.budget.interval")
    names = pieces.drop_duplicates("dong_id").set_index("dong_id")["dong_name"]
    tool = budget_tool(cells)
    ind_name = cells.assign(ksic_group=cells["ksic_group"].astype(str)).drop_duplicates(["region", "ksic_group"]).set_index(["region", "ksic_group"])["industry"]
    du = budget_units(alloc, "dong").merge(budget_intervals(draws, "dong", q), on=["region", "dong_id"], how="left")
    du["dong_name"] = du["dong_id"].map(names)
    du["budget_resilience"] = du["dong_id"].map(budget_units(alloc_w, "dong").set_index("dong_id")["budget"])
    pu = budget_units(alloc, "piece").merge(budget_intervals(draws, "piece", q), on=["region", "dong_id", "piece_id"], how="left")
    pu["dong_name"] = pu["dong_id"].map(names)
    pu["market_id"] = pu["piece_id"].str.split("|").str[1]
    pu["share_of_dong"] = pu["budget"] / pu.groupby("dong_id")["budget"].transform("sum")
    du["outside_share"] = du["dong_id"].map(pu[pu["market_id"].eq(outside)].set_index("dong_id")["share_of_dong"]).fillna(0)
    # 행정동마다 업종별 배정 (상위 3개)과 정책
    di = alloc.groupby(["region", "dong_id", "ksic_group"], as_index=False)["budget"].sum()
    di = di[di["budget"] > 0]
    di["industry"] = [ind_name.get((r, k), k) for r, k in zip(di["region"], di["ksic_group"])]
    di["tool"] = [tool.get((r, k), "—") for r, k in zip(di["region"], di["ksic_group"])]
    top = di.sort_values("budget", ascending=False).groupby("dong_id").head(3)
    du["top_industries"] = du["dong_id"].map(top.groupby("dong_id").apply(
        lambda g: ", ".join(f"{i} {won(b)}({t})" for i, b, t in zip(g["industry"], g["budget"], g["tool"])), include_groups=False))
    return {"dong": du.sort_values(["region", "budget"], ascending=[True, False]), "piece": pu.sort_values(["region", "dong_id", "budget"], ascending=[True, True, False]),
            "dong_industry": di}


def budget_markdown(cfg: dict, tables: dict, bt: dict, markets_v: pd.DataFrame) -> str:
    """
    예산 배분 문서(Markdown)를 만듦
    입력: cfg 설정(settings.md support.budget) / tables budget_tables 결과 / bt budget_backtest 결과 / markets_v 상권 카드 표 (market_id, type, stability)
    출력: 글 (Markdown 한 문서)
    알고리즘
    1. 머리말과 방법(배정 식, 추정 매출, 순기대피해율, 상권 조각, 구간, 민감도, 정책), 읽을 때 주의
    2. 경기 검증: 방법별 평균 겹침 표, 알고리즘이 점포 수 비례보다 크면 "쓸모 있음" 아니면 "쓸모를 보이지 못함", 균등·참고 방법과의 차이
    3. 지역마다 필요액 합, 상권 밖 몫, 매출 비례와의 겹침, 상위 행정동 5개, 행정동 표, 배정액 > 0인 상권 조각 표(상권 유형·안정성)
    4. 한계 목록
    """
    p = get(cfg, "support.budget")
    B = p["total_won"]
    q = p["interval"]
    du, pu = tables["dong"], tables["piece"]
    m = bt["mean"]
    rule_ok = m[ALGORITHM] > m["점포 수 비례"]
    L = ["# 예산 배분표: 지역 → 행정동 → 상권", "",
         f"15 노트북(예산 배분)의 결과입니다. 지역(시·구)마다 예시 예산 **{won(B)}** 을 행정동으로, 다시 행정동 안의 상권 조각과 \"상권 밖\"으로 나눕니다. "
         "금액은 신한카드 결제 기준의 피해 추정에서 온 몫이고, 모든 결과는 탐색적입니다.", "",
         "## 방법", "",
         "- 단위 u의 배정액 = B × N_u ÷ Σ N (B: 지역 예산, N_u: 단위 u의 필요액, Σ N: 지역 필요액 합)",
         "- N_u = Σ_b S_{u,b} × r_b",
         "  - S_{u,b}: 단위 u의 업종 묶음 b 추정 매출(7~12월). 지역 → 행정동은 세세분류 점포 무게와 유동인구 변환으로, "
         "행정동 → 상권 조각은 같은 점포 무게로 나눔 (무게와 변환은 경기 8개 시의 행정동 실제 매출로 업종마다 배움)",
         "  - r_b: HGAM의 순기대피해율(강수일과 폭염일의 하반기 순기대피해 합 ÷ 184일 매출). 효과의 95% 구간이 0을 포함하는 쪽(비 또는 폭염)은 0",
         "- 상권 조각 = 상권 경계 ∩ 행정동 경계. 상권에 들지 않는 점포의 몫은 행정동의 \"상권 밖\"으로 남깁니다.",
         f"- 구간: 효과 추출값 × 경기 배분 오차로 {p['n_draws']}번 다시 낸 배정액의 {q[0]}~{q[1]}%.",
         "- 민감도: 필요액 × (1 + 행정동 회복력 부족 지수 0~1). 점포당 매출이 낮고 폐업률이 높은 행정동에 최대 2배 가중.",
         "- 업종별 정책은 14 노트북 11절 정책표: 소비쿠폰(근거 A·B이고 순피해가 있는 업종), 유동성 지원(1유형), 예방 투자(2유형) 등.", "",
         "**읽을 때 주의** [추론]: HGAM의 업종 피해율은 지역마다 하나라서, 행정동 사이 차이는 업종 구성과 크기에서만 납니다. "
         "그래서 배정은 대체로 행정동 매출 규모를 따라갑니다(아래 지역별 \"매출 비례와의 겹침\").", "",
         "## 경기 검증 (행정동, 규칙은 결과를 보기 전에 정함)", "",
         "학습 해(2022~2024년)로 배정한 행정동 몫과 시험 해(2025년)의 실제 강수일 손실 몫이 얼마나 겹치는지(Σ min, 1이면 완전히 같음)입니다. "
         "결과를 보기 전에 정한 규칙대로 강수일로만 검증합니다(배정의 필요액에는 폭염도 들어감). 상권은 실제 매출이 없어 검증하지 않습니다.", "",
         "| 방법 | 8개 시 평균 겹침 |", "|---|---|"]
    for k, v in m.items():
        L.append(f"| {k} | {v:.3f} |")
    L += ["", f"- 판정(결과를 보기 전에 정한 규칙): 알고리즘 {m[ALGORITHM]:.3f} {'>' if rule_ok else '≤'} 점포 수 비례 {m['점포 수 비례']:.3f} → **{'쓸모 있음' if rule_ok else '쓸모를 보이지 못함'}**",
          f"- 균등 배정({m['균등']:.3f})과의 차이는 {m[ALGORITHM] - m['균등']:+.3f}입니다. 한 해의 행정동 손실은 흔들림이 커서, 업종 구성을 실제로 알아도 겹침은 {m['참고: HGAM × 실제 업종 매출']:.3f}입니다.",
          f"- 배분 오차가 없을 때({m['참고: HGAM × 실제 업종 매출']:.3f})와 새 배분으로 추정할 때({m[ALGORITHM]:.3f})의 차이가 배분 오차의 대가입니다.",
          "- 경기 검증의 행정동 몫은 그 시를 빼고 배운 규칙이 2025년의 점포·유동인구로 나눈 몫이라 시험 해의 정보가 조금 들어 있고, 업종 피해율에 자격 필터를 걸지 않았습니다.", ""]
    for region, g in du.groupby("region", sort=True):
        pr = pu[pu["region"].eq(region)]
        sales_share = g["est_sales"] / g["est_sales"].sum()
        overlap = float(np.minimum(g["share"], sales_share).sum())
        out_share = pr.loc[pr["market_id"].eq(p["outside_label"]), "budget"].sum() / pr["budget"].sum()
        L += [f"## {region} ({won(B)})", "",
              f"- 필요액 합(추정 순피해, 배분 묶음만) {won(g['need'].sum())}. 예산 ÷ 필요액 = {B / g['need'].sum():.2f}",
              f"- 상권 밖으로 가는 몫 {out_share:.0%}. 매출 비례 배정과의 겹침 {overlap:.2f} (1이면 매출 비례와 같음)",
              f"- 가장 많이 받는 행정동: " + ", ".join(f"{n} {won(b)}" for n, b in zip(g["dong_name"].head(5), g["budget"].head(5))), "",
              f"### 행정동 ({len(g)}개)", "",
              f"| 행정동 | 배정액 | {q[0]}~{q[1]}% 구간 | 몫 | 회복력 가중 민감도 | 상권 밖 몫 | 주요 업종 (배정액, 정책) |", "|---|---|---|---|---|---|---|"]
        for r in g.to_dict("records"):
            L.append(f"| {r['dong_name']} | {won(r['budget'])} | {won(r['budget_lo'])}~{won(r['budget_hi'])} | {r['share']:.1%} | {won(r['budget_resilience'])} | "
                     f"{r['outside_share']:.0%} | {r['top_industries']} |")
        L += ["", "### 상권 조각", "", "| 행정동 | 상권 | 배정액 | 구간 | 행정동 안 몫 | 상권 유형·안정성 |", "|---|---|---|---|---|---|"]
        mvi = markets_v.set_index("market_id")
        for r in pr[pr["budget"] > 0].to_dict("records"):
            mt = f"{int(mvi.loc[r['market_id'], 'type'])}유형 {mvi.loc[r['market_id'], 'stability']}" if r["market_id"] in mvi.index else "—"
            L.append(f"| {r['dong_name']} | {r['market_id']} | {won(r['budget'])} | {won(r['budget_lo'])}~{won(r['budget_hi'])} | {r['share_of_dong']:.0%} | {mt} |")
        L.append("")
    L += ["## 한계", "",
          "- 강남·춘천의 행정동·상권 값은 관측이 아니라 배분 추정입니다(카드 매출은 시·군·구 단위만 있음).",
          "- 강수 관측소가 지역마다 하나라 행정동마다 비가 다르게 온 것은 반영하지 않습니다.",
          "- 행정동의 유동인구는 50m 격자점이 행정동 경계 안에 있는지로 셉니다. 행정동 경계는 웹 표시용으로 단순화한 것을 씁니다. 상권 조각에는 유동인구를 쓰지 않습니다.", ""]
    return "\n".join(L)
