"""시 매출을 행정동에 나누는 규칙을 공통 업종마다 배운다: 세세분류 무게와 유동인구 변환 (상원 팀원의 음식점 방식과 같은 틀).

    conda activate 26bigcontest
    python code/allocation/learn_weights.py     (build_inputs.py 다음에. 약 3분, 업종을 나눠 동시에 돌림)

규칙은 settings.md allocation (learn, candidates, counterpart_regions). 모든 결과는 탐색적이다.

업종마다
  1) 시험 (시 하나 T를 남김): 나머지 7개 시에서 변환 설정을 고른다 — 시 V를 하나씩 더 남겨, 남은 6개 시의 1~14일로 무게를 배우고 V의 15~21일 오차를 잰다.
     오차 합이 가장 작은 후보를 고르고, 7개 시의 1~21일로 무게를 다시 배워 T의 22일~말일을 나눈다 (상원과 같은 날 나누기)
  2) 강남·춘천에 쓸 규칙: 8개 시 모두에서 같은 방법으로 변환을 고르고, 8개 시의 모든 날로 무게를 배운다
  후보는 settings.md allocation.candidates (점포 수만, 점포 무게만, 요일 보정, 유동인구 변환 세 벌). 유동인구 변환 세 벌은 상원이 음식점 2025년 자료로
  고른 값이라, 음식점의 시험에서는 시험 시를 보고 고른 설정을 후보에서 뺀다 (allowed_candidates).

결과 (dataset/results/allocation/경기_학습/, git에 올리지 않는다)
  무게_세세분류.csv     업종 × 세세분류: 강남·춘천에 쓰는 무게(8개 시 모든 날로 배움), 경기 8개 시 점포 수
  고른_변환.csv         업종: 강남·춘천에 쓰는 변환과 후보마다의 검증 오차
  시험_선택.csv         업종 × 남긴 시: 고른 변환과 후보마다의 검증 오차
  시험_예측.parquet     업종 × 시 × 행정동 × 날(22일~말일): 실제와 방법마다의 나눈 값
  시험_WAPE.csv         업종 × 방법 × 범위(경기 8개 시, 강남 대응 지역, 춘천 대응 지역, 대응 지역 합): WAPE
  기간_오차.parquet      업종 × 시 × 행정동: 22일~말일 합계의 실제와 고른 방법의 나눈 값, log 비 (14·15 노트북의 배분 오차 추출에 씀)
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import exp_common as X  # noqa: E402
from exp_common import common  # noqa: E402
import dong_rule as rule  # noqa: E402

ALL_DAYS = 31
INPUT_DIR = "경기_학습_입력"
OUTPUT_DIR = "경기_학습"
CHOSEN = "고른 방식"


def load_inputs() -> dict:
    folder = X.out_dir(INPUT_DIR)
    return {name: pd.read_parquet(folder / f"{name}.parquet") for name in ("sales", "stores", "flow_month", "flow_hour", "flow_weekday")}


def make_blocks(inputs: dict, group: str, subtypes: list[str], cities: list[str], months: list[str]) -> dict:
    """{(시, 달): 블록}. 블록은 allocation_core.pack·train이 읽는 모양 (C, y, dates, dongs, st, H, ratio, age20_39, age20_59)."""
    sales = inputs["sales"][inputs["sales"]["g"].eq(group)]
    stores = inputs["stores"][inputs["stores"]["g"].eq(group)]
    blocks = {}
    for city in cities:
        month_rows = inputs["flow_month"][inputs["flow_month"]["city"].eq(city)]
        dongs = sorted(month_rows["dong"].unique())
        store_counts = (stores[stores["city"].eq(city)].pivot_table(index="dong", columns="subtype", values="n", aggfunc="sum")
                        .reindex(index=dongs, columns=subtypes).fillna(0).to_numpy(float))
        for month in months:
            dates = pd.date_range(f"{month[:4]}-{month[4:]}-01", periods=pd.Period(month, "M").days_in_month, freq="D")
            in_month = sales[sales["city"].eq(city) & sales["date"].dt.strftime("%Y%m").eq(month)]
            actual = in_month.pivot_table(index="date", columns="dong", values="amt", aggfunc="sum").reindex(index=dates, columns=dongs).fillna(0.0)
            this_month = month_rows[month_rows["month"].eq(month)].set_index("dong").reindex(dongs)
            hourly = (inputs["flow_hour"][inputs["flow_hour"]["city"].eq(city) & inputs["flow_hour"]["month"].eq(month)]
                      .pivot(index="dong", columns="hour", values="population").reindex(index=dongs, columns=range(rule.N_HOURS)).to_numpy(float))
            weekday = (inputs["flow_weekday"][inputs["flow_weekday"]["city"].eq(city) & inputs["flow_weekday"]["month"].eq(month)]
                       .pivot(index="weekday", columns="dong", values="population").reindex(index=range(7), columns=dongs).to_numpy(float))
            flow_mean = this_month["flow_mean"].to_numpy(float)
            assert np.isfinite(hourly).all() and np.isfinite(weekday).all() and np.isfinite(flow_mean).all(), (city, month)
            blocks[(city, month)] = {
                "city": city, "month": month, "C": store_counts, "y": actual.to_numpy(float), "dates": actual.index, "dongs": np.array(dongs),
                "st": pd.DataFrame({"flow_value": flow_mean, "area_m2": this_month["area_m2"].to_numpy(float)}, index=dongs),
                "H": hourly, "age20_39": this_month["age_20_39"].to_numpy(float), "age20_59": this_month["age_20_59"].to_numpy(float),
                "ratio": rule.weekday_ratio(weekday, flow_mean, actual.index.dayofweek.to_numpy()),
            }
    return blocks


def allowed_candidates(candidates: dict, group: str, target: str | None) -> dict:
    """시험 시 target에서 쓸 수 있는 후보. 그 업종 자료로 고른 설정(tuned_industry)은 target을 빼고 고른 것(tuned_without)만 쓴다.
    target이 None(강남·춘천에 쓸 규칙)이면 모든 후보."""
    if target is None:
        return dict(candidates)
    return {name: spec for name, spec in candidates.items()
            if spec["tuned_industry"] != group or spec["tuned_without"] == target}


def allocate(blocks: list[dict], coefficients: np.ndarray, parameters, first_day: int, last_day: int) -> pd.DataFrame:
    """블록마다 first_day~last_day일의 시 매출을 행정동에 나눈다. 반환: city, dong, date, actual, prediction."""
    pieces, shaped = [], []
    for block in blocks:
        days = (block["dates"].day >= first_day) & (block["dates"].day <= last_day)
        static = rule.block_static(block["city"], block["month"], block["C"], coefficients, block["st"]["flow_value"].to_numpy(),
                                   block["H"], block["st"]["area_m2"].to_numpy(), block["age20_39"], block["age20_59"], list(block["dongs"]))
        pieces.append((static, block["ratio"][days]))
        shaped.append((block, days))
    out = []
    for (block, days), shares in zip(shaped, rule.daily_shares(pieces, parameters)):
        actual = block["y"][days]
        prediction = shares * actual.sum(axis=1, keepdims=True)
        n_days, n_dongs = actual.shape
        out.append(pd.DataFrame({"city": block["city"], "dong": np.tile(block["dongs"], n_days),
                                 "date": np.repeat(block["dates"][days], n_dongs), "actual": actual.ravel(), "prediction": prediction.ravel()}))
    return pd.concat(out, ignore_index=True)


def learn_industry(job: tuple) -> dict:
    """업종 하나: 시험(시 하나씩 남김)과 강남·춘천에 쓸 규칙."""
    group, industry_name = job
    started = time.time()
    cfg = common.load()
    learn = common.get(cfg, "allocation.learn")
    candidates = common.get(cfg, "allocation.candidates")
    cities = list(learn["cities"])
    months = [f"{learn['year']}{month:02d}" for month in common.get(cfg, "gyeonggi.period.main_months")]
    inputs = load_inputs()
    store_rows = inputs["stores"][inputs["stores"]["g"].eq(group)]
    subtypes = sorted(store_rows["subtype"].unique())
    n_subtypes = len(subtypes)
    blocks = make_blocks(inputs, group, subtypes, cities, months)
    trained = {}

    def coefficients_for(excluded: frozenset, last_day: int) -> np.ndarray:
        key = (excluded, last_day)
        if key not in trained:
            training = [block for (city, _), block in blocks.items() if city not in excluded]
            trained[key] = rule.train_coefficients(training, last_day, n_subtypes)
        return trained[key]

    def weights_of(spec: dict, learned: np.ndarray) -> np.ndarray:
        return learned if spec["weights"] == "learned" else np.ones(n_subtypes)

    def choose(excluded: frozenset, usable: dict) -> tuple[str, dict]:
        """excluded를 뺀 시들 안에서 시 하나씩 남겨 검증 오차(WAPE)가 가장 작은 후보를 고른다."""
        first, last = learn["choice_days"]
        errors = {name: [0.0, 0.0] for name in usable}
        for city in [city for city in cities if city not in excluded]:
            learned = coefficients_for(excluded | {city}, learn["choice_fit_last_day"])
            city_blocks = [block for (block_city, _), block in blocks.items() if block_city == city]
            for name, spec in usable.items():
                rows = allocate(city_blocks, weights_of(spec, learned), spec["parameters"], first, last)
                errors[name][0] += float((rows["prediction"] - rows["actual"]).abs().sum())
                errors[name][1] += float(rows["actual"].sum())
        wapes = {name: absolute / actual for name, (absolute, actual) in errors.items()}
        return min(wapes, key=wapes.get), wapes

    test_rows, choice_rows = [], []
    for target in cities:
        usable = allowed_candidates(candidates, group, target)
        chosen, wapes = choose(frozenset({target}), usable)
        choice_rows.append({"g": group, "industry": industry_name, "target_city": target, "chosen": chosen,
                            "candidates": " / ".join(usable)} | {f"검증 WAPE: {k}": v for k, v in wapes.items()})
        learned = coefficients_for(frozenset({target}), learn["test_fit_last_day"])
        target_blocks = [block for (city, _), block in blocks.items() if city == target]
        methods = usable | {CHOSEN: usable[chosen]}
        for name, spec in methods.items():
            rows = allocate(target_blocks, weights_of(spec, learned), spec["parameters"], learn["test_first_day"], ALL_DAYS)
            test_rows.append(rows.assign(method=name))
    application_choice, application_wapes = choose(frozenset(), allowed_candidates(candidates, group, None))
    final_coefficients = coefficients_for(frozenset(), ALL_DAYS)
    stores_by_subtype = store_rows.groupby("subtype")["n"].sum().reindex(subtypes).fillna(0)
    weights = pd.DataFrame({"g": group, "industry": industry_name, "subtype": subtypes, "weight": final_coefficients,
                            "stores_gyeonggi": stores_by_subtype.to_numpy()})
    test = pd.concat(test_rows, ignore_index=True).assign(g=group, industry=industry_name)
    return {"weights": weights, "choices": pd.DataFrame(choice_rows), "test": test,
            "application": {"g": group, "industry": industry_name, "chosen": application_choice}
                           | {f"검증 WAPE: {k}": v for k, v in application_wapes.items()},
            "seconds": time.time() - started}


def wape_table(test: pd.DataFrame, counterparts: dict) -> pd.DataFrame:
    """업종 × 방법 × 범위의 WAPE. 범위: 경기 8개 시, 대응 지역마다, 대응 지역 합."""
    test = test.copy()
    test["scope"] = [rule.counterpart_scope(city, dong, counterparts) for city, dong in zip(test["city"], test["dong"])]
    test["target"] = test["scope"].str.split(" 대응").str[0]
    rows = []
    for (group, industry, method), one in test.groupby(["g", "industry", "method"], sort=False):
        error = (one["prediction"] - one["actual"]).abs()
        scopes = {"경기 8개 시": one.index}
        for target, part in one[one["target"].notna()].groupby("target"):
            scopes[f"{target} 대응 지역"] = part.index
        scopes["대응 지역 합"] = one[one["target"].notna()].index
        for scope, index in scopes.items():
            rows.append({"g": group, "industry": industry, "method": method, "scope": scope, "rows": len(index),
                         "WAPE": rule.wape(error.loc[index], one.loc[index, "actual"])})
    return pd.DataFrame(rows)


def main():
    started = time.time()
    cfg = common.load()
    industries = pd.read_csv(X.HERE.parent / "team_tables" / "common_industries.csv", dtype=str)
    industries = industries[~industries["common_name"].isin(common.get(cfg, "modeling.excluded_industries"))]
    jobs = list(industries.sort_values("order", key=lambda order: order.astype(int))[["ksic_group", "common_name"]].itertuples(index=False, name=None))
    with ProcessPoolExecutor(max_workers=min(len(jobs), max(1, (os.cpu_count() or 2) - 2))) as pool:
        results = list(pool.map(learn_industry, jobs))
    for result in results:
        print(f"  {result['application']['industry']}: {result['seconds']:.0f}초, 강남·춘천에 쓸 변환 = {result['application']['chosen']}")
    out = X.out_dir(OUTPUT_DIR)
    test = pd.concat([result["test"] for result in results], ignore_index=True)
    counterparts = common.get(cfg, "allocation.counterpart_regions")
    wapes = wape_table(test, counterparts)
    chosen = test[test["method"].eq(CHOSEN)]
    period = chosen.groupby(["g", "industry", "city", "dong"], as_index=False)[["actual", "prediction"]].sum()
    period = period[(period["actual"] > 0) & (period["prediction"] > 0)]
    period["log_ratio"] = np.log(period["actual"] / period["prediction"])
    pd.concat([result["weights"] for result in results], ignore_index=True).to_csv(out / "무게_세세분류.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([result["application"] for result in results]).to_csv(out / "고른_변환.csv", index=False, encoding="utf-8-sig")
    pd.concat([result["choices"] for result in results], ignore_index=True).to_csv(out / "시험_선택.csv", index=False, encoding="utf-8-sig")
    test.to_parquet(out / "시험_예측.parquet", index=False)
    wapes.to_csv(out / "시험_WAPE.csv", index=False, encoding="utf-8-sig")
    period.to_parquet(out / "기간_오차.parquet", index=False)
    summary = wapes[wapes["method"].isin([CHOSEN, common.get(cfg, "allocation.reference_method"), "점포 무게만"])]
    print(summary.pivot_table(index=["industry", "scope"], columns="method", values="WAPE").mul(100).round(1).to_string())
    print(f"모두 {time.time() - started:.0f}초 |", common.rel(out))


if __name__ == "__main__":
    main()
