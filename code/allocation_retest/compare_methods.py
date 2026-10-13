"""나누는 방식을 한 번에 하나씩 바꿔 지금 방식과 견준다: α 나누기, 연령대별 유동인구, 극단값, 업종 집합.

    conda activate 26bigcontest
    python code/allocation_retest/compare_methods.py     # build_age_sales.py 다음에 (약 2분)

- 기준은 지금 방식이다: w = α·p + (1 − α)·q, α는 업종마다 하나, 시 하나를 빼고 나머지 8개 시로 고른다.
- 바꿔 보는 것
  1) α를 더 잘게: 업종 × 날의 종류(평일, 쉬는 날)마다 α. 그리고 "α로 갈 수 있는 끝": 그 시의 실제 매출을 보고 시 × 업종마다 고른 α
  2) 유동인구 비중을 연령대별로: 연령대 a의 매출은 그 연령대의 유동인구 비중 q_a로 나눈다
  3) 극단값: 행정동 × 업종마다 매출이 큰 날을 자른 자료로 α를 고른다. 오차는 자르기 전 자료와 자른 자료에서 모두 잰다
  4) 업종 집합: 같은 방식의 오차를 업종 집합마다 다시 더한다 (업종마다 따로 나누므로 다시 고르지 않아도 된다)
- 결과 (dataset/results/allocation_retest/방식_비교/)
  - 방식_비교.csv, 방식_비교_업종별.csv, 방식_비교_시별.csv
  - 알파.csv                 모든 시로 고른 α: 업종마다, 업종 × 날의 종류마다, 연령대별 유동인구를 쓸 때, 극단값을 자른 뒤
  - 연령대_단위_오차.csv     날 × 행정동 × 업종 × 연령대 단위로 잰 오차 (지금 방식 대 연령대별 유동인구)
  - 극단값.csv
  - 업종_집합.csv
- "검증 아님"이라고 적은 줄은 그 시의 정답을 보고 α를 고른 값이다. 쓸 수 있는 방식이 아니라, α를 아무리 잘 골라도 넘을 수 없는 선을 보려는 것이다.
- 모든 결과는 탐색적이다.
"""
import time
from dataclasses import replace

import numpy as np
import pandas as pd

import retest_common
from retest_common import common

STARTED = time.time()
pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 40)

STORE_ONLY, NOW = retest_common.METHOD_STORE_ONLY, retest_common.METHOD_NOW
FLOW_ONLY = "유동인구 비중만 (참고)"
BY_DAY_TYPE = "업종 × 날의 종류 α"
AGE_FLOW = "연령대별 유동인구 + 업종별 α"
COMBINED = "연령대별 유동인구 + 업종 × 날의 종류 α"
CEILING = "끝: 시 × 업종마다 정답을 보고 고른 α (검증 아님)"
CEILING_DAY_TYPE = "끝: 시 × 업종 × 날의 종류마다 정답을 보고 고른 α (검증 아님)"
DATA_RAW, DATA_TRIMMED = "자르기 전", "극단값을 자른 뒤"


def error_with_alpha(region: retest_common.Region, store_share: np.ndarray, flow_share: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """정해진 α [업종, 날]로 나눴을 때 |나눈 값 − 실제|을 행정동으로 더한 것 [업종, 날]."""
    allocated = retest_common.allocate(region.total, store_share, flow_share, alpha)
    return np.abs(allocated - region.actual).sum(axis=0)


def trim_extremes(region: retest_common.Region, percentile: float, min_days: int) -> retest_common.Region:
    """행정동 × 업종마다, 매출이 있던 날의 하루 매출에서 percentile번째 백분위수를 넘는 값을 그 값으로 자른 지역 자료."""
    trimmed = region.actual.copy()
    for dong_position in range(trimmed.shape[0]):
        for industry_position in range(trimmed.shape[1]):
            series = trimmed[dong_position, industry_position]
            positive = series[series > 0]
            if len(positive) >= min_days:
                np.minimum(series, np.percentile(positive, percentile), out=series)
    return replace(region, actual=trimmed)


def cities_better(frame: pd.DataFrame, method: str, reference: str) -> int:
    """reference보다 절대 오차의 합이 작은 시의 수."""
    by_city = frame.groupby("region")[[method, reference]].sum()
    return int((by_city[method] < by_city[reference]).sum())


def main():
    cfg = common.load()
    rules = retest_common.rules(cfg)
    out = retest_common.out_dir("방식_비교")
    codes, names = retest_common.industries()
    tables = retest_common.load_tables()
    cities = common.get(cfg, "allocation_alpha.gyeonggi_validation.cities")
    day_type_names = list(rules["day_types"])
    assert list(rules["day_types"].values()) == [False, True], "날의 종류는 평일(offday 거짓), 쉬는 날(offday 참) 순서여야 한다"

    regions = {city: retest_common.build_region(tables, cfg, city) for city in cities}
    day_groups = {city: regions[city].days["offday"].to_numpy().astype(int) for city in cities}
    store_share, flow_share, age_flow_share = {}, {}, {}
    for city, region in regions.items():
        store_share[city], flow_share[city], flow_ok = retest_common.store_and_flow_shares(region)
        assert flow_ok.all()
        age_share = retest_common.age_sales_share(tables, cfg, region)
        age_flow_share[city] = retest_common.age_mixed_flow_share(region, age_share, flow_share[city], cfg)
        assert np.allclose(age_flow_share[city].sum(axis=0), 1), f"{city}: 연령대별 유동인구 비중의 합이 1이 아니다"
    errors = {city: retest_common.abs_error_by_alpha(regions[city].actual, store_share[city], flow_share[city]) for city in cities}
    errors_age = {city: retest_common.abs_error_by_alpha(regions[city].actual, store_share[city], age_flow_share[city]) for city in cities}
    retest_common.log("자료와 α 후보마다의 오차 준비 끝", STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 1) 방식 비교 (자르기 전 자료, 업종 17개)
    # ------------------------------------------------------------------------------------------------------
    method_errors = {
        STORE_ONLY: retest_common.fixed_alpha_error(errors, 1.0),
        FLOW_ONLY: retest_common.fixed_alpha_error(errors, 0.0),
        NOW: retest_common.held_out_error(errors),
        BY_DAY_TYPE: retest_common.held_out_error(errors, day_groups),
        AGE_FLOW: retest_common.held_out_error(errors_age),
        COMBINED: retest_common.held_out_error(errors_age, day_groups),
        CEILING: retest_common.own_best_error(errors),
        CEILING_DAY_TYPE: retest_common.own_best_error(errors, day_groups),
    }
    methods = list(method_errors)
    frame = retest_common.error_frame(regions, method_errors)
    overall = retest_common.wape_summary(frame, methods, cfg, reference=NOW)
    overall["cities_better_than_now"] = [cities_better(frame, method, NOW) if method != NOW else np.nan for method in methods]
    overall = overall.drop(columns=["group", "sales"])
    overall.to_csv(out / "방식_비교.csv", index=False, encoding="utf-8-sig")
    retest_common.log("1) 방식 비교 (WAPE %, 차이는 지금 방식 대비 %p)\n"
                      + retest_common.percent(overall, ["wape", "lo", "hi", "diff", "diff_lo", "diff_hi"], 2).to_string(index=False), STARTED)
    for by, file_name in (("industry", "방식_비교_업종별.csv"), ("region", "방식_비교_시별.csv")):
        table = retest_common.wape_summary(frame, methods, cfg, by=by).pivot_table(index=by, columns="method", values="wape", sort=False)[methods]
        table.reset_index().to_csv(out / file_name, index=False, encoding="utf-8-sig")
        retest_common.log(f"   {file_name}\n" + (table * 100).round(1).to_string(), STARTED)

    # 모든 시로 고른 α
    alpha_table = pd.DataFrame({"industry": names, "alpha_now": retest_common.final_alpha(errors)[:, 0]})
    by_day_type = retest_common.final_alpha(errors, day_groups)
    for position, day_type in enumerate(day_type_names):
        alpha_table[f"alpha_{day_type}"] = by_day_type[:, position]
    alpha_table["alpha_age_flow"] = retest_common.final_alpha(errors_age)[:, 0]

    # ------------------------------------------------------------------------------------------------------
    # 2) 연령대 단위로 잰 오차: 날 × 행정동 × 업종 × 연령대
    # ------------------------------------------------------------------------------------------------------
    dong_age_sales = retest_common.load_dong_age_sales()
    ages = rules["age_groups"]
    alpha_now = retest_common.held_out_alpha(errors)
    alpha_age = retest_common.held_out_alpha(errors_age)
    abs_error = {NOW: np.zeros(len(ages)), AGE_FLOW: np.zeros(len(ages))}
    age_sales = np.zeros(len(ages))
    for city in cities:
        region = regions[city]
        actual_age = retest_common.actual_by_age(dong_age_sales, cfg, region)                 # [연령대, 행정동, 업종, 날]
        age_total = actual_age.sum(axis=1)                                                    # [연령대, 업종, 날]
        age_sales += age_total.sum(axis=(1, 2))
        for position, age in enumerate(ages):
            allocated_now = retest_common.allocate(age_total[position], store_share[city], flow_share[city], alpha_now[city])
            abs_error[NOW][position] += np.abs(allocated_now - actual_age[position]).sum()
            _, flow_share_of_age, flow_ok = retest_common.store_and_flow_shares(region, region.usual_flow_by_age[age])
            flow_share_of_age = np.where(flow_ok[None], flow_share_of_age, flow_share[city])
            allocated_age = retest_common.allocate(age_total[position], store_share[city], flow_share_of_age, alpha_age[city])
            abs_error[AGE_FLOW][position] += np.abs(allocated_age - actual_age[position]).sum()
        del actual_age
    age_table = pd.DataFrame({"age_group": ages, "sales_share": age_sales / age_sales.sum(),
                              NOW: abs_error[NOW] / age_sales, AGE_FLOW: abs_error[AGE_FLOW] / age_sales})
    all_ages = {"age_group": "모든 연령대", "sales_share": 1.0, NOW: abs_error[NOW].sum() / age_sales.sum(), AGE_FLOW: abs_error[AGE_FLOW].sum() / age_sales.sum()}
    age_table = pd.concat([age_table, pd.DataFrame([all_ages])], ignore_index=True)
    age_table["diff"] = age_table[AGE_FLOW] - age_table[NOW]
    age_table.to_csv(out / "연령대_단위_오차.csv", index=False, encoding="utf-8-sig")
    retest_common.log("2) 연령대 단위로 잰 오차 (날 × 행정동 × 업종 × 연령대, WAPE %)\n"
                      + retest_common.percent(age_table, ["sales_share", NOW, AGE_FLOW, "diff"], 2).to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 3) 극단값을 자른 자료
    # ------------------------------------------------------------------------------------------------------
    percentile, min_days = rules["extreme"]["percentile"], rules["extreme"]["min_days"]
    trimmed_regions = {city: trim_extremes(region, percentile, min_days) for city, region in regions.items()}
    cut_share = 1 - sum(region.actual.sum() for region in trimmed_regions.values()) / sum(region.actual.sum() for region in regions.values())
    errors_trimmed = {city: retest_common.abs_error_by_alpha(trimmed_regions[city].actual, store_share[city], flow_share[city]) for city in cities}
    # 연령대별 유동인구 비중은 그날의 연령대 몫으로 섞은 것이라, 자른 자료에서도 같은 q를 쓴다 (시 단위의 연령대 몫은 자르지 않은 값)
    errors_trimmed_age = {city: retest_common.abs_error_by_alpha(trimmed_regions[city].actual, store_share[city], age_flow_share[city]) for city in cities}
    alpha_from_trimmed = retest_common.held_out_alpha(errors_trimmed)
    trimmed_method_errors = {
        STORE_ONLY: retest_common.fixed_alpha_error(errors_trimmed, 1.0),
        NOW: retest_common.held_out_error(errors_trimmed),
        COMBINED: retest_common.held_out_error(errors_trimmed_age, day_groups),
    }
    trimmed_frame = retest_common.error_frame(trimmed_regions, trimmed_method_errors)
    alpha_from_trimmed_on_raw = "자른 자료로 고른 업종별 α"
    frame[alpha_from_trimmed_on_raw] = retest_common.error_frame(
        regions, {alpha_from_trimmed_on_raw: {city: error_with_alpha(regions[city], store_share[city], flow_share[city], alpha_from_trimmed[city]) for city in cities}}
    )[alpha_from_trimmed_on_raw].to_numpy()
    extreme_rows = []
    for data_name, data_frame, data_methods in ((DATA_RAW, frame, [STORE_ONLY, NOW, alpha_from_trimmed_on_raw, COMBINED]),
                                                (DATA_TRIMMED, trimmed_frame, [STORE_ONLY, NOW, COMBINED])):
        summary = retest_common.wape_summary(data_frame, data_methods, cfg, reference=NOW)
        for row in summary.itertuples():
            extreme_rows.append({"data": data_name, "method": row.method, "wape": row.wape, "lo": row.lo, "hi": row.hi,
                                 "diff_vs_now": getattr(row, "diff", np.nan)})
    extreme_table = pd.DataFrame(extreme_rows)
    extreme_table.to_csv(out / "극단값.csv", index=False, encoding="utf-8-sig")
    alpha_table["alpha_trimmed"] = retest_common.final_alpha(errors_trimmed)[:, 0]
    alpha_table.to_csv(out / "알파.csv", index=False, encoding="utf-8-sig")
    changed = alpha_table[alpha_table["alpha_trimmed"].ne(alpha_table["alpha_now"])]
    retest_common.log(f"3) 극단값 (백분위수 {percentile}, 자르면 매출의 {cut_share * 100:.2f}%가 깎임)\n"
                      + retest_common.percent(extreme_table, ["wape", "lo", "hi", "diff_vs_now"], 2).to_string(index=False)
                      + f"\n   자른 뒤 α가 달라진 업종 {len(changed)}개: "
                      + ", ".join(f"{row.industry} {row.alpha_now:.2f}→{row.alpha_trimmed:.2f}" for row in changed.itertuples()), STARTED)
    retest_common.log("   모든 시로 고른 α\n" + alpha_table.to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 4) 업종 집합: 같은 오차를 업종 집합마다 다시 더한다
    # ------------------------------------------------------------------------------------------------------
    set_rows = []
    for set_name, set_industries in retest_common.industry_sets(cfg).items():
        for data_name, data_frame in ((DATA_RAW, frame), (DATA_TRIMMED, trimmed_frame)):
            part = data_frame[data_frame["industry"].isin(set_industries)]
            summary = retest_common.wape_summary(part, [STORE_ONLY, NOW, COMBINED], cfg, reference=NOW).set_index("method")
            set_rows.append({"industry_set": set_name, "n_industries": len(set_industries), "data": data_name,
                             "sales_share": part["sales"].sum() / data_frame["sales"].sum(),
                             STORE_ONLY: summary.loc[STORE_ONLY, "wape"], NOW: summary.loc[NOW, "wape"], COMBINED: summary.loc[COMBINED, "wape"],
                             "combined_minus_now": summary.loc[COMBINED, "diff"], "diff_lo": summary.loc[COMBINED, "diff_lo"],
                             "diff_hi": summary.loc[COMBINED, "diff_hi"]})
    set_table = pd.DataFrame(set_rows)
    set_table.to_csv(out / "업종_집합.csv", index=False, encoding="utf-8-sig")
    retest_common.log("4) 업종 집합 (WAPE %)\n" + retest_common.percent(
        set_table, ["sales_share", STORE_ONLY, NOW, COMBINED, "combined_minus_now", "diff_lo", "diff_hi"], 2).to_string(index=False), STARTED)
    retest_common.log(f"저장: {common.rel(out)}", STARTED)


if __name__ == "__main__":
    main()
