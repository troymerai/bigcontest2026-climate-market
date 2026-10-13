"""지금 방식의 오차를 다시 내고, 오차가 어디서 큰지와 매출이 얼마나 쏠려 있는지 본다.

    conda activate 26bigcontest
    python code/allocation_retest/diagnose_errors.py     # build_age_sales.py 다음에 (약 1분)

- 방식은 바꾸지 않는다. 지금 방식(업종별 α, 시 하나를 빼고 고름)의 오차를 여러 방향으로 나눠 볼 뿐이다.
- 결과 (dataset/results/allocation_retest/진단/)
  - 기준_재현.csv         점포 비중만, 지금 방식의 WAPE. 지금 방식의 검증 결과(검증_판정.csv)와 같은지 확인한다
  - 오차_업종별.csv, 오차_시별.csv
  - 오차_행정동별.csv     행정동마다 매출, 절대 오차, WAPE, 많이 받았는지 적게 받았는지
  - 오차_큰_칸.csv        절대 오차가 큰 행정동 × 업종 칸
  - 오차_나누어_보기.csv  날 단위 오차를 달·기간 전체로 묶었을 때, 정답 몫을 알고 고정했을 때 (오차가 날마다의 흔들림인지, 몫 자체가 틀린 것인지)
  - 오차_연령대별.csv     연령대마다의 오차 (날 × 행정동 × 업종 × 연령대)
  - 매출_쏠림.csv         업종마다 실제 매출의 쏠림과, 극단값 기준으로 자르면 깎이는 매출
- 모든 결과는 탐색적이다.
"""
import sys
import time

import numpy as np
import pandas as pd

import retest_common
from retest_common import common

sys.path.insert(0, str(retest_common.ROOT / "code" / "pair_region"))
import build_candidates  # noqa: E402  (행정동 코드 → 이름)

STARTED = time.time()
pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 40)


LEVEL_DAY, LEVEL_MONTH, LEVEL_PERIOD = "날", "달", "기간 전체"
ALL_AGES = "모든 연령대"


def wape_at_level(allocated: dict, regions: dict, level: str) -> float:
    """나눈 값과 실제를 날 묶음(날 그대로, 달, 기간 전체)으로 먼저 더한 뒤의 WAPE."""
    abs_error = 0.0
    sales = 0.0
    for name, region in regions.items():
        difference = allocated[name] - region.actual                       # [행정동, 업종, 날]
        if level == LEVEL_DAY:
            abs_error += np.abs(difference).sum()
        elif level == LEVEL_PERIOD:
            abs_error += np.abs(difference.sum(axis=2)).sum()
        else:
            month_of_day = (region.days["year"] * 100 + region.days["month"]).to_numpy()
            for month in np.unique(month_of_day):
                abs_error += np.abs(difference[:, :, month_of_day == month].sum(axis=2)).sum()
        sales += region.actual.sum()
    return abs_error / sales


def main():
    cfg = common.load()
    rules = retest_common.rules(cfg)
    out = retest_common.out_dir("진단")
    codes, names = retest_common.industries()
    tables = retest_common.load_tables()
    cities = common.get(cfg, "allocation_alpha.gyeonggi_validation.cities")
    regions = {city: retest_common.build_region(tables, cfg, city) for city in cities}
    shares = {city: retest_common.store_and_flow_shares(region)[:2] for city, region in regions.items()}
    errors = {city: retest_common.abs_error_by_alpha(regions[city].actual, *shares[city]) for city in cities}
    retest_common.log(f"시 {len(cities)}개, 행정동 {sum(len(region.dongs) for region in regions.values())}개, 업종 {len(codes)}개", STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 1) 지금 값 다시 내기
    # ------------------------------------------------------------------------------------------------------
    store_only, now = retest_common.METHOD_STORE_ONLY, retest_common.METHOD_NOW
    frame = retest_common.error_frame(regions, {store_only: retest_common.fixed_alpha_error(errors, 1.0),
                                                now: retest_common.held_out_error(errors)})
    overall = retest_common.wape_summary(frame, [store_only, now], cfg, reference=store_only)
    previous = pd.read_csv(retest_common.previous_result_dir() / "검증_판정.csv", encoding="utf-8-sig").iloc[0]
    overall["previous"] = [previous["wape_h1"], previous["wape_ind"]]
    assert np.allclose(overall["wape"], overall["previous"], rtol=0, atol=1e-12), "지금 방식의 검증 결과와 다르다"
    overall.to_csv(out / "기준_재현.csv", index=False, encoding="utf-8-sig")
    retest_common.log("1) 지금 값 다시 내기: 지금 방식의 검증 결과와 같음\n"
                      + retest_common.percent(overall, ["wape", "lo", "hi", "diff", "diff_lo", "diff_hi", "previous"], 2).drop(columns="sales").to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 2) 업종별, 시별
    # ------------------------------------------------------------------------------------------------------
    for by, file_name in (("industry", "오차_업종별.csv"), ("region", "오차_시별.csv")):
        table = retest_common.wape_summary(frame, [store_only, now], cfg, reference=store_only, by=by)
        wide = table.pivot_table(index=by, columns="method", values="wape", sort=False)
        wide["sales_share"] = table.drop_duplicates(by).set_index(by)["sales"] / frame["sales"].sum()
        wide["error_share"] = frame.groupby(by, sort=False)[now].sum() / frame[now].sum()          # 전체 절대 오차 가운데 이 묶음의 몫
        wide = wide.reset_index()
        wide.to_csv(out / file_name, index=False, encoding="utf-8-sig")
        retest_common.log(f"2) {file_name}\n" + retest_common.percent(wide, [store_only, now, "sales_share", "error_share"]).to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 3) 행정동별, 칸별: 지금 방식으로 나눈 값을 행정동 단위로 남겨 본다
    # ------------------------------------------------------------------------------------------------------
    alpha_now = retest_common.held_out_alpha(errors)
    allocated = {city: retest_common.allocate(regions[city].total, *shares[city], alpha_now[city]) for city in cities}
    _, dong_names = build_candidates.city_centers(cfg, cities)
    dong_label = (dong_names["district_name"].fillna("") + " " + dong_names["dong_name"]).str.strip()
    dong_label.index = dong_names["dong_code"]
    dong_rows, cell_rows = [], []
    for city in cities:
        region = regions[city]
        difference = allocated[city] - region.actual                       # [행정동, 업종, 날]
        abs_by_cell = np.abs(difference).sum(axis=2)                       # [행정동, 업종]
        signed_by_cell = difference.sum(axis=2)
        sales_by_cell = region.actual.sum(axis=2)
        for position, dong in enumerate(region.dongs):
            dong_rows.append({"city": city, "dong": dong, "dong_name": dong_label.get(dong, dong),
                              "sales": sales_by_cell[position].sum(), "abs_error": abs_by_cell[position].sum(),
                              "signed_error": signed_by_cell[position].sum(), "stores": region.store_count[position].sum()})
            for industry_position, industry in enumerate(names):
                cell_rows.append({"city": city, "dong": dong, "dong_name": dong_label.get(dong, dong), "industry": industry,
                                  "sales": sales_by_cell[position, industry_position], "allocated": sales_by_cell[position, industry_position] + signed_by_cell[position, industry_position],
                                  "abs_error": abs_by_cell[position, industry_position],
                                  "stores": region.store_count[position, industry_position]})
    dong_table = pd.DataFrame(dong_rows)
    total_abs_error = dong_table["abs_error"].sum()
    dong_table["wape"] = dong_table["abs_error"] / dong_table["sales"].where(dong_table["sales"] > 0)
    dong_table["error_share"] = dong_table["abs_error"] / total_abs_error
    dong_table["received"] = np.where(dong_table["signed_error"] > 0, "실제보다 많이 받음", "실제보다 적게 받음")
    dong_table = dong_table.sort_values("abs_error", ascending=False).reset_index(drop=True)
    dong_table.to_csv(out / "오차_행정동별.csv", index=False, encoding="utf-8-sig")
    cell_table = pd.DataFrame(cell_rows)
    cell_table["error_share"] = cell_table["abs_error"] / total_abs_error
    cell_table["city_industry_sales_share"] = cell_table["sales"] / cell_table.groupby(["city", "industry"])["sales"].transform("sum")
    cell_table["city_industry_store_share"] = cell_table["stores"] / cell_table.groupby(["city", "industry"])["stores"].transform("sum").replace(0, np.nan)
    cell_table = cell_table.sort_values("abs_error", ascending=False).reset_index(drop=True)
    cell_table.head(200).to_csv(out / "오차_큰_칸.csv", index=False, encoding="utf-8-sig")
    n_dongs = len(dong_table)
    top_tenth = dong_table.head(n_dongs // 10)
    retest_common.log(f"3) 행정동 {n_dongs}개 가운데 오차가 큰 {len(top_tenth)}개(10%)가 전체 절대 오차의 {top_tenth['error_share'].sum() * 100:.1f}%, "
                      f"매출의 {top_tenth['sales'].sum() / dong_table['sales'].sum() * 100:.1f}% | WAPE가 100%를 넘는 행정동 {int((dong_table['wape'] > 1).sum())}개\n"
                      + retest_common.percent(dong_table.head(12), ["wape", "error_share"])[["city", "dong_name", "wape", "error_share", "received", "stores"]].to_string(index=False), STARTED)
    retest_common.log("   절대 오차가 큰 칸 12개 (실제 몫 대 점포 몫)\n"
                      + retest_common.percent(cell_table.head(12), ["error_share", "city_industry_sales_share", "city_industry_store_share"])[
                          ["city", "dong_name", "industry", "error_share", "city_industry_sales_share", "city_industry_store_share"]].to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 4) 오차를 나눠 보기: 날마다의 흔들림인가, 행정동의 몫 자체가 틀린 것인가
    # ------------------------------------------------------------------------------------------------------
    month_weekday = {city: (regions[city].days["year"] * 10000 + regions[city].days["month"] * 100 + regions[city].days["dow"]).to_numpy() for city in cities}

    def oracle_share_allocation(group_of_day: dict | None) -> dict:
        """정답 몫으로 나눈 값: 묶음(기간 전체, 또는 달 × 요일) 안에서 행정동의 실제 매출 몫을 알고 그대로 쓴다."""
        result = {}
        for city in cities:
            region = regions[city]
            groups = np.zeros(len(region.days), int) if group_of_day is None else group_of_day[city]
            oracle = np.zeros_like(region.actual)
            for group in np.unique(groups):
                in_group = groups == group
                dong_sales = region.actual[:, :, in_group].sum(axis=2)                       # [행정동, 업종]
                group_total = dong_sales.sum(axis=0, keepdims=True)
                share = np.where(group_total > 0, dong_sales / np.where(group_total > 0, group_total, 1), 0.0)
                oracle[:, :, in_group] = share[:, :, None] * region.total[None][:, :, in_group]
            result[city] = oracle
        return result

    oracle_period = oracle_share_allocation(None)
    oracle_month_weekday = oracle_share_allocation(month_weekday)
    decomposition = pd.DataFrame([
        {"what": "지금 방식, 날 단위 (기준)", "wape": wape_at_level(allocated, regions, LEVEL_DAY)},
        {"what": "지금 방식, 달로 묶은 뒤", "wape": wape_at_level(allocated, regions, LEVEL_MONTH)},
        {"what": "지금 방식, 기간 전체로 묶은 뒤 (몫 자체가 틀린 만큼)", "wape": wape_at_level(allocated, regions, LEVEL_PERIOD)},
        {"what": "정답 몫을 알고 기간 내내 고정했을 때, 날 단위 (고정 몫으로 갈 수 있는 끝)", "wape": wape_at_level(oracle_period, regions, LEVEL_DAY)},
        {"what": "정답 몫을 달 × 요일마다 알고 썼을 때, 날 단위", "wape": wape_at_level(oracle_month_weekday, regions, LEVEL_DAY)},
    ])
    decomposition.to_csv(out / "오차_나누어_보기.csv", index=False, encoding="utf-8-sig")
    retest_common.log("4) 오차를 나눠 보기\n" + retest_common.percent(decomposition, ["wape"]).to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 5) 연령대별: 지금 방식은 모든 연령대의 매출을 같은 몫으로 나눈다. 연령대마다의 실제 매출과 견준다
    # ------------------------------------------------------------------------------------------------------
    dong_age_sales = retest_common.load_dong_age_sales()
    ages = rules["age_groups"]
    age_abs_error = np.zeros((len(ages), len(names)))
    age_sales = np.zeros((len(ages), len(names)))
    for city in cities:
        region = regions[city]
        actual_age = retest_common.actual_by_age(dong_age_sales, cfg, region)          # [연령대, 행정동, 업종, 날]
        weight = np.divide(allocated[city], region.total[None], out=np.zeros_like(allocated[city]), where=region.total[None] > 0)
        allocated_age = weight[None] * actual_age.sum(axis=1, keepdims=True)           # 연령대의 시 매출 × 같은 몫
        age_abs_error += np.abs(allocated_age - actual_age).sum(axis=(1, 3))
        age_sales += actual_age.sum(axis=(1, 3))
        del actual_age, allocated_age
    age_table = pd.DataFrame({"age_group": ages, "sales_share": age_sales.sum(axis=1) / age_sales.sum(),
                              "wape": age_abs_error.sum(axis=1) / age_sales.sum(axis=1)})
    age_by_industry = pd.DataFrame(age_abs_error / np.where(age_sales > 0, age_sales, np.nan), index=ages, columns=names).T
    age_by_industry.insert(0, ALL_AGES, age_abs_error.sum(axis=0) / age_sales.sum(axis=0))
    all_ages_wape = age_abs_error.sum() / age_sales.sum()
    age_table = pd.concat([age_table, pd.DataFrame([{"age_group": ALL_AGES, "sales_share": 1.0, "wape": all_ages_wape}])], ignore_index=True)
    age_table.to_csv(out / "오차_연령대별.csv", index=False, encoding="utf-8-sig")
    age_by_industry.reset_index(names="industry").to_csv(out / "오차_연령대별_업종별.csv", index=False, encoding="utf-8-sig")
    retest_common.log("5) 연령대별 오차 (날 × 행정동 × 업종 × 연령대)\n" + retest_common.percent(age_table, ["sales_share", "wape"]).to_string(index=False)
                      + "\n" + (age_by_industry * 100).round(0).to_string(), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 6) 매출 쏠림과 극단값
    # ------------------------------------------------------------------------------------------------------
    percentile, min_days = rules["extreme"]["percentile"], rules["extreme"]["min_days"]
    skew_rows = []
    for industry_position, industry in enumerate(names):
        day_values, dong_totals, cut_amount, cut_cells, n_cells = [], [], 0.0, 0, 0
        for city in cities:
            cell_sales = regions[city].actual[:, industry_position, :]                  # [행정동, 날]
            day_values.append(cell_sales[cell_sales > 0])
            dong_totals.append(cell_sales.sum(axis=1))
            for dong_series in cell_sales:
                positive = dong_series[dong_series > 0]
                if len(positive) < min_days:
                    continue
                n_cells += 1
                cap = np.percentile(positive, percentile)
                over = np.clip(positive - cap, 0, None).sum()
                cut_amount += over
                cut_cells += int(over > 0)
        day_values = np.sort(np.concatenate(day_values))[::-1]
        dong_totals = np.sort(np.concatenate(dong_totals))[::-1]
        skew_rows.append({"industry": industry,
                          "top1pct_rows_sales_share": day_values[: max(1, len(day_values) // 100)].sum() / day_values.sum(),
                          "largest_over_median": day_values[0] / np.median(day_values),
                          "top_dong_sales_share": dong_totals[0] / dong_totals.sum(),
                          "top5_dong_sales_share": dong_totals[:5].sum() / dong_totals.sum(),
                          "cells_trimmed": n_cells, "sales_cut_share": cut_amount / day_values.sum()})
    skew_table = pd.DataFrame(skew_rows)
    skew_table.to_csv(out / "매출_쏠림.csv", index=False, encoding="utf-8-sig")
    retest_common.log(f"6) 매출 쏠림과 극단값 (행정동 × 업종마다 매출이 있던 날의 {percentile}번째 백분위수를 넘는 값을 자름)\n"
                      + retest_common.percent(skew_table, ["top1pct_rows_sales_share", "top_dong_sales_share", "top5_dong_sales_share", "sales_cut_share"]).round(1).to_string(index=False), STARTED)
    retest_common.log(f"저장: {common.rel(out)}", STARTED)


if __name__ == "__main__":
    main()
