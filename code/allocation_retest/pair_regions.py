"""대응 지역 안에서 배분 오차를 잰다: 경기 전체 대신, 모델 실험이 고른 강남·춘천의 대응 지역에서.

    conda activate 26bigcontest
    python code/allocation_retest/pair_regions.py     # 모델 실험(code/pair_region/search_pairs.py) 다음에 (약 30초)

- 강남·춘천에는 행정동 실제 매출이 없어 배분 오차를 잴 수 없다. 그래서 강남·춘천과 닮았다고 본 경기 지역(대응 지역) 안에서만 잰다.
- 대응 지역은 모델 실험의 결과를 따른다 (dataset/results/pair_region/짝_지역/).
  - 고른 대응 지역: 고른_짝_지역.csv 가운데 배분 자료(점포, 유동인구, 행정동 매출)가 있는 것. 부천은 점포 자료가 없어 빠진다
  - 넓힌 대응 지역: 후보_하나씩.csv의 순위에서 배분 자료가 있고 서로 겹치지 않는 시·구를 위에서 extended_top개
- 나누는 일: 대응 지역이 구면 구 매출을 그 구의 행정동에, 시면 시 매출을 그 시의 행정동에 나눈다. 식은 지금 방식과 같다 (w = α·p + (1 − α)·q).
- 오차는 마지막 해(settings.md allocation_retest.pair_regions.eval_year)에서만 잰다. α를 어디서 고르는지에 따라 견준다
  1) 점포 비중만 (α = 1)
  2) 9개 시로 고른 α: 그 대응 지역이 든 시를 뺀 나머지 8개 시로 고른다 (지금 방식)
  3) 다른 대응 지역으로 고른 α: 같은 묶음의 다른 대응 지역들로 고른다 (대응 지역이 하나뿐이면 없음)
  4) 같은 지역의 앞선 해로 고른 α
  5) 끝: 같은 지역의 마지막 해 정답을 보고 고른 α (검증 아님)
- 결과 (dataset/results/allocation_retest/대응_지역/): 대응_지역_목록.csv, 대응_지역_오차.csv, 대응_지역_오차_업종별.csv, 대응_지역_알파.csv
- 모든 결과는 탐색적이다. 대응 지역은 행정동이 12~44개뿐이라 값이 크게 흔들릴 수 있다.
"""
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

import retest_common
from retest_common import common

sys.path.insert(0, str(retest_common.ROOT / "code" / "pair_region"))
import build_candidates  # noqa: E402  (구 이름 → 행정동코드 앞 5자리)
import pair_common  # noqa: E402  (겹치는 단위인지)

STARTED = time.time()
pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 40)

SET_CHOSEN, SET_EXTENDED = "고른 대응 지역", "넓힌 대응 지역"
STORE_ONLY = retest_common.METHOD_STORE_ONLY
FROM_CITIES = "9개 시로 고른 α (그 시 제외)"
FROM_OTHER_PAIRS = "다른 대응 지역으로 고른 α"
FROM_OWN_PAST = "같은 지역의 앞선 해로 고른 α"
CEILING = "끝: 그 해 정답을 보고 고른 α (검증 아님)"
METHODS = [STORE_ONLY, FROM_CITIES, FROM_OTHER_PAIRS, FROM_OWN_PAST, CEILING]
ALL_REGIONS = "묶음 전체"


def pick_by_industry(error: np.ndarray, alpha_index: np.ndarray) -> np.ndarray:
    """업종마다 고른 α 위치의 오차를 꺼낸다. error [α, 업종, 날], alpha_index [업종] → [업종, 날]."""
    return error[alpha_index, np.arange(error.shape[1])]


def main():
    cfg = common.load()
    rules = retest_common.rules(cfg)["pair_regions"]
    eval_year = rules["eval_year"]
    out = retest_common.out_dir("대응_지역")
    codes, names = retest_common.industries()
    alphas = retest_common.alpha_candidates()
    tables = retest_common.load_tables()
    cities = common.get(cfg, "allocation_alpha.gyeonggi_validation.cities")

    # ------------------------------------------------------------------------------------------------------
    # 1) 대응 지역 목록
    # ------------------------------------------------------------------------------------------------------
    pair_dir = common.paths()["results_dir"] / "pair_region" / "짝_지역"
    if not (pair_dir / "고른_짝_지역.csv").exists():
        raise FileNotFoundError(f"{common.rel(pair_dir)} 에 모델 실험의 결과가 없습니다. 먼저 돌리세요: python code/pair_region/search_pairs.py")
    chosen = pd.read_csv(pair_dir / "고른_짝_지역.csv", encoding="utf-8-sig")
    singles = pd.read_csv(pair_dir / "후보_하나씩.csv", encoding="utf-8-sig")
    candidates = singles.drop_duplicates("candidate").set_index("candidate")
    level_of, city_of = candidates["level"].to_dict(), candidates["city"].to_dict()
    _, dong_names = build_candidates.city_centers(cfg, cities)
    district_of_dong = dong_names.set_index("dong_code")["district_name"]
    district_prefix = {}                                            # "수원시 권선구" → 그 구 행정동코드의 앞 5자리
    for city in cities:
        for dong in tables.sales.loc[tables.sales["city"].eq(city), "dong"].unique():
            district_name = district_of_dong.get(dong, "")
            if district_name:
                district_prefix[f"{city} {district_name}"] = dong[:5]

    list_rows = []
    for target in chosen["target"].unique():
        rank_of = singles[singles["target"].eq(target)].set_index("candidate")["rank"]
        chosen_units = list(chosen.loc[chosen["target"].eq(target), "partner"])
        for unit in chosen_units:
            usable = level_of.get(unit) in ("시", "구") and city_of.get(unit) in cities
            list_rows.append({"target": target, "set": SET_CHOSEN, "unit": unit, "level": level_of.get(unit), "city": city_of.get(unit),
                              "rank": int(rank_of[unit]), "used": usable, "reason": "" if usable else "배분 자료(점포, 행정동 매출)가 없는 시"})
        ranked = singles[singles["target"].eq(target) & singles["level"].isin(["시", "구"]) & singles["city"].isin(cities)].sort_values("rank")
        extended = []
        for row in ranked.itertuples():
            if len(extended) == rules["extended_top"]:
                break
            if any(pair_common.units_overlap(row.candidate, other, level_of, city_of) for other in extended):
                continue
            extended.append(row.candidate)
            list_rows.append({"target": target, "set": SET_EXTENDED, "unit": row.candidate, "level": row.level, "city": row.city,
                              "rank": int(row.rank), "used": True, "reason": ""})
    unit_list = pd.DataFrame(list_rows)

    def region_of(unit: str) -> retest_common.Region:
        if level_of[unit] == "시":
            return retest_common.build_region(tables, cfg, unit)
        return retest_common.build_region(tables, cfg, city_of[unit], name=unit, dong_prefix=district_prefix[unit])

    # ------------------------------------------------------------------------------------------------------
    # 2) 오차: 9개 시(α를 고르는 데 씀)와 대응 지역마다, α 후보마다
    # ------------------------------------------------------------------------------------------------------
    city_error_sum = {}                                             # 시 → [α, 업종] 모든 해를 더한 오차
    city_regions, city_errors = {}, {}
    for city in cities:
        region = retest_common.build_region(tables, cfg, city)
        store_share, flow_share, _ = retest_common.store_and_flow_shares(region)
        error = retest_common.abs_error_by_alpha(region.actual, store_share, flow_share)
        city_regions[city], city_errors[city] = region, error
        city_error_sum[city] = error.sum(axis=2)
    all_cities_sum = sum(city_error_sum.values())

    unit_regions, unit_errors = {}, {}
    for unit in unit_list.loc[unit_list["used"], "unit"].unique():
        region = region_of(unit)
        store_share, flow_share, _ = retest_common.store_and_flow_shares(region)
        unit_regions[unit] = region
        unit_errors[unit] = retest_common.abs_error_by_alpha(region.actual, store_share, flow_share)
    unit_list["n_dongs"] = unit_list["unit"].map(lambda unit: len(unit_regions[unit].dongs) if unit in unit_regions else np.nan)
    unit_list.to_csv(out / "대응_지역_목록.csv", index=False, encoding="utf-8-sig")
    retest_common.log("1) 대응 지역 목록\n" + unit_list.to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 3) 묶음(지역 × 고른·넓힌)마다, 마지막 해의 오차
    # ------------------------------------------------------------------------------------------------------
    summary_rows, industry_rows, alpha_rows = [], [], []
    for (target, set_name), group in unit_list[unit_list["used"]].groupby(["target", "set"], sort=False):
        units = list(group["unit"])
        eval_regions, method_errors = {}, {method: {} for method in METHODS}
        for unit in units:
            region, error = unit_regions[unit], unit_errors[unit]
            in_eval = region.days["year"].eq(eval_year).to_numpy()
            before_eval = region.days["year"].lt(eval_year).to_numpy()
            eval_regions[unit] = replace(region, days=region.days[in_eval].reset_index(drop=True), actual=region.actual[:, :, in_eval])
            eval_error = error[:, :, in_eval]
            store_only_index = np.zeros(len(names), int)                       # α 후보의 첫 값이 1이다
            from_cities_index = (all_cities_sum - city_error_sum[region.city]).argmin(axis=0)
            own_past_index = error[:, :, before_eval].sum(axis=2).argmin(axis=0)
            ceiling_index = eval_error.sum(axis=2).argmin(axis=0)
            method_errors[STORE_ONLY][unit] = pick_by_industry(eval_error, store_only_index)
            method_errors[FROM_CITIES][unit] = pick_by_industry(eval_error, from_cities_index)
            method_errors[FROM_OWN_PAST][unit] = pick_by_industry(eval_error, own_past_index)
            method_errors[CEILING][unit] = pick_by_industry(eval_error, ceiling_index)
            others = [other for other in units if other != unit]
            if others:
                other_pairs_index = sum(unit_errors[other].sum(axis=2) for other in others).argmin(axis=0)
                method_errors[FROM_OTHER_PAIRS][unit] = pick_by_industry(eval_error, other_pairs_index)
            else:
                other_pairs_index = None
                method_errors[FROM_OTHER_PAIRS][unit] = np.full_like(method_errors[STORE_ONLY][unit], np.nan)
            for position, industry in enumerate(names):
                alpha_rows.append({"target": target, "set": set_name, "unit": unit, "industry": industry,
                                   FROM_CITIES: alphas[from_cities_index[position]],
                                   FROM_OTHER_PAIRS: np.nan if other_pairs_index is None else alphas[other_pairs_index[position]],
                                   FROM_OWN_PAST: alphas[own_past_index[position]], CEILING: alphas[ceiling_index[position]]})
        usable_methods = [method for method in METHODS if not (method == FROM_OTHER_PAIRS and len(units) == 1)]
        frame = retest_common.error_frame(eval_regions, {method: method_errors[method] for method in usable_methods})
        for scope, part in [(ALL_REGIONS, frame)] + [(unit, frame[frame["region"].eq(unit)]) for unit in units]:
            summary = retest_common.wape_summary(part, usable_methods, cfg, reference=FROM_CITIES).set_index("method")
            row = {"target": target, "set": set_name, "unit": scope,
                   "n_dongs": sum(len(unit_regions[unit].dongs) for unit in units) if scope == ALL_REGIONS else len(unit_regions[scope].dongs)}
            for method in METHODS:
                row[method] = summary.loc[method, "wape"] if method in summary.index else np.nan
            row["from_cities_lo"], row["from_cities_hi"] = summary.loc[FROM_CITIES, "lo"], summary.loc[FROM_CITIES, "hi"]
            for method, label in ((FROM_OTHER_PAIRS, "other_pairs"), (FROM_OWN_PAST, "own_past")):
                if method in summary.index:
                    row[f"{label}_minus_from_cities"] = summary.loc[method, "diff"]
                    row[f"{label}_diff_lo"], row[f"{label}_diff_hi"] = summary.loc[method, "diff_lo"], summary.loc[method, "diff_hi"]
            summary_rows.append(row)
        by_industry = retest_common.wape_summary(frame, usable_methods, cfg, by="industry").pivot_table(index="industry", columns="method", values="wape", sort=False)
        industry_rows.append(by_industry.reset_index().assign(target=target, set=set_name))

    # 견줄 값: 9개 시 전체를 같은 해에 같은 방식(그 시를 빼고 고른 α)으로 잰 오차
    reference_regions, reference_errors = {}, {STORE_ONLY: {}, FROM_CITIES: {}}
    for city in cities:
        region, error = city_regions[city], city_errors[city]
        in_eval = region.days["year"].eq(eval_year).to_numpy()
        reference_regions[city] = replace(region, days=region.days[in_eval].reset_index(drop=True), actual=region.actual[:, :, in_eval])
        reference_errors[STORE_ONLY][city] = error[0][:, in_eval]
        reference_errors[FROM_CITIES][city] = pick_by_industry(error[:, :, in_eval], (all_cities_sum - city_error_sum[city]).argmin(axis=0))
    reference_frame = retest_common.error_frame(reference_regions, reference_errors)
    reference = retest_common.wape_summary(reference_frame, [STORE_ONLY, FROM_CITIES], cfg).set_index("method")["wape"]
    summary_rows.append({"target": "(견줄 값)", "set": "경기 9개 시 전체", "unit": ALL_REGIONS,
                         "n_dongs": sum(len(region.dongs) for region in city_regions.values()),
                         STORE_ONLY: reference[STORE_ONLY], FROM_CITIES: reference[FROM_CITIES]})

    summary_table = pd.DataFrame(summary_rows)
    summary_table.to_csv(out / "대응_지역_오차.csv", index=False, encoding="utf-8-sig")
    pd.concat(industry_rows, ignore_index=True).to_csv(out / "대응_지역_오차_업종별.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(alpha_rows).to_csv(out / "대응_지역_알파.csv", index=False, encoding="utf-8-sig")
    percent_columns = METHODS + ["from_cities_lo", "from_cities_hi", "other_pairs_minus_from_cities", "other_pairs_diff_lo", "other_pairs_diff_hi",
                                 "own_past_minus_from_cities", "own_past_diff_lo", "own_past_diff_hi"]
    retest_common.log(f"2) {eval_year}년의 WAPE (%), 차이는 '9개 시로 고른 α' 대비 %p\n"
                      + retest_common.percent(summary_table, percent_columns).to_string(index=False), STARTED)
    retest_common.log(f"저장: {common.rel(out)}", STARTED)


if __name__ == "__main__":
    main()
