"""짝 지역 고르기: 강남과 춘천 각각, 함께 학습하면 검증 오차가 가장 낮아지는 경기 지역 조합을 찾는다.

    conda activate 26bigcontest
    python code/pair_region/search_pairs.py

- 모델은 팀 모델링의 고정 설정 LightGBM 하나만 쓴다 (settings.md modeling.lightgbm). 튜닝은 짝 지역을 고른 뒤에 한다.
- 오차는 그 지역의 검증 날짜(148일)에서 잰 log-MAE다. 시험 날짜는 쓰지 않는다.
- 순서
  1) 기준: 그 지역만, 강남·춘천 함께(지금 방식), 경기 8개 시 전체를 더한 것 (2022년을 넣은 것도 견줌)
  2) 후보를 하나씩 붙여 본다 (시·구·행정동과 다른 한쪽 지역)
  3) 좋은 순서로 top_singles개만 남겨, 가장 좋은 후보에서 시작해 하나씩 더한다. 줄어든 오차가 표준오차 × min_gain_in_se보다
     커야 더하고, 그런 후보가 없거나 max_partners개가 되면 멈춘다. 이미 고른 단위와 같은 땅이 겹치는 후보(시와 그 시의 구 등)는
     더하지 않는다 (settings.md pair_region.search)
  4) 구조: 지역마다 따로 만든 모델과, 두 지역과 짝 지역을 모두 합친 한 모델을 견준다
  5) 확인: 검증 날짜의 겹을 다른 씨앗으로 다시 나눠도 고른 조합이 기준보다 나은지 본다
- 결과 (dataset/results/pair_region/짝_지역/)
  - 기준_성능.csv, 후보_하나씩.csv, 조합_단계.csv, 고른_짝_지역.csv, 구조_비교.csv, 겹_다시_나누기.csv, 겹밖_예측.parquet
- 모든 결과는 탐색적이다. 같은 검증 날짜로 후보 수십 개를 견줘 고른 것이라, 고른 조합의 검증 오차는 실제보다 좋게 보인다.
"""
import time

import pandas as pd
from joblib import Parallel, delayed

import pair_common
from pair_common import common

STARTED = time.time()
WORKERS = 7                       # 동시에 돌리는 조합 수
THREADS_PER_MODEL = pair_common.SEARCH_THREADS
MAIN_CITIES_LABEL = "경기 8개 시"


def evaluate(label: str, target_regions: list[str], rows: pd.DataFrame, spec: dict, split: pd.DataFrame, cfg: dict) -> tuple[str, pd.DataFrame]:
    """rows로 학습해 target_regions의 검증 날짜를 예측한다. 반환: (이름, 겹 밖 예측)."""
    predictions = pair_common.validate(spec, rows, split, target_regions, cfg, THREADS_PER_MODEL)
    return label, predictions


def evaluate_many(tasks: list[tuple], spec: dict, split: pd.DataFrame, cfg: dict) -> dict:
    """tasks = [(이름, 맞히려는 지역 목록, 학습 행)]을 동시에 돌린다. 반환: {이름: 겹 밖 예측}."""
    results = Parallel(n_jobs=WORKERS)(
        delayed(evaluate)(label, target_regions, rows, spec, split, cfg) for label, target_regions, rows in tasks)
    return dict(results)


def main():
    cfg = common.load()
    rules = pair_common.rules(cfg)
    search = rules["search"]
    out = pair_common.out_dir("짝_지역")
    split = pair_common.load_split()
    spec = pair_common.fixed_lightgbm_spec(cfg)
    targets = rules["targets"]

    target_rows = pair_common.load_target_rows(cfg)
    rows_of_target = {region: target_rows[target_rows["region"].eq(region)] for region in targets}
    candidates = pair_common.candidate_list()
    candidate_rows = pair_common.load_candidate_rows(cfg)
    rows_of_candidate = {region: rows for region, rows in candidate_rows.groupby("region", sort=False)}
    assert set(candidates["unit"]) == set(rows_of_candidate)
    main_cities = common.get(cfg, "gyeonggi.cities.main")
    info = candidates.set_index("unit")[["level", "city", "years"]]
    level_of, city_of = info["level"].to_dict(), info["city"].to_dict()
    pair_common.log(f"후보 {len(candidates)}개 (시 {int(candidates['level'].eq('시').sum())}, 구 {int(candidates['level'].eq('구').sum())}, "
                    f"행정동 {int(candidates['level'].eq('행정동').sum())}) | 모델: 고정 설정 LightGBM", STARTED)

    def rows_for(target: str, partners: list[str]) -> pd.DataFrame:
        """맞히려는 지역과 짝 지역의 행을 붙인다. 짝 지역 이름이 강남·춘천이면 팀 공유 표의 행을 쓴다."""
        parts = [rows_of_target[target]]
        for partner in partners:
            parts.append(rows_of_target[partner] if partner in rows_of_target else rows_of_candidate[partner])
        return pair_common.stack_rows(parts)

    # ------------------------------------------------------------------------------------------------------
    # 1) 기준
    # ------------------------------------------------------------------------------------------------------
    team_all_years = pair_common.load_team_gyeonggi_rows(cfg, common.get(cfg, "gyeonggi.period.main_years"))
    tasks = []
    for target in targets:
        other = [region for region in targets if region != target]
        tasks.append((f"{target}|그 지역만", [target], rows_for(target, [])))
        tasks.append((f"{target}|강남·춘천 함께 (지금 방식)", [target], rows_for(target, other)))
        tasks.append((f"{target}|그 지역 + {MAIN_CITIES_LABEL} (2023~2025)", [target], rows_for(target, main_cities)))
        tasks.append((f"{target}|강남·춘천 + {MAIN_CITIES_LABEL} (2023~2025)", [target], rows_for(target, other + main_cities)))
        with_2022 = pair_common.stack_rows([target_rows, team_all_years])
        tasks.append((f"{target}|강남·춘천 + {MAIN_CITIES_LABEL} (2022~2025)", [target], with_2022))
    reference = evaluate_many(tasks, spec, split, cfg)
    reference_rows = []
    for label, predictions in reference.items():
        target, name = label.split("|")
        gain, standard_error = pair_common.paired_gain(reference[f"{target}|그 지역만"], predictions)
        scores = pair_common.score_table(predictions, ["region"]).iloc[0]
        reference_rows.append({"target": target, "training": name, "log_MAE": scores["log_MAE"], "WAPE": scores["WAPE"],
                               "gain_vs_alone": gain, "gain_se": standard_error})
    reference_table = pd.DataFrame(reference_rows)
    reference_table.to_csv(out / "기준_성능.csv", index=False, encoding="utf-8-sig")
    pair_common.log("기준 성능\n" + reference_table.round(4).to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 2) 후보를 하나씩
    # ------------------------------------------------------------------------------------------------------
    tasks = []
    for target in targets:
        other = [region for region in targets if region != target]
        for candidate in other + list(candidates["unit"]):
            tasks.append((f"{target}|{candidate}", [target], rows_for(target, [candidate])))
    singles = evaluate_many(tasks, spec, split, cfg)
    single_rows = []
    for label, predictions in singles.items():
        target, candidate = label.split("|")
        gain, standard_error = pair_common.paired_gain(reference[f"{target}|그 지역만"], predictions)
        is_target = candidate in targets
        single_rows.append({"target": target, "candidate": candidate,
                            "level": "강남·춘천" if is_target else info.loc[candidate, "level"],
                            "city": "" if is_target else info.loc[candidate, "city"],
                            "years": "2025" if is_target else info.loc[candidate, "years"],
                            "log_MAE": pair_common.log_mae(predictions), "gain_vs_alone": gain, "gain_se": standard_error})
    single_table = pd.DataFrame(single_rows).sort_values(["target", "log_MAE"], key=lambda column: column.map({region: position for position, region in enumerate(targets)}) if column.name == "target" else column)
    single_table.insert(2, "rank", single_table.groupby("target").cumcount() + 1)
    single_table.to_csv(out / "후보_하나씩.csv", index=False, encoding="utf-8-sig")
    for target in targets:
        top = single_table[single_table["target"].eq(target)].head(10)
        pair_common.log(f"{target}: 하나씩 붙였을 때 좋은 후보 10개\n" + top.round(4).to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 3) 가장 좋은 후보에서 시작해 하나씩 더한다
    # ------------------------------------------------------------------------------------------------------
    step_rows = []
    chosen = {}
    chosen_predictions = {}
    for target in targets:
        ranked = list(single_table.loc[single_table["target"].eq(target), "candidate"].head(search["top_singles"]))
        partners = []
        current = reference[f"{target}|그 지역만"]
        for step in range(1, search["max_partners"] + 1):
            assert search["no_overlap"]
            remaining = [candidate for candidate in ranked if candidate not in partners
                         and not any(pair_common.units_overlap(candidate, partner, level_of, city_of) for partner in partners)]
            if not remaining:
                break
            if step == 1:
                trials = {candidate: singles[f"{target}|{candidate}"] for candidate in remaining}
            else:
                tasks = [(candidate, [target], rows_for(target, partners + [candidate])) for candidate in remaining]
                trials = evaluate_many(tasks, spec, split, cfg)
            best = min(trials, key=lambda candidate: pair_common.log_mae(trials[candidate]))
            gain, standard_error = pair_common.paired_gain(current, trials[best])
            accepted = gain > search["min_gain_in_se"] * standard_error
            step_rows.append({"target": target, "step": step, "added": best, "partners_before": " + ".join(partners) or "(없음)",
                              "log_MAE_before": pair_common.log_mae(current), "log_MAE_after": pair_common.log_mae(trials[best]),
                              "gain": gain, "gain_se": standard_error, "accepted": accepted})
            pair_common.log(f"{target} {step}단계: + {best} → log-MAE {pair_common.log_mae(trials[best]):.4f} "
                            f"(줄어든 값 {gain:.4f}, 표준오차 {standard_error:.4f}) {'더함' if accepted else '멈춤'}", STARTED)
            if not accepted:
                break
            partners.append(best)
            current = trials[best]
        chosen[target] = partners
        chosen_predictions[target] = current
    step_table = pd.DataFrame(step_rows)
    step_table.to_csv(out / "조합_단계.csv", index=False, encoding="utf-8-sig")
    chosen_table = pd.DataFrame([{"target": target, "order": order, "partner": partner,
                                  "level": "강남·춘천" if partner in targets else info.loc[partner, "level"],
                                  "years": "2025" if partner in targets else info.loc[partner, "years"]}
                                 for target, partners in chosen.items() for order, partner in enumerate(partners, start=1)])
    chosen_table.to_csv(out / "고른_짝_지역.csv", index=False, encoding="utf-8-sig")
    pair_common.log("고른 짝 지역: " + " | ".join(f"{target}: {', '.join(partners) or '없음'}" for target, partners in chosen.items()), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 4) 구조: 지역마다 따로 만든 모델 대 모두 합친 한 모델
    # ------------------------------------------------------------------------------------------------------
    union = []
    for target in targets:
        union += [partner for partner in chosen[target] if partner not in union and partner not in targets]
    joint_parts = [rows_of_target[region] for region in targets] + [rows_of_candidate[partner] for partner in union]
    joint_rows = pair_common.stack_rows(joint_parts)
    _, joint_predictions = evaluate("합친 한 모델", targets, joint_rows, spec, split, cfg)
    structure_rows = []
    for target in targets:
        joint_of_target = joint_predictions[joint_predictions["region"].eq(target)]
        gain, standard_error = pair_common.paired_gain(chosen_predictions[target], joint_of_target)
        structure_rows.append({"target": target, "log_MAE_separate": pair_common.log_mae(chosen_predictions[target]),
                               "log_MAE_joint": pair_common.log_mae(joint_of_target), "joint_gain": gain, "gain_se": standard_error})
    structure_table = pd.DataFrame(structure_rows)
    structure_table.to_csv(out / "구조_비교.csv", index=False, encoding="utf-8-sig")
    pair_common.log("구조 비교 (joint_gain이 양수면 합친 모델이 나음)\n" + structure_table.round(4).to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 5) 확인: 검증 날짜의 겹을 다시 나눠도 같은가
    # ------------------------------------------------------------------------------------------------------
    recheck_rows = []
    for fold_seed in search["recheck_fold_seeds"]:
        refolded = pair_common.refold_validation(split, rules["split"]["n_folds"], fold_seed)
        tasks = []
        for target in targets:
            other = [region for region in targets if region != target]
            tasks.append((f"{target}|그 지역만", [target], rows_for(target, [])))
            tasks.append((f"{target}|강남·춘천 함께 (지금 방식)", [target], rows_for(target, other)))
            tasks.append((f"{target}|그 지역 + {MAIN_CITIES_LABEL} (2023~2025)", [target], rows_for(target, main_cities)))
            tasks.append((f"{target}|고른 짝 지역", [target], rows_for(target, chosen[target])))
        rechecked = evaluate_many(tasks, spec, refolded, cfg)
        for label, predictions in rechecked.items():
            target, name = label.split("|")
            recheck_rows.append({"fold_seed": fold_seed, "target": target, "training": name, "log_MAE": pair_common.log_mae(predictions)})
    recheck_table = pd.DataFrame(recheck_rows).pivot_table(index=["target", "training"], columns="fold_seed", values="log_MAE", sort=False)
    recheck_table.columns = [f"fold_seed_{fold_seed}" for fold_seed in recheck_table.columns]
    recheck_table = recheck_table.reset_index()
    recheck_table.to_csv(out / "겹_다시_나누기.csv", index=False, encoding="utf-8-sig")
    pair_common.log("겹을 다시 나눴을 때의 log-MAE\n" + recheck_table.round(4).to_string(index=False), STARTED)

    # 겹 밖 예측을 남긴다: 기준과 고른 조합 (업종별 오차를 볼 때 쓴다)
    kept = [predictions.assign(target=label.split("|")[0], training=label.split("|")[1]) for label, predictions in reference.items()]
    kept += [predictions.assign(target=target, training="고른 짝 지역") for target, predictions in chosen_predictions.items()]
    kept += [joint_predictions[joint_predictions["region"].eq(target)].assign(target=target, training="합친 한 모델") for target in targets]
    pd.concat(kept, ignore_index=True).to_parquet(out / "겹밖_예측.parquet", index=False)
    pair_common.log(f"저장: {common.rel(out)}", STARTED)


if __name__ == "__main__":
    main()
