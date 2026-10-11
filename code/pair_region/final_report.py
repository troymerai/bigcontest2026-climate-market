"""마지막 평가: 떼어 둔 시험 날짜(36일)로 한 번만 잰다.

    conda activate 26bigcontest
    python code/pair_region/final_report.py

- 시험 날짜는 짝 지역을 고르거나 튜닝하는 데 쓰지 않았다. 여기서 처음 예측한다.
  학습 = 시험 날짜를 뺀 모든 행 (강남·춘천의 검증 날짜 148일과 짝 지역의 행. 짝 지역도 시험 날짜의 행은 뺀다).
- 만드는 표 (dataset/results/pair_region/최종/)
  1) 학습자료_비교.csv   고정 설정 LightGBM으로 학습 자료만 바꿨을 때: 그 지역만, 강남·춘천 함께(지금 방식), 경기 8개 시 전체, 고른 짝 지역
  2) 모델_비교.csv       고른 짝 지역으로 학습한 모델들 (기준, 다중선형회귀, 고정 설정 트리 2개, 튜닝한 모델 5개) × 업종 집합 3개
  3) 고른_모델.csv       지역마다 검증 log-MAE가 가장 낮은 모델 (업종 17개 기준). 시험 값으로 고르지 않는다
  4) 전후_비교.csv       지금 방식(강남·춘천만 함께 학습, 고정 설정 XGBoost) 대 새 방식(짝 지역 + 고른 모델) × 업종 집합 3개
  5) 업종별_시험_오차.csv 업종마다 지금 방식과 새 방식의 시험 log-MAE (업종 17개)
  6) 스케일링_비교.csv   z-점수와 MinMax로 스케일링했을 때의 검증 log-MAE
  7) 씨앗_흔들림.csv     고정 설정 LightGBM의 난수 씨앗만 바꿨을 때 검증·시험 log-MAE가 얼마나 달라지는지 (학습 자료 세 가지)
  8) 시험_예측.parquet   위 표를 만든 시험 날짜 예측
  9) HGAM_전달/          HGAM을 R로 돌릴 때 쓰는 자료 (지역마다 학습 행과 날짜 역할)
- 업종 집합(settings.md pair_region.industry_sets)마다 그 업종만으로 다시 학습한다. 견주기 쉽게,
  업종 17개로 학습한 모델을 그 업종 집합의 업종에서만 잰 값(test_log_MAE_trained_on_17)도 함께 적는다.
- 모든 결과는 탐색적이다.
"""
import json
import time

import numpy as np
import pandas as pd

import pair_common
import tune_models
from pair_common import common

STARTED = time.time()
POOLED = "강남·춘천"                      # 두 지역의 행을 합쳐 잰 값
TRAINING_NOW = "강남·춘천 함께 (지금 방식)"
TRAINING_PAIRS = "고른 짝 지역"
MODEL_NOW = "XGBoost (고정 설정)"          # 랩미팅 때 강남·춘천에서 log-MAE가 가장 낮았던 모델 (09 노트북)
FULL_SET = "17개"


def with_pooled(predictions: pd.DataFrame) -> pd.DataFrame:
    """지역마다의 지표에 두 지역을 합친 지표 한 줄을 더한다. 반환: region, n, log_MAE, WAPE, bias."""
    by_region = pair_common.score_table(predictions, ["region"])
    pooled = pair_common.score_table(predictions.assign(region=POOLED), ["region"])
    return pd.concat([by_region, pooled], ignore_index=True)


class Evaluator:
    """학습 행 묶음 하나로 검증과 시험을 돌린다."""

    def __init__(self, cfg: dict, split: pd.DataFrame, n_threads: int, n_folds: int):
        self.cfg, self.split, self.n_threads, self.n_folds = cfg, split, n_threads, n_folds

    def validation(self, spec: dict, rows: pd.DataFrame, targets: list[str], scaling: str = "zscore", seed: int | None = None) -> pd.DataFrame:
        return pair_common.validate(spec, rows, self.split, targets, self.cfg, self.n_threads, parallel_folds=self.n_folds,
                                    scaling=scaling, seed=seed)

    def test(self, spec: dict, rows: pd.DataFrame, targets: list[str], seed: int | None = None) -> pd.DataFrame:
        return pair_common.test_predict(spec, rows, self.split, targets, self.cfg, self.n_threads, seed=seed)


def main():
    cfg = common.load()
    rules = pair_common.rules(cfg)
    targets = rules["targets"]
    out = pair_common.out_dir("최종")
    split = pair_common.load_split()
    evaluator = Evaluator(cfg, split, rules["tuning"]["n_threads"], rules["split"]["n_folds"])
    search_evaluator = Evaluator(cfg, split, pair_common.SEARCH_THREADS, rules["split"]["n_folds"])    # 짝 지역을 고를 때와 같은 스레드 수
    target_rows = pair_common.load_target_rows(cfg)
    chosen = pd.read_csv(pair_common.out_dir("짝_지역") / "고른_짝_지역.csv", encoding="utf-8-sig")
    best = json.loads((pair_common.out_dir("튜닝") / "최적_파라미터.json").read_text(encoding="utf-8"))
    main_cities = common.get(cfg, "gyeonggi.cities.main")
    fixed_lightgbm = pair_common.fixed_lightgbm_spec(cfg)
    fixed_xgboost = pair_common.fixed_xgboost_spec(cfg)
    kept_test = []

    def rows_alone(target: str) -> pd.DataFrame:
        return pair_common.stack_rows([target_rows[target_rows["region"].eq(target)]])

    rows_together = pair_common.stack_rows([target_rows])                       # 강남·춘천 함께
    rows_with_pairs = {target: tune_models.partner_rows(cfg, target, target_rows, chosen) for target in targets}

    # ------------------------------------------------------------------------------------------------------
    # 1) 학습 자료만 바꿨을 때 (고정 설정 LightGBM, 업종 17개)
    # ------------------------------------------------------------------------------------------------------
    main_city_rows = pair_common.load_candidate_rows(cfg, main_cities)
    data_rows = []
    variants_of = {}
    for target in targets:
        variants = {
            "그 지역만": rows_alone(target),
            TRAINING_NOW: rows_together,
            "그 지역 + 경기 8개 시 (2023~2025)": pair_common.stack_rows([target_rows[target_rows["region"].eq(target)], main_city_rows]),
            TRAINING_PAIRS: rows_with_pairs[target],
        }
        variants_of[target] = variants
        for name, rows in variants.items():
            validation = search_evaluator.validation(fixed_lightgbm, rows, [target])
            test = search_evaluator.test(fixed_lightgbm, rows, [target])
            data_rows.append({"target": target, "training": name, "n_train_rows": len(rows),
                              "validation_log_MAE": pair_common.log_mae(validation), "test_log_MAE": pair_common.log_mae(test),
                              "test_WAPE": pair_common.score_table(test, ["region"])["WAPE"].iloc[0]})
            kept_test.append(test.assign(table="학습자료_비교", industry_set=FULL_SET, target=target, training=name, model="LightGBM (고정 설정)"))
    data_table = pd.DataFrame(data_rows)
    pooled = data_table.groupby("training", sort=False)[["validation_log_MAE", "test_log_MAE"]].mean().reset_index().assign(target=POOLED)
    data_table = pd.concat([data_table, pooled], ignore_index=True)
    data_table.to_csv(out / "학습자료_비교.csv", index=False, encoding="utf-8-sig")
    pair_common.log("1) 학습 자료만 바꿨을 때 (고정 설정 LightGBM)\n" + data_table.round(4).to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 2) 고른 짝 지역으로 학습한 모델들 × 업종 집합
    # ------------------------------------------------------------------------------------------------------
    specs = {label: {"model": name} for name, label in pair_common.REFERENCE_MODELS.items()}
    specs[tune_models.FIXED_LABEL["xgboost"]] = fixed_xgboost
    specs[tune_models.FIXED_LABEL["lightgbm"]] = fixed_lightgbm
    tuned_labels = list(pair_common.TUNED_MODELS.values())

    def spec_of(target: str, label: str) -> dict:
        """지역과 모델 이름으로 모델 명세를 찾는다. 튜닝한 모델은 그 지역의 최적 값을 쓴다."""
        if label in specs:
            return specs[label]
        name = next(name for name, tuned_label in pair_common.TUNED_MODELS.items() if tuned_label == label)
        found = best[f"{target}|{name}"]
        return {"model": found["model"], "n_trees": found["n_trees"], "params": found["params"]}

    model_rows = []
    test_of = {}                                                                # (업종 집합, 지역, 모델) → 시험 예측
    validation_of = {}
    for set_name in rules["industry_sets"]:
        industries = pair_common.industries_of_set(cfg, set_name)
        for target in targets:
            rows = rows_with_pairs[target]
            rows = rows[rows["industry"].isin(industries)]
            for label in list(specs) + tuned_labels:
                spec = spec_of(target, label)
                validation = evaluator.validation(spec, rows, [target])
                test = evaluator.test(spec, rows, [target])
                validation_of[(set_name, target, label)] = validation
                test_of[(set_name, target, label)] = test
                full_test = test_of[(FULL_SET, target, label)]
                trained_on_full = full_test[full_test["industry"].isin(industries)]
                model_rows.append({"industry_set": set_name, "target": target, "model": label,
                                   "kind": "튜닝" if label in tuned_labels else "튜닝 없음",
                                   "validation_log_MAE": pair_common.log_mae(validation), "test_log_MAE": pair_common.log_mae(test),
                                   "test_WAPE": pair_common.score_table(test, ["region"])["WAPE"].iloc[0], "n_test": len(test),
                                   "test_log_MAE_trained_on_17": pair_common.log_mae(trained_on_full)})
                kept_test.append(test.assign(table="모델_비교", industry_set=set_name, target=target, training=TRAINING_PAIRS, model=label))
            pair_common.log(f"2) {set_name} {target} 끝", STARTED)
    model_table = pd.DataFrame(model_rows)
    numeric = ["validation_log_MAE", "test_log_MAE", "test_log_MAE_trained_on_17"]
    pooled = model_table.groupby(["industry_set", "model", "kind"], sort=False)[numeric].mean().reset_index().assign(target=POOLED)
    model_table = pd.concat([model_table, pooled], ignore_index=True)
    model_table.to_csv(out / "모델_비교.csv", index=False, encoding="utf-8-sig")

    # 튜닝 때의 검증 값과 같은지 확인 (같은 설정을 다시 돌린 것이라 같아야 한다)
    tuning_scores = pd.read_csv(pair_common.out_dir("튜닝") / "검증_성능.csv", encoding="utf-8-sig")
    compared = model_table[model_table["industry_set"].eq(FULL_SET)].merge(tuning_scores, on=["target", "model"])
    largest_gap = float((compared["validation_log_MAE"] - compared["log_MAE"]).abs().max())
    pair_common.log(f"튜닝 때의 검증 log-MAE와 가장 큰 차이: {largest_gap:.2e}", STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 3) 지역마다 고른 모델: 업종 17개의 검증 log-MAE가 가장 낮은 모델 (시험 값은 보지 않는다)
    # ------------------------------------------------------------------------------------------------------
    full_rows = model_table[model_table["industry_set"].eq(FULL_SET) & model_table["target"].isin(targets)]
    picked = full_rows.loc[full_rows.groupby("target")["validation_log_MAE"].idxmin(), ["target", "model", "kind", "validation_log_MAE", "test_log_MAE"]]
    picked = picked.set_index("target").reindex(targets).reset_index()
    picked["partners"] = picked["target"].map(lambda target: " + ".join(chosen.loc[chosen["target"].eq(target), "partner"]))
    picked["params"] = [json.dumps(spec_of(row.target, row.model).get("params", {}), ensure_ascii=False) for row in picked.itertuples()]
    picked.to_csv(out / "고른_모델.csv", index=False, encoding="utf-8-sig")
    picked_model = picked.set_index("target")["model"].to_dict()
    pair_common.log("3) 고른 모델\n" + picked.drop(columns="params").round(4).to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 4) 지금 방식 대 새 방식 × 업종 집합
    # ------------------------------------------------------------------------------------------------------
    compare_rows = []
    industry_parts = []
    for set_name in rules["industry_sets"]:
        industries = pair_common.industries_of_set(cfg, set_name)
        rows_now = rows_together[rows_together["industry"].isin(industries)]
        now_validation = evaluator.validation(fixed_xgboost, rows_now, targets)
        now_test = evaluator.test(fixed_xgboost, rows_now, targets)
        new_validation = pd.concat([validation_of[(set_name, target, picked_model[target])] for target in targets], ignore_index=True)
        new_test = pd.concat([test_of[(set_name, target, picked_model[target])] for target in targets], ignore_index=True)
        kept_test.append(now_test.assign(table="전후_비교", industry_set=set_name, target=now_test["region"], training=TRAINING_NOW, model=MODEL_NOW))
        scores = {("지금 방식", "validation"): with_pooled(now_validation), ("지금 방식", "test"): with_pooled(now_test),
                  ("새 방식", "validation"): with_pooled(new_validation), ("새 방식", "test"): with_pooled(new_test)}
        for region in targets + [POOLED]:
            row = {"industry_set": set_name, "n_industries": len(industries), "target": region}
            for (method, part), table in scores.items():
                found = table.set_index("region").loc[region]
                row[f"{method} {part} log_MAE"] = found["log_MAE"]
                if part == "test":
                    row[f"{method} test WAPE"] = found["WAPE"]
            # 시험 날짜에서 줄어든 log-MAE와 그 표준오차 (날짜 단위)
            now_part = now_test if region == POOLED else now_test[now_test["region"].eq(region)]
            new_part = new_test if region == POOLED else new_test[new_test["region"].eq(region)]
            gain, standard_error = pair_common.paired_gain(now_part, new_part)
            row["test gain"], row["test gain se"] = gain, standard_error
            compare_rows.append(row)
        if set_name == FULL_SET:
            for method, test in (("지금 방식", now_test), ("새 방식", new_test)):
                by_industry = pair_common.score_table(test, ["region", "industry"]).assign(method=method)
                industry_parts.append(by_industry)
    compare_table = pd.DataFrame(compare_rows)
    compare_table.to_csv(out / "전후_비교.csv", index=False, encoding="utf-8-sig")
    pair_common.log("4) 지금 방식(강남·춘천만, 고정 설정 XGBoost) 대 새 방식(짝 지역 + 고른 모델)\n" + compare_table.round(4).to_string(index=False), STARTED)

    by_industry = pd.concat(industry_parts, ignore_index=True)
    industry_table = by_industry.pivot_table(index=["region", "industry"], columns="method", values="log_MAE", sort=False).reset_index()
    industry_table = industry_table.rename(columns={"지금 방식": "log_MAE_now", "새 방식": "log_MAE_new"})
    industry_table["gain"] = industry_table["log_MAE_now"] - industry_table["log_MAE_new"]
    industry_table.to_csv(out / "업종별_시험_오차.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------------------------------------------
    # 5) 스케일링: z-점수 대 MinMax (검증, 업종 17개, 고른 짝 지역)
    # ------------------------------------------------------------------------------------------------------
    scaling_rows = []
    for target in targets:
        rows = rows_with_pairs[target]
        for label in list(pair_common.REFERENCE_MODELS.values())[1:] + tuned_labels:      # 기준 모델은 연속형 입력을 쓰지 않는다
            zscore = validation_of[(FULL_SET, target, label)]
            minmax = evaluator.validation(spec_of(target, label), rows, [target], scaling="minmax")
            merged = zscore.merge(minmax, on=["date", "region", "industry"], suffixes=("_zscore", "_minmax"))
            scaling_rows.append({"target": target, "model": label, "log_MAE_zscore": pair_common.log_mae(zscore),
                                 "log_MAE_minmax": pair_common.log_mae(minmax),
                                 "largest_prediction_gap": float((merged["prediction_zscore"] - merged["prediction_minmax"]).abs().max())})
    scaling_table = pd.DataFrame(scaling_rows)
    scaling_table.to_csv(out / "스케일링_비교.csv", index=False, encoding="utf-8-sig")
    pair_common.log("5) 스케일링 비교 (검증)\n" + scaling_table.round(5).to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 6) 난수 씨앗만 바꿨을 때의 흔들림 (고정 설정 LightGBM). 학습 자료 사이의 차이가 이 흔들림보다 큰지 보려는 것이다
    # ------------------------------------------------------------------------------------------------------
    noise_rows = []
    for target in targets:
        for name, rows in variants_of[target].items():
            if name == "그 지역만":
                continue
            for seed in rules["search"]["noise_seeds"]:
                validation = search_evaluator.validation(fixed_lightgbm, rows, [target], seed=seed)
                test = search_evaluator.test(fixed_lightgbm, rows, [target], seed=seed)
                noise_rows.append({"target": target, "training": name, "seed": seed,
                                   "validation_log_MAE": pair_common.log_mae(validation), "test_log_MAE": pair_common.log_mae(test)})
    noise_table = pd.DataFrame(noise_rows)
    noise_table.to_csv(out / "씨앗_흔들림.csv", index=False, encoding="utf-8-sig")
    noise_summary = noise_table.groupby(["target", "training"], sort=False)[["validation_log_MAE", "test_log_MAE"]].agg(["mean", "min", "max"])
    pair_common.log("6) 난수 씨앗만 바꿨을 때 (고정 설정 LightGBM)\n" + noise_summary.round(4).to_string(), STARTED)

    pd.concat(kept_test, ignore_index=True).to_parquet(out / "시험_예측.parquet", index=False)

    # ------------------------------------------------------------------------------------------------------
    # 7) HGAM을 R로 돌릴 때 쓰는 자료: 지역마다 학습 행과 날짜 역할
    #    role: 시험 날짜의 행은 "시험", 나머지는 "학습".  fold: 검증 겹 번호(1~5). 0은 시험 날짜, 빈칸은 강남·춘천 기간 밖의 날짜(늘 학습)
    # ------------------------------------------------------------------------------------------------------
    handoff = pair_common.out_dir("최종", "HGAM_전달")
    date_role = split.set_index("date")
    for target in targets:
        rows = rows_with_pairs[target].copy()
        rows["role"] = np.where(rows["date"].map(date_role["role"]).eq(pair_common.ROLE_TEST), "시험", "학습")
        rows["fold"] = rows["date"].map(date_role["fold"]).astype("Int64")
        rows["is_target"] = rows["region"].eq(target).astype(int)
        rows["date"] = rows["date"].dt.strftime("%Y-%m-%d")
        columns = ["date", "region", "is_target", "industry", "amount", "year", "month", "dow", "is_holiday", "is_chuseok_break",
                   "is_month_end", "trend", "tmax_day", "rain_sum_day", "role", "fold"]
        rows[columns].to_csv(handoff / f"{target}_모델_자료.csv", index=False, encoding="utf-8-sig")
    pair_common.log(f"저장: {common.rel(out)}", STARTED)


if __name__ == "__main__":
    main()
