"""모델 튜닝: 고른 짝 지역과 함께 학습하는 모델 다섯 개의 하이퍼파라미터를 Optuna로 찾는다.

    conda activate 26bigcontest
    python code/pair_region/tune_models.py                 # 전부 (settings.md pair_region.tuning.n_trials번씩)
    python code/pair_region/tune_models.py --trials 2      # 시간 재기

- 강남 모델과 춘천 모델을 따로 튜닝한다 (학습 행 = 그 지역 + 고른 짝 지역. search_pairs.py의 고른_짝_지역.csv).
- 목표는 그 지역의 검증 log-MAE다 (검증 겹 5개의 겹 밖 예측을 모아 잰 값). 시험 날짜는 쓰지 않는다.
- 찾는 값과 범위, 고정한 나무 수는 settings.md pair_region.tuning에 있다. 값마다 하는 일은 docs/pair_region/하이퍼파라미터_역할.md.
- XGBoost와 LightGBM은 팀 모델링의 고정 설정을 첫 시도로 넣는다. 그래서 튜닝 결과가 검증에서 고정 설정보다 나빠지지 않는다.
- 결과 (dataset/results/pair_region/튜닝/)
  - 시도_기록.csv        시도마다 찾은 값과 검증 log-MAE
  - 최적_파라미터.json   지역 × 모델마다 가장 좋았던 값
  - 파라미터_중요도.csv  값마다 검증 오차를 얼마나 좌우했는지 (Optuna의 fANOVA)
  - 검증_성능.csv        기준·다중선형회귀·고정 설정·튜닝한 모델의 검증 log-MAE와 WAPE
  - 겹밖_예측.parquet    위 모델들의 겹 밖 예측
"""
import argparse
import json
import time

import optuna
import pandas as pd

import pair_common
from pair_common import common

STARTED = time.time()
FIXED_LABEL = {"lightgbm": "LightGBM (고정 설정)", "xgboost": "XGBoost (고정 설정)"}


def suggest(trial: optuna.Trial, space: dict) -> dict:
    """탐색 범위(settings.md pair_region.tuning.space의 모델 하나)에서 값을 하나씩 고른다."""
    params = {}
    for name, rule in space.items():
        if "choices" in rule:
            params[name] = trial.suggest_categorical(name, rule["choices"])
        elif rule.get("int"):
            params[name] = trial.suggest_int(name, rule["low"], rule["high"], log=rule.get("log", False))
        else:
            params[name] = trial.suggest_float(name, rule["low"], rule["high"], log=rule.get("log", False))
    return params


# 팀 모델링의 고정 설정에 적혀 있지 않아 패키지 기본값으로 돌던 값 (첫 시도를 고정 설정과 같게 만들 때 쓴다)
#   LightGBM의 lambda_l2 기본값은 0인데 로그 눈금 범위에 0을 넣을 수 없어 범위의 낮은 쪽 끝을 쓴다
PACKAGE_DEFAULTS = {"xgboost": {"lambda": 1.0}, "lightgbm": {}}


def fixed_start(model_name: str, cfg: dict, space: dict) -> dict | None:
    """팀 모델링의 고정 설정을 탐색 범위의 이름으로 옮긴 것 (첫 시도로 넣는다)."""
    if model_name not in FIXED_LABEL:
        return None
    fixed = PACKAGE_DEFAULTS[model_name] | dict(common.get(cfg, f"modeling.{model_name}.params"))
    return {name: fixed.get(name, rule.get("low")) for name, rule in space.items()}


def partner_rows(cfg: dict, target: str, target_rows: pd.DataFrame, chosen: pd.DataFrame) -> pd.DataFrame:
    """그 지역과 고른 짝 지역의 행."""
    partners = list(chosen.loc[chosen["target"].eq(target), "partner"])
    parts = [target_rows[target_rows["region"].eq(target)]]
    targets_as_partner = [partner for partner in partners if partner in set(target_rows["region"])]
    parts += [target_rows[target_rows["region"].eq(partner)] for partner in targets_as_partner]
    candidates = [partner for partner in partners if partner not in targets_as_partner]
    if candidates:
        parts.append(pair_common.load_candidate_rows(cfg, candidates))
    return pair_common.stack_rows(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=None, help="시도 횟수 (기본: settings.md pair_region.tuning.n_trials)")
    parser.add_argument("--models", nargs="*", default=None, help="일부 모델만 (기본: 전부)")
    parser.add_argument("--suffix", default="", help="결과 폴더 이름 뒤에 붙일 말 (시간 재기용 결과를 따로 둘 때)")
    arguments = parser.parse_args()

    cfg = common.load()
    rules = pair_common.rules(cfg)
    tuning = rules["tuning"]
    n_trials = arguments.trials or tuning["n_trials"]
    model_names = arguments.models or list(pair_common.TUNED_MODELS)
    out = pair_common.out_dir("튜닝" + arguments.suffix)
    split = pair_common.load_split()
    n_folds = rules["split"]["n_folds"]
    n_threads = tuning["n_threads"]
    target_rows = pair_common.load_target_rows(cfg)
    chosen = pd.read_csv(pair_common.out_dir("짝_지역") / "고른_짝_지역.csv", encoding="utf-8-sig")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    trial_rows, importance_rows, score_rows, kept_predictions = [], [], [], []
    best = {}

    def keep(target: str, model_label: str, kind: str, predictions: pd.DataFrame):
        """검증 성능 한 줄과 겹 밖 예측을 모은다."""
        scores = pair_common.score_table(predictions, ["region"]).iloc[0]
        score_rows.append({"target": target, "model": model_label, "kind": kind, "n": int(scores["n"]),
                           "log_MAE": scores["log_MAE"], "WAPE": scores["WAPE"], "bias": scores["bias"]})
        kept_predictions.append(predictions.assign(target=target, model=model_label, kind=kind))

    for target in rules["targets"]:
        rows = partner_rows(cfg, target, target_rows, chosen)
        partners = list(chosen.loc[chosen["target"].eq(target), "partner"])
        pair_common.log(f"{target}: 짝 지역 {partners}, 학습 행 {len(rows):,}", STARTED)

        def validate(spec: dict) -> pd.DataFrame:
            return pair_common.validate(spec, rows, split, [target], cfg, n_threads, parallel_folds=n_folds)

        # 튜닝하지 않는 모델: 기준, 칸별 다중선형회귀, 팀 모델링의 고정 설정 트리
        for name, label in pair_common.REFERENCE_MODELS.items():
            keep(target, label, "튜닝 없음", validate({"model": name}))
        keep(target, FIXED_LABEL["xgboost"], "튜닝 없음", validate(pair_common.fixed_xgboost_spec(cfg)))
        keep(target, FIXED_LABEL["lightgbm"], "튜닝 없음", validate(pair_common.fixed_lightgbm_spec(cfg)))

        for model_name in model_names:
            space = tuning["space"][model_name]
            n_trees = tuning["n_trees"][model_name]
            fixed_params = dict(tuning["fixed"].get(model_name, {}))      # 찾지 않고 고정한 값
            model_started = time.time()

            def objective(trial: optuna.Trial) -> float:
                spec = {"model": model_name, "n_trees": n_trees, "params": fixed_params | suggest(trial, space)}
                return pair_common.log_mae(validate(spec))

            study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=tuning["seed"]))
            start = fixed_start(model_name, cfg, space)
            if start is not None:
                study.enqueue_trial(start)
            study.optimize(objective, n_trials=n_trials)

            for trial in study.trials:
                trial_rows.append({"target": target, "model": model_name, "trial": trial.number, "log_MAE": trial.value,
                                   "seconds": trial.duration.total_seconds(), "is_fixed_start": start is not None and trial.number == 0}
                                  | trial.params)
            if n_trials >= 10:
                for name, share in optuna.importance.get_param_importances(study).items():
                    importance_rows.append({"target": target, "model": model_name, "parameter": name, "importance": share,
                                            "best_value": study.best_params[name]})
            best_spec = {"model": model_name, "n_trees": n_trees, "params": fixed_params | dict(study.best_params)}
            best[f"{target}|{model_name}"] = best_spec | {"validation_log_MAE": study.best_value, "best_trial": study.best_trial.number}
            keep(target, pair_common.TUNED_MODELS[model_name], "튜닝", validate(best_spec))
            pair_common.log(f"{target} {pair_common.TUNED_MODELS[model_name]}: {n_trials}번, 가장 좋은 검증 log-MAE {study.best_value:.4f} "
                            f"({study.best_trial.number}번째 시도), {time.time() - model_started:.0f}초 | {study.best_params}", STARTED)

            # 모델 하나가 끝날 때마다 저장한다 (중간에 멈춰도 남게)
            pd.DataFrame(trial_rows).to_csv(out / "시도_기록.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(importance_rows).to_csv(out / "파라미터_중요도.csv", index=False, encoding="utf-8-sig")
            (out / "최적_파라미터.json").write_text(json.dumps(best, ensure_ascii=False, indent=1), encoding="utf-8")

    score_table = pd.DataFrame(score_rows)
    score_table.to_csv(out / "검증_성능.csv", index=False, encoding="utf-8-sig")
    pd.concat(kept_predictions, ignore_index=True).to_parquet(out / "겹밖_예측.parquet", index=False)
    pair_common.log("검증 성능\n" + score_table.round(4).to_string(index=False), STARTED)
    pair_common.log(f"저장: {common.rel(out)}", STARTED)


if __name__ == "__main__":
    main()
