"""짝 지역 재학습 스크립트들이 같이 쓰는 것: 설정, 자료 읽기, 날짜 나누기, 모델, 검증.

강남·춘천의 예측 오차(log-MAE)를 낮추려고, 강남·춘천과 닮은 경기 지역(짝 지역)을 골라 함께 학습한다.
- 정의값은 모두 settings.md의 pair_region 절에서 읽는다. 입력·출력·z-점수 스케일링·지표는 팀 모델링(code/modeling.py)의 것을 그대로 쓴다.
- 결과는 dataset/results/pair_region/ 아래에 쓴다 (카드 값이 들어 있어 git에 올리지 않는다).
- 날짜를 나누는 규칙: 같은 날짜의 모든 지역·업종은 같은 쪽에 둔다. 강남·춘천의 시험 날짜와 검증 날짜에 해당하는
  짝 지역의 행도 학습에서 뺀다 (추세와 연도로 날짜를 알아볼 수 있어, 남겨 두면 그날의 사정이 학습에 새어 들어간다).

스크립트 순서
    python code/pair_region/build_candidates.py   # 후보 지역 표
    python code/pair_region/split_dates.py        # 강남·춘천 날짜 나누기
    python code/pair_region/search_pairs.py       # 짝 지역 고르기
    python code/pair_region/tune_models.py        # 모델 튜닝
    python code/pair_region/final_report.py       # 시험 날짜로 마지막 평가
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analysis  # noqa: E402,F401  (다른 스크립트가 pair_common.analysis로 쓴다)
import common  # noqa: E402
import modeling  # noqa: E402

TEAM_TABLE_DIR = ROOT / "code" / "team_tables"
TARGET_DATA = "강남·춘천"                 # 팀 공유 표에서 강남·춘천 행의 자료 이름
ROLE_TEST, ROLE_VALIDATION = "시험", "검증"
SPLIT_FILE = "날짜_분할.csv"
# 짝 지역을 고를 때 모델 하나가 쓰는 스레드 수 (팀 모델링의 n_threads와 같다). 스레드 수는 결과를 바꾸지 않는다
# (같은 행 순서에서 2개와 3개가 같은 값을 냈다). 결과를 바꾸는 것은 행 순서와 난수 씨앗이다: LightGBM은 나무마다 행을
# 무작위로 뽑는데, 같은 행이라도 붙인 순서가 다르면 뽑히는 행이 달라져 검증 log-MAE가 0.002쯤 달라진다
SEARCH_THREADS = 2
CANDIDATE_FILE = "후보_지역_업종_날.parquet"

# 튜닝하는 모델 (코드 이름 → 화면에 보이는 이름)
TUNED_MODELS = {
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
}
REFERENCE_MODELS = {"baseline": "기준 (칸 × 요일 평균)", "linear": "다중선형회귀 (칸별)"}
MODEL_LABELS = REFERENCE_MODELS | TUNED_MODELS


def log(message: str, started: float | None = None):
    """진행 상황 한 줄. started를 주면 그때부터 걸린 초를 앞에 붙인다."""
    prefix = f"[{time.time() - started:6.0f}초] " if started is not None else ""
    print(prefix + message, flush=True)


# ==============================================================================================================
# 1. 설정과 폴더
# ==============================================================================================================
def rules(cfg: dict) -> dict:
    """짝 지역 재학습의 규칙 (settings.md pair_region)."""
    return common.get(cfg, "pair_region")


def out_dir(*parts: str) -> Path:
    """결과 폴더 (dataset/results/pair_region/…). 없으면 만든다."""
    folder = common.paths()["results_dir"].joinpath("pair_region", *parts)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def common_industries() -> tuple[list, pd.Series]:
    """(공통 업종의 소분류 코드 목록(팀이 정한 순서), 코드 → 공통 업종 이름)."""
    table = pd.read_csv(TEAM_TABLE_DIR / "common_industries.csv", dtype=str, encoding="utf-8")
    table = table.sort_values("order", key=lambda order: order.astype(int))
    return list(table["ksic_group"]), table.set_index("ksic_group")["common_name"]


def industries_of_set(cfg: dict, set_name: str) -> list[str]:
    """업종 집합(settings.md pair_region.industry_sets)에 든 공통 업종 이름."""
    excluded = rules(cfg)["industry_sets"][set_name]
    _, code_to_name = common_industries()
    unknown = set(excluded) - set(code_to_name)
    assert not unknown, f"공통 업종에 없는 이름: {unknown}"
    return [name for name in code_to_name if name not in excluded]


# ==============================================================================================================
# 2. 자료 읽기. 한 행 = 지역 × 공통 업종 × 날
# ==============================================================================================================
def add_model_columns(table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """모델이 쓰는 열을 더한다: 출력(log 매출), 추세, 연도, log 강수량, 칸. modeling.load_table이 팀 공유 표에 하는 것과 같다."""
    table = table.copy()
    table["date"] = pd.to_datetime(table["date"])
    table["amount"] = table["amount"].astype(float)
    table[modeling.TARGET] = np.log1p(table["amount"])
    origin = common.get(cfg, "modeling.trend_origin")
    origin_date = pd.to_datetime(dict(year=table["year"], month=origin["month"], day=origin["day"]))
    table["trend"] = (table["date"] - origin_date).dt.days.astype(float)
    table["year_number"] = table["year"].astype(float)
    table["rain_log"] = np.log1p(table["rain_sum_day"])
    table["cell"] = table["region"] + "_" + table["industry"]
    return table


def load_target_rows(cfg: dict) -> pd.DataFrame:
    """팀 공유 표에서 강남·춘천의 분석에 쓰는 칸 (모델 열 포함)."""
    table = modeling.load_table(cfg)
    return table[table["data"].eq(TARGET_DATA)].reset_index(drop=True)


def load_team_gyeonggi_rows(cfg: dict, years: list[int]) -> pd.DataFrame:
    """팀 공유 표에서 경기 8개 시의 분석에 쓰는 칸 가운데 years의 행 (2022년을 넣은 비교에 쓴다)."""
    table = modeling.load_table(cfg)
    return table[table["data"].ne(TARGET_DATA) & table["year"].isin(years)].reset_index(drop=True)


def candidate_path() -> Path:
    path = out_dir("후보_지역") / CANDIDATE_FILE
    if not path.exists():
        raise FileNotFoundError(f"{common.rel(path)} 가 없습니다. 먼저 돌리세요: python code/pair_region/build_candidates.py")
    return path


def load_candidate_rows(cfg: dict, regions: list[str] | None = None) -> pd.DataFrame:
    """후보 지역 표 (모델 열 포함). regions를 주면 그 지역만 읽는다."""
    filters = [("region", "in", list(regions))] if regions is not None else None
    table = pd.read_parquet(candidate_path(), filters=filters)
    return add_model_columns(table, cfg)


def candidate_list() -> pd.DataFrame:
    """후보 목록 가운데 후보로 남은 단위 (unit, level, city, …)."""
    table = pd.read_csv(out_dir("후보_지역") / "후보_목록.csv", encoding="utf-8-sig")
    return table[table["is_candidate"]].reset_index(drop=True)


def load_split() -> pd.DataFrame:
    """강남·춘천 날짜 나누기 표: date, month, role(시험 또는 검증), fold(검증 날짜의 겹 번호, 시험 날짜는 0)."""
    path = out_dir() / SPLIT_FILE
    if not path.exists():
        raise FileNotFoundError(f"{common.rel(path)} 가 없습니다. 먼저 돌리세요: python code/pair_region/split_dates.py")
    split = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["date"])
    return split


def refold_validation(split: pd.DataFrame, n_folds: int, seed: int) -> pd.DataFrame:
    """시험 날짜는 그대로 두고 검증 날짜의 겹만 다른 씨앗으로 다시 나눈다 (고른 조합이 겹 나누기에 기대고 있지 않은지 볼 때 쓴다)."""
    random = np.random.default_rng(seed)
    refolded = split.copy()
    validation = refolded[refolded["role"].eq(ROLE_VALIDATION)].sort_values("date")
    shuffled_parts = [month_dates.iloc[random.permutation(len(month_dates))] for _, month_dates in validation.groupby("month", sort=True)]
    shuffled = pd.concat(shuffled_parts)
    refolded.loc[shuffled.index, "fold"] = np.arange(len(shuffled)) % n_folds + 1
    return refolded


def units_overlap(first: str, second: str, levels: dict, cities: dict) -> bool:
    """두 후보 단위가 같은 땅을 겹쳐 담고 있는가: 시와 그 시의 구·행정동, 구와 그 구의 행정동. 강남·춘천은 겹치지 않는다."""
    if first not in levels or second not in levels or cities[first] != cities[second]:
        return False
    if first == second or "시" in (levels[first], levels[second]):
        return True
    if {levels[first], levels[second]} == {"구", "행정동"}:
        district, dong = (first, second) if levels[first] == "구" else (second, first)
        return dong.startswith(district + " ")
    return False


def stack_rows(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """학습에 함께 넣을 표들을 모델이 쓰는 열만 남겨 위아래로 붙인다."""
    keep = ["data", "region", "industry", "cell", "date", "year", "month", "dow", "is_holiday", "is_chuseok_break",
            "is_month_end", "trend", "year_number", "tmax_day", "rain_sum_day", "rain_log", "amount", modeling.TARGET]
    return pd.concat([part[keep] for part in parts], ignore_index=True)


# ==============================================================================================================
# 3. 스케일링. 연속형 입력(추세, 연도, 기온, 강수)을 학습 자료로만 계산한 값으로 바꾼다
#   zscore: (값 − 평균) / 표준편차 (팀 모델링과 같음)      minmax: (값 − 최솟값) / (최댓값 − 최솟값)
#   어느 쪽이든 바꾼 값은 <열 이름>_z 열에 넣는다 (모델 코드가 그 이름을 읽는다)
# ==============================================================================================================
def scale_pair(train: pd.DataFrame, test: pd.DataFrame, columns: dict, method: str = "zscore") -> tuple[pd.DataFrame, pd.DataFrame]:
    """학습 자료로 스케일링 값을 구해 학습·시험 자료에 똑같이 적용한다."""
    continuous = columns["calendar"] + columns["weather"]
    if method == "zscore":
        scaler = modeling.fit_scaler(train, continuous)
        return modeling.apply_scaler(train, scaler), modeling.apply_scaler(test, scaler)
    if method == "minmax":
        train, test = train.copy(), test.copy()
        for column in continuous:
            lowest, highest = train[column].min(), train[column].max()
            width = highest - lowest if highest > lowest else 1.0
            train[column + modeling.SCALED] = (train[column] - lowest) / width
            test[column + modeling.SCALED] = (test[column] - lowest) / width
        return train, test
    raise ValueError(f"모르는 스케일링: {method}")


# ==============================================================================================================
# 4. 모델. 모두 같은 입력을 받는다 (팀 모델링과 같음): 지역·업종·요일·월, 공휴일·추석 연휴·월말, 추세·연도, 기온·강수
#   XGBoost와 LightGBM은 팀 모델링의 것을 설정만 바꿔 쓰고, 나머지 셋은 여기서 만든다
# ==============================================================================================================
class RandomForestModel:
    """Random Forest: 서로 다른 나무 여러 개의 평균. 범주형 입력은 0/1 열로 편다(원-핫)."""

    def __init__(self, columns: dict, levels: dict, n_trees: int, params: dict, n_threads: int, seed: int):
        self.columns, self.levels = columns, levels
        self.n_trees, self.params, self.n_threads, self.seed = n_trees, params, n_threads, seed

    def matrix(self, rows: pd.DataFrame) -> np.ndarray:
        parts = []
        for column in self.columns["categorical"]:
            parts += [rows[column].eq(level).to_numpy(float) for level in self.levels[column]]
        parts += [rows[column].to_numpy(float) for column in self.columns["binary"] + self.continuous]
        return np.column_stack(parts)

    def fit(self, train: pd.DataFrame):
        from sklearn.ensemble import RandomForestRegressor

        self.continuous = modeling.varying_continuous(train, self.columns, True)
        self.forest = RandomForestRegressor(n_estimators=self.n_trees, n_jobs=self.n_threads, random_state=self.seed, **self.params)
        self.forest.fit(self.matrix(train), train[modeling.TARGET].to_numpy())
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return self.forest.predict(self.matrix(rows))


class GradientBoostingModel:
    """Gradient Boosting (scikit-learn의 HistGradientBoosting): 나무를 차례로 쌓아 오차를 줄인다. 범주형 입력을 번호 그대로 넣는다."""

    def __init__(self, columns: dict, levels: dict, n_trees: int, params: dict, n_threads: int, seed: int):
        self.columns, self.levels = columns, levels
        self.n_trees, self.params, self.n_threads, self.seed = n_trees, params, n_threads, seed

    def matrix(self, rows: pd.DataFrame) -> np.ndarray:
        parts = []
        for column in self.columns["categorical"]:
            level_number = {level: number for number, level in enumerate(self.levels[column])}
            parts.append(rows[column].map(level_number).to_numpy(float))
        parts += [rows[column].to_numpy(float) for column in self.columns["binary"] + self.continuous]
        return np.column_stack(parts)

    def fit(self, train: pd.DataFrame):
        from sklearn.ensemble import HistGradientBoostingRegressor
        from threadpoolctl import threadpool_limits

        self.continuous = modeling.varying_continuous(train, self.columns, True)
        categorical_positions = list(range(len(self.columns["categorical"])))
        self.booster = HistGradientBoostingRegressor(max_iter=self.n_trees, categorical_features=categorical_positions,
                                                     early_stopping=False, random_state=self.seed, **self.params)
        with threadpool_limits(limits=self.n_threads):
            self.booster.fit(self.matrix(train), train[modeling.TARGET].to_numpy())
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=self.n_threads):
            return self.booster.predict(self.matrix(rows))


class CatBoostModel:
    """CatBoost: 나무를 차례로 쌓아 오차를 줄인다. 범주형 입력을 글자 그대로 넣으면 패키지가 알아서 숫자로 바꾼다."""

    def __init__(self, columns: dict, levels: dict, n_trees: int, params: dict, n_threads: int, seed: int):
        self.columns, self.levels = columns, levels
        self.n_trees, self.params, self.n_threads, self.seed = n_trees, params, n_threads, seed

    def frame(self, rows: pd.DataFrame) -> pd.DataFrame:
        frame = pd.DataFrame({column: rows[column].astype(str).to_numpy() for column in self.columns["categorical"]})
        for column in self.columns["binary"] + self.continuous:
            frame[column] = rows[column].to_numpy(float)
        return frame

    def fit(self, train: pd.DataFrame):
        from catboost import CatBoostRegressor

        self.continuous = modeling.varying_continuous(train, self.columns, True)
        self.booster = CatBoostRegressor(iterations=self.n_trees, thread_count=self.n_threads, random_seed=self.seed,
                                         cat_features=list(self.columns["categorical"]), verbose=False,
                                         allow_writing_files=False, **self.params)
        self.booster.fit(self.frame(train), train[modeling.TARGET].to_numpy())
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self.frame(rows))


def fixed_lightgbm_spec(cfg: dict) -> dict:
    """팀 모델링의 고정 설정 LightGBM (settings.md modeling.lightgbm). 짝 지역을 고를 때 쓴다."""
    settings = common.get(cfg, "modeling.lightgbm")
    return {"model": "lightgbm", "n_trees": settings["n_rounds"], "params": dict(settings["params"])}


def fixed_xgboost_spec(cfg: dict) -> dict:
    """팀 모델링의 고정 설정 XGBoost (settings.md modeling.xgboost)."""
    settings = common.get(cfg, "modeling.xgboost")
    params = {name: value for name, value in settings["params"].items() if name != "seed"}
    return {"model": "xgboost", "n_trees": settings["n_rounds"], "params": params}


def build_model(spec: dict, columns: dict, levels: dict, n_threads: int, seed: int):
    """모델 명세(spec = {model, n_trees, params})로 빈 모델을 만든다."""
    name = spec["model"]
    if name == "baseline":
        return modeling.BaselineModel()
    if name == "linear":
        return modeling.LinearByCellModel(columns, True, levels)
    n_trees, params = spec["n_trees"], dict(spec["params"])
    if name == "xgboost":
        return modeling.XGBoostModel(columns, True, levels, {"n_rounds": n_trees, "params": params | {"seed": seed}}, n_threads)
    if name == "lightgbm":
        # 같은 설정이면 다시 돌려도 같은 값이 나오게 한다
        fixed = {"seed": seed, "deterministic": True, "force_row_wise": True, "verbose": -1}
        if any(name_ in params for name_ in ("bagging_fraction",)):
            fixed["bagging_freq"] = params.get("bagging_freq", 1)
        return modeling.LightGBMModel(columns, True, levels, {"n_rounds": n_trees, "params": params | fixed}, n_threads)
    if name == "random_forest":
        return RandomForestModel(columns, levels, n_trees, params, n_threads, seed)
    if name == "gradient_boosting":
        return GradientBoostingModel(columns, levels, n_trees, params, n_threads, seed)
    if name == "catboost":
        return CatBoostModel(columns, levels, n_trees, params, n_threads, seed)
    raise ValueError(f"모르는 모델 이름: {name}")


# ==============================================================================================================
# 5. 검증과 시험
#   rows       함께 학습하는 모든 행 (맞히려는 지역 + 짝 지역)
#   split      강남·춘천 날짜 나누기 표 (load_split)
#   targets    오차를 재는 지역 (강남, 춘천 또는 둘 다)
# ==============================================================================================================
def fit_predict(spec: dict, train: pd.DataFrame, test: pd.DataFrame, columns: dict, n_threads: int, seed: int,
                scaling: str = "zscore") -> np.ndarray:
    """학습 자료로 스케일링과 모델을 맞추고 시험 자료의 log 매출을 예측한다."""
    levels = modeling.category_levels(pd.concat([train, test]), columns)
    train, test = scale_pair(train, test, columns, scaling)
    model = build_model(spec, columns, levels, n_threads, seed).fit(train)
    prediction = np.asarray(model.predict(test), dtype=float)
    assert np.isfinite(prediction).all(), f"{spec['model']}: 예측하지 못한 행이 있다"
    return prediction


def predicted_rows(test: pd.DataFrame, prediction: np.ndarray, **labels) -> pd.DataFrame:
    """예측 결과 표: 날짜·지역·업종·실제 매출과 예측한 log 매출. labels는 붙일 표시(fold 등)."""
    rows = test[["date", "region", "industry", "amount", modeling.TARGET]].copy()
    rows["prediction"] = prediction
    for label, value in labels.items():
        rows[label] = value
    return rows


def validation_fold(spec: dict, rows: pd.DataFrame, split: pd.DataFrame, targets: list[str], fold: int, columns: dict,
                    n_threads: int, seed: int, scaling: str = "zscore") -> pd.DataFrame:
    """검증 겹 하나: 시험 날짜와 이 겹의 날짜를 뺀 행으로 학습하고, 맞히려는 지역의 이 겹 날짜를 예측한다."""
    test_dates = split.loc[split["role"].eq(ROLE_TEST), "date"]
    fold_dates = split.loc[split["fold"].eq(fold), "date"]
    train = rows[~rows["date"].isin(test_dates) & ~rows["date"].isin(fold_dates)]
    held = rows[rows["date"].isin(fold_dates) & rows["region"].isin(targets)]
    prediction = fit_predict(spec, train, held, columns, n_threads, seed, scaling)
    return predicted_rows(held, prediction, fold=fold)


def validate(spec: dict, rows: pd.DataFrame, split: pd.DataFrame, targets: list[str], cfg: dict, n_threads: int,
             parallel_folds: int = 1, scaling: str = "zscore", seed: int | None = None) -> pd.DataFrame:
    """검증 겹을 모두 돌려 겹 밖 예측을 모은다. 한 행 = 맞히려는 지역 × 업종 × 검증 날짜.
    seed는 모델의 난수 씨앗이다 (주지 않으면 settings.md pair_region.tuning.seed)."""
    columns = modeling.input_columns(cfg, "base")
    seed = rules(cfg)["tuning"]["seed"] if seed is None else seed
    folds = sorted(split.loc[split["role"].eq(ROLE_VALIDATION), "fold"].unique())
    if parallel_folds > 1:
        from joblib import Parallel, delayed

        parts = Parallel(n_jobs=parallel_folds)(
            delayed(validation_fold)(spec, rows, split, targets, fold, columns, n_threads, seed, scaling) for fold in folds)
    else:
        parts = [validation_fold(spec, rows, split, targets, fold, columns, n_threads, seed, scaling) for fold in folds]
    return pd.concat(parts, ignore_index=True)


def test_predict(spec: dict, rows: pd.DataFrame, split: pd.DataFrame, targets: list[str], cfg: dict, n_threads: int,
                 scaling: str = "zscore", seed: int | None = None) -> pd.DataFrame:
    """시험: 시험 날짜를 뺀 모든 행으로 학습하고, 맞히려는 지역의 시험 날짜를 예측한다."""
    columns = modeling.input_columns(cfg, "base")
    seed = rules(cfg)["tuning"]["seed"] if seed is None else seed
    test_dates = split.loc[split["role"].eq(ROLE_TEST), "date"]
    train = rows[~rows["date"].isin(test_dates)]
    held = rows[rows["date"].isin(test_dates) & rows["region"].isin(targets)]
    prediction = fit_predict(spec, train, held, columns, n_threads, seed, scaling)
    return predicted_rows(held, prediction)


# ==============================================================================================================
# 6. 지표
#   log_MAE  평균 |log 실제 − log 예측| (랩미팅에서 본 지표. 업종 크기와 관계없이 같은 무게)
#   WAPE     Σ|실제 − 예측| ÷ Σ실제 (원 단위, 큰 업종에 무게)
# ==============================================================================================================
def log_mae(predictions: pd.DataFrame) -> float:
    return float((predictions[modeling.TARGET] - predictions["prediction"]).abs().mean())


def score_table(predictions: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """by 묶음마다 행 수, log-MAE, WAPE, 치우침 (modeling.score와 같은 계산)."""
    return modeling.score(predictions, by)[by + ["n", "log_MAE", "WAPE", "bias"]]


def paired_gain(base: pd.DataFrame, other: pd.DataFrame) -> tuple[float, float]:
    """other가 base보다 log-MAE를 얼마나 줄였는지와 그 표준오차. 날짜마다의 차이를 평균하고, 날짜 사이 흩어짐으로 표준오차를 낸다.

    같은 지역·업종·날짜 행끼리 견준다. 반환: (줄어든 log-MAE(양수면 other가 나음), 표준오차).
    """
    keys = ["date", "region", "industry"]
    merged = base[keys + [modeling.TARGET, "prediction"]].merge(other[keys + ["prediction"]], on=keys, suffixes=("_base", "_other"))
    assert len(merged) == len(base) == len(other), "견줄 행이 서로 다르다"
    error_base = (merged[modeling.TARGET] - merged["prediction_base"]).abs()
    error_other = (merged[modeling.TARGET] - merged["prediction_other"]).abs()
    gain_by_date = (error_base - error_other).groupby(merged["date"]).mean()
    return float(gain_by_date.mean()), float(gain_by_date.std(ddof=1) / np.sqrt(len(gain_by_date)))
