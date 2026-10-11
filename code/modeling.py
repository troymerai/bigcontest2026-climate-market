"""팀 모델링: 날씨와 달력 정보로 그날 매출을 맞히는 모델 비교 (노트북 08·09·11이 부른다).

팀이 R로 쓴 코드를 파이썬으로 옮긴 것이다. 원래 R 코드는 docs/team_modeling/ 에 있다.
- 기본 모델링 1.2 (modeling.R): 입력·출력, 월 층화 날짜 5겹, 스케일링, 모델 비교, 날씨를 뺀 비교
- Modeling_2 1.1 (scripts/phase4_holdout.R, phase5_run.R): 경기 2025년 떼어 두기, 기온·강수 시나리오 효과

옮기지 않은 것
- HGAM(R의 mgcv)은 파이썬에 같은 것이 없다. 팀원이 R로 돌린 결과표를 읽어 보여 준다 (team_summary, team_result).
- Modeling_2 1.1의 피처 단계 F1·F2, Elastic Net, CatBoost, GAM, 트리 튜닝

정의값(겹 수, 난수 씨앗, 입력 열, 트리 설정, 시나리오)은 settings.md의 modeling 절에서 읽는다.
09·11 노트북이 저장한 결과를 웹페이지 표로 바꾸는 함수(web_tables)는 14 노트북에서 analysis.web_data가 부른다.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import common

TARGET = "log_amount"                    # 출력 Y: log(1 + 그날 그 지역 그 업종 결제금액)
CELL_KEYS = ["region", "industry"]       # 칸 = 지역 × 업종
SCALED = "_z"                            # 스케일링한 열 이름 뒤에 붙는 말 (예: trend_z)

# 모델 이름 (코드 이름 → 화면에 보이는 이름). hgam은 파이썬으로 돌리지 않고 팀 결과표에서 읽는다
MODEL_LABELS = {
    "baseline": "기준 (칸 × 요일 평균)",
    "linear": "다중선형회귀 (칸별)",
    "hgam": "HGAM",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
}
PYTHON_MODELS = ["baseline", "linear", "xgboost", "lightgbm"]

# 팀 결과표(model_summary.csv, perf_by_region.csv)의 이름 → 이 파일의 이름
TEAM_MODEL_NAMES = {
    "0_기준(칸×요일 평균)": "baseline",
    "1_다중선형회귀(칸별)": "linear",
    "2_HGAM": "hgam",
    "3_XGBoost": "xgboost",
    "4_LightGBM": "lightgbm",
}
TEAM_DATASET_CODES = {"GC": "강남·춘천", "GG": "경기"}
SOURCE_PYTHON = "이 노트북 (파이썬)"
SOURCE_TEAM_R = "팀원 실행 결과 (R)"

# 입력·출력 열의 뜻 (명세표에 보여 주는 말)
INPUT_MEANINGS = {
    TARGET: "log(1 + 그날 그 지역 그 업종 결제금액)",
    "region": "지역",
    "industry": "공통 업종",
    "dow": "요일 (0 = 월요일 … 6 = 일요일)",
    "month": "월",
    "is_holiday": "공휴일",
    "is_chuseok_break": "추석 연휴",
    "is_month_end": "월말",
    "chuseok_day_1": "추석 전날",
    "chuseok_day_2": "추석 당일",
    "chuseok_day_3": "추석 다음 날",
    "trend": "추세: 그해 기준일(7월 1일)부터 며칠째",
    "year_number": "연도 (경기에만 변동이 있다)",
    "tmax_day": "일최고기온 (℃)",
    "rain_log": "log(1 + 일강수량 mm)",
}

# 지표 표를 보여 줄 때의 한글 열 이름. 비율 지표는 %로 바꿔 보여 준다
KOREAN_NAMES = {
    "data": "자료", "model": "모델", "region": "지역", "industry": "업종", "source": "출처",
    "n": "행 수", "n_event": "이상기상일 행 수",
    "WAPE": "WAPE(%)", "WAPE_event": "이상기상일 WAPE(%)",
    "WAPE_without": "날씨 뺀 WAPE(%)", "WAPE_event_without": "날씨 뺀 이상기상일 WAPE(%)",
    "log_MAE": "log-MAE", "log_MAE_without": "날씨 뺀 log-MAE", "R2_log": "R²(log)", "bias": "치우침(%)",
    "contribution_pp": "날씨 기여(%p)", "contribution_event_pp": "이상기상일 날씨 기여(%p)",
}
PERCENT_COLUMNS = ["WAPE", "WAPE_event", "WAPE_without", "WAPE_event_without", "bias"]

# 그림 색: 계열마다 한 색을 정해진 순서로 쓴다 (색각 이상에도 구분되는 조합인지 검증한 값)
SERIES_COLORS = ["#2a78d6", "#eb6834"]            # 파랑, 주황
SHADE_LIGHT, SHADE_DARK = "#86b6ef", "#184f95"    # 같은 대상을 두 조건으로 비교할 때: 옅은 파랑, 짙은 파랑
DIVERGING_COLORS = ["#e34948", "#f0efec", "#2a78d6"]   # 줄어듦(빨강) ← 변화 없음(회색) → 늘어남(파랑)
GRID_COLOR = "#e1e0d9"


# ==============================================================================================================
# 1. 자료 읽기와 입력 열
# ==============================================================================================================
def dataset_names(cfg: dict) -> list[str]:
    """자료 이름 (강남·춘천, 경기). 두 자료는 집계 기준이 달라 따로 학습·평가한다. 겹을 나눌 때 난수도 이 순서로 쓴다."""
    return list(common.get(cfg, "modeling.cv.strata"))


def input_columns(cfg: dict, input_set: str = "base") -> dict:
    """모델 입력 열 이름.

    input_set
    - "base": 기본 모델링 1.2의 입력
    - "with_chuseok_days": Modeling_2 1.1의 기본 입력(F0). 추석 당일 전후 3일을 날마다 따로 표시한 열 3개가 더 있다
    """
    inputs = common.get(cfg, "modeling.inputs")
    binary_key = {"base": "binary", "with_chuseok_days": "binary_with_chuseok_days"}[input_set]
    return {
        "categorical": list(inputs["categorical"]),
        "binary": list(inputs[binary_key]),
        "calendar": list(inputs["calendar_continuous"]),
        "weather": list(inputs["weather_continuous"]),
    }


def load_table(cfg: dict) -> pd.DataFrame:
    """팀 공유 표(지역 × 공통 업종 × 날)를 읽고 모델이 쓰는 열을 더한다. 한 행 = 지역 × 업종 × 날."""
    path = common.paths()["results_dir"] / common.get(cfg, "modeling.table")
    if not path.exists():
        raise FileNotFoundError(
            f"{common.rel(path)} 가 없습니다. 먼저 팀 공유 표를 만드세요: python code/team_tables/make_team_tables.py"
        )
    table = pd.read_parquet(path)
    table = table[table["cell_used"].eq(1)].copy()
    table["date"] = pd.to_datetime(table["date"])
    table["amount"] = table["amount"].astype(float)
    table[TARGET] = np.log1p(table["amount"])

    # 추세: 그해 기준일(7월 1일)부터 며칠째인지
    origin = common.get(cfg, "modeling.trend_origin")
    origin_date = pd.to_datetime(dict(year=table["year"], month=origin["month"], day=origin["day"]))
    table["trend"] = (table["date"] - origin_date).dt.days.astype(float)
    table["year_number"] = table["year"].astype(float)
    table["rain_log"] = np.log1p(table["rain_sum_day"])
    table["cell"] = table["region"] + "_" + table["industry"]

    # 추석 당일 전후 3일을 날마다 따로 표시 (chuseok_day = 1·2·3)
    for day_number in sorted(set(table["chuseok_day"]) - {0}):
        table[f"chuseok_day_{day_number}"] = table["chuseok_day"].eq(day_number).astype(int)

    # 행 순서: 자료(강남·춘천 → 경기), 날짜 순. 같은 날 안에서는 표의 순서 그대로 (R 코드의 행 순서와 같게)
    dataset_order = {name: position for position, name in enumerate(dataset_names(cfg))}
    table["_dataset_order"] = table["data"].map(dataset_order)
    table = table.sort_values(["_dataset_order", "date"], kind="stable").drop(columns="_dataset_order")
    return table.reset_index(drop=True)


def category_levels(rows: pd.DataFrame, columns: dict) -> dict:
    """범주형 입력마다 값의 목록 (정렬한 순서). 학습과 시험에서 같은 목록을 쓴다."""
    return {column: sorted(rows[column].unique()) for column in columns["categorical"]}


def input_spec_table(cfg: dict) -> pd.DataFrame:
    """입력 X와 출력 Y의 명세표 (역할, 뜻, 유형, 스케일링, 열 이름)."""
    columns = input_columns(cfg, "base")
    scaling = "z-점수 (학습 자료의 평균·표준편차)"
    rows = [{"역할": "Y", "열": TARGET, "유형": "연속형", "스케일링": "없음"}]
    rows += [{"역할": "X", "열": name, "유형": "범주형", "스케일링": "-"} for name in columns["categorical"]]
    rows += [{"역할": "X", "열": name, "유형": "이진형 (0/1)", "스케일링": "-"} for name in columns["binary"]]
    rows += [{"역할": "X", "열": name, "유형": "연속형", "스케일링": scaling} for name in columns["calendar"]]
    rows += [{"역할": "X (날씨)", "열": name, "유형": "연속형", "스케일링": scaling} for name in columns["weather"]]
    spec = pd.DataFrame(rows)
    spec.insert(1, "뜻", spec["열"].map(INPUT_MEANINGS))
    return spec[["역할", "뜻", "유형", "스케일링", "열"]]


# ==============================================================================================================
# 2. 겹 나누기: 월 층화, 날짜 단위
#   R 코드와 같은 겹이 나오도록 R의 난수(set.seed 뒤 runif)를 그대로 다시 만든다.
# ==============================================================================================================
class RUniformStream:
    """R에서 set.seed(seed) 뒤에 runif()가 내는 난수를 같은 순서로 낸다 (R의 기본 난수 Mersenne-Twister)."""

    def __init__(self, seed: int):
        # R의 set.seed: 씨앗을 선형합동식(69069 × 값 + 1)으로 50번 섞은 뒤, 이어지는 625개를 난수 상태로 쓴다
        value = int(seed) & 0xFFFFFFFF
        for _ in range(50):
            value = (69069 * value + 1) & 0xFFFFFFFF
        state_values = []
        for _ in range(625):
            value = (69069 * value + 1) & 0xFFFFFFFF
            state_values.append(value)
        # 625개 중 첫 값은 위치 표시 자리라 R이 덮어쓴다. 나머지 624개가 Mersenne-Twister의 상태다
        key = np.array(state_values[1:], dtype=np.uint32)
        self.generator = np.random.MT19937()
        self.generator.state = {"bit_generator": "MT19937", "state": {"key": key, "pos": 624}}

    def draw(self, count: int) -> np.ndarray:
        """0과 1 사이 난수 count개."""
        integers = self.generator.random_raw(count)
        return integers * 2.3283064365386963e-10          # R이 32비트 정수를 [0, 1) 실수로 바꾸는 곱수


def make_folds(table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """날짜마다 겹 번호(1~n_folds)를 붙인다. 반환: data, date, fold.

    - 같은 날짜의 모든 지역·업종은 같은 겹에 들어간다.
    - 층(강남·춘천은 월, 경기는 연도 × 월) 안에서 날짜를 무작위로 섞고, 층을 이어 가며 1, 2, …, n_folds를 차례로 붙인다.
      그래서 겹마다 각 달의 날짜 수가 거의 같다.
    """
    cv = common.get(cfg, "modeling.cv")
    stream = RUniformStream(cv["seed"])
    parts = []
    for dataset, strata in cv["strata"].items():
        dates = table.loc[table["data"].eq(dataset), ["date"] + list(strata)].drop_duplicates()
        dates = dates.sort_values(list(strata) + ["date"]).reset_index(drop=True)
        dates["random"] = stream.draw(len(dates))
        dates = dates.sort_values(list(strata) + ["random"]).reset_index(drop=True)
        dates["fold"] = np.arange(len(dates)) % cv["n_folds"] + 1
        dates["data"] = dataset
        parts.append(dates[["data", "date", "fold"]])
    folds = pd.concat(parts, ignore_index=True)
    return folds.sort_values(["data", "date"], key=_dataset_then_value(cfg)).reset_index(drop=True)


def _dataset_then_value(cfg: dict):
    """sort_values의 key: 자료 이름은 settings.md의 순서로, 나머지 열은 값 그대로."""
    dataset_order = {name: position for position, name in enumerate(dataset_names(cfg))}

    def key(values: pd.Series) -> pd.Series:
        return values.map(dataset_order) if values.name == "data" else values

    return key


def fold_month_counts(table: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """겹 × 월마다 날짜 수 (겹이 달마다 고르게 나뉘었는지 확인용)."""
    months = table[["data", "date", "month"]].drop_duplicates()
    counted = folds.merge(months, on=["data", "date"])
    counts = counted.pivot_table(index=["data", "fold"], columns="month", values="date", aggfunc="count")
    dataset_order = list(folds["data"].drop_duplicates())
    return counts.reindex(dataset_order, level="data")


# ==============================================================================================================
# 3. 스케일링: 평균과 표준편차를 학습 자료로만 계산해 학습·시험에 똑같이 적용
# ==============================================================================================================
def fit_scaler(train: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """연속형 입력마다 학습 자료의 평균과 표준편차. 반환: var, mean, sd."""
    rows = []
    for column in columns:
        standard_deviation = train[column].std(ddof=1)
        if not np.isfinite(standard_deviation) or standard_deviation == 0:
            standard_deviation = 1.0                      # 값이 하나뿐인 열(강남·춘천의 연도)은 나누지 않는다
        rows.append({"var": column, "mean": train[column].mean(), "sd": standard_deviation})
    return pd.DataFrame(rows)


def apply_scaler(rows: pd.DataFrame, scaler: pd.DataFrame) -> pd.DataFrame:
    """z-점수 = (값 − 학습 평균) / 학습 표준편차 를 <열 이름>_z 열로 더한다."""
    scaled = rows.copy()
    for entry in scaler.itertuples():
        scaled[entry.var + SCALED] = (scaled[entry.var] - entry.mean) / entry.sd
    return scaled


def varying_continuous(train: pd.DataFrame, columns: dict, use_weather: bool) -> list[str]:
    """모델에 넣는 연속형 입력(스케일링한 열). 학습 자료에서 값이 하나뿐인 열(강남·춘천의 연도)은 뺀다."""
    names = columns["calendar"] + (columns["weather"] if use_weather else [])
    return [name + SCALED for name in names if train[name].nunique() > 1]


# ==============================================================================================================
# 4. 모델 (fit = 학습, predict = 예측). 모든 모델이 같은 입력을 받는다. 기준 모델만 칸과 요일만 쓴다
# ==============================================================================================================
class BaselineModel:
    """기준: 칸 × 요일의 학습 평균. 아무 모델도 없을 때의 기준선이다."""

    def fit(self, train: pd.DataFrame):
        self.cell_dow_mean = train.groupby(["cell", "dow"])[TARGET].mean()
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_frame(rows[["cell", "dow"]])
        return self.cell_dow_mean.reindex(keys).to_numpy()


def independent_columns(design: np.ndarray, tolerance: float = 1e-7) -> list[int]:
    """앞 열들의 조합으로 만들어지는 열을 뺀 열 번호. R의 lm이 겹치는 열을 빼는 규칙(앞에서부터, 허용오차 1e-7)과 같다."""
    kept = []
    basis = []                                            # 남긴 열을 서로 직교하게 만든 것
    for index in range(design.shape[1]):
        column = design[:, index].astype(float)
        norm = np.linalg.norm(column)
        residual = column.copy()
        for _ in range(2):                                # 두 번 빼서 계산 오차를 줄인다
            for direction in basis:
                residual = residual - direction * (direction @ residual)
        residual_norm = np.linalg.norm(residual)
        if norm == 0 or residual_norm < tolerance * norm:
            continue
        kept.append(index)
        basis.append(residual / residual_norm)
    return kept


class LinearByCellModel:
    """다중선형회귀: 칸(지역 × 업종)마다 따로 맞춘다. 모든 효과가 직선이다.

    log 매출 ~ 요일 + 월 + 이진 입력(공휴일·추석 연휴·월말) + 추세 (+ 연도) (+ 기온 + 강수)
    """

    def __init__(self, columns: dict, use_weather: bool, levels: dict):
        self.columns = columns
        self.use_weather = use_weather
        self.levels = levels

    def design(self, rows: pd.DataFrame) -> np.ndarray:
        """설계 행렬 [행, 항]: 절편, 요일·월 더미(첫 값이 기준), 이진 입력, 연속형 입력."""
        parts = [np.ones(len(rows))]
        self.term_names = ["intercept"]
        for column in self.columns["categorical"]:
            if column in CELL_KEYS:
                continue                                  # 지역·업종은 칸을 나누는 데 쓴다
            for level in self.levels[column][1:]:
                parts.append(rows[column].eq(level).to_numpy(float))
                self.term_names.append(f"{column}_{level}")
        for column in self.columns["binary"] + self.continuous:
            parts.append(rows[column].to_numpy(float))
            self.term_names.append(column)
        return np.column_stack(parts)

    def fit(self, train: pd.DataFrame):
        self.continuous = varying_continuous(train, self.columns, self.use_weather)
        self.kept_terms = {}                              # 칸 → 남긴 항 번호
        self.coefficients = {}                            # 칸 → 남긴 항의 계수
        for cell, cell_rows in train.groupby("cell", sort=False):
            design = self.design(cell_rows)
            kept = independent_columns(design)            # 학습 자료에서 변동이 없거나 다른 항과 겹치는 항은 뺀다
            solution = np.linalg.lstsq(design[:, kept], cell_rows[TARGET].to_numpy(), rcond=None)
            self.kept_terms[cell] = kept
            self.coefficients[cell] = solution[0]
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        prediction = np.full(len(rows), np.nan)
        cell_of_row = rows["cell"].to_numpy()
        for cell, cell_rows in rows.groupby("cell", sort=False):
            design = self.design(cell_rows)
            kept = self.kept_terms[cell]
            prediction[cell_of_row == cell] = design[:, kept] @ self.coefficients[cell]
        return prediction

    def coefficient_table(self) -> pd.DataFrame:
        """칸마다 항의 계수 (긴 표: cell, term, coefficient). 뺀 항은 없다."""
        rows = []
        for cell, kept in self.kept_terms.items():
            for term_index, value in zip(kept, self.coefficients[cell]):
                rows.append({"cell": cell, "term": self.term_names[term_index], "coefficient": value})
        return pd.DataFrame(rows)


class XGBoostModel:
    """XGBoost: 나무를 차례로 쌓아 오차를 줄인다. 범주형 입력은 0/1 열로 편다(원-핫)."""

    def __init__(self, columns: dict, use_weather: bool, levels: dict, settings: dict, n_threads: int):
        self.columns = columns
        self.use_weather = use_weather
        self.levels = levels
        self.n_rounds = settings["n_rounds"]
        self.params = dict(settings["params"], nthread=n_threads)

    def matrix(self, rows: pd.DataFrame) -> np.ndarray:
        """입력 행렬 [행, 열]. R의 model.matrix(~ . - 1)와 같게, 첫 범주형은 모든 값을, 나머지는 첫 값을 뺀 값을 열로 편다."""
        parts = []
        for position, column in enumerate(self.columns["categorical"]):
            levels = self.levels[column] if position == 0 else self.levels[column][1:]
            parts += [rows[column].eq(level).to_numpy(float) for level in levels]
        parts += [rows[column].to_numpy(float) for column in self.columns["binary"] + self.continuous]
        return np.column_stack(parts)

    def fit(self, train: pd.DataFrame):
        import xgboost

        self.continuous = varying_continuous(train, self.columns, self.use_weather)
        data = xgboost.DMatrix(self.matrix(train), label=train[TARGET].to_numpy())
        self.booster = xgboost.train(self.params, data, num_boost_round=self.n_rounds)
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        import xgboost

        return self.booster.predict(xgboost.DMatrix(self.matrix(rows)))


class LightGBMModel:
    """LightGBM: 나무를 차례로 쌓아 오차를 줄인다. 범주형 입력을 번호 그대로 넣는다."""

    def __init__(self, columns: dict, use_weather: bool, levels: dict, settings: dict, n_threads: int):
        self.columns = columns
        self.use_weather = use_weather
        self.levels = levels
        self.n_rounds = settings["n_rounds"]
        self.params = dict(settings["params"], num_threads=n_threads)

    def matrix(self, rows: pd.DataFrame) -> np.ndarray:
        """입력 행렬 [행, 열]: 범주형은 값의 순번(1부터), 그 뒤에 이진 입력과 연속형 입력."""
        parts = []
        for column in self.columns["categorical"]:
            level_number = {level: number for number, level in enumerate(self.levels[column], start=1)}
            parts.append(rows[column].map(level_number).to_numpy(float))
        parts += [rows[column].to_numpy(float) for column in self.columns["binary"] + self.continuous]
        return np.column_stack(parts)

    def fit(self, train: pd.DataFrame):
        import lightgbm

        self.continuous = varying_continuous(train, self.columns, self.use_weather)
        feature_names = self.columns["categorical"] + self.columns["binary"] + self.continuous
        data = lightgbm.Dataset(
            self.matrix(train),
            label=train[TARGET].to_numpy(),
            feature_name=feature_names,
            categorical_feature=self.columns["categorical"],
        )
        self.booster = lightgbm.train(self.params, data, num_boost_round=self.n_rounds)
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(self.matrix(rows))


def build_model(name: str, cfg: dict, columns: dict, use_weather: bool, levels: dict):
    """모델 이름으로 빈 모델을 만든다 (baseline, linear, xgboost, lightgbm)."""
    n_threads = common.get(cfg, "modeling.n_threads")
    if name == "baseline":
        return BaselineModel()
    if name == "linear":
        return LinearByCellModel(columns, use_weather, levels)
    if name == "xgboost":
        return XGBoostModel(columns, use_weather, levels, common.get(cfg, "modeling.xgboost"), n_threads)
    if name == "lightgbm":
        return LightGBMModel(columns, use_weather, levels, common.get(cfg, "modeling.lightgbm"), n_threads)
    raise ValueError(f"모르는 모델 이름: {name}")


def fit_and_predict(name, cfg, columns, use_weather, levels, train, test) -> tuple[np.ndarray, float, object]:
    """모델 하나를 학습 자료로 맞추고 시험 자료를 예측한다. 반환: (예측한 log 매출, 걸린 초, 맞춘 모델)."""
    started = time.time()
    model = build_model(name, cfg, columns, use_weather, levels).fit(train)
    prediction = model.predict(test)
    seconds = time.time() - started
    assert np.isfinite(prediction).all(), f"{name}: 예측하지 못한 행이 있다"
    return prediction, seconds, model


def prediction_rows(cfg: dict, test: pd.DataFrame, prediction: np.ndarray, **labels) -> pd.DataFrame:
    """예측 결과 표: 시험 행의 날짜·지역·업종·실제 매출·이상기상 표시와 예측한 log 매출. labels는 붙일 표시(model, fold 등)."""
    event_columns = list(common.get(cfg, "evaluation.event_days"))
    keep = ["data", "date", "region", "industry", "amount", TARGET] + event_columns
    rows = test[keep].copy()
    rows["is_event_day"] = test[event_columns].eq(1).any(axis=1).to_numpy()   # 이상기상일: 폭염일 또는 강수일
    rows["prediction"] = prediction
    for label, value in reversed(list(labels.items())):
        rows.insert(1, label, value)
    return rows


# ==============================================================================================================
# 5. 교차검증: 겹을 하나씩 시험으로 빼고 나머지로 학습
# ==============================================================================================================
def cross_validate(table: pd.DataFrame, folds: pd.DataFrame, cfg: dict, model_names: list[str],
                   use_weather: bool = True, input_set: str = "base", log=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """겹마다 학습 겹으로 스케일링과 모델을 맞추고 시험 겹을 예측한다.

    use_weather가 False면 기온·강수를 빼고 학습한다 (날씨를 빼면 얼마나 나빠지는지 재는 데 쓴다).
    반환: (겹 밖 예측, 학습·예측 시간). 겹 밖 예측의 한 행 = 모델 × 지역 × 업종 × 날.
    """
    columns = input_columns(cfg, input_set)
    scaled_columns = columns["calendar"] + columns["weather"]
    n_folds = common.get(cfg, "modeling.cv.n_folds")
    predictions = []
    timings = []
    for dataset in dataset_names(cfg):
        rows = table[table["data"].eq(dataset)].merge(folds, on=["data", "date"], validate="many_to_one")
        levels = category_levels(rows, columns)
        for fold in range(1, n_folds + 1):
            train = rows[rows["fold"].ne(fold)]
            test = rows[rows["fold"].eq(fold)]
            scaler = fit_scaler(train, scaled_columns)            # 학습 겹으로만 평균·표준편차 계산
            train = apply_scaler(train, scaler)
            test = apply_scaler(test, scaler)                     # 같은 값을 시험 겹에 적용
            for name in model_names:
                prediction, seconds, _ = fit_and_predict(name, cfg, columns, use_weather, levels, train, test)
                predictions.append(prediction_rows(cfg, test, prediction, model=name, use_weather=use_weather, fold=fold))
                timings.append({"data": dataset, "model": name, "use_weather": use_weather, "fold": fold, "seconds": seconds})
                if log is not None:
                    log(f"{dataset} 겹 {fold} {MODEL_LABELS[name]} {'날씨 넣음' if use_weather else '날씨 뺌'} {seconds:.1f}초")
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(timings)


def scaler_of_fold(table: pd.DataFrame, folds: pd.DataFrame, cfg: dict, fold: int = 1) -> pd.DataFrame:
    """겹 하나를 뺀 학습 자료의 평균·표준편차 (자료마다). 팀 결과표 scaler_example.csv와 대조하는 데 쓴다."""
    columns = input_columns(cfg, "base")
    parts = []
    for dataset in dataset_names(cfg):
        rows = table[table["data"].eq(dataset)].merge(folds, on=["data", "date"], validate="many_to_one")
        scaler = fit_scaler(rows[rows["fold"].ne(fold)], columns["calendar"] + columns["weather"])
        parts.append(scaler.assign(data=dataset))
    return pd.concat(parts, ignore_index=True)


# ==============================================================================================================
# 6. 지표
#   WAPE     Σ|실제 − 예측| / Σ실제 (원 단위, 큰 업종에 무게): 총매출을 몇 % 틀리나
#   log_MAE  평균 |log 실제 − log 예측| (작은 업종도 같은 무게)
#   R2_log   log 매출 변동 중 모델이 설명한 비율
#   bias     Σ(예측 − 실제) / Σ실제: 음수면 전체로 낮게 예측한 것
# ==============================================================================================================
def score(predictions: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """by 묶음마다 예측 지표. 예측 금액 = max(exp(예측한 log 매출) − 1, 0)."""
    rows = predictions.copy()
    rows["predicted_amount"] = np.maximum(np.expm1(rows["prediction"]), 0)
    rows["abs_error_amount"] = (rows["amount"] - rows["predicted_amount"]).abs()
    rows["error_amount"] = rows["predicted_amount"] - rows["amount"]
    rows["abs_error_log"] = (rows[TARGET] - rows["prediction"]).abs()
    rows["squared_error_log"] = (rows[TARGET] - rows["prediction"]) ** 2
    group_mean = rows.groupby(by, sort=False)[TARGET].transform("mean")
    rows["squared_total_log"] = (rows[TARGET] - group_mean) ** 2
    sums = rows.groupby(by, sort=False).agg(
        n=("amount", "size"),
        amount=("amount", "sum"),
        abs_error_amount=("abs_error_amount", "sum"),
        error_amount=("error_amount", "sum"),
        log_MAE=("abs_error_log", "mean"),
        squared_error_log=("squared_error_log", "sum"),
        squared_total_log=("squared_total_log", "sum"),
    )
    scores = pd.DataFrame({
        "n": sums["n"],
        "WAPE": sums["abs_error_amount"] / sums["amount"],
        "log_MAE": sums["log_MAE"],
        "R2_log": 1 - sums["squared_error_log"] / sums["squared_total_log"],
        "bias": sums["error_amount"] / sums["amount"],
    })
    return scores.reset_index()


def performance_table(predictions: pd.DataFrame, by: tuple[str, ...] = ("data", "model")) -> pd.DataFrame:
    """전체 날의 지표에 이상기상일(폭염일 또는 강수일)만의 WAPE를 붙인 표."""
    by = list(by)
    all_days = score(predictions, by)
    event_days = score(predictions[predictions["is_event_day"]], by)
    event_days = event_days[by + ["n", "WAPE"]].rename(columns={"n": "n_event", "WAPE": "WAPE_event"})
    return all_days.merge(event_days, on=by, how="left")


def weather_contribution(with_weather: pd.DataFrame, without_weather: pd.DataFrame) -> pd.DataFrame:
    """날씨 기여(%p) = 날씨를 뺀 모델의 WAPE − 날씨를 넣은 모델의 WAPE. 양수면 날씨가 예측을 도운 것이다."""
    keys = ["data", "model"]
    used = performance_table(with_weather, keys).set_index(keys)
    removed = performance_table(without_weather, keys).set_index(keys)
    result = pd.DataFrame({
        "WAPE": used["WAPE"],
        "WAPE_without": removed["WAPE"],
        "contribution_pp": (removed["WAPE"] - used["WAPE"]) * 100,
        "WAPE_event": used["WAPE_event"],
        "WAPE_event_without": removed["WAPE_event"],
        "contribution_event_pp": (removed["WAPE_event"] - used["WAPE_event"]) * 100,
        "log_MAE": used["log_MAE"],
        "log_MAE_without": removed["log_MAE"],
    })
    return result.dropna(subset=["WAPE_without"]).reset_index()


# ==============================================================================================================
# 7. 경기 떼어 둔 해: 앞선 해로 학습하고 마지막 해를 한 번만 예측 (Modeling_2 1.1에서 옮김)
# ==============================================================================================================
def holdout_split(table: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """떼어 둔 해 평가의 (학습 행, 시험 행). 해는 settings.md gyeonggi.period.holdout에서 읽는다."""
    dataset = common.get(cfg, "modeling.holdout_dataset")
    years = common.get(cfg, "gyeonggi.period.holdout")
    rows = table[table["data"].eq(dataset)]
    train = rows[rows["year"].isin(years["train_years"])]
    test = rows[rows["year"].isin(years["test_years"])]
    assert train["holdout"].eq("학습").all() and test["holdout"].eq("시험").all(), "팀 공유 표의 학습·시험 표시와 다르다"
    return train, test


def holdout_predict(table: pd.DataFrame, cfg: dict, model_names: list[str], use_weather: bool = True,
                    input_set: str = "with_chuseok_days", log=None) -> pd.DataFrame:
    """학습 해로 스케일링과 모델을 맞추고 시험 해를 예측한다. 반환: 시험 해의 예측 (한 행 = 모델 × 지역 × 업종 × 날)."""
    columns = input_columns(cfg, input_set)
    train, test = holdout_split(table, cfg)
    levels = category_levels(pd.concat([train, test]), columns)
    scaler = fit_scaler(train, columns["calendar"] + columns["weather"])
    train = apply_scaler(train, scaler)
    test = apply_scaler(test, scaler)
    predictions = []
    for name in model_names:
        prediction, seconds, _ = fit_and_predict(name, cfg, columns, use_weather, levels, train, test)
        predictions.append(prediction_rows(cfg, test, prediction, model=name, use_weather=use_weather))
        if log is not None:
            log(f"{MODEL_LABELS[name]} {seconds:.1f}초")
    return pd.concat(predictions, ignore_index=True)


# ==============================================================================================================
# 8. 시나리오 효과: 기온·강수만 바꿨을 때 모델이 예측하는 매출 변화 (Modeling_2 1.1에서 옮김)
#   다른 조건이 같을 때의 예측 변화이고, 날씨가 매출을 바꾼 인과 효과가 아니다.
# ==============================================================================================================
def effect_training_rows(table: pd.DataFrame, cfg: dict, dataset: str) -> pd.DataFrame:
    """효과 모델을 맞추는 행. 떼어 둔 해가 있는 자료(경기)는 학습 해만, 나머지는 전체 기간."""
    if dataset == common.get(cfg, "modeling.holdout_dataset"):
        return holdout_split(table, cfg)[0]
    return table[table["data"].eq(dataset)]


def fit_effect_model(table: pd.DataFrame, cfg: dict, dataset: str, model_name: str = "linear",
                     input_set: str = "with_chuseok_days") -> dict:
    """자료 하나의 효과 모델을 한 번 맞춘다. 반환: 모델, 스케일링 값, 학습 행(스케일링 전), 입력 열."""
    columns = input_columns(cfg, input_set)
    train = effect_training_rows(table, cfg, dataset)
    scaler = fit_scaler(train, columns["calendar"] + columns["weather"])
    levels = category_levels(train, columns)
    model = build_model(model_name, cfg, columns, True, levels).fit(apply_scaler(train, scaler))
    return {"dataset": dataset, "model": model, "scaler": scaler, "train": train, "columns": columns}


def set_weather(rows: pd.DataFrame, variable: str, value: float) -> pd.DataFrame:
    """날씨 값 하나를 모든 행에서 value로 바꾼다. 강수량(mm)을 바꾸면 모델 입력인 log(1 + 강수량)도 함께 바꾼다."""
    changed = rows.copy()
    changed[variable] = float(value)
    if variable == "rain_sum_day":
        changed["rain_log"] = np.log1p(float(value))
    return changed


def scenario_support(background: pd.DataFrame, scenario: dict, cfg: dict) -> pd.DataFrame:
    """지역마다 시나리오의 양 끝 값 근처를 실제로 관측한 날 수. 반환: region, n_from, n_to, in_range, support_ok.

    양 끝 값 근처의 날이 각각 min_days일 이상이고 두 값이 관측 범위 안에 있어야 support_ok다.
    기온은 ±temp_window ℃, 강수는 log(1 + mm) 기준 ±rain_log_window 안을 "근처"로 본다.
    """
    rule = common.get(cfg, "modeling.scenario_support")
    if scenario["variable"] == "rain_sum_day":
        observed_column = "rain_log"
        value_from = np.log1p(scenario["from"])
        value_to = np.log1p(scenario["to"])
        window = rule["rain_log_window"]
    else:
        observed_column = scenario["variable"]
        value_from = float(scenario["from"])
        value_to = float(scenario["to"])
        window = rule["temp_window"]
    rows = []
    for region, region_rows in background.groupby("region", sort=False):
        observed = region_rows.drop_duplicates("date")[observed_column]
        n_from = int((observed - value_from).abs().le(window).sum())
        n_to = int((observed - value_to).abs().le(window).sum())
        in_range = bool(min(value_from, value_to) >= observed.min() and max(value_from, value_to) <= observed.max())
        support_ok = n_from >= rule["min_days"] and n_to >= rule["min_days"] and in_range
        rows.append({"region": region, "n_from": n_from, "n_to": n_to, "in_range": in_range, "support_ok": support_ok})
    return pd.DataFrame(rows)


def scenario_effects(fitted: dict, cfg: dict) -> pd.DataFrame:
    """칸(지역 × 업종)마다 시나리오별 매출 변화(%). 한 행 = 시나리오 × 칸.

    배경 = 학습 행 가운데 시나리오의 달. 배경의 날씨 값 하나만 from과 to로 바꿔 두 번 예측하고 차이를 평균한다.
    - effect_pct         행마다 (exp(to 예측 − from 예측) − 1) × 100 의 평균
    - effect_pct_amount  (Σ to 예측 금액 / Σ from 예측 금액 − 1) × 100 (금액이 큰 날에 무게)
    - n_weeks            배경에 든 주(월요일 시작)의 수. support_ok와 함께 믿을 만한 칸을 고르는 데 쓴다
    """
    model = fitted["model"]
    scaler = fitted["scaler"]
    min_weeks = common.get(cfg, "modeling.scenario_support.min_weeks")
    monday_epoch = pd.Timestamp("1970-01-05")             # 월요일. 여기서부터 7일씩 묶으면 월요일 시작 주가 된다
    results = []
    for scenario in common.get(cfg, "modeling.scenarios"):
        background = fitted["train"][fitted["train"]["month"].isin(scenario["months"])]
        prediction_from = model.predict(apply_scaler(set_weather(background, scenario["variable"], scenario["from"]), scaler))
        prediction_to = model.predict(apply_scaler(set_weather(background, scenario["variable"], scenario["to"]), scaler))
        rows = background[["region", "industry", "cell", "date"]].copy()
        rows["change_pct"] = 100 * np.expm1(prediction_to - prediction_from)
        rows["amount_from"] = np.maximum(np.expm1(prediction_from), 0)
        rows["amount_to"] = np.maximum(np.expm1(prediction_to), 0)
        rows["week"] = (rows["date"] - monday_epoch).dt.days // 7
        effects = rows.groupby(["region", "industry", "cell"], sort=False).agg(
            effect_pct=("change_pct", "mean"),
            amount_from=("amount_from", "sum"),
            amount_to=("amount_to", "sum"),
            n_dates=("date", "nunique"),
            n_weeks=("week", "nunique"),
        ).reset_index()
        effects["effect_pct_amount"] = 100 * (effects["amount_to"] / effects["amount_from"] - 1)
        effects = effects.merge(scenario_support(background, scenario, cfg), on="region")
        effects["trusted"] = effects["support_ok"] & effects["n_weeks"].ge(min_weeks)
        effects.insert(0, "scenario_type", scenario["type"])
        effects.insert(0, "scenario", scenario["name"])
        effects.insert(0, "data", fitted["dataset"])
        results.append(effects.drop(columns=["amount_from", "amount_to"]))
    return pd.concat(results, ignore_index=True)


# ==============================================================================================================
# 9. 팀원이 R로 돌린 결과표 읽기 (대조용, HGAM은 이 값만 있다)
# ==============================================================================================================
def team_result(cfg: dict, file_name: str) -> pd.DataFrame:
    """팀 결과표 파일 하나를 그대로 읽는다 (settings.md modeling.team_results_dir)."""
    path = common.REPO / common.get(cfg, "modeling.team_results_dir") / file_name
    return pd.read_csv(path, encoding="utf-8-sig")


def team_summary(cfg: dict) -> pd.DataFrame:
    """팀 결과표 model_summary.csv를 이 파일의 이름과 단위로 바꾼 표. WAPE는 비율(0.105 = 10.5%), 날씨 기여는 %p."""
    raw = team_result(cfg, "model_summary.csv")
    summary = pd.DataFrame({
        "data": np.where(raw["자료"].str.startswith("경기"), "경기", "강남·춘천"),
        "model": raw["모델"].map(TEAM_MODEL_NAMES),
        "WAPE": raw["WAPE"] / 100,
        "log_MAE": raw["log-MAE"],
        "R2_log": raw["R²(log)"],
        "WAPE_event": raw["WAPE 이상기상일"] / 100,
        "WAPE_without": raw["WAPE 날씨 제외"] / 100,
        "contribution_pp": raw["날씨 기여(%p)"],
        "contribution_event_pp": raw["날씨 기여 이상기상일(%p)"],
    })
    assert summary["model"].notna().all(), "팀 결과표에 모르는 모델 이름이 있다"
    return summary


def team_region_scores(cfg: dict) -> pd.DataFrame:
    """팀 결과표 perf_by_region.csv를 이 파일의 이름으로 바꾼 표 (지역마다 WAPE, log_MAE, R2_log)."""
    raw = team_result(cfg, "perf_by_region.csv")
    raw["data"] = raw["ds"].map(TEAM_DATASET_CODES)
    raw["model"] = raw["model"].map(TEAM_MODEL_NAMES)
    return raw[["data", "model", "region", "WAPE", "log_MAE", "R2_log"]]


def team_scaler(cfg: dict) -> pd.DataFrame:
    """팀 결과표 scaler_example.csv를 이 파일의 이름으로 바꾼 표 (1번 겹을 뺀 학습 자료의 평균·표준편차)."""
    raw = team_result(cfg, "scaler_example.csv")
    raw["data"] = raw["ds"].map(TEAM_DATASET_CODES)
    raw["var"] = raw["var"].replace({"yearN": "year_number"})
    return raw[["data", "var", "mean", "sd"]]


def team_holdout_reference(cfg: dict) -> pd.DataFrame:
    """Modeling_2 1.1 보고서에 실린 경기 2025년 떼어 두기 값 (팀원이 R로 돌린 값).

    same_as_notebook이 1인 줄(기준, 기본 입력의 다중선형회귀)은 holdout_predict와 같은 계산이라 값이 같아야 한다.
    """
    path = common.REPO / common.get(cfg, "modeling.team_holdout_reference")
    return pd.read_csv(path, encoding="utf-8-sig")


def add_team_hgam(scores: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """파이썬으로 돌린 지표 표에 팀원이 R로 돌린 HGAM 행을 붙인다. 어느 쪽 값인지는 출처(source) 열에 적는다."""
    team = team_summary(cfg)
    hgam = team[team["model"].eq("hgam")]
    shared = [column for column in scores.columns if column in hgam.columns]
    combined = pd.concat([scores.assign(source=SOURCE_PYTHON), hgam[shared].assign(source=SOURCE_TEAM_R)], ignore_index=True)
    return sort_scores(combined, cfg)


def compare_with_team(scores: pd.DataFrame, cfg: dict, metrics: list[str]) -> pd.DataFrame:
    """지표마다 파이썬 값, 팀원이 R로 돌린 값, 차이(파이썬 − R)를 나란히 놓는다. 한 행 = 자료 × 모델."""
    both = scores.merge(team_summary(cfg), on=["data", "model"], suffixes=("", "_r"))
    compared = both[["data", "model"]].copy()
    for metric in metrics:
        compared[metric] = both[metric]
        compared[metric + "_r"] = both[metric + "_r"]
        compared[metric + "_diff"] = both[metric] - both[metric + "_r"]
    return sort_scores(compared, cfg)


# ==============================================================================================================
# 10. 표와 그림을 보여 주는 도구
# ==============================================================================================================
def sort_scores(scores: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """자료(settings.md의 순서), 모델(MODEL_LABELS의 순서) 순으로 줄을 세운다."""
    dataset_order = {name: position for position, name in enumerate(dataset_names(cfg))}
    model_order = {name: position for position, name in enumerate(MODEL_LABELS)}
    keys = pd.DataFrame(index=scores.index)
    if "data" in scores:
        keys["data"] = scores["data"].map(dataset_order)
    if "model" in scores:
        keys["model"] = scores["model"].map(model_order)
    return scores.loc[keys.sort_values(list(keys.columns), kind="stable").index].reset_index(drop=True)


def korean_table(scores: pd.DataFrame) -> pd.DataFrame:
    """지표 표를 읽기 좋게 바꾼다: 모델 이름과 열 이름은 한글로, 비율 지표(WAPE, 치우침)는 %로."""
    shown = scores.copy()
    if "model" in shown:
        shown["model"] = shown["model"].map(MODEL_LABELS)
    for column in PERCENT_COLUMNS:
        if column in shown:
            shown[column] = shown[column] * 100
    return shown.rename(columns=KOREAN_NAMES)


def tidy_axis(axis, zero_line: bool = False):
    """그림 축을 조용하게: 위·오른쪽 테두리를 없애고 가로 눈금선을 옅은 실선으로 둔다."""
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    axis.set_axisbelow(True)
    if zero_line:
        axis.axhline(0, color="#898781", linewidth=0.8)


def grouped_bars(axis, values: pd.DataFrame, colors: list[str], bar_width: float = 0.36):
    """묶음 막대: values의 줄이 x축 항목, 열이 계열(범례)이다. 막대 사이는 흰 틈으로 나눈다."""
    positions = np.arange(len(values))
    offsets = (np.arange(values.shape[1]) - (values.shape[1] - 1) / 2) * bar_width
    for series, offset, color in zip(values.columns, offsets, colors):
        axis.bar(positions + offset, values[series], width=bar_width, color=color, edgecolor="white", linewidth=1.5, label=series)
    axis.set_xticks(positions, values.index)
    tidy_axis(axis, zero_line=bool((values.to_numpy() < 0).any()))


def goal_line(axis, value: float, label: str):
    """목표 값에 가로 점선을 긋고, 막대와 겹치지 않게 왼쪽에 자리를 내어 이름을 적는다."""
    left, right = axis.get_xlim()
    axis.set_xlim(left - 0.55, right)
    axis.axhline(value, color="#52514e", linewidth=1, linestyle="--")
    axis.annotate(label, xy=(left - 0.5, value), xytext=(0, 3), textcoords="offset points", fontsize=8, color="#52514e")


def diverging_colormap():
    """줄어듦(빨강) ← 변화 없음(회색) → 늘어남(파랑) 색 단계."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("red_gray_blue", DIVERGING_COLORS)


def effect_heatmap(axis, effect_grid: pd.DataFrame, supported_grid: pd.DataFrame, limit: float):
    """칸마다의 효과(%)를 색으로 그린다. effect_grid의 줄이 세로축, 열이 가로축이다.

    색은 −limit(빨강) ~ 0(회색) ~ +limit(파랑). supported_grid가 False인 칸에는 ×를 찍는다. 반환: 색 막대에 넘길 그림 객체.
    """
    image = axis.imshow(effect_grid.to_numpy(float), cmap=diverging_colormap(), vmin=-limit, vmax=limit, aspect="auto")
    rows_without, columns_without = np.where(~supported_grid.to_numpy(bool))
    axis.scatter(columns_without, rows_without, marker="x", color="#0b0b0b", s=24, linewidths=0.9)
    axis.set_yticks(range(effect_grid.shape[0]), effect_grid.index)
    axis.set_xticks(range(effect_grid.shape[1]), effect_grid.columns, rotation=45, ha="right")
    axis.set_xticks(np.arange(-0.5, effect_grid.shape[1]), minor=True)      # 칸 사이를 흰 틈으로 나눈다
    axis.set_yticks(np.arange(-0.5, effect_grid.shape[0]), minor=True)
    axis.grid(which="minor", color="white", linewidth=1.5)
    axis.tick_params(which="both", length=0)
    axis.spines[:].set_visible(False)
    return image


# ==============================================================================================================
# 11. 웹페이지에 보여 줄 표 (14 노트북에서 analysis.web_data가 부른다)
# ==============================================================================================================
# 웹 표의 이름 → (결과 폴더의 키, 파일 이름). 폴더 키는 analysis.RESULT_DIRS의 키다 (evaluation = 09 노트북, sensitivity = 11 노트북)
WEB_RESULT_FILES = {
    "model_scores": ("evaluation", "model_summary.csv"),
    "weather_contribution": ("sensitivity", "weather_contribution.csv"),
    "holdout_scores": ("sensitivity", "holdout_vs_cv.csv"),
}


def web_tables(cfg: dict, read_result) -> dict:
    """웹페이지(탭 3의 성능 표, 탭 5의 5·6절)에 보여 줄 표 세 개와, 설명 글에 쓰는 값.

    read_result(폴더 키, 파일 이름)은 노트북 결과 파일을 표로 읽어 주는 함수다 (analysis.web_data가 넘긴다).
    - model_scores          자료 × 모델의 예측 성능 (09 노트북). HGAM은 팀원이 R로 돌린 값
    - weather_contribution  자료 × 모델의 날씨 기여 (11 노트북 1절)
    - holdout_scores        모델마다 보간 성능과 떼어 둔 해 성능 (11 노트북 2절)
    - meta                  겹 수, 목표 WAPE, 떼어 둔 해 같은 설정값
    화면 규칙에 맞춰 WAPE와 치우침은 %로 바꾸고, 모델 이름은 화면에 보이는 이름으로 바꾼다.
    """
    def shown_model(frame: pd.DataFrame) -> pd.DataFrame:
        """모델 이름을 화면 이름으로 바꾸고, 기준 모델인지와 팀원이 R로 돌린 값인지 표시한다."""
        shown = pd.DataFrame({"data": frame["data"], "model": frame["model"].map(MODEL_LABELS)})
        shown["is_baseline"] = frame["model"].eq("baseline").to_numpy()
        if "source" in frame:
            shown["source"] = frame["source"]
            shown["from_team_r"] = frame["source"].eq(SOURCE_TEAM_R).to_numpy()
        return shown

    scores = read_result(*WEB_RESULT_FILES["model_scores"])
    model_scores = shown_model(scores)
    model_scores["wape"] = scores["WAPE"] * 100
    model_scores["log_mae"] = scores["log_MAE"]
    model_scores["r2_log"] = scores["R2_log"]
    model_scores["wape_event"] = scores["WAPE_event"] * 100

    contribution = read_result(*WEB_RESULT_FILES["weather_contribution"])
    weather_contribution = shown_model(contribution)
    weather_contribution["wape"] = contribution["WAPE"] * 100
    weather_contribution["wape_without"] = contribution["WAPE_without"] * 100
    weather_contribution["contribution_pp"] = contribution["contribution_pp"]
    weather_contribution["contribution_event_pp"] = contribution["contribution_event_pp"]

    side = read_result(*WEB_RESULT_FILES["holdout_scores"])
    holdout_scores = shown_model(side)
    holdout_scores["wape_cv"] = side["WAPE_cv"] * 100
    holdout_scores["wape_holdout"] = side["WAPE_holdout"] * 100
    holdout_scores["change_pp"] = side["WAPE_change_pp"]
    holdout_scores["log_mae_cv"] = side["log_MAE_cv"]
    holdout_scores["log_mae_holdout"] = side["log_MAE_holdout"]
    holdout_scores["bias_holdout"] = side["bias_holdout"] * 100

    holdout_years = common.get(cfg, "gyeonggi.period.holdout")
    meta = {
        "datasets": dataset_names(cfg),
        "n_folds": common.get(cfg, "modeling.cv.n_folds"),
        "wape_goal": common.get(cfg, "modeling.wape_goal") * 100,
        "holdout_dataset": common.get(cfg, "modeling.holdout_dataset"),
        "holdout_train_years": list(holdout_years["train_years"]),
        "holdout_test_years": list(holdout_years["test_years"]),
    }
    return {"model_scores": model_scores, "weather_contribution": weather_contribution,
            "holdout_scores": holdout_scores, "meta": meta}
