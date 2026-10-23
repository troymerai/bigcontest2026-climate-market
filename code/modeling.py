"""팀 모델링: 업종별 HGAM으로 날씨 효과를 재고, 같은 구조로 예측 성능을 비교한다 (노트북 08·09·10이 부르고, 12~15는 저장한 HGAM을 읽는다).

팀이 R로 쓴 코드를 파이썬으로 옮긴 것이다. 원래 R 코드와 팀원이 R로 돌린 결과표는 docs/team_modeling/ 에 있다.
- 업종별 모델 (docs/team_modeling/업종별_모델/, 2026-10-22에 받음): 이 파일의 본문.
  industry_models.R = 업종마다 HGAM 하나(효과, 주 단위 블록 부트스트랩 구간), industry_cv.R = 업종마다 기준·HGAM·XGBoost·LightGBM의 5겹 비교
- Modeling_2 1.1: 경기 2025년 떼어 두기 (holdout_predict). 기본 모델링 1.2(자료마다 모델 하나)는 2026-10-23에 업종별 비교로 바꿨다

HGAM (업종마다 하나, 10개 지역이 다 들어간다)
  log(1 + 매출) = 지역×연도×월 + 지역×요일 + 지역별 공휴일·추석 연휴·월말
                  + f(일최고기온) + g(log(1 + 일강수량))              업종 공통 곡선
                  + f_지역(일최고기온) + g_지역(log(1 + 일강수량))      지역별 곡선 차이 (지역끼리 더하면 0)
  R의 mgcv와 같은 것이 파이썬에 없어 직접 짰다(파이썬 근사). 곡선 기저는 thin plate regression spline(mgcv의 bs = "tp"),
  지역별 차이는 mgcv의 bs = "sz"와 같은 짜임(지역마다 같은 기저, 지역끼리 계수의 합 0, 지역마다 벌점 하나), 곡선의 부드러움은 REML로 고른다.
  mgcv의 bam(discrete = TRUE)과 계산 방법이 달라 값이 조금 다르다. 팀원 R 결과가 기준 결과이고, 차이는 08·09 노트북에 표로 둔다.

정의값(업종, 겹 수, 난수 씨앗, 입력 열, 트리 설정, HGAM의 기저 크기·부트스트랩·시나리오)은 settings.md의 modeling 절에서 읽는다.
09·10 노트북이 저장한 결과를 웹페이지 표로 바꾸는 함수(web_tables)는 13 노트북에서 analysis.web_data가 부른다.
"""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd
from scipy import linalg, optimize

import common

TARGET = "log_amount"                    # 출력 Y: log(1 + 그날 그 지역 그 업종 결제금액)
CELL_KEYS = ["region", "industry"]       # 칸 = 지역 × 업종
SCALED = "_z"                            # 스케일링한 열 이름 뒤에 붙는 말 (예: trend_z)

# 모델 이름 (코드 이름 → 화면에 보이는 이름). 모두 이 파일(파이썬)로 돌린다. 효과는 HGAM 하나에서 낸다
MODEL_LABELS = {
    "baseline": "기준 (지역 × 요일 평균)",
    "linear": "다중선형회귀 (칸별)",
    "hgam": "HGAM",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
}
PYTHON_MODELS = ["baseline", "linear", "hgam", "xgboost", "lightgbm"]
HOLDOUT_MODELS = ["baseline", "linear", "xgboost", "lightgbm"]   # HGAM은 지역×연도×월 항이 있어 학습에 없는 해를 예측할 수 없다
SOURCE_PYTHON = "이 노트북 (파이썬)"
SOURCE_TEAM_R = "팀원 실행 결과 (R)"

# 팀원 R 결과표(업종별 모델)의 이름 → 이 파일의 이름
TEAM_MODEL_NAMES = {"기준": "baseline", "HGAM": "hgam", "XGBoost": "xgboost", "LightGBM": "lightgbm"}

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
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7b"]  # 파랑, 주황, 초록
SHADE_LIGHT, SHADE_DARK = "#86b6ef", "#184f95"    # 같은 대상을 두 조건으로 비교할 때: 옅은 파랑, 짙은 파랑
DIVERGING_COLORS = ["#e34948", "#f0efec", "#2a78d6"]   # 줄어듦(빨강) ← 변화 없음(회색) → 늘어남(파랑)
GRID_COLOR = "#e1e0d9"
MUTED_COLOR = "#898781"


# ==============================================================================================================
# 1. 자료 읽기와 입력 열
# ==============================================================================================================
def dataset_names(cfg: dict) -> list[str]:
    """자료 이름 (강남·춘천, 경기). 두 자료는 집계 기준이 달라 성능을 따로 낸다."""
    return list(common.get(cfg, "modeling.datasets"))


def analysis_industries(cfg: dict, table: pd.DataFrame) -> list[str]:
    """분석에 쓰는 공통 업종: 팀 공유 표의 업종에서 modeling.excluded_industries를 뺀 것 (2026-10-23부터 13개)."""
    excluded = set(common.get(cfg, "modeling.excluded_industries"))
    present = set(table["industry"])
    assert excluded <= present, f"팀 공유 표에 없는 업종을 빼라고 했다: {sorted(excluded - present)}"
    return sorted(present - excluded)


def input_columns(cfg: dict, input_set: str = "base") -> dict:
    """모델 입력 열 이름.

    input_set
    - "base": 기본 입력 (교차검증의 다중선형회귀·트리 모델)
    - "with_chuseok_days": Modeling_2 1.1의 기본 입력(F0). 추석 당일 전후 3일을 날마다 따로 표시한 열 3개가 더 있다 (경기 떼어 두기)
    """
    inputs = common.get(cfg, "modeling.inputs")
    binary_key = {"base": "binary", "with_chuseok_days": "binary_with_chuseok_days"}[input_set]
    return {
        "categorical": list(inputs["categorical"]),
        "binary": list(inputs[binary_key]),
        "calendar": list(inputs["calendar_continuous"]),
        "weather": list(inputs["weather_continuous"]),
    }


def load_table(cfg: dict, all_industries: bool = False) -> pd.DataFrame:
    """팀 공유 표(지역 × 공통 업종 × 날)를 읽고 모델이 쓰는 열을 더한다. 한 행 = 지역 × 업종 × 날.

    all_industries가 False면 분석 업종(modeling.excluded_industries를 뺀 13개)만 남긴다.
    True는 팀 공유 표의 17개 업종 그대로다 (팀원 R 결과와 같은 자료로 대조할 때만 쓴다).
    """
    path = common.paths()["results_dir"] / common.get(cfg, "modeling.table")
    if not path.exists():
        raise FileNotFoundError(
            f"{common.rel(path)} 가 없습니다. 먼저 팀 공유 표를 만드세요: python code/team_tables/make_team_tables.py"
        )
    table = pd.read_parquet(path)
    table = table[table["cell_used"].eq(1)].copy()
    if not all_industries:
        table = table[table["industry"].isin(analysis_industries(cfg, table))].copy()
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

    # 행 순서는 팀 공유 표 그대로 (강남·춘천 → 경기, 그 안에서 지역 → 업종 → 날짜). 겹을 나눌 때 날짜가 처음 나오는 순서가 R 코드와 같다
    return table.reset_index(drop=True)


def category_levels(rows: pd.DataFrame, columns: dict) -> dict:
    """범주형 입력마다 값의 목록 (정렬한 순서). 학습과 시험에서 같은 목록을 쓴다."""
    return {column: sorted(rows[column].unique()) for column in columns["categorical"]}


def input_spec_table(cfg: dict) -> pd.DataFrame:
    """입력 X와 출력 Y의 명세표 (역할, 뜻, 유형, 스케일링, 열 이름). HGAM의 날씨 곡선은 원래 단위(℃, mm) 그대로 넣는다."""
    columns = input_columns(cfg, "base")
    scaling = "z-점수 (다중선형회귀·트리 모델. HGAM은 원래 단위)"
    rows = [{"역할": "Y", "열": TARGET, "유형": "연속형", "스케일링": "없음"}]
    rows += [{"역할": "X", "열": name, "유형": "범주형", "스케일링": "-"} for name in columns["categorical"]]
    rows += [{"역할": "X", "열": name, "유형": "이진형 (0/1)", "스케일링": "-"} for name in columns["binary"]]
    rows += [{"역할": "X", "열": name, "유형": "연속형", "스케일링": scaling} for name in columns["calendar"]]
    rows += [{"역할": "X (날씨)", "열": name, "유형": "연속형", "스케일링": scaling} for name in columns["weather"]]
    spec = pd.DataFrame(rows)
    spec.insert(1, "뜻", spec["열"].map(INPUT_MEANINGS))
    return spec[["역할", "뜻", "유형", "스케일링", "열"]]


# ==============================================================================================================
# 2. 겹 나누기: 연도 × 월 층화, 날짜 단위 (팀원 industry_cv.R과 같은 규칙)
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
    """날짜마다 겹 번호(1~n_folds)를 붙인다. 반환: date, year, month, fold.

    - 같은 날짜의 모든 지역·업종은 같은 겹에 들어간다 (강남·춘천과 경기의 2025년 같은 날도 같은 겹).
    - 날짜가 표에 처음 나오는 순서대로 난수를 하나씩 붙이고, 층(연도 × 월) 안에서 난수 순으로 줄을 세워 1, 2, …, n_folds를 돌아가며 붙인다.
      그래서 겹마다 모든 연도·월의 날짜 수가 거의 같다 (팀원 industry_cv.R의 겹과 같은 규칙).
    """
    cv = common.get(cfg, "modeling.cv")
    strata = list(cv["strata"])
    dates = table[["date"] + strata].drop_duplicates("date").reset_index(drop=True)      # 처음 나오는 순서 그대로
    dates["random"] = RUniformStream(cv["seed"]).draw(len(dates))
    dates = dates.sort_values(strata + ["random"], kind="stable").reset_index(drop=True)
    dates["fold"] = dates.groupby(strata).cumcount() % cv["n_folds"] + 1
    return dates.drop(columns="random").sort_values("date").reset_index(drop=True)


def fold_month_counts(folds: pd.DataFrame) -> pd.DataFrame:
    """연도 × 월 × 겹마다 날짜 수 (겹이 달마다 고르게 나뉘었는지 확인용. 팀원 결과표 fold_check.csv와 같은 모양)."""
    return folds.pivot_table(index=["year", "month"], columns="fold", values="date", aggfunc="count")


# ==============================================================================================================
# 3. 스케일링: 평균과 표준편차를 학습 자료로만 계산해 학습·시험에 똑같이 적용 (다중선형회귀·트리 모델)
# ==============================================================================================================
def fit_scaler(train: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """연속형 입력마다 학습 자료의 평균과 표준편차. 반환: var, mean, sd."""
    rows = []
    for column in columns:
        standard_deviation = train[column].std(ddof=1)
        if not np.isfinite(standard_deviation) or standard_deviation == 0:
            standard_deviation = 1.0                      # 값이 하나뿐인 열(강남·춘천의 연도)은 나누지 않는다
        rows.append({"var": column, "mean": train[column].mean(), "sd": standard_deviation})
    return pd.DataFrame(rows, columns=["var", "mean", "sd"])


def apply_scaler(rows: pd.DataFrame, scaler: pd.DataFrame) -> pd.DataFrame:
    """z-점수 = (값 − 학습 평균) / 학습 표준편차 를 <열 이름>_z 열로 더한다. scaler가 비어 있으면(HGAM) 그대로 돌려준다."""
    if scaler.empty:
        return rows
    scaled = rows.copy()
    for entry in scaler.itertuples():
        scaled[entry.var + SCALED] = (scaled[entry.var] - entry.mean) / entry.sd
    return scaled


def varying_continuous(train: pd.DataFrame, columns: dict, use_weather: bool) -> list[str]:
    """모델에 넣는 연속형 입력(스케일링한 열). 학습 자료에서 값이 하나뿐인 열(강남·춘천의 연도)은 뺀다."""
    names = columns["calendar"] + (columns["weather"] if use_weather else [])
    return [name + SCALED for name in names if train[name].nunique() > 1]


# ==============================================================================================================
# 4. 비교 모델 (fit = 학습, predict = 예측). 업종마다 따로 맞춘다. 기준 모델만 지역과 요일만 쓴다
# ==============================================================================================================
class BaselineModel:
    """기준: 칸(지역 × 업종) × 요일의 학습 평균. 아무 모델도 없을 때의 기준선이다."""

    def fit(self, train: pd.DataFrame):
        self.cell_dow_mean = train.groupby(["cell", "dow"])[TARGET].mean()
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        keys = pd.MultiIndex.from_frame(rows[["cell", "dow"]])
        return self.cell_dow_mean.reindex(keys).to_numpy()


def independent_columns(design: np.ndarray, tolerance: float = 1e-7) -> list[int]:
    """앞 열들의 조합으로 만들어지는 열을 뺀 열 번호. R의 lm이 겹치는 열을 빼는 규칙(앞에서부터, 허용오차 1e-7)과 같다."""
    kept = []
    basis = np.zeros(design.shape)                        # 남긴 열을 서로 직교하게 만든 것 (앞의 len(kept)개 열만 쓴다)
    for index in range(design.shape[1]):
        column = design[:, index].astype(float)
        norm = np.linalg.norm(column)
        residual = column.copy()
        used = basis[:, :len(kept)]
        for _ in range(2):                                # 두 번 빼서 계산 오차를 줄인다
            residual = residual - used @ (used.T @ residual)
        residual_norm = np.linalg.norm(residual)
        if norm == 0 or residual_norm < tolerance * norm:
            continue
        basis[:, len(kept)] = residual / residual_norm
        kept.append(index)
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


# ==============================================================================================================
# 5. HGAM: 업종 하나의 모형 (팀원 industry_models.R의 FORM을 파이썬으로 옮긴 근사)
#   달력 항(지역×연도×월, 지역×요일, 지역별 공휴일·추석 연휴·월말)은 벌점 없는 더미이고,
#   날씨는 업종 공통 곡선 f, g와 지역별 차이 f_지역, g_지역이다. 곡선의 부드러움(벌점의 크기 λ)은 REML로 고른다.
# ==============================================================================================================
class ThinPlateBasis:
    """1차원 thin plate regression spline 기저 (mgcv의 bs = "tp", 2차 도함수 벌점).

    기저 함수 k개 = 휘는 함수 k − 2개 + 직선 + 상수. 매듭은 학습 자료의 서로 다른 값 전부다.
    휘는 함수는 매듭 사이 거리의 세제곱(η(r) = r³ / 12)으로 만든 행렬의 고윳값이 큰 쪽 k개 방향에서, 직선·상수와 겹치지 않는 부분이다 (Wood 2003).
    """

    def __init__(self, values: np.ndarray, k: int):
        knots = np.unique(np.asarray(values, float))
        self.shift = float(knots.mean())
        self.knots = knots - self.shift
        distance = np.abs(self.knots[:, None] - self.knots[None, :])
        eigenvalues, eigenvectors = np.linalg.eigh(distance ** 3 / 12.0)
        largest = np.argsort(-np.abs(eigenvalues))[:k]
        top_vectors = eigenvectors[:, largest]
        top_values = eigenvalues[largest]
        polynomial = np.column_stack([np.ones_like(self.knots), self.knots])
        q_matrix, _ = np.linalg.qr(top_vectors.T @ polynomial, mode="complete")
        not_polynomial = q_matrix[:, 2:]                                    # 직선·상수와 겹치지 않는 방향 (k − 2개)
        self.knot_weights = top_vectors @ not_polynomial                    # [매듭, 휘는 함수]
        penalty = not_polynomial.T @ np.diag(top_values) @ not_polynomial
        penalty = (penalty + penalty.T) / 2
        penalty_values, penalty_vectors = np.linalg.eigh(penalty)
        self.min_penalty_eigenvalue = float(penalty_values.min())
        self.wiggly_penalty = (penalty_vectors * np.clip(penalty_values, 0, None)) @ penalty_vectors.T
        self.n_wiggly = k - 2
        # 기저 함수마다 학습 자료에서의 표준편차로 나눈다 (휘는 함수는 값이 10⁴쯤, 더미는 1이라 계산이 흔들리지 않게). 같은 함수 공간이라 적합값은 같다
        raw = self._raw_columns(values)
        spread = raw.std(axis=0)
        self.column_scale = 1.0 / np.where(spread > 0, spread, 1.0)

    def _raw_columns(self, values) -> np.ndarray:
        x = np.asarray(values, float) - self.shift
        wiggly = (np.abs(x[:, None] - self.knots[None, :]) ** 3 / 12.0) @ self.knot_weights
        return np.column_stack([wiggly, x])

    def wiggly_and_linear(self, values) -> np.ndarray:
        """[행, 휘는 함수 k − 2개 + 직선 1개] (열마다 크기를 맞춤). 상수는 넣지 않는다 (달력 항과 겹치므로)."""
        return self._raw_columns(values) * self.column_scale[None, :]

    def penalty_matrix(self) -> np.ndarray:
        """wiggly_and_linear의 열에 대한 벌점 행렬 (직선에는 벌점이 없다). 열의 크기를 맞춘 만큼 같이 바꾼다."""
        size = self.n_wiggly + 1
        penalty = np.zeros((size, size))
        penalty[:self.n_wiggly, :self.n_wiggly] = self.wiggly_penalty
        return penalty * self.column_scale[:, None] * self.column_scale[None, :]


def sum_to_zero_contrast(n_levels: int) -> np.ndarray:
    """[수준, 수준 − 1] 직교 대비. 열끼리 직교하고 모든 열이 1과 직교한다 (수준끼리 계수를 더하면 0이 되게 하는 짜임)."""
    q_matrix, _ = np.linalg.qr(np.ones((n_levels, 1)), mode="complete")
    return q_matrix[:, 1:]


class IndustryHGAM:
    """업종 하나의 HGAM. fit(rows)로 맞추고 predict(rows)로 log(1 + 매출)을 예측한다.

    settings = settings.md modeling.hgam. use_weather가 False면 날씨 곡선 없이 달력 항만 둔 다중선형회귀다
    (팀원 industry_cv.R의 "날씨 제외 버전"). extra_smooths = [(열 이름, 기저 크기)]는 업종 공통 곡선을 더 넣을 때 쓴다 (14 노트북의 순피해).
    """

    def __init__(self, settings: dict, use_weather: bool = True, extra_smooths: tuple = ()):
        self.settings = settings
        self.use_weather = use_weather
        self.extra_smooths = list(extra_smooths)

    # ---- 설계 행렬 ------------------------------------------------------------------------------------------
    def _calendar_columns(self, rows: pd.DataFrame) -> np.ndarray:
        """달력 항: 절편, 지역×연도×월(첫 값 뺌), 지역×요일(요일 0 뺌), 지역 × 공휴일·추석 연휴·월말."""
        region_year_month = list(zip(rows["region"], rows["year"], rows["month"]))
        unknown = set(region_year_month) - set(self.region_year_month_levels)
        assert not unknown, f"학습에 없던 지역×연도×월이다 (HGAM은 학습한 해·달만 예측한다): {sorted(unknown)[:3]}"
        position = {level: index for index, level in enumerate(self.region_year_month_levels)}
        parts = [np.ones((len(rows), 1))]
        month_index = np.array([position[level] for level in region_year_month])
        month_dummies = np.zeros((len(rows), len(self.region_year_month_levels)))
        month_dummies[np.arange(len(rows)), month_index] = 1.0
        parts.append(month_dummies[:, 1:])
        region = rows["region"].to_numpy()
        dow = rows["dow"].to_numpy()
        for region_name in self.regions:
            in_region = region == region_name
            for day in range(1, 7):
                parts.append((in_region & (dow == day)).astype(float)[:, None])
        for flag in self.settings["region_flags"]:
            flag_values = rows[flag].to_numpy(float)
            for region_name in self.regions:
                parts.append(((region == region_name) * flag_values)[:, None])
        return np.hstack(parts)

    def _weather_columns(self, rows: pd.DataFrame) -> np.ndarray:
        """날씨 곡선의 열: 업종 공통 곡선(학습 자료 평균을 뺀 것)과 지역별 차이."""
        parts = []
        for variable, basis in self.main_bases.items():
            parts.append(basis.wiggly_and_linear(rows[variable]) - self.main_means[variable])
        region_position = {name: index for index, name in enumerate(self.regions)}
        contrast_rows = self.region_contrast[rows["region"].map(region_position).to_numpy()]     # [행, 수준 − 1]
        for variable, basis in self.region_bases.items():
            base = basis.wiggly_and_linear(rows[variable])                                     # [행, 기저]
            parts.append((contrast_rows[:, :, None] * base[:, None, :]).reshape(len(rows), -1))
        if not parts:
            return np.zeros((len(rows), 0))
        return np.hstack(parts)

    def design(self, rows: pd.DataFrame) -> np.ndarray:
        calendar = self._calendar_columns(rows)[:, self.calendar_kept]
        return np.hstack([calendar, self._weather_columns(rows)])

    def _set_up(self, rows: pd.DataFrame):
        """학습 자료로 수준 목록, 곡선 기저, 벌점을 정한다."""
        self.regions = sorted(rows["region"].unique())
        self.region_year_month_levels = sorted(set(zip(rows["region"], rows["year"], rows["month"])))
        self.region_contrast = sum_to_zero_contrast(len(self.regions))
        main_k = dict(self.settings["main_k"]) if self.use_weather else {}
        main_k.update(dict(self.extra_smooths))
        region_k = dict(self.settings["region_k"]) if self.use_weather else {}
        self.main_bases = {variable: ThinPlateBasis(rows[variable], k) for variable, k in main_k.items()}
        self.main_means = {variable: basis.wiggly_and_linear(rows[variable]).mean(axis=0) for variable, basis in self.main_bases.items()}
        self.region_bases = {variable: ThinPlateBasis(rows[variable], k) for variable, k in region_k.items()}
        calendar = self._calendar_columns(rows)
        self.calendar_kept = independent_columns(calendar)                 # 다른 달력 항과 겹치는 열은 뺀다 (R의 lm과 같은 규칙)
        n_calendar = len(self.calendar_kept)
        # 벌점: (열 위치, 벌점 행렬, 계산용 정보). 공통 곡선은 곡선마다 하나, 지역별 차이는 지역마다 하나 (mgcv의 sz와 같음)
        self.penalties = []
        start = n_calendar
        for variable, basis in self.main_bases.items():
            size = basis.n_wiggly + 1
            self.penalties.append({"term": f"s({variable})", "columns": np.arange(start, start + size), "matrix": basis.penalty_matrix(),
                                   "rank": basis.n_wiggly, "kind": "main"})
            start += size
        self.region_terms = []
        n_levels = len(self.regions)
        for variable, basis in self.region_bases.items():
            size = (n_levels - 1) * (basis.n_wiggly + 1)
            columns = np.arange(start, start + size)
            first_penalty = len(self.penalties)
            for level in range(n_levels):
                contrast_row = self.region_contrast[level]
                matrix = np.kron(np.outer(contrast_row, contrast_row), basis.penalty_matrix())
                self.penalties.append({"term": f"s({variable}, 지역)", "columns": columns, "matrix": matrix, "rank": None, "kind": "region",
                                       "level": level})
            self.region_terms.append({"columns": columns, "penalty_index": np.arange(first_penalty, len(self.penalties)),
                                      "base_rank": basis.n_wiggly})
            start += size
        self.n_columns = start
        self.weather_columns = np.arange(n_calendar, start)

    def _scale_penalties(self, cross_product: np.ndarray):
        """벌점 행렬의 크기를 그 열의 XᵀX 크기에 맞춘다 (λ = 1이 알맞은 출발점이 되게. mgcv의 벌점 크기 맞춤과 같은 뜻)."""
        by_term = {}
        for penalty in self.penalties:
            by_term.setdefault(penalty["term"], []).append(penalty)
        for group in by_term.values():
            columns = group[0]["columns"]
            data_size = np.linalg.norm(cross_product[np.ix_(columns, columns)])
            penalty_size = np.linalg.norm(sum(penalty["matrix"] for penalty in group))
            for penalty in group:
                penalty["matrix"] = penalty["matrix"] * (data_size / penalty_size)

    def _penalty_sum(self, lambdas: np.ndarray) -> np.ndarray:
        total = np.zeros((self.n_columns, self.n_columns))
        for weight, penalty in zip(lambdas, self.penalties):
            columns = penalty["columns"]
            total[np.ix_(columns, columns)] += weight * penalty["matrix"]
        return total

    def _log_det_penalty(self, lambdas: np.ndarray) -> tuple[float, np.ndarray]:
        """log|S_λ|₊ (벌점이 걸린 부분의 행렬식)와 log λ마다의 미분. 공통 곡선은 rank × log λ,
        지역별 차이는 base_rank × log det(Cᵀ Λ C) (C = 지역 대비, Λ = 지역마다 λ의 대각 행렬)."""
        value = 0.0
        gradient = np.zeros(len(lambdas))
        for index, penalty in enumerate(self.penalties):
            if penalty["kind"] == "main":
                value += penalty["rank"] * np.log(lambdas[index])
                gradient[index] = penalty["rank"]
        for term in self.region_terms:
            level_lambdas = lambdas[term["penalty_index"]]
            mixed = self.region_contrast.T @ (level_lambdas[:, None] * self.region_contrast)
            sign, log_det = np.linalg.slogdet(mixed)
            value += term["base_rank"] * log_det
            mixed_inverse = np.linalg.inv(mixed)
            leverage = np.einsum("ij,jk,ik->i", self.region_contrast, mixed_inverse, self.region_contrast)
            gradient[term["penalty_index"]] = term["base_rank"] * level_lambdas * leverage
        return value, gradient

    def _reml(self, log_lambdas: np.ndarray, cross_product, cross_target, target_square, n_rows, n_unpenalized):
        """제한 최대가능도(REML) 기준값과 log λ마다의 미분 (척도 φ는 식으로 풀어 넣음). 작을수록 좋다."""
        lambdas = np.exp(log_lambdas)
        penalty_total = self._penalty_sum(lambdas)
        system = cross_product + penalty_total
        try:
            factor = linalg.cho_factor(system, lower=False, check_finite=False)
        except linalg.LinAlgError:
            return 1e30, np.zeros_like(log_lambdas)
        beta = linalg.cho_solve(factor, cross_target, check_finite=False)
        residual_square = target_square - 2 * beta @ cross_target + beta @ cross_product @ beta
        penalty_value = beta @ penalty_total @ beta
        deviance = residual_square + penalty_value
        log_det_system = 2 * np.sum(np.log(np.diag(factor[0])))
        log_det_penalty, log_det_gradient = self._log_det_penalty(lambdas)
        residual_df = n_rows - n_unpenalized
        criterion = 0.5 * residual_df * np.log(deviance) + 0.5 * log_det_system - 0.5 * log_det_penalty
        weather = self.weather_columns
        identity_part = np.zeros((self.n_columns, len(weather)))
        identity_part[weather, np.arange(len(weather))] = 1.0
        inverse_columns = linalg.cho_solve(factor, identity_part, check_finite=False)          # A⁻¹의 날씨 열
        inverse_weather = inverse_columns[weather]
        position = {column: index for index, column in enumerate(weather)}
        gradient = np.zeros_like(log_lambdas)
        for index, penalty in enumerate(self.penalties):
            columns = penalty["columns"]
            local = [position[column] for column in columns]
            beta_part = beta[columns]
            quadratic = beta_part @ penalty["matrix"] @ beta_part
            trace = np.sum(inverse_weather[np.ix_(local, local)] * penalty["matrix"])
            gradient[index] = (0.5 * residual_df * lambdas[index] * quadratic / deviance
                               + 0.5 * lambdas[index] * trace - 0.5 * log_det_gradient[index])
        return criterion, gradient

    # ---- 맞추기와 예측 --------------------------------------------------------------------------------------
    def fit(self, rows: pd.DataFrame, lambdas: np.ndarray | None = None):
        """rows로 맞춘다. lambdas를 주면 REML로 고르지 않고 그 값을 쓴다."""
        self._set_up(rows)
        design = self.design(rows)
        target = rows[TARGET].to_numpy(float)
        cross_product = design.T @ design
        cross_target = design.T @ target
        target_square = float(target @ target)
        self._scale_penalties(cross_product)
        n_penalized = sum(penalty["rank"] for penalty in self.penalties if penalty["kind"] == "main")
        n_penalized += sum((len(self.regions) - 1) * term["base_rank"] for term in self.region_terms)
        n_unpenalized = self.n_columns - n_penalized
        if not self.penalties:
            self.lambdas = np.zeros(0)
        elif lambdas is not None:
            self.lambdas = np.asarray(lambdas, float)
        else:
            bound = self.settings["log_lambda_bounds"]
            result = optimize.minimize(self._reml, np.zeros(len(self.penalties)), jac=True, method="L-BFGS-B",
                                       args=(cross_product, cross_target, target_square, len(rows), n_unpenalized),
                                       bounds=[tuple(bound)] * len(self.penalties), options={"maxiter": 500})
            self.lambdas = np.exp(result.x)
            self.reml_converged = bool(result.success)
        system = cross_product + self._penalty_sum(self.lambdas)
        factor = linalg.cho_factor(system, check_finite=False)
        self.coefficients = linalg.cho_solve(factor, cross_target, check_finite=False)
        fitted = design @ self.coefficients
        residuals = target - fitted
        hat_trace = np.trace(linalg.cho_solve(factor, cross_product, check_finite=False))
        n_rows = len(rows)
        self.fit_summary = {
            "n": n_rows,
            "edf": float(hat_trace),
            "R2": float(1 - residuals.var(ddof=1) * (n_rows - 1) / (target.var(ddof=1) * (n_rows - hat_trace))),   # mgcv의 r.sq (자유도 보정)
            "dev_expl": float(1 - residuals @ residuals / np.sum((target - target.mean()) ** 2)),
            "resid_sd": float(residuals.std(ddof=1)),
        }
        return self

    def predict(self, rows: pd.DataFrame, coefficients: np.ndarray | None = None) -> np.ndarray:
        beta = self.coefficients if coefficients is None else coefficients
        return self.design(rows) @ beta

    def weather_part(self, rows: pd.DataFrame, coefficients: np.ndarray | None = None) -> np.ndarray:
        """날씨 곡선만의 몫 (공통 곡선 + 지역별 차이). 같은 지역·같은 날에서 날씨만 바꾼 두 예측의 차이는 이 값의 차이와 같다.
        coefficients가 [추출, 열] 2차원이면 [행, 추출]을 돌려준다."""
        beta = self.coefficients if coefficients is None else coefficients
        weather = self._weather_columns(rows)
        if np.ndim(beta) == 2:
            return weather @ beta[:, self.weather_columns].T
        return weather @ beta[self.weather_columns]

    def bootstrap(self, rows: pd.DataFrame, n_draws: int, seed: int) -> np.ndarray:
        """주 단위 블록 부트스트랩의 계수 추출값 [추출, 열]. 블록 = 그해 7월 1일부터 몇째 주(같은 주의 모든 지역이 한 블록).
        블록을 복원추출해 같은 λ로 다시 맞춘다 (팀원 R 코드처럼 부드러움은 원 적합값으로 고정). 곡선 기저는 원 자료의 것을 그대로 쓴다."""
        design = self.design(rows)
        target = rows[TARGET].to_numpy(float)
        block = week_blocks(rows)
        block_ids, block_of_row = np.unique(block, return_inverse=True)
        n_blocks = len(block_ids)
        cross_products = np.stack([design[block_of_row == b].T @ design[block_of_row == b] for b in range(n_blocks)])
        cross_targets = np.stack([design[block_of_row == b].T @ target[block_of_row == b] for b in range(n_blocks)])
        penalty_total = self._penalty_sum(self.lambdas)
        # 뽑히지 않은 지역×연도×월은 자료가 없어 계수가 정해지지 않는다. 달력 열에 아주 작은 능선을 두어 0으로 둔다 (날씨 곡선에는 영향 없음)
        ridge = np.zeros(self.n_columns)
        n_calendar = len(self.calendar_kept)
        ridge[:n_calendar] = self.settings["bootstrap"]["calendar_ridge"] * np.mean(np.diag(cross_products.sum(axis=0))[:n_calendar])
        generator = np.random.default_rng(seed)
        draws = np.empty((n_draws, self.n_columns))
        for draw in range(n_draws):
            counts = np.bincount(generator.integers(0, n_blocks, size=n_blocks), minlength=n_blocks).astype(float)
            system = np.tensordot(counts, cross_products, axes=1) + penalty_total + np.diag(ridge)
            factor = linalg.cho_factor(system, check_finite=False)
            draws[draw] = linalg.cho_solve(factor, counts @ cross_targets, check_finite=False)
        return draws


def week_blocks(rows: pd.DataFrame) -> np.ndarray:
    """부트스트랩 블록: '연도-그해 7월 1일부터 몇째 주'. 강남·춘천과 경기의 같은 주는 한 블록이다 (팀원 R 코드와 같음)."""
    july_first = pd.to_datetime(dict(year=rows["year"], month=7, day=1))
    week = (rows["date"] - july_first).dt.days // 7
    return (rows["year"].astype(str) + "-" + week.astype(str)).to_numpy()


class HGAMByIndustry:
    """업종마다 IndustryHGAM 하나. 다른 모델과 같이 fit(rows) / predict(rows)를 쓴다 (rows에 여러 업종이 섞여 있어도 된다).
    draws(업종 → [추출, 열])가 있으면 with_draw(b)가 추출값 b의 계수로 예측하는 같은 모양의 모형을 돌려준다."""

    def __init__(self, settings: dict, use_weather: bool = True, extra_smooths: tuple = ()):
        self.settings = settings
        self.use_weather = use_weather
        self.extra_smooths = tuple(extra_smooths)
        self.models: dict[str, IndustryHGAM] = {}
        self.draws: dict[str, np.ndarray] = {}
        self.draw_index: int | None = None

    def fit(self, rows: pd.DataFrame, log=None):
        for industry, industry_rows in rows.groupby("industry", sort=True):
            started = time.time()
            self.models[industry] = IndustryHGAM(self.settings, self.use_weather, self.extra_smooths).fit(industry_rows)
            if log is not None:
                log(f"  HGAM {industry}: {time.time() - started:.1f}초")
        return self

    def bootstrap(self, rows: pd.DataFrame, n_draws: int, seed: int, log=None):
        for position, (industry, industry_rows) in enumerate(rows.groupby("industry", sort=True)):
            started = time.time()
            self.draws[industry] = self.models[industry].bootstrap(industry_rows, n_draws, seed + position)
            if log is not None:
                log(f"  부트스트랩 {industry}: {time.time() - started:.1f}초")
        return self

    def _coefficients(self, industry: str):
        if self.draw_index is None:
            return None
        return self.draws[industry][self.draw_index]

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        prediction = np.full(len(rows), np.nan)
        industry_of_row = rows["industry"].to_numpy()
        for industry, industry_rows in rows.groupby("industry", sort=False):
            prediction[industry_of_row == industry] = self.models[industry].predict(industry_rows, self._coefficients(industry))
        return prediction

    def weather_part(self, rows: pd.DataFrame, all_draws: bool = False) -> np.ndarray:
        """날씨 곡선의 몫. all_draws가 True면 [행, 추출]."""
        n_draws = len(next(iter(self.draws.values()))) if all_draws else None
        out = np.full((len(rows), n_draws) if all_draws else len(rows), np.nan)
        industry_of_row = rows["industry"].to_numpy()
        for industry, industry_rows in rows.groupby("industry", sort=False):
            model = self.models[industry]
            coefficients = self.draws[industry] if all_draws else self._coefficients(industry)
            out[industry_of_row == industry] = model.weather_part(industry_rows, coefficients)
        return out

    def n_draws(self) -> int:
        return len(next(iter(self.draws.values()))) if self.draws else 0

    def with_draw(self, draw_index: int) -> "HGAMByIndustry":
        view = HGAMByIndustry(self.settings, self.use_weather, self.extra_smooths)
        view.models, view.draws, view.draw_index = self.models, self.draws, draw_index
        return view


def build_model(name: str, cfg: dict, columns: dict, use_weather: bool, levels: dict):
    """모델 이름으로 빈 모델을 만든다 (baseline, linear, hgam, xgboost, lightgbm)."""
    n_threads = common.get(cfg, "modeling.n_threads")
    if name == "baseline":
        return BaselineModel()
    if name == "linear":
        return LinearByCellModel(columns, use_weather, levels)
    if name == "hgam":
        return HGAMByIndustry(common.get(cfg, "modeling.hgam"), use_weather)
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
# 6. 교차검증: 업종마다, 겹을 하나씩 시험으로 빼고 나머지로 학습 (팀원 industry_cv.R과 같은 구조)
# ==============================================================================================================
def cross_validate(table: pd.DataFrame, folds: pd.DataFrame, cfg: dict, model_names: list[str], log=None
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """업종 × 겹마다 모델을 맞추고 시험 겹을 예측한다. 날씨를 넣은 것과 뺀 것을 함께 낸다 (기준 모델은 날씨를 쓰지 않아 한 번).

    스케일링(z-점수)은 학습 겹으로만 계산해 시험 겹에 적용한다 (HGAM은 원래 단위를 쓴다).
    반환: (겹 밖 예측, 학습·예측 시간). 겹 밖 예측의 한 행 = 모델 × 날씨 넣음/뺌 × 지역 × 업종 × 날.
    """
    columns = input_columns(cfg, "base")
    scaled_columns = columns["calendar"] + columns["weather"]
    n_folds = common.get(cfg, "modeling.cv.n_folds")
    predictions = []
    timings = []
    for industry, industry_rows in table.groupby("industry", sort=True):
        rows = industry_rows.merge(folds[["date", "fold"]], on="date", validate="many_to_one")
        levels = category_levels(rows, columns)
        for fold in range(1, n_folds + 1):
            train = rows[rows["fold"].ne(fold)]
            test = rows[rows["fold"].eq(fold)]
            scaler = fit_scaler(train, scaled_columns)
            train = apply_scaler(train, scaler)
            test = apply_scaler(test, scaler)
            for name in model_names:
                for use_weather in ([True] if name == "baseline" else [True, False]):
                    prediction, seconds, _ = fit_and_predict(name, cfg, columns, use_weather, levels, train, test)
                    predictions.append(prediction_rows(cfg, test, prediction, model=name, use_weather=use_weather, fold=fold))
                    timings.append({"industry": industry, "model": name, "use_weather": use_weather, "fold": fold, "seconds": seconds})
        if log is not None:
            log(f"{industry}: {sum(t['seconds'] for t in timings if t['industry'] == industry):.0f}초")
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(timings)


# ==============================================================================================================
# 7. 지표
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


def weather_contribution(with_weather: pd.DataFrame, without_weather: pd.DataFrame, keys=("data", "model")) -> pd.DataFrame:
    """날씨 기여(%p) = 날씨를 뺀 모델의 WAPE − 날씨를 넣은 모델의 WAPE. 양수면 날씨가 예측을 도운 것이다."""
    keys = list(keys)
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
        "R2_log": used["R2_log"],
        "R2_log_without": removed["R2_log"],
    })
    return result.dropna(subset=["WAPE_without"]).reset_index()


def with_overall(predictions: pd.DataFrame, overall_name: str = "전체") -> pd.DataFrame:
    """자료(강남·춘천, 경기)마다의 행에 두 자료를 합친 행(data = 전체)을 더한다 (팀원 perf_overall.csv와 같은 세 줄)."""
    return pd.concat([predictions.assign(data=overall_name), predictions], ignore_index=True)


# ==============================================================================================================
# 8. 경기 떼어 둔 해: 앞선 해로 학습하고 마지막 해를 한 번만 예측 (Modeling_2 1.1에서 옮김)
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


def team_holdout_reference(cfg: dict) -> pd.DataFrame:
    """Modeling_2 1.1 보고서에 실린 경기 2025년 떼어 두기 값 (팀원이 R로 돌린 값, 공통 업종 17개).
    same_as_notebook이 1인 줄(기준, 기본 입력의 다중선형회귀)은 17개 업종으로 돌린 holdout_predict와 같은 계산이라 값이 같아야 한다."""
    path = common.REPO / common.get(cfg, "modeling.team_holdout_reference")
    return pd.read_csv(path, encoding="utf-8-sig")


# ==============================================================================================================
# 9. HGAM 효과: 같은 지역·같은 날에서 날씨만 바꿨을 때의 log 매출 차이 (팀원 industry_models.R의 effects)
#   다른 조건이 같을 때의 차이이고, 날씨가 매출을 바꾼 인과 효과가 아니다.
# ==============================================================================================================
def fit_effect_models(table: pd.DataFrame, cfg: dict, with_bootstrap: bool = True, log=None) -> HGAMByIndustry:
    """업종마다 HGAM을 표 전체(경기 2022~2025년, 강남·춘천 2025년)로 맞추고, 주 단위 블록 부트스트랩 추출값을 붙인다."""
    settings = common.get(cfg, "modeling.hgam")
    model = HGAMByIndustry(settings).fit(table, log=log)
    if with_bootstrap:
        bootstrap = settings["bootstrap"]
        model.bootstrap(table, bootstrap["n_draws"], bootstrap["seed"], log=log)
    return model


def region_groups(table: pd.DataFrame, cfg: dict) -> dict:
    """효과를 평균하는 지역 묶음 {이름: [지역]}: 전체 10개 지역과 자료마다 (이름은 팀원 결과표와 같음)."""
    labels = common.get(cfg, "modeling.hgam.region_group_labels")
    regions = table.drop_duplicates("region")
    groups = {labels["all"]: list(regions["region"])}
    for dataset in dataset_names(cfg):
        groups[labels[dataset]] = list(regions.loc[regions["data"].eq(dataset), "region"])
    return groups


def scenario_rows(model: IndustryHGAM, variable: str, value: float) -> pd.DataFrame:
    """지역마다 날씨 값 하나만 정한 행 (날씨 곡선만 읽으므로 다른 열은 필요 없다). 기본값은 기온 25℃, 강수 0mm (팀원 R 코드의 region_template)."""
    rows = pd.DataFrame({"region": model.regions, "tmax_day": 25.0, "rain_log": 0.0})
    rows[variable] = float(value)
    return rows


def scenario_effects(model: HGAMByIndustry, table: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """업종 × 시나리오 × 지역(10개 지역과 지역 묶음 평균)의 log 차이와 %, 부트스트랩 구간과 p.
    p = 부트스트랩 추출값이 0의 반대쪽에 있는 비율의 두 배 (팀원 R 코드의 summarise_boot와 같음). q = 시나리오마다 업종끼리 BH 보정(전체 평균 줄만).
    반환: (효과 표, 추출값 표[industry, scenario, region, draw, delta])."""
    from analysis import bh

    settings = common.get(cfg, "modeling.hgam")
    groups = region_groups(table, cfg)
    ci = settings["ci"]
    point_rows, draw_rows = [], []
    for industry, industry_model in model.models.items():
        draws = model.draws.get(industry)
        for scenario in settings["scenarios"]:
            value_to = np.log1p(scenario["to"]) if scenario["variable"] == "rain_sum_day" else scenario["to"]
            value_from = np.log1p(scenario["from"]) if scenario["variable"] == "rain_sum_day" else scenario["from"]
            column = "rain_log" if scenario["variable"] == "rain_sum_day" else "tmax_day"
            rows_to = scenario_rows(industry_model, column, value_to)
            rows_from = scenario_rows(industry_model, column, value_from)
            delta = pd.Series(industry_model.weather_part(rows_to) - industry_model.weather_part(rows_from), index=industry_model.regions)
            by_region = {name: float(delta[members].mean()) for name, members in groups.items()} | delta.to_dict()
            draw_delta = None
            if draws is not None:
                draw_delta = pd.DataFrame(industry_model.weather_part(rows_to, draws) - industry_model.weather_part(rows_from, draws),
                                          index=industry_model.regions)                                   # [지역, 추출]
                draw_by_region = {name: draw_delta.loc[members].mean(axis=0).to_numpy() for name, members in groups.items()}
                draw_by_region |= {region: draw_delta.loc[region].to_numpy() for region in industry_model.regions}
            for region, value in by_region.items():
                row = {"industry": industry, "scenario": scenario["name"], "label": scenario["label"], "region": region, "delta": value}
                if draw_delta is not None:
                    values = draw_by_region[region]
                    n_values = len(values)
                    row["lo"], row["hi"] = np.percentile(values, [ci[0], ci[1]])
                    row["p"] = min(1.0, 2 * min((np.sum(values <= 0) + 1) / (n_values + 1), (np.sum(values >= 0) + 1) / (n_values + 1)))
                    draw_rows.append(pd.DataFrame({"industry": industry, "scenario": scenario["name"], "region": region,
                                                   "draw": np.arange(n_values), "delta": values}))
                point_rows.append(row)
    effects = pd.DataFrame(point_rows)
    effects["pct"] = np.expm1(effects["delta"]) * 100
    if "lo" in effects:
        effects["pct_lo"] = np.expm1(effects["lo"]) * 100
        effects["pct_hi"] = np.expm1(effects["hi"]) * 100
        all_label = settings["region_group_labels"]["all"]
        effects["q"] = np.nan
        for scenario_name, in_scenario in effects[effects["region"].eq(all_label)].groupby("scenario"):
            effects.loc[in_scenario.index, "q"] = bh(in_scenario["p"].to_numpy())
    draws_table = pd.concat(draw_rows, ignore_index=True) if draw_rows else pd.DataFrame()
    return effects, draws_table


def effect_curves(model: HGAMByIndustry, table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """반응 곡선: 기준(25℃ / 0mm) 대비 log 차이. 지역 = 10개 지역 평균(= 업종 공통 곡선)과 지역마다. 구간은 부트스트랩 추출값에서.
    격자는 업종 자료의 기온 1~99% 분위 사이 40점, log 강수 0~99.5% 분위 사이 30점 (팀원 R 코드와 같음)."""
    settings = common.get(cfg, "modeling.hgam")
    grid = settings["curve_grid"]
    ci = settings["ci"]
    all_label = settings["region_group_labels"]["all"]
    rows = []
    for industry, industry_model in model.models.items():
        industry_rows = table[table["industry"].eq(industry)]
        draws = model.draws.get(industry)
        temperatures = np.linspace(*industry_rows["tmax_day"].quantile(grid["tmax_quantiles"]), grid["tmax_points"])
        rain_logs = np.linspace(0, industry_rows["rain_log"].quantile(grid["rain_log_quantile"]), grid["rain_points"])
        for column, values, label in (("tmax_day", temperatures, "최고기온(℃)"), ("rain_log", rain_logs, "일강수량(mm)")):
            reference = scenario_rows(industry_model, column, 25.0 if column == "tmax_day" else 0.0)
            reference_point = industry_model.weather_part(reference)
            reference_draws = industry_model.weather_part(reference, draws) if draws is not None else None
            for value in values:
                at_value = scenario_rows(industry_model, column, value)
                delta = industry_model.weather_part(at_value) - reference_point
                shown_x = float(np.expm1(value)) if column == "rain_log" else float(value)
                draw_delta = industry_model.weather_part(at_value, draws) - reference_draws if draws is not None else None
                for position, region in enumerate([all_label] + industry_model.regions):
                    if position == 0:
                        point = float(delta.mean())
                        spread = draw_delta.mean(axis=0) if draw_delta is not None else None
                    else:
                        point = float(delta[position - 1])
                        spread = draw_delta[position - 1] if draw_delta is not None else None
                    row = {"industry": industry, "var": label, "x": shown_x, "region": region, "delta": point}
                    if spread is not None:
                        row["lo"], row["hi"] = np.percentile(spread, [ci[0], ci[1]])
                    rows.append(row)
    return pd.DataFrame(rows)


def weather_support_days(table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """지역마다 시나리오 값 이상(이하)인 날 수 (시나리오가 자료로 뒷받침되는지. 팀원 결과표 weather_support_days.csv와 같은 열)."""
    days = table.drop_duplicates(["region", "date"])
    rows = []
    for region, in_region in days.groupby("region", sort=False):
        row = {"region": region}
        for item in common.get(cfg, "modeling.hgam.support_days"):
            values = in_region[item["variable"]]
            row[item["label"]] = int((values >= item["value"]).sum() if item["op"] == ">=" else (values <= item["value"]).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def model_fit_table(model: HGAMByIndustry, table: pd.DataFrame) -> pd.DataFrame:
    """업종마다 적합도: 행 수, 날짜 수, R²(자유도 보정, mgcv의 r.sq와 같은 식), 설명된 편차 비율, 잔차 표준편차, 유효 자유도, REML 수렴."""
    rows = []
    for industry, industry_model in model.models.items():
        summary = industry_model.fit_summary
        rows.append({"industry": industry, "n": summary["n"], "n_date": table.loc[table["industry"].eq(industry), "date"].nunique(),
                     "R2": summary["R2"], "dev_expl": summary["dev_expl"], "resid_sd": summary["resid_sd"], "edf": summary["edf"],
                     "reml_converged": getattr(industry_model, "reml_converged", True)})
    return pd.DataFrame(rows)


def effect_summary(effects: pd.DataFrame, sensitivity: pd.DataFrame, fit: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """업종 한 줄 표 (팀원 결과표 industry_summary.csv와 같은 짜임): 시나리오마다 효과 [95% 구간] (* = q < 기준),
    2025년만으로 맞춘 효과, 두 자료를 따로 평균한 효과, 행 수, R². 큰 비 시나리오의 효과가 작은(많이 줄어드는) 순서."""
    settings = common.get(cfg, "modeling.hgam")
    labels = settings["region_group_labels"]
    q_limit = settings["fdr_q"]
    main = settings["main_scenarios"]
    short = {scenario["name"]: scenario["short"] for scenario in settings["scenarios"]}
    total = effects[effects["region"].eq(labels["all"])]
    table = pd.DataFrame({"업종": sorted(total["industry"].unique())}).set_index("업종")
    for scenario in settings["scenarios"]:
        one = total[total["scenario"].eq(scenario["name"])].set_index("industry")
        star = np.where(one["q"] < q_limit, " *", "")
        table[f"{scenario['label']} (%)"] = [f"{p:+.1f} [{lo:+.1f}, {hi:+.1f}]{s}" for p, lo, hi, s in
                                             zip(one["pct"], one["pct_lo"], one["pct_hi"], star)]
    sens_total = sensitivity[sensitivity["region"].eq(labels["all"])]
    sensitivity_years = "·".join(str(year) for year in settings["sensitivity_years"])
    for name in main:
        table[f"[{sensitivity_years}만] {short[name]}"] = sens_total[sens_total["scenario"].eq(name)].set_index("industry")["pct"].round(1)
    for dataset in dataset_names(cfg):
        for name in main:
            one = effects[effects["region"].eq(labels[dataset]) & effects["scenario"].eq(name)].set_index("industry")
            table[f"[{dataset}] {short[name]}"] = one["pct"].round(1)
    fit_by = fit.set_index("industry")
    table["행수"] = fit_by["n"]
    table["R2"] = fit_by["R2"].round(3)
    order = total[total["scenario"].eq(main[-1])].sort_values("pct")["industry"]
    return table.loc[order].reset_index()


def vulnerability_rank(effects: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """대표 시나리오(폭염 33℃, 비 30mm)에서 매출이 많이 줄어드는 순서 (1 = 가장 취약). 종합 순위 = 두 순위의 합의 순위 (팀원 결과표와 같음)."""
    settings = common.get(cfg, "modeling.hgam")
    heat, rain = settings["main_scenarios"]
    short = {scenario["name"]: scenario["short"] for scenario in settings["scenarios"]}
    total = effects[effects["region"].eq(settings["region_group_labels"]["all"])]
    wide = total.pivot(index="industry", columns="scenario", values=["pct", "q"])
    out = pd.DataFrame({"업종": wide.index,
                        f"{short[heat]} (%)": wide[("pct", heat)].round(1).to_numpy(), "폭염_q": wide[("q", heat)].to_numpy(),
                        f"{short[rain]} (%)": wide[("pct", rain)].round(1).to_numpy(), "비_q": wide[("q", rain)].to_numpy()})
    out["폭염_순위"] = wide[("pct", heat)].rank(method="average").to_numpy()
    out["비_순위"] = wide[("pct", rain)].rank(method="average").to_numpy()
    out["종합_순위"] = (out["폭염_순위"] + out["비_순위"]).rank(method="min").astype(int)
    return out.sort_values("종합_순위").reset_index(drop=True)


# ==============================================================================================================
# 10. 저장한 HGAM 읽기 (08 노트북이 저장하고 12~15 노트북과 웹페이지 계산이 읽는다)
#   효과·구간을 낼 때마다 다시 맞추지 않으려고 맞춘 계수와 부트스트랩 추출값을 그대로 저장한다 (dataset/results, git에 올리지 않음)
# ==============================================================================================================
def hgam_path(cfg: dict):
    """저장한 HGAM 파일의 위치 (08 노트북 결과 폴더)."""
    from analysis import RESULT_DIRS
    return common.paths()["results_dir"] / RESULT_DIRS["effects"] / common.get(cfg, "modeling.hgam.saved_file")


def save_effect_models(model: HGAMByIndustry, cfg: dict):
    path = hgam_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as file:
        pickle.dump(model, file)
    return path


def load_effect_models(cfg: dict) -> HGAMByIndustry:
    """08 노트북이 저장한 업종별 HGAM (계수와 부트스트랩 추출값)."""
    path = hgam_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{common.rel(path)} 가 없습니다. 먼저 08 노트북(효과 모형)을 돌리세요: python run_all.py --only 08")
    with open(path, "rb") as file:
        return pickle.load(file)


def set_weather(rows: pd.DataFrame, variable: str, value: float) -> pd.DataFrame:
    """날씨 값 하나를 모든 행에서 value로 바꾼다. 강수량(mm)을 바꾸면 모델 입력인 log(1 + 강수량)도 함께 바꾼다."""
    changed = rows.copy()
    changed[variable] = float(value)
    if variable == "rain_sum_day":
        changed["rain_log"] = np.log1p(float(value))
    return changed


# ==============================================================================================================
# 11. 팀원이 R로 돌린 결과표 읽기 (업종별 모델. 대조용)
# ==============================================================================================================
def team_result(cfg: dict, *parts: str) -> pd.DataFrame:
    """팀원 결과표 파일 하나를 그대로 읽는다 (settings.md modeling.team_results_dir 아래)."""
    path = common.REPO / common.get(cfg, "modeling.team_results_dir")
    return pd.read_csv(path.joinpath(*parts), encoding="utf-8-sig")


def team_effects(cfg: dict) -> pd.DataFrame:
    """팀원 R의 효과 표(results/effects_all.csv)를 이 파일의 이름으로: industry, label(시나리오 이름), region, pct, pct_lo, pct_hi, p, q."""
    raw = team_result(cfg, "results", "effects_all.csv")
    return raw.rename(columns={"업종": "industry", "시나리오": "label", "지역": "region", "변화(%)": "pct",
                               "95%CI_하한": "pct_lo", "95%CI_상한": "pct_hi"})


def team_cv_by_industry(cfg: dict) -> pd.DataFrame:
    """팀원 R의 업종 × 모델 성능(results_cv/perf_by_industry_long.csv): industry, model, WAPE(비율), log_MAE, R2_log, WAPE_event, WAPE_without."""
    raw = team_result(cfg, "results_cv", "perf_by_industry_long.csv")
    return pd.DataFrame({
        "industry": raw["industry"],
        "model": raw["model"].map(TEAM_MODEL_NAMES),
        "WAPE": raw["WAPE"] / 100,
        "log_MAE": raw["logMAE"],
        "R2_log": raw["R2"],
        "WAPE_event": raw["WAPE_이상기상일"] / 100,
        "WAPE_without": raw["WAPE_날씨제외"] / 100,
    })


def team_fold_check(cfg: dict) -> pd.DataFrame:
    """팀원 R의 겹 표(results_cv/fold_check.csv): 연도 × 월 × 겹의 날짜 수."""
    raw = team_result(cfg, "results_cv", "fold_check.csv")
    raw.columns = ["year", "month"] + [int(column) for column in raw.columns[2:]]
    return raw.set_index(["year", "month"])


# ==============================================================================================================
# 12. 표와 그림을 보여 주는 도구
# ==============================================================================================================
def sort_scores(scores: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """자료(전체 → settings.md의 순서), 모델(MODEL_LABELS의 순서) 순으로 줄을 세운다."""
    dataset_order = {name: position for position, name in enumerate(["전체"] + dataset_names(cfg))}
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
        axis.axhline(0, color=MUTED_COLOR, linewidth=0.8)


def grouped_bars(axis, values: pd.DataFrame, colors: list[str], bar_width: float = 0.36):
    """묶음 막대: values의 줄이 x축 항목, 열이 계열(범례)이다. 막대 사이는 흰 틈으로 나눈다."""
    positions = np.arange(len(values))
    bar_width = min(bar_width, 0.8 / values.shape[1])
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


def effect_heatmap(axis, effect_grid: pd.DataFrame, marked_grid: pd.DataFrame, limit: float):
    """칸마다의 효과(%)를 색으로 그린다. effect_grid의 줄이 세로축, 열이 가로축이다.

    색은 −limit(빨강) ~ 0(회색) ~ +limit(파랑). marked_grid가 True인 칸에는 ×를 찍는다. 반환: 색 막대에 넘길 그림 객체.
    """
    image = axis.imshow(effect_grid.to_numpy(float), cmap=diverging_colormap(), vmin=-limit, vmax=limit, aspect="auto")
    rows_marked, columns_marked = np.where(marked_grid.to_numpy(bool))
    axis.scatter(columns_marked, rows_marked, marker="x", color="#0b0b0b", s=24, linewidths=0.9)
    axis.set_yticks(range(effect_grid.shape[0]), effect_grid.index)
    axis.set_xticks(range(effect_grid.shape[1]), effect_grid.columns, rotation=45, ha="right")
    axis.set_xticks(np.arange(-0.5, effect_grid.shape[1]), minor=True)      # 칸 사이를 흰 틈으로 나눈다
    axis.set_yticks(np.arange(-0.5, effect_grid.shape[0]), minor=True)
    axis.grid(which="minor", color="white", linewidth=1.5)
    axis.tick_params(which="both", length=0)
    axis.spines[:].set_visible(False)
    return image


# ==============================================================================================================
# 13. 웹페이지에 보여 줄 표 (13 노트북에서 analysis.web_data가 부른다)
# ==============================================================================================================
# 웹 표의 이름 → (결과 폴더의 키, 파일 이름). 폴더 키는 analysis.RESULT_DIRS의 키다 (evaluation = 09 노트북, sensitivity = 10 노트북)
WEB_RESULT_FILES = {
    "model_scores": ("evaluation", "model_summary.csv"),
    "weather_contribution": ("sensitivity", "weather_contribution.csv"),
    "holdout_scores": ("sensitivity", "holdout_vs_cv.csv"),
}


def web_tables(cfg: dict, read_result) -> dict:
    """웹페이지(탭 3의 성능 표, 탭 5의 5·6절)에 보여 줄 표 세 개와, 설명 글에 쓰는 값.

    read_result(폴더 키, 파일 이름)은 노트북 결과 파일을 표로 읽어 주는 함수다 (analysis.web_data가 넘긴다).
    - model_scores          자료 × 모델의 예측 성능 (09 노트북). 모두 이 저장소의 파이썬 계산
    - weather_contribution  자료 × 모델의 날씨 기여 (10 노트북 1절)
    - holdout_scores        모델마다 보간 성능과 떼어 둔 해 성능 (10 노트북 2절. HGAM은 학습에 없는 해를 예측할 수 없어 없다)
    - meta                  겹 수, 목표 WAPE, 떼어 둔 해 같은 설정값
    화면 규칙에 맞춰 WAPE와 치우침은 %로 바꾸고, 모델 이름은 화면에 보이는 이름으로 바꾼다.
    """
    def shown_model(frame: pd.DataFrame) -> pd.DataFrame:
        """모델 이름을 화면 이름으로 바꾸고, 기준 모델인지와 팀원이 R로 돌린 값인지 표시한다."""
        shown = pd.DataFrame({"data": frame["data"], "model": frame["model"].map(MODEL_LABELS)})
        shown["is_baseline"] = frame["model"].eq("baseline").to_numpy()
        shown["is_effect_model"] = frame["model"].eq("hgam").to_numpy()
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
        "effect_model": MODEL_LABELS["hgam"],
    }
    return {"model_scores": model_scores, "weather_contribution": weather_contribution,
            "holdout_scores": holdout_scores, "meta": meta}
