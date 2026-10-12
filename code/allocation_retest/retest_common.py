"""상권 배분 다시 실험 스크립트들이 같이 쓰는 것: 설정, 검증 자료 읽기, 나누기와 오차, α 고르기, 오차 요약.

지금 방식(code/allocation/validate_gyeonggi.py)을 기준으로, 한 번에 하나씩 바꿔 경기 9개 시의 행정동 실제 매출로 오차를 다시 잰다.
- 나누는 식: w = α·p + (1 − α)·q. p는 점포 비중, q는 그 업종 점포가 있는 곳끼리의 유동인구 비중. α가 1이면 점포 비중만 쓴다.
- 오차는 WAPE = Σ|나눈 값 − 실제| ÷ Σ실제 (날 × 행정동 × 공통 업종). 2로 나누지 않는다. 낮을수록 좋다.
- 검증: 시 하나를 빼고 나머지 시로 α를 고른 뒤, 뺀 시에서 오차를 잰다.
- 검증 자료(dataset/results/allocation/경기_검증용_표/), α 후보, p와 q를 만드는 함수는 지금 방식의 것을 그대로 쓴다.
- 정의값은 settings.md의 allocation_retest 절(과 allocation_alpha 절). 결과는 dataset/results/allocation_retest/ (git에 올리지 않는다).

스크립트 순서
    python code/allocation_retest/build_age_sales.py    # 행정동 × 업종 × 연령대 × 날 매출 (원자료를 다시 읽음, 약 5분)
    python code/allocation_retest/diagnose_errors.py    # 지금 값 다시 내기, 오차가 큰 곳, 매출 쏠림
    python code/allocation_retest/compare_methods.py    # α 나누기, 연령대별 유동인구, 극단값, 업종 집합
    python code/allocation_retest/pair_regions.py       # 대응 지역 안에서 재기
    python code/allocation_retest/store_weights.py      # 점포를 종류마다 다른 무게로 세기
"""
import sys
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "allocation"))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import alpha_common  # noqa: E402  (code/allocation: α 후보, 점포·유동인구 비중, WAPE)
import common  # noqa: E402

TEAM_TABLE_DIR = ROOT / "code" / "team_tables"
ALL_INDUSTRIES = "모든 업종"
METHOD_STORE_ONLY = "점포 비중만"
METHOD_NOW = "업종별 α (지금 방식)"


def log(message: str, started: float | None = None):
    """진행 상황 한 줄. started를 주면 그때부터 걸린 초를 앞에 붙인다."""
    prefix = f"[{time.time() - started:5.0f}초] " if started is not None else ""
    print(prefix + message, flush=True)


# ==============================================================================================================
# 1. 설정과 폴더
# ==============================================================================================================
def rules(cfg: dict) -> dict:
    """상권 배분 다시 실험의 규칙 (settings.md allocation_retest)."""
    return common.get(cfg, "allocation_retest")


def out_dir(*parts: str) -> Path:
    """결과 폴더 (dataset/results/allocation_retest/…). 없으면 만든다."""
    folder = common.paths()["results_dir"].joinpath("allocation_retest", *parts)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def validation_table_dir() -> Path:
    """지금 방식의 경기 검증용 표 폴더 (code/allocation/stage2_build.py가 만든다)."""
    folder = common.paths()["results_dir"] / "allocation" / "경기_검증용_표"
    if not (folder / "alloc_sales.parquet").exists():
        raise FileNotFoundError(f"{common.rel(folder)} 에 검증용 표가 없습니다. 먼저 돌리세요: python run_all.py (또는 code/allocation/의 스크립트)")
    return folder


def previous_result_dir() -> Path:
    """지금 방식의 검증 결과 폴더 (code/allocation/validate_gyeonggi.py가 만든다)."""
    return common.paths()["results_dir"] / "allocation" / alpha_common.VALIDATION_DIR


def gyeonggi_code_to_group() -> pd.Series:
    """경기 업종 코드 → 공통 업종의 소분류 코드 (공통 업종에 넣은 업종만)."""
    mapping = pd.read_csv(TEAM_TABLE_DIR / "gg_industry_ksic.csv", dtype=str, encoding="utf-8")
    return mapping[mapping["ksic_group"].ne("-")].set_index("card_tpbuz_cd")["ksic_group"]


def industries() -> tuple[list, list]:
    """(공통 업종의 소분류 코드 목록, 같은 순서의 이름 목록). 순서는 팀이 정한 순서다."""
    codes, code_to_name = alpha_common.common_industries()
    return codes, [code_to_name[code] for code in codes]


def industry_sets(cfg: dict) -> dict:
    """업종 집합 이름 → 그 집합에 든 공통 업종 이름. 모델 실험의 세 집합에 이 실험의 집합을 더한 것."""
    _, names = industries()
    excluded_by_set = dict(common.get(cfg, "pair_region.industry_sets")) | dict(rules(cfg)["extra_industry_sets"])
    sets = {}
    for set_name, excluded in excluded_by_set.items():
        assert set(excluded) <= set(names), f"공통 업종에 없는 이름: {set(excluded) - set(names)}"
        sets[set_name] = [name for name in names if name not in excluded]
    return sets


# ==============================================================================================================
# 2. 검증 자료. 나누는 지역(시 또는 구) 하나의 자료를 배열로 만든다
# ==============================================================================================================
@dataclass
class Tables:
    """경기 검증용 표 (공통 업종만)."""
    days: pd.DataFrame              # 시 × 날: date, year, month, dow, week, offday, …
    sales: pd.DataFrame             # 시 × 행정동 × 업종 × 날의 실제 매출: city, dong, g, date, amt
    stores: pd.DataFrame            # 시 × 행정동 × 업종의 점포 수: city, dong, g, stores
    flow: pd.DataFrame              # 시 × 행정동 × 날의 유동인구: city, dong, date, pop, pop_<연령대>
    city_age_sales: pd.DataFrame    # 시 × 업종 × 연령대 × 날의 매출: city, g, age_group, date, amt


def load_tables() -> Tables:
    folder = validation_table_dir()
    codes, _ = industries()
    sales = pd.read_parquet(folder / "alloc_sales.parquet")
    stores = pd.read_parquet(folder / "alloc_stores.parquet")
    city_age_sales = pd.read_parquet(folder / "alloc_city_age_sales.parquet")
    # 검증용 표에는 2026-10-09에 공통 업종에서 뺀 종합병원이 남아 있어 여기서 거른다 (지금 방식과 같음)
    return Tables(days=pd.read_parquet(folder / "alloc_days.parquet"),
                  sales=sales[sales["g"].isin(codes)],
                  stores=stores[stores["g"].isin(codes)],
                  flow=pd.read_parquet(folder / "alloc_flow_dong_day.parquet"),
                  city_age_sales=city_age_sales[city_age_sales["g"].isin(codes)])


@dataclass
class Region:
    """나누는 지역 하나(시 또는 구)의 자료. 배열의 축은 [행정동, 업종, 날] 순서다."""
    name: str
    city: str
    days: pd.DataFrame              # 날마다 한 줄 (date 순)
    dongs: list                     # 행정동 코드
    actual: np.ndarray              # [행정동, 업종, 날] 실제 매출
    store_count: np.ndarray         # [행정동, 업종] 점포 수
    usual_flow: np.ndarray          # [행정동, 날] 평소 유동인구 (그 달 같은 요일의 평균)
    usual_flow_by_age: dict         # 연령대 → [행정동, 날]

    @property
    def total(self) -> np.ndarray:
        """[업종, 날] 나눌 금액 = 행정동을 더한 실제 매출."""
        return self.actual.sum(axis=0)


def usual_flow_of(daily_flow: np.ndarray, group_of_day: np.ndarray) -> np.ndarray:
    """같은 묶음(달 + 요일)에 든 날끼리 평균한 유동인구 [행정동, 날] (지금 방식과 같은 "평소 유동인구")."""
    usual = np.empty_like(daily_flow)
    for group in np.unique(group_of_day):
        in_group = group_of_day == group
        usual[:, in_group] = daily_flow[:, in_group].mean(axis=1, keepdims=True)
    return usual


def build_region(tables: Tables, cfg: dict, city: str, name: str | None = None, dong_prefix: str | None = None) -> Region:
    """시 하나(또는 dong_prefix로 시작하는 행정동만 = 구 하나)의 자료를 배열로 만든다."""
    codes, _ = industries()
    industry_position = {code: position for position, code in enumerate(codes)}
    days = tables.days[tables.days["city"].eq(city)].sort_values("date").reset_index(drop=True)
    sales = tables.sales[tables.sales["city"].eq(city)]
    stores = tables.stores[tables.stores["city"].eq(city)]
    flow = tables.flow[tables.flow["city"].eq(city)]
    if dong_prefix is not None:
        sales = sales[sales["dong"].str.startswith(dong_prefix)]
        stores = stores[stores["dong"].str.startswith(dong_prefix)]
        flow = flow[flow["dong"].str.startswith(dong_prefix)]

    dongs = sorted(set(sales["dong"]) | set(flow["dong"]))          # 매출이 없는 행정동도 유동인구에는 있을 수 있다
    dong_position = {dong: position for position, dong in enumerate(dongs)}
    day_position = {date: position for position, date in enumerate(days["date"])}
    n_dongs, n_industries, n_days = len(dongs), len(codes), len(days)

    actual = np.zeros((n_dongs, n_industries, n_days))
    np.add.at(actual, (sales["dong"].map(dong_position).to_numpy(), sales["g"].map(industry_position).to_numpy(),
                       sales["date"].map(day_position).to_numpy()), sales["amt"].to_numpy(float))
    store_count = np.zeros((n_dongs, n_industries))
    store_count[stores["dong"].map(dong_position).to_numpy(), stores["g"].map(industry_position).to_numpy()] = stores["stores"].to_numpy(float)

    month_weekday = (days["year"] * 10000 + days["month"] * 100 + days["dow"]).to_numpy()
    flow_dong = flow["dong"].map(dong_position).to_numpy()
    flow_day = flow["date"].map(day_position).to_numpy()

    def usual(column: str) -> np.ndarray:
        daily = np.zeros((n_dongs, n_days))
        daily[flow_dong, flow_day] = flow[column].to_numpy(float)
        return usual_flow_of(daily, month_weekday)

    by_age = {age: usual(f"pop_{age}") for age in rules(cfg)["age_groups"]}
    return Region(name=name or city, city=city, days=days, dongs=dongs, actual=actual, store_count=store_count,
                  usual_flow=usual("pop"), usual_flow_by_age=by_age)


def age_sales_share(tables: Tables, cfg: dict, region: Region) -> np.ndarray:
    """[연령대, 업종, 날] 그 시의 그날 그 업종 매출 가운데 연령대마다의 몫. 매출이 없는 날은 모두 0이다."""
    codes, _ = industries()
    ages = rules(cfg)["age_groups"]
    rows = tables.city_age_sales[tables.city_age_sales["city"].eq(region.city)]
    amounts = np.zeros((len(ages), len(codes), len(region.days)))
    age_position = {age: position for position, age in enumerate(ages)}
    industry_position = {code: position for position, code in enumerate(codes)}
    day_position = {date: position for position, date in enumerate(region.days["date"])}
    np.add.at(amounts, (rows["age_group"].map(age_position).to_numpy(), rows["g"].map(industry_position).to_numpy(),
                        rows["date"].map(day_position).to_numpy()), rows["amt"].to_numpy(float))
    assert np.allclose(amounts.sum(axis=0), region.total), f"{region.name}: 연령대를 더한 매출이 행정동을 더한 매출과 다르다"
    total = amounts.sum(axis=0, keepdims=True)
    return np.where(total > 0, amounts / np.where(total > 0, total, 1), 0.0)


def load_dong_age_sales() -> pd.DataFrame:
    """행정동 × 업종 × 연령대 × 날의 실제 매출 (build_age_sales.py가 만든다): city, dong, g, age_group, date, amt."""
    path = out_dir("연령대_매출") / "dong_age_sales.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{common.rel(path)} 가 없습니다. 먼저 돌리세요: python code/allocation_retest/build_age_sales.py")
    return pd.read_parquet(path)


def actual_by_age(dong_age_sales: pd.DataFrame, cfg: dict, region: Region) -> np.ndarray:
    """[연령대, 행정동, 업종, 날] 실제 매출. 연령대를 더하면 region.actual과 같다."""
    codes, _ = industries()
    ages = rules(cfg)["age_groups"]
    rows = dong_age_sales[dong_age_sales["city"].eq(region.city) & dong_age_sales["dong"].isin(region.dongs)]
    amounts = np.zeros((len(ages), len(region.dongs), len(codes), len(region.days)))
    age_position = {age: position for position, age in enumerate(ages)}
    dong_position = {dong: position for position, dong in enumerate(region.dongs)}
    industry_position = {code: position for position, code in enumerate(codes)}
    day_position = {date: position for position, date in enumerate(region.days["date"])}
    np.add.at(amounts, (rows["age_group"].map(age_position).to_numpy(), rows["dong"].map(dong_position).to_numpy(),
                        rows["g"].map(industry_position).to_numpy(), rows["date"].map(day_position).to_numpy()), rows["amt"].to_numpy(float))
    assert np.allclose(amounts.sum(axis=0), region.actual), f"{region.name}: 연령대를 더한 매출이 검증용 표와 다르다"
    return amounts


# ==============================================================================================================
# 3. 비중, 나누기, 오차
# ==============================================================================================================
_alpha_settings = None


def alpha_settings() -> dict:
    """지금 방식의 α 규칙 (settings.md allocation_alpha의 alpha, flow_share, gangnam_chuncheon)."""
    global _alpha_settings
    if _alpha_settings is None:
        _alpha_settings = alpha_common.load_settings()
        assert _alpha_settings["alpha"]["metric"] == "wape" and _alpha_settings["alpha"]["validation"] == "leave_one_city_out"
    return _alpha_settings


def alpha_candidates() -> np.ndarray:
    """α 후보 (1, 0.95, …, 0 순서). 오차가 같으면 앞의 것, 곧 1에 가까운 값이 뽑힌다."""
    return alpha_common.alpha_candidates(alpha_settings())


def store_and_flow_shares(region: Region, usual_flow: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """점포 비중 p [행정동, 업종], 유동인구 비중 q [행정동, 업종, 날], q를 만들 수 있었는지 [업종, 날]. 지금 방식과 같은 함수를 쓴다."""
    flow = region.usual_flow if usual_flow is None else usual_flow
    return alpha_common.store_and_flow_shares(region.store_count, flow, alpha_settings())


def age_mixed_flow_share(region: Region, age_share: np.ndarray, base_flow_share: np.ndarray, cfg: dict) -> np.ndarray:
    """연령대별 유동인구 비중을 그날 그 업종 매출의 연령대 몫으로 가중 평균한 q [행정동, 업종, 날].

    연령대 a의 매출을 w_a = α·p + (1 − α)·q_a 로 따로 나눠 더한 것과 같다 (q_a = 연령대 a의 유동인구 비중).
    그 연령대의 유동인구가 없거나 그날 매출이 없으면 연령대를 나누지 않은 q를 쓴다.
    """
    mixed = np.zeros_like(base_flow_share)
    for position, age in enumerate(rules(cfg)["age_groups"]):
        _, flow_share, flow_ok = store_and_flow_shares(region, region.usual_flow_by_age[age])
        flow_share = np.where(flow_ok[None], flow_share, base_flow_share)
        mixed += age_share[position][None] * flow_share
    has_sales = age_share.sum(axis=0) > 0
    return np.where(has_sales[None], mixed, base_flow_share)


def allocate(total: np.ndarray, store_share: np.ndarray, flow_share: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """w = α·p + (1 − α)·q 로 나눈 금액 [행정동, 업종, 날]. alpha는 [업종] 또는 [업종, 날]."""
    alpha = alpha[None, :, None] if alpha.ndim == 1 else alpha[None]
    weight = alpha * store_share[:, :, None] + (1 - alpha) * flow_share
    return weight * total[None]


def abs_error_by_alpha(actual: np.ndarray, store_share: np.ndarray, flow_share: np.ndarray) -> np.ndarray:
    """α 후보마다 |나눈 값 − 실제|을 행정동으로 더한 것 [α, 업종, 날]."""
    total = actual.sum(axis=0)
    n_industries = actual.shape[1]
    errors = []
    for alpha in alpha_candidates():
        allocated = allocate(total, store_share, flow_share, np.full(n_industries, alpha))
        errors.append(np.abs(allocated - actual).sum(axis=0))
    return np.stack(errors)


# ==============================================================================================================
# 4. α 고르기
#   errors      지역 → [α, 업종, 날] (abs_error_by_alpha의 결과)
#   day_groups  지역 → [날] 날의 종류 번호. None이면 업종마다 α 하나
# ==============================================================================================================
def _sum_by_day_group(error: np.ndarray, day_group: np.ndarray | None) -> np.ndarray:
    """[α, 업종, 날] → [α, 업종, 종류]. 종류를 나누지 않으면 종류는 하나다."""
    if day_group is None:
        return error.sum(axis=2, keepdims=True)
    n_groups = int(day_group.max()) + 1
    return np.stack([error[:, :, day_group == group].sum(axis=2) for group in range(n_groups)], axis=2)


def _pick(error: np.ndarray, alpha_index: np.ndarray, day_group: np.ndarray | None) -> np.ndarray:
    """고른 α 위치 [업종, 종류]에 해당하는 오차를 꺼낸다 → [업종, 날]."""
    n_industries, n_days = error.shape[1], error.shape[2]
    group_of_day = np.zeros(n_days, int) if day_group is None else day_group
    industry_ids = np.arange(n_industries)[:, None]
    day_ids = np.arange(n_days)[None, :]
    return error[alpha_index[:, group_of_day], industry_ids, day_ids]


def best_alpha_index(summed_error: np.ndarray) -> np.ndarray:
    """오차가 가장 작은 α의 위치 [업종, 종류]. 동률이면 1에 가까운 α."""
    return summed_error.argmin(axis=0)


def held_out_error(errors: dict, day_groups: dict | None = None) -> dict:
    """지역 하나를 빼고 나머지로 고른 α로 그 지역을 나눈 오차. 반환: 지역 → [업종, 날]."""
    summed = {name: _sum_by_day_group(error, None if day_groups is None else day_groups[name]) for name, error in errors.items()}
    summed_all = sum(summed.values())
    result = {}
    for name, error in errors.items():
        alpha_index = best_alpha_index(summed_all - summed[name])
        result[name] = _pick(error, alpha_index, None if day_groups is None else day_groups[name])
    return result


def held_out_alpha(errors: dict, day_groups: dict | None = None) -> dict:
    """지역 하나를 빼고 나머지로 고른 α 값을 날마다 편 것. 반환: 지역 → [업종, 날]. allocate에 그대로 넣을 수 있다."""
    summed = {name: _sum_by_day_group(error, None if day_groups is None else day_groups[name]) for name, error in errors.items()}
    summed_all = sum(summed.values())
    result = {}
    for name, error in errors.items():
        alpha_by_group = alpha_candidates()[best_alpha_index(summed_all - summed[name])]
        group_of_day = np.zeros(error.shape[2], int) if day_groups is None else day_groups[name]
        result[name] = alpha_by_group[:, group_of_day]
    return result


def own_best_error(errors: dict, day_groups: dict | None = None) -> dict:
    """그 지역 자신의 실제 매출로 고른 α를 썼을 때의 오차 (정답을 보고 고른 것이라 검증이 아니다. α로 갈 수 있는 끝을 본다)."""
    result = {}
    for name, error in errors.items():
        day_group = None if day_groups is None else day_groups[name]
        result[name] = _pick(error, best_alpha_index(_sum_by_day_group(error, day_group)), day_group)
    return result


def fixed_alpha_error(errors: dict, alpha_value: float) -> dict:
    """모든 업종에 같은 α를 썼을 때의 오차. 반환: 지역 → [업종, 날]."""
    position = int(np.argmax(alpha_candidates() == alpha_value))
    return {name: error[position] for name, error in errors.items()}


def final_alpha(errors: dict, day_groups: dict | None = None) -> np.ndarray:
    """모든 지역으로 고른 α 값 [업종, 종류]."""
    summed_all = sum(_sum_by_day_group(error, None if day_groups is None else day_groups[name]) for name, error in errors.items())
    return alpha_candidates()[best_alpha_index(summed_all)]


# ==============================================================================================================
# 5. 오차 요약
#   긴 표 한 행 = 지역 × 업종 × 날: region, date, week, industry, sales, 그리고 방식마다 절대 오차 열 하나
# ==============================================================================================================
def error_frame(regions: dict, errors_by_method: dict) -> pd.DataFrame:
    """방식마다의 오차(지역 → [업종, 날])를 긴 표로 편다. sales는 그 지역 그 업종 그날의 실제 매출 합이다."""
    _, names = industries()
    parts = []
    for region_name, region in regions.items():
        n_days = len(region.days)
        part = pd.DataFrame({"region": region_name,
                             "date": np.tile(region.days["date"].to_numpy(), len(names)),
                             "week": np.tile(region.days["week"].to_numpy(), len(names)),
                             "industry": np.repeat(names, n_days),
                             "sales": region.total.reshape(-1)})
        for method, errors in errors_by_method.items():
            part[method] = errors[region_name].reshape(-1)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def wape_summary(frame: pd.DataFrame, methods: list[str], cfg: dict, reference: str | None = None, by: str | None = None) -> pd.DataFrame:
    """방식마다 WAPE와 주 단위 부트스트랩 95% 구간. reference를 주면 그 방식과의 차이와 구간도 낸다 (같은 주를 뽑은 것끼리 뺀다).

    by를 주면 그 열의 값마다 한 묶음(예: industry, region), 안 주면 전체 한 묶음. 반환: 긴 표 (묶음, method, wape, lo, hi, diff, diff_lo, diff_hi).
    """
    n_reps = common.get(cfg, "gyeonggi.period.holdout.boot_reps")
    random = np.random.default_rng(common.get(cfg, "model.random_seed"))
    weeks = np.sort(frame["week"].unique())
    draws = random.integers(0, len(weeks), size=(n_reps, len(weeks)))
    groups = [(ALL_INDUSTRIES if by is None else None, frame)] if by is None else list(frame.groupby(by, sort=False))
    rows = []
    for group_name, group in groups:
        weekly = group.groupby("week")[["sales"] + methods].sum().reindex(weeks, fill_value=0.0)
        weekly_sales = weekly["sales"].to_numpy()
        boot_sales = weekly_sales[draws].sum(axis=1)
        boot = {method: weekly[method].to_numpy()[draws].sum(axis=1) / boot_sales for method in methods}
        for method in methods:
            row = {(by or "group"): group_name, "method": method, "sales": weekly_sales.sum(),
                   "wape": weekly[method].sum() / weekly_sales.sum(),
                   "lo": np.percentile(boot[method], 2.5), "hi": np.percentile(boot[method], 97.5)}
            if reference is not None and method != reference:
                difference = boot[method] - boot[reference]
                row["diff"] = row["wape"] - weekly[reference].sum() / weekly_sales.sum()
                row["diff_lo"], row["diff_hi"] = np.percentile(difference, 2.5), np.percentile(difference, 97.5)
            rows.append(row)
    return pd.DataFrame(rows)


def percent(table: pd.DataFrame, columns: list[str], digits: int = 1) -> pd.DataFrame:
    """비율 열을 %로 바꿔 보여 준다 (화면 출력용)."""
    shown = table.copy()
    for column in columns:
        if column in shown:
            shown[column] = (shown[column] * 100).round(digits)
    return shown
