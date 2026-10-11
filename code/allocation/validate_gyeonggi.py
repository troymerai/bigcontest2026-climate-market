"""경기 9개 시로 상권 배분 가중치(α) 검증.

시 매출을 w = α·p + (1-α)·q 로 행정동에 나눠 보고 실제 행정동 매출이랑 비교한다.
p는 점포 비중, q는 유동인구 비중. α=1이면 점포만 쓰는 지금 방식(H1).

실행: python code/allocation/validate_gyeonggi.py   (stage2_build.py 돌린 뒤)
결과: dataset/results/allocation/경기_검증/
설정값은 settings.md의 allocation_alpha 절
"""
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

import alpha_common as AC
from alpha_common import common, model_compare

START_TIME = time.time()
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_columns", 40)

# ---- 설정
settings_main = common.load()
settings_stage2 = model_compare.load_exp()  # 10/5 실험 설정 (도시 목록, 유동인구 정의 등)
settings_alpha = AC.load_settings()
ALPHA_RULES = settings_alpha["alpha"]
# 설정이 바뀌었는데 코드가 그대로면 바로 죽게
assert ALPHA_RULES["metric"] == "wape"
assert ALPHA_RULES["validation"] == "leave_one_city_out"
assert ALPHA_RULES["choice_rule"] == "industry_if_lower_validation_wape"
assert settings_stage2["flow"]["usual"] == "month_dow"
assert settings_stage2["flow"]["nationality"] == "all"

STAGE2_DIR = model_compare.out_dir("경기_검증용_표")
OUT_DIR = AC.out_dir(AC.VALIDATION_DIR)
CITIES = settings_stage2["allocation"]["cities"]
INDUSTRIES, INDUSTRY_NAME = AC.common_industries()
N_INDUSTRIES = len(INDUSTRIES)
INDUSTRY_IDS = np.arange(N_INDUSTRIES)
ALL_INDUSTRIES = "모든 업종"
ALL_INDUSTRIES_COMMON = f"{ALL_INDUSTRIES} (공통 α)"

# 업종 코드 -> 배열에서 몇 번째인지
INDUSTRY_INDEX = {}
for position, code in enumerate(INDUSTRIES):
    INDUSTRY_INDEX[code] = position

# 업종 이름 목록 (INDUSTRIES와 같은 순서)
INDUSTRY_NAMES = []
for code in INDUSTRIES:
    INDUSTRY_NAMES.append(INDUSTRY_NAME[code])

ALPHAS = AC.alpha_candidates(settings_alpha)  # 1, 0.95, ..., 0 순서
IDX_STORE_ONLY = int(np.argmax(ALPHAS == 1.0))
IDX_FLOW_ONLY = int(np.argmax(ALPHAS == 0.0))

# h1 = 점포만, ind = 업종별 α, com = 공통 α. 결과 csv 열 이름에도 이 약자가 들어감
METHOD_NAMES = {"h1": "H1 점포 비중", "ind": "H4 업종별 α", "com": "H4 공통 α"}
BOOT_REPS = common.get(settings_main, "gyeonggi.period.holdout.boot_reps")
random_seed = common.get(settings_main, "model.random_seed")
rng = np.random.default_rng(random_seed)

# ---- 입력 (stage2_build.py 결과)
days = pd.read_parquet(STAGE2_DIR / "alloc_days.parquet")
sales = pd.read_parquet(STAGE2_DIR / "alloc_sales.parquet")
stores = pd.read_parquet(STAGE2_DIR / "alloc_stores.parquet")
flow = pd.read_parquet(STAGE2_DIR / "alloc_flow_dong_day.parquet")

# stage2 표는 종합병원 빼기 전에 만든 거라 861이 남아 있음. 여기서 걸러 쓴다
unused_industry_codes = sorted(set(sales["g"]) - set(INDUSTRIES))
sales = sales[sales["g"].isin(INDUSTRIES)]
stores = stores[stores["g"].isin(INDUSTRIES)]
assert set(sales["g"]) == set(INDUSTRIES)
print(f"공통 업종 {N_INDUSTRIES}개 | stage2 표에서 쓰지 않는 업종 코드: {unused_industry_codes or '없음'}")


# ---- 1. 시별 자료
@dataclass
class CityData:
    days: pd.DataFrame
    dong_sales: np.ndarray  # (동, 업종, 날) 실제 매출
    city_sales: np.ndarray  # (업종, 날) 동 합계 = 나눌 금액
    store_share: np.ndarray  # (동, 업종) p
    flow_share: np.ndarray  # (동, 업종, 날) q
    n_dongs: int
    industries_without_store: list
    dong_with_store_share: np.ndarray  # (업종,)


def usual_flow_of(daily_flow: np.ndarray, group_of_day: np.ndarray) -> np.ndarray:
    """같은 묶음(달+요일)에 속한 날끼리 평균 낸 유동인구."""
    usual_flow = np.empty_like(daily_flow)
    for group in np.unique(group_of_day):
        in_group = group_of_day == group
        group_mean = daily_flow[:, in_group].mean(axis=1, keepdims=True)
        usual_flow[:, in_group] = group_mean
    return usual_flow


def load_city(city: str) -> CityData:
    city_days = days[days["city"].eq(city)]
    city_days = city_days.sort_values("date").reset_index(drop=True)
    sales_rows = sales[sales["city"].eq(city)]
    flow_rows = flow[flow["city"].eq(city)]
    store_rows = stores[stores["city"].eq(city)]

    # 매출이 없는 동도 유동인구에는 있을 수 있어서 합집합
    dongs = sorted(set(sales_rows["dong"]) | set(flow_rows["dong"]))
    n_dongs = len(dongs)
    n_days = len(city_days)

    # 동 코드, 날짜 -> 배열에서 몇 번째인지
    dong_index = {}
    for position, dong in enumerate(dongs):
        dong_index[dong] = position
    date_index = {}
    for position, date in enumerate(city_days["date"]):
        date_index[date] = position

    # 실제 매출을 (동, 업종, 날) 배열에 채워 넣기
    dong_sales = np.zeros((n_dongs, N_INDUSTRIES, n_days))
    sales_dong = sales_rows["dong"].map(dong_index).to_numpy()
    sales_industry = sales_rows["g"].map(INDUSTRY_INDEX).to_numpy()
    sales_day = sales_rows["date"].map(date_index).to_numpy()
    sales_amount = sales_rows["amt"].to_numpy(float)
    np.add.at(dong_sales, (sales_dong, sales_industry, sales_day), sales_amount)

    # 점포 수 (동, 업종)
    store_count = np.zeros((n_dongs, N_INDUSTRIES))
    store_dong = store_rows["dong"].map(dong_index).to_numpy()
    store_industry = store_rows["g"].map(INDUSTRY_INDEX).to_numpy()
    store_count[store_dong, store_industry] = store_rows["stores"].to_numpy(float)

    # 유동인구 (동, 날)
    daily_flow = np.zeros((n_dongs, n_days))
    flow_dong = flow_rows["dong"].map(dong_index).to_numpy()
    flow_day = flow_rows["date"].map(date_index).to_numpy()
    daily_flow[flow_dong, flow_day] = flow_rows["pop"].to_numpy()

    # 평소 유동인구 = 그 달 같은 요일 평균 (강남·춘천 SKT 자료가 이 단위라 맞춤)
    # 예: 2025년 10월 화요일 -> 20251001 (맨 끝 자리가 요일)
    month_weekday = city_days["year"] * 10000 + city_days["month"] * 100 + city_days["dow"]
    month_weekday = month_weekday.to_numpy()
    usual_flow = usual_flow_of(daily_flow, month_weekday)

    store_share, flow_share, flow_ok = AC.store_and_flow_shares(store_count, usual_flow, settings_alpha)
    assert flow_ok.all()
    assert np.allclose(store_share.sum(axis=0), 1)
    assert np.allclose(flow_share.sum(axis=0), 1)

    # 이 시에 점포가 하나도 없는 업종 이름
    industries_without_store = []
    for position in np.where(store_count.sum(axis=0) == 0)[0]:
        industries_without_store.append(INDUSTRY_NAMES[position])

    city_sales = dong_sales.sum(axis=0)
    dong_with_store_share = (store_count > 0).mean(axis=0)
    return CityData(days=city_days,
                    dong_sales=dong_sales,
                    city_sales=city_sales,
                    store_share=store_share,
                    flow_share=flow_share,
                    n_dongs=n_dongs,
                    industries_without_store=industries_without_store,
                    dong_with_store_share=dong_with_store_share)


# ---- 2. α마다 나눠 보고 오차 계산
def allocate(city: CityData, alpha_by_industry: np.ndarray) -> np.ndarray:
    """w = α·p + (1-α)·q 로 시 매출을 동에 나눔. 결과는 (동, 업종, 날)."""
    # 배열 모양 맞추기: α는 (업종,) -> (1, 업종, 1), p는 (동, 업종) -> (동, 업종, 1)
    alpha = alpha_by_industry[None, :, None]
    store_share = city.store_share[:, :, None]
    weight = alpha * store_share + (1 - alpha) * city.flow_share
    return weight * city.city_sales[None]


def abs_error_of(city: CityData, allocated: np.ndarray) -> np.ndarray:
    # 동 방향으로만 합쳐서 (업종, 날)로 남김. 나중에 주 단위로 다시 뽑아야 해서 날은 안 합침
    difference = allocated - city.dong_sales
    return np.abs(difference).sum(axis=0)


city_data = {}  # 시 이름 -> 그 시 자료(실제 매출, p, q 등)
abs_error = {}  # 시 -> (α, 업종, 날) 모양의 오차 배열
for city in CITIES:  # 9개 시를 하나씩
    # 이 시의 매출·점포·유동인구를 읽어서 p, q까지 만들어 둠. 나중에 또 쓰려고 city_data에도 넣어 둔다
    data = load_city(city)
    city_data[city] = data

    # α 21개를 하나씩 넣어서 나눠 보고 실제랑 얼마나 틀렸는지 계산
    errors_by_alpha = []
    for alpha in ALPHAS:
        same_alpha_for_all = np.full(N_INDUSTRIES, alpha)  # 모든 업종에 같은 α
        allocated = allocate(data, same_alpha_for_all)  # 시 매출을 동에 나눔
        errors_by_alpha.append(abs_error_of(data, allocated))  # 실제랑 비교
    abs_error[city] = np.stack(errors_by_alpha)  # 21개를 쌓아서 (α, 업종, 날)

    # 나눈 걸 다시 합치면 시 매출이 나와야 함
    allocated_half = allocate(data, np.full(N_INDUSTRIES, 0.5))  # 아무 α(0.5)로 한 번 나눠 봄
    # 동 방향으로 더한 값이 시 매출이랑 다르면 여기서 멈춤 (p나 q 합이 1이 아니라는 뜻)
    assert np.allclose(allocated_half.sum(axis=0), data.city_sales), f"{city}: 나눈 값의 합이 시 매출과 다르다"

    # 진행 상황 찍기. 동 개수, 날 수, 점포가 아예 없는 업종이 있으면 그것도
    elapsed = time.time() - START_TIME
    print(f"  {city}: 행정동 {data.n_dongs}개, 날 {len(data.days)}일, "
          f"그 시에 점포가 없는 업종 {data.industries_without_store or '없음'} ({elapsed:.0f}초)", flush=True)

error_sum = {}  # 시 -> (α, 업종). 날 방향으로 더한 것. α 고를 때는 날별로 볼 필요가 없어서
industry_sales = {}  # 시 -> (업종,) 매출 합계. 매출이 0인 업종 가려낼 때랑 나중에 표 만들 때 씀
for city in CITIES:
    error_sum[city] = abs_error[city].sum(axis=2)
    industry_sales[city] = city_data[city].city_sales.sum(axis=1)

# 9개 시 오차를 전부 더한 것. 여기서 시 하나 것을 빼면 "그 시를 뺀 나머지" 오차가 됨
error_sum_all_cities = sum(error_sum.values())


# ---- 3. α 고르기 (값이 아니라 ALPHAS 안의 위치로 들고 다님)
def best_alpha_per_industry(error: np.ndarray) -> np.ndarray:
    return error.argmin(axis=0)


def best_common_alpha(error: np.ndarray) -> int:
    error_all_industries = error.sum(axis=1)
    return int(error_all_industries.argmin())


# 시 하나 빼고 고른 α -> 검증용
alpha_idx_without_city = {}
common_idx_without_city = {}
for city in CITIES:
    error_without_city = error_sum_all_cities - error_sum[city]
    alpha_idx_without_city[city] = best_alpha_per_industry(error_without_city)
    common_idx_without_city[city] = best_common_alpha(error_without_city)

# 9개 시 전부로 고른 α -> 강남·춘천에 쓰는 최종값
final_alpha_idx = best_alpha_per_industry(error_sum_all_cities)
final_common_idx = best_common_alpha(error_sum_all_cities)

# 그 시 혼자서 고른 α. 시마다 얼마나 튀는지 보려고 (매출 없는 업종은 nan)
alpha_city_only = {}
common_alpha_city_only = {}
for city in CITIES:
    best_idx = best_alpha_per_industry(error_sum[city])
    has_sales = industry_sales[city] > 0
    alpha_city_only[city] = np.where(has_sales, ALPHAS[best_idx], np.nan)
    common_alpha_city_only[city] = float(ALPHAS[best_common_alpha(error_sum[city])])

# ---- 4. 뺀 시에서 오차 재기
error_tables = []
dong_total_tables = []  # 업종을 먼저 합친 "동 하루 매출" 기준 오차
for held_out in CITIES:
    data = city_data[held_out]
    n_days = len(data.days)
    idx_industry = alpha_idx_without_city[held_out]
    idx_common = common_idx_without_city[held_out]

    # 방식마다 쓸 α (업종 수만큼)
    alpha_of_method = {}
    alpha_of_method["h1"] = np.ones(N_INDUSTRIES)
    alpha_of_method["ind"] = ALPHAS[idx_industry]
    alpha_of_method["com"] = np.full(N_INDUSTRIES, ALPHAS[idx_common])

    # 방식마다 오차 (업종, 날). 위에서 계산해 둔 걸 꺼내 쓰기만 함. flow는 α=0 참고용
    held_out_error = abs_error[held_out]
    error_of_method = {}
    error_of_method["h1"] = held_out_error[IDX_STORE_ONLY]
    error_of_method["ind"] = held_out_error[idx_industry, INDUSTRY_IDS]  # 업종마다 자기 α 위치의 오차
    error_of_method["com"] = held_out_error[idx_common]
    error_of_method["flow"] = held_out_error[IDX_FLOW_ONLY]

    # (업종, 날) 배열을 한 줄로 펴서 표로. 업종이 바깥, 날이 안쪽 순서
    dates = data.days["date"].to_numpy()
    week_numbers = data.days["week"].to_numpy()
    columns = {}
    columns["city"] = held_out
    columns["date"] = np.tile(dates, N_INDUSTRIES)
    columns["week"] = np.tile(week_numbers, N_INDUSTRIES)
    columns["g"] = np.repeat(INDUSTRIES, n_days)
    columns["sales"] = data.city_sales.reshape(-1)
    for method, error in error_of_method.items():
        columns[f"ae_{method}"] = error.reshape(-1)
    error_tables.append(pd.DataFrame(columns))

    dong_total = {}
    dong_total["city"] = held_out
    dong_total["date"] = dates
    dong_total["week"] = week_numbers
    dong_total["sales"] = data.city_sales.sum(axis=0)
    for method, alpha_by_industry in alpha_of_method.items():
        allocated = allocate(data, alpha_by_industry)
        assert np.allclose(abs_error_of(data, allocated), error_of_method[method])
        # 업종끼리 +/-가 상쇄된 뒤의 오차
        error_after_adding_industries = (allocated - data.dong_sales).sum(axis=1)
        dong_total[f"ae_{method}"] = np.abs(error_after_adding_industries).sum(axis=0)
    dong_total_tables.append(pd.DataFrame(dong_total))

held_out_errors = pd.concat(error_tables, ignore_index=True)
held_out_dong_totals = pd.concat(dong_total_tables, ignore_index=True)
held_out_errors.to_parquet(OUT_DIR / "검증_오차_시_업종_날.parquet", index=False)

# ---- 5. 표 만들기
# 부트스트랩은 주 단위로 (09 노트북이랑 같은 방식). 하루씩 뽑으면 구간이 너무 좁게 나옴
weeks = np.sort(held_out_errors["week"].unique())
n_weeks = len(weeks)
week_index = {}
for position, week in enumerate(weeks):
    week_index[week] = position
# 한 줄 = 한 번의 다시 뽑기. 주 번호를 중복 허용해서 n_weeks개 뽑아 둠
boot_draws = rng.integers(0, n_weeks, size=(BOOT_REPS, n_weeks))


def sum_by_week(table: pd.DataFrame, column: str, by_industry: bool) -> np.ndarray:
    week_ids = table["week"].map(week_index).to_numpy()
    values = table[column].to_numpy()
    if not by_industry:
        return np.bincount(week_ids, weights=values, minlength=n_weeks)
    industry_ids = table["g"].map(INDUSTRY_INDEX).to_numpy()
    result = np.zeros((n_weeks, N_INDUSTRIES))
    np.add.at(result, (week_ids, industry_ids), values)
    return result


def boot_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    resampled_numerator = numerator[boot_draws].sum(axis=1)
    resampled_denominator = denominator[boot_draws].sum(axis=1)
    return resampled_numerator / resampled_denominator


def interval_95(values: np.ndarray) -> tuple[float, float]:
    low = float(np.percentile(values, 2.5))
    high = float(np.percentile(values, 97.5))
    return low, high


weekly = {}  # 열 이름 -> (주, 업종)
for column in ("sales", "ae_h1", "ae_ind", "ae_com", "ae_flow"):
    weekly[column] = sum_by_week(held_out_errors, column, True)
weekly_dong_total = {}  # 열 이름 -> (주,)
for column in ("sales", "ae_h1", "ae_ind", "ae_com"):
    weekly_dong_total[column] = sum_by_week(held_out_dong_totals, column, False)
sales_by_industry = weekly["sales"].sum(axis=0)
total_sales = sales_by_industry.sum()

# 표 1: 업종별 검증 WAPE. 맨 끝에 전체 줄 하나 추가
error_by_city_industry = held_out_errors.groupby(["city", "g"])[["sales", "ae_h1", "ae_ind", "ae_com"]].sum()
industry_rows = []
for position, industry in enumerate(INDUSTRIES + [ALL_INDUSTRIES]):
    is_all = industry == ALL_INDUSTRIES

    # 이 업종의 주별 오차와 매출. 전체 줄이면 업종을 다 더함
    weekly_error = {}
    for method in ("h1", "ind", "com", "flow"):
        if is_all:
            weekly_error[method] = weekly[f"ae_{method}"].sum(axis=1)
        else:
            weekly_error[method] = weekly[f"ae_{method}"][:, position]
    if is_all:
        weekly_sales = weekly["sales"].sum(axis=1)
    else:
        weekly_sales = weekly["sales"][:, position]

    boot_wape = {}
    for method in weekly_error:
        boot_wape[method] = boot_ratio(weekly_error[method], weekly_sales)

    row = {}
    if is_all:
        row["industry"] = industry
        row["ksic_group"] = ""
    else:
        row["industry"] = INDUSTRY_NAME[industry]
        row["ksic_group"] = industry
    row["sales_share"] = float(weekly_sales.sum() / total_sales)

    for method in ("h1", "ind", "com"):
        low, high = interval_95(boot_wape[method])
        row[f"wape_{method}"] = AC.wape(weekly_error[method], weekly_sales)
        row[f"wape_{method}_lo"] = low
        row[f"wape_{method}_hi"] = high
    row["wape_flow_only"] = AC.wape(weekly_error["flow"], weekly_sales)

    # 차이의 구간은 같은 주를 뽑은 것끼리 빼야 함
    for method in ("ind", "com"):
        low, high = interval_95(boot_wape[method] - boot_wape["h1"])
        row[f"diff_{method}"] = row[f"wape_{method}"] - row["wape_h1"]
        row[f"diff_{method}_lo"] = low
        row[f"diff_{method}_hi"] = high
    low, high = interval_95(boot_wape["ind"] - boot_wape["com"])
    row["diff_ind_vs_com"] = row["wape_ind"] - row["wape_com"]
    row["diff_ind_vs_com_lo"] = low
    row["diff_ind_vs_com_hi"] = high

    # H4가 H1보다 나았던 시가 몇 개인지
    if is_all:
        error_by_city = error_by_city_industry.groupby("city").sum()
    else:
        error_by_city = error_by_city_industry.xs(industry, level="g")
    error_by_city = error_by_city[error_by_city["sales"] > 0]
    row["cities"] = len(error_by_city)
    row["cities_better_ind"] = int((error_by_city["ae_ind"] < error_by_city["ae_h1"]).sum())
    row["cities_better_com"] = int((error_by_city["ae_com"] < error_by_city["ae_h1"]).sum())
    industry_rows.append(row)
industry_table = pd.DataFrame(industry_rows)
industry_table.to_csv(OUT_DIR / "검증_WAPE_업종별.csv", index=False, encoding="utf-8-sig")

# 업종별 α를 쓸지 공통 α를 쓸지. 기준은 미리 정해둠(settings.md allocation_alpha.alpha.choice_rule): 업종별이 더 낮을 때만 업종별
overall = industry_table[industry_table["industry"].eq(ALL_INDUSTRIES)].iloc[0]
if overall["wape_ind"] < overall["wape_com"]:
    CHOSEN = "industry"
else:
    CHOSEN = "common"

boot_dong_total = {}
for method in METHOD_NAMES:
    boot_dong_total[method] = boot_ratio(weekly_dong_total[f"ae_{method}"], weekly_dong_total["sales"])

verdict = {}
verdict["cities"] = len(CITIES)
verdict["city_days"] = int(len(held_out_dong_totals))
verdict["weeks"] = n_weeks
verdict["alpha_grid_step"] = ALPHA_RULES["grid_step"]
verdict["choice_rule"] = ALPHA_RULES["choice_rule"]
verdict["chosen"] = CHOSEN
verdict["alpha_common_final"] = float(ALPHAS[final_common_idx])
# 표 1 전체 줄의 wape_*, diff_* 값을 그대로 옮김
for column in overall.index:
    if column.startswith(("wape_", "diff_")):
        verdict[column] = float(overall[column])
# 업종을 합친 뒤(동 하루 매출) 기준
for method in METHOD_NAMES:
    low, high = interval_95(boot_dong_total[method])
    verdict[f"dong_total_wape_{method}"] = AC.wape(weekly_dong_total[f"ae_{method}"], weekly_dong_total["sales"])
    verdict[f"dong_total_wape_{method}_lo"] = low
    verdict[f"dong_total_wape_{method}_hi"] = high
for method in ("ind", "com"):
    low, high = interval_95(boot_dong_total[method] - boot_dong_total["h1"])
    verdict[f"dong_total_diff_{method}"] = verdict[f"dong_total_wape_{method}"] - verdict["dong_total_wape_h1"]
    verdict[f"dong_total_diff_{method}_lo"] = low
    verdict[f"dong_total_diff_{method}_hi"] = high
pd.DataFrame([verdict]).to_csv(OUT_DIR / "검증_판정.csv", index=False, encoding="utf-8-sig")

# 표 2: 업종별 α. apply_gangnam_chuncheon.py가 이 파일의 alpha_used를 읽어감
alpha_table = pd.DataFrame({"industry": INDUSTRY_NAMES, "ksic_group": INDUSTRIES})
alpha_table["sales_share"] = sales_by_industry / total_sales
alpha_table["alpha_industry"] = ALPHAS[final_alpha_idx]
alpha_table["alpha_common"] = ALPHAS[final_common_idx]
if CHOSEN == "industry":
    alpha_table["alpha_used"] = alpha_table["alpha_industry"]
else:
    alpha_table["alpha_used"] = alpha_table["alpha_common"]

# (시, 업종) 배열로 모아서 업종별 최소·최대를 본다
alphas_without_city = []
alphas_city_only = []
dong_with_store_shares = []
n_dongs_of_city = []
for city in CITIES:
    alphas_without_city.append(ALPHAS[alpha_idx_without_city[city]])
    alphas_city_only.append(alpha_city_only[city])
    dong_with_store_shares.append(city_data[city].dong_with_store_share)
    n_dongs_of_city.append(city_data[city].n_dongs)
alphas_without_city = np.array(alphas_without_city)
alphas_city_only = np.array(alphas_city_only)

alpha_table["alpha_loco_min"] = alphas_without_city.min(axis=0)
alpha_table["alpha_loco_max"] = alphas_without_city.max(axis=0)
alpha_table["alpha_city_min"] = np.nanmin(alphas_city_only, axis=0)
alpha_table["alpha_city_max"] = np.nanmax(alphas_city_only, axis=0)
alpha_table["cities"] = (~np.isnan(alphas_city_only)).sum(axis=0)
# 그 업종 점포가 있는 동의 비율. 동 수가 많은 시에 가중을 더 줘서 평균
alpha_table["dong_with_store_share"] = np.average(dong_with_store_shares, axis=0, weights=n_dongs_of_city)

# wape_all_* 은 α 고른 자료로 그대로 다시 잰 값이라 검증값 아님. α에 따라 얼마나 달라지나 참고만
error_h1 = error_sum_all_cities[IDX_STORE_ONLY]
error_final_industry = error_sum_all_cities[final_alpha_idx, INDUSTRY_IDS]
error_final_common = error_sum_all_cities[final_common_idx]
alpha_table["wape_all_h1"] = error_h1 / sales_by_industry
alpha_table["wape_all_alpha_industry"] = error_final_industry / sales_by_industry
alpha_table["wape_all_alpha_common"] = error_final_common / sales_by_industry

# 맨 아래에 공통 α 줄 하나 추가
common_alphas_without_city = []
for city in CITIES:
    common_alphas_without_city.append(ALPHAS[common_idx_without_city[city]])
common_row = {}
common_row["industry"] = ALL_INDUSTRIES_COMMON
common_row["ksic_group"] = ""
common_row["sales_share"] = 1.0
common_row["alpha_industry"] = np.nan
common_row["alpha_common"] = ALPHAS[final_common_idx]
common_row["alpha_used"] = np.nan
common_row["alpha_loco_min"] = min(common_alphas_without_city)
common_row["alpha_loco_max"] = max(common_alphas_without_city)
common_row["alpha_city_min"] = min(common_alpha_city_only.values())
common_row["alpha_city_max"] = max(common_alpha_city_only.values())
common_row["cities"] = len(CITIES)
common_row["wape_all_h1"] = error_h1.sum() / total_sales
common_row["wape_all_alpha_industry"] = error_final_industry.sum() / total_sales
common_row["wape_all_alpha_common"] = error_final_common.sum() / total_sales
alpha_table = pd.concat([alpha_table, pd.DataFrame([common_row])], ignore_index=True)
alpha_table.insert(0, "chosen", CHOSEN)
alpha_table.to_csv(OUT_DIR / AC.ALPHA_TABLE_FILE, index=False, encoding="utf-8-sig")

# 시 x 업종 α (alpha_city = 그 시 혼자, alpha_loco = 그 시 빼고). 시마다 끝에 공통 α 줄
city_alpha_tables = []
for city in CITIES:
    one_city = {}
    one_city["city"] = city
    one_city["industry"] = INDUSTRY_NAMES + [ALL_INDUSTRIES_COMMON]
    one_city["ksic_group"] = INDUSTRIES + [""]
    one_city["sales"] = list(industry_sales[city]) + [industry_sales[city].sum()]
    one_city["alpha_city"] = list(alpha_city_only[city]) + [common_alpha_city_only[city]]
    one_city["alpha_loco"] = list(ALPHAS[alpha_idx_without_city[city]]) + [ALPHAS[common_idx_without_city[city]]]
    city_alpha_tables.append(pd.DataFrame(one_city))
alpha_by_city_table = pd.concat(city_alpha_tables, ignore_index=True)
alpha_by_city_table.to_csv(OUT_DIR / "알파_시별.csv", index=False, encoding="utf-8-sig")

# 표 3: 시별
city_totals = held_out_errors.groupby("city")[["sales", "ae_h1", "ae_ind", "ae_com", "ae_flow"]].sum()
city_totals = city_totals.reindex(CITIES)
city_table = pd.DataFrame({"city": CITIES})
dongs_column = []
days_column = []
alpha_common_loco_column = []
alpha_common_city_column = []
for city in CITIES:
    dongs_column.append(city_data[city].n_dongs)
    days_column.append(len(city_data[city].days))
    alpha_common_loco_column.append(ALPHAS[common_idx_without_city[city]])
    alpha_common_city_column.append(common_alpha_city_only[city])
city_table["dongs"] = dongs_column
city_table["days"] = days_column
city_table["sales_share"] = (city_totals["sales"] / city_totals["sales"].sum()).to_numpy()
city_table["wape_h1"] = (city_totals["ae_h1"] / city_totals["sales"]).to_numpy()
city_table["wape_ind"] = (city_totals["ae_ind"] / city_totals["sales"]).to_numpy()
city_table["wape_com"] = (city_totals["ae_com"] / city_totals["sales"]).to_numpy()
city_table["wape_flow_only"] = (city_totals["ae_flow"] / city_totals["sales"]).to_numpy()
city_table["alpha_common_loco"] = alpha_common_loco_column
city_table["alpha_common_city"] = alpha_common_city_column
city_table.to_csv(OUT_DIR / "검증_WAPE_시별.csv", index=False, encoding="utf-8-sig")

# 표 4: α별 WAPE 곡선 (이것도 검증값 아님)
alpha_curve = pd.DataFrame(error_sum_all_cities / sales_by_industry, columns=INDUSTRY_NAMES)
alpha_curve.insert(0, ALL_INDUSTRIES, error_sum_all_cities.sum(axis=1) / total_sales)
alpha_curve.insert(0, "alpha", ALPHAS)
alpha_curve = alpha_curve.sort_values("alpha")
alpha_curve.to_csv(OUT_DIR / "알파별_WAPE.csv", index=False, encoding="utf-8-sig")


# ---- 6. 화면 출력
def as_percent(table: pd.DataFrame, columns: list) -> pd.DataFrame:
    shown = table.copy()
    for column in columns:
        shown[column] = (shown[column] * 100).round(2)
    return shown


print(f"\n자료: 시 {len(CITIES)}개, 시·날 {len(held_out_dong_totals):,}개, 주 {n_weeks}개, "
      f"α 후보 {len(ALPHAS)}개 ({ALPHAS.min()}부터 {ALPHAS.max()}까지 {ALPHA_RULES['grid_step']} 간격)")

print("\n== 표 1. 검증 WAPE (%): 시 하나를 빼고 고른 α로 그 시를 나눈 오차. 날 × 행정동 × 공통 업종")
percent_columns = ["sales_share", "wape_h1", "wape_ind", "wape_com", "wape_flow_only",
                   "diff_ind", "diff_ind_lo", "diff_ind_hi", "diff_com", "diff_com_lo", "diff_com_hi"]
shown_columns = ["industry"] + percent_columns + ["cities", "cities_better_ind", "cities_better_com"]
shown_table = as_percent(industry_table, percent_columns)[shown_columns]
print(shown_table.to_string(index=False))

if CHOSEN == "industry":
    chosen_name = "업종별 α"
else:
    chosen_name = "공통 α"
print(f"\n== 판정 ({ALPHA_RULES['choice_rule']}): 업종별 α {overall['wape_ind'] * 100:.2f}% vs "
      f"공통 α {overall['wape_com'] * 100:.2f}% → {chosen_name}를 쓴다")
print(f"   업종별 − 공통 = {overall['diff_ind_vs_com'] * 100:+.2f}%포인트 "
      f"(95% {overall['diff_ind_vs_com_lo'] * 100:+.2f} ~ {overall['diff_ind_vs_com_hi'] * 100:+.2f})")

dong_total_wape = {}
for method in METHOD_NAMES:
    dong_total_wape[METHOD_NAMES[method]] = round(verdict[f"dong_total_wape_{method}"] * 100, 2)
dong_total_diff = {}
for method in ("ind", "com"):
    diff = round(verdict[f"dong_total_diff_{method}"] * 100, 2)
    diff_low = round(verdict[f"dong_total_diff_{method}_lo"] * 100, 2)
    diff_high = round(verdict[f"dong_total_diff_{method}_hi"] * 100, 2)
    dong_total_diff[METHOD_NAMES[method]] = (diff, diff_low, diff_high)
print("   업종을 더한 뒤(날 × 행정동)의 WAPE (%):", dong_total_wape, "| H1과의 차이:", dong_total_diff)

print("\n== 표 2. α: 모든 시로 고른 값, 시 하나를 빼고 고른 값의 범위, 시 하나만으로 고른 값의 범위. "
      "wape_all_*은 고른 자료로 다시 잰 값(검증 아님, %)")
percent_columns = ["sales_share", "dong_with_store_share",
                   "wape_all_h1", "wape_all_alpha_industry", "wape_all_alpha_common"]
shown_columns = ["industry", "sales_share", "dong_with_store_share", "alpha_industry", "alpha_common", "alpha_used",
                 "alpha_loco_min", "alpha_loco_max", "alpha_city_min", "alpha_city_max", "cities",
                 "wape_all_h1", "wape_all_alpha_industry", "wape_all_alpha_common"]
shown_table = as_percent(alpha_table, percent_columns)[shown_columns]
print(shown_table.to_string(index=False))

print("\n== 표 3. 시별 검증 WAPE (%)")
percent_columns = ["sales_share", "wape_h1", "wape_ind", "wape_com", "wape_flow_only"]
print(as_percent(city_table, percent_columns).to_string(index=False))

print("\n== 표 4. α에 따른 WAPE (%, 9개 시 전체. 검증 아님)")
curve_percent = (alpha_curve.set_index("alpha").sort_index() * 100).round(1)
print(curve_percent.to_string())

n_tables = len(list(OUT_DIR.glob("*.csv")))
elapsed = time.time() - START_TIME
print(f"\n표 {n_tables}개 → {common.rel(OUT_DIR)} | 모두 {elapsed:.0f}초")
