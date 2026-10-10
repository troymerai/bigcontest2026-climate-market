"""경기 9개 시로 상권 배분 가중치(α) 검증.

시 매출을 w = α·p + (1-α)·q 로 행정동에 나눠 보고 실제 행정동 매출이랑 비교한다.
p는 점포 비중, q는 유동인구 비중. α=1이면 점포만 쓰는 지금 방식(H1).

실행: python experiments/allocation_alpha/validate_gyeonggi.py   (model_compare/stage2_build.py 돌린 뒤)
결과: dataset/results/experiments/allocation_alpha/경기_검증/
설정값은 alpha_settings.md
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
assert settings_stage2["flow"]["usual"] == "month_dow" and settings_stage2["flow"]["nationality"] == "all"

STAGE2_DIR = model_compare.out_dir("stage2")
OUT_DIR = AC.out_dir(AC.VALIDATION_DIR)
CITIES = settings_stage2["allocation"]["cities"]
INDUSTRIES, INDUSTRY_NAME = AC.common_industries()
N_INDUSTRIES = len(INDUSTRIES)
INDUSTRY_INDEX = {code: i for i, code in enumerate(INDUSTRIES)}
INDUSTRY_IDS = np.arange(N_INDUSTRIES)
ALL_INDUSTRIES = "모든 업종"

ALPHAS = AC.alpha_candidates(settings_alpha)  # 1, 0.95, ..., 0 순서
IDX_STORE_ONLY = int(np.argmax(ALPHAS == 1.0))
IDX_FLOW_ONLY = int(np.argmax(ALPHAS == 0.0))

# h1 = 점포만, ind = 업종별 α, com = 공통 α. 결과 csv 열 이름에도 이 약자가 들어감
METHOD_NAMES = {"h1": "H1 점포 비중", "ind": "H4 업종별 α", "com": "H4 공통 α"}
BOOT_REPS = common.get(settings_main, "gyeonggi.period.holdout.boot_reps")
rng = np.random.default_rng(common.get(settings_main, "model.random_seed"))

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
        usual_flow[:, in_group] = daily_flow[:, in_group].mean(axis=1, keepdims=True)
    return usual_flow


def load_city(city: str) -> CityData:
    city_days = days[days["city"].eq(city)].sort_values("date").reset_index(drop=True)
    sales_rows = sales[sales["city"].eq(city)]
    flow_rows = flow[flow["city"].eq(city)]
    store_rows = stores[stores["city"].eq(city)]

    # 매출이 없는 동도 유동인구에는 있을 수 있어서 합집합
    dongs = sorted(set(sales_rows["dong"]) | set(flow_rows["dong"]))
    dong_index = {dong: i for i, dong in enumerate(dongs)}
    date_index = {date: i for i, date in enumerate(city_days["date"])}
    n_dongs, n_days = len(dongs), len(city_days)

    dong_sales = np.zeros((n_dongs, N_INDUSTRIES, n_days))
    sales_position = (sales_rows["dong"].map(dong_index).to_numpy(),
                      sales_rows["g"].map(INDUSTRY_INDEX).to_numpy(),
                      sales_rows["date"].map(date_index).to_numpy())
    np.add.at(dong_sales, sales_position, sales_rows["amt"].to_numpy(float))

    store_count = np.zeros((n_dongs, N_INDUSTRIES))
    store_position = (store_rows["dong"].map(dong_index).to_numpy(), store_rows["g"].map(INDUSTRY_INDEX).to_numpy())
    store_count[store_position] = store_rows["stores"].to_numpy(float)

    daily_flow = np.zeros((n_dongs, n_days))
    flow_position = (flow_rows["dong"].map(dong_index).to_numpy(), flow_rows["date"].map(date_index).to_numpy())
    daily_flow[flow_position] = flow_rows["pop"].to_numpy()
    # 평소 유동인구 = 그 달 같은 요일 평균 (강남·춘천 SKT 자료가 이 단위라 맞춤)
    month_weekday = (city_days["year"] * 10000 + city_days["month"] * 100 + city_days["dow"]).to_numpy()
    usual_flow = usual_flow_of(daily_flow, month_weekday)

    store_share, flow_share, flow_ok = AC.store_and_flow_shares(store_count, usual_flow, settings_alpha)
    assert flow_ok.all() and np.allclose(store_share.sum(axis=0), 1) and np.allclose(flow_share.sum(axis=0), 1)

    no_store = np.where(store_count.sum(axis=0) == 0)[0]
    return CityData(days=city_days, dong_sales=dong_sales, city_sales=dong_sales.sum(axis=0),
                    store_share=store_share, flow_share=flow_share, n_dongs=n_dongs,
                    industries_without_store=[INDUSTRY_NAME[INDUSTRIES[i]] for i in no_store],
                    dong_with_store_share=(store_count > 0).mean(axis=0))


# ---- 2. α마다 나눠 보고 오차 계산
def allocate(city: CityData, alpha_by_industry: np.ndarray) -> np.ndarray:
    """w = α·p + (1-α)·q 로 시 매출을 동에 나눔. 결과는 (동, 업종, 날)."""
    alpha = alpha_by_industry[None, :, None]
    weight = alpha * city.store_share[:, :, None] + (1 - alpha) * city.flow_share
    return weight * city.city_sales[None]


def abs_error_of(city: CityData, allocated: np.ndarray) -> np.ndarray:
    # 동 방향으로만 합쳐서 (업종, 날)로 남김. 나중에 주 단위로 다시 뽑아야 해서 날은 안 합침
    return np.abs(allocated - city.dong_sales).sum(axis=0)


city_data = {}
abs_error = {}  # 시 -> (α, 업종, 날)
for city in CITIES:
    data = city_data[city] = load_city(city)
    abs_error[city] = np.stack([abs_error_of(data, allocate(data, np.full(N_INDUSTRIES, alpha))) for alpha in ALPHAS])
    # 나눈 걸 다시 합치면 시 매출이 나와야 함
    allocated_half = allocate(data, np.full(N_INDUSTRIES, 0.5))
    assert np.allclose(allocated_half.sum(axis=0), data.city_sales), f"{city}: 나눈 값의 합이 시 매출과 다르다"
    print(f"  {city}: 행정동 {data.n_dongs}개, 날 {len(data.days)}일, "
          f"그 시에 점포가 없는 업종 {data.industries_without_store or '없음'} ({time.time() - START_TIME:.0f}초)", flush=True)

error_sum = {city: abs_error[city].sum(axis=2) for city in CITIES}  # 시 -> (α, 업종)
industry_sales = {city: city_data[city].city_sales.sum(axis=1) for city in CITIES}
error_sum_all_cities = sum(error_sum.values())


# ---- 3. α 고르기 (값이 아니라 ALPHAS 안의 위치로 들고 다님)
def best_alpha_per_industry(error: np.ndarray) -> np.ndarray:
    return error.argmin(axis=0)


def best_common_alpha(error: np.ndarray) -> int:
    return int(error.sum(axis=1).argmin())


# 시 하나 빼고 고른 α -> 검증용
alpha_idx_without_city = {city: best_alpha_per_industry(error_sum_all_cities - error_sum[city]) for city in CITIES}
common_idx_without_city = {city: best_common_alpha(error_sum_all_cities - error_sum[city]) for city in CITIES}
# 9개 시 전부로 고른 α -> 강남·춘천에 쓰는 최종값
final_alpha_idx = best_alpha_per_industry(error_sum_all_cities)
final_common_idx = best_common_alpha(error_sum_all_cities)
# 그 시 혼자서 고른 α. 시마다 얼마나 튀는지 보려고 (매출 없는 업종은 nan)
alpha_city_only = {city: np.where(industry_sales[city] > 0, ALPHAS[best_alpha_per_industry(error_sum[city])], np.nan)
                   for city in CITIES}
common_alpha_city_only = {city: float(ALPHAS[best_common_alpha(error_sum[city])]) for city in CITIES}

# ---- 4. 뺀 시에서 오차 재기
error_tables = []
dong_total_tables = []  # 업종을 먼저 합친 "동 하루 매출" 기준 오차
for held_out in CITIES:
    data = city_data[held_out]
    n_days = len(data.days)
    idx_industry = alpha_idx_without_city[held_out]
    idx_common = common_idx_without_city[held_out]
    alpha_of_method = {"h1": np.ones(N_INDUSTRIES),
                       "ind": ALPHAS[idx_industry],
                       "com": np.full(N_INDUSTRIES, ALPHAS[idx_common])}
    # 위에서 계산해 둔 걸 꺼내 쓰기만 함. flow는 α=0 참고용
    error_of_method = {"h1": abs_error[held_out][IDX_STORE_ONLY],
                       "ind": abs_error[held_out][idx_industry, INDUSTRY_IDS],
                       "com": abs_error[held_out][idx_common],
                       "flow": abs_error[held_out][IDX_FLOW_ONLY]}
    error_tables.append(pd.DataFrame({
        "city": held_out,
        "date": np.tile(data.days["date"].to_numpy(), N_INDUSTRIES),
        "week": np.tile(data.days["week"].to_numpy(), N_INDUSTRIES),
        "g": np.repeat(INDUSTRIES, n_days),
        "sales": data.city_sales.reshape(-1),
        **{f"ae_{method}": error.reshape(-1) for method, error in error_of_method.items()}}))

    dong_total = {"city": held_out, "date": data.days["date"].to_numpy(), "week": data.days["week"].to_numpy(),
                  "sales": data.city_sales.sum(axis=0)}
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
week_index = {week: i for i, week in enumerate(weeks)}
boot_draws = rng.integers(0, len(weeks), size=(BOOT_REPS, len(weeks)))


def sum_by_week(table: pd.DataFrame, column: str, by_industry: bool) -> np.ndarray:
    week_ids = table["week"].map(week_index).to_numpy()
    if not by_industry:
        return np.bincount(week_ids, weights=table[column].to_numpy(), minlength=len(weeks))
    result = np.zeros((len(weeks), N_INDUSTRIES))
    np.add.at(result, (week_ids, table["g"].map(INDUSTRY_INDEX).to_numpy()), table[column].to_numpy())
    return result


def boot_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return numerator[boot_draws].sum(axis=1) / denominator[boot_draws].sum(axis=1)


def interval_95(values: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


weekly = {column: sum_by_week(held_out_errors, column, True)
          for column in ("sales", "ae_h1", "ae_ind", "ae_com", "ae_flow")}
weekly_dong_total = {column: sum_by_week(held_out_dong_totals, column, False)
                     for column in ("sales", "ae_h1", "ae_ind", "ae_com")}
sales_by_industry = weekly["sales"].sum(axis=0)

# 표 1: 업종별 검증 WAPE. 맨 끝에 전체 줄 하나 추가
error_by_city_industry = held_out_errors.groupby(["city", "g"])[["sales", "ae_h1", "ae_ind", "ae_com"]].sum()
industry_rows = []
for i, industry in enumerate(INDUSTRIES + [ALL_INDUSTRIES]):
    is_all = industry == ALL_INDUSTRIES
    weekly_error = {method: (weekly[f"ae_{method}"].sum(axis=1) if is_all else weekly[f"ae_{method}"][:, i])
                    for method in ("h1", "ind", "com", "flow")}
    weekly_sales = weekly["sales"].sum(axis=1) if is_all else weekly["sales"][:, i]
    boot_wape = {method: boot_ratio(weekly_error[method], weekly_sales) for method in weekly_error}

    row = {"industry": industry if is_all else INDUSTRY_NAME[industry],
           "ksic_group": "" if is_all else industry,
           "sales_share": float(weekly_sales.sum() / sales_by_industry.sum())}
    for method in ("h1", "ind", "com"):
        row[f"wape_{method}"] = AC.wape(weekly_error[method], weekly_sales)
        row[f"wape_{method}_lo"], row[f"wape_{method}_hi"] = interval_95(boot_wape[method])
    row["wape_flow_only"] = AC.wape(weekly_error["flow"], weekly_sales)
    # 차이의 구간은 같은 주를 뽑은 것끼리 빼야 함
    for method in ("ind", "com"):
        row[f"diff_{method}"] = row[f"wape_{method}"] - row["wape_h1"]
        row[f"diff_{method}_lo"], row[f"diff_{method}_hi"] = interval_95(boot_wape[method] - boot_wape["h1"])
    row["diff_ind_vs_com"] = row["wape_ind"] - row["wape_com"]
    row["diff_ind_vs_com_lo"], row["diff_ind_vs_com_hi"] = interval_95(boot_wape["ind"] - boot_wape["com"])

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

# 업종별 α를 쓸지 공통 α를 쓸지. 기준은 미리 정해둠(alpha_settings.md): 업종별이 더 낮을 때만 업종별
overall = industry_table[industry_table["industry"].eq(ALL_INDUSTRIES)].iloc[0]
CHOSEN = "industry" if overall["wape_ind"] < overall["wape_com"] else "common"

boot_dong_total = {method: boot_ratio(weekly_dong_total[f"ae_{method}"], weekly_dong_total["sales"])
                   for method in METHOD_NAMES}
verdict = {"cities": len(CITIES), "city_days": int(len(held_out_dong_totals)), "weeks": len(weeks),
           "alpha_grid_step": ALPHA_RULES["grid_step"], "choice_rule": ALPHA_RULES["choice_rule"], "chosen": CHOSEN,
           "alpha_common_final": float(ALPHAS[final_common_idx]),
           **{column: float(overall[column]) for column in overall.index if column.startswith(("wape_", "diff_"))}}
for method in METHOD_NAMES:
    verdict[f"dong_total_wape_{method}"] = AC.wape(weekly_dong_total[f"ae_{method}"], weekly_dong_total["sales"])
    low, high = interval_95(boot_dong_total[method])
    verdict[f"dong_total_wape_{method}_lo"], verdict[f"dong_total_wape_{method}_hi"] = low, high
for method in ("ind", "com"):
    verdict[f"dong_total_diff_{method}"] = verdict[f"dong_total_wape_{method}"] - verdict["dong_total_wape_h1"]
    low, high = interval_95(boot_dong_total[method] - boot_dong_total["h1"])
    verdict[f"dong_total_diff_{method}_lo"], verdict[f"dong_total_diff_{method}_hi"] = low, high
pd.DataFrame([verdict]).to_csv(OUT_DIR / "검증_판정.csv", index=False, encoding="utf-8-sig")

# 표 2: 업종별 α. apply_gangnam_chuncheon.py가 이 파일의 alpha_used를 읽어감
alpha_table = pd.DataFrame({"industry": [INDUSTRY_NAME[code] for code in INDUSTRIES], "ksic_group": INDUSTRIES,
                            "sales_share": sales_by_industry / sales_by_industry.sum(),
                            "alpha_industry": ALPHAS[final_alpha_idx], "alpha_common": ALPHAS[final_common_idx]})
alpha_table["alpha_used"] = alpha_table["alpha_industry"] if CHOSEN == "industry" else alpha_table["alpha_common"]

alphas_without_city = np.array([ALPHAS[alpha_idx_without_city[city]] for city in CITIES])
alphas_city_only = np.array([alpha_city_only[city] for city in CITIES])
alpha_table["alpha_loco_min"] = alphas_without_city.min(axis=0)
alpha_table["alpha_loco_max"] = alphas_without_city.max(axis=0)
alpha_table["alpha_city_min"] = np.nanmin(alphas_city_only, axis=0)
alpha_table["alpha_city_max"] = np.nanmax(alphas_city_only, axis=0)
alpha_table["cities"] = (~np.isnan(alphas_city_only)).sum(axis=0)
alpha_table["dong_with_store_share"] = np.average([city_data[city].dong_with_store_share for city in CITIES], axis=0,
                                                  weights=[city_data[city].n_dongs for city in CITIES])
# wape_all_* 은 α 고른 자료로 그대로 다시 잰 값이라 검증값 아님. α에 따라 얼마나 달라지나 참고만
error_h1 = error_sum_all_cities[IDX_STORE_ONLY]
error_final_industry = error_sum_all_cities[final_alpha_idx, INDUSTRY_IDS]
error_final_common = error_sum_all_cities[final_common_idx]
alpha_table["wape_all_h1"] = error_h1 / sales_by_industry
alpha_table["wape_all_alpha_industry"] = error_final_industry / sales_by_industry
alpha_table["wape_all_alpha_common"] = error_final_common / sales_by_industry

common_alphas_without_city = [ALPHAS[idx] for idx in common_idx_without_city.values()]
common_row = {"industry": f"{ALL_INDUSTRIES} (공통 α)", "ksic_group": "", "sales_share": 1.0,
              "alpha_industry": np.nan, "alpha_common": ALPHAS[final_common_idx], "alpha_used": np.nan,
              "alpha_loco_min": min(common_alphas_without_city), "alpha_loco_max": max(common_alphas_without_city),
              "alpha_city_min": min(common_alpha_city_only.values()),
              "alpha_city_max": max(common_alpha_city_only.values()),
              "cities": len(CITIES),
              "wape_all_h1": error_h1.sum() / sales_by_industry.sum(),
              "wape_all_alpha_industry": error_final_industry.sum() / sales_by_industry.sum(),
              "wape_all_alpha_common": error_final_common.sum() / sales_by_industry.sum()}
alpha_table = pd.concat([alpha_table, pd.DataFrame([common_row])], ignore_index=True)
alpha_table.insert(0, "chosen", CHOSEN)
alpha_table.to_csv(OUT_DIR / AC.ALPHA_TABLE_FILE, index=False, encoding="utf-8-sig")

# 시 x 업종 α (alpha_city = 그 시 혼자, alpha_loco = 그 시 빼고)
row_names = [INDUSTRY_NAME[code] for code in INDUSTRIES] + [f"{ALL_INDUSTRIES} (공통 α)"]
alpha_by_city_table = pd.concat([pd.DataFrame({
    "city": city, "industry": row_names, "ksic_group": INDUSTRIES + [""],
    "sales": list(industry_sales[city]) + [industry_sales[city].sum()],
    "alpha_city": list(alpha_city_only[city]) + [common_alpha_city_only[city]],
    "alpha_loco": list(ALPHAS[alpha_idx_without_city[city]]) + [ALPHAS[common_idx_without_city[city]]]})
    for city in CITIES], ignore_index=True)
alpha_by_city_table.to_csv(OUT_DIR / "알파_시별.csv", index=False, encoding="utf-8-sig")

# 표 3: 시별
city_totals = held_out_errors.groupby("city")[["sales", "ae_h1", "ae_ind", "ae_com", "ae_flow"]].sum().reindex(CITIES)
city_table = pd.DataFrame({
    "city": CITIES,
    "dongs": [city_data[city].n_dongs for city in CITIES],
    "days": [len(city_data[city].days) for city in CITIES],
    "sales_share": (city_totals["sales"] / city_totals["sales"].sum()).to_numpy(),
    "wape_h1": (city_totals["ae_h1"] / city_totals["sales"]).to_numpy(),
    "wape_ind": (city_totals["ae_ind"] / city_totals["sales"]).to_numpy(),
    "wape_com": (city_totals["ae_com"] / city_totals["sales"]).to_numpy(),
    "wape_flow_only": (city_totals["ae_flow"] / city_totals["sales"]).to_numpy(),
    "alpha_common_loco": [ALPHAS[common_idx_without_city[city]] for city in CITIES],
    "alpha_common_city": [common_alpha_city_only[city] for city in CITIES]})
city_table.to_csv(OUT_DIR / "검증_WAPE_시별.csv", index=False, encoding="utf-8-sig")

# 표 4: α별 WAPE 곡선 (이것도 검증값 아님)
alpha_curve = pd.DataFrame(error_sum_all_cities / sales_by_industry,
                           columns=[INDUSTRY_NAME[code] for code in INDUSTRIES])
alpha_curve.insert(0, ALL_INDUSTRIES, error_sum_all_cities.sum(axis=1) / sales_by_industry.sum())
alpha_curve.insert(0, "alpha", ALPHAS)
alpha_curve.sort_values("alpha").to_csv(OUT_DIR / "알파별_WAPE.csv", index=False, encoding="utf-8-sig")


# ---- 6. 화면 출력
def as_percent(table: pd.DataFrame, columns: list) -> pd.DataFrame:
    return table.assign(**{column: (table[column] * 100).round(2) for column in columns})


print(f"\n자료: 시 {len(CITIES)}개, 시·날 {len(held_out_dong_totals):,}개, 주 {len(weeks)}개, "
      f"α 후보 {len(ALPHAS)}개 ({ALPHAS.min()}부터 {ALPHAS.max()}까지 {ALPHA_RULES['grid_step']} 간격)")

print("\n== 표 1. 검증 WAPE (%): 시 하나를 빼고 고른 α로 그 시를 나눈 오차. 날 × 행정동 × 공통 업종")
percent_columns = ["sales_share", "wape_h1", "wape_ind", "wape_com", "wape_flow_only",
                   "diff_ind", "diff_ind_lo", "diff_ind_hi", "diff_com", "diff_com_lo", "diff_com_hi"]
shown_columns = ["industry"] + percent_columns + ["cities", "cities_better_ind", "cities_better_com"]
print(as_percent(industry_table, percent_columns)[shown_columns].to_string(index=False))

chosen_name = "업종별 α" if CHOSEN == "industry" else "공통 α"
print(f"\n== 판정 ({ALPHA_RULES['choice_rule']}): 업종별 α {overall['wape_ind'] * 100:.2f}% vs "
      f"공통 α {overall['wape_com'] * 100:.2f}% → {chosen_name}를 쓴다")
print(f"   업종별 − 공통 = {overall['diff_ind_vs_com'] * 100:+.2f}%포인트 "
      f"(95% {overall['diff_ind_vs_com_lo'] * 100:+.2f} ~ {overall['diff_ind_vs_com_hi'] * 100:+.2f})")
dong_total_wape = {METHOD_NAMES[method]: round(verdict[f"dong_total_wape_{method}"] * 100, 2)
                   for method in METHOD_NAMES}
dong_total_diff = {METHOD_NAMES[method]: tuple(round(verdict[f"dong_total_diff_{method}{suffix}"] * 100, 2)
                                               for suffix in ("", "_lo", "_hi"))
                   for method in ("ind", "com")}
print("   업종을 더한 뒤(날 × 행정동)의 WAPE (%):", dong_total_wape, "| H1과의 차이:", dong_total_diff)

print("\n== 표 2. α: 모든 시로 고른 값, 시 하나를 빼고 고른 값의 범위, 시 하나만으로 고른 값의 범위. "
      "wape_all_*은 고른 자료로 다시 잰 값(검증 아님, %)")
percent_columns = ["sales_share", "dong_with_store_share",
                   "wape_all_h1", "wape_all_alpha_industry", "wape_all_alpha_common"]
shown_columns = ["industry", "sales_share", "dong_with_store_share", "alpha_industry", "alpha_common", "alpha_used",
                 "alpha_loco_min", "alpha_loco_max", "alpha_city_min", "alpha_city_max", "cities",
                 "wape_all_h1", "wape_all_alpha_industry", "wape_all_alpha_common"]
print(as_percent(alpha_table, percent_columns)[shown_columns].to_string(index=False))

print("\n== 표 3. 시별 검증 WAPE (%)")
percent_columns = ["sales_share", "wape_h1", "wape_ind", "wape_com", "wape_flow_only"]
print(as_percent(city_table, percent_columns).to_string(index=False))

print("\n== 표 4. α에 따른 WAPE (%, 9개 시 전체. 검증 아님)")
print((alpha_curve.set_index("alpha").sort_index() * 100).round(1).to_string())

n_tables = len(list(OUT_DIR.glob("*.csv")))
print(f"\n표 {n_tables}개 → {common.rel(OUT_DIR)} | 모두 {time.time() - START_TIME:.0f}초")
