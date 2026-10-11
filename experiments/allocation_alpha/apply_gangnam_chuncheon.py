"""경기에서 정한 α로 강남·춘천 구 매출을 상권에 나눈다. 결과는 상권 x 업종 x 날 표.

두 단계로 나눔:
  1) 상권 전체에 갈 몫 = 그 업종 점포 중 상권 안에 있는 비율 (α 안 씀, 나머지는 "상권 밖")
  2) 상권끼리는 w = α·p + (1-α)·q
α=1이면 점포 비중만 쓰는 것(H1)과 같다. 13 노트북 상권 추정과는 단위가 달라서 별개 표임.

실행: python experiments/allocation_alpha/apply_gangnam_chuncheon.py   (validate_gyeonggi.py 먼저)
결과: dataset/results/experiments/allocation_alpha/강남춘천_적용/  (카드 값 있으니 git에 올리면 안 됨)
"""
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import wkt

import alpha_common as AC
from alpha_common import common, model_compare

START_TIME = time.time()
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_columns", 40)

# ---- 설정
settings_main = common.load()
settings_stage2 = model_compare.load_exp()  # 점포 세세분류 범위(D4)만 여기서 가져옴
settings_alpha = AC.load_settings()
RULES = settings_alpha["gangnam_chuncheon"]
assert RULES["stages"] == "inside_share_by_stores_then_alpha_within_markets"
assert RULES["store_scope"] == "common_industry_ksic_minus_excluded_codes"
assert RULES["no_flow"] == "use_p"
assert common.get(settings_main, "flow.dedup") == "drop_exact_duplicate_rows"
assert common.get(settings_main, "flow.overlay") == "point_in_market"

OUT_DIR = AC.out_dir("강남춘천_적용")
TABLE_NAME = "상권_업종_날"
OUTSIDE = RULES["outside_label"]
INDUSTRIES, INDUSTRY_NAME = AC.common_industries()
N_INDUSTRIES = len(INDUSTRIES)
STORE_SNAPSHOT = common.get(settings_main, "market_area.main_snapshot")
CRS = common.get(settings_main, "market_area.crs")
EXCLUDED_STORE_CODES = common.get(settings_main, "market_area.exclude_store_codes")

# 업종 코드 -> 배열에서 몇 번째인지, 그리고 같은 순서의 업종 이름 목록
INDUSTRY_INDEX = {}
INDUSTRY_NAMES = []
for position, code in enumerate(INDUSTRIES):
    INDUSTRY_INDEX[code] = position
    INDUSTRY_NAMES.append(INDUSTRY_NAME[code])

# ---- α 읽기
alpha_file = AC.out_dir(AC.VALIDATION_DIR) / AC.ALPHA_TABLE_FILE
alpha_table = pd.read_csv(alpha_file, dtype={"ksic_group": str})
CHOSEN = alpha_table["chosen"].iloc[0]
assert CHOSEN in ("industry", "common")
# 맨 아래 "공통 α" 줄은 ksic_group이 비어 있어서 여기서 빠짐
alpha_table = alpha_table[alpha_table["ksic_group"].isin(INDUSTRIES)]
alpha_table = alpha_table.set_index("ksic_group").reindex(INDUSTRIES)
assert alpha_table["alpha_used"].between(0, 1).all()
ALPHA_BY_INDUSTRY = alpha_table["alpha_used"].to_numpy(float)

if CHOSEN == "industry":
    chosen_name = "업종별 α"
else:
    chosen_name = "공통 α"
alpha_by_name = {}
for name, alpha in zip(INDUSTRY_NAMES, ALPHA_BY_INDUSTRY):
    alpha_by_name[name] = float(alpha)
print(f"α: 경기 검증 판정 = {chosen_name} |", alpha_by_name)

# ---- 나눌 매출: 팀 공유 표에서 강남·춘천만
team_table_path = common.paths()["results_dir"] / "experiments" / "team_tables" / "지역_업종_날.parquet"
region_sales_rows = pd.read_parquet(team_table_path, columns=["date", "data", "region", "ksic_group", "amount"])
region_sales_rows = region_sales_rows[region_sales_rows["data"].eq("강남·춘천")].copy()
region_sales_rows["date"] = pd.to_datetime(region_sales_rows["date"])
region_sales_rows["amount"] = region_sales_rows["amount"].astype(float)
REGIONS = list(dict.fromkeys(region_sales_rows["region"]))  # 중복 없이, 나온 순서대로 (강남, 춘천)
DATES = pd.DatetimeIndex(sorted(region_sales_rows["date"].unique()))
N_DAYS = len(DATES)
assert set(region_sales_rows["ksic_group"]) == set(INDUSTRIES)
assert len(region_sales_rows) == len(REGIONS) * N_INDUSTRIES * N_DAYS

# ---- 점포. 세는 범위는 경기 검증 때랑 똑같이 맞춘다
stores = common.processed("stores06")
is_snapshot = stores["snapshot"].eq(STORE_SNAPSHOT)
is_region = stores["region"].isin(REGIONS)
is_common_industry = stores["ksic_group"].isin(INDUSTRIES)
stores = stores[is_snapshot & is_region & is_common_industry]

# 카드 쪽에서 빠진 업종(컴퓨터, LPG, 복권 등) 점포는 13 노트북처럼 여기서도 뺌
keep_store = ~stores["ksic11"].isin(EXCLUDED_STORE_CODES).to_numpy()
n_excluded_stores = stores[~keep_store].groupby(["region", "ksic_group"]).size()
# 화장품·미용 같은 몇몇 업종은 세세분류로 좁혀서 셈 (D4)
for industry, allowed_codes in settings_stage2["store_ksic11"].items():
    in_industry = stores["ksic_group"].eq(industry).to_numpy()
    code_allowed = stores["ksic11"].isin(allowed_codes).to_numpy()
    wrong_code = in_industry & ~code_allowed
    keep_store = keep_store & ~wrong_code
stores = stores[keep_store]

# 점포마다 어느 상권인지 붙이기
store_to_market = common.processed("market_stores")
store_to_market = store_to_market[store_to_market["snapshot"].eq(STORE_SNAPSHOT)]
store_to_market = store_to_market[["상가업소번호", "market_id"]]
stores = stores.merge(store_to_market, on="상가업소번호", how="left", validate="one_to_one")
assert stores["market_id"].notna().all()
# 주의: 상권 밖 점포는 nan이 아니라 빈 문자열로 들어 있음
stores["market_id"] = stores["market_id"].replace("", np.nan)

markets = common.processed("markets")
markets = markets[markets["snapshot"].eq(STORE_SNAPSHOT) & markets["region"].isin(REGIONS)]
markets = markets.sort_values(["region", "market_id"]).reset_index(drop=True)
assert set(stores["market_id"].dropna()) <= set(markets["market_id"])

n_markets_by_region = markets.groupby("region").size().to_dict()
n_excluded_by_name = n_excluded_stores.rename(index=INDUSTRY_NAME, level=1).to_dict()
print(f"점포({STORE_SNAPSHOT}): 공통 업종 점포 {len(stores):,}개, 상권 {n_markets_by_region} | "
      f"뺀 업종의 짝이라 세지 않은 점포: {n_excluded_by_name}")


# ---- 유동인구 (SKT 요일별 파일)
def read_flow_weekday() -> tuple[pd.DataFrame, dict]:
    """flow_wkdy_pop_YYYYMM.csv 6개를 읽어서 (달, 좌표, 요일) 긴 표로. 달별 중복 행 수도 같이 돌려줌."""
    block_prefix_to_region = common.get(settings_main, "region.flow_block_prefix")
    weekday_columns = RULES["flow_weekday_columns"]
    file_prefix = RULES["flow_table"] + "_"

    monthly_tables = []
    duplicates_dropped = {}
    with zipfile.ZipFile(common.paths()["raw"]["card"]) as zip_file:
        files = common.zip_files(zip_file)
        # zip 안에서 요일별 파일만 골라 달 순서로
        flow_files = []
        for name in files:
            if Path(name).name.startswith(file_prefix) and name.endswith(".csv"):
                flow_files.append(name)
        flow_files = sorted(flow_files)

        for name in flow_files:
            month = Path(name).stem[-6:]  # 파일 이름 끝 6자리가 YYYYMM
            month_table = pd.read_csv(zip_file.open(files[name]), sep="|", dtype={"STD_YM": str, "BLOCK_CD": str})
            duplicates_dropped[month] = int(month_table.duplicated().sum())
            # 12월 파일은 모든 행이 두 번씩 들어 있음
            monthly_tables.append(month_table.drop_duplicates())

    wide = pd.concat(monthly_tables, ignore_index=True)
    assert not wide.duplicated(["STD_YM", "BLOCK_CD", "X_COORD", "Y_COORD"]).any(), "같은 달·소지역·좌표에 값이 다른 행이 둘 있다"
    # 소지역 코드 앞 5자리로 강남/춘천 구분. 둘 다 아니면 버림
    wide["region"] = wide["BLOCK_CD"].str[:5].map(block_prefix_to_region)
    wide = wide[wide["region"].notna()]

    # 요일 열 7개(가로)를 세로로 돌림
    long = wide.melt(id_vars=["STD_YM", "region", "X_COORD", "Y_COORD"], value_vars=list(weekday_columns),
                     var_name="col", value_name="pop")
    long["dow"] = long["col"].map(weekday_columns)  # 0 = 월요일
    assert (long["pop"] >= 0).all()
    long = long.rename(columns={"STD_YM": "month", "X_COORD": "x", "Y_COORD": "y"})
    flow_by_point = long.groupby(["month", "region", "x", "y", "dow"], as_index=False)["pop"].sum()
    return flow_by_point, duplicates_dropped


flow_points, DUPLICATES_DROPPED = read_flow_weekday()
MONTHS = sorted(flow_points["month"].unique())
sales_months = sorted(DATES.strftime("%Y%m").unique())
assert MONTHS == sales_months, "유동인구의 달이 매출의 달과 다르다"

# 격자점이 상권 폴리곤 안에 들어가면 그 상권 것으로 침 (13 노트북 방식 그대로)
points = flow_points[["region", "x", "y"]].drop_duplicates()
point_geometry = gpd.points_from_xy(points["x"], points["y"])
points_geo = gpd.GeoDataFrame(points, geometry=point_geometry, crs=CRS)
market_geometry = markets["geometry_wkt"].map(wkt.loads)
markets_geo = gpd.GeoDataFrame(markets[["market_id", "region"]].copy(), geometry=market_geometry, crs=CRS)
point_to_market = gpd.sjoin(points_geo, markets_geo, predicate="within")
# 강남 점이 춘천 상권에 붙는 일은 없겠지만 혹시 몰라서 같은 지역끼리만 남김
same_region = point_to_market["region_left"].eq(point_to_market["region_right"])
point_to_market = point_to_market[same_region]
point_to_market = point_to_market.rename(columns={"region_left": "region"})
point_to_market = point_to_market[["region", "x", "y", "market_id"]]
assert not point_to_market.duplicated(["region", "x", "y"]).any(), "격자점 하나가 두 상권에 든다"
flow_points = flow_points.merge(point_to_market, on=["region", "x", "y"], how="left")

# 상권 x 달 x 요일 유동인구 (상권 안 격자점 합)
flow_in_markets = flow_points[flow_points["market_id"].notna()]
market_flow = flow_in_markets.groupby(["market_id", "month", "dow"])["pop"].sum()
grid_points_per_market = point_to_market.groupby("market_id").size()
grid_points_per_market = grid_points_per_market.reindex(markets["market_id"]).fillna(0).astype(int)


def summarize_flow(rows: pd.DataFrame) -> pd.Series:
    inside_rows = rows[rows["inside"]]
    summary = {}
    summary["grid_points"] = rows[["x", "y"]].drop_duplicates().shape[0]
    summary["grid_points_in_markets"] = inside_rows[["x", "y"]].drop_duplicates().shape[0]
    summary["flow_share_in_markets"] = inside_rows["pop"].sum() / rows["pop"].sum()
    return pd.Series(summary)


# 유동인구 중 상권 안에 잡히는 비율이 얼마나 되는지 기록용
flow_points_marked = flow_points.assign(inside=flow_points["market_id"].notna())
flow_summary = flow_points_marked.groupby(["region", "month"]).apply(summarize_flow, include_groups=False)
flow_summary = flow_summary.reset_index()
flow_summary["duplicate_rows_dropped"] = flow_summary["month"].map(DUPLICATES_DROPPED)
flow_summary.to_csv(OUT_DIR / "요약_유동인구.csv", index=False, encoding="utf-8-sig")

elapsed = time.time() - START_TIME
print(f"유동인구({RULES['flow_table']}): {len(MONTHS)}개 달, 뺀 중복 행 {DUPLICATES_DROPPED} ({elapsed:.0f}초)")
flow_share_percent = (flow_summary["flow_share_in_markets"] * 100).round(1)
print(flow_summary.assign(flow_share_in_markets=flow_share_percent).to_string(index=False))
grid_point_stats = {}
for region in REGIONS:
    in_region = markets["region"].eq(region).to_numpy()
    counts = grid_points_per_market[in_region]
    grid_point_stats[region] = (int(counts.min()), float(counts.median()))
print("상권마다 격자점 수 (최소, 중앙값):", grid_point_stats)

# ---- 지역별로 나누기
# 날마다 (달, 요일) 짝. 유동인구가 달x요일 단위라 날짜를 이걸로 바꿔서 찾는다
MONTH_WEEKDAY_OF_DAY = list(zip(DATES.strftime("%Y%m"), DATES.dayofweek))
table_parts = []
industry_summaries = []
market_summaries = []
for region in REGIONS:
    market_ids = list(markets.loc[markets["region"].eq(region), "market_id"])
    n_markets = len(market_ids)
    market_index = {}
    for position, market_id in enumerate(market_ids):
        market_index[market_id] = position

    # 상권별 점포 수 (상권, 업종). 상권 밖 점포는 업종별로만 따로 셈
    region_stores = stores[stores["region"].eq(region)]
    stores_in_markets = region_stores[region_stores["market_id"].notna()]
    stores_not_in_markets = region_stores[region_stores["market_id"].isna()]
    store_count = np.zeros((n_markets, N_INDUSTRIES))
    store_market = stores_in_markets["market_id"].map(market_index).to_numpy()
    store_industry = stores_in_markets["ksic_group"].map(INDUSTRY_INDEX).to_numpy()
    np.add.at(store_count, (store_market, store_industry), 1.0)
    outside_industry = stores_not_in_markets["ksic_group"].map(INDUSTRY_INDEX).to_numpy()
    stores_outside = np.bincount(outside_industry, minlength=N_INDUSTRIES).astype(float)
    stores_inside = store_count.sum(axis=0)
    stores_region = store_count.sum(axis=0) + stores_outside

    no_store = []
    for position in np.where(stores_region == 0)[0]:
        no_store.append(INDUSTRY_NAMES[position])
    assert (stores_region > 0).all(), f"{region}: 점포가 하나도 없는 공통 업종이 있다 {no_store}"

    # 1단계. 여기에 유동인구를 섞으면 α가 낮은 업종일수록 상권 총액이 줄어버려서 점포로만 정함
    inside_share = stores_inside / stores_region

    # 2단계. SKT는 달x요일 값 하나뿐이라 같은 달 같은 요일은 전부 같은 값
    usual_flow = np.zeros((n_markets, N_DAYS))
    for market_id in market_ids:
        flow_of_market = []
        for month, weekday in MONTH_WEEKDAY_OF_DAY:
            flow_of_market.append(market_flow.get((market_id, month, weekday), 0.0))  # 값이 없으면 0
        usual_flow[market_index[market_id]] = flow_of_market

    store_share, flow_share, flow_ok = AC.store_and_flow_shares(store_count, usual_flow, settings_alpha)
    # 배열 모양 맞추기: α (업종,) -> (1, 업종, 1), p (상권, 업종) -> (상권, 업종, 1)
    alpha = ALPHA_BY_INDUSTRY[None, :, None]
    store_share_3d = store_share[:, :, None]
    mixed = alpha * store_share_3d + (1 - alpha) * flow_share
    # 유동인구가 전부 0인 날이면 q를 못 만드니 p만 (실제로는 그런 날 없었음)
    weight = np.where(flow_ok[None], mixed, store_share_3d)
    industry_in_markets = stores_inside > 0
    assert np.allclose(weight.sum(axis=0)[industry_in_markets], 1)

    # 이 지역 매출을 (업종, 날) 배열로
    region_rows = region_sales_rows[region_sales_rows["region"].eq(region)]
    region_sales = region_rows.pivot(index="ksic_group", columns="date", values="amount")
    region_sales = region_sales.reindex(index=INDUSTRIES, columns=DATES).to_numpy()

    est_sales = region_sales[None] * inside_share[None, :, None] * weight
    store_share_of_region = inside_share[None, :] * store_share  # = 상권 점포 수 / 지역 전체 점포 수
    est_sales_h1 = region_sales[None] * store_share_of_region[:, :, None]  # 비교용: α=1
    outside_share = 1 - inside_share
    outside_sales = region_sales * outside_share[:, None]

    # 검산: 상권 + 상권 밖 = 구 매출. H1은 점포 수 비율로 바로 나눈 것과 같아야 함
    has_sales = ~np.isnan(region_sales)
    message = f"{region}: 나눈 값의 합이 지역 매출과 다르다"
    total_h4 = est_sales.sum(axis=0) + outside_sales
    total_h1 = est_sales_h1.sum(axis=0) + outside_sales
    assert np.allclose(total_h4[has_sales], region_sales[has_sales]), message
    assert np.allclose(total_h1[has_sales], region_sales[has_sales]), message
    simple_share = store_count / stores_region
    simple_h1 = region_sales[None] * simple_share[:, :, None]
    assert np.allclose(est_sales_h1[:, has_sales], simple_h1[:, has_sales])

    # 긴 표로 펴기. 배열을 (상권, 업종, 날) 크기로 늘린 다음 한 줄로 편다
    shape = (n_markets, N_INDUSTRIES, N_DAYS)

    def spread(values: np.ndarray) -> np.ndarray:
        return np.broadcast_to(values, shape).reshape(-1)

    def blank_if_no_store(values: np.ndarray) -> np.ndarray:
        # 상권 안에 점포가 아예 없는 업종은 p, q가 의미 없어서 nan
        return np.where(industry_in_markets[None, :, None], values, np.nan)

    dates_array = DATES.to_numpy()
    market_id_array = np.array(market_ids, dtype=object)
    industry_name_array = np.array(INDUSTRY_NAMES, dtype=object)
    industry_code_array = np.array(INDUSTRIES, dtype=object)

    p_full = np.broadcast_to(store_share_3d, shape)
    p_column = blank_if_no_store(p_full).reshape(-1)
    q_blanked = blank_if_no_store(flow_share)
    q_column = np.where(flow_ok[None], q_blanked, np.nan).reshape(-1)
    w_column = blank_if_no_store(weight).reshape(-1)

    market_rows = pd.DataFrame({
        "date": spread(dates_array[None, None, :]),
        "region": region,
        "market_id": spread(market_id_array[:, None, None]),
        "is_outside": 0,
        "industry": spread(industry_name_array[None, :, None]),
        "ksic_group": spread(industry_code_array[None, :, None]),
        "region_amount": spread(region_sales[None]),
        "inside_share": spread(inside_share[None, :, None]),
        "n_store": spread(store_count[:, :, None]).astype(int),
        "alpha": spread(ALPHA_BY_INDUSTRY[None, :, None]),
        "p": p_column,
        "q": q_column,
        "w": w_column,
        "est_amount": est_sales.reshape(-1),
        "est_amount_h1": est_sales_h1.reshape(-1)})

    # "상권 밖" 줄. 이게 있어야 지역·업종·날로 더했을 때 구 매출이 그대로 나옴
    outside_shape = (N_INDUSTRIES, N_DAYS)

    def spread_outside(values: np.ndarray) -> np.ndarray:
        return np.broadcast_to(values, outside_shape).reshape(-1)

    outside_rows = pd.DataFrame({
        "date": spread_outside(dates_array[None, :]),
        "region": region,
        "market_id": OUTSIDE,
        "is_outside": 1,
        "industry": spread_outside(industry_name_array[:, None]),
        "ksic_group": spread_outside(industry_code_array[:, None]),
        "region_amount": region_sales.reshape(-1),
        "inside_share": spread_outside(inside_share[:, None]),
        "n_store": spread_outside(stores_outside[:, None]).astype(int),
        "alpha": spread_outside(ALPHA_BY_INDUSTRY[:, None]),
        "p": np.nan,
        "q": np.nan,
        "w": np.nan,
        "est_amount": outside_sales.reshape(-1),
        "est_amount_h1": outside_sales.reshape(-1)})
    table_parts.append(market_rows)
    table_parts.append(outside_rows)

    # 업종별 요약. h4_vs_h1 = H4가 H1이랑 다른 상권에 놓은 금액 / 상권에 간 매출
    sales_by_industry = np.nansum(region_sales, axis=1)
    sales_to_markets = sales_by_industry * inside_share
    moved = np.nansum(np.abs(est_sales - est_sales_h1), axis=(0, 2))
    sales_to_markets_or_nan = np.where(sales_to_markets > 0, sales_to_markets, np.nan)  # 0으로 나누기 방지
    industry_summaries.append(pd.DataFrame({
        "region": region,
        "industry": INDUSTRY_NAMES,
        "ksic_group": INDUSTRIES,
        "sales_share": sales_by_industry / sales_by_industry.sum(),
        "stores": stores_region.astype(int),
        "stores_in_markets": stores_inside.astype(int),
        "inside_share": inside_share,
        "markets": n_markets,
        "markets_with_store": (store_count > 0).sum(axis=0),
        "alpha": ALPHA_BY_INDUSTRY,
        "days_without_flow": (~flow_ok).sum(axis=1),
        "h4_vs_h1": moved / sales_to_markets_or_nan}))

    # 상권별 요약 (6개월 합)
    est_by_market = np.nansum(est_sales, axis=(1, 2))
    est_by_market_h1 = np.nansum(est_sales_h1, axis=(1, 2))
    stores_by_market = store_count.sum(axis=1)
    flow_by_market = usual_flow.sum(axis=1)
    market_summaries.append(pd.DataFrame({
        "region": region,
        "market_id": market_ids,
        "stores": stores_by_market.astype(int),
        "grid_points": grid_points_per_market.reindex(market_ids).to_numpy(),
        "store_share": stores_by_market / store_count.sum(),
        "flow_share": flow_by_market / usual_flow.sum(),
        "est_h1": est_by_market_h1,
        "est_h4": est_by_market,
        "change": est_by_market / est_by_market_h1 - 1}))

    elapsed = time.time() - START_TIME
    n_blank_cells = int((~has_sales).sum())
    print(f"  {region}: 상권 {n_markets}개, 공통 업종 점포 {int(stores_region.sum()):,}개 가운데 "
          f"상권 안 {int(stores_inside.sum()):,}개, 매출이 빈칸인 업종·날 {n_blank_cells}개 "
          f"({elapsed:.0f}초)", flush=True)

# ---- 저장
table = pd.concat(table_parts, ignore_index=True)
# 업종은 가나다순 말고 팀이 정한 순서로
table["industry_order"] = table["ksic_group"].map(INDUSTRY_INDEX)
table = table.sort_values(["region", "is_outside", "market_id", "industry_order", "date"], kind="stable")
table = table.drop(columns="industry_order").reset_index(drop=True)

# 줄 수 확인: 지역마다 (상권 수 + 상권 밖 1) x 업종 x 날
expected_rows = 0
for region in REGIONS:
    n_markets = markets["region"].eq(region).sum()
    expected_rows += (n_markets + 1) * N_INDUSTRIES * N_DAYS
assert len(table) == expected_rows
assert not table.duplicated(["region", "market_id", "ksic_group", "date"]).any()

# 표로 만든 뒤에도 한 번 더 검산
key = ["region", "ksic_group", "date"]
added_up = table.groupby(key)[["est_amount", "est_amount_h1"]].sum(min_count=1)
actual_amount = region_sales_rows.set_index(key)["amount"]
added_up = added_up.join(actual_amount)
assert np.allclose(added_up["est_amount"], added_up["amount"], equal_nan=True)
assert np.allclose(added_up["est_amount_h1"], added_up["amount"], equal_nan=True)

# csv 크기 줄이려고 반올림
for column in ("inside_share", "p", "q", "w"):
    table[column] = table[column].round(6)
for column in ("est_amount", "est_amount_h1"):
    table[column] = table[column].round(2)
table["date"] = table["date"].dt.strftime("%Y-%m-%d")
csv_path = OUT_DIR / f"{TABLE_NAME}.csv"
parquet_path = OUT_DIR / f"{TABLE_NAME}.parquet"
table.to_csv(csv_path, index=False, encoding="utf-8-sig")
table.to_parquet(parquet_path, index=False)
FILE_MB = {}
FILE_MB["csv"] = csv_path.stat().st_size / 1e6
FILE_MB["parquet"] = parquet_path.stat().st_size / 1e6

industry_summary = pd.concat(industry_summaries, ignore_index=True)
market_summary = pd.concat(market_summaries, ignore_index=True)
industry_summary.to_csv(OUT_DIR / "요약_업종별.csv", index=False, encoding="utf-8-sig")
market_summary.to_csv(OUT_DIR / "요약_상권별.csv", index=False, encoding="utf-8-sig")


# ---- 화면 출력
def as_percent(frame: pd.DataFrame, columns: list) -> pd.DataFrame:
    shown = frame.copy()
    for column in columns:
        shown[column] = (shown[column] * 100).round(1)
    return shown


print(f"\n{TABLE_NAME}: {len(table):,}행 × {table.shape[1]}열, "
      f"csv {FILE_MB['csv']:.0f}MB, parquet {FILE_MB['parquet']:.0f}MB")
print("\n== 업종별: 상권 전체 몫(1단계)과, H4가 H1과 다르게 나눈 금액의 비율(상권에 간 매출 대비 %)")
print(as_percent(industry_summary, ["sales_share", "inside_share", "h4_vs_h1"]).to_string(index=False))

# 지역 매출 중 상권에 간 비율. 1단계에 α를 안 쓰니까 H1이랑 같아야 정상
market_rows_all = table[table["is_outside"].eq(0)]
est_by_region = market_rows_all.groupby("region")[["est_amount", "est_amount_h1"]].sum()
sales_by_region = region_sales_rows.groupby("region")["amount"].sum()
est_by_region = est_by_region.join(sales_by_region)
share_to_markets = est_by_region["est_amount"] / est_by_region["amount"] * 100
share_to_markets = share_to_markets.round(1).to_dict()
same_as_h1 = bool(np.allclose(est_by_region["est_amount"], est_by_region["est_amount_h1"]))
print("\n== 지역별: 공통 업종 매출 가운데 상권에 간 몫 (%)", share_to_markets, "| H1도 같음:", same_as_h1)

# H4가 H1이랑 다르게 놓은 금액 (날 x 상권 x 업종 칸마다 차이의 절댓값을 더함)
difference = (market_rows_all["est_amount"] - market_rows_all["est_amount_h1"]).abs()
moved_by_region = market_rows_all.assign(d=difference).groupby("region")[["d", "est_amount_h1"]].sum()
moved_share = moved_by_region["d"] / moved_by_region["est_amount_h1"] * 100
moved_share = moved_share.round(1).to_dict()
print("   H4가 H1과 다르게 나눈 금액 ÷ 상권에 간 매출 (%, 날 × 상권 × 업종):", moved_share)

print("\n== 상권별: 7~12월 추정 매출이 H1에서 H4로 바뀌는 비율 (%). 지역마다 가장 많이 늘고 주는 상권 3개씩")
for region in REGIONS:
    by_change = market_summary[market_summary["region"].eq(region)].sort_values("change")
    most_decreased = by_change.head(3)
    most_increased = by_change.tail(3)
    extremes = pd.concat([most_decreased, most_increased])
    extremes = as_percent(extremes, ["store_share", "flow_share", "change"])
    extremes["est_h1"] = (extremes["est_h1"] / 1e8).round(1)  # 억 원
    extremes["est_h4"] = (extremes["est_h4"] / 1e8).round(1)
    print(extremes.to_string(index=False))
    change = by_change["change"]
    n_big_change = int((change.abs() > 0.1).sum())
    print(f"   {region}: 바뀌는 비율의 분포 (%) 최소 {change.min() * 100:.1f}, 중앙값 {change.median() * 100:.1f}, "
          f"최대 {change.max() * 100:.1f} | ±10% 넘게 바뀌는 상권 {n_big_change}개 / {len(by_change)}개")

# ---- 열_설명.md (팀원용. 표 넘길 때 같이 줌)
market_counts = []
for region in REGIONS:
    market_counts.append(f"{region} {n_markets_by_region[region]}개")
markets_text = ", ".join(market_counts)

# 설명서 안의 "업종 | α | 상권 전체 몫" 표
alpha_lines = []
for position, industry in enumerate(INDUSTRIES):
    inside_share_cells = []
    for region in REGIONS:
        is_this_row = industry_summary["region"].eq(region) & industry_summary["ksic_group"].eq(industry)
        inside_share_value = industry_summary.loc[is_this_row, "inside_share"].iloc[0]
        inside_share_cells.append(f"{inside_share_value * 100:.1f}%")
    inside_share_text = " | ".join(inside_share_cells)
    alpha_lines.append(f"| {INDUSTRY_NAME[industry]} | {ALPHA_BY_INDUSTRY[position]:.2f} | {inside_share_text} |")
alpha_rows = "\n".join(alpha_lines)
n_blank_rows = int(table["region_amount"].isna().sum())
doc = f"""# 상권 × 공통 업종 × 날 추정 매출: 열 설명

만든 것: `experiments/allocation_alpha/apply_gangnam_chuncheon.py` ({pd.Timestamp.now():%Y-%m-%d %H:%M}). 설정은 `experiments/allocation_alpha/alpha_settings.md`.

파일은 `{TABLE_NAME}` 하나입니다({len(table):,}행 × {table.shape[1]}열, csv {FILE_MB['csv']:.0f}MB). 같은 내용의 `.parquet`({FILE_MB['parquet']:.0f}MB)가 함께 있습니다.

```python
import pandas as pd
t = pd.read_parquet("{TABLE_NAME}.parquet")
t = pd.read_csv("{TABLE_NAME}.csv", encoding="utf-8-sig", dtype={{"ksic_group": str}})
```

- **한 행 = 지역 × 상권 × 공통 업종 × 날**입니다. 지역은 {', '.join(REGIONS)}이고 상권은 {markets_text}(밀집 중심 상권, 상가정보 {STORE_SNAPSHOT})입니다. 날은 {DATES.min():%Y-%m-%d}부터 {DATES.max():%Y-%m-%d}까지 {N_DAYS}일입니다.
- 지역마다 상권이 아닌 줄이 하나 더 있습니다. `market_id`가 "{OUTSIDE}"인 줄이고, 상권에 나누지 않은 매출이 들어 있습니다.
  그래서 **같은 지역·업종·날의 `est_amount`를 모두 더하면 그 지역의 매출(`region_amount`)과 같습니다.**
- **상권별 값은 실제 매출이 아니라 추정입니다.** 구·시 단위 카드 매출을 점포 수와 유동인구로 나눈 값입니다. 모든 결과는 탐색적입니다.
- **카드 값이 들어 있습니다. GitHub에 올리지 말고 팀 드라이브로만 나눕니다.**

## 어떻게 나눴나

1. **상권 전체 몫**(`inside_share`): 그 지역 그 업종 점포 가운데 상권 안에 있는 점포의 비중입니다. 나머지는 "{OUTSIDE}" 줄로 갑니다. 여기에는 α를 쓰지 않습니다.
2. **상권끼리 나누기**(`w`): `w = α·p + (1 − α)·q`
   - `p`: 상권의 그 업종 점포 수 ÷ 상권 안 그 업종 점포 수
   - `q`: 그 업종 점포가 있는 상권끼리의 평소 유동인구 비중. 평소 유동인구는 SK텔레콤 요일별 일평균(그 달의 그 요일)입니다. 그 업종 점포가 없는 상권은 0입니다
   - `α`: 경기 9개 시의 행정동 실제 매출로 정한 값(아래 표). 1이면 점포 비중만 씁니다
3. `est_amount` = `region_amount` × `inside_share` × `w`

`est_amount_h1`은 α를 1로 둔 값(점포 비중만, H1)입니다. 두 열을 견주면 유동인구를 섞어서 달라진 만큼을 볼 수 있습니다.

| 공통 업종 | α | 상권 전체 몫 ({' / '.join(REGIONS)}) |
|---|---|---|
{alpha_rows}

## 열

| 열 | 뜻 |
|---|---|
| date | 날짜 |
| region | 지역: {', '.join(REGIONS)} |
| market_id | 상권 번호(전처리 결과 `markets`와 같음). "{OUTSIDE}"은 상권에 나누지 않은 몫 |
| is_outside | 1이면 "{OUTSIDE}" 줄 |
| industry, ksic_group | 공통 업종 이름({N_INDUSTRIES}개)과 바탕이 되는 KSIC 11차 소분류 코드. 팀 공유 표(`지역_업종_날`)와 같음 |
| region_amount | 그 지역 그 업종 그날의 카드 매출(원). 팀 공유 표의 `amount`. **같은 지역·업종·날의 모든 줄에 같은 값이 들어 있으니 더하면 안 됩니다** |
| inside_share | 상권 전체 몫(1단계). 지역 × 업종마다 한 값 |
| n_store | 그 상권의 그 업종 점포 수("{OUTSIDE}" 줄은 상권 밖 점포 수) |
| alpha | 그 업종의 α |
| p, q, w | 상권끼리의 점포 비중, 유동인구 비중, 나누는 비율. 같은 지역·업종·날의 상권을 더하면 1. "{OUTSIDE}" 줄과, 상권 안에 그 업종 점포가 하나도 없는 업종은 빈칸 |
| est_amount | 추정 매출(원), H4 |
| est_amount_h1 | 추정 매출(원), H1(점포 비중만) |

## 알아 둘 것

1. **13 노트북의 상권 금액과 단위가 다릅니다.** 13 노트북은 KSIC 소분류 묶음(종합 소매를 셋으로 나눔)으로 7\\~12월 합계를 나누고, 짝이 되는 점포가 없는 카드 업종(백화점, 면세점, 쇼핑몰 등)은 뺍니다.
   이 표는 공통 업종 {N_INDUSTRIES}개 × 날이고, **"종합 소매"에 백화점·면세점·쇼핑몰 매출이 들어 있습니다.** 이 매출도 종합 소매 점포(편의점, 슈퍼마켓 등) 수와 유동인구로 나뉩니다.
2. `region_amount`가 빈칸인 줄({n_blank_rows:,}개)은 그 업종의 첫 결제일 전이거나 마지막 결제일 뒤입니다(팀 공유 표와 같음). 추정 매출도 빈칸입니다.
3. 점포는 {STORE_SNAPSHOT} 상가정보 한 시점입니다. 공통 업종에 넣는 점포의 범위는 경기 검증과 같고(다섯 업종은 KSIC 세세분류로 좁힘), 강남·춘천 카드에서 뺀 업종의 짝이 되는 점포({', '.join(EXCLUDED_STORE_CODES)})는 세지 않았습니다.
4. 유동인구는 격자 좌표점이 상권 안에 있으면 그 상권의 값으로 봤습니다. 요일별 파일은 달마다 요일별 값이 하나라, 공휴일은 그 요일의 값을 씁니다.
5. α는 경기의 "시 → 행정동"에서 정한 값이고, 여기서 쓰는 것은 "구·시 → 상권"입니다. 유동인구를 만든 곳도 다릅니다(경기는 경기도 시군 민간데이터, 강남·춘천은 SK텔레콤). 검증 결과와 한계는 `experiments/allocation_alpha/reports/검증_요약.md`에 있습니다.
"""
(OUT_DIR / "열_설명.md").write_text(doc, encoding="utf-8")
print(f"\n열_설명.md 씀 | {common.rel(OUT_DIR)} | 모두 {time.time() - START_TIME:.0f}초")
