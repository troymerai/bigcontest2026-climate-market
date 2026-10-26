"""경기 학습 재료 만들기: 시 매출을 행정동에 나누는 규칙(세세분류 무게, 유동인구 변환)을 배우는 표를 저장소 원자료에서 만든다.

    conda activate 26bigcontest
    python code/allocation/build_inputs.py      (flow16.py, card_dong.py, stage2_build.py 다음에. 약 1분)

규칙은 settings.md allocation.learn (경기 8개 시, 2025년 7~12월, 점포 2025년 10월). 팀원이 음식점 매출로 만든
시 → 행정동 배분 틀의 입력과 같은 뜻의 표를 다운스케일링 업종(공통 업종 가운데 modeling.downscaling_excluded_industries를 뺀 것) 모두에 대해 만든다.

결과 (dataset/results/allocation/경기_학습_입력/, git에 올리지 않는다)
  sales.parquet          시 × 행정동 × 업종(g) × 날의 카드 매출. 행정동은 그 시의 2025년 카드 자료에 나오는 행정동 전부 (매출이 없으면 행이 없다)
  stores.parquet         시 × 행정동 × 업종(g) × 세세분류(subtype)의 점포 수 (상가정보 2025년 10월). 행정동코드를 고친 점포는 fixed 열에 센다
  flow_month.parquet     시 × 행정동 × 달: 월평균 유동인구(flow_mean), 20~39세(age_20_39), 20~59세(age_20_59), 성·연령 8칸(M_20_29 … F_50_59,
                         settings.md allocation.sex_age_groups), 면적(area_m2). 값은 시각마다의 인구의 평균
  flow_hour.parquet      시 × 행정동 × 달 × 시각(0~23): 그 시각 인구의 평균
  flow_weekday.parquet   시 × 행정동 × 달 × 요일(0 = 월요일): 그 요일 하루 평균 인구(시각 평균)의 평균
  만든_기록.md
"""
import io
import time
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import exp_common as X
from exp_common import common

T0 = time.time()
cfg = common.load()
learn = common.get(cfg, "allocation.learn")
validation = common.get(cfg, "allocation.gyeonggi_validation")
crs = common.get(cfg, "market_area.crs")
cities = list(learn["cities"])
year = int(learn["year"])
months = [f"{year}{month:02d}" for month in common.get(cfg, "gyeonggi.period.main_months")]
SUMMARY = X.out_dir("경기_행정동_요약")
OUT = X.out_dir("경기_학습_입력")
NOTES = {}

industries = pd.read_csv(X.HERE.parent / "team_tables" / "common_industries.csv", dtype=str)
excluded = set(common.get(cfg, "modeling.downscaling_excluded_industries"))
industries = industries[~industries["common_name"].isin(excluded)]
groups = list(industries.sort_values("order", key=lambda order: order.astype(int))["ksic_group"])
print(f"업종 {len(groups)}개: {', '.join(industries['common_name'])}")

# ---------------------------------------------------------------------------------------------- 매출 (실제값)
sales = pd.read_parquet(X.out_dir("경기_검증용_표") / "alloc_sales.parquet")
sales = sales[sales["city"].isin(cities) & sales["date"].dt.year.eq(year)]
dong_universe = sales.groupby("city")["dong"].agg(lambda dongs: sorted(set(dongs)))          # 그 시의 2025년 카드 행정동 (모든 공통 업종)
sales = sales[sales["g"].isin(groups)].reset_index(drop=True)
sales.to_parquet(OUT / "sales.parquet", index=False)
NOTES["행정동"] = {city: len(dongs) for city, dongs in dong_universe.items()}
print(f"매출: {len(sales):,}행, 행정동 {NOTES['행정동']} ({time.time() - T0:.0f}초)")

# ---------------------------------------------------------------------------------------------- 행정동 경계 (면적, 점포 행정동 고치기)
with zipfile.ZipFile(common.paths()["raw"]["boundary"]) as boundary_zip:
    files = common.zip_files(boundary_zip)
    name = next(file_name for file_name in files if file_name.endswith(common.get(cfg, "region.boundary_file")))
    boundary = gpd.read_file(io.BytesIO(boundary_zip.read(files[name])))
sgg_of_city = common.get(cfg, "gyeonggi.cities.sgg_codes")
city_of_sgg = {code: city for city, codes in sgg_of_city.items() for code in codes if city in cities}
boundary["city"] = boundary["adm_cd2"].str[:5].map(city_of_sgg)
boundary = boundary[boundary["city"].notna()].copy()
boundary["dong"] = boundary["adm_cd2"].str[:8]
boundary_area = boundary.to_crs(crs).set_index(["city", "dong"]).geometry.area

# ---------------------------------------------------------------------------------------------- 점포 (세세분류)
stores = pd.read_parquet(common.paths()["processed_dir"] / "gg_stores14.parquet",
                         columns=["region", "snapshot", "상가업소번호", "행정동코드", "ksic11", "ksic_group", "경도", "위도"])
stores = stores[stores["snapshot"].eq(learn["store_snapshot"]) & stores["region"].isin(cities) & stores["ksic_group"].isin(groups)].copy()
keep = ~stores["ksic11"].isin(common.get(cfg, "market_area.exclude_store_codes"))
for group, codes in validation["store_ksic11"].items():                                        # 결정 D4: 다섯 업종은 세세분류로 좁힌다
    keep &= ~(stores["ksic_group"].eq(group) & ~stores["ksic11"].isin(codes))
stores = stores[keep].copy()
stores["dong"] = stores["행정동코드"].astype(str)
in_universe = np.array([dong in set(dong_universe[city]) for city, dong in zip(stores["region"], stores["dong"])])
to_fix = stores[~in_universe]
points = gpd.GeoDataFrame(to_fix[["상가업소번호", "region"]].copy(), geometry=gpd.points_from_xy(to_fix["경도"], to_fix["위도"]), crs="EPSG:4326")
joined = gpd.sjoin(points, boundary[["city", "dong", "geometry"]].to_crs("EPSG:4326"), predicate="within")
joined = joined[joined["region"].eq(joined["city"])].drop_duplicates("상가업소번호")
fixed_dong = joined.set_index("상가업소번호")["dong"]
stores["fixed"] = ~in_universe
stores.loc[~in_universe, "dong"] = stores.loc[~in_universe, "상가업소번호"].map(fixed_dong)
still_out = stores["dong"].isna() | ~np.array([dong in set(dong_universe[city]) for city, dong in zip(stores["region"], stores["dong"].fillna(""))])
NOTES["행정동코드를 고친 점포"] = {"카드 행정동에 없는 코드": int((~in_universe).sum()), "경계로 고친 점포": int(fixed_dong.size),
                                  "고친 뒤에도 없는 점포(뺌)": int(still_out.sum()),
                                  "그전 코드": sorted(to_fix["행정동코드"].astype(str).unique())}
stores = stores[~still_out]
store_counts = (stores.groupby(["region", "dong", "ksic_group", "ksic11"]).agg(n=("상가업소번호", "size"), fixed=("fixed", "sum"))
                .reset_index().rename(columns={"region": "city", "ksic_group": "g", "ksic11": "subtype"}))
store_counts.to_parquet(OUT / "stores.parquet", index=False)
print(f"점포: {int(store_counts['n'].sum()):,}개 | 행정동코드를 고친 점포 {NOTES['행정동코드를 고친 점포']} ({time.time() - T0:.0f}초)")

# ---------------------------------------------------------------------------------------------- 유동인구 (행정동 × 날 × 시각 → 달마다)
flow_file = pq.ParquetFile(SUMMARY / "flow16_main_long.parquet")
count_columns = [column for column in flow_file.schema_arrow.names if column.endswith("_CNT")]
young_columns = [f"{sex}_{age}_CNT" for sex in ("M", "F") for age in (20, 25, 30, 35)]
adult_columns = [f"{sex}_{age}_CNT" for sex in ("M", "F") for age in (20, 25, 30, 35, 40, 45, 50, 55)]
assert set(young_columns) <= set(count_columns) and set(adult_columns) <= set(count_columns)
sex_age_groups = common.get(cfg, "allocation.sex_age_groups")                                  # 연령가중 계열의 성·연령 8칸 (5세 구간 두 개씩)
sex_age_columns = list(sex_age_groups)
assert all(set(group["gyeonggi"]) <= set(count_columns) for group in sex_age_groups.values())
flow_columns = ["total", "age_20_39", "age_20_59", *sex_age_columns]
crosswalk = validation["dong_crosswalk"]
first_day, last_day = pd.Timestamp(f"{year}-07-01"), pd.Timestamp(f"{year}-12-31")
parts = []
for group_index in range(flow_file.num_row_groups):
    head = flow_file.read_row_group(group_index, columns=["city", "date"])
    city_values = set(head.column("city").to_pylist())
    dates = pd.to_datetime(pd.Series(head.column("date").to_pylist()))
    if not (city_values & set(cities)) or dates.max() < first_day or dates.min() > last_day:
        continue
    part = flow_file.read_row_group(group_index).to_pandas()
    part["date"] = pd.to_datetime(part["date"])
    part = part[part["city"].isin(cities) & part["date"].between(first_day, last_day)]
    part["total"] = part[count_columns].sum(axis=1)
    part["age_20_39"] = part[young_columns].sum(axis=1)
    part["age_20_59"] = part[adult_columns].sum(axis=1)
    for name, group in sex_age_groups.items():
        part[name] = part[group["gyeonggi"]].sum(axis=1)
    part["dong"] = part["admi_cd"].astype(str).replace(crosswalk)                              # 결정 D1: 이름만 바뀐 동은 카드의 코드로
    parts.append(part.groupby(["city", "dong", "date", "time_cd"], as_index=False)[flow_columns].sum())   # 내·외국인 합 (D3)
flow = pd.concat(parts, ignore_index=True).groupby(["city", "dong", "date", "time_cd"], as_index=False).sum()
flow["month"] = flow["date"].dt.strftime("%Y%m")
flow_dongs = flow.groupby("city")["dong"].agg(set)
missing_flow = {city: sorted(set(dong_universe[city]) - flow_dongs.get(city, set())) for city in cities}
assert not any(missing_flow.values()), f"유동인구가 없는 카드 행정동이 있다: {missing_flow}"
flow = flow[[dong in set(dong_universe[city]) for city, dong in zip(flow["city"], flow["dong"])]]
month_mean = flow.groupby(["city", "dong", "month"], as_index=False)[flow_columns].mean()
month_mean = month_mean.rename(columns={"total": "flow_mean"})
area = boundary_area.rename("area_m2").reset_index()
month_mean = month_mean.merge(area, on=["city", "dong"], how="left")
NOTES["면적을 찾지 못한 행정동"] = sorted(map(tuple, month_mean.loc[month_mean["area_m2"].isna(), ["city", "dong"]].drop_duplicates().to_numpy()))
assert not NOTES["면적을 찾지 못한 행정동"], NOTES["면적을 찾지 못한 행정동"]
month_mean.to_parquet(OUT / "flow_month.parquet", index=False)
hour = flow.groupby(["city", "dong", "month", "time_cd"], as_index=False)["total"].mean().rename(columns={"time_cd": "hour", "total": "population"})
assert hour.groupby(["city", "dong", "month"]).size().eq(24).all(), "24시각이 다 있지 않은 행정동 × 달이 있다"
hour.to_parquet(OUT / "flow_hour.parquet", index=False)
daily = flow.groupby(["city", "dong", "month", "date"], as_index=False)["total"].mean()
daily["weekday"] = daily["date"].dt.dayofweek
weekday = daily.groupby(["city", "dong", "month", "weekday"], as_index=False)["total"].mean().rename(columns={"total": "population"})
assert weekday.groupby(["city", "dong", "month"]).size().eq(7).all(), "일곱 요일이 다 있지 않은 행정동 × 달이 있다"
weekday.to_parquet(OUT / "flow_weekday.parquet", index=False)
print(f"유동인구: 행정동 × 달 {len(month_mean):,}개 ({time.time() - T0:.0f}초)")

# ---------------------------------------------------------------------------------------------- 기록
fix = NOTES["행정동코드를 고친 점포"]
text = f"""# 경기 학습 재료 (만든 기록)

만든 것: `code/allocation/build_inputs.py` ({pd.Timestamp.now():%Y-%m-%d %H:%M}). 규칙은 `settings.md`의 `allocation.learn`. 카드 값이 들어 있어 git에 올리지 않습니다.

- 시: {', '.join(cities)} / 기간: {year}년 7\\~12월 / 점포: 상가정보(공식 데이터셋 14) {learn['store_snapshot']}
- 업종: 공통 업종 {len(groups)}개 (KSIC 소분류 {', '.join(groups)})
- 행정동: 그 시의 {year}년 카드 자료에 나오는 행정동 {sum(NOTES['행정동'].values())}개 ({', '.join(f'{city} {count}' for city, count in NOTES['행정동'].items())})
- 점포 행정동코드 고치기: 카드 행정동에 없는 코드 {fix['카드 행정동에 없는 코드']:,}개 점포(코드 {', '.join(fix['그전 코드'])})를 점포 좌표가 든 행정동 경계(공식 데이터셋 08, {common.get(cfg, 'region.boundary_file')})로 고침: {fix['경계로 고친 점포']:,}개. 고친 뒤에도 없는 점포 {fix['고친 뒤에도 없는 점포(뺌)']}개는 뺌
- 유동인구(공식 데이터셋 16): 내·외국인 합(D3), 옛 코드는 카드 코드로(D1). 값은 시각마다 인구의 평균이고, 같은 시 안의 비율로만 씁니다
"""
(OUT / "만든_기록.md").write_text(text, encoding="utf-8")
print("만든_기록.md | 모두", f"{time.time() - T0:.0f}초 |", common.rel(OUT))
