"""짝 지역 후보 표 만들기: 경기의 시·구·행정동 × 공통 업종 × 날.

    conda activate 26bigcontest
    python code/pair_region/build_candidates.py

- 후보 지역 = 주 분석 8개 시 + 더해 보는 시(settings.md pair_region.candidates.extra_cities), 그리고 그 시의 구와 행정동.
- 매출은 새로 추정하지 않고 더하기만 한다. 업종은 팀 공유 표와 같은 공통 업종(code/team_tables/의 표)으로 모은다.
  - 시 단위: 전처리 결과 gg_day_city_ind (시 × 업종 × 날)
  - 구·행정동 단위: 상권 배분 가중치 α 단계가 만든 행정동 × 업종 × 날 표 (dataset/results/allocation/경기_행정동_요약/card_dong_ind_day.parquet)
- 날씨(일최고기온, 일강수량)는 시마다 한 관측소의 값이고, 구·행정동은 그 시의 값을 그대로 쓴다.
  주 분석 8개 시는 전처리 결과 gg_weather_daily를 쓰고, 더해 보는 시는 같은 규칙(전처리 단계 9)으로 원자료에서 다시 만든다.
  다시 만든 값이 8개 시에서 전처리 결과와 같은지 확인한다.
- 날씨 품질 규칙(settings.md pair_region.candidates): 관측소가 시 중심에서 너무 멀면 그 시를, 빈 시각이 많은 해는 그 해를 뺀다.
- 결과 (dataset/results/pair_region/후보_지역/, 카드 값이 들어 있어 git에 올리지 않는다):
  - 후보_지역_업종_날.parquet   후보로 남은 지역의 지역 × 공통 업종 × 날
  - 후보_목록.csv              모든 단위와, 후보로 남았는지·빠진 이유
  - 날씨_점검.csv              시 × 해마다 관측소, 시 중심까지 거리, 빈 시각 비율, 쓰는지
"""
import fnmatch
import io
import time
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd

import pair_common
from pair_common import analysis, common

STARTED = time.time()
LEVEL_CITY, LEVEL_DISTRICT, LEVEL_DONG = "시", "구", "행정동"
WEATHER_COLUMNS = ["tmax_day", "rain_sum_day"]
KMA_COLUMNS = {"지점": "station", "일시": "time", "기온(°C)": "temp", "강수량(mm)": "rain",
               "최고기온(°C)": "tmax", "최저기온(°C)": "tmin"}


def log(message: str):
    print(f"[{time.time() - STARTED:5.0f}초] {message}", flush=True)


# ==============================================================================================================
# 1. 날씨: 시마다 일최고기온과 일강수량 (전처리 단계 9와 같은 규칙)
# ==============================================================================================================
def read_weather_raw(cfg: dict, stations: set) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """기상 원자료(공식 데이터셋 13)에서 stations의 (시간 자료, 일 자료, 지점 위치)를 읽는다."""
    archive = zipfile.ZipFile(common.paths()["raw"]["gg_weather"])
    files = common.zip_files(archive)

    def read_csv(name: str) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(archive.read(files[name])), encoding="cp949")

    def read_pattern(pattern: str) -> pd.DataFrame:
        names = sorted(name for name in files if fnmatch.fnmatchcase(name, pattern))
        assert names, pattern
        table = pd.concat([read_csv(name) for name in names], ignore_index=True).rename(columns=KMA_COLUMNS)
        return table[table["station"].isin(stations)]

    hourly = pd.concat([read_pattern("ASOS_시간_*.csv"), read_pattern("AWS_시간_*.csv")], ignore_index=True)
    hourly["time"] = pd.to_datetime(hourly["time"])
    daily = pd.concat([read_pattern("ASOS_일_2*.csv"), read_pattern("AWS_일_*.csv")], ignore_index=True)
    daily["date"] = pd.to_datetime(daily["time"])
    # 강수 빈칸: 같은 시각에 기온이 관측됐으면 0 (settings.md weather.missing.rain_blank_to_zero)
    assert common.get(cfg, "weather.missing.rain_blank_to_zero") == "when_temp_observed"
    hourly.loc[hourly["temp"].notna(), "rain"] = hourly.loc[hourly["temp"].notna(), "rain"].fillna(0)

    locations = pd.concat([read_csv("관측지점정보_ASOS.csv"), read_csv("관측지점정보_AWS.csv")], ignore_index=True)
    locations = locations.sort_values(["지점", "시작일"]).groupby("지점").tail(1)      # 지점마다 가장 최근 위치
    return hourly, daily, locations


def city_weather(hourly: pd.DataFrame, daily: pd.DataFrame, primary: int, fill_from, days: pd.DatetimeIndex) -> pd.DataFrame:
    """시 하나의 날마다 값. 주 관측소(primary)의 빈 시각·날은 fill_from 관측소로 채운다.

    반환: date, tmax_day, rain_sum_day, missing_hours(주 관측소의 기온이 비어 있던 시각 수).
    """
    hours = pd.date_range(days.min(), days.max() + pd.Timedelta(hours=23), freq="h")
    hours = hours[hours.normalize().isin(days)]

    def hourly_of(station: int) -> pd.DataFrame:
        rows = hourly[hourly["station"].eq(station)].drop_duplicates("time").set_index("time")
        return rows[["temp", "rain"]].reindex(hours)

    def daily_of(station: int) -> pd.DataFrame:
        rows = daily[daily["station"].eq(station)].drop_duplicates("date").set_index("date")
        return rows[["tmax"]].reindex(days)

    by_hour = hourly_of(primary)
    by_day = daily_of(primary)
    missing_hour = by_hour["temp"].isna()
    if fill_from is not None:
        by_hour.loc[missing_hour, ["temp", "rain"]] = hourly_of(fill_from).loc[missing_hour].to_numpy()
        missing_day = by_day["tmax"].isna()
        by_day.loc[missing_day, ["tmax"]] = daily_of(fill_from).loc[missing_day].to_numpy()
    day_of_hour = by_hour.index.normalize()
    return pd.DataFrame({
        "date": days,
        "tmax_day": by_day["tmax"].to_numpy(),
        "rain_sum_day": by_hour["rain"].groupby(day_of_hour).sum(min_count=1).reindex(days).to_numpy(),
        "missing_hours": missing_hour.groupby(day_of_hour).sum().reindex(days).to_numpy(),
    })


def city_centers(cfg: dict, cities: list[str]) -> tuple[dict, pd.DataFrame]:
    """행정동 경계(공식 데이터셋 08)에서 (시 중심점, 경기 행정동 이름표: 행정동코드 8자리 → 시·구·동 이름)."""
    with zipfile.ZipFile(common.paths()["raw"]["boundary"]) as archive:
        files = common.zip_files(archive)
        boundary_name = next(name for name in files if name.endswith(common.get(cfg, "region.boundary_file")))
        boundary = gpd.read_file(io.BytesIO(archive.read(files[boundary_name])))
    centers = {}
    name_rows = []
    for city in cities:
        city_dongs = boundary[boundary["adm_nm"].str.startswith(f"경기도 {city}")]
        centers[city] = city_dongs.to_crs(5179).union_all().centroid
        for dong in city_dongs.itertuples():
            _, city_and_district, dong_name = dong.adm_nm.split(" ", 2)
            district_name = city_and_district[len(city):]            # "수원시장안구" → "장안구", 구가 없는 시는 빈 글자
            name_rows.append({"dong_code": dong.adm_cd2[:8], "district_name": district_name, "dong_name": dong_name})
    return centers, pd.DataFrame(name_rows).drop_duplicates("dong_code")


def station_distance_km(locations: pd.DataFrame, station: int, center) -> float:
    """관측소와 시 중심 사이 거리(km)."""
    row = locations[locations["지점"].eq(station)].iloc[0]
    point = gpd.GeoSeries(gpd.points_from_xy([row["경도"]], [row["위도"]]), crs=4326).to_crs(5179).iloc[0]
    return round(center.distance(point) / 1000, 1)


def build_weather(cfg: dict, rules: dict, calendar: pd.DataFrame, centers: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(시 × 날의 날씨, 시 × 해마다의 점검표). 점검표의 used가 참인 해만 후보에 쓴다."""
    main_cities = common.get(cfg, "gyeonggi.cities.main")
    main_stations = common.get(cfg, "gyeonggi.stations")
    extra_stations = rules["candidates"]["extra_cities"]
    station_of = {city: main_stations[city] for city in main_cities} | extra_stations
    needed = {entry[role] for entry in station_of.values() for role in ("primary", "fill_from") if entry[role] is not None}
    hourly, daily, locations = read_weather_raw(cfg, needed)
    days = pd.DatetimeIndex(calendar["date"])
    hours_per_year = calendar.groupby("year").size() * 24

    weather_parts = []
    check_rows = []
    for city, entry in station_of.items():
        weather = city_weather(hourly, daily, entry["primary"], entry["fill_from"], days).assign(city=city)
        weather["year"] = weather["date"].dt.year
        distance = station_distance_km(locations, entry["primary"], centers[city])
        missing_share = weather.groupby("year")["missing_hours"].sum() / hours_per_year
        for year, share in missing_share.items():
            too_far = distance > rules["candidates"]["max_station_km"]
            too_empty = share > rules["candidates"]["max_missing_hour_share"]
            reason = "관측소가 시 중심에서 멀다" if too_far else ("주 관측소의 빈 시각이 많다" if too_empty else "")
            check_rows.append({"city": city, "year": year, "is_main_city": city in main_cities,
                               "primary_station": entry["primary"], "fill_station": entry["fill_from"],
                               "station_km": distance, "missing_hour_share": round(float(share), 4),
                               "used": not (too_far or too_empty), "reason": reason})
        weather_parts.append(weather)
    weather = pd.concat(weather_parts, ignore_index=True)
    checks = pd.DataFrame(check_rows)

    # 다시 만든 값이 전처리 결과(gg_weather_daily, 주 분석 8개 시)와 같은지 확인
    processed = common.processed("gg_weather_daily").copy()
    processed["date"] = pd.to_datetime(processed["date"])
    compared = weather.merge(processed, left_on=["city", "date"], right_on=["region", "date"], suffixes=("", "_processed"))
    assert len(compared) == len(main_cities) * len(days), "주 분석 8개 시의 날씨 행 수가 전처리 결과와 다르다"
    for column in WEATHER_COLUMNS:
        difference = (compared[column] - compared[f"{column}_processed"]).abs().max()
        assert difference < 1e-9, f"{column}: 전처리 결과와 다르다 (가장 큰 차이 {difference})"
    log(f"날씨: 다시 만든 값이 전처리 결과와 같음 (8개 시 × {len(days)}일, {WEATHER_COLUMNS})")
    return weather[["city", "date", "year"] + WEATHER_COLUMNS], checks


# ==============================================================================================================
# 2. 카드 매출: 단위(시·구·행정동) × 공통 업종 × 날
# ==============================================================================================================
def to_common_industry(rows: pd.DataFrame, cfg: dict, code_to_group: pd.Series) -> pd.DataFrame:
    """경기 업종 코드를 공통 업종의 소분류로 바꾸고, 분석 제외 업종과 공통 업종에 넣지 않은 업종의 행을 뺀다."""
    rows = rows[~rows["card_tpbuz_cd"].isin(analysis.gg_excluded(cfg))]
    rows = rows.assign(ksic_group=rows["card_tpbuz_cd"].map(code_to_group))
    return rows[rows["ksic_group"].notna()]


def fill_empty_days(sales: pd.DataFrame, unit_days: pd.DataFrame) -> pd.DataFrame:
    """단위 × 업종마다 그 단위가 쓰는 모든 날의 행을 만들고, 결제 행이 없는 날은 0원으로 둔다 (팀 공유 표와 같은 방식)."""
    cells = sales[["unit", "ksic_group"]].drop_duplicates()
    full = cells.merge(unit_days, on="unit")
    full = full.merge(sales, on=["unit", "ksic_group", "date"], how="left")
    full["amount"] = full["amount"].fillna(0.0)
    return full


def unit_sales(rows: pd.DataFrame, unit_days: pd.DataFrame) -> pd.DataFrame:
    """rows(unit, ksic_group, date, amount)를 단위 × 업종 × 날로 더하고 빈 날을 채운다. 단위가 쓰지 않는 날의 행은 버린다."""
    summed = rows.groupby(["unit", "ksic_group", "date"], as_index=False)["amount"].sum()
    summed = summed.merge(unit_days, on=["unit", "date"])
    return fill_empty_days(summed, unit_days)


# ==============================================================================================================
# 3. 실행
# ==============================================================================================================
def main():
    cfg = common.load()
    rules = pair_common.rules(cfg)
    out = pair_common.out_dir("후보_지역")
    years = rules["gyeonggi_years"]
    main_cities = common.get(cfg, "gyeonggi.cities.main")
    extra_cities = list(rules["candidates"]["extra_cities"])
    cities = main_cities + extra_cities
    codes, code_to_name = pair_common.common_industries()
    mapping = pd.read_csv(pair_common.TEAM_TABLE_DIR / "gg_industry_ksic.csv", dtype=str, encoding="utf-8")
    code_to_group = mapping[mapping["ksic_group"].ne("-")].set_index("card_tpbuz_cd")["ksic_group"]
    zero_share_limit = common.get(cfg, "card.age.sparse_zero_day_share")

    calendar = analysis.gg_calendar(cfg)
    calendar = calendar[calendar["year"].isin(years)].reset_index(drop=True)
    days_per_year = calendar.groupby("year").size()

    # 날씨와 품질 점검
    centers, dong_names = city_centers(cfg, cities)
    weather, weather_checks = build_weather(cfg, rules, calendar, centers)

    # 시마다 쓰는 해: 카드 자료가 그 해 7~12월에 모두 있고, 날씨 품질 규칙을 지나간 해
    city_card = analysis.gg_card("gg_day_city_ind", filters=[("city", "in", cities)])
    city_card = city_card[city_card["date"].isin(calendar["date"])].rename(columns={"amt": "amount"})
    card_days = city_card.drop_duplicates(["city", "date"]).assign(year=lambda rows: rows["date"].dt.year)
    card_days = card_days.groupby(["city", "year"]).size().rename("card_days").reset_index()
    weather_checks = weather_checks.merge(card_days, on=["city", "year"], how="left").fillna({"card_days": 0})
    weather_checks["card_days"] = weather_checks["card_days"].astype(int)
    no_card = weather_checks["card_days"] < weather_checks["year"].map(days_per_year)
    weather_checks.loc[no_card & weather_checks["reason"].eq(""), "reason"] = "카드 자료가 그 해 7~12월에 없다"
    weather_checks["used"] = weather_checks["used"] & ~no_card
    weather_checks.to_csv(out / "날씨_점검.csv", index=False, encoding="utf-8-sig")
    used_years = weather_checks[weather_checks["used"]].groupby("city")["year"].apply(list).to_dict()
    log("시마다 쓰는 해: " + ", ".join(f"{city} {used_years.get(city, [])}" for city in cities))
    city_days = calendar[["date", "year"]].merge(
        pd.DataFrame([{"city": city, "year": year} for city, city_years in used_years.items() for year in city_years]), on="year")

    # 시 단위
    city_rows = to_common_industry(city_card, cfg, code_to_group).assign(unit=lambda rows: rows["city"])
    unit_days = city_days.rename(columns={"city": "unit"})[["unit", "date"]]
    city_table = unit_sales(city_rows[["unit", "ksic_group", "date", "amount"]], unit_days)
    city_table["level"], city_table["city"] = LEVEL_CITY, city_table["unit"]
    parts = [city_table]
    log(f"시 단위: {city_table['unit'].nunique()}개 시, {len(city_table):,}행")

    # 구·행정동 단위 (행정동 × 업종 × 날 표가 있는 시만)
    dong_path = common.paths()["results_dir"] / "allocation" / "경기_행정동_요약" / "card_dong_ind_day.parquet"
    if not dong_path.exists():
        raise FileNotFoundError(f"{common.rel(dong_path)} 가 없습니다. 먼저 돌리세요: python code/allocation/card_dong.py")
    dong_card = pd.read_parquet(dong_path, columns=["city", "date", "admi_cty_no", "card_tpbuz_cd", "amt"])
    dong_card["date"] = pd.to_datetime(dong_card["date"])
    dong_card = dong_card.rename(columns={"amt": "amount", "admi_cty_no": "dong_code"})
    dong_card = dong_card[dong_card["city"].isin(cities) & dong_card["date"].isin(calendar["date"])]
    dong_card = to_common_industry(dong_card, cfg, code_to_group)
    dong_card = dong_card.merge(dong_names, on="dong_code", how="left")
    dong_card["district_code"] = dong_card["dong_code"].str[:5]
    has_district = dong_card["district_name"].fillna("").ne("")
    dong_card["district_unit"] = np.where(has_district, dong_card["city"] + " " + dong_card["district_name"].fillna(""), "")
    dong_label = dong_card["dong_name"].fillna(dong_card["dong_code"])              # 경계 파일에 없는 코드는 코드 그대로
    dong_card["dong_unit"] = np.where(has_district, dong_card["district_unit"] + " " + dong_label, dong_card["city"] + " " + dong_label)

    # 행정동을 모두 더하면 시 단위 매출과 같아야 한다 (같은 원자료를 다른 방식으로 모은 두 표)
    dong_total = dong_card.groupby("city")["amount"].sum()
    city_total = city_rows[city_rows["city"].isin(dong_total.index)].groupby("city")["amount"].sum()
    assert np.allclose(dong_total, city_total.reindex(dong_total.index), rtol=1e-9), "행정동 합계가 시 단위 매출과 다르다"

    units = rules["candidates"]["units"]
    for level, unit_column in ((LEVEL_DISTRICT, "district_unit"), (LEVEL_DONG, "dong_unit")):
        if level not in units:
            continue
        rows = dong_card[dong_card[unit_column].ne("")].rename(columns={unit_column: "unit"})
        unit_city = rows.drop_duplicates("unit").set_index("unit")["city"]
        unit_days = unit_city.rename("city").reset_index().merge(city_days, on="city")[["unit", "date"]]
        table = unit_sales(rows[["unit", "ksic_group", "date", "amount"]], unit_days)
        table["level"], table["city"] = level, table["unit"].map(unit_city)
        parts.append(table)
        log(f"{level} 단위: {table['unit'].nunique()}개, {len(table):,}행")
    table = pd.concat(parts, ignore_index=True)

    # 분석에 쓰는 칸: 매출 0인 날 비중이 기준 이하 (팀 공유 표와 같은 기준)
    table["is_zero"] = table["amount"].le(0)
    cell_zero_share = table.groupby(["unit", "ksic_group"])["is_zero"].mean().rename("zero_share").reset_index()
    cell_zero_share["cell_used"] = cell_zero_share["zero_share"] <= zero_share_limit
    table = table.merge(cell_zero_share[["unit", "ksic_group", "cell_used"]], on=["unit", "ksic_group"]).drop(columns="is_zero")

    # 후보 목록: 공통 업종이 모두 분석에 쓰는 칸인 단위만 후보로 남긴다
    assert rules["candidates"]["require_all_industries"]
    summary = cell_zero_share.groupby("unit").agg(n_industries=("ksic_group", "nunique"), n_used=("cell_used", "sum")).reset_index()
    unit_info = table.groupby("unit").agg(level=("level", "first"), city=("city", "first"), first_date=("date", "min"),
                                         last_date=("date", "max"), n_days=("date", "nunique"), amount=("amount", "sum")).reset_index()
    candidates = unit_info.merge(summary, on="unit")
    candidates["years"] = candidates["city"].map(lambda city: " ".join(str(year) for year in used_years[city]))
    candidates["is_candidate"] = candidates["n_used"].eq(len(codes))
    candidates["reason"] = np.where(candidates["is_candidate"], "", "빈 날이 많은 업종이 있다")
    candidates["daily_amount_million"] = (candidates.pop("amount") / candidates["n_days"] / 1e6).round(1)
    level_order = {LEVEL_CITY: 0, LEVEL_DISTRICT: 1, LEVEL_DONG: 2}
    candidates = candidates.sort_values(["level", "city", "unit"], key=lambda column: column.map(level_order) if column.name == "level" else column)
    candidates = candidates[["unit", "level", "city", "years", "n_days", "n_industries", "n_used", "daily_amount_million", "is_candidate", "reason"]]
    candidates.to_csv(out / "후보_목록.csv", index=False, encoding="utf-8-sig")

    # 표: 후보로 남은 단위만, 달력과 날씨를 붙여 저장
    kept = table[table["unit"].isin(candidates.loc[candidates["is_candidate"], "unit"])].copy()
    kept["industry"] = kept["ksic_group"].map(code_to_name)
    calendar_columns = ["date", "year", "month", "dow", "is_holiday", "is_chuseok_break", "chuseok_day", "is_month_end"]
    kept = kept.merge(calendar[calendar_columns], on="date").merge(weather.drop(columns="year"), on=["city", "date"], how="left")
    assert kept[WEATHER_COLUMNS].notna().all().all(), "날씨가 빈 날이 있다"
    assert not kept.duplicated(["unit", "industry", "date"]).any()
    for column in ("is_holiday", "is_chuseok_break", "is_month_end", "cell_used"):
        kept[column] = kept[column].astype("int8")
    kept = kept.rename(columns={"unit": "region"})
    kept["data"] = "경기"
    columns = ["data", "level", "city", "region", "industry", "ksic_group", "date", "amount", "cell_used"] + calendar_columns[1:] + WEATHER_COLUMNS
    kept = kept[columns].sort_values(["level", "region", "ksic_group", "date"], kind="stable").reset_index(drop=True)

    # 주 분석 8개 시의 시 단위 값은 팀 공유 표와 날마다 같아야 한다
    team = pd.read_parquet(common.paths()["results_dir"] / common.get(cfg, "modeling.table"),
                           columns=["data", "region", "industry", "date", "amount", "tmax_day", "rain_sum_day"])
    team = team[team["data"].eq("경기")].assign(date=lambda rows: pd.to_datetime(rows["date"]))
    ours = kept[kept["level"].eq(LEVEL_CITY) & kept["region"].isin(main_cities)]
    both = ours.merge(team, on=["region", "industry", "date"], suffixes=("", "_team"), validate="one_to_one")
    assert len(both) == len(ours), "팀 공유 표에 없는 행이 있다"
    assert (both["amount"] == both["amount_team"].astype(float)).all(), "시 단위 매출이 팀 공유 표와 다르다"
    assert np.allclose(both[WEATHER_COLUMNS], both[[f"{column}_team" for column in WEATHER_COLUMNS]]), "날씨가 팀 공유 표와 다르다"
    log(f"확인: 8개 시의 시 단위 매출·날씨가 팀 공유 표와 같음 ({len(both):,}행)")

    kept.to_parquet(out / "후보_지역_업종_날.parquet", index=False)
    counts = candidates.groupby("level")["is_candidate"].agg(["size", "sum"]).reindex([LEVEL_CITY, LEVEL_DISTRICT, LEVEL_DONG])
    log("단위 수(전체 → 후보): " + ", ".join(f"{level} {int(row['size'])} → {int(row['sum'])}" for level, row in counts.iterrows()))
    log(f"저장: {common.rel(out)} | 후보_지역_업종_날.parquet {len(kept):,}행 × {kept.shape[1]}열")


if __name__ == "__main__":
    main()
