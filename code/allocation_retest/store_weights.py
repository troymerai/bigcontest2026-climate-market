"""점포 무게: 점포를 1개씩 세지 않고 종류마다 다른 무게로 세어 점포 비중 p를 다시 만든다.

    conda activate 26bigcontest
    python code/allocation_retest/store_weights.py     # diagnose_errors.py, pair_regions.py 다음에 (약 3분)

- 앞의 실험(compare_methods.py)에서 오차의 대부분이 점포 비중 p에서 나왔다: 큰 매장도 편의점도 똑같이 1개로 센다.
  여기서는 α와 유동인구 비중 q는 그대로 두고 p만 바꾼다: p = 그 행정동 점포들의 무게 합 ÷ 시 전체 점포들의 무게 합.
- 점포의 종류를 정하는 방법 네 가지 (settings.md allocation_retest.store_weights)
  1) 세세분류: 표준산업분류의 가장 잘게 나눈 코드 (예: 종합 소매 안의 슈퍼마켓, 편의점)
  2) 큰 매장 이름: 상호명에 백화점·아울렛·대형마트 이름이 든 점포와 나머지
  3) 건물 크기: 같은 건물에 든 점포 수의 구간
  4) 셋을 합침: 세세분류 × 큰 매장 × 건물 크기. 점포가 적은 종류는 더 굵은 종류로 묶는다
- 무게는 행정동의 하루 평균 매출을 종류별 점포 수로 맞춰 구한다 (무게는 0 이상). 시마다 매출 수준이 달라 시마다 배율 하나를 함께 맞춘다.
- 검증: 시 하나를 빼고 나머지 8개 시로 종류와 무게, α를 정한 뒤, 뺀 시에서 오차를 잰다. 뺀 시의 매출은 무게를 배우는 데 쓰지 않는다.
- 결과 (dataset/results/allocation_retest/점포_무게/)
  - 방식_비교.csv, 방식_비교_업종별.csv, 방식_비교_시별.csv
  - 무게.csv              모든 시로 배운 무게 (업종 × 종류)
  - 큰_칸.csv             앞의 진단에서 오차가 컸던 칸의 실제 몫과 방식마다의 점포 몫
  - 대응_지역.csv         대응 지역 안에서 다시 잰 오차 (지금 방식 대 가장 나은 방식)
  - 강남_확인.csv         강남 행정동의 서울 추정매출 몫과 방식마다의 점포 몫의 거리
  - 적용_가능성.csv       강남·춘천 점포의 종류 구성 (경기와 견줌)
- 모든 결과는 탐색적이다. 12·13 노트북과 웹페이지의 상권 배분은 바꾸지 않는다.
"""
import io
import re
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import nnls

import retest_common
from retest_common import common

STARTED = time.time()
pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 40)

METHOD_COUNT = "점포 수 (지금 방식)"
METHOD_SUBTYPE = "세세분류 무게"
METHOD_NAME = "큰 매장 이름 무게"
METHOD_BUILDING = "건물 크기 무게"
METHOD_ALL = "셋을 합친 무게"
# 방식마다 종류를 정하는 열. 여러 줄이면 앞줄(잘게 나눈 것)부터 보고, 점포가 적으면 다음 줄로 묶는다
KIND_LEVELS = {
    METHOD_SUBTYPE: [["ksic11"]],
    METHOD_NAME: [["big_name"]],
    METHOD_BUILDING: [["size_bin"]],
    METHOD_ALL: [["ksic11", "big_name", "size_bin"], ["ksic11", "big_name"], ["ksic11"]],
}
WEIGHTED_METHODS = list(KIND_LEVELS)
OTHER_KIND = "기타"
BIG, NOT_BIG = "큰 매장", "보통"
FIT_ROUNDS = 5                          # 무게와 시마다의 배율을 번갈아 맞추는 횟수
STORE_ONLY_SUFFIX = " + 점포 비중만"


# ==============================================================================================================
# 1. 점포 표: 점포마다 공통 업종, 세세분류, 큰 매장 이름 여부, 같은 건물의 점포 수 구간
# ==============================================================================================================
def add_store_features(stores: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """상호명으로 큰 매장 여부(big_name), 건물관리번호로 같은 건물의 점포 수 구간(size_bin)을 붙인다.

    stores는 업종을 거르기 전의 모든 점포여야 한다 (같은 건물의 점포 수는 모든 업종을 센다).
    """
    names = stores["상호명"].astype(str).str.replace(r"\s+", "", regex=True)
    include = "|".join(re.escape(word) for word in rules["big_store_names"]["include"])
    exclude = "|".join(re.escape(word) for word in rules["big_store_names"]["exclude"])
    is_big = names.str.contains(include) & ~names.str.contains(exclude)
    building_size = stores.groupby(["region", "건물관리번호"])["상가업소번호"].transform("size")
    low, high = rules["building_size_bins"]
    bin_labels = np.array([f"건물 1~{low - 1}", f"건물 {low}~{high - 1}", f"건물 {high} 이상"])
    return stores.assign(big_name=np.where(is_big, BIG, NOT_BIG), size_bin=bin_labels[np.digitize(building_size, [low, high])])


def common_industry_stores(stores: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """공통 업종의 점포만 남긴다 (검증용 표 alloc_stores와 같은 범위: 결정 D4의 세세분류 좁히기 포함). 열: city, dong, g, ksic11, big_name, size_bin, name."""
    codes, _ = retest_common.industries()
    narrow = common.get(cfg, "allocation_alpha.gyeonggi_validation.store_ksic11")
    keep = stores["ksic_group"].isin(codes).to_numpy()
    for group, allowed in narrow.items():
        keep &= ~(stores["ksic_group"].eq(group).to_numpy() & ~stores["ksic11"].isin(allowed).to_numpy())
    kept = stores[keep]
    return pd.DataFrame({"city": kept["region"].to_numpy(), "dong": kept["행정동코드"].astype(str).to_numpy(), "g": kept["ksic_group"].to_numpy(),
                         "ksic11": kept["ksic11"].astype(str).to_numpy(), "big_name": kept["big_name"].to_numpy(),
                         "size_bin": kept["size_bin"].to_numpy(), "name": kept["상호명"].to_numpy()})


def gyeonggi_stores(cfg: dict, rules: dict) -> pd.DataFrame:
    """경기 검증 9개 시의 점포 (검증용 표와 같은 시점의 상가정보)."""
    validation = common.get(cfg, "allocation_alpha.gyeonggi_validation")
    stores = common.processed("gg_stores14")
    stores = stores[stores["snapshot"].eq(validation["store_snapshot"]) & stores["region"].isin(validation["cities"])]
    return common_industry_stores(add_store_features(stores, rules), cfg)


# ==============================================================================================================
# 2. 종류와 무게
# ==============================================================================================================
def kind_name(stores: pd.DataFrame, columns: list[str]) -> pd.Series:
    """점포마다 종류 이름 (예: "47121 · 큰 매장 · 건물 50 이상")."""
    name = stores[columns[0]].astype(str)
    for column in columns[1:]:
        name = name + " · " + stores[column].astype(str)
    return name


def fit_kinds(training_stores: pd.DataFrame, levels: list, min_stores: int) -> list:
    """배우는 시들에서 점포가 min_stores개 이상인 (업종, 종류 이름)을 굵기 단계마다 구한다. 반환: [(열 목록, 허용하는 (업종, 종류 이름) 집합)]."""
    allowed_by_level = []
    for columns in levels:
        counts = training_stores.groupby([training_stores["g"], kind_name(training_stores, columns)]).size()
        allowed_by_level.append((columns, set(counts[counts >= min_stores].index)))
    return allowed_by_level


def apply_kinds(stores: pd.DataFrame, allowed_by_level: list) -> pd.Series:
    """점포마다 종류를 붙인다. 잘게 나눈 단계부터 보고, 허용된 종류가 아니면 다음 단계로, 끝까지 없으면 "기타"."""
    kind = pd.Series(OTHER_KIND, index=stores.index, dtype=object)
    assigned = pd.Series(False, index=stores.index)
    for columns, allowed in allowed_by_level:
        name = kind_name(stores, columns)
        is_allowed = pd.Series(list(zip(stores["g"], name)), index=stores.index).isin(allowed)
        take = ~assigned & is_allowed
        kind[take] = name[take]
        assigned |= take
    return kind


def learn_weights(stores: pd.DataFrame, kinds: pd.Series, dong_daily_sales: pd.Series, rules: dict) -> dict:
    """업종 × 종류마다 점포 하나의 무게. 그 업종 점포들의 평균 무게가 1이 되게 맞춘다. 반환: {(업종, 종류): 무게}.

    stores, kinds          배우는 시들의 점포와 그 종류
    dong_daily_sales       배우는 시들의 모든 행정동 × 업종의 하루 평균 매출 (index: city, dong, g)
    맞추는 식: 행정동의 하루 평균 매출 ≈ 시의 배율 × Σ_종류 (무게 × 그 종류의 점포 수). 무게는 0 이상.
    """
    assert rules["fit"] == "nonnegative_least_squares"
    counts = stores.assign(kind=kinds.to_numpy()).groupby(["g", "city", "dong", "kind"]).size()
    industries_with_stores = set(counts.index.get_level_values("g"))
    weights = {}
    for industry, sales in dong_daily_sales.groupby(level="g"):
        if industry not in industries_with_stores:
            continue
        sales = sales.droplevel("g")
        table = counts.xs(industry, level="g").unstack("kind", fill_value=0).reindex(sales.index, fill_value=0)
        design = table.to_numpy(float)
        target = sales.to_numpy(float)
        city_of_row = sales.index.get_level_values("city").to_numpy()
        scale = np.ones(len(target))
        for _ in range(FIT_ROUNDS):
            weight, _ = nnls(design, target / scale)
            fitted = design @ weight
            for city in np.unique(city_of_row):
                rows = city_of_row == city
                if fitted[rows].sum() > 0 and target[rows].sum() > 0:
                    scale[rows] = target[rows].sum() / fitted[rows].sum()
        n_stores = design.sum(axis=0)
        mean_weight = (weight @ n_stores) / n_stores.sum()
        if mean_weight <= 0:
            weight = np.ones_like(weight)
        else:
            weight = np.maximum(weight, rules["min_weight_ratio"] * mean_weight)
        weight = weight / ((weight @ n_stores) / n_stores.sum())
        for kind, value in zip(table.columns, weight):
            weights[(industry, kind)] = float(value)
    return weights


def store_weight(stores: pd.DataFrame, kinds: pd.Series, weights: dict) -> np.ndarray:
    """점포마다 무게. 배운 적이 없는 (업종, 종류)는 1."""
    return np.array([weights.get(key, 1.0) for key in zip(stores["g"], kinds)])


def weighted_store_counts(stores: pd.DataFrame, weight: np.ndarray, region: retest_common.Region) -> np.ndarray:
    """[행정동, 업종] 그 지역의 행정동마다 점포 무게의 합."""
    codes, _ = retest_common.industries()
    in_region = (stores["city"].eq(region.city) & stores["dong"].isin(region.dongs)).to_numpy()
    dong_position = {dong: position for position, dong in enumerate(region.dongs)}
    industry_position = {code: position for position, code in enumerate(codes)}
    weighted = np.zeros((len(region.dongs), len(codes)))
    np.add.at(weighted, (stores.loc[in_region, "dong"].map(dong_position).to_numpy(), stores.loc[in_region, "g"].map(industry_position).to_numpy()),
              weight[in_region])
    return weighted


def weighted_store_share(weighted: np.ndarray, base_store_share: np.ndarray) -> np.ndarray:
    """무게로 센 점포 비중 p [행정동, 업종]. 그 업종 점포가 지역에 하나도 없으면 지금 방식의 p(똑같이 나눔)를 쓴다."""
    total = weighted.sum(axis=0)
    return np.where(total > 0, weighted / np.where(total > 0, total, 1), base_store_share)


# ==============================================================================================================
# 3. 검증: 시 하나를 빼고 종류·무게·α를 정해 뺀 시에서 잰다
# ==============================================================================================================
def evaluate(method: str, cities: list, regions: dict, base_share: dict, flow_share: dict, stores: pd.DataFrame,
             dong_daily_sales: pd.Series, rules: dict) -> dict:
    """방식 하나의 검증 결과. 반환하는 것은 모두 뺀 시의 값이다.

    error_alpha, error_store_only   시 → [업종, 날] 절대 오차 (α를 고른 것, 점포 비중만 쓴 것)
    period_abs_error                시 → 기간 전체로 묶은 뒤의 절대 오차 합
    store_share, weighted, alpha_index   시 → 그 시를 뺀 채 만든 p [행정동, 업종], 무게 합 [행정동, 업종], 고른 α의 위치 [업종]
    """
    alphas = retest_common.alpha_candidates()
    result = {name: {} for name in ("error_alpha", "error_store_only", "period_abs_error", "store_share", "weighted", "alpha_index")}
    for held_out in cities:
        training_cities = [city for city in cities if city != held_out]
        in_training = stores["city"].isin(training_cities)
        if method == METHOD_COUNT:
            weight = np.ones(len(stores))
        else:
            allowed = fit_kinds(stores[in_training], KIND_LEVELS[method], rules["min_stores_per_kind"])
            kinds = apply_kinds(stores, allowed)
            weights = learn_weights(stores[in_training], kinds[in_training], dong_daily_sales.loc[training_cities], rules)
            weight = store_weight(stores, kinds, weights)
        weighted = {city: weighted_store_counts(stores, weight, regions[city]) for city in cities}
        store_share = {city: weighted_store_share(weighted[city], base_share[city]) for city in cities}
        errors = {city: retest_common.abs_error_by_alpha(regions[city].actual, store_share[city], flow_share[city]) for city in cities}
        alpha_index = sum(errors[city].sum(axis=2) for city in training_cities).argmin(axis=0)
        held = regions[held_out]
        allocated = retest_common.allocate(held.total, store_share[held_out], flow_share[held_out], alphas[alpha_index])
        result["error_alpha"][held_out] = errors[held_out][alpha_index, np.arange(len(alpha_index))]
        result["error_store_only"][held_out] = errors[held_out][0]
        result["period_abs_error"][held_out] = float(np.abs((allocated - held.actual).sum(axis=2)).sum())
        result["store_share"][held_out] = store_share[held_out]
        result["weighted"][held_out] = weighted[held_out]
        result["alpha_index"][held_out] = alpha_index
        assert np.allclose(np.abs(allocated - held.actual).sum(axis=0), result["error_alpha"][held_out])
    return result


# ==============================================================================================================
# 4. 대응 지역, 강남 확인, 적용 가능성
# ==============================================================================================================
def pair_region_table(cfg: dict, tables: retest_common.Tables, regions: dict, results: dict, methods: list) -> pd.DataFrame:
    """대응 지역(pair_regions.py의 목록) 안에서 마지막 해의 오차. α는 그 시를 뺀 8개 시로 고른 것, 무게도 그 시를 빼고 배운 것이다."""
    eval_year = retest_common.rules(cfg)["pair_regions"]["eval_year"]
    units = pd.read_csv(retest_common.out_dir("대응_지역") / "대응_지역_목록.csv", encoding="utf-8-sig")
    units = units[units["used"]]
    n_industries = len(retest_common.industries()[0])
    cell_rows = []
    for unit in units.drop_duplicates("unit").itertuples():
        city_region = regions[unit.city]
        if unit.level == "시":
            region = city_region
        else:
            unit_dongs = pd.Series(city_region.dongs)
            # 구의 행정동은 코드 앞 5자리가 같다. 목록의 구 이름과 맞는 앞자리를 pair_regions.py와 같은 방법으로 찾는다
            prefix = DISTRICT_PREFIX[unit.unit]
            region = retest_common.build_region(tables, cfg, unit.city, name=unit.unit, dong_prefix=prefix)
            assert set(region.dongs) <= set(unit_dongs)
        positions = [city_region.dongs.index(dong) for dong in region.dongs]
        base_share, flow_share, _ = retest_common.store_and_flow_shares(region)
        in_eval = region.days["year"].eq(eval_year).to_numpy()
        row = {"unit": unit.unit, "sales": region.total[:, in_eval].sum()}
        for method in methods:
            store_share = weighted_store_share(results[method]["weighted"][unit.city][positions], base_share)
            error = retest_common.abs_error_by_alpha(region.actual, store_share, flow_share)
            alpha_index = results[method]["alpha_index"][unit.city]
            row[method] = error[alpha_index, np.arange(n_industries)][:, in_eval].sum()
        cell_rows.append(row)
    by_unit = pd.DataFrame(cell_rows).set_index("unit")
    rows = []
    for (target, set_name), group in units.groupby(["target", "set"], sort=False):
        members = by_unit.loc[list(group["unit"])]
        for scope, part in [("묶음 전체", members)] + [(unit, members.loc[[unit]]) for unit in group["unit"]]:
            row = {"target": target, "set": set_name, "unit": scope}
            for method in methods:
                row[method] = part[method].sum() / part["sales"].sum()
            rows.append(row)
    return pd.DataFrame(rows)


def district_prefixes(cfg: dict, tables: retest_common.Tables, cities: list) -> dict:
    """"수원시 권선구" → 그 구 행정동코드의 앞 5자리 (pair_regions.py와 같은 방법)."""
    sys.path.insert(0, str(retest_common.ROOT / "code" / "pair_region"))
    import build_candidates

    _, dong_names = build_candidates.city_centers(cfg, cities)
    district_of_dong = dong_names.set_index("dong_code")["district_name"]
    prefixes = {}
    for city in cities:
        for dong in tables.sales.loc[tables.sales["city"].eq(city), "dong"].unique():
            district_name = district_of_dong.get(dong, "")
            if district_name:
                prefixes[f"{city} {district_name}"] = dong[:5]
    return prefixes


DISTRICT_PREFIX = {}


def target_region_stores(cfg: dict, rules: dict) -> pd.DataFrame:
    """강남·춘천의 공통 업종 점포 (주 시점의 상가정보). 행정동 이름이 바뀐 곳은 settings.md region.dong_renames로 맞춘다."""
    stores = common.processed("stores06")
    stores = stores[stores["snapshot"].eq(common.get(cfg, "market_area.main_snapshot"))]
    table = common_industry_stores(add_store_features(stores, rules), cfg)
    renames = {entry["from_adm_cd8_mois"]: entry["to_adm_cd8_mois"] for entry in common.get(cfg, "region.dong_renames")}
    table["dong"] = table["dong"].replace(renames)
    return table


def gangnam_check(cfg: dict, target_stores: pd.DataFrame, final_models: dict) -> pd.DataFrame:
    """강남 행정동의 서울 추정매출 몫(공식 데이터셋 04)과 점포 몫의 거리 Σ|점포 몫 − 추정매출 몫|. 낮을수록 가깝다.

    서비스 업종과 세세분류의 짝은 12 노트북이 쓰는 것(settings.md market_area.amount_range.band_pairs)만 쓴다.
    추정매출도 추정값이라, 어느 쪽이 "맞다"가 아니라 무게를 준 몫이 그쪽으로 가까워지는지만 본다.
    """
    amount_rules = common.get(cfg, "market_area.amount_range")
    archive = zipfile.ZipFile(common.paths()["dataset_dir"] / common.get(cfg, "paths.raw")["sales_dong"])
    inner = [info for info in archive.infolist() if "2025" in info.filename]
    assert len(inner) == 1
    inner_archive = zipfile.ZipFile(io.BytesIO(archive.read(inner[0])))
    sales = pd.read_csv(io.BytesIO(inner_archive.read(inner_archive.infolist()[0])), encoding="cp949",
                        usecols=["기준_년분기_코드", "행정동_코드", "서비스_업종_코드_명", "당월_매출_금액"])
    renames = {entry["from_adm_cd8_mois"]: entry["to_adm_cd8_mois"] for entry in common.get(cfg, "region.dong_renames")}
    sales["dong"] = sales["행정동_코드"].astype(str).replace(renames)
    gangnam = target_stores[target_stores["city"].eq("강남")]
    sales = sales[sales["기준_년분기_코드"].isin(amount_rules["band_quarters"]) & sales["dong"].isin(gangnam["dong"].unique())]
    rows = []
    for service, ksic_codes in amount_rules["band_pairs"].items():
        service_sales = sales[sales["서비스_업종_코드_명"].eq(service)].groupby("dong")["당월_매출_금액"].sum()
        service_stores = gangnam[gangnam["ksic11"].isin(ksic_codes)]
        dongs = sorted(set(service_sales.index) | set(service_stores["dong"]))
        sales_share = (service_sales / service_sales.sum()).reindex(dongs, fill_value=0.0)
        row = {"service": service, "n_stores": len(service_stores), "n_dongs": len(dongs)}
        for method in [METHOD_COUNT] + WEIGHTED_METHODS:
            if method == METHOD_COUNT:
                weight = np.ones(len(service_stores))
            else:
                allowed, weights = final_models[method]
                weight = store_weight(service_stores, apply_kinds(service_stores, allowed), weights)
            weighted = pd.Series(weight, index=service_stores["dong"].to_numpy()).groupby(level=0).sum()
            store_share = (weighted / weighted.sum()).reindex(dongs, fill_value=0.0)
            row[method] = float((store_share - sales_share).abs().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def composition_table(stores_by_area: dict, final_models: dict) -> pd.DataFrame:
    """지역마다 공통 업종 점포의 종류 구성: 큰 매장 이름, 건물 크기, 그리고 경기에서 배운 종류에 들지 못해 "기타"가 된 비율."""
    allowed, _ = final_models[METHOD_ALL]
    subtype_allowed, _ = final_models[METHOD_SUBTYPE]
    rows = []
    for area, stores in stores_by_area.items():
        size_share = stores["size_bin"].value_counts(normalize=True)
        row = {"area": area, "n_stores": len(stores), "big_name_share": float(stores["big_name"].eq(BIG).mean()),
               "other_kind_share_subtype": float(apply_kinds(stores, subtype_allowed).eq(OTHER_KIND).mean()),
               "other_kind_share_all": float(apply_kinds(stores, allowed).eq(OTHER_KIND).mean())}
        for label, share in size_share.sort_index().items():
            row[f"{label} 비율"] = float(share)
        rows.append(row)
    return pd.DataFrame(rows)


# ==============================================================================================================
# 5. 실행
# ==============================================================================================================
def main():
    cfg = common.load()
    rules = retest_common.rules(cfg)["store_weights"]
    out = retest_common.out_dir("점포_무게")
    codes, names = retest_common.industries()
    name_of = dict(zip(codes, names))
    tables = retest_common.load_tables()
    cities = common.get(cfg, "allocation_alpha.gyeonggi_validation.cities")
    regions = {city: retest_common.build_region(tables, cfg, city) for city in cities}
    base_share, flow_share = {}, {}
    for city, region in regions.items():
        base_share[city], flow_share[city], _ = retest_common.store_and_flow_shares(region)
    DISTRICT_PREFIX.update(district_prefixes(cfg, tables, cities))

    # 점포 표가 검증용 표의 점포 수와 같은지 확인
    stores = gyeonggi_stores(cfg, rules)
    for city in cities:
        counted = weighted_store_counts(stores, np.ones(len(stores)), regions[city])
        assert np.array_equal(counted, regions[city].store_count), f"{city}: 점포 수가 검증용 표와 다르다"
    retest_common.log(f"점포 {len(stores):,}개 (공통 업종). 점포 수가 검증용 표와 같음 | 큰 매장 이름 {int(stores['big_name'].eq(BIG).sum()):,}개 | "
                      f"건물 크기 {stores['size_bin'].value_counts().sort_index().to_dict()}", STARTED)

    # 행정동 × 업종의 하루 평균 매출 (무게를 배울 때의 목표)
    daily_rows = []
    for city, region in regions.items():
        mean_daily = region.actual.mean(axis=2)
        for dong_position, dong in enumerate(region.dongs):
            for industry_position, code in enumerate(codes):
                daily_rows.append((city, dong, code, mean_daily[dong_position, industry_position]))
    dong_daily_sales = pd.DataFrame(daily_rows, columns=["city", "dong", "g", "daily"]).set_index(["city", "dong", "g"])["daily"].sort_index()

    # ------------------------------------------------------------------------------------------------------
    # 1) 방식마다 검증
    # ------------------------------------------------------------------------------------------------------
    methods = [METHOD_COUNT] + WEIGHTED_METHODS
    results = {}
    for method in methods:
        results[method] = evaluate(method, cities, regions, base_share, flow_share, stores, dong_daily_sales, rules)
        retest_common.log(f"검증 끝: {method}", STARTED)
    total_sales = sum(region.actual.sum() for region in regions.values())

    error_columns = {method: results[method]["error_alpha"] for method in methods}
    error_columns |= {method + STORE_ONLY_SUFFIX: results[method]["error_store_only"] for method in methods}
    frame = retest_common.error_frame(regions, error_columns)
    summary = retest_common.wape_summary(frame, methods, cfg, reference=METHOD_COUNT).drop(columns=["group", "sales"])
    store_only = retest_common.wape_summary(frame, [method + STORE_ONLY_SUFFIX for method in methods], cfg).set_index("method")["wape"]
    summary["wape_store_only"] = [store_only[method + STORE_ONLY_SUFFIX] for method in methods]
    summary["wape_period"] = [sum(results[method]["period_abs_error"].values()) / total_sales for method in methods]
    by_city = frame.groupby("region")[methods].sum()
    summary["cities_better"] = [int((by_city[method] < by_city[METHOD_COUNT]).sum()) if method != METHOD_COUNT else np.nan for method in methods]
    previous = pd.read_csv(retest_common.previous_result_dir() / "검증_판정.csv", encoding="utf-8-sig").iloc[0]
    baseline = summary.set_index("method").loc[METHOD_COUNT]
    assert abs(baseline["wape"] - previous["wape_ind"]) < 1e-12 and abs(baseline["wape_store_only"] - previous["wape_h1"]) < 1e-12, \
        "무게를 모두 1로 둔 값이 지금 방식의 검증 결과와 다르다"
    summary.to_csv(out / "방식_비교.csv", index=False, encoding="utf-8-sig")
    retest_common.log("1) 방식 비교 (WAPE %. wape = α를 고른 것, wape_store_only = 점포 비중만, wape_period = 기간 전체로 묶은 뒤). "
                      "무게를 모두 1로 둔 값이 지금 방식의 검증 결과와 같음\n"
                      + retest_common.percent(summary, ["wape", "lo", "hi", "diff", "diff_lo", "diff_hi", "wape_store_only", "wape_period"], 2).to_string(index=False), STARTED)
    for by, file_name in (("industry", "방식_비교_업종별.csv"), ("region", "방식_비교_시별.csv")):
        table = retest_common.wape_summary(frame, methods, cfg, by=by).pivot_table(index=by, columns="method", values="wape", sort=False)[methods]
        table["sales_share"] = frame.groupby(by, sort=False)["sales"].sum() / frame["sales"].sum()
        table.reset_index().to_csv(out / file_name, index=False, encoding="utf-8-sig")
        retest_common.log(f"   {file_name}\n" + (table * 100).round(1).to_string(), STARTED)
    best_method = summary.loc[summary["method"].isin(WEIGHTED_METHODS)].sort_values("wape").iloc[0]["method"]

    # ------------------------------------------------------------------------------------------------------
    # 2) 모든 시로 배운 무게
    # ------------------------------------------------------------------------------------------------------
    final_models, weight_rows = {}, []
    for method in WEIGHTED_METHODS:
        allowed = fit_kinds(stores, KIND_LEVELS[method], rules["min_stores_per_kind"])
        kinds = apply_kinds(stores, allowed)
        weights = learn_weights(stores, kinds, dong_daily_sales, rules)
        final_models[method] = (allowed, weights)
        counts = stores.groupby([stores["g"], kinds]).size()
        for (industry, kind), n_stores in counts.items():
            weight_rows.append({"method": method, "industry": name_of[industry], "kind": kind, "n_stores": int(n_stores),
                                "weight": weights.get((industry, kind), 1.0)})
    weight_table = pd.DataFrame(weight_rows)
    weight_table.to_csv(out / "무게.csv", index=False, encoding="utf-8-sig")
    shown = weight_table[weight_table["method"].eq(best_method)].sort_values(["industry", "weight"], ascending=[True, False])
    retest_common.log(f"2) 모든 시로 배운 무게 ({best_method}. 그 업종 점포의 평균이 1)\n" + shown.drop(columns="method").round(2).to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 3) 앞의 진단에서 오차가 컸던 칸: 실제 몫과 방식마다의 점포 몫
    # ------------------------------------------------------------------------------------------------------
    big_cells = pd.read_csv(retest_common.out_dir("진단") / "오차_큰_칸.csv", encoding="utf-8-sig", dtype={"dong": str}).head(12)
    cell_rows = []
    for cell in big_cells.itertuples():
        region = regions[cell.city]
        dong_position, industry_position = region.dongs.index(cell.dong), names.index(cell.industry)
        row = {"city": cell.city, "dong_name": cell.dong_name, "industry": cell.industry,
               "actual_share": region.actual[dong_position, industry_position].sum() / region.actual[:, industry_position].sum()}
        for method in methods:
            row[method] = results[method]["store_share"][cell.city][dong_position, industry_position]
        cell_rows.append(row)
    cell_table = pd.DataFrame(cell_rows)
    cell_table.to_csv(out / "큰_칸.csv", index=False, encoding="utf-8-sig")
    retest_common.log("3) 오차가 컸던 칸의 실제 몫과 점포 몫 (%)\n" + retest_common.percent(cell_table, ["actual_share"] + methods).to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 4) 대응 지역
    # ------------------------------------------------------------------------------------------------------
    pair_table = pair_region_table(cfg, tables, regions, results, [METHOD_COUNT, best_method])
    pair_table.to_csv(out / "대응_지역.csv", index=False, encoding="utf-8-sig")
    retest_common.log("4) 대응 지역 안에서 (마지막 해의 WAPE %)\n" + retest_common.percent(pair_table, [METHOD_COUNT, best_method]).to_string(index=False), STARTED)

    # ------------------------------------------------------------------------------------------------------
    # 5) 강남 확인, 6) 적용 가능성
    # ------------------------------------------------------------------------------------------------------
    target_stores = target_region_stores(cfg, rules)
    gangnam_table = gangnam_check(cfg, target_stores, final_models)
    gangnam_table.to_csv(out / "강남_확인.csv", index=False, encoding="utf-8-sig")
    retest_common.log("5) 강남: 서울 추정매출의 행정동 몫과 점포 몫의 거리 Σ|점포 몫 − 추정매출 몫| (낮을수록 가까움)\n"
                      + gangnam_table.round(3).to_string(index=False), STARTED)
    areas = {"경기 9개 시": stores, "강남": target_stores[target_stores["city"].eq("강남")], "춘천": target_stores[target_stores["city"].eq("춘천")]}
    composition = composition_table(areas, final_models)
    composition.to_csv(out / "적용_가능성.csv", index=False, encoding="utf-8-sig")
    share_columns = [column for column in composition.columns if column not in ("area", "n_stores")]
    retest_common.log("6) 점포의 종류 구성 (%)\n" + retest_common.percent(composition, share_columns).to_string(index=False), STARTED)
    retest_common.log(f"저장: {common.rel(out)}", STARTED)


if __name__ == "__main__":
    main()
