"""행정동 × 공통 업종 × 연령대 × 날의 카드 매출 만들기 (경기 배분 검증 9개 시).

    conda activate 26bigcontest
    python code/allocation_retest/build_age_sales.py     # 원자료를 다시 읽는다 (약 5분)

- 지금 있는 검증용 표(alloc_sales)는 행정동 × 업종 × 날까지만 있다. 연령대마다 배분 오차를 재려면 연령대까지 나눈 실제 매출이 필요해서,
  공식 데이터셋 12번(경기도 시군 민간데이터 카드소비)을 다시 읽는다. 읽는 방법은 code/allocation/card_dong.py와 같다.
- 시, 날, 행정동, 업종의 범위는 검증용 표와 같게 맞춘다 (settings.md allocation_alpha.gyeonggi_validation, 결정 D1).
- 연령대는 검증용 표의 시 × 업종 × 연령대 표(alloc_city_age_sales)와 같은 묶음이다 (10대에는 0~9세가 들어 있다).
- 결과: dataset/results/allocation_retest/연령대_매출/dong_age_sales.parquet (city, dong, g, age_group, date, amt)
  연령대를 더하면 alloc_sales와 같은지, 행정동을 더하면 alloc_city_age_sales와 같은지 확인한다.
"""
import io
import re
import time
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

import retest_common
from retest_common import common

import preprocess  # noqa: E402  (전처리 단계 8의 읽는 함수를 그대로 쓴다)

STARTED = time.time()


def main():
    cfg = common.load()
    validation_rules = common.get(cfg, "allocation_alpha.gyeonggi_validation")
    cities = set(validation_rules["cities"])
    start_month = validation_rules["city_start_month"]
    period = common.get(cfg, "gyeonggi.period")
    months = {f"{year}{month:02d}" for year in period["main_years"] for month in period["main_months"]}
    code_to_group = retest_common.gyeonggi_code_to_group()
    wanted_codes = pa.array(list(code_to_group.index), pa.string())
    age_codes = common.get(cfg, "gyeonggi.codes")
    age_group_of = {code: group for group, codes in age_codes["age_groups"].items() for code in codes}
    age_group_of |= {code: "10대" for code in age_codes["age_excluded"]}

    archive = zipfile.ZipFile(common.paths()["raw"]["gg_card"])
    archive_files = common.zip_files(archive)
    file_list = pd.read_csv(io.BytesIO(archive.read(archive_files["파일목록.csv"])), encoding="utf-8-sig")
    parts = []
    for position, monthly_zip in enumerate(file_list["새 이름"], start=1):
        month_started = time.time()
        with zipfile.ZipFile(io.BytesIO(archive.read(archive_files[monthly_zip]))) as month_archive:
            for name, info in sorted(common.zip_files(month_archive).items()):
                matched = preprocess.GG_NAME.match(Path(name).name)
                month = matched.group(1) or matched.group(3) or re.search(r"_(\d{6})", monthly_zip).group(1)
                city = matched.group(2)
                if city not in cities or month not in months or month < start_month.get(city, "000000"):
                    continue
                table, _ = preprocess._gg_read_one(month_archive.read(info))
                table = table.filter(pc.is_in(table["card_tpbuz_cd"], value_set=wanted_codes))
                grouped = table.group_by(["date", "admi_cty_no", "card_tpbuz_cd", "age"]).aggregate([("amt", "sum")]).to_pandas()
                grouped["city"] = city
                parts.append(grouped)
                del table
        retest_common.log(f"{position:2d}/{len(file_list)} {monthly_zip}: {time.time() - month_started:.0f}초", STARTED)

    sales = pd.concat(parts, ignore_index=True).rename(columns={"amt_sum": "amt", "admi_cty_no": "dong"})
    sales["date"] = pd.to_datetime(sales["date"])
    sales["g"] = sales["card_tpbuz_cd"].map(code_to_group)
    sales["age_group"] = sales["age"].map(age_group_of)
    assert sales["age_group"].notna().all() and sales["g"].notna().all()
    sales = sales.groupby(["city", "dong", "g", "age_group", "date"], as_index=False)["amt"].sum()

    # 검증용 표와 같은 범위인지 확인
    validation_dir = retest_common.validation_table_dir()
    dong_sales = pd.read_parquet(validation_dir / "alloc_sales.parquet")
    summed_over_age = sales.groupby(["city", "dong", "g", "date"])["amt"].sum()
    expected = dong_sales.set_index(["city", "dong", "g", "date"])["amt"].sort_index()
    assert summed_over_age.sort_index().equals(expected), "연령대를 더한 값이 검증용 표(alloc_sales)와 다르다"
    city_age_sales = pd.read_parquet(validation_dir / "alloc_city_age_sales.parquet")
    summed_over_dong = sales.groupby(["city", "g", "age_group", "date"])["amt"].sum()
    expected = city_age_sales.set_index(["city", "g", "age_group", "date"])["amt"].sort_index()
    assert summed_over_dong.sort_index().equals(expected), "행정동을 더한 값이 검증용 표(alloc_city_age_sales)와 다르다"

    out = retest_common.out_dir("연령대_매출")
    sales.to_parquet(out / "dong_age_sales.parquet", index=False)
    retest_common.log(f"저장: {common.rel(out / 'dong_age_sales.parquet')} {len(sales):,}행 | 연령대를 더하면 alloc_sales와, "
                      f"행정동을 더하면 alloc_city_age_sales와 같음", STARTED)


if __name__ == "__main__":
    main()
