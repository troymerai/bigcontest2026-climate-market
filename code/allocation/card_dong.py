"""공식 데이터셋 12번(경기도 시군 민간데이터 카드소비)에서 행정동 × 업종 매출을 만든다. 전처리 결과에는 행정동 합계만 있어 원자료를 다시 읽는다.

    conda activate 26bigcontest
    python code/allocation/card_dong.py            # 전체
    python code/allocation/card_dong.py --limit 1  # 월별 zip 1개만 (시간 재기)

- 읽는 방법은 전처리 단계 8(code/preprocess.py)과 같다: 압축 안에서 csv를 하나씩 읽어 모은 뒤 버린다(풀면 48GB).
- 결과 (dataset/results/allocation/경기_행정동_요약/):
  - card_dong_ind_month.parquet   시 × 행정동 × 업종 × 달: 금액, 건수, 결제가 있던 날 수      (모든 시, 모든 달. 행정동코드 대조와 가게 위치 확인)
  - card_dong_ind_day.parquet     배분 검증 시(settings.md allocation.gyeonggi_validation.cities)의 주 분석 기간: 행정동 × 업종 × 날의 금액, 건수
"""
import argparse
import io
import re
import time
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import exp_common as X
from exp_common import common

import preprocess as pp  # noqa: E402  (전처리 단계 8의 읽는 함수를 그대로 쓴다)


def main():
    """
    공식 데이터셋 12번(경기 카드소비) 원자료에서 행정동 × 업종 매출을 달·날 단위로 만들어 저장함
    입력: 없음 (명령줄 --limit 앞에서 읽을 월별 zip 수, 0 = 전체 / settings.md의 경로·검증 시·주 분석 기간)
    출력: 없음(파일 저장: 경기_행정동_요약/ 의 card_dong_ind_month.parquet 시 × 달 × 행정동 × 업종의 금액(원)·건수·결제가 있던 날 수,
      card_dong_ind_day.parquet 검증 시 × 주 분석 기간 날 × 행정동 × 업종의 금액(원)·건수·원자료 행 수)
    알고리즘
    1. 바깥 zip의 파일목록.csv 순서대로 월별 zip을 열고, 그 안의 csv를 전처리 단계 8의 읽는 함수(preprocess._gg_read_one)로 하나씩 읽음
    2. 파일 이름에서 달과 시를 꺼냄 (달이 없으면 zip 이름의 6자리)
    3. 행정동 × 업종으로 금액·건수 합과 결제가 있던 날 수를 모아 달 표에 쌓음
    4. 배분 검증 시의 주 분석 기간이면 날 × 행정동 × 업종으로 금액·건수 합과 행 수를 모아 날 표에 바로 씀
    5. 전체를 읽었으면 원자료 행 수와 금액 합이 전처리 점검표(gg_file_checks)와 같은지 확인함
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="월별 zip을 앞에서 몇 개만 읽을지 (0 = 전체)")
    a = ap.parse_args()
    cfg = common.load()
    exp = X.load_exp()
    out = X.out_dir("경기_행정동_요약" if not a.limit else "경기_행정동_요약_test")
    alloc, months = set(exp["allocation"]["cities"]), X.main_months(cfg)
    cz = zipfile.ZipFile(common.paths()["raw"]["gg_card"])
    czf = common.zip_files(cz)
    files = pd.read_csv(io.BytesIO(cz.read(czf["파일목록.csv"])), encoding="utf-8-sig")
    names = list(files["새 이름"])[:a.limit] if a.limit else list(files["새 이름"])
    schema = pa.schema([("city", pa.string()), ("date", pa.date32()), ("admi_cty_no", pa.string()), ("card_tpbuz_cd", pa.string()),
                        ("amt", pa.int64()), ("cnt", pa.int64()), ("n_rows", pa.int64())])
    writer = pq.ParquetWriter(out / "card_dong_ind_day.parquet", schema, compression="zstd")
    monthly, T0, n_day, n_raw = [], time.time(), 0, 0
    for i, zname in enumerate(names):
        t0 = time.time()
        with zipfile.ZipFile(io.BytesIO(cz.read(czf[zname]))) as zf:
            for name, info in sorted(common.zip_files(zf).items()):
                m = pp.GG_NAME.match(Path(name).name)
                month, city = m.group(1) or m.group(3) or re.search(r"_(\d{6})", zname).group(1), m.group(2)
                t, _ = pp._gg_read_one(zf.read(info))
                n_raw += t.num_rows
                g = t.group_by(["admi_cty_no", "card_tpbuz_cd"]).aggregate([("amt", "sum"), ("cnt", "sum"), ("date", "count_distinct")]).to_pandas()
                monthly.append(g.rename(columns={"amt_sum": "amt", "cnt_sum": "cnt", "date_count_distinct": "days"}).assign(city=city, month=month))
                if city in alloc and month in months:
                    d = t.group_by(["date", "admi_cty_no", "card_tpbuz_cd"]).aggregate([("amt", "sum"), ("cnt", "sum"), ("amt", "count")])
                    d = d.rename_columns([c.replace("amt_sum", "amt").replace("cnt_sum", "cnt").replace("amt_count", "n_rows") for c in d.column_names])
                    d = d.append_column("city", pa.array([city] * d.num_rows, pa.string())).select(schema.names).cast(schema)
                    writer.write_table(d)
                    n_day += d.num_rows
                del t
        print(f"  {i + 1:2d}/{len(names)} {zname}: {time.time() - t0:.0f}초 (누적 {time.time() - T0:.0f}초)", flush=True)
    writer.close()
    mo = pd.concat(monthly, ignore_index=True)[["city", "month", "admi_cty_no", "card_tpbuz_cd", "amt", "cnt", "days"]]
    mo.to_parquet(out / "card_dong_ind_month.parquet", index=False)
    # 전처리 결과와 합이 같은지 (같은 원자료를 같은 방법으로 읽었는지)
    chk = pd.read_parquet(common.paths()["processed_dir"] / "gg_file_checks.parquet")
    if not a.limit:
        assert n_raw == int(chk["rows"].sum()) and int(mo["amt"].sum()) == int(chk["amt_sum"].sum()), "원자료 행 수·금액 합이 전처리 결과와 다르다"
    print(f"원자료 {n_raw:,}행 | 달 표 {len(mo):,}행, 날 표 {n_day:,}행 | 금액 합이 전처리 결과와 같음: {int(mo['amt'].sum()) == int(chk['amt_sum'].sum())} | 모두 {time.time() - T0:.0f}초")


if __name__ == "__main__":
    main()
