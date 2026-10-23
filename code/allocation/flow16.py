"""공식 데이터셋 16번(경기도 시군 민간데이터 유동인구_행정동 단위 집계)을 한 번 훑어 형식을 맞추고 요약을 만든다.

    conda activate 26bigcontest
    python code/allocation/flow16.py            # 전체
    python code/allocation/flow16.py --limit 2  # 월별 zip 2개만 (시간 재기)

- 달마다 형식이 달라(파일 이름, 인코딩, 열 이름의 빈칸·따옴표·W_, 내·외국인 표기, 시간대 자릿수) 읽을 때 하나로 맞춘다.
  시 이름과 날짜는 파일 이름이 아니라 자료의 행정동코드(ADMI_CD 앞 5자리 → settings.md gyeonggi.cities.sgg_codes)와 기준년월일(ETL_YMD)로 정한다.
- 원자료는 바꾸지 않는다. 압축 안에서 바로 읽고, 파일마다 요약한 뒤 버린다(풀면 4.7GB).
- 결과 (dataset/results/allocation/경기_행정동_요약/):
  - flow16_file_checks.csv        파일마다 점검 (인코딩, 형식, 행 수, 날짜 범위, 중복·빈 값)
  - flow16_city_day.parquet       시 × 날: 행 수, 행정동 수, 시간대 수, 인구수 합                 (날짜별로 빠진 곳을 볼 때)
  - flow16_hour_profile.parquet   시 × 달 × 시각 × 내외국인: 인구수 합                          (시간대 모양)
  - flow16_age_profile.parquet    시 × 달 × 내외국인: 성별·5세 구간별 인구수 합                    (연령 모양)
  - flow16_dong_month.parquet     시 × 행정동 × 달: 날 수, 인구수 합                            (행정동코드 대조)
  - flow16_main_long.parquet      배분 검증 시(settings.md allocation.gyeonggi_validation.cities)의 주 분석 기간: 행정동 × 날 × 시각 × 내외국인 × 성별·5세 구간
"""
import argparse
import io
import time
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import exp_common as X
from exp_common import common

SEXES, AGES = ("M", "F"), tuple(range(10, 75, 5))
CNT = [f"{s}_{a}_CNT" for s in SEXES for a in AGES]                       # 인구수 26열
KEYS = ["ADMI_CD", "CTY_NM", "ADMI_NM", "TIME_CD", "FORN_GB", "ETL_YMD"]
FORN = {"내국인": "N", "외국인": "F", "N": "N", "F": "F"}


def inner_name(info: zipfile.ZipInfo) -> str:
    """
    zip 안 파일 이름을 바르게 풀어 냄
    입력: info zip 안 파일 하나의 ZipInfo
    출력: 파일 이름 문자
    알고리즘
    1. UTF-8 표시(flag 0x800)가 있으면 이름 그대로
    2. 없으면 cp437로 되돌린 바이트를 CP949로 풂, 실패하면 이름 그대로
    """
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("cp949")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename


def read_one(raw: bytes) -> tuple[pd.DataFrame, dict]:
    """
    유동인구 csv 한 개를 같은 형식의 표로 맞추고 그 파일의 형식 기록을 냄
    입력: raw csv 파일 바이트 (행 = 행정동 × 날 × 시각 × 내외국인, 성별·5세 구간 인구수 26열)
    출력: (표, 형식 dict) — 표는 원래 열(KEYS 문자, 인구수 26열) + forn(N/F), time_cd(0~23 정수), date(날짜);
      형식 dict는 encoding, header_spaces, header_quotes, header_w, forn_style, time_digits, cty_style, date_len
    알고리즘
    1. BOM이 있으면 utf-8 (BOM), 아니면 utf-8로 풀어 보고 안 되면 cp949
    2. 첫 줄 열 이름의 빈칸·따옴표를 지우고 대문자로, W_로 시작하는 여성 열은 F_로 바꿈
    3. 열이 KEYS + 인구수 26열과 같은지 확인하고 읽음 (KEYS 값은 앞뒤 빈칸을 지움)
    4. 형식 기록(인코딩, 열 이름 모양, 내외국인 표기, 시각·날짜 자릿수, 시 이름 모양)을 만듦
    5. 내외국인을 N/F로, 시각을 정수로, 기준년월일(ETL_YMD)의 앞 8자리를 날짜로 바꿈
    6. 내외국인·시각 0~23·행정동코드 8자리가 맞는지 확인
    """
    if raw[:3] == b"\xef\xbb\xbf":
        enc, raw = "utf-8 (BOM)", raw[3:]
        codec = "utf-8"
    else:
        try:
            raw.decode("utf-8")
            enc = codec = "utf-8"
        except UnicodeDecodeError:
            enc = codec = "cp949"
    head = raw[:raw.index(b"\n")].decode(codec).strip()
    cols0 = head.split(",")
    cols = [c.strip().strip('"').strip().upper() for c in cols0]
    cols = ["F" + c[1:] if c.startswith("W_") else c for c in cols]          # 여성 열이 W_로 시작하는 파일이 있다
    assert sorted(cols) == sorted(KEYS + CNT), f"열이 다르다: {cols0}"
    d = pd.read_csv(io.BytesIO(raw), encoding=codec, header=0, names=cols, dtype={k: str for k in KEYS}, skipinitialspace=True)
    for k in KEYS:
        d[k] = d[k].str.strip()
    fmt = {"encoding": enc, "header_spaces": any(c != c.strip() for c in cols0), "header_quotes": any('"' in c for c in cols0),
           "header_w": any(c.strip().strip('"').upper().startswith("W_") for c in cols0),
           "forn_style": "/".join(sorted(d["FORN_GB"].dropna().unique())), "time_digits": "/".join(sorted({str(len(t)) for t in d["TIME_CD"].dropna().unique()})),
           "cty_style": "시+구" if d["CTY_NM"].str.contains(" ").any() else "시", "date_len": "/".join(sorted({str(len(t)) for t in d["ETL_YMD"].dropna().unique()}))}
    d["forn"] = d["FORN_GB"].map(FORN)
    d["time_cd"] = d["TIME_CD"].astype(int)
    d["date"] = pd.to_datetime(d["ETL_YMD"].str.replace("-", "", regex=False).str[:8], format="%Y%m%d")
    assert d["forn"].notna().all() and d["time_cd"].between(0, 23).all() and d["ADMI_CD"].str.fullmatch(r"\d{8}").all(), "내외국인·시각·행정동코드 값이 예상과 다르다"
    return d, fmt


def main():
    """
    공식 데이터셋 16번(경기 유동인구)을 한 번 훑어 형식을 맞추고 점검표·요약표를 저장함
    입력: 없음 (명령줄 --limit 앞에서 읽을 월별 zip 수, 0 = 전체 / settings.md의 경로·시군구 코드·검증 시·주 분석 기간)
    출력: 없음(파일 저장: 경기_행정동_요약/ 의 flow16_file_checks.csv, flow16_city_day·flow16_hour_profile·flow16_age_profile·
      flow16_dong_month·flow16_main_long.parquet)
    알고리즘
    1. 바깥 zip 안의 월별 zip을 하나씩 열고 그 안의 csv를 read_one으로 읽음
    2. 시는 행정동코드 앞 5자리(시군구 코드)로 정하고, 없으면 CTY_NM의 첫 낱말
    3. 파일마다 점검(형식, 행 수, 날짜 범위, 중복 키, 빈 값, 음수)을 모음
    4. 요약을 모음: 시 × 날(행 수·행정동 수·시각 수·인구수 합), 시 × 달 × 시각 × 내외국인(인구수 합),
      시 × 달 × 내외국인(성별·5세 구간 인구수 합), 시 × 행정동 × 달(날 수·인구수 합)
    5. 배분 검증 시의 주 분석 기간 행은 행정동 × 날 × 시각 × 내외국인 × 인구수 26열로 flow16_main_long에 바로 씀
    6. 모은 요약을 파일 사이에서 다시 더해 저장하고 점검 합계를 출력함
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="월별 zip을 앞에서 몇 개만 읽을지 (0 = 전체)")
    a = ap.parse_args()
    cfg = common.load()
    exp = X.load_exp()
    out = X.out_dir("경기_행정동_요약" if not a.limit else "경기_행정동_요약_test")
    sgg = X.sgg_to_city(cfg)
    alloc, months = set(exp["allocation"]["cities"]), X.main_months(cfg)
    oz = zipfile.ZipFile(X.raw16())
    inner = [i for i in oz.infolist() if i.filename.lower().endswith(".zip")]
    inner = inner[:a.limit] if a.limit else inner
    schema = pa.schema([("city", pa.string()), ("admi_cd", pa.string()), ("date", pa.date32()), ("time_cd", pa.int8()), ("forn", pa.string())]
                       + [(c, pa.float32()) for c in CNT])
    writer = pq.ParquetWriter(out / "flow16_main_long.parquet", schema, compression="zstd")
    checks, cov, hour, age, dong = [], [], [], [], []
    T0, n_long = time.time(), 0
    for zi, zinfo in enumerate(inner):
        t0 = time.time()
        zname = zinfo.filename.split("/")[-1]
        with zipfile.ZipFile(io.BytesIO(oz.read(zinfo))) as zf:
            for info in zf.infolist():
                name = inner_name(info)
                if not name.lower().endswith(".csv"):
                    assert name.endswith("/") or not name.lower().endswith(".zip"), f"zip 안에 또 zip이 있다: {name}"
                    continue
                d, fmt = read_one(zf.read(info))
                d["city"] = d["ADMI_CD"].str[:5].map(sgg).fillna(d["CTY_NM"].str.split().str[0])
                d["ym"] = d["date"].dt.strftime("%Y%m")
                d["total"] = d[CNT].sum(axis=1)
                key = ["ADMI_CD", "date", "time_cd", "forn"]
                checks.append({"zip": zname, "csv": name.split("/")[-1], **fmt, "rows": len(d), "cities": " ".join(sorted(d["city"].unique())),
                               "date_min": d["date"].min().date(), "date_max": d["date"].max().date(), "dates": d["date"].nunique(), "dongs": d["ADMI_CD"].nunique(),
                               "dup_keys": int(d.duplicated(key).sum()), "null_counts": int(d[CNT].isna().sum().sum()), "negative": int((d[CNT] < 0).sum().sum()),
                               "total": float(d["total"].sum())})
                cov.append(d.groupby(["city", "date"]).agg(rows=("total", "size"), dongs=("ADMI_CD", "nunique"), hours=("time_cd", "nunique"),
                                                           forns=("forn", "nunique"), total=("total", "sum")).reset_index())
                hour.append(d.groupby(["city", "ym", "time_cd", "forn"]).agg(total=("total", "sum"), cells=("total", "size")).reset_index())
                age.append(d.groupby(["city", "ym", "forn"])[CNT].sum().reset_index())
                dong.append(d.groupby(["city", "ADMI_CD", "ADMI_NM", "ym"]).agg(days=("date", "nunique"), rows=("total", "size"), total=("total", "sum")).reset_index())
                m = d[d["city"].isin(alloc) & d["ym"].isin(months)]
                if len(m):
                    t = pa.table({"city": m["city"].to_numpy(), "admi_cd": m["ADMI_CD"].to_numpy(), "date": pa.array(m["date"].dt.date.to_numpy(), pa.date32()),
                                  "time_cd": m["time_cd"].to_numpy().astype(np.int8), "forn": m["forn"].to_numpy(),
                                  **{c: m[c].to_numpy().astype(np.float32) for c in CNT}}, schema=schema)
                    writer.write_table(t)
                    n_long += len(m)
                del d
        print(f"  {zi + 1:2d}/{len(inner)} {zname}: {time.time() - t0:.0f}초 (누적 {time.time() - T0:.0f}초)", flush=True)
    writer.close()
    pd.DataFrame(checks).to_csv(out / "flow16_file_checks.csv", index=False, encoding="utf-8-sig")
    cov = pd.concat(cov).groupby(["city", "date"], as_index=False).agg(rows=("rows", "sum"), dongs=("dongs", "max"), hours=("hours", "max"), forns=("forns", "max"),
                                                                     total=("total", "sum"), files=("rows", "size"))
    cov.to_parquet(out / "flow16_city_day.parquet", index=False)
    pd.concat(hour).groupby(["city", "ym", "time_cd", "forn"], as_index=False)[["total", "cells"]].sum().to_parquet(out / "flow16_hour_profile.parquet", index=False)
    pd.concat(age).groupby(["city", "ym", "forn"], as_index=False)[CNT].sum().to_parquet(out / "flow16_age_profile.parquet", index=False)
    pd.concat(dong).groupby(["city", "ADMI_CD", "ADMI_NM", "ym"], as_index=False)[["days", "rows", "total"]].sum().to_parquet(out / "flow16_dong_month.parquet", index=False)
    ck = pd.DataFrame(checks)
    print(f"csv {len(ck)}개, {ck['rows'].sum():,}행 | 같은 조합이 두 번 나오는 행 {ck['dup_keys'].sum():,} | 빈 값 {ck['null_counts'].sum():,} | 음수 {ck['negative'].sum():,}")
    print(f"주 분석 기간 표: {n_long:,}행 → {common.rel(out / 'flow16_main_long.parquet')} | 모두 {time.time() - T0:.0f}초")


if __name__ == "__main__":
    main()
