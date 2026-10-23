"""전처리: 공식 데이터셋(dataset/raw)을 분석 입력(dataset/processed)으로 바꾼다. 전처리는 모두 이 파일 하나에서 합니다.

실행 (저장소의 code 폴더에서. 약 5분, 경기 카드를 처음 만들 때 10~30분 더. 전체 실행은 저장소 맨 위의 run_all.py)
    python preprocess.py

만드는 파일 (dataset/processed/*.parquet, 14개)
    단계 1  card1           카드 데이터1: 날짜 × 6시간 구간 × 지역 × 업종 × 성별 × 연령대 결제 금액·건수
    단계 2  wx_daily        기상 일자료 (관측소 × 날짜)
            wx_hourly       기상 시간자료 (관측소 × 시각)
            wx_normal       평년값 (1991~2020년 날짜별 평균 최고·최저기온)
    단계 3  bizreg          인허가 원장의 강남구·춘천시 사업장과 행정동 (개폐업)
    단계 4  card2           카드 데이터2: 날짜 × 지역 × 업종 × 성별 × 연령대 × 고객 거주 시도
    단계 5  tour_daily      한국관광데이터랩 일별 방문자 (지역 × 방문자 유형 × 날짜)
            subway_daily    지하철 승하차 (지역 × 날짜)
            warning_events  기상특보 통보 (발표·변경·해제 사건)
            warning_daily   기상특보 발효일 (지역 × 특보 종류 × 날짜)
    단계 6  stores06        소상공인시장진흥공단 상가(상권)정보 점포와 KSIC 업종 코드
            markets         상권 경계 (밀집 중심, settings.md market_area.method = greedy_cluster)
            market_stores   점포 → 상권
    단계 7  flow_age        SK 유동인구 (50m 격자 × 월 × 성별 × 연령대)
    단계 8  gg_day_city_ind, gg_day_city_ind_hour, gg_day_city_ind_sexage, gg_day_city_dong
                            경기 카드소비를 네 단위로 모은 표 (날짜 × 시 × 업종 [× 시간대 | × 성별 × 연령대] / × 행정동)
            gg_file_checks  경기 csv 540개의 파일별 점검, gg_industries 경기 업종 83개
    단계 9  gg_weather_daily   경기 8개 시의 날마다 관측값과 호우특보 발효 여부 (2022-01 ~ 2026-03)
            gg_weather_hourly  경기 8개 시의 시각별 기온·강수 (빈 시각을 채웠는지 표시)
            gg_station_check   경기 관측소와 시 중심 사이 거리
    단계 10 gg_stores14        경기 9개 시 상가정보 점포와 KSIC 업종 코드 (2025년 6·10·12월)
            gg_markets         경기 9개 시의 상권 경계 (강남·춘천과 같은 밀집 중심 정의, 경기 분석·모형용)
            gg_market_stores   경기 점포 → 상권

원칙
- 입력은 공식 데이터셋(dataset/raw의 01~15)뿐입니다. zip을 풀지 않고 안에서 바로 읽습니다.
- 단계 번호를 주면 그 단계만 돌립니다 (예: python preprocess.py 6 10).
- 경기 자료(12·13) 전처리는 단계 8·9입니다. 경기 카드는 압축을 풀면 48GB라 처음 만들 때 10~30분 걸리고,
  입력(월별 zip의 sha256)이 같으면 다시 만들지 않습니다.
- 정의값(업종 매핑, 관측소, 결측 처리, 상권 기준 등)은 settings.md에서 읽습니다. 이 파일에는 정의값이 없습니다.
- 단계마다 끝에 "확인"이 있습니다. 공식 데이터셋에서 나와야 하는 행 수와 값을 점검하고, 다르면 AssertionError로 멈춥니다.
  원자료나 설정이 바뀌면 이 점검이 먼저 알려 줍니다. 점검 숫자는 정의값이 아니라 "이 자료로 이렇게 나왔다"는 기록입니다.
- 거르기(법인 제외, 분석 제외 업종, 10대 등)는 분석 단계(analysis.py)에서 합니다. 전처리 결과에는 모든 행을 남깁니다.
"""
from __future__ import annotations

import fnmatch
import io
import re
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from pyproj import Transformer

from common import get, load, paths, rel, save, zip_files

# pyogrio를 불러올 때 뜨는 "GDAL data files" 경고는 GeoJSON 읽기와 좌표 변환(pyproj)에 영향이 없다.
warnings.filterwarnings("ignore", message=".*GDAL data files.*")
import geopandas as gpd  # noqa: E402


def check(ok: bool, what: str):
    """
    전처리 점검 하나를 확인함: 통과면 '확인: ...'을 찍고, 실패면 멈춤
    입력: ok 점검 통과 여부(참·거짓) / what 점검 내용 글
    출력: 없음(화면 출력 '  확인: what', 실패면 AssertionError)
    알고리즘
    1. ok가 거짓이면 '전처리 점검 실패: what'으로 AssertionError를 냄
    2. 참이면 '  확인: what'을 출력함
    """
    if not ok:
        raise AssertionError(f"전처리 점검 실패: {what}")
    print(f"  확인: {what}")


# ==============================================================================================================
# 단계 1. 카드 데이터1 (신한카드 결제, 시간대별) → card1
#   원자료: dataset/raw/01 zip 안의 '데이터1.txt' (탭 구분, CP949). 한 행 = 날짜 × 6시간 구간 × 가맹점 지역 × 업종 × 성별 × 연령대
#   1) 열 이름·날짜·금액 형식을 정리하고, 지역 코드를 이름(강남·춘천)으로 바꾼다
#   2) 카드 업종 91개에 KSIC 소분류와 분석 대상 여부를 붙인다 (settings.md card.industry_map)
#   3) 칸(위 조합)마다 처음~마지막 관측일 사이에 행이 없는 날을 0원 0건으로 채운다 (is_filled = True)
#      결제가 5건 미만이라 가려진 날인지, 실제로 결제가 없던 날인지는 확인되지 않았다.
#      그래서 분석에서는 채우는 방식을 settings.md card.missing_cell_fill로 정하고, 다른 방식은 민감도 분석에서 본다.
# ==============================================================================================================
# 원자료 열 이름 → 새 이름 (신한카드 자료 형식. 정의값이 아니다)
CARD_RAW_COLS = {"TA_YMD": "date", "TIME_GB": "time_gb", "MCT_SGG_CD": "region", "MCT_RY_CD": "industry",
                 "SEX_CCD": "sex", "AGE_CCD": "age", "TS_AT": "amount", "USE_CNT": "cnt"}


def read_card1_raw() -> pd.DataFrame:
    """
    카드 데이터1 원자료를 zip에서 바로 글자로 읽음
    입력: 없음 (settings.md paths.raw.card = dataset/raw/01 zip)
    출력: 원자료 표 (날짜 × 6시간 구간 × 지역 × 업종 × 성별 × 연령대 1행, 8열 모두 글자, 1,044,710행)
    알고리즘
    1. 01 zip을 열고 이름이 '데이터1.txt'로 끝나는 파일을 찾음
    2. 탭 구분·CP949·모든 열 글자(dtype=str)로 읽어 돌려줌
    """
    with zipfile.ZipFile(paths()["raw"]["card"]) as zf:
        files = zip_files(zf)
        name = next(n for n in files if n.endswith("데이터1.txt"))
        return pd.read_csv(zf.open(files[name]), sep="\t", encoding="cp949", dtype=str)


def clean_card(cfg: dict, raw: pd.DataFrame) -> pd.DataFrame:
    """
    카드 원자료의 열 이름·형식·지역 표기를 정리함 (카드 데이터1·2 공통)
    입력: cfg 설정(settings.md) — region.card_sgg_map, card.age.strip_space
      / raw 카드 원자료 표 (글자, 원자료 열 이름, 한 행 = 날짜 × 지역 × 업종 × 성별 × 연령대 × 6시간 구간 또는 거주 시도)
    출력: 같은 행의 카드 표 — date(날짜형), region(강남·춘천), amount(결제 금액, 원, int64), cnt(결제 건수, 건, int64), age(공백 없앰), 나머지 열 글자
    알고리즘
    1. CARD_RAW_COLS로 열 이름을 바꿈
    2. 날짜를 YYYYMMDD에서 날짜형으로, 금액·건수를 정수로 바꿈
    3. 지역 코드를 region.card_sgg_map으로 이름(강남·춘천)으로 바꿈
    4. card.age.strip_space가 참이면 연령 표기의 공백을 지움
    5. 빈 값이 하나라도 있으면(지도에 없는 지역 포함) 멈춤
    """
    df = raw.rename(columns=CARD_RAW_COLS)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df["amount"] = pd.to_numeric(df["amount"]).astype("int64")
    df["cnt"] = pd.to_numeric(df["cnt"]).astype("int64")
    df["region"] = df["region"].map(get(cfg, "region.card_sgg_map"))
    if get(cfg, "card.age.strip_space"):
        df["age"] = df["age"].str.replace(" ", "", regex=False)
    assert df.notna().all().all(), "지역 표기에 없는 값이 있거나 빈 값이 있다"
    return df


def industry_map(cfg: dict) -> pd.DataFrame:
    """
    카드 업종 91개의 업종 매핑 표를 만들고 제외 업종 목록과 맞는지 확인함
    입력: cfg 설정(settings.md) — card.industry_map(업종: [KSIC 소분류, 분석 대상, 제외 사유]), card.excluded_industries(제외 사유: 업종 목록)
    출력: 업종 표 (카드 업종 1행, 91행) — industry, industry_group(KSIC 소분류), is_target(분석 대상 참·거짓), exclude_reason
    알고리즘
    1. card.industry_map을 업종마다 한 행으로 펼침
    2. 분석 대상 여부가 참·거짓인지, 업종이 두 번 나오지 않는지 확인함
    3. 제외 업종과 제외 사유가 card.excluded_industries와 같은지 확인함 (두 곳에 적은 값이 어긋나지 않게)
    """
    rows = [{"industry": k, "industry_group": v[0], "is_target": v[1], "exclude_reason": v[2]}
            for k, v in get(cfg, "card.industry_map").items()]
    m = pd.DataFrame(rows, columns=["industry", "industry_group", "is_target", "exclude_reason"])
    assert m["is_target"].map(lambda x: isinstance(x, bool)).all(), "분석 대상 여부는 true/false여야 한다"
    assert m["industry"].is_unique, "두 번 분류된 업종이 있다"
    ex = get(cfg, "card.excluded_industries")
    reason = {x: r for r, xs in ex.items() for x in xs}
    assert set(m.loc[~m["is_target"], "industry"]) == set(reason), "업종 매핑 표와 excluded_industries의 제외 업종이 다르다"
    assert all(m.set_index("industry").loc[x, "exclude_reason"] == r for x, r in reason.items()), "제외 사유가 excluded_industries와 다르다"
    return m


def attach_industry(df: pd.DataFrame, imap: pd.DataFrame) -> pd.DataFrame:
    """
    카드 표에 KSIC 소분류와 분석 대상 여부를 붙임
    입력: df 카드 표 (industry 열 있음, 행 단위는 그대로 둠) / imap 업종 매핑 표 (카드 업종 1행, industry_map 결과)
    출력: df와 같은 행 + industry_group(KSIC 소분류), is_target(분석 대상 참·거짓)
    알고리즘
    1. industry로 왼쪽 결합함
    2. 매핑에 없는 업종이 있으면 그 업종 목록을 보여 주고 멈춤
    """
    out = df.merge(imap[["industry", "industry_group", "is_target"]], on="industry", how="left")
    assert out["is_target"].notna().all(), f"매핑에 없는 업종: {sorted(out.loc[out['is_target'].isna(), 'industry'].unique())}"
    return out


def fill_zero(df: pd.DataFrame, key: list[str], imap: pd.DataFrame) -> pd.DataFrame:
    """
    칸마다 처음~마지막 관측일 사이 빠진 날을 0원 0건 행으로 채움
    입력: df 카드 표 (날짜 × 칸 1행, amount 원·cnt 건, industry_group·is_target 붙음) / key 칸을 정하는 열 목록(card.cell_key_card1·2)
      / imap 업종 매핑 표 (카드 업종 1행)
    출력: 카드 표 (칸 × 처음~마지막 관측일의 모든 날 1행) — df 열 + is_filled(0으로 채운 행이면 참)
    알고리즘
    1. 칸마다 처음·마지막 관측일 사이 모든 날의 격자를 만듦 (그 밖은 칸이 아직 없었거나 없어진 기간일 수 있어 채우지 않음)
    2. 격자에 df를 왼쪽 결합함, 행이 없던 날은 is_filled = 참, 금액·건수 0
    3. 업종 매핑(industry_group, is_target)을 다시 붙여 채운 행도 값을 가지게 함
    4. df의 열 순서 + is_filled로 돌려줌
    """
    span = df.groupby(key, observed=True)["date"].agg(first="min", last="max").reset_index()
    span["date"] = [pd.date_range(a, b) for a, b in zip(span["first"], span["last"])]
    grid = span.drop(columns=["first", "last"]).explode("date")
    grid["date"] = pd.to_datetime(grid["date"])
    out = grid.merge(df, on=key + ["date"], how="left")
    out["is_filled"] = out["cnt"].isna()
    out[["amount", "cnt"]] = out[["amount", "cnt"]].fillna(0).astype("int64")
    out = out.drop(columns=["industry_group", "is_target"]).merge(
        imap[["industry", "industry_group", "is_target"]], on="industry", how="left")
    return out[list(df.columns) + ["is_filled"]]


def step_card1(cfg: dict):
    """
    단계 1: 카드 데이터1을 정리·업종 매핑·0 채우기 해서 card1로 저장함
    입력: cfg 설정(settings.md)
    출력: 없음(파일 저장: dataset/processed/card1.parquet, 날짜 × 6시간 구간 × 지역 × 업종 × 성별 × 연령대 1행, 1,663,909행 × 11열)
    알고리즘
    1. 원자료를 읽고 1,044,710행 × 8열인지 확인함
    2. 정리(clean_card) 뒤 빈 값 없음, 184일, 같은 조합이 두 번 나오지 않음을 확인함
    3. 업종 91개, 건수 최솟값 5건, 금액 최솟값 6원, 법인 금액 비중 15.9%인지 확인함
    4. 업종 매핑을 붙이고 분석 대상 68개·제외 23개, 제외 업종 금액 비중 62.9%인지 확인함
    5. 칸(card.cell_key_card1)마다 빠진 날을 0원 0건으로 채움(fill_zero)
    6. 행 수, 채운 행 619,199개, 날짜가 끊긴 칸 0개, 11열인지 확인하고 저장함
    """
    raw = read_card1_raw()
    check(raw.shape == (1044710, 8), "카드 데이터1 원자료 1,044,710행 × 8열")
    c = clean_card(cfg, raw)
    key = ["date", "time_gb", "region", "industry", "sex", "age"]
    check(c.isna().sum().sum() == 0 and c["date"].nunique() == 184 and c.duplicated(key).sum() == 0,
          "빈 값 없음, 184일, 같은 조합이 두 번 나오지 않음")
    corp = c.loc[c["sex"].eq("법인"), "amount"].sum() / c["amount"].sum()
    check(c["industry"].nunique() == 91 and c["cnt"].min() == 5 and c["amount"].min() == 6 and round(corp * 100, 1) == 15.9,
          f"업종 91개, 건수 최솟값 5건(5건 미만은 원자료에 없음), 법인 금액 비중 {corp:.1%}")
    imap = industry_map(cfg)
    c = attach_industry(c, imap)
    excl = c.loc[~c["is_target"], "amount"].sum() / c["amount"].sum()
    check((int(imap["is_target"].sum()), int((~imap["is_target"]).sum())) == (68, 23) and round(excl * 100, 1) == 62.9,
          f"분석 대상 업종 68개·제외 23개, 제외 업종의 금액 비중 {excl:.1%}")
    ck = get(cfg, "card.cell_key_card1")
    card1 = fill_zero(c, ck, imap)
    g = card1.groupby(ck, observed=True)["date"].agg(["min", "max", "nunique"])
    broken = int((g["nunique"] != (g["max"] - g["min"]).dt.days + 1).sum())
    check((len(card1), int(card1["is_filled"].sum()), broken, card1.shape[1]) == (1663909, 619199, 0, 11),
          f"0으로 채운 뒤 {len(card1):,}행 (채운 행 {int(card1['is_filled'].sum()):,}개), 날짜가 끊긴 칸 없음")
    print("  저장:", rel(save(card1, "card1")), card1.shape)


# ==============================================================================================================
# 단계 2. 기상 (기상청 기상자료개방포털 ASOS·AWS 통합자료) → wx_daily, wx_hourly, wx_normal
#   원자료: dataset/raw/02 zip 안 '기상자료/통합자료/'의 관측소별 일자료·시간자료 (1975~2025년, 매년 7~12월)
#   1) 열 이름을 통일한다 (ASOS와 AWS에서 뜻이 같은데 이름이 다른 열이 있음)
#   2) 관측소 이름·종류·지역을 붙인다 (settings.md weather.station_registry)
#   3) 강수 빈칸: 같은 날(시각)에 기온이 관측됐으면 비가 오지 않은 것으로 보고 0으로 채운다 (weather.missing.rain_blank_to_zero)
#   4) 평년값: 1991~2020년 날짜별 평균 최고·최저기온을 7일 이동평균으로 다듬는다 (weather.normal)
#   분석에 쓸 관측소 선택, 빈 시각 보완, 일 단위 변수 계산은 analysis.py(Weather)에서 한다.
# ==============================================================================================================
MERGED_DIR = "기상자료/통합자료/"
# 통합자료 열 이름 → 새 이름. ASOS와 AWS에서 같은 뜻인데 이름이 다른 열은 같은 새 이름으로 (자료 형식)
DAILY_COLS = {"일자": "date", "지점번호": "stn_id", "일강수량(mm)": "rain", "1시간최다강수량(mm)": "rain_1h_max",
              "최고기온(C)": "tmax", "최저기온(C)": "tmin", "평균기온(C)": "tavg", "평균습도(%)": "hum",
              "최저습도(%)": "hum_min", "평균풍속(m/s)": "wind", "일사합(MJ/m2)": "solar", "일조합(hr)": "sunshine",
              "관측시간수": "obs_hours", "결측여부": "missing_flag"}
HOURLY_COLS = {"일시": "datetime", "지점번호": "stn_id", "기온(C)": "temp", "정시기온(C)": "temp",
               "시간강수량(mm)": "rain", "1시간강수량(mm)": "rain", "습도(%)": "hum", "풍속(m/s)": "wind",
               "일사(MJ/m2)": "solar"}


def read_merged() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    기상 통합자료 폴더의 관측소별 일자료·시간자료를 모두 읽음
    입력: 없음 (settings.md paths.raw.weather = dataset/raw/02 zip, '기상자료/통합자료/' 폴더)
    출력: (일자료 표 (관측소 × 날짜, rain·rain_1h_max mm, tmax·tmin·tavg ℃, hum·hum_min %, wind m/s, solar MJ/m2, sunshine 시간),
      시간자료 표 (관측소 × 시각, temp ℃, rain mm, hum %, wind m/s, solar MJ/m2), 읽은 파일 표 (파일 1행: 파일·행·열))
    알고리즘
    1. zip에서 통합자료 폴더의 파일만 이름순으로 읽음 (UTF-8 BOM)
    2. 이름에 '일자료'가 있으면 DAILY_COLS, 아니면 HOURLY_COLS로 있는 열만 골라 새 이름으로 바꿈 (ASOS·AWS의 같은 뜻 열을 한 이름으로)
    3. 일자료·시간자료를 각각 이어 붙이고 파일별 행·열 수를 기록함
    """
    daily, hourly, log = [], [], []
    with zipfile.ZipFile(paths()["raw"]["weather"]) as zf:
        files = {n: i for n, i in zip_files(zf).items() if n.startswith(MERGED_DIR)}
        for name, info in sorted(files.items()):
            df = pd.read_csv(zf.open(info), encoding="utf-8-sig", low_memory=False)
            rule = DAILY_COLS if "일자료" in name else HOURLY_COLS
            df = df[[c for c in rule if c in df.columns]].rename(columns=rule)
            (daily if "일자료" in name else hourly).append(df)
            log.append({"파일": name[len(MERGED_DIR):], "행": len(df), "열": df.shape[1]})
    return pd.concat(daily, ignore_index=True), pd.concat(hourly, ignore_index=True), pd.DataFrame(log)


def add_station_info(cfg: dict, df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """
    기상 표에 관측소 이름·종류·지역을 붙이고 관측소·시간 순으로 정렬함
    입력: cfg 설정(settings.md) — weather.station_registry / df 기상 표 (관측소 × 날짜 또는 시각) / time_col 시간 열 이름(date·datetime)
    출력: 같은 행의 기상 표 — 앞 열 region, stn_id, stn_name, stn_type(ASOS·AWS), time_col(날짜형), 뒤에 관측 열
    알고리즘
    1. station_registry를 {관측소 번호: [이름, 종류, 지역]}으로 읽음
    2. 시간 열을 날짜형으로 바꾸고 이름·종류·지역을 붙임
    3. 열 순서를 정리하고 관측소·시간 순으로 정렬함
    """
    reg = {int(k): v for k, v in get(cfg, "weather.station_registry").items()}
    df[time_col] = pd.to_datetime(df[time_col])
    df["stn_name"] = df["stn_id"].map(lambda s: reg[s][0])
    df["stn_type"] = df["stn_id"].map(lambda s: reg[s][1])
    df["region"] = df["stn_id"].map(lambda s: reg[s][2])
    front = ["region", "stn_id", "stn_name", "stn_type", time_col]
    df = df[front + [c for c in df.columns if c not in front]]
    return df.sort_values(["stn_id", time_col]).reset_index(drop=True)


def fill_rain(cfg: dict, df: pd.DataFrame, rain_cols: list[str], ref_col: str) -> dict:
    """
    같은 날(시각)에 기온이 관측된 행만 강수 빈칸을 0mm로 채움 (표를 그 자리에서 바꿈)
    입력: cfg 설정(settings.md) — weather.missing.rain_blank_to_zero / df 기상 표 (관측소 × 날짜 또는 시각) / rain_cols 채울 강수 열(mm)
      / ref_col 기준 기온 열(℃, 일자료 tmax·시간자료 temp)
    출력: {강수 열: 0으로 채운 칸 수}
    알고리즘
    1. 규칙이 when_temp_observed가 아니면 NotImplementedError (그 규칙만 구현됨)
    2. 기준 기온이 있는 행을 고름 (관측소는 비가 없으면 강수를 빈칸으로 두는 일이 많음)
    3. 강수 열마다 그 행의 빈칸 수를 세고 0으로 채움
    """
    rule = get(cfg, "weather.missing.rain_blank_to_zero")
    if rule != "when_temp_observed":
        raise NotImplementedError(f"weather.missing.rain_blank_to_zero = {rule!r}: 'when_temp_observed'만 구현되어 있다")
    observed = df[ref_col].notna()
    n = {}
    for c in rain_cols:
        n[c] = int((df[c].isna() & observed).sum())
        df.loc[observed, c] = df.loc[observed, c].fillna(0)
    return n


def normals(cfg: dict, wx_daily: pd.DataFrame) -> pd.DataFrame:
    """
    관측소별 날짜별 평년 최고·최저기온을 만듦
    입력: cfg 설정(settings.md) — weather.normal(years, station, smoothing_window_days) / wx_daily 기상 일자료 (관측소 × 날짜, tmax·tmin ℃)
    출력: 평년값 표 (관측소 × 월 × 일 1행, 368행 = 2곳 × 184일) — stn_id, month, day, tmax_normal·tmin_normal(℃)
    알고리즘
    1. 평년 관측소와 평년 기간(1991~2020년)의 일자료만 남김
    2. 관측소·월·일마다 최고·최저기온 평균을 구함
    3. 관측소마다 날짜 순으로 smoothing_window_days(7일) 중앙 이동평균으로 다듬음 (양 끝은 있는 날만)
    """
    lo, hi = get(cfg, "weather.normal.years")
    stns = list(get(cfg, "weather.normal.station").values())
    w = get(cfg, "weather.normal.smoothing_window_days")
    past = wx_daily[wx_daily["stn_id"].isin(stns) & wx_daily["date"].dt.year.between(lo, hi)]
    daily_mean = past.groupby(["stn_id", past["date"].dt.month.rename("month"), past["date"].dt.day.rename("day")])[
        ["tmax", "tmin"]].mean()
    out = (daily_mean.groupby(level="stn_id").transform(lambda s: s.rolling(w, center=True, min_periods=1).mean())
           .rename(columns={"tmax": "tmax_normal", "tmin": "tmin_normal"}).reset_index())
    return out


def step_weather(cfg: dict):
    """
    단계 2: 기상 통합자료를 정리해 wx_daily·wx_hourly·wx_normal로 저장함
    입력: cfg 설정(settings.md)
    출력: 없음(파일 저장: dataset/processed/wx_daily (관측소 × 날짜, 30,635행 × 17열), wx_hourly (관측소 × 시각, 692,622행 × 10열),
      wx_normal (관측소 × 월 × 일, 368행) .parquet)
    알고리즘
    1. 통합자료를 읽고 파일 15개, 일자료 30,635행, 시간자료 692,622행인지 확인함
    2. 관측소 정보를 붙이고 강수 빈칸을 0mm로 채운 뒤(fill_rain) 채운 칸 수를 확인함
    3. 2025년 7~12월 관측소별 시간 수(전체 4,416시간)를 확인함
    4. 열 수를 확인하고 일자료·시간자료를 저장함
    5. 평년값을 만들고 368행과 춘천(101)·서울(108)의 7/1·8/15·12/31 값을 확인한 뒤 저장함
    """
    daily, hourly, files = read_merged()
    check(len(files) == 15 and len(daily) == 30635 and len(hourly) == 692622, "통합자료 15개 파일, 일자료 30,635행, 시간자료 692,622행")
    wx_daily = add_station_info(cfg, daily, "date")
    wx_hourly = add_station_info(cfg, hourly, "datetime")
    n_daily = fill_rain(cfg, wx_daily, ["rain", "rain_1h_max"], "tmax")
    n_hourly = fill_rain(cfg, wx_hourly, ["rain"], "temp")
    check(n_daily == {"rain": 12201, "rain_1h_max": 14300} and n_hourly == {"rain": 365845},
          f"강수 빈칸 → 0: 일자료 {n_daily}, 시간자료 {n_hourly}")
    h25 = wx_hourly[wx_hourly["datetime"].between("2025-07-01", "2025-12-31 23:00")]
    hours25 = h25.groupby("stn_name")["datetime"].nunique().to_dict()
    check(hours25 == {"강남": 4383, "남산": 4381, "남이섬": 4416, "서울": 4416, "서초": 4416, "송파": 4397, "춘천": 4416},
          f"2025년 7~12월 관측소별 시간 수 (전체 4,416시간): {hours25}")
    check(wx_daily.shape == (30635, 17) and wx_hourly.shape == (692622, 10), "일자료 17열, 시간자료 10열")
    print("  저장:", rel(save(wx_daily, "wx_daily")), wx_daily.shape)
    print("  저장:", rel(save(wx_hourly, "wx_hourly")), wx_hourly.shape)
    wx_normal = normals(cfg, wx_daily)
    expected = {(101, 7, 1): (28.50, 20.31), (101, 8, 15): (30.48, 21.79), (101, 12, 31): (1.58, -8.99),
                (108, 7, 1): (27.76, 21.01), (108, 8, 15): (30.45, 23.48), (108, 12, 31): (2.03, -5.39)}
    wn = wx_normal.set_index(["stn_id", "month", "day"])
    check(len(wx_normal) == 368 and all((round(wn.at[k, "tmax_normal"], 2), round(wn.at[k, "tmin_normal"], 2)) == v
                                        for k, v in expected.items()),
          "평년값 368행 (관측소 2곳 × 184일), 춘천(101)·서울(108) 7/1·8/15·12/31 값")
    print("  저장:", rel(save(wx_normal, "wx_normal")), wx_normal.shape)


# ==============================================================================================================
# 단계 3. 개폐업 (행정안전부 지방행정 인허가 원장, 서울·강원) → bizreg
#   원자료: dataset/raw/10(서울)·11(강원) zip 안 업종 파일 34개. 행정동 경계는 dataset/raw/08
#   1) 업종 파일마다 쓰는 열 9개만 읽고, 주소에서 시군구를 뽑아 강남구·춘천시 사업장만 남긴다
#   2) 좌표(TM 중부원점)를 행정동 경계 좌표계로 바꿔 점이 들어가는 행정동을 붙인다
#   영업 30일 이내 폐업(팝업스토어·축제성 영업)은 여기서 거르지 않는다. 폐업 요인 분석을 할 때 settings.md bizreg.temp_closure_days로 뺀다.
# ==============================================================================================================
# 인허가 원장 39개 열 중 쓰는 9개 → 새 이름 (자료 형식)
BIZREG_RAW_COLS = {"관리번호": "biz_no", "인허가일자": "open_date", "영업상태명": "status", "폐업일자": "close_date",
                   "사업장명": "name", "도로명주소": "addr_road", "지번주소": "addr_jibun", "좌표정보(X)": "x", "좌표정보(Y)": "y"}
KEEP = ["region", "sido", "sgg", "dong", "adm_cd8_mois", "industry", "card_group", "biz_no", "name", "status",
        "open_date", "close_date", "addr_road", "addr_jibun", "x", "y"]
SOURCES = {"서울": "bizreg_seoul", "강원": "bizreg_gw"}          # 시도 → settings.md paths.raw 키


def read_boundary(cfg: dict) -> gpd.GeoDataFrame:
    """
    전국 행정동 경계에서 강남구·춘천시 행정동만 남김 (웹페이지 지역 경계에도 씀: analysis.web_data)
    입력: cfg 설정(settings.md) — region.boundary_file, region.boundary_sgg_map
    출력: 행정동 경계 표 (행정동 1행, 강남 22·춘천 25, 경위도 EPSG:4326) — region, dong, adm_nm, adm_cd, adm_cd2, adm_cd8_mois, geometry
    알고리즘
    1. dataset/raw/08 zip에서 region.boundary_file로 끝나는 경계 파일을 읽음
    2. 시군구 이름(sggnm)이 boundary_sgg_map에 있는 행정동만 남기고 지역 이름을 붙임
    3. 행정동 이름(adm_nm 마지막 낱말)과 행안부 8자리 코드(adm_cd2 앞 8자리)를 만듦
    """
    with zipfile.ZipFile(paths()["raw"]["boundary"]) as zf:
        files = zip_files(zf)
        b = zf.read(files[next(n for n in files if n.endswith(get(cfg, "region.boundary_file")))])
    gdf = gpd.read_file(io.BytesIO(b))
    sgg = get(cfg, "region.boundary_sgg_map")
    dong = gdf[gdf["sggnm"].isin(list(sgg))].copy()
    dong["region"] = dong["sggnm"].map(sgg)
    dong["dong"] = dong["adm_nm"].str.split().str[-1]
    dong["adm_cd8_mois"] = dong["adm_cd2"].str[:8]
    return dong[["region", "dong", "adm_nm", "adm_cd", "adm_cd2", "adm_cd8_mois", "geometry"]].reset_index(drop=True)


def read_bizreg(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    인허가 원장 업종 파일(34개 × 서울·강원)을 읽어 강남구·춘천시 사업장만 남김
    입력: cfg 설정(settings.md) — bizreg.kinds(업종 파일: 카드 업종 묶음), bizreg.sido_pattern, bizreg.target_sgg, bizreg.sgg_region
    출력: (사업장 표 (사업장 1행, 165,219행, 인허가·폐업일자 날짜형, 좌표 x·y 글자),
      파일 기록 표 (시도 × 업종 파일 1행: 전체 행·시군구 못 뽑음·분석 지역 행))
    알고리즘
    1. 시도마다(서울 10 zip, 강원 11 zip) 업종 파일이 모두 있는지 확인함
    2. 업종 파일마다 쓰는 열 9개만 CP949 글자로 읽어 새 이름으로 바꾸고, 인허가·폐업일자는 날짜형(못 읽으면 빈 값)으로 바꿈
    3. 지번주소 + 도로명주소에서 시도별 정규식(sido_pattern)으로 시군구를 뽑음
    4. 업종 이름과 카드 업종 묶음(card_group)을 붙이고 분석 시군구 행만 남김
    5. 모두 이어 붙이고 시군구 → 지역(강남·춘천)을 붙임
    """
    kinds = get(cfg, "bizreg.kinds")
    pat, target = get(cfg, "bizreg.sido_pattern"), get(cfg, "bizreg.target_sgg")
    parts, log = [], []
    for sido, key in SOURCES.items():
        with zipfile.ZipFile(paths()["raw"][key]) as zf:
            files = zip_files(zf)
            by_base = {n.rsplit("/", 1)[-1]: n for n in files}
            missing = [k for k in kinds if k + ".csv" not in by_base]
            assert not missing, f"{sido}: zip에 없는 업종 파일 {missing}"
            for kind, group in kinds.items():
                df = pd.read_csv(zf.open(files[by_base[kind + ".csv"]]), encoding="cp949", dtype=str,
                                 usecols=list(BIZREG_RAW_COLS)).rename(columns=BIZREG_RAW_COLS)
                for c in ("open_date", "close_date"):
                    df[c] = pd.to_datetime(df[c], errors="coerce")
                addr = df["addr_jibun"].fillna("") + " " + df["addr_road"].fillna("")
                df["sido"] = sido
                df["sgg"] = addr.str.extract(pat[sido])[0]
                df["industry"] = kind.split("_", 1)[1]
                df["card_group"] = group
                t = df[df["sgg"] == target[sido]]
                parts.append(t)
                log.append({"시도": sido, "업종": kind, "전체 행": len(df), "시군구 못 뽑음": int(df["sgg"].isna().sum()),
                            "분석 지역 행": len(t)})
    biz = pd.concat(parts, ignore_index=True)
    biz["region"] = biz["sgg"].map(get(cfg, "bizreg.sgg_region"))
    return biz, pd.DataFrame(log)


def spatial_join(cfg: dict, biz: pd.DataFrame, dong: gpd.GeoDataFrame) -> tuple[pd.DataFrame, dict]:
    """
    사업장 좌표를 행정동 경계 좌표계로 바꿔 점이 들어가는 행정동을 붙임
    입력: cfg 설정(settings.md) — bizreg.coord_crs(TM 중부원점) / biz 사업장 표 (사업장 1행, x·y 글자)
      / dong 행정동 경계 표 (행정동 1행, 경위도)
    출력: (사업장 표 (같은 행 + dong, adm_cd8_mois, 좌표가 없거나 안 붙으면 빈 값),
      조인 기록 사전 (좌표 없는 행·안 붙은 행·다른 지역에 붙은 행 수, 예시 5개, 지역별 붙은 행정동 수))
    알고리즘
    1. x·y를 숫자로 바꾸고 둘 다 있는 행만 점으로 만듦
    2. 점을 행정동 경계 좌표계로 바꾸고 within으로 공간 결합함, 한 점이 두 행정동에 붙으면 멈춤
    3. 붙은 행정동의 지역(region_chk)을 원래 지역과 비교함
    4. 좌표 없는 행, 좌표가 있는데 안 붙은 행, 다른 지역에 붙은 행을 세고 예시를 기록함
    5. region_chk를 빼고 돌려줌
    """
    biz = biz.copy()
    for c in ("x", "y"):
        biz[c] = pd.to_numeric(biz[c], errors="coerce")
    has_xy = biz[["x", "y"]].notna().all(axis=1)
    pts = gpd.GeoDataFrame(biz[has_xy], geometry=gpd.points_from_xy(biz.loc[has_xy, "x"], biz.loc[has_xy, "y"]),
                           crs=get(cfg, "bizreg.coord_crs")).to_crs(dong.crs)
    joined = gpd.sjoin(pts, dong[["region", "dong", "adm_cd8_mois", "geometry"]].rename(columns={"region": "region_chk"}),
                       how="left", predicate="within")
    assert joined.index.is_unique, "한 점이 두 행정동에 붙었다"
    biz = biz.join(joined[["dong", "adm_cd8_mois", "region_chk"]])
    cols = ["region", "industry", "name", "addr_road", "addr_jibun", "x", "y"]
    no_xy = biz[~has_xy]
    unjoined = biz[has_xy & biz["dong"].isna()]
    wrong = biz[biz["region_chk"].notna() & (biz["region_chk"] != biz["region"])]
    rep = {"전체 행": len(biz), "좌표 있는 행": int(has_xy.sum()), "좌표 없는 행": len(no_xy),
           "좌표 있는데 행정동이 안 붙은 행": len(unjoined), "다른 지역 행정동에 붙은 행": len(wrong),
           "행정동이 빈 행(합계)": int(biz["dong"].isna().sum()),
           "좌표 없는 행 지역별": no_xy["region"].value_counts().to_dict(),
           "좌표 없는 행 예시": no_xy[cols].head(5).astype(str).to_dict("records"),
           "안 붙은 행 예시": unjoined[cols].head(5).astype(str).to_dict("records"),
           "붙은 행정동 수": biz.groupby("region")["dong"].nunique().to_dict()}
    return biz.drop(columns="region_chk"), rep


def step_bizreg(cfg: dict):
    """
    단계 3: 인허가 원장의 강남구·춘천시 사업장에 행정동을 붙여 bizreg로 저장함
    입력: cfg 설정(settings.md)
    출력: 없음(파일 저장: dataset/processed/bizreg.parquet, 사업장 1행, 165,219행 × 16열(KEEP))
    알고리즘
    1. 행정동 경계를 읽고 강남구 22개·춘천시 25개, 경위도인지 확인함
    2. 사업장을 읽고 165,219행과 시도별 전체 행·시군구 못 뽑음·분석 지역 행 수를 확인함
    3. 행정동을 붙이고(spatial_join) 좌표 있는 행 96.5%가 모두 제 지역 행정동에 붙었는지 확인함
    4. KEEP 열만 남기고(짧은 영업 뒤 폐업도 거르지 않음) 영업 상태별 행 수와 폐업일자 범위를 확인한 뒤 저장함
    """
    dong = read_boundary(cfg)
    check(dong.groupby("region").size().to_dict() == {"강남": 22, "춘천": 25} and dong.crs.to_epsg() == 4326,
          "행정동 경계: 강남구 22개, 춘천시 25개 (경위도)")
    biz, log = read_bizreg(cfg)
    s = log.groupby("시도")[["전체 행", "시군구 못 뽑음", "분석 지역 행"]].sum()
    check(len(biz) == 165219 and s.loc["강원"].tolist() == [234794, 386, 36965] and s.loc["서울"].tolist() == [1343115, 4754, 128254],
          "업종 파일 34개 × 시도 2개: 강남구·춘천시 사업장 165,219행")
    biz_j, rep = spatial_join(cfg, biz, dong)
    check(round(rep["좌표 있는 행"] / rep["전체 행"] * 100, 1) == 96.5 and rep["좌표 있는데 행정동이 안 붙은 행"] == 0
          and rep["다른 지역 행정동에 붙은 행"] == 0 and rep["붙은 행정동 수"] == {"강남": 22, "춘천": 25},
          f"좌표가 있는 행 96.5%는 모두 행정동이 붙음 (좌표 없는 행 {rep['좌표 없는 행']:,}개는 행정동 빈칸)")
    bizreg = biz_j[KEEP]
    check(bizreg["status"].value_counts().to_dict() == {"폐업": 117486, "영업/정상": 43203, "취소/말소/만료/정지/중지": 3039,
                                                        "제외/삭제/전출": 1446, "휴업": 45}
          and str(bizreg["close_date"].min().date()) == "1982-08-31" and str(bizreg["close_date"].max().date()) == "2026-09-30",
          "영업 상태별 행 수와 폐업일자 범위 (1982-08-31 ~ 2026-09-30)")
    print("  저장:", rel(save(bizreg, "bizreg")), bizreg.shape)


# ==============================================================================================================
# 단계 4. 카드 데이터2 (신한카드 결제, 고객 거주 시도별) → card2
#   원자료: dataset/raw/01 zip 안 '데이터2' 파일. 한 행 = 날짜 × 가맹점 지역 × 업종 × 성별 × 연령대 × 고객 거주 시도 (시간대 없음)
#   카드 데이터1과 같은 정리·업종 매핑·0 채우기를 쓴다. 칸 키는 settings.md card.cell_key_card2
# ==============================================================================================================
CARD2_RAW_COLS = {"CLN_SGG_CD": "residence"}   # 카드 데이터1과 다른 열만 (나머지는 CARD_RAW_COLS)


def read_card2_raw() -> pd.DataFrame:
    """
    카드 데이터2 원자료를 zip에서 바로 글자로 읽음
    입력: 없음 (settings.md paths.raw.card = dataset/raw/01 zip)
    출력: 원자료 표 (날짜 × 지역 × 업종 × 성별 × 연령대 × 고객 거주 시도 1행, 8열 모두 글자, 1,806,800행)
    알고리즘
    1. 01 zip에서 이름에 '데이터2'가 있는 .txt 파일을 찾고 하나뿐인지 확인함
    2. 탭 구분·CP949·모든 열 글자(dtype=str)로 읽어 돌려줌
    """
    with zipfile.ZipFile(paths()["raw"]["card"]) as zf:
        files = zip_files(zf)
        names = [n for n in files if "데이터2" in n and n.endswith(".txt")]
        assert len(names) == 1, f"데이터2 파일이 하나가 아니다: {names}"
        return pd.read_csv(zf.open(files[names[0]]), sep="\t", encoding="cp949", dtype=str)


def clean_card2(cfg: dict, raw: pd.DataFrame) -> pd.DataFrame:
    """
    카드 데이터2를 카드 데이터1과 같은 방식으로 정리함
    입력: cfg 설정(settings.md) / raw 카드 데이터2 원자료 표 (날짜 × 지역 × 업종 × 성별 × 연령대 × 거주 시도 1행, 글자)
    출력: 같은 행의 카드 표 — clean_card 결과 열 + residence(고객 거주 시도)
    알고리즘
    1. CLN_SGG_CD를 residence로 바꿈
    2. clean_card로 나머지 열 이름·형식·지역을 정리함
    """
    return clean_card(cfg, raw.rename(columns=CARD2_RAW_COLS))


def step_card2(cfg: dict):
    """
    단계 4: 카드 데이터2를 정리·업종 매핑·0 채우기 해서 card2로 저장함
    입력: cfg 설정(settings.md)
    출력: 없음(파일 저장: dataset/processed/card2.parquet, 날짜 × 지역 × 업종 × 성별 × 연령대 × 거주 시도 1행, 4,208,127행 × 11열)
    알고리즘
    1. 원자료를 읽고 1,806,800행 × 8열인지 확인함
    2. 정리 뒤 빈 값 없음, 184일, 같은 조합이 두 번 나오지 않음을 확인함
    3. 업종 90개(통신요금 없음), 건수 최솟값 5건, 금액 최솟값 6원, 성별은 남성·여성뿐(법인 없음), 거주 시도 17개('정보없음' 포함)인지 확인함
    4. 업종 매핑을 붙이고 칸(card.cell_key_card2)마다 빠진 날을 0원 0건으로 채움(fill_zero)
    5. 행 수, 채운 행 2,401,327개, 날짜가 끊긴 칸 0개, 11열인지 확인하고 저장함
    """
    raw = read_card2_raw()
    check(raw.shape == (1806800, 8), "카드 데이터2 원자료 1,806,800행 × 8열")
    c = clean_card2(cfg, raw)
    ck = get(cfg, "card.cell_key_card2")
    check(c.isna().sum().sum() == 0 and c["date"].nunique() == 184 and c.duplicated(["date"] + ck).sum() == 0,
          "빈 값 없음, 184일, 같은 조합이 두 번 나오지 않음")
    imap = industry_map(cfg)
    miss = sorted(set(imap["industry"]) - set(c["industry"]))
    check(c["industry"].nunique() == 90 and c["cnt"].min() == 5 and c["amount"].min() == 6
          and sorted(c["sex"].unique()) == ["남성", "여성"] and c["residence"].nunique() == 17 and "정보없음" in set(c["residence"])
          and miss == ["통신요금(PC통신,무선호출)"],
          "업종 90개(통신요금 없음), 법인 행 없음, 거주 시도 17개('정보없음' 포함)")
    card2 = fill_zero(attach_industry(c, imap), ck, imap)
    g = card2.groupby(ck, observed=True)["date"].agg(["min", "max", "nunique"])
    broken = int((g["nunique"] != (g["max"] - g["min"]).dt.days + 1).sum())
    check((len(card2), int(card2["is_filled"].sum()), broken, card2.shape[1]) == (4208127, 2401327, 0, 11),
          f"0으로 채운 뒤 {len(card2):,}행 (채운 행 {int(card2['is_filled'].sum()):,}개), 날짜가 끊긴 칸 없음")
    print("  저장:", rel(save(card2, "card2")), card2.shape)


# ==============================================================================================================
# 단계 5. 일 단위 보조 자료 → tour_daily, subway_daily, warning_events, warning_daily
#   - 한국관광데이터랩 일별 방문자(dataset/raw/09): 날짜·지역·방문자 유형마다 행정동별 파일이 하나씩 있다.
#     행정동 방문자 수를 더해 지역의 하루 값으로 쓴다. 한 사람이 여러 행정동을 방문하면 여러 번 셀 수 있어 [추론],
#     지역 사이 크기 비교가 아니라 같은 지역의 날짜별 변화에만 쓴다.
#   - 서울교통공사·국가철도공단 지하철 승하차(dataset/raw/05): 역 이름의 괄호(노선 표기)를 지우고 settings.md subway.stations와 맞춘다.
#   - 기상청 기상특보(dataset/raw/03): 통보문을 시각순으로 적용해 매시 발효 상태를 만든다. 그날 한 시각이라도 발효면 발효일.
#     분석 기간 시작(7/1) 전부터 이어진 특보는 알 수 없다.
# ==============================================================================================================
def read_tour_daily(cfg: dict) -> pd.DataFrame:
    """
    한국관광데이터랩 행정동별 방문자를 더해 지역 × 방문자 유형 × 날의 방문자 수를 만듦
    입력: cfg 설정(settings.md) — tour.label_map(방문자 유형 이름), region.boundary_sgg_map(시군구 → 지역)
    출력: 방문자 표 (지역 × 방문자 유형 × 날 1행, 1,104행) — region, date, visitor_type(현지인·외지인·외국인), visitors(행정동 합, 명),
      n_dong(더한 행정동 수)
    알고리즘
    1. dataset/raw/09 zip에서 '파일목록.csv'마다 행(지역·날짜·구분·폴더명·파일명)을 읽음
    2. 목록의 파일마다 '방문자 수'로 끝나는 열을 하나 찾아(내국인·외국인 열 이름이 다름) 행정동 값을 더함
    3. 지역·날짜·방문자 유형을 붙여 한 행씩 쌓고 지역·유형·날짜 순으로 정렬함
    4. 여러 행정동을 간 사람은 여러 번 셀 수 있어 [추론] 같은 지역의 날짜별 변화에만 씀
    """
    lab, sgg = get(cfg, "tour.label_map"), get(cfg, "region.boundary_sgg_map")
    rows = []
    with zipfile.ZipFile(paths()["raw"]["tour_daily"]) as zf:
        files = zip_files(zf)
        for fl in sorted(n for n in files if n.endswith("파일목록.csv")):
            top = fl.split("/")[0]
            lst = pd.read_csv(zf.open(files[fl]), encoding="utf-8-sig", dtype=str)
            for r in lst.itertuples(index=False):
                x = pd.read_csv(zf.open(files[f"{top}/{r.폴더명}/{r.파일명}"]), encoding="utf-8-sig")
                col = [c for c in x.columns if re.search(r"방문자\s?수$", c)]    # 내국인 '기초지자체 방문자 수', 외국인 '외국인 방문자수'
                assert len(col) == 1, f"방문자 수 열이 하나가 아니다: {r.파일명} {list(x.columns)}"
                rows.append({"region": sgg[r.지역], "date": pd.to_datetime(r.날짜, format="%Y%m%d"),
                             "visitor_type": lab[r.구분], "visitors": float(x[col[0]].sum()), "n_dong": len(x)})
    return pd.DataFrame(rows).sort_values(["region", "visitor_type", "date"], ignore_index=True)


def _read_csv_bytes(b: bytes) -> pd.DataFrame:
    """
    csv 바이트를 UTF-8(BOM 포함)로 읽고, 안 되면 CP949로 읽음
    입력: b csv 파일 내용(바이트, 지하철 월별 파일 하나)
    출력: 원자료 표 (파일의 행 그대로, 지하철은 날짜 × 노선 × 역 1행)
    알고리즘
    1. utf-8-sig, cp949 순서로 풀어 읽음 (지하철 월별 파일 44개 중 2024년 2월·2025년 2월 두 개가 CP949)
    2. 둘 다 안 되면 UnicodeDecodeError를 냄
    """
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(io.StringIO(b.decode(enc)), index_col=False)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8-sig/cp949", b[:20], 0, 1, "두 인코딩 모두 실패")


def read_subway(cfg: dict) -> pd.DataFrame:
    """
    지하철 승하차 월별 파일에서 지역별 설정 역의 하루 승하차 합을 만듦
    입력: cfg 설정(settings.md) — subway.stations(지역: 역 이름 목록), subway.lines(지역별 노선 only·exclude)
    출력: 지하철 표 (지역 × 날 1행, 파일에 있는 모든 날짜) — region, date, riders(승차 + 하차, 명), n_station(그날 잡힌 역 수)
    알고리즘
    1. dataset/raw/05 zip의 csv를 이름순으로 읽음(_read_csv_bytes)
    2. 역 이름에서 괄호(노선 표기)를 지움
    3. 지역마다 설정 역만 고르고, 노선 규칙(only·exclude)이 있으면 노선도 거름
    4. 날마다 승차 + 하차를 더하고 역 수를 셈
    5. 날짜를 날짜형으로 바꾸고 지역·날짜 순으로 정렬함 (전년 비교에도 쓰도록 모든 날짜를 남김)
    """
    st, lines = get(cfg, "subway.stations"), get(cfg, "subway.lines")
    out = []
    with zipfile.ZipFile(paths()["raw"]["subway"]) as zf:
        files = zip_files(zf)
        for n in sorted(k for k in files if k.endswith(".csv")):
            x = _read_csv_bytes(zf.read(files[n]))
            x["station"] = x["역명"].str.replace(r"\(.*\)", "", regex=True).str.strip()
            for region, names in st.items():
                rule = lines.get(region, {})
                m = x["station"].isin(names)
                if "only" in rule:
                    m &= x["노선명"].isin(rule["only"])
                if "exclude" in rule:
                    m &= ~x["노선명"].isin(rule["exclude"])
                q = x[m].assign(riders=lambda d: d["승차총승객수"] + d["하차총승객수"])
                out.append(q.groupby("사용일자").agg(riders=("riders", "sum"), n_station=("station", "nunique"))
                           .reset_index().assign(region=region))
    d = pd.concat(out, ignore_index=True)
    d["date"] = pd.to_datetime(d["사용일자"].astype(str), format="%Y%m%d")
    return d[["region", "date", "riders", "n_station"]].sort_values(["region", "date"], ignore_index=True)


# 통보문 머리: "(1) 폭염경보 변경 : 2025년 07월 01일 10시 00분" (기상청 통보문 형식. 정의값이 아니라 자료 형식)
WARN_HEAD = re.compile(r"\((\d+)\)\s*(\S+?)(주의보|경보)\s*(발표|변경|해제|연장)\s*:\s*(\d{4})년 (\d{2})월 (\d{2})일 (\d{2})시 (\d{2})분")


def _warn_tokens(s: str) -> list[str]:
    """
    특보 해당지역 글을 괄호 밖 마침표로 나눔
    입력: s 해당지역 글 (예: '서울(서울동남권). 경기도(...)')
    출력: 토막 글 목록 (예: ['서울(서울동남권)', '경기도(...)']), 빈 토막은 뺌
    알고리즘
    1. 글자를 하나씩 보며 괄호 깊이를 셈
    2. 깊이 0의 마침표에서 자르고 앞뒤 공백을 지움
    3. 빈 토막을 빼고 돌려줌
    """
    out, depth, cur = [], 0, ""
    for ch in s:
        depth += ch == "("
        depth -= ch == ")"
        if ch == "." and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    out.append(cur.strip())
    return [t for t in out if t]


def _warn_covers(regions: str, province: list[str], subregion: str) -> bool:
    """
    특보 해당지역 글이 한 지역을 덮는지 판정함
    입력: regions 해당지역 글 / province 시도 이름 목록(예: 서울, 경기도) / subregion 괄호 안에서 찾을 세부 지역 이름
    출력: 참·거짓 (덮으면 참)
    알고리즘
    1. 해당지역 글을 토막으로 나눔(_warn_tokens)
    2. 시도 이름으로 시작하는 첫 토막만 봄
    3. 괄호가 없으면 시도 전체라 참
    4. 괄호 안이 '제외'로 끝나면 세부 지역이 그 목록에 없을 때 참, 아니면 괄호 안에 있을 때 참
    5. 맞는 토막이 없으면 거짓
    """
    for t in _warn_tokens(regions):
        if not t.startswith(tuple(province)):
            continue
        m = re.match(r"[^(]+\((.*)\)$", t)
        if not m:
            return True
        c = m.group(1)
        return (subregion not in c) if c.strip().endswith("제외") else (subregion in c)
    return False


def read_warnings(cfg: dict) -> pd.DataFrame:
    """
    기상특보 통보문을 분석 지역의 특보 사건 표로 바꿈
    입력: cfg 설정(settings.md) — warnings.target(지역: province, subregion)
    출력: 사건 표 (지역 × 통보 항목 1행, 91건) — region, time(발효 시각), item(항목 번호), type(폭염·호우 등), level(주의보·경보),
      action(발표·변경·해제·연장)
    알고리즘
    1. dataset/raw/03 csv를 CP949로 읽음
    2. 행마다 발효시각 글에서 '(번호) 종류 단계 동작 : 날짜 시각' 머리(WARN_HEAD)를 모두 뽑음
    3. 해당지역 글을 ' / '로 나누고 번호가 맞는 머리를 찾음
    4. 분석 지역마다 해당지역 글이 그 지역을 덮으면(_warn_covers) 사건 한 행을 만듦
    5. 완전 중복을 빼고 지역·종류·시각·번호 순으로 정렬함
    """
    raw = pd.read_csv(paths()["raw"]["warnings"], encoding="cp949")
    tgt = get(cfg, "warnings.target")
    ev = []
    for _, r in raw.iterrows():
        heads = {int(m[0]): m for m in WARN_HEAD.findall(str(r["발효시각"]))}
        for part in str(r["해당지역"]).split(" / "):
            mm = re.match(r"\((\d+)\)\s*[^:]+:\s*(.*)$", part)
            if not mm or int(mm.group(1)) not in heads:
                continue
            n, typ, lvl, act, y, mo, dd, hh, mi = heads[int(mm.group(1))]
            t = pd.Timestamp(int(y), int(mo), int(dd), int(hh), int(mi))
            for region, spec_ in tgt.items():
                if _warn_covers(mm.group(2), spec_["province"], spec_["subregion"]):
                    ev.append({"region": region, "time": t, "item": int(n), "type": typ, "level": lvl, "action": act})
    return pd.DataFrame(ev).drop_duplicates().sort_values(["region", "type", "time", "item"], ignore_index=True)


def warning_hours(cfg: dict, ev: pd.DataFrame) -> pd.DataFrame:
    """
    분석 기간 매시 정각의 특보 발효 단계를 만듦
    입력: cfg 설정(settings.md) — period.start, period.end / ev 특보 사건 표 (지역 × 통보 항목 1행, read_warnings 결과)
    출력: 시각 표 (지역 × 특보 종류 × 시각 1행, 분석 기간 매시) — region, type, datetime, level(주의보·경보, 발효 아님이면 '없음')
    알고리즘
    1. 분석 기간 첫날 0시부터 마지막 날 23시까지 매시 시각을 만듦
    2. 지역 × 종류마다 사건을 시각순으로 적용함: 해제는 해제한 단계가 지금 단계와 같을 때만 '없음', 나머지는 그 단계
    3. 같은 시각의 사건은 마지막 상태만 남김
    4. 매시 시각에 그 시각까지의 마지막 상태를 채우고 첫 사건 앞은 '없음' (분석 기간 시작 전부터 이어진 특보는 알 수 없음)
    """
    hours = pd.date_range(get(cfg, "period.start"), pd.Timestamp(get(cfg, "period.end")) + pd.Timedelta(hours=23), freq="h")
    state = []
    for (region, typ), g in ev.groupby(["region", "type"]):
        cur, pts = "없음", []
        for r in g.itertuples():
            cur = ("없음" if cur == r.level else cur) if r.action == "해제" else r.level
            pts.append((r.time, cur))
        s = pd.Series([p[1] for p in pts], index=[p[0] for p in pts])
        s = s[~s.index.duplicated(keep="last")]
        st = s.reindex(s.index.union(hours)).ffill().reindex(hours).fillna("없음")
        state.append(pd.DataFrame({"region": region, "type": typ, "datetime": hours, "level": st.values}))
    return pd.concat(state, ignore_index=True)


def warning_daily(cfg: dict, hours: pd.DataFrame) -> pd.DataFrame:
    """
    매시 특보 상태를 날마다 발효 여부로 모음
    입력: cfg 설정(settings.md) — warnings.types(남길 특보 종류) / hours 시각 표 (지역 × 특보 종류 × 시각 1행, warning_hours 결과)
    출력: 발효일 표 (지역 × 날 × 특보 종류 1행) — region, date, type, on_hours(발효 시간 수, 시간), on(그날 한 시각이라도 발효면 참)
    알고리즘
    1. warnings.types에 있는 특보만 남김
    2. 시각을 날짜로 자르고 level이 '없음'이 아니면 발효로 봄
    3. 지역 × 날 × 종류마다 발효 시간 수(합)와 발효 여부(하나라도)를 구함
    """
    h = hours[hours["type"].isin(get(cfg, "warnings.types"))].copy()
    h["date"], h["on"] = h["datetime"].dt.normalize(), h["level"].ne("없음")
    d = h.groupby(["region", "date", "type"])["on"].agg(on_hours="sum", on="any").reset_index()
    return d


def step_daily_sources(cfg: dict):
    """
    단계 5: 방문자·지하철·기상특보를 일 단위 표로 만들어 저장함
    입력: cfg 설정(settings.md)
    출력: 없음(파일 저장: dataset/processed/tour_daily (지역 × 방문자 유형 × 날), subway_daily (지역 × 날), warning_events (지역 × 통보 항목),
      warning_daily (지역 × 날 × 특보 종류) .parquet)
    알고리즘
    1. 방문자 표를 만들고 1,104행(지역 2 × 방문자 유형 3 × 184일), 중복 없음, 행정동 수(강남 22, 춘천 24~25)를 확인함
    2. 지하철 표를 만들고 중복 없음, 지역마다 1,339일(2023년 1월 1일 ~ 2026년 8월 31일), 날마다 설정 역이 모두 있는지 확인함
    3. 특보 사건 → 매시 상태 → 발효일 표를 만들고 사건 91건, 368행, 호우특보 강남 66시간·8일, 춘천 62시간·9일을 확인함
    4. 네 표를 저장함
    """
    tour = read_tour_daily(cfg)
    n = tour.groupby(["region", "visitor_type"])["date"].nunique()
    check(len(tour) == 1104 and (n == 184).all() and not tour.duplicated(["region", "visitor_type", "date"]).any()
          and set(tour.loc[tour["region"].eq("강남"), "n_dong"]) == {22} and set(tour.loc[tour["region"].eq("춘천"), "n_dong"]) <= {24, 25},
          "방문자 1,104행 (지역 2 × 방문자 유형 3 × 184일)")
    subway = read_subway(cfg)
    ok = not subway.duplicated(["region", "date"]).any()
    for r, q in subway.groupby("region"):
        ok &= (q["date"].nunique() == 1339 and q["date"].min() == pd.Timestamp("2023-01-01") and q["date"].max() == pd.Timestamp("2026-08-31")
               and q["n_station"].nunique() == 1 and q["n_station"].iloc[0] == len(get(cfg, "subway.stations")[r]))
    check(ok, "지하철 지역마다 1,339일 (2023-01-01 ~ 2026-08-31), 날마다 설정한 역이 모두 있음")
    events = read_warnings(cfg)
    wdaily = warning_daily(cfg, warning_hours(cfg, events))
    s = wdaily.groupby("region").agg(h=("on_hours", "sum"), d=("on", "sum"), n=("date", "nunique"))
    check(len(events) == 91 and len(wdaily) == 368 and (s["n"] == 184).all()
          and s.loc["강남", ["h", "d"]].tolist() == [66, 8] and s.loc["춘천", ["h", "d"]].tolist() == [62, 9],
          "기상특보 사건 91건, 호우특보 발효 강남 66시간·8일, 춘천 62시간·9일")
    for df, name in [(tour, "tour_daily"), (subway, "subway_daily"), (events, "warning_events"), (wdaily, "warning_daily")]:
        print("  저장:", rel(save(df, name)), df.shape)


# ==============================================================================================================
# 단계 6. 상가정보(소상공인시장진흥공단, dataset/raw/06) → stores06, 상권 → markets, market_stores
#   1) 점포 표: 글자로 읽고 빈칸은 '', 완전 중복 제거, 경위도 → UTM-K(EPSG:5179, m 단위), 좌표 없는 점포 제외
#      상가정보의 좌표는 건물 대표점이라, 같은 건물의 점포는 모두 같은 좌표를 가진다.
#   2) KSIC 업종 코드: 상가정보는 10차 코드라 통계청 연계표로 11차로 바꾼다(settings.md ksic.v10_to_v11).
#      '생활밀착 점포' = 소분류가 분석 대상 26개(ksic.analysis_groups)에 들고 제외 코드가 아닌 점포. 상권은 이 점포만 세어 정한다.
#   3) 상권: 밀집 중심(B, settings.md market_area.method = greedy_cluster). 밀집도 봉우리를 중심으로 정하고
#      주변 생활밀착 점포를 가장 가까운 중심에 묶는다 (Hidalgo 외 2020 방식).
#      공통 규칙: 세는 점포(생활밀착 점포)는 상권 하나에만 들어가야 한다(둘 이상이면 오류). 세지 않는 점포는 닿는 상권이 있으면
#      그 상권에 붙인다(정보용). 상권 번호는 상권 중심의 x, 그다음 y 순서.
# ==============================================================================================================
def read_stores06(cfg: dict) -> pd.DataFrame:
    """
    강남·춘천 상가정보 점포 파일을 읽어 좌표를 UTM-K로 바꾼 점포 표를 만듦
    입력: cfg 설정(settings.md) — region.boundary_sgg_map, market_area.store_snapshots, market_area.crs(EPSG:5179)
    출력: 점포 표 (지역 × 시점 × 점포 1행, 좌표 있는 점포만) — 원자료 열(글자, 빈칸 ''), region, snapshot(YYYYMM), x·y(EPSG:5179, m)
    알고리즘
    1. dataset/raw/06 zip의 '<시군구>_<시점>.csv'를 모두 글자로 읽고 빈칸을 ''로 둠
    2. 파일 이름에서 지역·시점을 붙이고 이어 붙임
    3. 설정한 시점만 남기고 완전 중복을 뺌, 같은 시점에 같은 점포 번호가 두 번이면 멈춤
    4. 경위도를 EPSG:5179(m)로 바꾸고 좌표가 없는 점포를 뺌 (좌표는 건물 대표점이라 같은 건물 점포는 좌표가 같음)
    """
    sgg = get(cfg, "region.boundary_sgg_map")
    frames = []
    with zipfile.ZipFile(paths()["raw"]["stores"]) as zf:
        for name, info in sorted(zip_files(zf).items()):
            city, snap = Path(name).stem.split("_")
            d = pd.read_csv(zf.open(info), dtype=str, encoding="utf-8-sig").fillna("")
            frames.append(d.assign(region=sgg[city], snapshot=snap))
    s = pd.concat(frames, ignore_index=True)
    s = s[s["snapshot"].isin(get(cfg, "market_area.store_snapshots"))].drop_duplicates()
    assert not s.duplicated(["snapshot", "상가업소번호"]).any(), "같은 시점에 같은 점포 번호가 두 번 있다"
    tr = Transformer.from_crs(4326, get(cfg, "market_area.crs"), always_xy=True)
    s["x"], s["y"] = tr.transform(pd.to_numeric(s["경도"], errors="coerce").values, pd.to_numeric(s["위도"], errors="coerce").values)
    ok = np.isfinite(s[["x", "y"]]).all(axis=1)
    return s[ok].reset_index(drop=True)


def attach_ksic(cfg: dict, stores: pd.DataFrame) -> pd.DataFrame:
    """
    점포 표에 KSIC 11차 코드·소분류와 생활밀착 점포 여부를 붙임
    입력: cfg 설정(settings.md) — ksic.v10_to_v11, ksic.groups, ksic.analysis_groups, market_area.exclude_store_codes
      / stores 점포 표 (지역 × 시점 × 점포 1행, 표준산업분류코드 글자)
    출력: 같은 행의 점포 표 + ksic10, ksic11, ksic_group(소분류 3자리), ksic_group_name, is_target(생활밀착 점포 참·거짓)
    알고리즘
    1. ksic10 = 표준산업분류코드(10차)에서 앞 알파벳을 뺀 5자리 (빈 값이면 '')
    2. ksic11 = 연계표(ksic.v10_to_v11)에 있으면 첫 코드, 없으면 10차 그대로 (여럿으로 나뉘어도 모두 같은 소분류라 소분류에는 영향 없음)
    3. ksic_group = ksic11 앞 3자리, ksic_group_name = ksic.groups의 이름 (없으면 '')
    4. is_target = 코드가 있고, 소분류가 ksic.analysis_groups에 들고, ksic11이 exclude_store_codes가 아님
    """
    conv = get(cfg, "ksic.v10_to_v11")
    s = stores.copy()
    s["ksic10"] = s["표준산업분류코드"].str[1:].fillna("")
    s["ksic11"] = s["ksic10"].map(lambda c: conv[c][0] if c in conv else c)
    s["ksic_group"] = s["ksic11"].str[:3]
    s["ksic_group_name"] = s["ksic_group"].map(get(cfg, "ksic.groups")).fillna("")
    s["is_target"] = (s["ksic10"].ne("") & s["ksic_group"].isin(get(cfg, "ksic.analysis_groups"))
                      & ~s["ksic11"].isin(get(cfg, "market_area.exclude_store_codes")))
    return s


def _region_stores(cfg: dict, stores: pd.DataFrame, region: str, snapshot: str):
    """
    한 지역·시점의 점포와 '세는 점포'(생활밀착 점포) 표시를 꺼냄
    입력: cfg 설정(settings.md) — market_area.count_stores / stores 점포 표 (지역 × 시점 × 점포 1행, is_target 붙음)
      / region 지역 / snapshot 시점(YYYYMM)
    출력: (그 지역·시점 점포 표 (점포 1행, 번호 새로 매김), 세는 점포 배열 (점포마다 참·거짓), 세는 점포 규칙 이름)
    알고리즘
    1. count_stores가 analysis_groups(생활밀착 점포만 셈)인지 확인함
    2. 지역·시점이 맞는 점포만 남기고 is_target을 세는 점포 표시로 돌려줌
    """
    count = get(cfg, "market_area.count_stores")
    assert count == "analysis_groups"
    d = stores[stores["region"].eq(region) & stores["snapshot"].eq(snapshot)].reset_index(drop=True)
    return d, d["is_target"].to_numpy(), count


def _markets_from_polys(cfg: dict, d: pd.DataFrame, counted: np.ndarray, polys: list, region: str, snapshot: str,
                        minimum: int, count: str):
    """
    상권 경계 목록으로 상권 표와 점포 → 상권 배정 표를 만듦
    입력: cfg 설정(settings.md) / d 한 지역·시점 점포 표 (점포 1행, x·y EPSG:5179 m) / counted 세는 점포 배열 (점포마다 참·거짓)
      / polys 상권 경계 면 목록 (EPSG:5179, 정렬된 순서) / region 지역 / snapshot 시점(YYYYMM) / minimum 기준 점포 수(개) / count 세는 점포 규칙 이름
    출력: (markets 상권 표 (상권 1행) — market_id, region, snapshot, min_stores, count, n_store(센 점포 수), n_all(모든 점포 수), area_m2(m2),
      top_building_share(가장 많은 건물 하나에 있는 센 점포 비중, 0~1), geometry_wkt,
      assign 배정 표 (점포 1행) — region, snapshot, 상가업소번호, market_id(상권 밖이면 ''), counted(센 점포인지))
    알고리즘
    1. 점포 점과 경계가 닿는(intersects) 짝을 STRtree로 찾음
    2. 세는 점포가 두 상권 경계에 함께 걸리면 멈춤 (정의가 잘못된 것)
    3. 상권 번호 '<지역>_<시점>_000'을 매기고, 점포는 닿는 경계 중 번호가 가장 앞인 상권에 배정함 (세지 않는 점포도 정보로 붙임)
    4. 상권마다 센 점포 수, 모든 점포 수, 면적, 가장 많은 건물(건물관리번호)의 센 점포 비중, 경계 WKT를 적음
    """
    import shapely
    pts = shapely.points(d["x"].values, d["y"].values)
    pairs = shapely.STRtree(polys).query(pts, predicate="intersects") if polys else np.empty((2, 0), dtype=int)
    pc = pairs[:, counted[pairs[0]]] if pairs.size else pairs
    assert len(np.unique(pc[0])) == len(pc[0]), "세는 점포가 두 상권 경계에 함께 걸렸다"
    ids = [f"{region}_{snapshot}_{k:03d}" for k in range(len(polys))]
    mid = np.full(len(d), "", dtype=object)
    if len(ids) and pairs.size:
        first = pd.DataFrame({"s": pairs[0], "p": pairs[1]}).sort_values(["s", "p"]).drop_duplicates("s")
        mid[first["s"].to_numpy()] = np.asarray(ids, dtype=object)[first["p"].to_numpy()]
    rows = []
    for k, g in enumerate(polys):
        inside = mid == ids[k]
        q = d[inside & counted]
        known = q.loc[q["건물관리번호"].ne(""), "건물관리번호"]
        rows.append({"market_id": ids[k], "region": region, "snapshot": snapshot, "min_stores": minimum, "count": count,
                     "n_store": len(q), "n_all": int(inside.sum()), "area_m2": g.area,
                     "top_building_share": (int(known.value_counts().max()) if len(known) else 0) / max(len(q), 1),
                     "geometry_wkt": g.wkt})
    markets = pd.DataFrame(rows, columns=["market_id", "region", "snapshot", "min_stores", "count", "n_store", "n_all", "area_m2",
                                          "top_building_share", "geometry_wkt"])
    assign = pd.DataFrame({"region": region, "snapshot": snapshot, "상가업소번호": d["상가업소번호"], "market_id": mid, "counted": counted})
    return markets, assign


# ---------------------------------------------------------------------------------------------- B: 밀집 중심 상권
def effective_amenities(xy: np.ndarray, gamma_per_km: float, cutoff_m: float, chunk: int = 2000) -> np.ndarray:
    """
    점포마다 주변 점포 밀집도 A_i = Σ_j exp(−γ d_ij)를 구함
    입력: xy 점포 좌표 배열 (점포 × 2, EPSG:5179 m) / gamma_per_km 거리 감쇠 γ(1/km) / cutoff_m 더하는 최대 거리(m) / chunk 한 번에 묻는 좌표 수(개)
    출력: 밀집도 배열 (점포마다 1개, 단위 없음, 자기 자신 포함, 같은 좌표 점포는 각각 1)
    알고리즘
    1. 같은 좌표의 점포를 묶고 좌표마다 점포 수(무게)를 셈
    2. 좌표 KD 트리를 만들고 γ를 1/m로 바꿈
    3. chunk개씩 좌표마다 cutoff_m 안의 좌표를 찾아 무게 × exp(−γ 거리)를 더함 (그 밖은 무시할 만큼 작음)
    4. 좌표의 값을 다시 점포마다 펼침
    """
    from scipy.spatial import cKDTree
    U, inv, w = np.unique(xy, axis=0, return_inverse=True, return_counts=True)
    tree = cKDTree(U)
    g = gamma_per_km / 1000.0
    A = np.zeros(len(U))
    for s in range(0, len(U), chunk):
        nb = tree.query_ball_point(U[s:s + chunk], cutoff_m)
        for k, js in enumerate(nb):
            js = np.asarray(js)
            dd = np.hypot(*(U[js] - U[s + k]).T)
            A[s + k] = float((w[js] * np.exp(-g * dd)).sum())
    return A[inv.ravel()]


def build_markets_greedy(cfg: dict, stores: pd.DataFrame, region: str, snapshot: str):
    """
    한 지역·시점의 밀집 중심 상권(greedy_cluster)을 만듦 (Choi 외 2025·Yu 외 2026의 소상공인 군집, Hidalgo 외 2020 방식)
    입력: cfg 설정(settings.md) — market_area.greedy, market_area.min_stores
      / stores 점포 표 (지역 × 시점 × 점포 1행, is_target, x·y EPSG:5179 m) / region 지역 / snapshot 시점(YYYYMM)
    출력: (markets 상권 표 (상권 1행), assign 배정 표 (그 지역·시점 점포 1행)) — 열은 _markets_from_polys와 같음
    알고리즘
    1. 세는 점포(생활밀착 점포)마다 밀집도 A_i를 구함(effective_amenities, gamma_per_km·cutoff_m)
    2. 문턱 = 절대값(member_min_effective·peak_min_effective)과, 있으면 지역 안 분위(member_min_quantile·peak_min_quantile) 중 큰 값
    3. 중심 = 반경 peak_radius_m 안에서 A가 가장 크고(같으면 번호가 작은 좌표) 중심 문턱 이상인 좌표
    4. A가 배정 문턱 이상인 세는 점포를 max_radius_m 안의 가장 가까운 중심에 배정함 (그 밖은 뺌)
    5. 배정 점포가 min_stores[지역] 미만인 군집은 버림 (그 점포를 다른 중심에 다시 배정하지 않음)
    6. 경계 = 중심의 보로노이 칸 ∩ 배정 점포 주변 boundary_buffer_m ∩ 중심에서 max_radius_m 원
    7. 경계를 무게중심의 x, 그다음 y 순으로 정렬해 _markets_from_polys로 상권 표·배정 표를 만듦
    """
    import shapely
    from scipy.spatial import cKDTree
    gp = get(cfg, "market_area.greedy")
    minimum = get(cfg, "market_area.min_stores")[region]
    d, counted, count = _region_stores(cfg, stores, region, snapshot)
    xy = d.loc[counted, ["x", "y"]].to_numpy(float)
    A = effective_amenities(xy, gp["gamma_per_km"], gp["cutoff_m"])
    U, first_idx, inv = np.unique(xy, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    AU = A[first_idx]
    tree = cKDTree(U)
    thr_member = max(gp["member_min_effective"], float(np.quantile(A, gp["member_min_quantile"])) if gp.get("member_min_quantile") is not None else 0)
    thr_peak = max(gp["peak_min_effective"], float(np.quantile(A, gp["peak_min_quantile"])) if gp.get("peak_min_quantile") is not None else 0)
    peaks = []
    for c, nb in enumerate(tree.query_ball_point(U, gp["peak_radius_m"])):
        if AU[c] < thr_peak:
            continue
        nb = np.asarray(nb)
        best = nb[np.lexsort((nb, -AU[nb]))][0]            # A가 가장 크고, 같으면 번호가 작은 좌표
        if best == c:
            peaks.append(c)
    P = U[peaks]
    member = A >= thr_member
    dist, near = cKDTree(P).query(xy) if len(P) else (np.full(len(xy), np.inf), np.zeros(len(xy), int))
    lab = np.where(member & (dist <= gp["max_radius_m"]), near, -1)
    sizes = np.bincount(lab[lab >= 0], minlength=len(P))
    lab = np.where((lab >= 0) & (sizes[np.clip(lab, 0, None)] >= minimum), lab, -1)
    keep = [k for k in range(len(P)) if (lab == k).any()]
    bbox = shapely.box(*(np.r_[U.min(axis=0) - 2000, U.max(axis=0) + 2000]))
    cells = shapely.voronoi_polygons(shapely.multipoints(P), extend_to=bbox)
    cell_of = {}
    for cell in cells.geoms:
        hit = np.flatnonzero(shapely.contains_xy(cell, P[:, 0], P[:, 1]))
        if len(hit):
            cell_of[int(hit[0])] = cell
    polys = []
    for k in keep:
        pts = shapely.points(xy[lab == k])
        area = shapely.union_all(shapely.buffer(pts, gp["boundary_buffer_m"]))
        g = area.intersection(cell_of[k]).intersection(shapely.Point(P[k]).buffer(gp["max_radius_m"]))
        polys.append(g)
    polys = sorted(polys, key=lambda g: (g.centroid.x, g.centroid.y))
    return _markets_from_polys(cfg, d, counted, polys, region, snapshot, minimum, count)


def build_markets_method(cfg: dict, stores: pd.DataFrame, region: str, snapshot: str):
    """
    설정한 상권 정의(market_area.method)로 한 지역·시점의 상권을 만듦
    입력: cfg 설정(settings.md) — market_area.method / stores 점포 표 (지역 × 시점 × 점포 1행) / region 지역 / snapshot 시점(YYYYMM)
    출력: (markets 상권 표 (상권 1행), assign 배정 표 (그 지역·시점 점포 1행))
    알고리즘
    1. method가 greedy_cluster면 build_markets_greedy를 부름 (구현된 정의는 이것 하나)
    2. 다른 값이면 ValueError
    """
    m = get(cfg, "market_area.method")
    if m == "greedy_cluster":
        return build_markets_greedy(cfg, stores, region, snapshot)
    raise ValueError(m)


def market_method_summary(markets: pd.DataFrame, assign: pd.DataFrame) -> pd.DataFrame:
    """
    지역마다 상권 요약 값을 냄
    입력: markets 상권 표 (상권 1행) / assign 배정 표 (점포 1행, market_id·counted)
    출력: 요약 표 (지역 1행) — n_market(상권 수), area_median_m2(m2), area_total_km2(km2), n_store_median(센 점포 수 중앙값),
      one_building_half(건물 하나가 센 점포의 절반 이상인 상권 수), counted_inside_pct(센 점포 중 상권 안 비중, %)
    알고리즘
    1. 센 점포만 골라 지역마다 상권 안 비중(%)을 구함
    2. 지역마다 상권 수, 면적 중앙값·합, 센 점포 수 중앙값, top_building_share 0.5 이상인 상권 수를 구함
    3. 둘을 합쳐 돌려줌
    """
    a = assign[assign["counted"]]
    cov = a.assign(inside=a["market_id"].ne("")).groupby("region")["inside"].mean() * 100
    g = markets.groupby("region").agg(n_market=("market_id", "size"), area_median_m2=("area_m2", "median"),
                                      area_total_km2=("area_m2", lambda s: s.sum() / 1e6), n_store_median=("n_store", "median"),
                                      one_building_half=("top_building_share", lambda s: int((s >= 0.5).sum())))
    return g.assign(counted_inside_pct=cov).reset_index()


# 전처리 결과 stores06에 남기는 열 (원자료 열 일부 + 좌표 + KSIC)
STORE_COLS = ["region", "snapshot", "상가업소번호", "상호명", "상권업종대분류코드", "상권업종대분류명", "상권업종중분류코드", "상권업종중분류명",
              "상권업종소분류코드", "상권업종소분류명", "표준산업분류코드", "표준산업분류명", "행정동코드", "행정동명", "건물관리번호", "경도", "위도",
              "x", "y", "ksic10", "ksic11", "ksic_group", "ksic_group_name", "is_target"]


def step_markets(cfg: dict):
    """
    단계 6: 강남·춘천 상가정보 점포에 KSIC를 붙이고 밀집 중심 상권을 만들어 저장함
    입력: cfg 설정(settings.md)
    출력: 없음(파일 저장: dataset/processed/stores06 (지역 × 시점 × 점포 1행, STORE_COLS), markets (상권 1행), market_stores (점포 1행) .parquet)
    알고리즘
    1. 점포를 읽고 지역 × 시점별 점포 수와 시점 안 점포 번호가 겹치지 않는지 확인함
    2. KSIC를 붙이고(attach_ksic) 시점별 점포 수·코드 빈 점포·변환한 점포·제외 코드·생활밀착 점포 수, 점포 없는 분석 소분류(492)를 확인함
    3. 지역 × 시점마다 상권을 만들고(build_markets_method) 이어 붙임
    4. 모든 상권이 기준 점포 수 이상, 모든 점포가 한 번씩 배정됐는지 확인하고 상권 안 비중(%)을 출력함
    5. 메인 시점(2025년 10월) 상권 수(강남 38·춘천 33)와 상권 안 비중(92.9%·79.5%)을 확인함
    6. 세 표를 저장함
    """
    stores = read_stores06(cfg)
    n = stores.groupby(["region", "snapshot"]).size().to_dict()
    check(n == {("강남", "202510"): 64146, ("강남", "202512"): 64123, ("춘천", "202510"): 17497, ("춘천", "202512"): 17486}
          and not stores.duplicated(["snapshot", "상가업소번호"]).any(),
          "상가정보 점포 수 (좌표 있는 점포): 강남 64,146·64,123, 춘천 17,497·17,486 (2025년 10월·12월)")
    stores = attach_ksic(cfg, stores)
    conv, ex = get(cfg, "ksic.v10_to_v11"), get(cfg, "market_area.exclude_store_codes")
    summ = {snap: [len(q), int(q["ksic10"].eq("").sum()), int(q["ksic10"].isin(list(conv)).sum()),
                   int((q["ksic_group"].isin(get(cfg, "ksic.analysis_groups")) & q["ksic11"].isin(ex)).sum()), int(q["is_target"].sum())]
            for snap, q in stores.groupby("snapshot")}
    main_snap = get(cfg, "market_area.main_snapshot")
    top = stores[stores["snapshot"].eq(main_snap) & stores["is_target"]]
    no_store = sorted(set(get(cfg, "ksic.analysis_groups")) - set(top["ksic_group"]))
    check(summ["202510"] == [81643, 41, 8895, 557, 44396] and summ["202512"] == [81609, 41, 8729, 567, 44705]
          and stores[stores["snapshot"].eq("202510")].groupby("region")["is_target"].sum().to_dict() == {"강남": 31172, "춘천": 13224}
          and no_store == ["492"],
          "KSIC 변환: 2025년 10월 코드 빈 점포 41개, 생활밀착 점포 강남 31,172·춘천 13,224개, 점포가 없는 분석 소분류는 492(육상 여객)뿐")
    # 상권 (settings.md market_area.method = greedy_cluster, 밀집 중심)
    method = get(cfg, "market_area.method")
    mk, asg = [], []
    for region in get(cfg, "market_area.min_stores"):
        for snap in get(cfg, "market_area.store_snapshots"):
            m, a = build_markets_method(cfg, stores, region, snap)
            mk.append(m)
            asg.append(a)
    markets, market_stores = pd.concat(mk, ignore_index=True), pd.concat(asg, ignore_index=True)
    counts = markets.groupby(["region", "snapshot"]).size().to_dict()
    inside = (market_stores[market_stores["counted"]].assign(inside=lambda d: d["market_id"].ne(""))
              .groupby(["region", "snapshot"])["inside"].mean() * 100).round(1).to_dict()
    check((markets["n_store"] >= markets["min_stores"]).all() and len(market_stores) == len(stores)
          and not market_stores.duplicated(["snapshot", "상가업소번호"]).any(),
          f"상권 ({method}): 상권 수 {counts}, 모든 상권이 기준 점포 수 이상, 모든 점포가 한 번씩 배정됨")
    print(f"  생활밀착 점포 중 상권 안 비중(%): {inside}")
    # 메인 시점 값: 이 자료로 나온 상권 수와 상권 안 비중
    c0, i0 = {("강남", "202510"): 38, ("춘천", "202510"): 33}, {("강남", "202510"): 92.9, ("춘천", "202510"): 79.5}
    check(all(counts[k] == v for k, v in c0.items()) and all(inside[k] == v for k, v in i0.items()),
          f"메인 시점(2025년 10월) 상권 수 {c0}, 상권 안 비중 {i0}")
    for df, name in [(stores[STORE_COLS], "stores06"), (markets, "markets"), (market_stores, "market_stores")]:
        print("  저장:", rel(save(df, name)), df.shape)


# ==============================================================================================================
# 단계 7. 유동인구 (SK 통신 유동인구, dataset/raw/01) → flow_age
#   성·연령 파일(flow_age_pop_YYYYMM.csv, 7~12월): 50m 격자 × 월의 성별 × 연령대 "일평균 유동인구".
#   - 거주·직장·방문 구분이 없고, 날짜별 값이 없다(월 평균). 상권의 연령 구성에만 쓴다.
#   - 격자 코드 앞 5자리로 지역을 정한다(settings.md region.flow_block_prefix). 목록에 없는 코드(인접 시군구)는 지역을 빈 값으로 두고 남긴다:
#     상권은 행정경계로 자르지 않으므로 경계 근처 상권과 겹칠 수 있다.
#   - 좌표는 UTM-K(EPSG:5179). 좌표가 격자 중심인지 꼭짓점인지는 테이블 정의서에 없다.
# ==============================================================================================================
FLOW_SEX = {"MAN": "남성", "WMAN": "여성"}                                        # 열 이름 앞부분 → 성별 (자료 형식)
FLOW_AGE = {"10G": "10대", "20G": "20대", "30G": "30대", "40G": "40대", "50G": "50대", "60GU": "60대 이상"}   # 뒷부분 → 연령대


def read_flow_age(cfg: dict) -> tuple[pd.DataFrame, dict]:
    """
    SK 유동인구 성·연령 파일을 긴 표로 읽음
    입력: cfg 설정(settings.md) — region.flow_block_prefix(격자 코드 앞 5자리 → 지역), flow.table(파일 이름 앞부분)
    출력: (유동인구 표 (월 × 50m 격자 × 성별 × 연령대 1행, 7,155,024행) — month(YYYYMM), block_cd, x·y(EPSG:5179), region(목록 밖이면 ''),
      sex, age, pop(일평균 유동인구, 명), 파일별 완전 중복 행 수 사전)
    알고리즘
    1. dataset/raw/01 zip에서 flow.table로 시작하는 월별 csv를 '|' 구분으로 읽음
    2. 파일마다 완전 중복 행 수를 세고 뺌
    3. 성별 × 연령대 열을 긴 표로 녹이고 열 이름 앞·뒤를 성별(FLOW_SEX)·연령대(FLOW_AGE)로 바꿈, 못 읽으면 멈춤
    4. 격자 코드 앞 5자리로 지역을 붙임 (인접 시군구는 ''로 남김: 상권은 행정경계로 자르지 않아 겹칠 수 있음)
    5. 글자 열을 범주형으로 바꿔 메모리를 줄임
    """
    pre, table = get(cfg, "region.flow_block_prefix"), get(cfg, "flow.table")
    frames, dups = [], {}
    with zipfile.ZipFile(paths()["raw"]["card"]) as zf:
        files = zip_files(zf)
        for n in sorted(k for k in files if Path(k).name.startswith(table + "_") and k.endswith(".csv")):
            x = pd.read_csv(zf.open(files[n]), sep="|", dtype={"STD_YM": str, "BLOCK_CD": str})
            dups[Path(n).stem] = int(x.duplicated().sum())
            frames.append(x.drop_duplicates())
    w = pd.concat(frames, ignore_index=True)
    long = w.melt(id_vars=["STD_YM", "BLOCK_CD", "X_COORD", "Y_COORD"], var_name="col", value_name="pop")
    long["sex"] = long["col"].str.extract(r"^(W?MAN)_")[0].map(FLOW_SEX)
    long["age"] = long["col"].str.extract(r"_(\d+GU?)$")[0].map(FLOW_AGE)
    assert long[["sex", "age"]].notna().all().all(), "성별·연령 열 이름을 읽지 못했다"
    long = long.rename(columns={"STD_YM": "month", "BLOCK_CD": "block_cd", "X_COORD": "x", "Y_COORD": "y"})
    long["region"] = long["block_cd"].str[:5].map(pre).fillna("")
    for c in ["month", "block_cd", "region", "sex", "age"]:          # 범주형으로 두어 메모리를 줄인다 (700만 행)
        long[c] = long[c].astype("category")
    return long[["month", "block_cd", "x", "y", "region", "sex", "age", "pop"]], dups


def step_flow(cfg: dict):
    """
    단계 7: SK 유동인구 성·연령 자료를 확인하고 flow_age로 저장함
    입력: cfg 설정(settings.md)
    출력: 없음(파일 저장: dataset/processed/flow_age.parquet, 월 × 50m 격자 × 성별 × 연령대 1행, 7,155,024행)
    알고리즘
    1. 유동인구를 읽음(read_flow_age)
    2. 행 수, 중복 없음, 유동인구 0 이상, 2025년 10월 지역별 격자 수(강남 15,383·춘천 85,309·목록 밖 58)를 확인함
    3. 2025년 10월 지역별 연령 구성(%)을 확인함
    4. 저장함
    """
    flow, dups = read_flow_age(cfg)
    grid = flow.drop_duplicates(["month", "block_cd", "x", "y"])
    g10 = grid[grid["month"].eq("202510")].groupby("region", observed=True).size().to_dict()
    check(len(flow) == 7155024 and set(dups.values()) == {0} and (flow["pop"] >= 0).all() and g10 == {"": 58, "강남": 15383, "춘천": 85309},
          "유동인구 7,155,024행, 중복 없음, 2025년 10월 격자 강남 15,383·춘천 85,309개 (목록 밖 58개)")
    o = flow[flow["month"].eq("202510") & flow["region"].ne("")].groupby(["age", "region"], observed=True)["pop"].sum().unstack()
    share = (o / o.sum() * 100).round(1)
    check(share["강남"].tolist() == [9.0, 15.4, 19.1, 20.3, 17.1, 19.1] and share["춘천"].tolist() == [14.1, 13.7, 12.9, 17.0, 17.5, 24.8],
          "2025년 10월 연령 구성(%): 10대~60대 이상 강남 9.0·15.4·19.1·20.3·17.1·19.1, 춘천 14.1·13.7·12.9·17.0·17.5·24.8")
    print("  저장:", rel(save(flow, "flow_age")), flow.shape)


# ==============================================================================================================
# 단계 8. 경기 카드소비 (공식 데이터셋 12) → gg_day_city_ind, gg_day_city_ind_hour, gg_day_city_ind_sexage, gg_day_city_dong,
#          gg_file_checks, gg_industries
#   원자료: 12 zip 안의 월별 zip 49개(압축 없이 담김), 월별 zip 안에 시군마다 csv 하나. 한 행 = 날짜 × 행정동 × 업종 × 시간대 × 성별 × 연령대
#   1) 압축을 풀면 48GB라 csv를 하나씩 읽어 네 가지 표로 모은 뒤 버린다. 금액·건수는 더하고 원자료 행 수(n_rows)도 남긴다
#   2) 시간대·연령·요일 코드는 파일마다 "4"와 "04"가 섞여 있어 정수로 읽는다. 2024년 12월 zip의 10개만 CP949라 파일마다 인코딩을 확인한다
#   3) 파일마다 점검: 행 수, 빈 값, 날짜가 그 달 안인지, 요일 코드가 날짜와 맞는지(월요일 = 1), 같은 조합이 두 번 나오는지, 금액·건수 최솟값
#   4) 입력(월별 zip의 sha256, zip 안 파일목록.csv)이 지난번과 같으면 다시 만들지 않는다. 기록: gg_input_sha256.csv
# ==============================================================================================================
GG_TYPES = {"ta_ymd": pa.string(), "cty_rgn_no": pa.string(), "admi_cty_no": pa.string(), "card_tpbuz_cd": pa.string(),
            "card_tpbuz_nm_1": pa.string(), "card_tpbuz_nm_2": pa.string(), "hour": pa.int16(), "sex": pa.string(),
            "age": pa.int16(), "day": pa.int16(), "amt": pa.int64(), "cnt": pa.int64()}
GG_NAME = re.compile(r"tbsh_gyeonggi_day_(?:(\d{6})_)?([^_]+?)(?:_(\d{6}))?\.csv$")   # 안쪽 csv 이름 세 가지 형식
GG_LEVELS = {"gg_day_city_ind": ["date", "card_tpbuz_cd"],
             "gg_day_city_ind_hour": ["date", "card_tpbuz_cd", "hour"],
             "gg_day_city_ind_sexage": ["date", "card_tpbuz_cd", "sex", "age"],
             "gg_day_city_dong": ["date", "cty_rgn_no", "admi_cty_no"]}
GG_KEY = ["ta_ymd", "admi_cty_no", "card_tpbuz_cd", "hour", "sex", "age"]            # 원자료 한 행을 정하는 열 (중복 점검용)


def _gg_read_one(raw: bytes) -> tuple[pa.Table, str]:
    """
    경기 카드 csv 한 개(바이트)를 pyarrow 표로 읽음
    입력: raw csv 파일 내용(바이트, 한 달 × 한 시, 한 행 = 날짜 × 행정동 × 업종 × 시간대 × 성별 × 연령대)
    출력: (pyarrow 표 (원자료 행 그대로, GG_TYPES 형식, amt 원·cnt 건 + date(date32)), 인코딩 이름(utf-8·cp949))
    알고리즘
    1. UTF-8로 풀리면 그대로, 아니면 CP949로 풀어 UTF-8로 바꿈
    2. 앞의 BOM을 뗌
    3. GG_TYPES로 열 형식을 정해 읽음 (시간대·연령·요일은 '4'와 '04'가 섞여 있어 정수로)
    4. ta_ymd(YYYYMMDD)를 date32 날짜 열로 붙임
    """
    try:
        raw.decode("utf-8")
        enc = "utf-8"
    except UnicodeDecodeError:
        raw, enc = raw.decode("cp949").encode("utf-8"), "cp949"
    if raw[:3] == b"\xef\xbb\xbf":
        raw = raw[3:]
    t = pacsv.read_csv(io.BytesIO(raw), convert_options=pacsv.ConvertOptions(column_types=GG_TYPES))
    d = pc.strptime(t["ta_ymd"], format="%Y%m%d", unit="s").cast(pa.date32())
    return t.append_column("date", d), enc


def _gg_summarize(t: pa.Table, keys: list[str], city: str) -> pa.Table:
    """
    경기 카드 표를 묶음 열로 모아 금액·건수 합과 원자료 행 수를 구함
    입력: t 경기 카드 pyarrow 표 (원자료 1행, amt 원·cnt 건) / keys 묶을 열 목록(GG_LEVELS의 값) / city 시 이름
    출력: pyarrow 표 (keys 조합 1행) — keys, amt(원), cnt(건), n_rows(원자료 행 수), city
    알고리즘
    1. keys로 묶어 amt·cnt 합과 amt 개수를 구함
    2. 열 이름을 amt·cnt·n_rows로 바꾸고 시 이름 열을 붙임
    """
    a = t.group_by(keys).aggregate([("amt", "sum"), ("cnt", "sum"), ("amt", "count")])
    a = a.rename_columns([c.replace("amt_sum", "amt").replace("cnt_sum", "cnt").replace("amt_count", "n_rows") for c in a.column_names])
    return a.append_column("city", pa.array([city] * a.num_rows, pa.string()))


def _gg_check_one(t: pa.Table, month: str, city: str, name: str) -> dict:
    """
    경기 카드 csv 한 개의 점검 기록을 만듦
    입력: t 경기 카드 pyarrow 표 (원자료 1행) / month 파일의 달(YYYYMM) / city 시 이름 / name 파일 이름(월별 zip/csv)
    출력: 점검 사전 (파일 1개) — file, city, month, rows(행 수), nulls(빈 값 수), dates(날짜 수), all_in_month, day_code_ok, dup_keys,
      cty_codes(시군 코드), amt_min(원)·cnt_min(건), amt_sum(원)·cnt_sum(건)
    알고리즘
    1. 날짜 목록을 뽑아 모두 그 달 안인지 봄
    2. 원자료 한 행을 정하는 열(GG_KEY) 조합이 두 번 이상 나오는 수를 셈
    3. 날짜 × 요일 코드 짝에서 요일 코드가 날짜의 요일(월요일 = 1)과 맞는지 봄
    4. 행 수, 빈 값 수, 시군 코드, 금액·건수 최솟값과 합을 적음
    """
    ymd = pc.unique(t["ta_ymd"]).to_pylist()
    dk = t.group_by(GG_KEY).aggregate([("amt", "count")])
    dd = t.select(["date", "day"]).group_by(["date", "day"]).aggregate([]).to_pandas()
    wd = pd.to_datetime(dd["date"]).dt.dayofweek + 1                  # 월요일 = 1
    return {"file": name, "city": city, "month": month, "rows": t.num_rows,
            "nulls": int(sum(t[c].null_count for c in t.column_names)),
            "dates": len(ymd), "all_in_month": all(s[:6] == month for s in ymd),
            "day_code_ok": bool((dd["day"].to_numpy() == wd.to_numpy()).all()),
            "dup_keys": int((dk["amt_count"].to_numpy() > 1).sum()),
            "cty_codes": " ".join(sorted(pc.unique(t["cty_rgn_no"]).to_pylist())),
            "amt_min": int(pc.min(t["amt"]).as_py()), "cnt_min": int(pc.min(t["cnt"]).as_py()),
            "amt_sum": int(pc.sum(t["amt"]).as_py()), "cnt_sum": int(pc.sum(t["cnt"]).as_py())}


def step_gg_card(cfg: dict):
    """
    단계 8: 경기 카드소비(공식 데이터셋 12)를 네 단위로 모아 저장하고 점검함
    입력: cfg 설정(settings.md) — gyeonggi(period, cities.main)
    출력: 없음(파일 저장: dataset/processed/gg_day_city_ind (날 × 시 × 업종), gg_day_city_ind_hour (× 시간대), gg_day_city_ind_sexage (× 성별 × 연령대),
      gg_day_city_dong (날 × 시 × 행정동), gg_file_checks (csv 1행), gg_industries (업종 1행) .parquet, 입력 기록 gg_input_sha256.csv; 금액 원·건수 건)
    알고리즘
    1. 12 zip의 파일목록.csv를 읽고, 월별 zip sha256이 지난 기록과 같고 결과 파일이 모두 있으면 다시 만들지 않음
    2. 아니면 월별 zip을 차례로 메모리에서 열고 안의 csv(시마다 하나)를 하나씩 읽음(_gg_read_one) (풀면 48GB라 하나씩 모으고 버림)
    3. 파일 이름에서 달·시를 뽑고, 파일마다 점검 기록을 만들고(_gg_check_one) 네 단위로 모음(_gg_summarize)
    4. 업종 코드·이름마다 나온 달을 모아 업종 표(첫 달·마지막 달·달 수)를 만듦
    5. 네 표·점검 표·업종 표·sha256 기록을 저장함
    6. csv 540개·원자료 665,871,787행, 빈 값 없음·날짜가 그 달 안·요일 코드 맞음·중복 없음을 확인함
    7. 네 표마다 금액·행 수 합이 원자료 합과 같은지, 업종 코드 83개가 51개월 모두 같은지 확인함
    8. 주 분석 8개 시에 주 분석 기간(2022~2025년 7~12월) 날짜가 빠짐없는지 확인함
    """
    P = paths()
    out = P["processed_dir"]
    out.mkdir(parents=True, exist_ok=True)
    cz = zipfile.ZipFile(P["raw"]["gg_card"])
    czf = zip_files(cz)
    files = pd.read_csv(io.BytesIO(cz.read(czf["파일목록.csv"])), encoding="utf-8-sig")
    stamp = out / "gg_input_sha256.csv"
    names = list(GG_LEVELS) + ["gg_file_checks", "gg_industries"]
    same = stamp.exists() and pd.read_csv(stamp, encoding="utf-8-sig")[["새 이름", "sha256"]].equals(files[["새 이름", "sha256"]])
    if same and all((out / f"{n}.parquet").exists() for n in names):
        print("  입력(월별 zip의 sha256)이 지난번과 같아 다시 만들지 않음:", rel(stamp))
    else:
        parts = {k: [] for k in GG_LEVELS}
        checks, inds = [], []
        for i, zname in enumerate(files["새 이름"]):
            t0 = time.time()
            with zipfile.ZipFile(io.BytesIO(cz.read(czf[zname]))) as zf:
                for name, info in sorted(zip_files(zf).items()):
                    m = GG_NAME.match(Path(name).name)
                    month, city = m.group(1) or m.group(3) or re.search(r"_(\d{6})", zname).group(1), m.group(2)
                    t, enc = _gg_read_one(zf.read(info))
                    checks.append(_gg_check_one(t, month, city, f"{zname}/{name}") | {"encoding": enc})
                    for k, keys in GG_LEVELS.items():
                        parts[k].append(_gg_summarize(t, keys, city))
                    inds.append(t.select(["card_tpbuz_cd", "card_tpbuz_nm_1", "card_tpbuz_nm_2"]).group_by(
                        ["card_tpbuz_cd", "card_tpbuz_nm_1", "card_tpbuz_nm_2"]).aggregate([]).to_pandas().assign(month=month))
                    del t
            print(f"  {i + 1:2d}/{len(files)} {zname}: {time.time() - t0:.0f}초")
        for k in GG_LEVELS:
            pq.write_table(pa.concat_tables(parts[k]), out / f"{k}.parquet")
        save(pd.DataFrame(checks), "gg_file_checks")
        ind = pd.concat(inds).groupby(["card_tpbuz_cd", "card_tpbuz_nm_1", "card_tpbuz_nm_2"])["month"].agg(
            first="min", last="max", months="nunique").reset_index()
        save(ind, "gg_industries")
        files[["새 이름", "sha256"]].to_csv(stamp, index=False, encoding="utf-8-sig")
    chk = pd.read_parquet(out / "gg_file_checks.parquet")
    check(len(chk) == int(files["csv 수"].sum()) == 540 and int(chk["rows"].sum()) == 665871787, "경기 csv 540개, 원자료 665,871,787행")
    check(chk["nulls"].sum() == 0 and chk["all_in_month"].all() and chk["day_code_ok"].all() and chk["dup_keys"].sum() == 0,
          "빈 값 없음, 날짜가 모두 그 달 안, 요일 코드 = 날짜의 요일(월요일 = 1), 같은 조합이 두 번 나오는 행 없음")
    for k in GG_LEVELS:
        t = pq.read_table(out / f"{k}.parquet", columns=["amt", "n_rows"])
        check(pc.sum(t["amt"]).as_py() == chk["amt_sum"].sum() and pc.sum(t["n_rows"]).as_py() == chk["rows"].sum(), f"{k}: 금액·행 수 합 = 원자료 합")
    ind = pd.read_parquet(out / "gg_industries.parquet")
    check(ind["card_tpbuz_cd"].nunique() == len(ind) == 83 and ind["months"].eq(51).all(), "업종 코드 83개, 51개월 모두 같은 코드·이름")
    G = get(cfg, "gyeonggi")
    d = pq.read_table(out / "gg_day_city_ind.parquet", columns=["date", "city"]).to_pandas().drop_duplicates()
    d["date"] = pd.to_datetime(d["date"])
    s, e = G["period"]["supplementary"]
    days = pd.date_range(s, e)
    need = set(days[days.month.isin(G["period"]["main_months"]) & days.year.isin(G["period"]["main_years"])])
    gaps = {c: len(need - set(d.loc[d["city"].eq(c), "date"])) for c in G["cities"]["main"]}
    check(set(gaps.values()) == {0}, "주 분석 8개 시는 주 분석 기간(2022~2025년 7~12월) 날짜가 빠짐없음")


# ==============================================================================================================
# 단계 9. 경기 기상 (공식 데이터셋 13) → gg_weather_daily, gg_weather_hourly, gg_station_check
#   1) 시마다 settings.md gyeonggi.stations의 주 관측소(AWS, 수원은 ASOS)를 쓰고, 빈 시각·날은 fill_from 관측소(ASOS)로 채운다
#   2) 강수 빈칸: 같은 시각(날)에 기온이 관측됐으면 0 (메인 weather.missing.rain_blank_to_zero와 같음)
#   3) 날마다 값: 일최고·최저기온은 일자료, 하루 강수량·시간 최대·3시간 최대 강수는 시간자료(0~23시), 평균 상대습도는 ASOS 일자료
#   4) 호우특보: 통보문을 시각순으로 적용해 매시 발효 상태를 만들고, 그날 한 시각이라도 발효면 발효일. 해제 통보는 단계와 관계없이 끝낸다
#      (경기 통보문에는 경보로 바뀐 뒤 "주의보 해제"가 오는 경우가 있음)
#   5) 이상기상 판정(폭염·강수일 등)은 여기서 하지 않는다. 분석 단계(analysis.gg_weather)에서 메인 기준으로 판정한다
# ==============================================================================================================
GG_REN = {"지점": "stn_id", "지점명": "stn_name", "일시": "time", "기온(°C)": "temp", "강수량(mm)": "rain", "습도(%)": "hum",
          "평균기온(°C)": "tavg", "최저기온(°C)": "tmin", "최고기온(°C)": "tmax", "1시간 최다강수량(mm)": "rain_1h_max",
          "일강수량(mm)": "rain_day", "합계 일조시간(hr)": "sunshine", "평균 상대습도(%)": "hum_mean"}


def step_gg_weather(cfg: dict):
    """
    단계 9: 경기 기상(공식 데이터셋 13)으로 시마다 날·시각 값과 호우특보 발효일을 만들어 저장함
    입력: cfg 설정(settings.md) — gyeonggi(period.supplementary, cities.main, stations), weather.missing.rain_blank_to_zero, region.boundary_file
    출력: 없음(파일 저장: dataset/processed/gg_weather_daily (시 × 날, 8개 시 × 2022년 1월 ~ 2026년 3월, 기온 ℃·강수 mm·습도 %·일조 시간),
      gg_weather_hourly (시 × 시각, temp ℃·rain mm·filled), gg_station_check (시 × 관측소 역할 1행, 시 중심까지 km) .parquet)
    알고리즘
    1. ASOS·AWS 시간자료·일자료와 ASOS 평균 상대습도를 읽고 같은 지점·시각(날짜)이 두 번 나오지 않는지 확인함
    2. 강수 빈칸: 같은 시각(날)에 기온이 있으면 0mm (메인 weather.missing.rain_blank_to_zero와 같은 규칙)
    3. 관측소 짝(주 관측소·빈 시각 채움)마다 시 중심(08 행정동 경계를 합친 무게중심)까지 거리(km)를 구하고 15쌍·최대 12.6km를 확인함
    4. 시마다 주 관측소의 시각별 기온·강수와 일최고·최저기온을 전체 기간으로 펼치고, 빈 시각·날은 fill_from 관측소로 채움(filled 표시)
    5. 날마다 일최고·최저기온(일자료), 하루 강수 합·1시간 최대·3시간 최대(시간자료 0~23시), 평균 상대습도·일조시간(ASOS 일자료), 채운 시간 수를 만듦
    6. 기상특보 통보문에서 경기 시를 덮는 호우특보를 뽑아 시각순으로 적용하고 그날 한 시각이라도 발효면 발효일로 둠
      (해제 통보는 단계와 관계없이 끔: 경보로 바뀐 뒤 '주의보 해제'가 오는 경우가 있음)
    7. 시 × 날 행 수, 기온·강수 빈 날 없음, 평균 습도 빈 날 31개, 시별 호우특보 발효일 수를 확인하고 세 표를 저장함
    """
    G = get(cfg, "gyeonggi")
    P = paths()
    wz = zipfile.ZipFile(P["raw"]["gg_weather"])
    wzf = zip_files(wz)

    def csv_(name: str) -> pd.DataFrame:
        """
        경기 기상 zip 안의 csv 하나를 읽음
        입력: name zip 안 파일 이름
        출력: 원자료 표 (파일의 행 그대로, 관측소 × 시각 또는 날짜, 관측지점 정보, 특보 통보문 등)
        알고리즘
        1. zip에서 바이트로 꺼내 CP949로 읽음
        """
        return pd.read_csv(io.BytesIO(wz.read(wzf[name])), encoding="cp949")

    def read_kma(pattern: str) -> pd.DataFrame:
        """
        이름 패턴에 맞는 기상청 csv를 모두 읽어 이어 붙이고 열 이름을 바꿈
        입력: pattern zip 안 파일 이름 패턴(예: 'ASOS_시간_*.csv')
        출력: 기상 표 (관측소 × 시각 또는 날짜 1행) — GG_REN 새 이름: temp·tavg·tmin·tmax ℃, rain·rain_day·rain_1h_max mm, hum·hum_mean %, sunshine 시간
        알고리즘
        1. 패턴에 맞는 파일을 이름순으로 고르고, 없으면 멈춤
        2. 파일마다 읽어(csv_) 이어 붙이고 GG_REN으로 열 이름을 바꿈
        """
        fs = sorted(n for n in wzf if fnmatch.fnmatchcase(n, pattern))
        assert fs, pattern
        return pd.concat([csv_(n) for n in fs], ignore_index=True).rename(columns=GG_REN)

    hr = pd.concat([read_kma("ASOS_시간_*.csv"), read_kma("AWS_시간_*.csv")], ignore_index=True)
    hr["time"] = pd.to_datetime(hr["time"])
    dy = pd.concat([read_kma("ASOS_일_2*.csv"), read_kma("AWS_일_*.csv")], ignore_index=True)
    dy["date"] = pd.to_datetime(dy["time"])
    hm = read_kma("ASOS_일_평균상대습도_*.csv")
    hm["date"] = pd.to_datetime(hm["time"])
    check(int(hr.duplicated(["stn_id", "time"]).sum()) == 0 and int(dy.duplicated(["stn_id", "date"]).sum()) == 0, "같은 지점·시각(날짜)이 두 번 나오지 않음")
    assert get(cfg, "weather.missing.rain_blank_to_zero") == "when_temp_observed"
    hr.loc[hr["temp"].notna(), "rain"] = hr.loc[hr["temp"].notna(), "rain"].fillna(0)
    dy.loc[dy["tmax"].notna(), "rain_day"] = dy.loc[dy["tmax"].notna(), "rain_day"].fillna(0)

    # 관측소와 시 중심 사이 거리 (공식 데이터셋 08 행정동 경계로 시 중심을 구함)
    st = pd.concat([csv_(f) for f in ("관측지점정보_ASOS.csv", "관측지점정보_AWS.csv")], ignore_index=True)
    st = st.sort_values(["지점", "시작일"]).groupby("지점").tail(1)          # 지점마다 가장 최근 위치
    with zipfile.ZipFile(P["raw"]["boundary"]) as zf:
        f = zip_files(zf)
        dong = gpd.read_file(io.BytesIO(zf.read(f[next(n for n in f if n.endswith(get(cfg, "region.boundary_file")))])))
    cities = G["cities"]["main"]
    rows = []
    for c in cities:
        geo = dong[dong["adm_nm"].str.startswith(f"경기도 {c}")].to_crs(5179).union_all().centroid
        for role in ("primary", "fill_from"):
            sid = G["stations"][c][role]
            if sid is None:
                continue
            s = st[st["지점"].eq(sid)].iloc[0]
            p = gpd.GeoSeries(gpd.points_from_xy([s["경도"]], [s["위도"]]), crs=4326).to_crs(5179).iloc[0]
            rows.append({"시": c, "역할": {"primary": "주 관측소", "fill_from": "빈 시각 채움"}[role], "지점": sid, "지점명": s["지점명"],
                         "시 중심까지(km)": round(geo.distance(p) / 1000, 1)})
    station_check = pd.DataFrame(rows)
    check(len(station_check) == 15 and station_check.loc[station_check["역할"].eq("주 관측소"), "시 중심까지(km)"].max() == 12.6,
          "관측소 짝 15개, 주 관측소와 시 중심 사이 최대 12.6km")

    # 시마다 날마다 값
    s0, s1 = G["period"]["supplementary"]
    HOURS = pd.date_range(s0, f"{s1} 23:00", freq="h")
    DAYS = pd.date_range(s0, s1)

    def series(df: pd.DataFrame, sid: int, key: str, cols: list[str], index) -> pd.DataFrame:
        """
        한 관측소의 열들을 주어진 시각(날짜) 목록에 맞춰 꺼냄
        입력: df 기상 표 (관측소 × 시각 또는 날짜) / sid 관측소 번호 / key 시간 열 이름(time·date) / cols 꺼낼 열 / index 시각 또는 날짜 목록
        출력: 표 (index 1행, cols 열, 관측이 없는 시각은 빈 값)
        알고리즘
        1. 관측소가 sid인 행만 남기고 같은 시간은 첫 행만 둠
        2. 시간 열을 색인으로 cols만 골라 index에 맞춰 다시 펼침
        """
        return df[df["stn_id"].eq(sid)].drop_duplicates(key).set_index(key)[cols].reindex(index)

    wd, hrs = [], []
    for c in cities:
        pr, fi = G["stations"][c]["primary"], G["stations"][c]["fill_from"]
        h = series(hr, pr, "time", ["temp", "rain"], HOURS)
        h["filled"] = False
        d = series(dy, pr, "date", ["tmax", "tmin"], DAYS)
        if fi is not None:
            miss = h["temp"].isna()
            h.loc[miss, ["temp", "rain"]] = series(hr, fi, "time", ["temp", "rain"], HOURS).loc[miss].values
            h.loc[miss, "filled"] = True
            dmiss = d["tmax"].isna()
            d.loc[dmiss, ["tmax", "tmin"]] = series(dy, fi, "date", ["tmax", "tmin"], DAYS).loc[dmiss].values
        hrs.append(h.rename_axis("time").reset_index().assign(region=c))
        g = h.groupby(h.index.normalize())
        wd.append(pd.DataFrame({"region": c, "date": DAYS, "tmax_day": d["tmax"].values, "tmin_day": d["tmin"].values,
                                "rain_sum_day": g["rain"].sum(min_count=1).reindex(DAYS).values,
                                "rain_max1h_day": g["rain"].max().reindex(DAYS).values,
                                "rain_max3h_day": h["rain"].rolling(3, min_periods=1).sum().groupby(h.index.normalize()).max().reindex(DAYS).values,
                                "hum_mean_day": series(hm, G["stations"]["humidity_sunshine"][c], "date", ["hum_mean"], DAYS)["hum_mean"].values,
                                "filled_hours": g["filled"].sum().reindex(DAYS).values,
                                # 일조시간(시간): 습도와 같은 ASOS 일자료 (AWS에는 일조가 없음). 확인 검정 K12(대회 N9)에 씀
                                "sunshine_day": series(dy, G["stations"]["humidity_sunshine"][c], "date", ["sunshine"], DAYS)["sunshine"].values}))
    wd = pd.concat(wd, ignore_index=True)
    hourly = pd.concat(hrs, ignore_index=True)[["region", "time", "temp", "rain", "filled"]]

    # 호우특보 발효일
    raw = csv_(next(n for n in wzf if fnmatch.fnmatchcase(n, "기상특보_*.csv")))
    ev = []
    for _, r in raw.iterrows():
        heads = {int(m[0]): m for m in WARN_HEAD.findall(str(r["발효시각"]))}
        for part in str(r["해당지역"]).split(" / "):
            mm = re.match(r"\((\d+)\)\s*[^:]+:\s*(.*)$", part)
            if not mm or int(mm.group(1)) not in heads:
                continue
            n, typ, lvl, act, y, mo, dd, hh, mi = heads[int(mm.group(1))]
            if typ != "호우":
                continue
            for c in cities:
                if _warn_covers(mm.group(2), ["경기도"], c[:-1]):
                    ev.append({"region": c, "time": pd.Timestamp(int(y), int(mo), int(dd), int(hh), int(mi)), "level": lvl, "action": act})
    ev = pd.DataFrame(ev).drop_duplicates().sort_values(["region", "time"])
    warn = []
    for c, g in ev.groupby("region"):
        cur, pts = "없음", []
        for r in g.itertuples():
            cur = "없음" if r.action == "해제" else r.level                 # 해제 통보는 단계와 관계없이 끈다
            pts.append((r.time, cur))
        s = pd.Series([p[1] for p in pts], index=[p[0] for p in pts])
        s = s[~s.index.duplicated(keep="last")]
        on = s.reindex(s.index.union(HOURS)).ffill().reindex(HOURS).fillna("없음").ne("없음")
        warn.append(pd.DataFrame({"region": c, "date": DAYS, "warning_rain": on.groupby(on.index.normalize()).any().reindex(DAYS).values}))
    wd = wd.merge(pd.concat(warn), on=["region", "date"], how="left").fillna({"warning_rain": False})
    wd["warning_rain"] = wd["warning_rain"].astype(bool)
    check(len(wd) == len(cities) * len(DAYS) and wd[["tmax_day", "tmin_day", "rain_sum_day"]].isna().sum().sum() == 0
          and int(wd["hum_mean_day"].isna().sum()) == 31, f"날마다 값 {len(cities)}개 시 × {len(DAYS)}일, 기온·강수 빈 날 없음, 평균 습도 빈 날 31개")
    wdays = wd.groupby("region")["warning_rain"].sum().astype(int).to_dict()
    check(wdays == {"광명시": 41, "수원시": 46, "시흥시": 42, "안산시": 49, "안양시": 41, "포천시": 66, "하남시": 43, "화성시": 58},
          f"호우특보 발효일 (전체 기간): {wdays}")
    print("  저장:", rel(save(wd, "gg_weather_daily")), wd.shape)
    print("  저장:", rel(save(hourly, "gg_weather_hourly")), hourly.shape)
    print("  저장:", rel(save(station_check, "gg_station_check")), station_check.shape)


# ==============================================================================================================
# 단계 10. 경기 9개 시 상가정보(소상공인시장진흥공단, dataset/raw/14) → gg_stores14, 경기 상권(밀집 중심) → gg_markets, gg_market_stores
#   강남·춘천 상권(단계 6)과 같은 정의·같은 값·같은 함수(build_markets_method)로 만든다 (settings.md market_area.gyeonggi_markets).
#   1) 점포 표: 단계 6과 같다 (글자로 읽고 빈칸은 '', 완전 중복 제거, 경위도 → EPSG:5179). 지역(region) = 시 이름
#   2) 생활밀착 점포: 단계 6과 같은 KSIC 규칙(attach_ksic) + exclude_semas_codes(R10402 비디오방)는 세지 않는다
#   3) 상권: 시마다 그 시의 점포만으로 따로 계산한다. 구가 있는 시는 시 전체가 한 지역이다. 기준 점포 수는 9개 시 모두 min_stores(30개)
#   4) 요약(gg_markets_summary): 시 × 시점마다 생활밀착 점포 수, 상권 수, 상권 안 비중, 면적 합, 가장 큰 상권의 점포 비중,
#      시 경계에 닿는 상권 수, 기준을 min_stores_compare(25개)로 했을 때의 상권 수와 상권 안 비중(요약에만 내고 상권으로 저장하지 않음)
#   경기 자료로 분석·모형을 할 때 쓰도록 남기는 결과다. 경기 카드소비는 행정동 단위라 상권과 카드 매출을 잇는 방법은 아직 정하지 않았다.
#   강남·춘천의 stores06·markets·market_stores는 건드리지 않는다.
# ==============================================================================================================
def read_stores14(cfg: dict) -> pd.DataFrame:
    """
    경기 9개 시 상가정보 점포 파일을 읽어 좌표를 UTM-K로 바꾼 점포 표를 만듦
    입력: cfg 설정(settings.md) — market_area.gyeonggi_markets(cities, store_snapshots), market_area.crs(EPSG:5179)
    출력: 점포 표 (시 × 시점 × 점포 1행, 좌표 있는 점포만) — 원자료 열(글자, 빈칸 ''), region(시 이름), snapshot(YYYYMM), x·y(EPSG:5179, m)
    알고리즘
    1. dataset/raw/14 zip의 '<시>_<시점>.csv' 중 설정한 시·시점만 글자로 읽고 빈칸을 ''로 둠
    2. 이어 붙여 완전 중복을 뺌, 같은 시점에 같은 점포 번호가 두 번이면 멈춤
    3. 경위도를 EPSG:5179(m)로 바꾸고 좌표가 없는 점포를 뺌
    """
    gc = get(cfg, "market_area.gyeonggi_markets")
    frames = []
    with zipfile.ZipFile(paths()["raw"]["gg_stores"]) as zf:
        for name, info in sorted(zip_files(zf).items()):
            city, snap = Path(name).stem.split("_")
            if city in gc["cities"] and snap in gc["store_snapshots"]:
                d = pd.read_csv(zf.open(info), dtype=str, encoding="utf-8-sig").fillna("")
                frames.append(d.assign(region=city, snapshot=snap))
    s = pd.concat(frames, ignore_index=True).drop_duplicates()
    assert not s.duplicated(["snapshot", "상가업소번호"]).any(), "같은 시점에 같은 점포 번호가 두 번 있다"
    tr = Transformer.from_crs(4326, get(cfg, "market_area.crs"), always_xy=True)
    s["x"], s["y"] = tr.transform(pd.to_numeric(s["경도"], errors="coerce").values, pd.to_numeric(s["위도"], errors="coerce").values)
    ok = np.isfinite(s[["x", "y"]]).all(axis=1)
    return s[ok].reset_index(drop=True)


def gg_markets_cfg(cfg: dict, minimum: int | None = None) -> dict:
    """
    경기 상권용 설정 사본을 만듦: 지역별 기준 점포 수만 {시: 기준}으로 바꿈
    입력: cfg 설정(settings.md) — market_area.gyeonggi_markets / minimum 기준 점포 수(개, 없으면 gyeonggi_markets.min_stores, 요약 비교용은 25)
    출력: 설정 사본 (market_area.min_stores = {시: 기준 점포 수}, 나머지 상권 정의 값과 세는 점포는 강남·춘천과 같은 키)
    알고리즘
    1. cfg를 깊은 복사함
    2. 경기 9개 시마다 min_stores를 minimum(없으면 설정의 min_stores)으로 둠
    """
    import copy
    gc = get(cfg, "market_area.gyeonggi_markets")
    c = copy.deepcopy(cfg)
    c["market_area"]["min_stores"] = {city: (gc["min_stores"] if minimum is None else minimum) for city in gc["cities"]}
    return c


def build_markets_gg(cfg: dict, stores: pd.DataFrame, minimum: int | None = None, snapshots: list | None = None):
    """
    경기 9개 시의 밀집 중심 상권을 시 × 시점마다 만들어 이어 붙임
    입력: cfg 설정(settings.md) — market_area.gyeonggi_markets / stores 경기 점포 표 (시 × 시점 × 점포 1행, is_target 붙음)
      / minimum 기준 점포 수(개, 없으면 설정값) / snapshots 시점 목록(없으면 gyeonggi_markets.store_snapshots)
    출력: (markets 상권 표 (상권 1행), assign 배정 표 (점포 1행))
    알고리즘
    1. 경기용 설정 사본을 만듦(gg_markets_cfg)
    2. 시 × 시점마다 build_markets_method를 부름 (시마다 그 시 점포만으로 따로 계산)
    3. 상권 표와 배정 표를 각각 이어 붙임
    """
    gc = get(cfg, "market_area.gyeonggi_markets")
    c = gg_markets_cfg(cfg, minimum)
    out = [build_markets_method(c, stores, city, snap) for city in gc["cities"] for snap in (snapshots or gc["store_snapshots"])]
    mk, asg = zip(*out)
    return pd.concat(mk, ignore_index=True), pd.concat(asg, ignore_index=True)


def gg_city_boundaries(cfg: dict) -> dict:
    """
    경기 9개 시의 시 경계 면을 만듦
    입력: cfg 설정(settings.md) — region.boundary_file, market_area.crs, gyeonggi.cities.sgg_codes, market_area.gyeonggi_markets.cities
    출력: {시 이름: 시 경계 면 (EPSG:5179)}
    알고리즘
    1. dataset/raw/08 zip의 전국 행정동 경계를 읽어 EPSG:5179로 바꿈
    2. 시마다 시군구 코드가 그 시의 코드(sgg_codes)인 행정동을 고르고, 없으면 멈춤
    3. 고른 행정동을 합쳐 시 경계로 둠
    """
    import shapely
    with zipfile.ZipFile(paths()["raw"]["boundary"]) as zf:
        files = zip_files(zf)
        b = zf.read(files[next(n for n in files if n.endswith(get(cfg, "region.boundary_file")))])
    gdf = gpd.read_file(io.BytesIO(b)).to_crs(get(cfg, "market_area.crs"))
    codes = get(cfg, "gyeonggi.cities.sgg_codes")
    out = {}
    for city in get(cfg, "market_area.gyeonggi_markets")["cities"]:
        q = gdf[gdf["sgg"].astype(str).isin(codes[city])]
        assert len(q), city
        out[city] = shapely.union_all(q.geometry.values)
    return out


def gg_markets_summary(cfg: dict, stores: pd.DataFrame, markets: pd.DataFrame, assign: pd.DataFrame) -> pd.DataFrame:
    """
    경기 상권 요약 표를 시 × 시점마다 만듦
    입력: cfg 설정(settings.md) — market_area.gyeonggi_markets / stores 경기 점포 표 (시 × 시점 × 점포 1행) / markets 상권 표 (상권 1행)
      / assign 배정 표 (점포 1행)
    출력: 요약 표 (시 × 시점 1행) — counted(생활밀착 점포 수), n_market(상권 수), inside_pct(상권 안 비중, %), area_km2(상권 면적 합, km2),
      top_share_pct(가장 큰 상권의 점포가 그 시 생활밀착 점포에서 차지하는 비중, %), touch_boundary(시 경계선과 만나는 상권 수),
      counted_outside_city(좌표가 시 경계 밖인 생활밀착 점포 수), min_stores·min_stores_cmp(기준 점포 수, 개),
      n_market_cmp·inside_pct_cmp(기준을 min_stores_compare로 했을 때의 상권 수와 상권 안 비중, %)
    알고리즘
    1. 시 경계를 만들고(gg_city_boundaries), 기준 점포 수를 min_stores_compare로 한 상권도 따로 만듦 (요약에만 씀)
    2. 시 × 시점마다 센 점포 수, 상권 수, 상권 안 비중, 면적 합, 가장 큰 상권의 점포 비중을 구함
    3. 상권 경계가 시 경계선과 만나는 수를 셈 (이웃 시 점포는 보지 않아 시 경계에서 잘렸을 수 있음)
    4. 좌표가 시 경계 밖인 생활밀착 점포 수를 셈 (좌표와 시군구 코드가 어긋난 점포)
    5. 비교 기준의 상권 수와 상권 안 비중을 붙임
    """
    import shapely
    from shapely import wkt as _wkt
    gc = get(cfg, "market_area.gyeonggi_markets")
    city_poly = gg_city_boundaries(cfg)
    mk_c, as_c = build_markets_gg(cfg, stores, minimum=gc["min_stores_compare"])
    rows = []
    for (city, snap), a in assign[assign["counted"]].groupby(["region", "snapshot"], sort=False):
        m = markets[markets["region"].eq(city) & markets["snapshot"].eq(snap)]
        polys = m["geometry_wkt"].map(_wkt.loads).values
        s = stores[stores["region"].eq(city) & stores["snapshot"].eq(snap) & stores["is_target"]]
        ac = as_c[as_c["region"].eq(city) & as_c["snapshot"].eq(snap) & as_c["counted"]]
        rows.append({"city": city, "snapshot": snap, "min_stores": gc["min_stores"], "counted": len(a), "n_market": len(m),
                     "inside_pct": a["market_id"].ne("").mean() * 100, "area_km2": m["area_m2"].sum() / 1e6,
                     "top_share_pct": (m["n_store"].max() / len(a) * 100) if len(m) else np.nan,
                     "touch_boundary": int(shapely.intersects(polys, city_poly[city].boundary).sum()) if len(m) else 0,
                     "counted_outside_city": int((~shapely.contains_xy(city_poly[city], s["x"].values, s["y"].values)).sum()),
                     "min_stores_cmp": gc["min_stores_compare"],
                     "n_market_cmp": int((mk_c["region"].eq(city) & mk_c["snapshot"].eq(snap)).sum()),
                     "inside_pct_cmp": ac["market_id"].ne("").mean() * 100})
    return pd.DataFrame(rows)


def markets_geojson(cfg: dict, markets: pd.DataFrame) -> dict:
    """
    상권 표를 경위도 GeoJSON FeatureCollection으로 바꿈
    입력: cfg 설정(settings.md) — market_area.crs / markets 상권 표 (상권 1행, geometry_wkt EPSG:5179)
    출력: GeoJSON 사전 (상권 1개 = Feature 1개, EPSG:4326) — 속성 market_id, region, snapshot, min_stores, n_store, n_all, area_m2(m2)
    알고리즘
    1. 속성 열만 남기고 WKT를 면으로 읽어 EPSG:5179 GeoDataFrame을 만듦
    2. EPSG:4326으로 바꾸고 to_json(id 없이)을 사전으로 읽어 돌려줌
    """
    import json
    from shapely import wkt as _wkt
    cols = ["market_id", "region", "snapshot", "min_stores", "n_store", "n_all", "area_m2"]
    g = gpd.GeoDataFrame(markets[cols].reset_index(drop=True), geometry=markets["geometry_wkt"].map(_wkt.loads).values,
                         crs=get(cfg, "market_area.crs")).to_crs("EPSG:4326")
    return json.loads(g.to_json(drop_id=True))


def step_markets_gg(cfg: dict):
    """
    단계 10: 경기 9개 시 상가정보 점포에 KSIC를 붙이고 밀집 중심 상권을 만들어 저장함
    입력: cfg 설정(settings.md) — market_area.gyeonggi_markets, market_area.main_snapshot
    출력: 없음(파일 저장: dataset/processed/gg_stores14 (시 × 시점 × 점포 1행, STORE_COLS), gg_markets (상권 1행), gg_market_stores (점포 1행) .parquet)
    알고리즘
    1. 점포를 읽고 시 × 시점 27칸의 점포 수를 확인함
    2. KSIC를 붙이고(attach_ksic) exclude_semas_codes(R10402 비디오방) 점포는 세지 않음
    3. stores06이 있으면 06에 없던 KSIC 10차 코드 수를 알림 (10차 → 11차 연계표가 06 코드로 만든 것이라 10차 그대로 씀)
    4. 제외 43행, 코드 빈 점포 312행, 2025년 10월 시별 생활밀착 점포 수를 확인함
    5. 상권을 만들고(build_markets_gg) 모든 상권이 기준 점포 수 이상, 모든 점포가 한 번씩 배정됐는지 확인함
    6. 메인 시점(2025년 10월) 시별 상권 수를 확인함
    7. 요약 표(gg_markets_summary)의 메인 시점 부분을 출력하고 세 표를 저장함
    """
    gc = get(cfg, "market_area.gyeonggi_markets")
    stores = read_stores14(cfg)
    n = stores.groupby(["region", "snapshot"]).size().unstack().loc[gc["cities"], gc["store_snapshots"]]
    check(n.to_dict("list") == {"202506": [11990, 55234, 24463, 33855, 27642, 44756, 10155, 16797, 43936],
                                "202510": [12118, 55856, 24249, 33313, 27549, 45215, 10063, 16492, 44266],
                                "202512": [12080, 55639, 24204, 33130, 27451, 45055, 10074, 16476, 44287]},
          "경기 9개 시 상가정보 점포 수 (좌표 있는 점포, 시 × 시점 27칸)")
    stores = attach_ksic(cfg, stores)
    ex = stores["상권업종소분류코드"].isin(gc["exclude_semas_codes"])
    n_ex = int((ex & stores["is_target"]).sum())
    stores.loc[ex, "is_target"] = False
    seen06 = set(pd.read_parquet(paths()["processed_dir"] / "stores06.parquet", columns=["ksic10"])["ksic10"]) \
        if (paths()["processed_dir"] / "stores06.parquet").exists() else None
    if seen06 is not None:                                      # 강남·춘천(06)에 없던 KSIC 10차 코드: 10차 → 11차 변환표(ksic.v10_to_v11)가 06의 코드로 만든 것이라 알려 둔다
        new = stores[~stores["ksic10"].isin(seen06) & stores["ksic10"].ne("")]
        print(f"  알림: 06에 없던 KSIC 10차 코드 {new['ksic10'].nunique()}개, {len(new)}행 (그중 생활밀착으로 센 행 {int(new['is_target'].sum())}). "
              f"이 코드들은 11차에서 바뀌는지 확인하지 못해 10차 코드 그대로 썼다")
    target = stores.groupby(["region", "snapshot"])["is_target"].sum().unstack().loc[gc["cities"], gc["store_snapshots"]]
    check(n_ex == 43 and int(stores["ksic10"].eq("").sum()) == 312
          and target["202510"].tolist() == [7877, 38476, 17460, 23926, 17631, 27984, 7850, 9701, 29009],
          f"생활밀착 점포: 제외한 {gc['exclude_semas_codes']} 43행, KSIC 코드 빈 점포 312행, 2025년 10월 생활밀착 점포 수 (9개 시)")
    markets, market_stores = build_markets_gg(cfg, stores)
    check((markets["n_store"] >= markets["min_stores"]).all() and (markets["min_stores"] == gc["min_stores"]).all()
          and len(market_stores) == len(stores) and not market_stores.duplicated(["snapshot", "상가업소번호"]).any(),
          f"경기 상권 ({get(cfg, 'market_area.method')}): 모든 상권이 기준 점포 수({gc['min_stores']}개) 이상, 모든 점포가 한 번씩 배정됨")
    main_snap = get(cfg, "market_area.main_snapshot")
    n0 = markets[markets["snapshot"].eq(main_snap)].groupby("region").size().reindex(gc["cities"]).fillna(0).astype(int).tolist()
    # 메인 시점 값: 이 자료로 나온 시마다 상권 수
    check(n0 == [21, 82, 51, 59, 34, 82, 13, 23, 77], f"메인 시점(2025년 10월) 시마다 상권 수 {n0}")
    S = gg_markets_summary(cfg, stores, markets, market_stores)
    print(S[S["snapshot"].eq(main_snap)].round(2).to_string(index=False))
    for df, name in [(stores[STORE_COLS], "gg_stores14"), (markets, "gg_markets"), (market_stores, "gg_market_stores")]:
        print("  저장:", rel(save(df, name)), df.shape)


# ==============================================================================================================
# 실행
#   python preprocess.py          모든 단계
#   python preprocess.py 6 10     적은 단계만 (번호는 아래 목록의 단계 번호)
# ==============================================================================================================
STEPS = [("단계 1. 카드 데이터1 → card1", step_card1),
         ("단계 2. 기상 → wx_daily, wx_hourly, wx_normal", step_weather),
         ("단계 3. 개폐업 → bizreg", step_bizreg),
         ("단계 4. 카드 데이터2 → card2", step_card2),
         ("단계 5. 일 단위 보조 자료 → tour_daily, subway_daily, warning_events, warning_daily", step_daily_sources),
         ("단계 6. 상가정보와 상권 → stores06, markets, market_stores", step_markets),
         ("단계 7. 유동인구 → flow_age", step_flow),
         ("단계 8. 경기 카드소비 → gg_day_city_ind, gg_day_city_ind_hour, gg_day_city_ind_sexage, gg_day_city_dong, gg_file_checks, gg_industries",
          step_gg_card),
         ("단계 9. 경기 기상 → gg_weather_daily, gg_weather_hourly, gg_station_check", step_gg_weather),
         ("단계 10. 경기 상가정보와 상권(밀집 중심) → gg_stores14, gg_markets, gg_market_stores", step_markets_gg)]


def main():
    """
    전처리 단계를 차례로 돌림 (명령줄에 단계 번호를 주면 그 단계만)
    입력: 없음 (명령줄 인수: 단계 번호들, 예: 6 10)
    출력: 없음(단계마다 dataset/processed/*.parquet 저장, 단계별·전체 걸린 초 출력)
    알고리즘
    1. settings.md 메인 설정을 읽고(load, 검사 포함) 원자료·결과 폴더를 출력함
    2. 명령줄 단계 번호를 모음 (없으면 모든 단계)
    3. STEPS를 차례로 보며 고른 단계만 실행하고 걸린 초를 출력함
    4. 전체 걸린 초를 출력함
    """
    import sys
    cfg = load()                                   # settings.md 메인 설정 (검사 포함)
    P = paths()
    print("원자료:", rel(P["dataset_dir"]), "| 결과:", rel(P["processed_dir"]))
    only = {int(a) for a in sys.argv[1:]}          # 단계 번호를 주면 그 단계만 돌린다
    t_all = time.time()
    for k, (title, fn) in enumerate(STEPS, start=1):
        if only and k not in only:
            continue
        t = time.time()
        print(title)
        fn(cfg)
        print(f"  ({time.time() - t:.0f}초)")
    print(f"전처리 끝: {time.time() - t_all:.0f}초")


if __name__ == "__main__":
    main()
