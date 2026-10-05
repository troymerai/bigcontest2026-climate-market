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
- 5단계 판: 경기 자료(12·13) 전처리는 노트북 11에서 이 파일로 옮겼습니다(단계 8·9). 경기 카드는 압축을 풀면 48GB라 처음 만들 때 10~30분 걸리고,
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
    """전처리 점검 하나. 통과하면 '확인: ...'을 출력하고, 실패하면 멈춘다."""
    if not ok:
        raise AssertionError(f"전처리 점검 실패: {what}")
    print(f"  확인: {what}")


# ==============================================================================================================
# 단계 1. 카드 데이터1 (신한카드 결제, 시간대별) → card1
#   원자료: dataset/raw/01 zip 안의 '데이터1.txt' (탭 구분, CP949). 한 행 = 날짜 × 6시간 구간 × 가맹점 지역 × 업종 × 성별 × 연령대
#   1) 열 이름·날짜·금액 형식을 정리하고, 지역 코드를 이름(강남·춘천)으로 바꾼다
#   2) 카드 업종 91개에 KSIC 소분류와 분석 대상 여부를 붙인다 (settings.md card.industry_map)
#   3) 칸(위 조합)마다 처음~마지막 관측일 사이에 행이 없는 날을 0원 0건으로 채운다 (is_filled = True)
#      결제가 5건 미만이라 가려진 날인지, 실제로 결제가 없던 날인지는 확인되지 않았다(주최 측 답변 대기).
#      그래서 분석에서는 채우는 방식을 settings.md card.missing_cell_fill로 정하고, 다른 방식은 민감도 분석에서 본다.
# ==============================================================================================================
# 원자료 열 이름 → 새 이름 (신한카드 자료 형식. 정의값이 아니다)
CARD_RAW_COLS = {"TA_YMD": "date", "TIME_GB": "time_gb", "MCT_SGG_CD": "region", "MCT_RY_CD": "industry",
                 "SEX_CCD": "sex", "AGE_CCD": "age", "TS_AT": "amount", "USE_CNT": "cnt"}


def read_card1_raw() -> pd.DataFrame:
    """dataset/raw/01 zip 안의 데이터1.txt를 모두 글자로 읽는다 (탭 구분, CP949)."""
    with zipfile.ZipFile(paths()["raw"]["card"]) as zf:
        files = zip_files(zf)
        name = next(n for n in files if n.endswith("데이터1.txt"))
        return pd.read_csv(zf.open(files[name]), sep="\t", encoding="cp949", dtype=str)


def clean_card(cfg: dict, raw: pd.DataFrame) -> pd.DataFrame:
    """열 이름, 날짜·금액·건수 형식, 지역 표기(region.card_sgg_map), 연령 표기의 공백을 정리한다."""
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
    """업종 매핑 표 (settings.md card.industry_map, 카드 업종 91개: [KSIC 소분류, 분석 대상, 제외 사유]).
    제외 업종과 제외 사유가 card.excluded_industries와 같은지도 확인한다 (두 곳에 적은 값이 어긋나지 않게)."""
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
    """KSIC 소분류(industry_group)와 분석 대상 여부(is_target)를 붙인다. 매핑에 없는 업종이 있으면 멈춘다."""
    out = df.merge(imap[["industry", "industry_group", "is_target"]], on="industry", how="left")
    assert out["is_target"].notna().all(), f"매핑에 없는 업종: {sorted(out.loc[out['is_target'].isna(), 'industry'].unique())}"
    return out


def fill_zero(df: pd.DataFrame, key: list[str], imap: pd.DataFrame) -> pd.DataFrame:
    """칸(key)마다 처음~마지막 관측일 사이의 빠진 날을 0원 0건 행으로 채우고 is_filled=True를 붙인다.
    처음 관측일 전과 마지막 관측일 뒤는 채우지 않는다 (그 칸이 아직 없었거나 없어진 기간일 수 있음)."""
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
    """통합자료 폴더의 관측소별 일자료·시간자료를 읽는다. 반환: (일자료, 시간자료, 읽은 파일 목록)."""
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
    """관측소 이름, 종류(ASOS·AWS), 지역을 붙이고 시간 열을 날짜형으로 바꾼 뒤 관측소·시간 순으로 정렬한다."""
    reg = {int(k): v for k, v in get(cfg, "weather.station_registry").items()}
    df[time_col] = pd.to_datetime(df[time_col])
    df["stn_name"] = df["stn_id"].map(lambda s: reg[s][0])
    df["stn_type"] = df["stn_id"].map(lambda s: reg[s][1])
    df["region"] = df["stn_id"].map(lambda s: reg[s][2])
    front = ["region", "stn_id", "stn_name", "stn_type", time_col]
    df = df[front + [c for c in df.columns if c not in front]]
    return df.sort_values(["stn_id", time_col]).reset_index(drop=True)


def fill_rain(cfg: dict, df: pd.DataFrame, rain_cols: list[str], ref_col: str) -> dict:
    """강수 빈칸 채우기 (weather.missing.rain_blank_to_zero = when_temp_observed):
    같은 날(시각)의 기온(ref_col)이 관측됐을 때만 강수 빈칸을 0으로 채운다. 관측소는 비가 없으면 강수를 빈칸으로 두는 일이 많다.
    반환: 열별 채운 칸 수."""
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
    """평년값 (weather.normal): 관측소·월·일별 최고·최저기온 평균을 7일 중앙 이동평균으로 다듬는다.
    반환: stn_id, month, day, tmax_normal, tmin_normal."""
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
    """전국 행정동 경계(dataset/raw/08)에서 강남구·춘천시만 남긴다: region, dong, adm_nm, adm_cd, adm_cd2, adm_cd8_mois, geometry.
    웹페이지의 지역 경계에도 쓴다 (analysis.web_data)."""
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
    """업종 파일 34개 × 시도 2개를 읽어 분석 지역(강남구, 춘천시) 사업장만 남긴다. 반환: (사업장 표, 파일별 기록)."""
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
    """좌표(bizreg.coord_crs)를 행정동 경계 좌표계로 바꿔 점이 들어가는 행정동을 붙인다.
    반환: (dong, adm_cd8_mois가 붙은 표, 조인 기록: 좌표 없는 행·조인 안 된 행 수와 예시)."""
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
    """dataset/raw/01 zip 안의 데이터2 파일을 모두 글자로 읽는다 (탭 구분, CP949)."""
    with zipfile.ZipFile(paths()["raw"]["card"]) as zf:
        files = zip_files(zf)
        names = [n for n in files if "데이터2" in n and n.endswith(".txt")]
        assert len(names) == 1, f"데이터2 파일이 하나가 아니다: {names}"
        return pd.read_csv(zf.open(files[names[0]]), sep="\t", encoding="cp949", dtype=str)


def clean_card2(cfg: dict, raw: pd.DataFrame) -> pd.DataFrame:
    """거주 시도 열 이름을 바꾼 뒤 카드 데이터1과 같은 정리(clean_card)를 한다."""
    return clean_card(cfg, raw.rename(columns=CARD2_RAW_COLS))


def step_card2(cfg: dict):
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
    """region, date, visitor_type, visitors(행정동 합), n_dong. 방문자 유형 이름은 settings.md tour.label_map."""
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
    """UTF-8(BOM 포함)로 읽고, 안 되면 CP949로 읽는다 (지하철 월별 파일 44개 중 2024-02·2025-02 두 개가 CP949)."""
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(io.StringIO(b.decode(enc)), index_col=False)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8-sig/cp949", b[:20], 0, 1, "두 인코딩 모두 실패")


def read_subway(cfg: dict) -> pd.DataFrame:
    """region, date, riders(승차 + 하차), n_station. 파일에 있는 모든 날짜 (전년 비교에도 쓸 수 있게)."""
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
    """해당지역 글을 괄호 밖 마침표로 나눈다. 예: '서울(서울동남권). 경기도(...)' → ['서울(서울동남권)', '경기도(...)']"""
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
    """해당지역 글이 지역을 덮는가. 괄호가 없으면 시도 전체, '(...제외)'면 제외 목록에 없을 때, 아니면 괄호 안에 있을 때."""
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
    """통보문 → 특보 사건: region, time, item, type(폭염·호우 등), level(주의보·경보), action(발표·변경·해제·연장)."""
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
    """분석 기간 매시 정각의 발효 상태: region, type, datetime, level('없음'이면 발효 아님).
    그 시각까지의 마지막 통보를 따른다. 해제는 해제한 단계와 지금 단계가 같을 때만 '없음'으로 바꾼다."""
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
    """region, date, type, on_hours(발효 시간 수), on(그날 한 시각이라도 발효). settings.md warnings.types에 있는 특보만."""
    h = hours[hours["type"].isin(get(cfg, "warnings.types"))].copy()
    h["date"], h["on"] = h["datetime"].dt.normalize(), h["level"].ne("없음")
    d = h.groupby(["region", "date", "type"])["on"].agg(on_hours="sum", on="any").reset_index()
    return d


def step_daily_sources(cfg: dict):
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
#   3) 상권: 밀집 중심(B, settings.md market_area.method = greedy_cluster, 팀 결정 2026-10-05). 밀집도 봉우리를 중심으로 정하고
#      주변 생활밀착 점포를 가장 가까운 중심에 묶는다 (Hidalgo 외 2020 방식). 그전 메인이던 연결 상권(D)과 비교용 정의(L1·A·C·E·E2),
#      L1 재현 점검은 2026-10-05에 뺐다 (코드는 팀 내부 작업 기록 market_greedy_main_2026-10-05/before/code/preprocess.py).
#      공통 규칙: 세는 점포(생활밀착 점포)는 상권 하나에만 들어가야 한다(둘 이상이면 오류). 세지 않는 점포는 닿는 상권이 있으면
#      그 상권에 붙인다(정보용). 상권 번호는 상권 중심의 x, 그다음 y 순서.
# ==============================================================================================================
def read_stores06(cfg: dict) -> pd.DataFrame:
    """dataset/raw/06 zip의 '<시군구>_<시점>.csv' 파일들 → 점포 표 (region, snapshot, 원자료 열, x, y[EPSG:5179])."""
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
    """점포 표에 KSIC 11차 코드와 소분류, 생활밀착 점포 여부를 붙인다.
    - ksic10: 상가정보의 표준산업분류코드(10차)에서 앞 알파벳을 뺀 5자리. 빈 값이면 ''
    - ksic11: ksic.v10_to_v11에 있으면 그 첫 코드(한 10차 코드가 여럿으로 나뉘어도 모두 같은 소분류라 소분류에는 영향 없음), 없으면 10차와 같음
    - ksic_group: ksic11의 앞 3자리(소분류). ksic_group_name: ksic.groups에 있는 이름(없으면 '')
    - is_target (생활밀착 점포): 코드가 있고, 소분류가 ksic.analysis_groups에 들고, ksic11이 market_area.exclude_store_codes가 아님"""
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
    """한 지역·시점의 점포와 '세는 점포' 표시 (market_area.count_stores = analysis_groups: 생활밀착 점포만)."""
    count = get(cfg, "market_area.count_stores")
    assert count == "analysis_groups"
    d = stores[stores["region"].eq(region) & stores["snapshot"].eq(snapshot)].reset_index(drop=True)
    return d, d["is_target"].to_numpy(), count


def _markets_from_polys(cfg: dict, d: pd.DataFrame, counted: np.ndarray, polys: list, region: str, snapshot: str,
                        minimum: int, count: str):
    """상권 경계 목록 → (markets, assign).
    - 점포는 닿는 경계의 상권에 들어간다. 세는 점포가 두 상권에 걸리면 오류(정의가 잘못된 것)
    - markets: market_id, region, snapshot, min_stores, count, n_store(센 점포 수), n_all(모든 점포 수), area_m2,
               top_building_share(가장 많은 건물 하나에 있는 센 점포 비중), geometry_wkt
    - assign: 상가업소번호 → market_id(상권 밖이면 빈 값), counted(센 점포인지)"""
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
    """점포마다 밀집도 A_i = Σ_j exp(−γ d_ij) (자기 자신 포함, 같은 좌표의 점포는 각각 1). cutoff_m 밖은 더하지 않는다(무시할 만큼 작음).
    같은 좌표의 점포를 묶어 계산한다."""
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
    """B (greedy_cluster, 밀집 중심, settings.md market_area.greedy): Choi 외(2025)·Yu 외(2026)의 소상공인 군집(Hidalgo 외 2020 방식).
    1) 세는 점포마다 밀집도 A_i (γ, cutoff_m)
    2) 중심 = 좌표의 A가 반경 peak_radius_m 안에서 가장 크고 문턱 이상인 좌표 (같으면 먼저 나온 좌표)
    3) A가 문턱 이상인 세는 점포를 가장 가까운 중심에 배정 (max_radius_m 안만. 그 밖은 뺌)
    4) 배정 점포가 min_stores[지역] 미만인 군집은 버린다 (그 점포를 다른 중심에 다시 배정하지 않음)
    5) 경계 = 중심의 보로노이 칸 ∩ 배정 점포 주변 boundary_buffer_m ∩ 중심에서 max_radius_m 원
    문턱은 절대값(member_min_effective·peak_min_effective)과, 있으면 지역 안 분위(member_min_quantile·peak_min_quantile) 중 큰 값."""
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
    """settings.md market_area.method(greedy_cluster 하나)로 한 지역·시점의 상권을 만든다. 반환: (markets, assign)."""
    m = get(cfg, "market_area.method")
    if m == "greedy_cluster":
        return build_markets_greedy(cfg, stores, region, snapshot)
    raise ValueError(m)


def market_method_summary(markets: pd.DataFrame, assign: pd.DataFrame) -> pd.DataFrame:
    """상권 요약: 지역마다 상권 수, 센 점포 중 상권 안 비중(%), 면적, 센 점포 수 중앙값, 건물 하나가 절반 넘는 상권 수."""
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
    # 메인 시점 값: 2026-10-04까지 12 노트북이 비교용 정의(market_greedy)로 계산한 값과 같아야 한다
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
    """→ (긴 표: month, block_cd, x, y, region, sex, age, pop / 파일별 완전 중복 행 수). 완전 중복 행은 뺀다(flow.dedup)."""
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
#          gg_file_checks, gg_industries   (5단계 판에서 노트북 11의 1~3절을 옮김)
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
    """csv 한 개(바이트) → (pyarrow 표, 인코딩). UTF-8로 읽히지 않으면 CP949로 풀어 UTF-8로 바꾼다. 앞의 BOM은 뗀다. 날짜는 date32."""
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
    """keys로 묶어 금액·건수 합과 원자료 행 수를 구하고 시 이름을 붙인다."""
    a = t.group_by(keys).aggregate([("amt", "sum"), ("cnt", "sum"), ("amt", "count")])
    a = a.rename_columns([c.replace("amt_sum", "amt").replace("cnt_sum", "cnt").replace("amt_count", "n_rows") for c in a.column_names])
    return a.append_column("city", pa.array([city] * a.num_rows, pa.string()))


def _gg_check_one(t: pa.Table, month: str, city: str, name: str) -> dict:
    """파일 하나의 점검 기록."""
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
# 단계 9. 경기 기상 (공식 데이터셋 13) → gg_weather_daily, gg_weather_hourly, gg_station_check   (노트북 11의 4절을 옮김)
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
    G = get(cfg, "gyeonggi")
    P = paths()
    wz = zipfile.ZipFile(P["raw"]["gg_weather"])
    wzf = zip_files(wz)

    def csv_(name: str) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(wz.read(wzf[name])), encoding="cp949")

    def read_kma(pattern: str) -> pd.DataFrame:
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
#   2026-10-03에는 연결 상권(D)으로 만들었고, 2026-10-05 팀 결정으로 밀집 중심(B)으로 바꿨다.
#   1) 점포 표: 단계 6과 같다 (글자로 읽고 빈칸은 '', 완전 중복 제거, 경위도 → EPSG:5179). 지역(region) = 시 이름
#   2) 생활밀착 점포: 단계 6과 같은 KSIC 규칙(attach_ksic) + exclude_semas_codes(R10402 비디오방)는 세지 않는다
#   3) 상권: 시마다 그 시의 점포만으로 따로 계산한다. 구가 있는 시는 시 전체가 한 지역이다. 기준 점포 수는 9개 시 모두 min_stores(30개)
#   4) 요약(gg_markets_summary): 시 × 시점마다 생활밀착 점포 수, 상권 수, 상권 안 비중, 면적 합, 가장 큰 상권의 점포 비중,
#      시 경계에 닿는 상권 수, 기준을 min_stores_compare(25개)로 했을 때의 상권 수와 상권 안 비중(요약에만 내고 상권으로 저장하지 않음)
#   경기 자료로 분석·모형을 할 때 쓰도록 남기는 결과다. 경기 카드소비는 행정동 단위라 상권과 카드 매출을 잇는 방법은 아직 정하지 않았다.
#   강남·춘천의 stores06·markets·market_stores는 건드리지 않는다.
# ==============================================================================================================
def read_stores14(cfg: dict) -> pd.DataFrame:
    """dataset/raw/14 zip의 '<시>_<시점>.csv' 파일들 → 점포 표 (region = 시 이름, snapshot, 원자료 열, x, y[EPSG:5179])."""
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
    """경기 상권을 만드는 설정: 메인 설정을 그대로 두고 지역별 기준 점포 수만 {시: min_stores}로 바꾼 사본.
    minimum을 주면 그 값(요약 표의 비교용 25개)을 쓴다. 상권 정의의 값과 세는 점포는 강남·춘천과 같은 키를 읽는다."""
    import copy
    gc = get(cfg, "market_area.gyeonggi_markets")
    c = copy.deepcopy(cfg)
    c["market_area"]["min_stores"] = {city: (gc["min_stores"] if minimum is None else minimum) for city in gc["cities"]}
    return c


def build_markets_gg(cfg: dict, stores: pd.DataFrame, minimum: int | None = None, snapshots: list | None = None):
    """경기 9개 시의 상권(밀집 중심): 시 × 시점마다 build_markets_method를 부른다. 반환: (markets, assign)."""
    gc = get(cfg, "market_area.gyeonggi_markets")
    c = gg_markets_cfg(cfg, minimum)
    out = [build_markets_method(c, stores, city, snap) for city in gc["cities"] for snap in (snapshots or gc["store_snapshots"])]
    mk, asg = zip(*out)
    return pd.concat(mk, ignore_index=True), pd.concat(asg, ignore_index=True)


def gg_city_boundaries(cfg: dict) -> dict:
    """{시: 시 경계 면[EPSG:5179]}. 전국 행정동 경계(dataset/raw/08)에서 그 시의 시군구 코드(gyeonggi.cities.sgg_codes)인 행정동을 합친다."""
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
    """경기 상권 요약 (시 × 시점).
    counted 생활밀착 점포 수 / n_market 상권 수 / inside_pct 생활밀착 점포 중 상권 안 비중(%) / area_km2 상권 면적 합
    top_share_pct 가장 큰 상권의 점포가 그 시 생활밀착 점포에서 차지하는 비중(%)
    touch_boundary 상권 경계가 시 경계선과 만나는 상권 수 (시 경계에서 잘렸을 수 있는 상권. 이웃 시의 점포는 보지 않았으므로)
    counted_outside_city 좌표가 시 경계 밖에 있는 생활밀착 점포 수 (좌표와 시군구 코드가 어긋난 점포)
    n_market_cmp·inside_pct_cmp 기준 점포 수를 min_stores_compare로 했을 때의 상권 수와 상권 안 비중"""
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
    """상권 표(geometry_wkt, EPSG:5179) → 경위도(EPSG:4326) GeoJSON FeatureCollection. 속성: market_id, region, snapshot, n_store, n_all, area_m2, min_stores."""
    import json
    from shapely import wkt as _wkt
    cols = ["market_id", "region", "snapshot", "min_stores", "n_store", "n_all", "area_m2"]
    g = gpd.GeoDataFrame(markets[cols].reset_index(drop=True), geometry=markets["geometry_wkt"].map(_wkt.loads).values,
                         crs=get(cfg, "market_area.crs")).to_crs("EPSG:4326")
    return json.loads(g.to_json(drop_id=True))


def step_markets_gg(cfg: dict):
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
    # 메인 시점 값: 2026-10-04까지 12 노트북이 비교용 정의(market_greedy)를 경기에 적용해 계산한 값과 같아야 한다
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
