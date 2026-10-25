"""팀 공유용 분석 표 만들기: "지역 × 공통 업종 × 날" 표 하나에 카드 매출, 나눠 본 매출(연령대·성별·시간대), 달력, 날씨, 분석 표시를 담는다.

    conda activate 26bigcontest
    python code/team_tables/make_team_tables.py

- 한 행 = 지역 × 공통 업종 × 날. 강남·춘천(대회 제공 카드 데이터)과 경기 8개 시(경기도 시군 민간데이터 카드소비)를 한 파일에 넣는다.
- 공통 업종 = 두 자료의 업종을 한국표준산업분류(KSIC) 11차 소분류로 모은 뒤, 두 자료의 범위가 맞도록 한쪽에만 있는 업종을 뺀 것
  (공통 업종 17개. 종합병원은 점포 수와 유동인구로 상권에 나눌 근거가 약해 뺌).
  이 폴더의 표 세 개가 정한다 (settings.md는 건드리지 않는다):
  - common_industries.csv      공통 업종의 이름(KSIC 11차 이름으로 실제 범위를 적은 것)과 바탕이 되는 KSIC 소분류. r_name은 팀원 R 결과의 업종 이름,
                               r_same_scope는 R 결과와 업종 범위가 같은지(0이면 범위가 달라 R과 견주지 않음)
  - gg_industry_ksic.csv       경기 업종 → 소분류. ksic_group이 '-'인 업종은 공통 업종에 넣지 않는다
  - gn_industry_excluded.csv   강남·춘천 카드 업종 가운데 공통 업종에 넣지 않는 것(reason_inferred = 1이면 이유가 추론). 나머지는 settings.md card.industry_map의 소분류를 그대로 따른다
  - 업종_대응표.csv            팀 마스터 업종 대응표. 만든 대응표가 이것과 같아야 한다 (다르면 멈춤)
- 연령대·성별·시간대는 행으로 나누지 않고 열로 붙인다(행으로 나누면 더할 때 같은 매출을 두 번 세기 쉽다).
- 매출은 새로 추정하지 않고 더하기만 한다. 달력·날씨·이상기상 표시는 분석 함수(code/analysis.py)가 만드는 값이고, 그 정의값은 모두 settings.md에서 읽는다.
- 결과: dataset/results/team_tables/ (카드 값이 들어 있어 git에 올리지 않는다)
  - 지역_업종_날.csv, 지역_업종_날.parquet
  - 업종_대응표.csv: 두 자료의 원래 업종이 어느 공통 업종에 들어갔는지 (매출 비중, 넣거나 뺀 이유)
  - 열_설명.md
"""
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analysis  # noqa: E402
import common  # noqa: E402

T0 = time.time()
cfg = common.load()
OUT = common.paths()["results_dir"] / "team_tables"
OUT.mkdir(parents=True, exist_ok=True)
NAME = "지역_업종_날"

G = common.get(cfg, "gyeonggi")
E = list(analysis.model_events(cfg))                         # 이상기상 (폭염일, 강수일, 강한 비, 고습도일, 한파일)
KSIC = common.get(cfg, "ksic.groups")                        # 소분류 코드 → 이름
CUT = common.get(cfg, "card.age.sparse_zero_day_share")      # 빈 날이 많은 칸의 기준 (매출 0인 날 비중)
TEEN = "10대"                                                # 분석에서 빼는 가장 어린 연령대 (analysis.long_panel과 같은 이름)
AGES = [TEEN] + list(analysis.AGE_ORDER)                     # 10대, 20대, …, 60대 이상
AGE = {a: "amount_age" + re.sub(r"\D", "", a) for a in AGES}
SEX = {"여성": "amount_female", "남성": "amount_male"}
SLOT = {s: f"amount_slot_{s}" for s in common.get(cfg, "time_unit.slots")}          # 강남·춘천: 6시간 구간 4개


def hour_col(label: str) -> str:
    """
    경기 시간대 구간 이름을 나눠 본 매출의 열 이름으로 바꿈 ('07:00~08:59' → amount_hour_07_08, '23:00~23:59' → amount_hour_23)
    입력: label 시간대 구간 글자("시작 시각~끝 시각", settings.md gyeonggi.codes.hour의 값)
    출력: 열 이름 글자
    알고리즘
    1. "~"로 나눠 앞뒤 시각의 시(두 자리)를 꺼냄
    2. 시가 같으면 amount_hour_시, 다르면 amount_hour_시작_끝
    """
    a, b = (t[:2] for t in label.split("~"))
    return f"amount_hour_{a}" if a == b else f"amount_hour_{a}_{b}"


HOUR = {k: hour_col(v) for k, v in G["codes"]["hour"].items()}                      # 경기: 길이가 다른 구간 10개
SPLIT = list(AGE.values()) + list(SEX.values()) + list(SLOT.values()) + list(HOUR.values())
DAYCOLS = ["year", "month", "day_idx", "week", "dow", "is_weekend", "is_holiday", "is_offday", "is_chuseok_break", "chuseok_day", "is_month_end"]
WXCOLS = ["tmax_day", "tmin_day", "rain_sum_day", "rain_max1h_day", "hum_mean_day", "temp_main"] + E + ["any_ev", "normal_day"]
COLS = ["date", "data", "region", "industry", "ksic_group", "amount", "cnt", "is_filled"] + SPLIT + DAYCOLS + WXCOLS + ["cell_used", "cv_fold", "holdout"]


def wide(d: pd.DataFrame, keys: list[str], col: str, names: dict) -> pd.DataFrame:
    """
    금액을 col 값마다 한 열로 폄 (keys마다 한 행)
    입력: d 카드 매출 행 표(amount 원) / keys 한 행이 될 열 목록(예: 지역 × 업종 × 날) / col 열로 펼 열 이름(연령대·성별·시간대)
        / names {col 값: 새 열 이름}(같은 열 이름으로 가는 값은 더함)
    출력: 표 (keys 조합마다 한 행) — keys 열 + names의 열 이름마다 금액(원, 없는 칸 0)
    알고리즘
    1. col 값을 names로 열 이름으로 바꿈. 이름이 없는 값이 있으면 멈춤(assert)
    2. keys × 열 이름으로 amount를 더해 열로 폄 (없는 칸은 0)
    3. names 순서의 열 이름(겹치는 이름은 한 번)으로 열을 맞추고 없는 열은 0
    """
    c = d[col].map(names)
    assert c.notna().all(), f"{col}에 이름이 없는 값이 있다: {sorted(d.loc[c.isna(), col].unique())}"
    t = d.assign(_c=c).groupby(keys + ["_c"], observed=True)["amount"].sum().unstack("_c", fill_value=0)
    return t.reindex(columns=list(dict.fromkeys(names.values())), fill_value=0).reset_index()


def check_split(d: pd.DataFrame, label: str):
    """
    나눠 본 열(연령대·성별·시간대)을 더하면 그 행의 매출과 같은지 확인함
    입력: d 지역 × 공통 업종 × 날 표(amount 원과 나눠 본 금액 열) / label 자료 이름("강남·춘천" 또는 "경기")
    출력: 없음 (다르면 AssertionError)
    알고리즘
    1. 연령대·성별 묶음과, 강남·춘천이면 6시간 구간·경기면 시간대 묶음을 차례로 봄
    2. 매출이 있는 행은 묶음 열의 합이 amount와 같은지(np.allclose) 봄
    3. 매출이 빈칸인 행은 묶음 열도 모두 빈칸인지 봄
    """
    ok = d["amount"].notna()
    for cols in (AGE, SEX, SLOT if label == "강남·춘천" else HOUR):
        cols = list(dict.fromkeys(cols.values()))
        assert np.allclose(d.loc[ok, cols].sum(axis=1), d.loc[ok, "amount"]), f"{label}: {cols[0]} … 의 합이 매출과 다르다"
        assert d.loc[~ok, cols].isna().all().all()


# ==============================================================================================================
# 0. 공통 업종: 팀이 정한 표 세 개를 읽고 서로 맞는지 본다
# ==============================================================================================================
rows_all = analysis.analysis_rows(cfg)                      # 강남·춘천: 법인·분석 제외 업종을 뺀 관측 행 (연령은 60대 이상을 하나로 묶은 것)
rows_all["industry_group"] = rows_all["industry_group"].astype(str)
GN_GROUPS = sorted(rows_all["industry_group"].unique())
GN_MAP = rows_all.drop_duplicates("industry").set_index("industry")["industry_group"]       # 카드 업종 → 소분류 (settings.md card.industry_map)
CITIES = G["cities"]["main"]
EXCL = analysis.gg_excluded(cfg)
gcal = analysis.gg_calendar(cfg)
ind = common.processed("gg_industries").drop_duplicates("card_tpbuz_cd").set_index("card_tpbuz_cd")
src = analysis.gg_card("gg_day_city_ind")
src = src[src["city"].isin(CITIES) & ~src["card_tpbuz_cd"].isin(EXCL) & src["date"].isin(gcal["date"])].rename(columns={"amt": "amount"})
codes = sorted(src["card_tpbuz_cd"].unique())               # 경기 분석 업종

mp = pd.read_csv(HERE / "gg_industry_ksic.csv", dtype=str, encoding="utf-8")        # 경기 업종 → 소분류
assert sorted(mp["card_tpbuz_cd"]) == codes, "대응표의 업종이 경기 분석 업종과 다르다"
assert (mp["card_tpbuz_cd"].map(ind["card_tpbuz_nm_2"]) == mp["industry_name"]).all(), "대응표의 업종 이름이 원자료와 다르다"
inb = mp["ksic_group"].ne("-")                                                      # 공통 업종에 넣은 경기 업종
MK = mp.loc[inb].set_index("card_tpbuz_cd")["ksic_group"]                           # 경기 업종 코드 → 소분류

CN = pd.read_csv(HERE / "common_industries.csv", dtype=str, encoding="utf-8")       # 공통 업종 이름과 바탕 소분류
CN = CN.sort_values("order", key=lambda s: s.astype(int)).reset_index(drop=True)
COMMON = list(CN["ksic_group"])                                                     # 공통 업종의 바탕 소분류 (팀이 정한 순서)
CNAME = CN.set_index("ksic_group")["common_name"]
assert CN["ksic_group"].is_unique and CN["common_name"].is_unique
assert set(COMMON) == set(MK), "공통 업종 목록과 경기 대응표의 소분류가 다르다"
assert set(COMMON) <= set(GN_GROUPS), "강남·춘천에 없는 소분류가 공통 업종에 있다"

GX = pd.read_csv(HERE / "gn_industry_excluded.csv", dtype=str, encoding="utf-8")    # 강남·춘천 카드 업종 가운데 공통 업종에 넣지 않는 것
assert GX["industry"].is_unique and set(GX["industry"]) <= set(GN_MAP.index), "강남·춘천에 없는 업종이 뺄 목록에 있다"
assert (GX["industry"].map(GN_MAP) == GX["ksic_group"]).all() and set(GX["ksic_group"]) <= set(COMMON), "뺄 목록의 소분류가 settings.md와 다르다"
rows = rows_all[rows_all["industry_group"].isin(COMMON) & ~rows_all["industry"].isin(GX["industry"])]
assert set(rows["industry_group"]) == set(COMMON)
TRIMMED = [k for k in COMMON if k in set(GX["ksic_group"])]                         # 강남·춘천 쪽 업종 일부를 뺀 공통 업종
print(f"공통 업종 {len(COMMON)}개 | 강남·춘천 카드 업종 {rows_all['industry'].nunique()}개 중 {rows['industry'].nunique()}개, 경기 업종 {len(mp)}개 중 {int(inb.sum())}개가 듦")

# ==============================================================================================================
# 1. 강남·춘천: 지역 × 공통 업종 × 날 (노트북의 analysis.panel과 같은 방식: 처음~마지막 결제일 사이의 빈 날은 0원, 그 밖은 빈 값)
# ==============================================================================================================
cal = analysis.calendar_build(cfg)
W = analysis.Weather(cfg, cal)
dx = analysis.day_x_table(cfg, W, cal)                      # 날마다 이상기상 0/1과 모형에 쓰는 기온(temp_main)
nd = analysis.normal_days(dx, cal)                          # 평상시 날
split = analysis.split_table(cfg)

# 날 표 (지역 × 날): 달력 + 날씨 + 이상기상 표시 + 교차검증 겹
day = (W.day[["region", "day_idx", "tmax_day", "tmin_day", "rain_sum_day", "rain_max1h_day", "hum_mean_day"]]
       .merge(dx[["region", "day_idx", "temp_main"] + E + ["any_ev"]], on=["region", "day_idx"])
       .merge(nd[["region", "day_idx", "normal"]].rename(columns={"normal": "normal_day"}), on=["region", "day_idx"])
       .merge(cal, on="day_idx"))
fold = split[split["data"].eq("강남·춘천")].assign(date=lambda q: pd.to_datetime(q["date"]))[["date", "cv_fold"]]
day = day.merge(fold, on="date", how="left")
day["year"] = day["date"].dt.year
assert len(day) == 2 * len(cal) and day["cv_fold"].notna().all()

KEYS = common.get(cfg, "card.cell_keys")["group"]           # region, industry_group (노트북이 소분류 단위로 볼 때 쓰는 칸)
combos, A = analysis.panel(cfg, rows, KEYS, "day", cal, value="amount")
c2, B = analysis.panel(cfg, rows, KEYS, "day", cal, value="cnt")
_, O = analysis.panel(cfg, rows, KEYS, "day", cal, mode="keep_nan")                 # 채우기 전 (결제 행이 없는 날은 빈 값)
assert c2[KEYS].equals(combos[KEYS])
C, D, _ = A.shape
gn = pd.DataFrame({"cid": np.repeat(np.arange(C), D), "day_idx": np.tile(np.arange(D), C), "amount": A.reshape(-1), "cnt": B.reshape(-1)})
gn["is_filled"] = np.isnan(O.reshape(-1)) & gn["amount"].notna()                    # 결제 행이 없어 0원으로 채운 날
gn = gn.merge(combos, on="cid").drop(columns="cid")

r = rows.merge(cal[["date", "day_idx"]], on="date")
for col, names in (("age", AGE), ("sex", SEX), ("time_gb", SLOT)):
    gn = gn.merge(wide(r, KEYS + ["day_idx"], col, names), on=KEYS + ["day_idx"], how="left")
mine = list(AGE.values()) + list(SEX.values()) + list(SLOT.values())
gn.loc[gn["amount"].notna(), mine] = gn.loc[gn["amount"].notna(), mine].fillna(0)   # 0원으로 채운 날은 나눠 본 열도 0
check_split(gn, "강남·춘천")


def same_as(panel_: pd.DataFrame) -> bool:
    """
    analysis.long_panel 결과의 금액·건수가 이 스크립트의 강남·춘천 표(gn)의 같은 칸·같은 날 값과 모두 같은지 봄
    입력: panel_ analysis.long_panel 결과 표(지역 × 소분류 × 날, amount 원·cnt 건)
    출력: 참/거짓 (bool)
    알고리즘
    1. 지역 × 소분류 × 날로 gn과 붙임
    2. panel_의 모든 행이 붙고 amount·cnt가 빈 값까지 똑같으면 참
    """
    m_ = panel_[KEYS + ["day_idx", "amount", "cnt"]].merge(gn[KEYS + ["day_idx", "amount", "cnt"]], on=KEYS + ["day_idx"], suffixes=("", "_t"))
    return len(m_) == len(panel_) and np.array_equal(m_["amount"], m_["amount_t"], equal_nan=True) and np.array_equal(m_["cnt"], m_["cnt_t"], equal_nan=True)


# 분석에 쓰는 칸: 노트북과 같은 함수를 공통 업종에 넣은 업종만으로 돌려 판정한다
I, dI = analysis.long_panel(cfg, cal, KEYS, dx, rows, values=("amount", "cnt"))
gn["cell_used"] = (gn["region"] + "|" + gn["industry_group"]).isin(set(I["cell"]))
assert I["cell"].nunique() + len(dI) == C and same_as(I), "강남·춘천: 분석에 쓰는 칸의 값이 analysis.long_panel과 다르다"
# 업종을 빼지 않은 공통 업종은 노트북의 소분류 단위 표(모든 분석 업종으로 만든 것)와 날마다 같아야 한다
I0, _ = analysis.long_panel(cfg, cal, KEYS, dx, rows_all, values=("amount", "cnt"))
assert same_as(I0[I0["industry_group"].isin(COMMON) & ~I0["industry_group"].isin(TRIMMED)]), "강남·춘천: 손대지 않은 공통 업종의 값이 노트북과 다르다"
assert np.isclose(gn["amount"].sum(), rows["amount"].sum())
GN_TOTAL = rows_all.groupby("region")["amount"].sum()                               # 지역의 분석 매출 전체 (공통 업종이 아닌 것도 포함)
GN_BY_GROUP = rows.groupby("industry_group")["industry"].agg(lambda s: ", ".join(sorted(s.unique())))
GN_IND_SHARE = (rows_all.groupby(["region", "industry"])["amount"].sum() / GN_TOTAL * 100).unstack("region")

gn = gn.rename(columns={"industry_group": "ksic_group"}).merge(day, on=["region", "day_idx"], how="left")
gn = gn.assign(data="강남·춘천", holdout="")
N_GN = {"칸": int(gn[["region", "ksic_group"]].drop_duplicates().shape[0]), "분석에 쓰는 칸": int(gn.loc[gn["cell_used"], ["region", "ksic_group"]].drop_duplicates().shape[0]),
        "날": D, "0원으로 채운 행": int(gn["is_filled"].sum()), "매출이 빈칸인 행": int(gn["amount"].isna().sum()),
        "분석에 쓰는 칸 안의 빈칸": int(gn.loc[gn["cell_used"], "amount"].isna().sum())}
GN_DROPPED = [f"{a} {CNAME[b]}" for a, b in gn.loc[~gn["cell_used"], ["region", "ksic_group"]].drop_duplicates().itertuples(index=False)]
print(f"강남·춘천 {len(gn):,}행 {N_GN} | 빈 날이 많은 칸: {GN_DROPPED or '없음'} ({time.time() - T0:.0f}초)")

# ==============================================================================================================
# 2. 경기 8개 시 (주 분석 기간: settings.md gyeonggi.period): 공통 업종에 든 업종을 더한다. 행이 없는 날은 0원 (analysis.gg_panel과 같은 방식)
# ==============================================================================================================
wd = analysis.gg_weather(cfg)
wm = wd[wd["date"].isin(gcal["date"])].copy()
hold = split[split["data"].eq("경기")].assign(date=lambda q: pd.to_datetime(q["date"]))[["date", "holdout"]]
gday = (wm[["region", "date", "tmax_day", "tmin_day", "rain_sum_day", "rain_max1h_day", "hum_mean_day", "temp_main"] + E + ["any_ev", "is_offday"]]
        .merge(gcal, on="date").merge(hold, on="date", how="left"))
gday["normal_day"] = ~gday["any_ev"].astype(bool) & ~gday["is_holiday"].astype(bool)
gday["is_weekend"] = gday["dow"] >= 5
assert len(gday) == len(CITIES) * len(gcal) and gday["holdout"].notna().all()

GG_TOTAL = src.groupby("city")["amount"].sum()                                      # 시의 분석 매출 전체 (공통 업종에 넣지 않은 업종도 포함)
GG_IND_SHARE = src.groupby("card_tpbuz_cd")["amount"].sum() / src["amount"].sum() * 100
GK = ["city", "ksic_group", "date"]


def to_common(d: pd.DataFrame) -> pd.DataFrame:
    """
    경기 행에 공통 업종의 소분류를 붙이고 공통 업종에 넣지 않은 업종의 행은 뺌
    입력: d 경기 카드 행 표(card_tpbuz_cd 경기 업종 코드가 있는 행)
    출력: 표 (d와 같은 행 단위, 공통 업종 행만) — ksic_group 열 추가
    알고리즘
    1. 업종 코드를 경기 대응표(gg_industry_ksic.csv)로 소분류에 맞춤
    2. 소분류가 없는 행(공통 업종에 넣지 않은 업종)을 뺌
    """
    d = d.assign(ksic_group=d["card_tpbuz_cd"].map(MK))
    return d[d["ksic_group"].notna()]


def gg_rows(name: str) -> pd.DataFrame:
    """
    경기 카드 전처리 표 하나를 주 분석 시·분석 업종·주 분석 기간의 공통 업종 행으로 읽음
    입력: name 경기 카드 전처리 결과 이름("gg_day_city_ind_sexage" 또는 "gg_day_city_ind_hour")
    출력: 표 (시 × 날 × 업종 × 성별·연령대, 또는 시 × 날 × 업종 × 시간대) — amount(원), ksic_group 열 추가
    알고리즘
    1. 주 분석 시(gyeonggi.cities.main)만 읽음
    2. 분석 제외 업종과 주 분석 기간 밖 날을 뺌
    3. amt를 amount로 바꾸고 to_common으로 공통 업종 행만 남김
    """
    d = analysis.gg_card(name, filters=[("city", "in", CITIES)])
    return to_common(d[~d["card_tpbuz_cd"].isin(EXCL) & d["date"].isin(gcal["date"])].rename(columns={"amt": "amount"}))


s = to_common(src).groupby(GK, as_index=False)[["amount", "cnt"]].sum()
assert np.isclose(s["amount"].sum(), src.loc[src["card_tpbuz_cd"].isin(MK.index), "amount"].sum())
full = s[["city", "ksic_group"]].drop_duplicates().merge(gcal[["date"]], how="cross")
gg = full.merge(s.assign(is_filled=False), on=GK, how="left")
gg["is_filled"] = gg["is_filled"].isna()
gg = gg.fillna({"amount": 0, "cnt": 0})

sa = gg_rows("gg_day_city_ind_sexage")
age_label = {code: g for g, codes_ in G["codes"]["age_groups"].items() for code in codes_} | {code: TEEN for code in G["codes"]["age_excluded"]}
sa["age_group"], sa["sex_kr"] = sa["age"].map(age_label), sa["sex"].map(G["codes"]["sex"])
gg = gg.merge(wide(sa, GK, "age_group", AGE), on=GK, how="left").merge(wide(sa, GK, "sex_kr", SEX), on=GK, how="left")
TEEN_SHARE = float(sa.loc[sa["age_group"].eq(TEEN), "amount"].sum() / sa["amount"].sum())
del sa
gg = gg.merge(wide(gg_rows("gg_day_city_ind_hour"), GK, "hour", HOUR), on=GK, how="left")
mine = list(AGE.values()) + list(SEX.values()) + list(HOUR.values())
gg[mine] = gg[mine].fillna(0)
check_split(gg, "경기")

# 분석에 쓰는 칸: 노트북에는 경기를 공통 업종 단위로 보는 분석이 없어, 같은 기준(매출 0인 날 비중이 CUT 이하)을 여기서 적용한다
zs = gg.groupby(["city", "ksic_group"])["amount"].apply(lambda a: float((a <= 0).mean())).rename("zero_share").reset_index()
gg = gg.merge(zs, on=["city", "ksic_group"])
gg["cell_used"] = gg["zero_share"] <= CUT
gg = gg.merge(gday.rename(columns={"region": "city"}), on=["city", "date"]).rename(columns={"city": "region"})
gg = gg.assign(data="경기")
N_GG = {"칸": int(len(zs)), "분석에 쓰는 칸": int((zs["zero_share"] <= CUT).sum()), "날": len(gcal), "0원으로 채운 행": int(gg["is_filled"].sum())}
GG_DROPPED = [f"{r_.city} {CNAME[r_.ksic_group]}(매출 0인 날 {r_.zero_share:.0%})" for r_ in zs[zs["zero_share"] > CUT].itertuples()]
print(f"경기 {len(gg):,}행 {N_GG} | 빈 날이 많은 칸: {GG_DROPPED or '없음'} ({time.time() - T0:.0f}초)")

# ==============================================================================================================
# 3. 한 표로 합쳐 저장
# ==============================================================================================================
t = pd.concat([d[[c for c in COLS if c in d]] for d in (gn.assign(industry=gn["ksic_group"].map(CNAME)), gg.assign(industry=gg["ksic_group"].map(CNAME)))],
              ignore_index=True)[COLS]                       # 한쪽에만 있는 열(시간대, 겹)은 다른 쪽에서 빈칸이 된다
t["_o"] = t["ksic_group"].map({k: i for i, k in enumerate(COMMON)})                 # 업종은 팀이 정한 순서로
t = t.sort_values(["data", "region", "_o", "date"], kind="stable").drop(columns="_o").reset_index(drop=True)
t["date"] = t["date"].dt.strftime("%Y-%m-%d")
for c in ["amount", "cnt"] + SPLIT + ["cv_fold"]:
    t[c] = t[c].round().astype("Int64")                    # 원·건 단위 정수. 빈칸은 빈칸으로 남는다
for c in ["is_filled", "is_weekend", "is_holiday", "is_offday", "is_chuseok_break", "is_month_end", "any_ev", "normal_day", "cell_used"] + E:
    t[c] = t[c].astype("int8")                             # 참/거짓은 1/0
for c in ("year", "month", "day_idx", "week", "dow", "chuseok_day"):
    t[c] = t[c].astype("int32")
RAWWX = ["tmax_day", "tmin_day", "rain_sum_day", "rain_max1h_day", "hum_mean_day"]          # 관측값이 없는 날은 빈칸일 수 있다
assert not t.duplicated(["region", "industry", "date"]).any() and t[[c for c in DAYCOLS + WXCOLS if c not in RAWWX]].notna().all().all()
assert t["industry"].notna().all() and set(t["ksic_group"]) == set(COMMON)
t.to_csv(OUT / f"{NAME}.csv", index=False, encoding="utf-8-sig")
t.to_parquet(OUT / f"{NAME}.parquet", index=False)
MB = {x: (OUT / f"{NAME}.{x}").stat().st_size / 1e6 for x in ("csv", "parquet")}
print(f"{NAME}: {len(t):,}행 × {t.shape[1]}열, csv {MB['csv']:.0f}MB, parquet {MB['parquet']:.0f}MB ({time.time() - T0:.0f}초)")
dd = t.drop_duplicates(["region", "date"])
WXNA = [f"{r_} {c} {n}일" for (r_, c), n in dd.set_index("region")[RAWWX].isna().groupby(level=0).sum().stack().items() if n]
assert not dd.loc[dd["hum_mean_day"].isna(), "humid"].any()
EVN = dd.groupby("region")[["heat", "rain"]].sum()
print("지역별 날 수 | 폭염일 | 강수일:", {k: (int(dd["region"].eq(k).sum()), int(v["heat"]), int(v["rain"])) for k, v in EVN.iterrows()})
REGIONS = list(dict.fromkeys(t["region"]))
NREG = t.groupby("ksic_group")["region"].nunique()                                  # 공통 업종마다 그 업종이 있는 지역 수
TOTAL = pd.concat([GN_TOTAL, GG_TOTAL])
COVER = (t.groupby("region")["amount"].sum().astype(float) / TOTAL * 100).reindex(REGIONS)  # 지역의 분석 매출 가운데 이 표에 든 비중
print("분석 매출 가운데 표에 든 비중(%):", COVER.round(1).to_dict())

# 업종 대응표: 두 자료의 원래 업종이 어느 공통 업종에 들어갔는지
a = GN_MAP.rename("ksic_group").rename_axis("orig_industry").reset_index()
a = a.assign(data="강남·춘천", orig_code="", share_gangnam=a["orig_industry"].map(GN_IND_SHARE["강남"]).round(2), share_chuncheon=a["orig_industry"].map(GN_IND_SHARE["춘천"]).round(2), confidence="")
a["in_table"] = (a["ksic_group"].isin(COMMON) & ~a["orig_industry"].isin(GX["industry"])).astype(int)
GX_REASON = GX.set_index("industry").apply(lambda r: ("[추론] " if str(r["reason_inferred"]) == "1" else "") + r["reason"], axis=1)   # 추론한 이유에만 [추론]
a["reason"] = np.select([a["in_table"].eq(1), a["orig_industry"].isin(GX["industry"])],
                        ["소분류는 settings.md card.industry_map", "팀 결정으로 공통 업종에 넣지 않음. " + a["orig_industry"].map(GX_REASON).fillna("")],
                        default="경기에서 이 소분류에 넣은 업종이 없음(짝이 되는 경기 업종이 없거나 공통 업종에 넣지 않음)")
b = mp.rename(columns={"industry_name": "orig_industry", "card_tpbuz_cd": "orig_code"}).assign(data="경기")
b["share_gyeonggi"] = b["orig_code"].map(GG_IND_SHARE).round(2)
b["in_table"] = b["ksic_group"].ne("-").astype(int)
b["reason"] = np.where(b["in_table"].eq(0), "팀 결정으로 공통 업종에 넣지 않음. " + b["reason"], b["reason"])
b["ksic_group"] = b["ksic_group"].replace("-", "")
mt = pd.concat([a, b], ignore_index=True)
mt["industry"] = mt["ksic_group"].where(mt["in_table"].eq(1)).map(CNAME).fillna("")
mt["_o"] = mt["ksic_group"].map({k: i for i, k in enumerate(COMMON)}).fillna(99)
mt = mt.sort_values(["in_table", "_o", "data", "orig_industry"], ascending=[False, True, True, True])
mt = mt[["data", "orig_industry", "orig_code", "in_table", "industry", "ksic_group", "share_gangnam", "share_chuncheon", "share_gyeonggi", "confidence", "reason"]]
mt.to_csv(OUT / "업종_대응표.csv", index=False, encoding="utf-8-sig")
MASTER = HERE / "업종_대응표.csv"                                                    # 팀 마스터 업종 대응표 (git에 올림)
if MASTER.exists():
    master = pd.read_csv(MASTER, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    made = pd.read_csv(OUT / "업종_대응표.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert made.equals(master), f"만든 업종 대응표가 팀 마스터({MASTER.name})와 다르다. 정의 파일 세 개나 원자료를 확인한다"
    print("업종_대응표.csv = 팀 마스터 (code/team_tables/업종_대응표.csv)")
else:
    print("팀 마스터 업종 대응표가 없어 대조하지 않음 (code/team_tables/업종_대응표.csv)")
N_IN = {d_: int(mt.loc[mt["data"].eq(d_), "in_table"].sum()) for d_ in ("강남·춘천", "경기")}
print(f"업종_대응표.csv: {len(mt)}행 (표에 든 업종: {N_IN})")

# ==============================================================================================================
# 4. 열 설명서
# ==============================================================================================================
ev = common.get(cfg, "weather.episode.events")
rule = lambda k: f"{ev[k]['op']} {ev[k]['value']}"
tl = lambda x: str(x).replace("~", "\\~")                    # 마크다운에서 물결표 한 쌍이 취소선이 되지 않게
hk = list(G["codes"]["hour"])
hours_ex = ", ".join(f"`{HOUR[k]}` = {tl(G['codes']['hour'][k])}" for k in (hk[0], hk[1], hk[-1]))
hour_len = ", ".join(f"{h}시간짜리 {n}개" for h, n in pd.Series(G["codes"]["hour_length"]).value_counts().sort_index(ascending=False).items())
GG_LINE = int(t["data"].eq("경기").idxmax()) + 2            # csv에서 경기 행이 시작하는 줄 (첫 줄은 열 이름)
gg_by = mp[inb].groupby("ksic_group")["industry_name"].agg(", ".join)
gsh = t[t["data"].eq("강남·춘천")].groupby(["region", "ksic_group"])["amount"].sum().unstack("region").astype(float) / GN_TOTAL * 100
ggsh = t[t["data"].eq("경기")].groupby("ksic_group")["amount"].sum().astype(float) / GG_TOTAL.sum() * 100
ind_rows = "\n".join(f"| {CNAME[k]} | {GN_BY_GROUP[k]} | {gg_by[k]} | {gsh.loc[k, '강남']:.1f} / {gsh.loc[k, '춘천']:.1f} / {ggsh[k]:.1f} | {k} {KSIC[k]} |" for k in COMMON)
gn_only = sorted(set(GN_GROUPS) - set(COMMON))
gn_only_txt = ", ".join(f"{KSIC[k]}({', '.join(sorted(GN_MAP[GN_MAP.eq(k)].index))})" for k in gn_only)
gx_txt = ", ".join(f"{CNAME[k]}에서 {', '.join(d['industry'])}" for k, d in GX.groupby("ksic_group", sort=False))
gg_out = mp[~inb]
gg_out_txt = ", ".join(gg_out["industry_name"])
weak_txt = ", ".join(f"{r_.industry_name}({CNAME[r_.ksic_group]}, 경기 매출의 {GG_IND_SHARE[r_.card_tpbuz_cd]:.1f}%)" for r_ in mp[inb & mp["confidence"].ne("높음")].itertuples())
missing = [f"{CNAME[k]}({n}개 지역에만 있음)" for k, n in NREG.items() if n < len(REGIONS)]
cover_txt = ", ".join(f"{k} {v:.1f}%" for k, v in COVER.items())
dropped_txt = ", ".join(GN_DROPPED + GG_DROPPED)
trimmed_txt = ", ".join(CNAME[k] for k in TRIMMED)
doc = f"""# 팀 공유용 분석 표: 열 설명

만든 것: `code/team_tables/make_team_tables.py` ({pd.Timestamp.now():%Y-%m-%d %H:%M}). 다시 만들려면 저장소 맨 위에서 `python code/team_tables/make_team_tables.py`.

파일은 `{NAME}` 하나입니다({len(t):,}행 × {t.shape[1]}열, csv {MB['csv']:.0f}MB). 같은 내용의 `.parquet`({MB['parquet']:.0f}MB)가 함께 있고 더 빨리 읽힙니다.

```python
import pandas as pd
t = pd.read_parquet("{NAME}.parquet")
# csv로 읽을 때는 KSIC 코드가 숫자로 바뀌지 않게 글자로 읽습니다
t = pd.read_csv("{NAME}.csv", encoding="utf-8-sig", dtype={{"ksic_group": str}}, low_memory=False)
```

- **한 행 = 지역 × 공통 업종 × 날**입니다. 지역은 강남, 춘천, 경기 8개 시({', '.join(CITIES)})이고, 업종은 모든 지역이 같은 {len(COMMON)}개를 씁니다.
- **공통 업종**은 팀이 정한 {len(COMMON)}개입니다. 두 자료는 업종 이름과 나누는 방식이 달라서, 비슷한 업종끼리 모으고 한쪽 자료에만 있는 업종은 뺐습니다(아래 표).
- 매출은 원래 업종의 값을 더한 것이고, 달력·날씨·이상기상 표시는 노트북 01\\~14와 같은 함수가 만든 값입니다.
- **카드 값이 들어 있어 저장소에 올리지 않습니다.**
- 참/거짓 열은 1/0으로 적었습니다.
- csv를 열면 맨 위는 강남 줄입니다. 경기 줄은 {GG_LINE:,}번째 줄부터입니다. 경기에만 있는 열(`amount_hour_`로 시작하는 열, `holdout`)은 강남·춘천 줄에서 비어 있습니다.
- 날씨 열은 오른쪽 끝 쪽에 있습니다(`tmax_day`부터 `normal_day`까지).

## 이 폴더의 파일

| 파일 | 내용 |
|---|---|
| `{NAME}.csv`, `{NAME}.parquet` | 표. 둘은 같은 내용입니다 |
| `업종_대응표.csv` | 두 자료의 원래 업종이 어느 공통 업종에 들어갔는지(업종마다 매출 비중, 넣거나 뺀 이유) |
| `열_설명.md` | 이 글 |

아래에 나오는 `code/team_tables/…`, `dataset/processed`, `settings.md`는 이 폴더가 아니라 프로젝트 저장소에 있습니다. 표를 쓰기만 할 때는 없어도 됩니다.

## 공통 업종 {len(COMMON)}개

| 공통 업종 | 강남·춘천에서 더한 카드 업종 | 경기에서 더한 업종 | 매출 비중(강남 / 춘천 / 경기 %) | 바탕이 되는 KSIC 소분류 |
|---|---|---|---|---|
{ind_rows}

매출 비중은 그 지역의 분석 매출 전체(이 표에 없는 업종 포함)에 대한 비중입니다. 경기는 8개 시를 합친 값입니다.

- 공통 업종은 한국표준산업분류(KSIC) 11차 소분류를 바탕으로 하되, 두 자료의 범위를 맞추려고 한쪽에만 있는 업종은 뺐습니다. 그래서 소분류 전체와 똑같지는 않습니다
  공통 업종 이름은 KSIC 11차 이름에 실제 범위를 적은 것입니다(예: "기타 상품 전문 소매업 중 의약품·의료용 기구·화장품"은 소분류 478 가운데 화장품과 약국만).
- 강남·춘천 업종의 소분류는 `settings.md`의 `card.industry_map`(노트북과 같음)을 따랐고, 경기 업종의 소분류는 업종 이름만 보고 정한 것이라 모두 [추론]입니다.
  정한 내용은 저장소의 `code/team_tables/` 아래 `common_industries.csv`, `gg_industry_ksic.csv`, `gn_industry_excluded.csv`에 있습니다.
- **같은 공통 업종이라도 두 자료의 범위가 똑같지는 않습니다.** 특히 다음 경기 업종은 어긋날 수 있습니다(이유는 `업종_대응표.csv`): {weak_txt}.
  "연료 소매업"은 강남·춘천이 LPG가스를 분석에서 빼서 주유소만 있는데, 경기는 연료 업종이 하나뿐이라 가스·가정용 연료가 섞여 있을 수 있습니다.
{('- 모든 지역에 있지 않은 공통 업종: ' + ', '.join(missing) + '.') if missing else '- 공통 업종 ' + str(len(COMMON)) + '개는 ' + str(len(REGIONS)) + '개 지역에 모두 있습니다.'}

## 이 표에 없는 업종

- 강남·춘천: 분석 업종 {rows_all['industry'].nunique()}개 가운데 {rows_all['industry'].nunique() - N_IN['강남·춘천']}개가 없습니다.
  - 경기에서 그 소분류에 넣은 업종이 없는 것: {gn_only_txt}.
  - 범위를 맞추려고 뺀 것: {gx_txt}. 경기에 짝이 되는 업종이 없거나, 경기에서 짝이 되는 업종을 뺐기 때문입니다.
- 경기: 분석 업종 {len(mp)}개 가운데 {len(gg_out)}개가 없습니다: {gg_out_txt}. 대부분 이름이 여러 분류에 걸쳐 있어 뺐고, 업종마다의 이유는 `업종_대응표.csv`에 있습니다.
- 그래서 이 표의 매출을 지역별로 다 더해도 그 지역의 분석 매출 전체가 되지 않습니다. 분석 매출 가운데 이 표에 든 비중: {cover_txt}.
- 두 자료 모두 처음부터 분석에서 뺀 업종(공공기관, 교육비, 공과금, 비대면 결제, 고액 거래 등)도 없습니다.

## 먼저 알아 둘 것

1. **두 자료는 매출의 크기를 바로 견줄 수 없습니다.** `data`가 "강남·춘천"인 행은 대회 제공 카드 데이터(신한카드 개인 결제, 2025-07-01\\~12-31),
   "경기"인 행은 경기도 시군 민간데이터 카드소비(개인·법인 구분 없음, {min(G['period']['main_years'])}\\~{max(G['period']['main_years'])}년의 7\\~12월)입니다. 집계 기준이 달라, 견줄 때는 금액이 아니라 변화율(평소 대비 몇 %)로 봅니다.
2. **한 줄에 매출이 한 번만 있습니다.** `amount`가 그날 그 지역 그 업종의 매출 전체이고, 연령대별·성별·시간대별 열은 그 매출을 세 가지 방법으로 다시 나눈 것입니다.
   그래서 연령대 열 {len(AGE)}개를 더해도, 성별 열 2개를 더해도, 시간대 열을 더해도 `amount`와 같습니다. 서로 다른 묶음의 열을 함께 더하면 같은 매출을 두 번 세게 됩니다.
3. **날씨와 달력 열은 지역과 날마다 한 값입니다.** 같은 지역·같은 날의 모든 업종 행에 같은 값이 들어 있습니다. 더하면 안 됩니다.
4. **`cell_used`가 0인 행은 빈 날이 많은 칸입니다.** 매출 0인 날이 {CUT:.0%}를 넘는 지역 × 업종을 노트북과 같은 기준으로 표시했습니다.
   강남·춘천은 {N_GN['칸']}개 칸 가운데 {N_GN['분석에 쓰는 칸']}개, 경기는 {N_GG['칸']}개 칸 가운데 {N_GG['분석에 쓰는 칸']}개가 1입니다{('(0인 칸: ' + dropped_txt + ')') if dropped_txt else ''}.
   강남·춘천은 노트북의 함수(`analysis.long_panel`)를 공통 업종에 넣은 업종만으로 돌려 판정했고, 경기는 노트북에 이 단위의 분석이 없어 같은 기준을 이 스크립트가 적용했습니다.
5. **노트북의 주 분석과 단위가 다릅니다.** 노트북은 지역 × 카드 업종(강남·춘천 {rows_all['industry'].nunique()}개 업종, 경기 {len(mp)}개 업종)으로 분석합니다. 이 표는 그보다 굵은 지역 × 공통 업종이라,
   이 표로 낸 모형 성능이나 효과 크기를 노트북의 숫자와 바로 견줄 수 없습니다.
   강남·춘천의 공통 업종 {len(COMMON) - len(TRIMMED)}개는 노트북이 소분류 단위로 볼 때의 값과 날마다 같고, 업종 일부를 뺀 {len(TRIMMED)}개({trimmed_txt})는 그만큼 작습니다.
6. **0원과 빈칸**: `is_filled`가 1이면 그날 결제 행이 없어 0원으로 채운 것입니다. 강남·춘천은 결제 5건 미만이라 가려진 날인지 실제로 결제가 없던 날인지 알 수 없습니다.
   강남·춘천에서 `amount`가 빈칸인 행({N_GN['매출이 빈칸인 행']:,}개)은 그 업종의 첫 결제일 전이거나 마지막 결제일 뒤입니다. 경기에는 빈칸이 없습니다.
7. 이상기상 정의(`settings.md`): 폭염일 = 일최고기온 {rule('heat')}℃, 강수일 = 일강수량 {rule('rain')}mm, 강한 비 = 1시간 강수량 {rule('rain_strong')}mm, 고습도일 = 일평균 상대습도 {rule('humid')}%, 한파일 = 일최저기온 {rule('cold')}℃.
   추석 3일에는 강수일·강한 비를 끕니다. 평상시 날(`normal_day`) = 이상기상도 공휴일도 아닌 날.
8. 모든 결과는 탐색적입니다. 같은 자료로 여러 조합을 살펴본 결과를 검증된 결론으로 쓰지 않습니다.

## 열

| 묶음 | 열 | 뜻 |
|---|---|---|
| 무엇 | date | 날짜 |
| | data | 자료: "강남·춘천" 또는 "경기" |
| | region | 지역: 강남, 춘천, {', '.join(CITIES)} |
| | industry | 공통 업종 이름({len(COMMON)}개, 위 표) |
| | ksic_group | 참고: 그 공통 업종의 바탕이 되는 KSIC 11차 소분류 코드. 공통 업종마다 하나씩이라 업종 코드로 써도 됩니다 |
| 매출 | amount, cnt | 결제 금액(원), 결제 건수. 그 공통 업종에 든 원래 업종을 모두 더한 값 |
| | is_filled | 1이면 결제 행이 없어 0원으로 채운 날 |
| 나눠 본 매출(원) | {', '.join(AGE.values())} | 연령대별 금액: 10대, 20대, 30대, 40대, 50대, 60대 이상. 경기의 10대 열에는 0\\~9세가 들어 있습니다(둘을 합쳐 경기 매출의 {TEEN_SHARE:.1%}). 노트북의 연령대 분석은 10대를 뺍니다 |
| | {', '.join(SEX.values())} | 성별 금액: 여성, 남성 |
| | {', '.join(SLOT.values())} | 강남·춘천만: 6시간 구간별 금액(0\\~5시, 6\\~11시, 12\\~17시, 18\\~23시). 경기는 빈칸 |
| | {', '.join(HOUR.values())} | 경기만: 시간대별 금액. 이름 끝의 숫자가 시각입니다({hours_ex}). 구간 길이가 다릅니다({hour_len}). 강남·춘천은 빈칸 |
| 달력 | year, month, dow | 연도, 월, 요일(0 = 월요일 … 6 = 일요일) |
| | day_idx, week | 날 번호(0부터), 주 번호(월요일 시작). 자료마다 따로 셉니다(강남·춘천 0\\~{len(cal) - 1}, 경기 0\\~{len(gcal) - 1}) |
| | is_weekend, is_holiday, is_offday | 주말, 공휴일, 쉬는 날(주말 또는 공휴일) |
| | is_chuseok_break, chuseok_day, is_month_end | 추석 연휴, 추석 당일 전후 번호(1\\~3, 아니면 0), 월말({common.get(cfg, 'calendar.month_end_from_day')}일부터) |
| 날씨 | tmax_day, tmin_day | 일최고·일최저기온(℃) |
| | rain_sum_day, rain_max1h_day | 일강수량(mm), 1시간 최대 강수량(mm) |
| | hum_mean_day | 일평균 상대습도(%) |
| | temp_main | 모형의 기온 곡선에 넣는 기온(일최고기온) |
| | {', '.join(E)} | 폭염일, 강수일, 강한 비, 고습도일, 한파일 |
| | any_ev, normal_day | 이상기상이 하나라도 있는 날, 평상시 날 |
| 분석 표시 | cell_used | 1이면 분석에 쓰는 칸, 0이면 빈 날이 많은 칸(위 4번) |
| | cv_fold | 강남·춘천만: 교차검증 겹(1\\~{int(day['cv_fold'].max())}). k번째 겹에서는 cv_fold가 k인 날이 시험, 나머지가 학습. 경기는 빈칸 |
| | holdout | 경기만: 학습({tl(min(G['period']['holdout']['train_years']))}\\~{max(G['period']['holdout']['train_years'])}년) 또는 시험({', '.join(map(str, G['period']['holdout']['test_years']))}년). 시험 해는 모형을 고르는 데 쓰지 않고 마지막에 한 번만 예측합니다. 강남·춘천은 빈칸 |

날씨는 지역마다 그 지역의 관측소 값입니다. 포천의 습도는 동두천 종관기상관측(ASOS) 값이라 고습도일이 많이 잡힙니다(02 노트북 9절).
관측값이 없어 빈칸인 날: {", ".join(WXNA) or "없음"}. 습도가 빈 날의 고습도일 표시는 0입니다(노트북과 같음).

## 자주 쓰는 모양

```python
use = t[t["cell_used"] == 1]                               # 빈 날이 많은 칸을 뺀 것
food = use[use["ksic_group"] == "561"]                    # 음식점업만: 모든 지역이 같은 업종
gn = use[use["data"] == "강남·춘천"]                       # 강남·춘천만 (경기는 "경기")
day = use.groupby(["region", "date"], as_index=False)["amount"].sum()   # 지역 × 날 매출 (날씨 열은 더하지 말고 first로)
AGE = [c for c in t.columns if c.startswith("amount_age")]
age = use.melt(id_vars=["date", "region", "industry"], value_vars=AGE, var_name="age", value_name="amt")   # 연령대를 행으로 바꾸기
```

## 이 표에 없는 것

- 원래 업종 단위의 값(한식, 커피전문점처럼 공통 업종 안의 세부 업종). 필요하면 `dataset/processed`의 전처리 표(card1, gg_day_city_ind)에서 만듭니다.
- 연령대와 시간대를 한꺼번에 나눈 값("30대의 저녁 매출" 같은 것). 성별 × 연령대도 없습니다.
- 연령대별 칸을 분석에 쓰는지 표시(`cell_used`는 지역 × 공통 업종 칸 기준입니다).
- 경기의 행정동 단위 매출, 유동인구, 기상특보, 강남·춘천의 고객 거주지별 자료(카드 데이터2).
- 경기의 1\\~6월과 주 분석 8개 시가 아닌 시(용인은 기상 관측소 결측이 많아 뺐습니다).
"""
(OUT / "열_설명.md").write_text(doc, encoding="utf-8")
print("열_설명.md 씀 |", common.rel(OUT), f"| 모두 {time.time() - T0:.0f}초")
