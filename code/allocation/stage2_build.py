"""경기 검증용 표 만들기: 배분 검증에 쓰는 표를 정해 둔 규칙(settings.md allocation.gyeonggi_validation의 결정 D1~D4)으로 만든다.

    conda activate 26bigcontest
    python code/allocation/stage2_build.py      (flow16.py, card_dong.py 다음에. 약 1분)

결과 (dataset/results/allocation/경기_검증용_표/, git에 올리지 않는다):
  alloc_sales.parquet           시 × 행정동 × 공통 업종 × 날의 카드 매출 (실제값. 검증에서 맞히려는 값)
  alloc_city_age_sales.parquet  시 × 공통 업종 × 연령대 × 날의 카드 매출 (연령별로 나누는 방식의 입력)
  alloc_stores.parquet          시 × 행정동 × 공통 업종의 점포 수 (상가정보 2025년 6월)
  alloc_flow_dong_day.parquet   시 × 행정동 × 날의 유동인구 (24시각 평균. 내·외국인 합, 내국인만, 연령대별)
  alloc_days.parquet            시 × 날: 검증에 쓰는 날과 달력·날씨 표시
  데이터_사전.md
"""
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import exp_common as X
from exp_common import common

import analysis  # noqa: E402

T0 = time.time()
cfg, exp = common.load(), X.load_exp()
G = common.get(cfg, "gyeonggi")
S1, S2 = X.out_dir("경기_행정동_요약"), X.out_dir("경기_검증용_표")
ALLOC, A = exp["allocation"]["cities"], exp["allocation"]
XW, START = A["dong_crosswalk"], A["city_start_month"]
TEAM = X.HERE.parent / "team_tables"
mp = pd.read_csv(TEAM / "gg_industry_ksic.csv", dtype=str)
cn = pd.read_csv(TEAM / "common_industries.csv", dtype=str)
COMMON = list(cn.sort_values("order", key=lambda s: s.astype(int))["ksic_group"])
MK = mp[mp["ksic_group"].ne("-")].set_index("card_tpbuz_cd")["ksic_group"]              # 경기 업종 코드 → 공통 업종(바탕 소분류)
assert set(MK) == set(COMMON)
gcal = analysis.gg_calendar(cfg)
NEED = pd.DatetimeIndex(gcal["date"])
INFO = {}


def used(d: pd.DataFrame) -> pd.Series:
    """
    표의 행이 검증에 쓰는 행인지 냄
    입력: d 표 (행마다 city 시 이름, date 날짜)
    출력: bool Series (d와 같은 행)
    알고리즘
    1. 날짜가 주 분석 기간의 날(NEED)에 드는지 봄
    2. 그 날의 달('YYYYMM')이 그 시의 시작 달(D1, city_start_month) 이후인지 봄 (시작 달이 없는 시는 통과)
    3. 둘 다 맞으면 True
    """
    return d["date"].isin(NEED) & (d["date"].dt.strftime("%Y%m") >= d["city"].map(START).fillna("000000"))


# ---------------------------------------------------------------------------------------------- 날 (시 × 날)
wx = analysis.gg_weather(cfg)[["region", "date", "heat", "rain", "any_ev"]].rename(columns={"region": "city"})
days = pd.DataFrame({"city": np.repeat(ALLOC, len(gcal))}).assign(date=np.tile(gcal["date"].to_numpy(), len(ALLOC)))
days = days.merge(gcal[["date", "year", "month", "dow", "week", "is_holiday"]], on="date").merge(wx, on=["city", "date"], how="left")
days = days[used(days)].reset_index(drop=True)
days["has_weather"] = days["heat"].notna()                                            # 용인은 날씨가 없다
days["offday"] = (days["dow"] >= 5) | days["is_holiday"]
days["normal"] = (days["has_weather"] & ~days["any_ev"].fillna(False).astype(bool) & ~days["is_holiday"])
for c in ("heat", "rain"):
    days[c] = days[c].fillna(False).astype(bool)
days = days.drop(columns="any_ev")
days.to_parquet(S2 / "alloc_days.parquet", index=False)
INFO["days"] = days.groupby("city").agg(days=("date", "size"), first=("date", "min"), heat=("heat", "sum"), rain=("rain", "sum"), normal=("normal", "sum"))
print("날:", len(days), "시·날 |", INFO["days"]["days"].to_dict())

# ---------------------------------------------------------------------------------------------- 카드 매출 (실제값)
k = pq.read_table(S1 / "card_dong_ind_day.parquet").to_pandas()
k["date"] = pd.to_datetime(k["date"])
tot_all = k[used(k)].groupby("city")["amt"].sum()
k["g"] = k["card_tpbuz_cd"].map(MK)
k = k[k["g"].notna() & used(k)]
sales = k.groupby(["city", "admi_cty_no", "g", "date"], as_index=False)["amt"].sum().rename(columns={"admi_cty_no": "dong"})
sales.to_parquet(S2 / "alloc_sales.parquet", index=False)
INFO["sales_share"] = (sales.groupby("city")["amt"].sum() / tot_all)                  # 그 시의 전체 카드 매출(83개 업종) 가운데 공통 업종의 몫
print(f"카드 매출: {len(sales):,}행 | 시 전체 매출 가운데 공통 업종의 몫 {INFO['sales_share'].round(3).to_dict()} ({time.time() - T0:.0f}초)")
del k

# ---------------------------------------------------------------------------------------------- 시 × 업종 × 연령대 × 날
sa = analysis.gg_card("gg_day_city_ind_sexage", filters=[("city", "in", ALLOC)])
sa["g"] = sa["card_tpbuz_cd"].map(MK)
sa = sa[sa["g"].notna() & used(sa)]
age_of = {code: g for g, codes in G["codes"]["age_groups"].items() for code in codes} | {code: "10대" for code in G["codes"]["age_excluded"]}
sa["age_group"] = sa["age"].map(age_of)
assert sa["age_group"].notna().all()
age = sa.groupby(["city", "g", "age_group", "date"], as_index=False)["amt"].sum()
age.to_parquet(S2 / "alloc_city_age_sales.parquet", index=False)
a_ = age.groupby(["city", "g", "date"])["amt"].sum()
b_ = sales.groupby(["city", "g", "date"])["amt"].sum()
assert a_.index.equals(b_.index) and (a_ == b_).all(), "연령대를 더한 시 매출이 행정동을 더한 시 매출과 다르다"
print(f"연령대별 시 매출: {len(age):,}행. 연령대를 더하면 행정동을 더한 값과 같음 ({time.time() - T0:.0f}초)")
del sa

# ---------------------------------------------------------------------------------------------- 점포 수
st = pd.read_parquet(common.paths()["processed_dir"] / "gg_stores14.parquet", columns=["region", "snapshot", "행정동코드", "ksic11", "ksic_group"])
st = st[st["snapshot"].eq(exp["store_snapshot"]) & st["region"].isin(ALLOC) & st["ksic_group"].isin(COMMON)]
narrow = exp["store_ksic11"]
keep = np.ones(len(st), bool)
for g_, codes in narrow.items():
    keep &= ~(st["ksic_group"].eq(g_).to_numpy() & ~st["ksic11"].isin(codes).to_numpy())
INFO["stores_narrow"] = pd.DataFrame({"소분류 전체": st[st["ksic_group"].isin(narrow)].groupby("ksic_group").size(),
                                      "좁힌 뒤": st[keep & st["ksic_group"].isin(narrow).to_numpy()].groupby("ksic_group").size()})
stores = st[keep].groupby(["region", "행정동코드", "ksic_group"]).size().rename("stores").reset_index().rename(columns={"region": "city", "행정동코드": "dong", "ksic_group": "g"})
stores.to_parquet(S2 / "alloc_stores.parquet", index=False)
sd, cd = stores.groupby("city")["dong"].agg(set), sales.groupby("city")["dong"].agg(set)
assert all(sd[c] <= cd[c] for c in ALLOC), "카드에 없는 행정동에 점포가 있다"
print(f"점포: {int(stores['stores'].sum()):,}개, 행정동 × 업종 {len(stores):,}칸 | 세세분류로 좁힌 업종:"); print(INFO["stores_narrow"].to_string())

# ---------------------------------------------------------------------------------------------- 유동인구 (행정동 × 날)
pf = pq.ParquetFile(S1 / "flow16_main_long.parquet")
CNT = [n for n in pf.schema_arrow.names if n.endswith("_CNT")]
AGE = {grp: [f"{s}_{a}_CNT" for s in ("M", "F") for a in ages] for grp, ages in exp["flow"]["age_map"].items()}
assert sorted(c for v in AGE.values() for c in v) == sorted(CNT)
parts = []
for i in range(pf.num_row_groups):
    t = pf.read_row_group(i).to_pandas()
    t["pop"] = t[CNT].sum(axis=1)
    for grp, cols in AGE.items():
        t[f"pop_{grp}"] = t[cols].sum(axis=1)
    t["pop_n"] = t["pop"].where(t["forn"].eq("N"), 0.0)
    parts.append(t.groupby(["city", "admi_cd", "date"], as_index=False)[["pop", "pop_n"] + [f"pop_{g_}" for g_ in AGE]].sum())
    del t
fl = pd.concat(parts)
fl["dong"] = fl["admi_cd"].replace(XW)                                               # D1: 이름만 바뀐 동은 카드의 코드로
fl = fl.groupby(["city", "dong", "date"], as_index=False)[["pop", "pop_n"] + [f"pop_{g_}" for g_ in AGE]].sum()
fl["date"] = pd.to_datetime(fl["date"])
fl = fl[used(fl)]
num = ["pop", "pop_n"] + [f"pop_{g_}" for g_ in AGE]
fl[num] = fl[num] / 24                                                                # 하루 24시각의 평균 (팀 결정: 묶을 때는 평균)
fl.to_parquet(S2 / "alloc_flow_dong_day.parquet", index=False)
fd = fl.groupby(["city", "date"])["dong"].agg(frozenset)
sdn = sales.groupby("city")["dong"].agg(frozenset)
bad = [(c, str(d.date())) for (c, d), v in fd.items() if v != sdn[c]]
assert not bad, f"유동인구의 행정동이 카드와 다른 시·날이 있다: {bad[:5]}"
assert set(map(tuple, fl[["city", "date"]].drop_duplicates().to_numpy())) == set(map(tuple, days[["city", "date"]].to_numpy())), "유동인구가 없는 시·날이 있다"
print(f"유동인구: {len(fl):,}행. 쓰는 모든 시·날에서 행정동이 카드와 같음 ({time.time() - T0:.0f}초)")

# ---------------------------------------------------------------------------------------------- 데이터 사전
tl = lambda x: str(x).replace("~", "\\~")
doc = f"""# 데이터 사전: 배분 검증에 쓰는 표 (Stage 2)

만든 것: `code/allocation/stage2_build.py` ({pd.Timestamp.now():%Y-%m-%d %H:%M}). 규칙은 `settings.md`의 `allocation.gyeonggi_validation`.
카드 값이 들어 있어 git에 올리지 않습니다.

- 시: {', '.join(ALLOC)} (배분 검증 9개 시)
- 날: 주 분석 기간({NEED.min():%Y-%m-%d}\\~{NEED.max():%Y-%m-%d}의 7\\~12월). 시흥·화성은 {tl(min(START.values()))}부터(D1). 모두 {len(days):,} 시·날
- 행정동: 카드 자료의 코드(8자리). 유동인구의 옛 코드 {len(XW)}개는 카드의 코드로 이었습니다(D1)
- 업종: 공통 업종 {len(COMMON)}개. 열 `g`는 바탕이 되는 KSIC 소분류 코드이고 이름은 `code/team_tables/common_industries.csv`

| 파일 | 한 행 | 열 | 행 수 |
|---|---|---|---|
| `alloc_sales.parquet` | 시 × 행정동 × 공통 업종 × 날 (매출이 있는 것만) | city, dong, g, date, amt(원) | {len(sales):,} |
| `alloc_city_age_sales.parquet` | 시 × 공통 업종 × 연령대 × 날 | city, g, age_group, date, amt(원). 연령대를 더하면 `alloc_sales`를 행정동으로 더한 값과 같음 | {len(age):,} |
| `alloc_stores.parquet` | 시 × 행정동 × 공통 업종 | city, dong, g, stores(점포 수). 상가정보 {exp['store_snapshot']} 자료, 다섯 업종은 세세분류로 좁힘(D4) | {len(stores):,} |
| `alloc_flow_dong_day.parquet` | 시 × 행정동 × 날 | city, dong, date, pop(내·외국인 합), pop_n(내국인만), pop_10대 … pop_60대 이상(연령대별, 내·외국인 합). 값은 하루 24시각의 평균 | {len(fl):,} |
| `alloc_days.parquet` | 시 × 날 | city, date, year, month, dow(0 = 월요일), week, is_holiday, offday, heat, rain, normal, has_weather(용인은 0) | {len(days):,} |

- 유동인구의 값은 무엇을 센 것인지 정의가 없어 절대 인원으로 쓰지 않습니다. 같은 시 안에서 동끼리의 비율로만 씁니다.
- 폭염일·강수일·평상시 날은 `analysis.gg_weather`의 표시(노트북과 같음)입니다. 용인은 날씨가 없어 세 표시가 모두 0입니다.
"""
(S2 / "데이터_사전.md").write_text(doc, encoding="utf-8")
print("데이터_사전.md 씀 |", common.rel(S2), f"| 모두 {time.time() - T0:.0f}초")
