"""Stage 1 (조인 전 확인): 유동인구·카드·상가정보를 붙이기 전에 봐야 할 것을 표로 만든다. 모형은 돌리지 않는다.

    conda activate 26bigcontest
    python experiments/model_compare/flow16.py        # 먼저 (약 3분)
    python experiments/model_compare/card_dong.py     # 먼저 (약 3분)
    python experiments/model_compare/stage1_checks.py

표는 dataset/results/experiments/model_compare/stage1/tables/ 에 csv로 쓴다 (카드 값에서 나온 표라 git에 올리지 않는다).
  c1 커버리지, c2 카드의 행정동이 가게 위치인지(상가정보와 대조), c3 유동인구 시간대 모양, c4 연령 구간, c5 행정동코드 대조,
  c6 "평소 유동인구" 정의 후보, c8 분할마다 이상기상일 수
"""
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import exp_common as X
from exp_common import common

import analysis  # noqa: E402

T0 = time.time()
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 40)
cfg, exp = common.load(), X.load_exp()
G = common.get(cfg, "gyeonggi")
S1, TB = X.out_dir("stage1"), X.out_dir("stage1", "tables")
ALLOC, MAIN8 = exp["allocation"]["cities"], G["cities"]["main"]
gcal = analysis.gg_calendar(cfg)                              # 주 분석 기간의 날 (736일)
NEED = pd.DatetimeIndex(gcal["date"])
MONTHS = sorted(X.main_months(cfg))
TEAM = X.HERE.parent / "team_tables"                          # 공통 업종 정의 (팀 결정)
PROC = common.paths()["processed_dir"]


def save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df.to_csv(TB / f"{name}.csv", index=False, encoding="utf-8-sig")
    return df


def head(title: str):
    print(f"\n{'=' * 100}\n{title}  ({time.time() - T0:.0f}초)\n{'=' * 100}")


# ==============================================================================================================
head("C1. 커버리지: 유동인구(16번)가 배분 검증 9개 시의 주 분석 기간을 날짜 단위로 덮는가")
# ==============================================================================================================
cov = pd.read_parquet(S1 / "flow16_city_day.parquet")
cov["date"] = pd.to_datetime(cov["date"])
c = cov[cov["city"].isin(ALLOC) & cov["date"].isin(NEED)].copy()
c["year"] = c["date"].dt.year
c["grid_share"] = c["rows"] / (c["dongs"] * 24 * 2)           # 행정동 × 24시각 × 내·외국인 칸 가운데 행이 있는 비율
t = c.groupby(["city", "year"]).agg(days=("date", "nunique"), dongs_min=("dongs", "min"), dongs_max=("dongs", "max"), hours_min=("hours", "min"),
                                    forns_min=("forns", "min"), grid_share_min=("grid_share", "min"), files_max=("files", "max")).reset_index()
t["days_needed"] = t["year"].map(gcal.groupby("year").size())
c1 = save(t[["city", "year", "days", "days_needed", "dongs_min", "dongs_max", "hours_min", "forns_min", "grid_share_min", "files_max"]], "c1_flow_coverage_city_year")
print(c1.to_string(index=False))
miss = [(city, d.strftime("%Y-%m-%d")) for city in ALLOC for d in NEED.difference(c.loc[c["city"].eq(city), "date"])]
print("빠진 날:", miss or "없음")
odd = c[(c["hours"] < 24) | (c["forns"] < 2)]
print("24시각이 다 없거나 내·외국인 가운데 하나가 없는 날:", len(odd), "" if odd.empty else odd[["city", "date", "hours", "forns"]].head(10).to_dict("records"))
allm = cov[cov["city"].isin(ALLOC)].assign(ym=lambda q: q["date"].dt.strftime("%Y%m")).groupby(["city", "ym"])["date"].nunique().unstack("city")
full = pd.Series({ym: pd.Period(ym[:4] + "-" + ym[4:]).days_in_month for ym in allm.index})
print("전체 51개월에서 날 수가 그 달의 날 수와 다른 (시, 달):", [(cty, ym, int(allm.loc[ym, cty]) if pd.notna(allm.loc[ym, cty]) else 0, int(full[ym]))
                                               for cty in ALLOC for ym in allm.index if not (allm.loc[ym, cty] == full[ym])] or "없음")
fc = pd.read_csv(S1 / "flow16_file_checks.csv", encoding="utf-8-sig")
print(f"파일 점검: csv {len(fc)}개, {fc['rows'].sum():,}행 | 같은 조합이 두 번 나오는 행 {fc['dup_keys'].sum()} | 빈 값 {fc['null_counts'].sum()}"
      f" (파일: {fc.loc[fc['null_counts'] > 0, 'csv'].tolist()}) | 음수 {fc['negative'].sum()}")
print("형식별 파일 수:", {k: fc[k].value_counts().to_dict() for k in ("encoding", "forn_style", "time_digits", "cty_style", "header_spaces", "header_quotes", "header_w", "date_len")})
cd = pq.read_table(S1 / "card_dong_ind_day.parquet", columns=["city", "date"]).to_pandas().drop_duplicates()
cd["date"] = pd.to_datetime(cd["date"])
print("카드: 시마다 주 분석 기간에 매출이 있는 날 수 (필요 736):", cd[cd["date"].isin(NEED)].groupby("city")["date"].nunique().to_dict())

# ==============================================================================================================
head("C5. 행정동코드: 카드 ↔ 유동인구 ↔ 상가정보")
# ==============================================================================================================
cm = pd.read_parquet(S1 / "card_dong_ind_month.parquet")
fm = pd.read_parquet(S1 / "flow16_dong_month.parquet").rename(columns={"ADMI_CD": "dong", "ym": "month"})
st = pd.read_parquet(PROC / "gg_stores14.parquet", columns=["region", "snapshot", "행정동코드", "행정동명", "ksic11", "ksic_group", "is_target"])
cmd = cm.groupby(["city", "month", "admi_cty_no"], as_index=False)["amt"].sum().rename(columns={"admi_cty_no": "dong"})
rows, unmatched = [], []
names = pd.concat([fm[["dong", "ADMI_NM"]].rename(columns={"ADMI_NM": "name"}), st[["행정동코드", "행정동명"]].rename(columns={"행정동코드": "dong", "행정동명": "name"})]).drop_duplicates("dong").set_index("dong")["name"]
for city in ALLOC:
    for m in MONTHS:
        a = cmd[cmd["city"].eq(city) & cmd["month"].eq(m)].set_index("dong")["amt"]
        b = fm[fm["city"].eq(city) & fm["month"].eq(m)].set_index("dong")["total"]
        both = a.index.intersection(b.index)
        rows.append({"city": city, "month": m, "card_dongs": len(a), "flow_dongs": len(b), "both": len(both),
                     "card_amt_share_matched": a[both].sum() / a.sum(), "flow_share_matched": b[both].sum() / b.sum()})
        unmatched += [{"city": city, "month": m, "dong": d, "name": names.get(d, ""), "only_in": "카드", "share": a[d] / a.sum()} for d in a.index.difference(b.index)]
        unmatched += [{"city": city, "month": m, "dong": d, "name": names.get(d, ""), "only_in": "유동인구", "share": b[d] / b.sum()} for d in b.index.difference(a.index)]
c5 = save(pd.DataFrame(rows), "c5_dong_match_city_month")
print(c5.groupby("city").agg(months=("month", "size"), card_dongs=("card_dongs", lambda s: f"{s.min()}~{s.max()}"), flow_dongs=("flow_dongs", lambda s: f"{s.min()}~{s.max()}"),
                             both_min=("both", "min"), card_amt_matched_min=("card_amt_share_matched", "min"), flow_matched_min=("flow_share_matched", "min")).round(4).to_string())
um = pd.DataFrame(unmatched)
if len(um):
    u2 = save(um.groupby(["city", "dong", "name", "only_in"]).agg(months=("month", "size"), first=("month", "min"), last=("month", "max"), share_max=("share", "max")).reset_index(),
              "c5_dong_unmatched")
    print("한쪽에만 있는 행정동:"); print(u2.round(4).to_string(index=False))
else:
    print("한쪽에만 있는 행정동: 없음")
srow = []
for city in ALLOC:
    for snap in sorted(st["snapshot"].unique()):
        s_ = set(st.loc[st["region"].eq(city) & st["snapshot"].eq(snap), "행정동코드"])
        a_ = set(cmd.loc[cmd["city"].eq(city) & cmd["month"].eq(snap), "dong"])
        n_all = int((st["region"].eq(city) & st["snapshot"].eq(snap)).sum())
        n_in = int((st["region"].eq(city) & st["snapshot"].eq(snap) & st["행정동코드"].isin(a_)).sum())
        srow.append({"city": city, "snapshot": snap, "store_dongs": len(s_), "card_dongs": len(a_), "both": len(s_ & a_), "store_only": " ".join(sorted(s_ - a_)),
                     "card_only": " ".join(sorted(a_ - s_)), "stores_in_card_dongs": n_in / n_all})
c5s = save(pd.DataFrame(srow), "c5_dong_match_stores")
print("상가정보(14번)와 카드의 행정동:"); print(c5s.round(4).to_string(index=False))

# ==============================================================================================================
head("C2. 카드의 행정동은 가게 위치인가: 상가정보(14번) 점포와 카드 매출을 행정동 × 공통 업종으로 대조")
# ==============================================================================================================
mp = pd.read_csv(TEAM / "gg_industry_ksic.csv", dtype=str)
cn = pd.read_csv(TEAM / "common_industries.csv", dtype=str)
gx = pd.read_csv(TEAM / "gn_industry_excluded.csv", dtype=str)
COMMON = list(cn.sort_values("order", key=lambda s: s.astype(int))["ksic_group"])
CNAME = cn.set_index("ksic_group")["common_name"]
TRIM = sorted(set(gx["ksic_group"]))                           # 강남·춘천 쪽 업종 일부를 뺀 공통 업종 (점포는 소분류 전체라 범위가 더 넓다)
MK = mp[mp["ksic_group"].ne("-")].set_index("card_tpbuz_cd")["ksic_group"]
res, per_ind, rho = [], [], []
for snap in sorted(st["snapshot"].unique()):
    k = cm[cm["city"].isin(ALLOC) & cm["month"].eq(snap)].assign(g=lambda q: q["card_tpbuz_cd"].map(MK))
    sales = k[k["g"].notna()].groupby(["city", "admi_cty_no", "g"])["amt"].sum().rename("amt")
    s_ = st[st["region"].isin(ALLOC) & st["snapshot"].eq(snap) & st["ksic_group"].isin(COMMON)]
    stores = s_.groupby(["region", "행정동코드", "ksic_group"]).size().rename("stores")
    dongs = pd.concat([k[["city", "admi_cty_no"]].rename(columns={"admi_cty_no": "dong"}),
                       st.loc[st["region"].isin(ALLOC) & st["snapshot"].eq(snap), ["region", "행정동코드"]].rename(columns={"region": "city", "행정동코드": "dong"})]).drop_duplicates()
    grid = dongs.merge(pd.DataFrame({"g": COMMON}), how="cross")
    grid = grid.merge(sales.reset_index().rename(columns={"admi_cty_no": "dong"}), on=["city", "dong", "g"], how="left")
    grid = grid.merge(stores.reset_index().rename(columns={"region": "city", "행정동코드": "dong", "ksic_group": "g"}), on=["city", "dong", "g"], how="left").fillna({"amt": 0, "stores": 0})
    grid["has_sales"], grid["has_store"] = grid["amt"] > 0, grid["stores"] > 0

    def summ(d: pd.DataFrame) -> dict:
        return {"combos": len(d), "p_sales": d["has_sales"].mean(), "p_store": d["has_store"].mean(),
                "p_sales_if_store": d.loc[d["has_store"], "has_sales"].mean(), "p_sales_if_no_store": d.loc[~d["has_store"], "has_sales"].mean(),
                "p_store_if_sales": d.loc[d["has_sales"], "has_store"].mean(), "amt_share_no_store": d.loc[~d["has_store"], "amt"].sum() / d["amt"].sum()}

    res.append({"snapshot": snap, "industries": "공통 업종 18개", **summ(grid)})
    res.append({"snapshot": snap, "industries": f"업종을 빼지 않은 {len(COMMON) - len(TRIM)}개", **summ(grid[~grid["g"].isin(TRIM)])})
    for g_, d in grid.groupby("g"):
        per_ind.append({"snapshot": snap, "ksic_group": g_, "industry": CNAME[g_], "trimmed": g_ in TRIM, **summ(d)})
        r_ = [d2[["stores", "amt"]].corr(method="spearman").iloc[0, 1] for _, d2 in d.groupby("city") if d2["stores"].nunique() > 1 and d2["amt"].nunique() > 1]
        rho.append({"snapshot": snap, "ksic_group": g_, "industry": CNAME[g_], "cities": len(r_), "spearman_median": float(np.median(r_)) if r_ else np.nan,
                    "spearman_min": float(np.min(r_)) if r_ else np.nan})
    if snap == sorted(st["snapshot"].unique())[1]:
        GRID_MAIN = grid.copy()
    # 분석 업종 56개 전체로: 행정동 × 업종 조합 가운데 그 달 매출이 있는 비율 (고객 주소 기준이라면 거의 모든 조합에 매출이 있어야 한다)
    k56 = k[k["card_tpbuz_cd"].isin(mp["card_tpbuz_cd"])]
    n_combo = k["admi_cty_no"].nunique() * mp["card_tpbuz_cd"].nunique()
    res.append({"snapshot": snap, "industries": "경기 분석 업종 56개 (점포 대조 없이 매출이 있는 조합 비율만)", "combos": n_combo,
                "p_sales": k56.loc[k56["amt"] > 0, ["admi_cty_no", "card_tpbuz_cd"]].drop_duplicates().shape[0] / n_combo})
c2 = save(pd.DataFrame(res), "c2_store_vs_sales_summary")
print(c2.round(4).to_string(index=False))
c2i = save(pd.DataFrame(per_ind).merge(pd.DataFrame(rho), on=["snapshot", "ksic_group", "industry"]), "c2_store_vs_sales_by_industry")
mid = sorted(st["snapshot"].unique())[1]
print(f"\n업종별 ({mid} 기준):")
print(c2i[c2i["snapshot"].eq(mid)].drop(columns=["snapshot", "ksic_group", "cities"]).round(3).to_string(index=False))
hosp = GRID_MAIN[GRID_MAIN["g"].eq("861")].groupby("city").agg(dongs=("dong", "size"), dongs_with_sales=("has_sales", "sum"), dongs_with_store=("has_store", "sum"),
                                                                top_dong_share=("amt", lambda a: a.max() / a.sum() if a.sum() > 0 else np.nan)).reset_index()
save(hosp, "c2_general_hospital_by_city")
print(f"\n종합병원: 시마다 매출이 있는 행정동 수 ({mid}). 고객 주소 기준이라면 거의 모든 동에 매출이 있어야 한다"); print(hosp.round(3).to_string(index=False))

# ==============================================================================================================
head("C3. 유동인구의 시간대 모양과 카드 시간대(1~10)로 묶는 표")
# ==============================================================================================================
hp = pd.read_parquet(S1 / "flow16_hour_profile.parquet")
h = hp[hp["city"].isin(ALLOC) & hp["ym"].isin(MONTHS)]
prof = h.groupby(["city", "time_cd"])["total"].sum().unstack("time_cd")
days_n = c.groupby("city")["date"].nunique()
prof = prof.div(days_n, axis=0)                                # 시각마다 시 전체 인구수의 일평균 (내·외국인 합)
rows = []
for city in ALLOC:
    p = prof.loc[city]
    rows.append({"city": city, "peak_hour": int(p.idxmax()), "night_02_04_over_19": p[[2, 3, 4]].mean() / p[19], "min_hour": int(p.idxmin()), "min_over_peak": p.min() / p.max(),
                 "foreign_share": h.loc[h["city"].eq(city) & h["forn"].eq("F"), "total"].sum() / h.loc[h["city"].eq(city), "total"].sum()})
c3 = save(pd.DataFrame(rows), "c3_flow_hour_shape")
print(c3.round(3).to_string(index=False))
save((prof.div(prof.max(axis=1), axis=0)).round(3).reset_index(), "c3_flow_hour_profile_relative")
hmap = []
for code, label in G["codes"]["hour"].items():
    a_, b_ = (int(x[:2]) for x in label.split("~"))
    hmap.append({"card_hour": code, "card_label": label, "flow_time_cd": " ".join(str(x) for x in range(a_, b_ + 1)), "n_hours": b_ - a_ + 1})
c3m = save(pd.DataFrame(hmap), "c3_card_hour_to_flow_hours")
print(c3m.to_string(index=False))
assert sorted(int(x) for r in c3m["flow_time_cd"] for x in r.split()) == list(range(24)) and (c3m["n_hours"] == c3m["card_hour"].map(G["codes"]["hour_length"])).all()

# ==============================================================================================================
head("C4. 연령: 유동인구 5세 구간 ↔ 카드 연령 코드")
# ==============================================================================================================
ap = pd.read_parquet(S1 / "flow16_age_profile.parquet")
a = ap[ap["city"].isin(ALLOC) & ap["ym"].isin(MONTHS)]
band = pd.Series({age: a[[f"M_{age}_CNT", f"F_{age}_CNT"]].sum().sum() for age in range(10, 75, 5)})
amap = {age: grp for grp, ages in exp["flow"]["age_map"].items() for age in ages}
assert sorted(amap) == list(range(10, 75, 5))
fl = (band.groupby(band.index.map(amap)).sum() / band.sum()).rename("flow_share")
sa = analysis.gg_card("gg_day_city_ind_sexage", filters=[("city", "in", MAIN8)])
sa = sa[sa["date"].isin(NEED) & ~sa["card_tpbuz_cd"].isin(analysis.gg_excluded(cfg))]
ca = sa.groupby("age")["amt"].sum()
cg = {code: g for g, codes in G["codes"]["age_groups"].items() for code in codes} | {code: "10대" for code in G["codes"]["age_excluded"]}
cs = (ca.groupby(ca.index.map(cg)).sum() / ca.sum()).rename("card_amt_share")
c4 = pd.concat([fl, cs], axis=1).reindex(list(exp["flow"]["age_map"])).reset_index().rename(columns={"index": "age_group"})
c4["flow_bands"] = c4["age_group"].map({g: ", ".join(f"{x}~{x + 4}세" for x in v) for g, v in exp["flow"]["age_map"].items()})
c4["card_codes"] = c4["age_group"].map(lambda g: ", ".join(G["codes"]["age"][k] for k, v in cg.items() if v == g))
c4 = save(c4[["age_group", "flow_bands", "card_codes", "flow_share", "card_amt_share"]], "c4_age_map")
print(c4.round(4).to_string(index=False))
old = ca[[k for k in ca.index if k >= 7]]
print(f"카드 60대 이상 매출 가운데 70대 이상(코드 8~11)의 비중: {old[[k for k in old.index if k >= 8]].sum() / old.sum():.1%} (8개 시, 주 분석 기간, 분석 업종)"
      f" | 유동인구 60~74세 가운데 70~74세의 비중: {band[70] / band[[60, 65, 70]].sum():.1%}")
print(f"카드 전체 매출 가운데 0~9세 {ca.get(1, 0) / ca.sum():.3%}, 10대 {ca.get(2, 0) / ca.sum():.2%} | 유동인구 가운데 10~19세 {band[[10, 15]].sum() / band.sum():.1%}")

# ==============================================================================================================
head('C6. "평소 유동인구" 정의 후보: 그날의 실제 행정동 비중과 얼마나 다른가')
# ==============================================================================================================
pf = pq.ParquetFile(S1 / "flow16_main_long.parquet")
CNT = [n for n in pf.schema_arrow.names if n.endswith("_CNT")]
parts = []
for i in range(pf.num_row_groups):
    t_ = pf.read_row_group(i).to_pandas()
    t_["pop"] = t_[CNT].sum(axis=1)
    parts.append(t_.groupby(["city", "admi_cd", "date"], as_index=False)["pop"].sum())      # 하루 24시각, 내·외국인 합
    del t_
dd = pd.concat(parts)
# 제안한 규칙(experiment_settings.md allocation)을 적용한다: 이름만 바뀐 동은 카드의 코드로 잇고, 새 동이 유동인구에 없는 달은 그 시를 뺀다
XW, START = exp["allocation"].get("dong_crosswalk", {}), exp["allocation"].get("city_start_month", {})
dd["admi_cd"] = dd["admi_cd"].replace(XW)
dd = dd.groupby(["city", "admi_cd", "date"], as_index=False)["pop"].sum()
dd["date"] = pd.to_datetime(dd["date"])
n0 = dd.drop_duplicates(["city", "date"]).shape[0]
dd = dd[dd["date"].dt.strftime("%Y%m") >= dd["city"].map(START).fillna("000000")]
print(f"행정동 대응 규칙 적용: 코드를 이은 동 {len(XW)}개, 시작 달을 늦춘 시 {START} → 시·날 {n0:,}개 가운데 {dd.drop_duplicates(['city', 'date']).shape[0]:,}개를 씀")
dd = dd.merge(gcal[["date", "year", "month", "dow", "is_holiday"]], on="date")
dd["offday"] = (dd["dow"] >= 5) | dd["is_holiday"]
wx = analysis.gg_weather(cfg)[["region", "date", "heat", "rain", "any_ev"]].rename(columns={"region": "city"})
dd = dd.merge(wx, on=["city", "date"], how="left")             # 용인은 날씨가 없다 (빈 값)
dd["normal"] = (~dd["any_ev"].astype("boolean") & ~dd["is_holiday"]).astype("boolean")
dd["share_day"] = dd["pop"] / dd.groupby(["city", "date"])["pop"].transform("sum")
dd.to_parquet(S1 / "flow16_main_dong_day.parquet", index=False)


def usual(d: pd.DataFrame, by: list[str], mask=None) -> pd.Series:
    """정의에 따른 평소 유동인구의 행정동 비중: by(시·행정동 + 묶는 단위)별 일평균을 그 단위의 시 합으로 나눈 값."""
    src = d if mask is None else d[mask]
    m = src.groupby(["city", "admi_cd"] + by)["pop"].mean().rename("u").reset_index()
    m["u"] = m["u"] / m.groupby(["city"] + by)["u"].transform("sum")
    return d[["city", "admi_cd"] + by].merge(m, on=["city", "admi_cd"] + by, how="left")["u"].to_numpy()


dd["u_month"] = usual(dd, ["year", "month"])                                         # (가) 그 달의 일평균
dd["u_month_off"] = usual(dd, ["year", "month", "offday"])                           # (나) 그 달의 평일/쉬는 날별 일평균
dd["u_month_dow"] = usual(dd, ["year", "month", "dow"])                              # (나') 그 달의 요일별 일평균 (SK텔레콤 요일별 파일과 같은 단위)
dd["u_month_normal"] = usual(dd, ["year", "month"], dd["normal"].fillna(False).astype(bool))  # (다) 그 달의 평상시 날만 (강남·춘천 자료로는 만들 수 없음)
prev = dd.groupby(["city", "admi_cd", "year", "month"])["pop"].mean().rename("u").reset_index()
prev["u"] = prev["u"] / prev.groupby(["city", "year", "month"])["u"].transform("sum")
prev["year"] += 1
dd["u_prev_year"] = dd[["city", "admi_cd", "year", "month"]].merge(prev, on=["city", "admi_cd", "year", "month"], how="left")["u"].to_numpy()   # (라) 지난해 같은 달
DEFS = {"u_month": "(가) 그 달의 일평균", "u_month_off": "(나) 그 달의 평일/쉬는 날별 일평균", "u_month_dow": "(나2) 그 달의 요일별 일평균",
        "u_month_normal": "(다) 그 달의 평상시 날만 일평균", "u_prev_year": "(라) 지난해 같은 달의 일평균"}
rows = []
for col, label in DEFS.items():
    ok = dd[col].notna()
    e = (dd.loc[ok].assign(ad=lambda q: (q[col] - q["share_day"]).abs()).groupby(["city", "date"]).agg(err=("ad", "sum"), heat=("heat", "first"), rain=("rain", "first"),
                                                                                                  normal=("normal", "first"), offday=("offday", "first")).reset_index())
    e["err"] /= 2                                                # 잘못 나눈 비율: Σ|평소 비중 − 그날 비중| ÷ 2
    r = {"definition": label, "city_days": len(e), "all": e["err"].mean(), "weekday": e.loc[~e["offday"], "err"].mean(), "offday": e.loc[e["offday"], "err"].mean(),
         "normal_day": e.loc[e["normal"].fillna(False).astype(bool), "err"].mean(), "heat_day": e.loc[e["heat"].fillna(False).astype(bool), "err"].mean(),
         "rain_day": e.loc[e["rain"].fillna(False).astype(bool), "err"].mean(), "p95": e["err"].quantile(0.95)}
    rows.append(r)
c6 = save(pd.DataFrame(rows), "c6_usual_flow_definitions")
print("잘못 나눈 비율(그날 실제 행정동 비중과의 차이, 0이면 같음). 9개 시 × 주 분석 기간의 시·날 평균. 폭염일·강수일·평상시 날은 날씨가 있는 8개 시만")
print(c6.round(4).to_string(index=False))
ev = dd.dropna(subset=["heat"]).drop_duplicates(["city", "date"])
print("시·날 수: 전체", dd.drop_duplicates(["city", "date"]).shape[0], "| 8개 시의 폭염일", int(ev["heat"].sum()), "강수일", int(ev["rain"].sum()), "평상시 날", int(ev["normal"].sum()))

# ==============================================================================================================
head("C8. 분할마다 폭염일·강수일 수")
# ==============================================================================================================
tt = pd.read_parquet(common.paths()["results_dir"] / "experiments" / "team_tables" / "지역_업종_날.parquet",
                     columns=["data", "region", "date", "year", "cv_fold", "holdout", "heat", "rain", "normal_day"]).drop_duplicates(["region", "date"])
gnc = tt[tt["data"].eq("강남·춘천")].copy()
folds = sorted(gnc["cv_fold"].dropna().astype(int).unique())
N_BLOCK = 5                                                    # 안쪽 교차검증 덩어리 수 (초안: 연속된 주를 5덩어리로)
block = {f: i + 1 for i, b in enumerate(np.array_split(folds, N_BLOCK)) for f in b}
gnc["block"] = gnc["cv_fold"].astype(int).map(block)
c8a = save(gnc.groupby(["region", "cv_fold"]).agg(days=("date", "size"), heat=("heat", "sum"), rain=("rain", "sum")).reset_index(), "c8_gangnam_chuncheon_by_fold")
c8b = save(gnc.groupby(["region", "block"]).agg(folds=("cv_fold", lambda s: f"{int(s.min())}~{int(s.max())}"), days=("date", "size"), heat=("heat", "sum"), rain=("rain", "sum"),
                                                normal=("normal_day", "sum")).reset_index(), "c8_gangnam_chuncheon_by_block")
print("강남·춘천: 27겹(주) 가운데 폭염일이 있는 겹", c8a[c8a["heat"] > 0].groupby("region").size().to_dict(), "| 강수일이 있는 겹", c8a[c8a["rain"] > 0].groupby("region").size().to_dict())
print(c8b.to_string(index=False))
ggc = tt[tt["data"].eq("경기")]
c8c = save(ggc.groupby(["region", "year"]).agg(days=("date", "size"), heat=("heat", "sum"), rain=("rain", "sum"), normal=("normal_day", "sum")).reset_index(), "c8_gyeonggi_by_year")
print(c8c.pivot(index="region", columns="year", values=["heat", "rain"]).to_string())
print(f"\n표 {len(list(TB.glob('*.csv')))}개 → {common.rel(TB)} | 모두 {time.time() - T0:.0f}초")
