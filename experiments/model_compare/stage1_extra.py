"""Stage 1 보충 확인: 한쪽에만 있는 행정동이 이름만 바뀐 것인지 나뉜 것인지, 종합병원 점포의 범위, 유동인구에서 비는 칸.

    python experiments/model_compare/stage1_extra.py     (stage1_checks.py 다음에)
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import exp_common as X
from exp_common import common

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 40)
cfg, exp = common.load(), X.load_exp()
S1, TB = X.out_dir("stage1"), X.out_dir("stage1", "tables")
ALLOC = exp["allocation"]["cities"]
PROC = common.paths()["processed_dir"]

print("== 1. 한쪽에만 있는 행정동: 달마다 시 안에서 차지하는 비중 (유동인구 = 인구수, 카드 = 금액)")
um = pd.read_csv(TB / "c5_dong_unmatched.csv", dtype={"dong": str}, encoding="utf-8-sig")
fm = pd.read_parquet(S1 / "flow16_dong_month.parquet").rename(columns={"ADMI_CD": "dong", "ym": "month"})
cm = pd.read_parquet(S1 / "card_dong_ind_month.parquet").groupby(["city", "month", "admi_cty_no"], as_index=False)["amt"].sum().rename(columns={"admi_cty_no": "dong"})
fm["share"] = fm["total"] / fm.groupby(["city", "month"])["total"].transform("sum")
cm["share"] = cm["amt"] / cm.groupby(["city", "month"])["amt"].transform("sum")
names = fm.drop_duplicates("dong").set_index("dong")["ADMI_NM"]
rows = []
for city, g in um.groupby("city"):
    ds = list(g["dong"].unique())
    f = fm[fm["city"].eq(city)].pivot(index="month", columns="dong", values="share")
    c = cm[cm["city"].eq(city)].pivot(index="month", columns="dong", values="share")
    last = g["last"].astype(str).max()
    months = [m for m in f.index if m >= "202201"]
    before, after = [m for m in months if m <= last][-6:], [m for m in months if m > last][:6]
    print(f"\n[{city}] 바뀐 때: {last} 다음 달. 견준 달: 앞 {before[0]}~{before[-1]}, 뒤 {after[0]}~{after[-1]}")
    # 바뀐 때를 사이에 두고 비중이 크게 달라진 유동인구 행정동 (나뉜 동의 원래 동을 찾는다)
    fb, fa = f.loc[before].mean(), f.loc[after].mean()
    ch = pd.DataFrame({"name": names.reindex(f.columns), "flow_before": fb, "flow_after": fa, "card_before": c.loc[[m for m in before if m in c.index]].mean().reindex(f.columns),
                       "card_after": c.loc[[m for m in after if m in c.index]].mean().reindex(f.columns)})
    extra = pd.DataFrame({"card_before": c.loc[[m for m in before if m in c.index]].mean(), "card_after": c.loc[[m for m in after if m in c.index]].mean()}).loc[
        [d for d in c.columns if d not in f.columns]]
    ch = pd.concat([ch, extra])
    ch["flow_change"] = ch["flow_after"].fillna(0) - ch["flow_before"].fillna(0)
    show = ch[(ch.index.isin(ds)) | (ch["flow_change"].abs() > 0.004)].sort_values("flow_change")
    print(show.round(4).to_string())
    for d in ds:
        rows.append({"city": city, "dong": d, "name": names.get(d, um.loc[um["dong"].eq(d), "name"].iloc[0]), "only_in": g.loc[g["dong"].eq(d), "only_in"].iloc[0],
                     "flow_before": ch.loc[d, "flow_before"] if d in ch.index else np.nan, "flow_after": ch.loc[d, "flow_after"] if d in ch.index else np.nan,
                     "card_before": ch.loc[d, "card_before"] if d in ch.index else np.nan, "card_after": ch.loc[d, "card_after"] if d in ch.index else np.nan})
pd.DataFrame(rows).to_csv(TB / "c5_dong_unmatched_shares.csv", index=False, encoding="utf-8-sig")

print("\n== 2. 종합병원: 점포의 KSIC 소분류 861(병원) 안의 세세분류와, 카드 '종합병원' 매출이 있는 동")
st = pd.read_parquet(PROC / "gg_stores14.parquet", columns=["region", "snapshot", "행정동코드", "ksic11", "표준산업분류명", "ksic_group"])
s = st[st["snapshot"].eq("202510") & st["ksic_group"].eq("861") & st["region"].isin(ALLOC)]
print(s.groupby(["ksic11", "표준산업분류명"]).agg(stores=("region", "size"), dongs=("행정동코드", "nunique")).reset_index().to_string(index=False))
mp = pd.read_csv(X.HERE.parent / "team_tables" / "gg_industry_ksic.csv", dtype=str)
code = mp.loc[mp["industry_name"].eq("종합병원"), "card_tpbuz_cd"].iloc[0]
k = pd.read_parquet(S1 / "card_dong_ind_month.parquet")
k = k[k["city"].isin(ALLOC) & k["month"].eq("202510") & k["card_tpbuz_cd"].eq(code)]
gen = set(s.loc[s["ksic11"].eq("86101"), "행정동코드"])
print(f"카드 종합병원({code}) 매출이 있는 동 {k['admi_cty_no'].nunique()}개 | 점포 86101(종합 병원)이 있는 동 {len(gen)}개 | 둘 다 {len(gen & set(k['admi_cty_no']))}개"
      f" | 매출 가운데 86101 점포가 있는 동의 비중 {k.loc[k['admi_cty_no'].isin(gen), 'amt'].sum() / k['amt'].sum():.1%}")

print("\n== 3. 유동인구: 행정동 × 날 × 24시각 × 내·외국인 칸 가운데 행이 없는 칸은 어느 쪽인가 (주 분석 기간, 9개 시)")
t = pq.read_table(S1 / "flow16_main_long.parquet", columns=["city", "admi_cd", "date", "forn"]).to_pandas()
n = t.groupby(["city", "forn"]).size().unstack("forn")
full = t.groupby("city").apply(lambda d: d[["admi_cd", "date"]].drop_duplicates().shape[0] * 24, include_groups=False)
print(pd.DataFrame({"내국인 행이 있는 비율": n["N"] / full, "외국인 행이 있는 비율": n["F"] / full}).round(4).to_string())

print("\n== 4. 2023년 3월에 없는 날")
cov = pd.read_parquet(S1 / "flow16_city_day.parquet")
cov["date"] = pd.to_datetime(cov["date"])
have = set(cov.loc[cov["city"].eq("수원시") & cov["date"].between("2023-03-01", "2023-03-31"), "date"])
print([d.strftime("%Y-%m-%d") for d in pd.date_range("2023-03-01", "2023-03-31") if d not in have])
