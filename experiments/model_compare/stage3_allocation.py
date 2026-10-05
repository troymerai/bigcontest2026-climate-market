"""Stage 3 (배분 검증): 실제 시 매출을 여러 규칙으로 행정동에 나눠 실제 행정동 매출과 견준다. 모형은 쓰지 않는다.

    conda activate 26bigcontest
    python experiments/model_compare/stage3_allocation.py      (stage2_build.py 다음에. 약 2분)

- 단위: 날 × 행정동 × 공통 업종 18개. 시 × 업종 × 날의 실제 매출 합을 규칙이 정한 비중으로 행정동에 나눈다.
- 규칙 (비중은 매출을 쓰지 않고 점포와 유동인구로만 만든다):
    0  똑같이 나눔 (바닥 기준선)
    A  점포 수 비율 (행정동 × 업종. 지금 강남·춘천 방식)
    B  평소 유동인구 비율 (그 달의 요일별 일평균. 업종과 무관)
    C  평소 유동인구 × 점포 수
    D  연령별 평소 유동인구 × 점포 수 (연령대별 매출을 따로 나눠 더함)
    E  날씨 유형별 유동인구 × 점포 수 (그 달의 폭염일·강수일·평상시 날·그 밖의 날 평균. 날이 3일 미만이면 C와 같음)
    U  그날 유동인구 × 점포 수 (유동인구로 갈 수 있는 끝. 강남·춘천에서는 쓸 수 없음)
  견줘 보는 것: B·C를 "그 달의 일평균"으로(B1, C1), C를 내국인만으로(C2)
- 지표: 잘못 나눈 매출 비율 = Σ|나눈 값 − 실제| ÷ Σ실제 ÷ 2 (0이면 완벽, WAPE의 절반). 구간은 주 단위 부트스트랩 95%.
- 결과: dataset/results/experiments/model_compare/stage3/tables/*.csv
"""
import time

import numpy as np
import pandas as pd

import exp_common as X
from exp_common import common

T0 = time.time()
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300); pd.set_option("display.max_columns", 40)
cfg, exp = common.load(), X.load_exp()
S2, TB = X.out_dir("stage2"), X.out_dir("stage3", "tables")
ALLOC = exp["allocation"]["cities"]
cn = pd.read_csv(X.HERE.parent / "team_tables" / "common_industries.csv", dtype=str)
cn = cn.sort_values("order", key=lambda s: s.astype(int))
COMMON, CNAME = list(cn["ksic_group"]), cn.set_index("ksic_group")["common_name"]
AGES = list(exp["flow"]["age_map"])
REPS = common.get(cfg, "gyeonggi.period.holdout.boot_reps")
rng = np.random.default_rng(common.get(cfg, "model.random_seed"))
assert exp["flow"]["usual"] == "month_dow" and exp["flow"]["nationality"] == "all"

days = pd.read_parquet(S2 / "alloc_days.parquet")
sales = pd.read_parquet(S2 / "alloc_sales.parquet")
agesales = pd.read_parquet(S2 / "alloc_city_age_sales.parquet")
stores = pd.read_parquet(S2 / "alloc_stores.parquet")
flow = pd.read_parquet(S2 / "alloc_flow_dong_day.parquet")
CAND = ["A", "B", "C", "D"]                                                      # 업종마다 고를 때의 후보 (강남·춘천에서도 만들 수 있는 규칙)
METHODS = {"0": "똑같이 나눔", "A": "점포 수", "B": "평소 유동인구", "C": "평소 유동인구 × 점포 수", "D": "연령별 평소 유동인구 × 점포 수",
           "E": "날씨 유형별 유동인구 × 점포 수", "U": "그날 유동인구 × 점포 수 (상한)", "B1": "B를 그 달의 일평균으로", "C1": "C를 그 달의 일평균으로", "C2": "C를 내국인만으로"}


def usual(P: np.ndarray, key: np.ndarray, fallback: np.ndarray | None = None, min_days: int = 1) -> np.ndarray:
    """날을 key로 묶어 그 묶음의 일평균을 그 묶음의 모든 날에 넣는다. 묶음의 날 수가 min_days보다 적으면 fallback 값을 쓴다."""
    U = np.empty_like(P)
    for k_ in np.unique(key):
        m = key == k_
        U[:, m] = P[:, m].mean(axis=1, keepdims=True) if (m.sum() >= min_days or fallback is None) else fallback[:, m]
    return U


def shares(raw: np.ndarray, fb: np.ndarray) -> np.ndarray:
    """행정동 축(0)으로 더해 1이 되게 나눈다. 합이 0인 칸(그 업종 점포가 시에 없음)은 fb의 비중을 쓴다."""
    s = raw.sum(axis=0, keepdims=True)
    return np.where(s > 0, raw / np.where(s > 0, s, 1), fb)


rows, by_ind, by_month, share_rows, top_rows, cells = [], [], [], [], [], []
for city in ALLOC:
    dy = days[days["city"].eq(city)].sort_values("date").reset_index(drop=True)
    sc, fc = sales[sales["city"].eq(city)], flow[flow["city"].eq(city)]
    dongs = sorted(set(sc["dong"]) | set(fc["dong"]))
    di, gi, ti = {d: i for i, d in enumerate(dongs)}, {g: i for i, g in enumerate(COMMON)}, {d: i for i, d in enumerate(dy["date"])}
    D, Gn, T = len(dongs), len(COMMON), len(dy)
    S = np.zeros((D, Gn, T))
    np.add.at(S, (sc["dong"].map(di).to_numpy(), sc["g"].map(gi).to_numpy(), sc["date"].map(ti).to_numpy()), sc["amt"].to_numpy(float))
    N = np.zeros((D, Gn))
    st = stores[stores["city"].eq(city)]
    N[st["dong"].map(di).to_numpy(), st["g"].map(gi).to_numpy()] = st["stores"].to_numpy(float)
    fd, ft = fc["dong"].map(di).to_numpy(), fc["date"].map(ti).to_numpy()
    P, Pn = np.zeros((D, T)), np.zeros((D, T))
    P[fd, ft], Pn[fd, ft] = fc["pop"].to_numpy(), fc["pop_n"].to_numpy()
    Pa = np.zeros((len(AGES), D, T))
    for a, g_ in enumerate(AGES):
        Pa[a][fd, ft] = fc[f"pop_{g_}"].to_numpy()
    ac = agesales[agesales["city"].eq(city)]
    CA = np.zeros((len(AGES), Gn, T))
    np.add.at(CA, (ac["age_group"].map({g_: i for i, g_ in enumerate(AGES)}).to_numpy(), ac["g"].map(gi).to_numpy(), ac["date"].map(ti).to_numpy()), ac["amt"].to_numpy(float))
    Cgt = S.sum(axis=0)                                                          # 시 × 업종 × 날의 실제 매출 (나눌 값)
    assert np.allclose(CA.sum(axis=0), Cgt)

    k_md = (dy["year"] * 10000 + dy["month"] * 100 + dy["dow"]).to_numpy()       # 그 달의 요일
    k_m = (dy["year"] * 100 + dy["month"]).to_numpy()                            # 그 달
    typ = np.select([dy["heat"], dy["rain"], dy["normal"]], [1, 2, 0], default=3)  # 폭염일, 강수일, 평상시 날, 그 밖
    k_mt = k_m * 10 + typ
    eq = np.full((D, 1, 1), 1.0 / D)
    U_md, U_m = usual(P, k_md), usual(P, k_m)
    fB, fB1 = (U_md / U_md.sum(0))[:, None, :], (U_m / U_m.sum(0))[:, None, :]    # 평소 유동인구의 행정동 비중 [동, 1, 날]
    wA = shares(N[:, :, None], eq)
    w = {"0": eq * np.ones((1, Gn, T)), "A": wA * np.ones((1, 1, T)), "B": fB * np.ones((1, Gn, 1)), "B1": fB1 * np.ones((1, Gn, 1)),
         "C": shares(U_md[:, None, :] * N[:, :, None], fB), "C1": shares(U_m[:, None, :] * N[:, :, None], fB1),
         "U": shares(P[:, None, :] * N[:, :, None], (P / P.sum(0))[:, None, :])}
    Un = usual(Pn, k_md)
    w["C2"] = shares(Un[:, None, :] * N[:, :, None], (Un / Un.sum(0))[:, None, :])
    U_e = usual(P, k_mt, fallback=U_md, min_days=3) if dy["has_weather"].all() else U_md
    w["E"] = shares(U_e[:, None, :] * N[:, :, None], (U_e / U_e.sum(0))[:, None, :])
    alloc = {m_: w[m_] * Cgt[None] for m_ in w}
    aD = np.zeros_like(S)
    for a in range(len(AGES)):
        Ua = usual(Pa[a], k_md)
        aD += shares(Ua[:, None, :] * N[:, :, None], (Ua / np.where(Ua.sum(0) > 0, Ua.sum(0), 1))[:, None, :]) * CA[a][None]
    alloc["D"] = aD
    for m_, v in alloc.items():
        assert np.allclose(v.sum(axis=0), Cgt), f"{city} {m_}: 나눈 값의 합이 시 매출과 다르다"

    base = dy[["city", "date", "year", "month", "week", "offday", "heat", "rain", "normal", "has_weather"]].copy()
    base["sales"] = Cgt.sum(axis=0)
    ym = k_m
    for m_, v in alloc.items():
        e = v - S
        base[f"ae_{m_}"] = np.abs(e).sum(axis=(0, 1))                            # 날 × 행정동 × 업종
        base[f"aed_{m_}"] = np.abs(e.sum(axis=1)).sum(axis=0)                    # 날 × 행정동 (업종을 더한 뒤)
        by_ind.append(pd.DataFrame({"city": city, "g": COMMON, "method": m_, "ae": np.abs(e).sum(axis=(0, 2)), "sales": Cgt.sum(axis=1)}))
        if m_ in CAND:                                                           # 시 × 날 × 업종의 오차 (업종마다 규칙을 고르는 확인에 씀)
            cells.append(pd.DataFrame({"city": city, "date": np.tile(dy["date"].to_numpy(), Gn), "g": np.repeat(COMMON, T), "method": m_,
                                       "ae": np.abs(e).sum(axis=0).reshape(-1), "sales": Cgt.reshape(-1)}))
        em = np.stack([e[:, :, ym == k_].sum(axis=2) for k_ in np.unique(ym)], axis=2)   # 달 × 행정동 × 업종 (날을 더한 뒤)
        by_month.append({"city": city, "method": m_, "ae": float(np.abs(em).sum()), "sales": float(Cgt.sum())})
    rows.append(base)

    # ---- 이상기상일에 행정동 비중이 바뀌는가 (같은 해·달·평일/쉬는 날 안에서 평상시 날과 견줌. 우연히 나올 크기는 날을 섞어서 잰다)
    if dy["has_weather"].all():
        series = {"매출 (공통 업종 전체)": S.sum(axis=1), "매출 (음식점)": S[:, gi["561"], :], "유동인구": P}
        strata = (k_m * 10 + dy["offday"].to_numpy().astype(int))
        for ev_name, ev in (("폭염일", dy["heat"].to_numpy()), ("강수일", dy["rain"].to_numpy())):
            nor = dy["normal"].to_numpy()
            for s_name, V in series.items():
                sh = V / np.where(V.sum(axis=0) > 0, V.sum(axis=0), 1)

                def stat(evm: np.ndarray, norm_: np.ndarray):
                    num, den, dsum = 0.0, 0, np.zeros(D)
                    for k_ in np.unique(strata):
                        a_, b_ = evm & (strata == k_), norm_ & (strata == k_)
                        if a_.sum() >= 1 and b_.sum() >= 2:
                            diff = sh[:, a_].mean(axis=1) - sh[:, b_].mean(axis=1)
                            num += 0.5 * np.abs(diff).sum() * a_.sum(); den += a_.sum(); dsum += diff * a_.sum()
                    return (num / den if den else np.nan), den, (dsum / den if den else dsum)

                obs, n_ev, dvec = stat(ev, nor)
                pool = ev | nor
                null = []
                for _ in range(300):
                    lab = ev.copy()
                    for k_ in np.unique(strata):
                        idx = np.where(pool & (strata == k_))[0]
                        lab[idx] = rng.permutation(ev[idx])
                    null.append(stat(lab & pool, ~lab & pool)[0])
                null = np.array(null)
                share_rows.append({"city": city, "event": ev_name, "series": s_name, "event_days_used": int(n_ev), "shift": obs, "shuffled_mean": float(np.nanmean(null)),
                                   "shuffled_p95": float(np.nanpercentile(null, 95)), "p_value": float((null >= obs).mean())})
                if s_name == "매출 (공통 업종 전체)":
                    for j in np.argsort(-np.abs(dvec))[:3]:
                        top_rows.append({"city": city, "event": ev_name, "dong": dongs[j], "share_normal_pct": float(sh[:, nor].mean(axis=1)[j] * 100), "change_pctp": float(dvec[j] * 100)})
    print(f"  {city}: 행정동 {D}개, 날 {T}일 ({time.time() - T0:.0f}초)", flush=True)

R = pd.concat(rows, ignore_index=True)
R.to_parquet(X.out_dir("stage3") / "alloc_errors_city_day.parquet", index=False)
M = list(METHODS)
SETS = {"전체": np.ones(len(R), bool), "평일": ~R["offday"].to_numpy(), "쉬는 날": R["offday"].to_numpy(),
        "평상시 날": R["normal"].to_numpy(), "폭염일": R["heat"].to_numpy(), "강수일": R["rain"].to_numpy()}
weeks = np.sort(R["week"].unique())
wi = R["week"].map({w_: i for i, w_ in enumerate(weeks)}).to_numpy()
draws = rng.integers(0, len(weeks), size=(REPS, len(weeks)))                      # 주 단위 부트스트랩: 주를 복원 추출


def by_week(mask: np.ndarray, col: str) -> np.ndarray:
    return np.bincount(wi[mask], weights=R.loc[mask, col].to_numpy(), minlength=len(weeks))


out, diff = [], []
for s_name, mask in SETS.items():
    den = by_week(mask, "sales")
    num = {m_: by_week(mask, f"ae_{m_}") for m_ in M}
    numd = {m_: by_week(mask, f"aed_{m_}") for m_ in M}
    bden = den[draws].sum(axis=1)
    val = {m_: num[m_].sum() / den.sum() / 2 for m_ in M}
    boot = {m_: num[m_][draws].sum(axis=1) / bden / 2 for m_ in M}
    for m_ in M:
        out.append({"set": s_name, "method": m_, "name": METHODS[m_], "city_days": int(mask.sum()), "misallocated": val[m_], "lo": np.percentile(boot[m_], 2.5),
                    "hi": np.percentile(boot[m_], 97.5), "wape": val[m_] * 2, "misallocated_dong_total": numd[m_].sum() / den.sum() / 2})
    for a_, b_ in (("A", "0"), ("B", "A"), ("C", "A"), ("D", "A"), ("D", "C"), ("E", "C"), ("U", "C"), ("C1", "C"), ("C2", "C"), ("B1", "B")):
        d_ = boot[a_] - boot[b_]
        diff.append({"set": s_name, "compare": f"{a_} − {b_}", "diff": val[a_] - val[b_], "lo": np.percentile(d_, 2.5), "hi": np.percentile(d_, 97.5)})
o = pd.DataFrame(out); o.to_csv(TB / "s3_alloc_overall.csv", index=False, encoding="utf-8-sig")
df = pd.DataFrame(diff); df.to_csv(TB / "s3_alloc_diff.csv", index=False, encoding="utf-8-sig")
print("\n== 잘못 나눈 매출 비율 (날 × 행정동 × 업종). 0이면 완벽"); print((o.pivot(index="method", columns="set", values="misallocated").loc[M, list(SETS)] * 100).round(2).to_string())
print("시·날 수:", {k_: int(v.sum()) for k_, v in SETS.items()})
print("\n== 전체에서의 값과 95% 구간, 업종을 더한 뒤(날 × 행정동)의 값"); print(o[o["set"].eq("전체")].assign(**{c: lambda q, c=c: (q[c] * 100).round(2) for c in ("misallocated", "lo", "hi", "wape", "misallocated_dong_total")})
                                                              [["method", "name", "misallocated", "lo", "hi", "wape", "misallocated_dong_total"]].to_string(index=False))
print("\n== 규칙 사이의 차이 (퍼센트포인트, 음수면 앞의 규칙이 더 잘 나눔)"); print(df[df["set"].isin(["전체", "평상시 날", "폭염일", "강수일"])].assign(**{c: lambda q, c=c: (q[c] * 100).round(2) for c in ("diff", "lo", "hi")})
                                                               .pivot(index="compare", columns="set", values=["diff", "lo", "hi"]).to_string())
c_ = R.groupby("city")[["sales"] + [f"ae_{m_}" for m_ in M]].sum()
bc = pd.DataFrame({m_: c_[f"ae_{m_}"] / c_["sales"] / 2 for m_ in M}); bc.reset_index().to_csv(TB / "s3_alloc_by_city.csv", index=False, encoding="utf-8-sig")
print("\n== 시별 (%)"); print((bc * 100).round(1).to_string())
bi = pd.concat(by_ind).groupby(["g", "method"])[["ae", "sales"]].sum()
bi["misallocated"] = bi["ae"] / bi["sales"] / 2
bi = bi["misallocated"].unstack("method")[M].reindex(COMMON)
bi.insert(0, "industry", CNAME.reindex(COMMON).to_numpy())
bi.insert(1, "sales_share", (pd.concat(by_ind).query("method == 'A'").groupby("g")["sales"].sum() / R["sales"].sum()).reindex(COMMON).to_numpy())
bi.reset_index().to_csv(TB / "s3_alloc_by_industry.csv", index=False, encoding="utf-8-sig")
print("\n== 업종별 (%)"); print(bi.assign(**{c: (bi[c] * 100).round(1) for c in M + ["sales_share"]}).to_string())
bm = pd.DataFrame(by_month).groupby("method")[["ae", "sales"]].sum()
lv = pd.DataFrame({"날 × 행정동 × 업종": o[o["set"].eq("전체")].set_index("method")["misallocated"], "달 × 행정동 × 업종": bm["ae"] / bm["sales"] / 2,
                   "날 × 행정동 (업종을 더함)": o[o["set"].eq("전체")].set_index("method")["misallocated_dong_total"]}).loc[M]
lv.reset_index().to_csv(TB / "s3_alloc_levels.csv", index=False, encoding="utf-8-sig")
print("\n== 묶는 단위에 따라 (%)"); print((lv * 100).round(2).to_string())
sh_ = pd.DataFrame(share_rows); sh_.to_csv(TB / "s3_share_shift.csv", index=False, encoding="utf-8-sig")
print("\n== 이상기상일에 행정동 비중이 바뀌는가: 평상시 날과의 차이(잘못 나눈 비율과 같은 단위, %)와 날을 섞었을 때의 크기")
g_ = sh_.assign(w=sh_["event_days_used"]).groupby(["event", "series"]).apply(
    lambda q: pd.Series({"시": len(q), "쓴 이상기상일": int(q["w"].sum()), "차이": np.average(q["shift"], weights=q["w"]) * 100, "섞었을 때 평균": np.average(q["shuffled_mean"], weights=q["w"]) * 100,
                         "섞었을 때 95%": np.average(q["shuffled_p95"], weights=q["w"]) * 100, "섞은 것보다 큰 시": int((q["p_value"] < 0.05).sum())}), include_groups=False)
print(g_.round(2).to_string())
g_.reset_index().to_csv(TB / "s3_share_shift_summary.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(top_rows).to_csv(TB / "s3_share_shift_top_dongs.csv", index=False, encoding="utf-8-sig")
# ---- 업종마다 규칙을 고르면 나아지는가: 학습 해(settings.md gyeonggi.period.holdout.train_years)로 고르고 시험 해로 확인한다
ho = common.get(cfg, "gyeonggi.period.holdout")
cell = pd.concat(cells, ignore_index=True)
cell["year"] = cell["date"].dt.year
tr, te = cell[cell["year"].isin(ho["train_years"])], cell[cell["year"].isin(ho["test_years"])]
score = tr.groupby(["g", "method"])["ae"].sum().unstack("method")[CAND]
pick = score.idxmin(axis=1)                                                      # 업종마다 학습 해의 오차가 가장 작은 규칙
te = te.merge(days[["city", "date", "week"]], on=["city", "date"])
wk = np.sort(te["week"].unique())
twi = te["week"].map({w_: i for i, w_ in enumerate(wk)}).to_numpy()
tden = np.bincount(twi[te["method"].eq("A").to_numpy()], weights=te.loc[te["method"].eq("A"), "sales"], minlength=len(wk))
tnum = {m_: np.bincount(twi[te["method"].eq(m_).to_numpy()], weights=te.loc[te["method"].eq(m_), "ae"], minlength=len(wk)) for m_ in CAND}
hm = te["method"].to_numpy() == te["g"].map(pick).to_numpy()
tnum["H"] = np.bincount(twi[hm], weights=te.loc[hm, "ae"], minlength=len(wk))
tdraw = rng.integers(0, len(wk), size=(REPS, len(wk)))
hy = []
for m_ in CAND + ["H"]:
    b_ = tnum[m_][tdraw].sum(axis=1) / tden[tdraw].sum(axis=1) / 2
    d_ = b_ - tnum["A"][tdraw].sum(axis=1) / tden[tdraw].sum(axis=1) / 2
    hy.append({"method": m_, "name": METHODS.get(m_, "업종마다 고른 규칙"), "misallocated_test": tnum[m_].sum() / tden.sum() / 2, "lo": np.percentile(b_, 2.5), "hi": np.percentile(b_, 97.5),
               "diff_vs_A": (tnum[m_].sum() - tnum["A"].sum()) / tden.sum() / 2, "diff_lo": np.percentile(d_, 2.5), "diff_hi": np.percentile(d_, 97.5)})
hy = pd.DataFrame(hy); hy.to_csv(TB / "s3_hybrid_test_year.csv", index=False, encoding="utf-8-sig")
pk = pd.DataFrame({"industry": CNAME.reindex(COMMON), "picked": pick.reindex(COMMON), **{m_: (score[m_] / tr[tr["method"].eq("A")].groupby("g")["sales"].sum() / 2).reindex(COMMON) for m_ in CAND}})
pk.reset_index().to_csv(TB / "s3_hybrid_picks.csv", index=False, encoding="utf-8-sig")
print(f"\n== 업종마다 규칙을 고르면: {ho['train_years']}년으로 고르고 {ho['test_years']}년으로 확인 (잘못 나눈 매출 비율 %, 시험 해의 시·날 {te[['city', 'date']].drop_duplicates().shape[0]}개)")
print("고른 규칙:", pick.map(lambda m_: m_).groupby(pick).size().to_dict(), "| A가 아닌 업종:", {CNAME[g_]: m_ for g_, m_ in pick.items() if m_ != "A"})
print(hy.assign(**{c: lambda q, c=c: (q[c] * 100).round(2) for c in ("misallocated_test", "lo", "hi", "diff_vs_A", "diff_lo", "diff_hi")}).to_string(index=False))
print(f"\n표 {len(list(TB.glob('*.csv')))}개 → {common.rel(TB)} | 모두 {time.time() - T0:.0f}초")
