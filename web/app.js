"use strict";
// 이상기상과 상권 매출 웹페이지 (탭 5개: 지원 대상 찾기, 우리 상권, 날씨와 매출의 관계, 날짜로 보기, 방법과 한계).
// 데이터는 13 노트북(5단계 판, 웹페이지 데이터 만들기)이 만든 data/data.js(window.WEB_DATA)뿐이다. 키마다 뜻과 형식은 DATA_CONTRACT.md에 있다.
// 브라우저에서 모형을 다시 맞추지 않는다. 브라우저 계산은 아래뿐이다.
//   1) 매출선: 지역 일별 매출 × 단위의 몫(market_comp의 share) × 연령 보정 계수 (12 노트북의 배분 규칙과 같음)
//   2) 직접 조정: 단위 변화율 = Σ 추정 매출 비중 × 연령 비중 × 묶음·연령 효과 (프리셋과 같은 가중). 효과는 data.js direct 표에서 읽는다
//   3) 날짜로 보기: 그날 단위 추정 매출 ÷ 평상시 − 1, 시나리오 = 그날 추정 매출 × exp(f(시나리오 기온) − f(실제 기온) + 강수 단계 값의 차이)
// 효과는 팀 모형(업종별 HGAM, 12 노트북 5-1절)에서 온다. 프리셋·곡선의 95% 구간(lo·hi)은 08 노트북의 부트스트랩에서 오고, 직접 조정 값에는 구간이 없다.
// 구간이 없는 모형 결과로 바꾸면(DATA_CONTRACT.md) lo·hi가 null이 되고 화면은 구간을 숨긴다 (HAS_CI)
window.addEventListener("error", (e) => {   // 스크립트 오류를 화면에 알린다 (data.js 없음, 라이브러리 로드 실패 등)
  const box = document.getElementById("errbox");
  if (box) { box.style.display = "block"; box.textContent = "페이지를 여는 중 문제가 생겼습니다: " + (e.message || e) + " (data/data.js와 vendor/ 폴더를 확인하세요)"; }
});
const D = window.WEB_DATA;
const N = D.days.length;
const EVK = D.meta.event_kr;
const ALL = "전체";
const OTHER = D.groups.find((g) => !g.market).id;
const GNAME = Object.fromEntries(D.groups.map((g) => [g.id, g.name]));
const LEVEL_KR = { none: "강수 없음", rain: "강수일", rain_with_strong: "강수일 + 강한 비" };
const REG_COLOR = ["#1f5f8b", "#d07a1a", "#6a3d9a"];
const WEEK = ["일", "월", "화", "수", "목", "금", "토"];
const DG = D.direct, CV = D.curves, DV = D.meta.date_view;
const NG = DG.grid.length;                  // 직접 조정 배열의 마지막 칸(NG번째) = 기준 기온
const HAS_CI = D.filter_effects.some((r) => r.lo != null && r.hi != null);   // 프리셋 효과에 95% 구간이 있는가 (팀 모형 HGAM은 있음)
const PRESET_ONLY = HAS_CI ? "95% 구간·등급" : "등급";   // 프리셋에서만 보여 주는 것 (지역 안 상대 순위)
const MODEL_KR = "팀 모형(업종별 HGAM)";
const NO_EFFECT = "팀 모형의 분석 업종 13개에 없어 효과가 없습니다";
const TMAX = DG.grid[NG - 1];
// 상권 정의는 밀집 중심 하나다 (팀 결정 2026-10-05, data.js의 market_sets.main). 그전의 비교용 정의 버튼(?def=)과 탭 6(?compare=, #t6)은 뺐고,
// 예전 주소로 열면 메인 정의로 열고 안내만 한다
const OLD_PARAMS = ["def", "compare"].filter((k) => new URLSearchParams(location.search).has(k));
const state = {
  region: D.regions[0], tab: "t1", set: D.default_set,
  mode: "preset", sc: D.meta.preset_order[0], temp: null, rain: 0, record: null,   // temp = null → 기준 기온, rain = 1시간 최대 강수량 격자 값(mm/h)
  unit: "market", metric: "rate", view3d: false, sel1: null, rankBy: "rate",
  m2: null, g2: ALL, a2: ALL, g3: ALL,
  day4: 0, unit4: "market", view3d4: false, dT: 0, dAbs: null, dRain: "keep", timer: null, playLeft: null, playMs: D.meta.date_view.play_ms,
  showStores: { target: false, other: false }, showStations: true,
};
const maps = {};
const charts = {};
const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------ 표시 도우미
const sgn = (v) => (v > 0 ? "+" : v < 0 ? "−" : "");
const fmtPct = (v, d = 1) => (v == null || Number.isNaN(v) ? "–" : sgn(v) + Math.abs(v).toFixed(d) + "%");
const fmtRange = (lo, hi, d = 1) => (lo == null || hi == null ? "–" : `${fmtPct(lo, d)} ~ ${fmtPct(hi, d)}`);
function fmtWon(manwon, signed = true) {
  if (manwon == null || Number.isNaN(manwon)) return "–";
  const a = Math.abs(manwon);
  const s = signed ? sgn(manwon) : "";
  if (a >= 10000) return s + (a / 10000).toFixed(a >= 1000000 ? 0 : 1) + "억 원";
  return s + Math.round(a).toLocaleString("ko-KR") + "만 원";
}
const fmtWonRange = (lo, hi) => (lo == null || hi == null ? "–" : `${fmtWon(lo)} ~ ${fmtWon(hi)}`);
const fmtT = (t) => (Number.isInteger(t) ? `${t}` : t.toFixed(1)) + "℃";
function mixRGB(a, b, t) { return a.map((x, i) => Math.round(x + (b[i] - x) * t)); }
function divColor(v, M) { // 음수 = 빨강(감소), 양수 = 파랑(증가), 빈 값 = 회색(추정 불가)
  if (v == null || Number.isNaN(v)) return "#c8cdd3";
  const t = Math.max(-1, Math.min(1, v / (M || 1)));
  const c = t < 0 ? mixRGB([247, 247, 247], [215, 48, 39], -t) : mixRGB([247, 247, 247], [49, 104, 170], t);
  return `rgb(${c.join(",")})`;
}
const ymd = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;   // 현지 시각 기준 날짜 (toISOString은 UTC라 한국 시각에서 하루 밀린다)
function nextDay(s) { const d = new Date(s + "T00:00:00"); d.setDate(d.getDate() + 1); return ymd(d); }
function quantile(sorted, p) {
  if (!sorted.length) return null;
  const i = (sorted.length - 1) * p, lo = Math.floor(i), hi = Math.ceil(i);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
}
const mean = (a) => a.reduce((x, y) => x + y, 0) / Math.max(a.length, 1);
function table(rows, cols) {   // 숫자 열(num: true)만 오른쪽 정렬
  const h = cols.map((c) => `<th class="${c.num ? "num" : ""}">${c.label}</th>`).join("");
  const b = rows.map((r) => "<tr>" + cols.map((c) => `<td class="${c.num ? "num" : ""}">${c.f ? c.f(r[c.k], r) : (r[c.k] ?? "–")}</td>`).join("") + "</tr>").join("");
  return `<div class="tbl"><table class="t"><thead><tr>${h}</tr></thead><tbody>${b}</tbody></table></div>`;
}
function bars(items, opts = {}) { // items: [{name, v}] (v는 % 또는 %p). 양수·음수 모두
  if (!items.length) return `<div class="hint">없음</div>`;
  const M = Math.max(...items.map((x) => Math.abs(x.v)), 1e-9);
  const two = items.some((x) => x.v < 0) && items.some((x) => x.v > 0);
  return `<div class="bars">` + items.map((x) => {
    const w = (Math.abs(x.v) / M) * (two ? 50 : 100);
    const left = two ? (x.v < 0 ? 50 - w : 50) : 0;
    const col = opts.color || (x.v < 0 ? "#d7301f" : "#3168aa");
    return `<div class="bar"><span class="name" title="${x.name}">${x.name}</span><span class="track"><span class="fill" style="left:${left}%;width:${w}%;background:${col}"></span></span><span>${opts.fmt ? opts.fmt(x.v) : x.v.toFixed(1)}</span></div>`;
  }).join("") + `</div>`;
}

// ------------------------------------------------------------------ 단위 층 (상권: 밀집 중심, 행정동)
const marketLayer = () => D.market_sets[state.set];
const unitLayer = (u = state.unit) => (u === "dong" ? D.dong_set : marketLayer());
const featuresOf = (L, reg) => L.markets_geo.features.filter((f) => f.properties.region === reg);
const isDong = (id) => String(id).includes("_dong_");
function findFeature(id) {
  const L = isDong(id) ? D.dong_set : marketLayer();
  return L.markets_geo.features.find((f) => f.properties.market_id === id);
}
function unitName(id) {
  const f = findFeature(id);
  if (!f) return id;
  const p = f.properties;
  return isDong(id) ? `${p.region} ${p.name}` : `${p.region} 상권 ${p.label}`;
}

// ------------------------------------------------------------------ 직접 조정 (탭 1·2): 프리셋과 같은 기준 기온·칸·가중
const baseTemp = (reg) => DG.base_temp[reg];
const tIdx = (temp = state.temp) => (temp == null ? NG : DG.grid.findIndex((x) => Math.abs(x - temp) < 1e-9));
const rIdx = (rain = state.rain) => DG.rain_grid.findIndex((x) => Math.abs(x - rain) < 1e-9);
function levelOf(mm) { const t = DG.rules.rain_to_terms; return mm >= t.rain_strong ? "rain_with_strong" : mm >= t.rain ? "rain" : "none"; }
function vWeights(reg, b, c) {   // 단위의 묶음 안 연령 가중 v = 연령 보정 계수 k × 지역 카드 연령 비중 (합 1)
  const cs = DG.cshare?.[reg]?.[b] || {}, out = {};
  let s = 0;
  for (const a of D.ages) { const v = (c.k?.[a] ?? 0) * (cs[a] ?? 0); out[a] = v; s += v; }
  for (const a of D.ages) out[a] = s > 0 ? out[a] / s : 0;
  return out;
}
function directUnit(reg, comp, only = null, ti = tIdx(), ri = rIdx()) {   // → 변화율(%)·하루 변화(만 원)·하루 평균 추정 매출·묶음 기여(%p)
  const tot = Object.values(comp).reduce((s, c) => s + c.est, 0);
  const bs = only ? (comp[only] ? [only] : []) : Object.keys(comp);
  let num = 0, den = 0;
  const part = {};
  for (const b of bs) {
    const c = comp[b], v = vWeights(reg, b, c), sb = only ? 1 : c.est / tot;
    for (const a of D.ages) {
      const e = DG.ba?.[reg]?.[b]?.[a]?.[ri]?.[ti];
      if (e == null || !(v[a] > 0)) continue;
      const w = sb * v[a];
      num += w * e; den += w; part[b] = (part[b] || 0) + w * e;
    }
  }
  if (!(den > 0)) return { rate: null, change: null, base: 0, parts: [] };
  const rate = num / den, daily = (only ? comp[only].est : tot) / N;
  return { rate, change: (daily * rate) / 100, base: daily, parts: Object.entries(part).map(([b, x]) => ({ b, v: x / den })) };
}
function directRegion(reg, g = ALL, ti = tIdx(), ri = rIdx()) {   // 지역 × 묶음(전체 포함): 지역 효과와 같은 가중(업종 매출)
  const e = DG.grp?.[reg]?.[g]?.[ri]?.[ti];
  if (e == null) return { rate: null, change: null, base: 0, parts: [] };
  if (g !== ALL) { const daily = mean(D.region_daily[reg][`${g}|${ALL}`]); return { rate: e, change: (daily * e) / 100, base: daily, parts: [] }; }
  // 지역 전체: 효과가 있는 묶음만 더한다 (효과가 없는 묶음의 매출에는 효과를 곱하지 않는다)
  const sales = (id) => D.region_daily[reg][`${id}|${ALL}`].reduce((s, y) => s + y, 0);
  const having = D.groups.filter((x) => DG.grp?.[reg]?.[x.id]?.[ri]?.[ti] != null);
  const tot = having.reduce((s, x) => s + sales(x.id), 0), daily = tot / N;
  const parts = having.map((x) => ({ b: x.id, v: (DG.grp[reg][x.id][ri][ti] * sales(x.id)) / tot }));
  return { rate: e, change: (daily * e) / 100, base: daily, parts, covered: tot / sales(ALL) };
}
function presetUnits(L, reg, sc) {
  const out = {};
  L.amounts.forEach((r) => {
    if (r.region !== reg || r.event !== sc) return;
    out[r.market_id] = { rate: r.rate, lo: r.lo, hi: r.hi, grade: r.grade, change: r.change_day / 1e4, clo: r.change_day_lo / 1e4,
      chi: r.change_day_hi / 1e4, est: r.est_daily / 1e4, nd: r.n_event_days };
  });
  return out;
}
function directUnits(L, reg) {
  const out = {};
  featuresOf(L, reg).forEach((f) => { const id = f.properties.market_id; out[id] = directUnit(reg, L.market_comp[id] || {}); });
  return out;
}
const unitValues = (unit = state.unit) => (state.mode === "preset" ? presetUnits(unitLayer(unit), state.region, state.sc) : directUnits(unitLayer(unit), state.region));
function majorityUp(vals) {   // 단위의 절반 이상이 증가로 추정되면 등급(지역 안 상대 순위)을 숨긴다
  const v = Object.values(vals).filter((x) => x.rate != null);
  const n = v.filter((x) => x.rate > 0).length;
  return { up: v.length > 0 && n * 2 >= v.length, n, total: v.length };
}
function ranked(vals, by) {
  const arr = Object.entries(vals).filter(([, v]) => v.rate != null).map(([id, v]) => ({ id, ...v }));
  const r1 = [...arr].sort((a, b) => a.rate - b.rate); r1.forEach((x, i) => (x.r1 = i + 1));
  const r2 = [...arr].sort((a, b) => a.change - b.change); r2.forEach((x, i) => (x.r2 = i + 1));
  if (by === "rate") return r1;
  if (by === "amount") return r2;
  return [...arr].sort((a, b) => (a.r1 + a.r2) / 2 - (b.r1 + b.r2) / 2 || a.r1 - b.r1);
}
function rainFlags(mm) {   // 강수 격자 값의 표시 문구 (1절)
  const out = [], t = DG.rules;
  if (mm >= t.rain_to_terms.rain_strong) out.push(`모형은 시간당 ${t.rain_to_terms.rain_strong}mm 이상 비의 세기를 구분하지 못함`);
  if (mm >= t.rain_rare_mmh) {
    const i = rIdx(mm);
    out.push(`2025년 데이터에 이 세기의 비가 거의 없음 (시간당 ${mm}mm 이상인 날: ${D.regions.map((r) => `${r} ${DG.rain_days_ge[r][i]}일`).join(", ")})`);
  }
  return out;
}
const tempFlag = (reg, t) => (t != null && t > DG.obs_max[reg] ? `모형 관측 범위 밖 — 값이 ${fmtT(DG.obs_max[reg])}에서 멈춤` : null);
function directFlags(reg) { return [tempFlag(reg, state.temp), ...rainFlags(state.rain)].filter(Boolean); }
const rainLabel = (mm) => (mm === 0 ? "비 없음" : `시간당 ${mm}mm`) + ` (${LEVEL_KR[levelOf(mm)]})`;

// ------------------------------------------------------------------ 시나리오 조작 (탭 1·2가 같은 상태를 씀)
function segBtn(k, v, t, cls = "") { return `<button data-k="${k}" data-v="${v}" class="${String(state[k]) === String(v) ? "on" : ""} ${cls}">${t}</button>`; }
function tempLabel(reg) { return state.temp == null ? `기준 기온 ${fmtT(baseTemp(reg))}` : `일최고기온 ${fmtT(state.temp)}`; }
function gridPos(t) {   // 기온 → 슬라이더 위치(0~1): 격자 칸 사이는 선형
  const g = DG.grid;
  if (t <= g[0]) return 0;
  if (t >= g[NG - 1]) return 1;
  const i = g.findIndex((x) => x > t) - 1;
  return (i + (t - g[i]) / (g[i + 1] - g[i])) / (NG - 1);
}
function recordRow() {
  return `<div class="row seg"><span class="lab">2026년 기록</span>${Object.entries(DG.records).map(([k, r]) =>
    `<button data-rec="${k}" class="${state.record === k ? "on" : ""}">${r.label}</button>`).join("")}</div>`;
}
function renderScen(el) {
  const reg = state.region;
  const ticks = [[DG.obs_max[reg], `2025년 최고 ${fmtT(DG.obs_max[reg])}`], [DG.records.yangsan_2026.temp, `양산 ${fmtT(DG.records.yangsan_2026.temp)}`]];
  const obsPos = gridPos(DG.obs_max[reg]) * 100;
  const track = `linear-gradient(90deg,#9fd3b8 0%,#9fd3b8 ${obsPos}%,#d5dae0 ${obsPos}%,#d5dae0 100%)`;
  const idx = state.temp == null ? DG.grid.reduce((bi, x, i) => (Math.abs(x - baseTemp(reg)) < Math.abs(DG.grid[bi] - baseTemp(reg)) ? i : bi), 0) : tIdx();
  const rec = state.record ? DG.records[state.record] : null;
  el.className = "scen";
  el.innerHTML = `<div class="row seg"><span class="lab">방식</span>${segBtn("mode", "preset", "프리셋")}${segBtn("mode", "direct", "직접 조정")}</div>` +
    (state.mode === "preset"
      ? `<div class="row seg"><span class="lab">시나리오</span>${D.meta.preset_order.map((s) => segBtn("sc", s, EVK[s])).join("")}</div>${recordRow()}
         <div class="hint">프리셋은 관측된 이상기상일의 모형 결과입니다. ${PRESET_ONLY}을 함께 보여 줍니다${HAS_CI ? "" : "(" + MODEL_KR + "은 95% 구간을 내지 않습니다)"}. 2026년 기록은 직접 조정 값입니다.</div>`
      : `${recordRow()}
         ${rec ? `<div class="rec-note">${rec.label}: 직접 조정 값이라 ${PRESET_ONLY}이 없습니다 (출처는 탭 5).</div>` : ""}
         <div class="row"><span class="lab">기온</span><div class="temp-box">
           <div class="slider-wrap"><input type="range" min="0" max="${NG - 1}" step="1" value="${idx}" style="background:${track}">
             <div class="ticks">${ticks.map(([t, lab]) => `<span style="left:${gridPos(t) * 100}%">${lab}</span>`).join("")}</div></div>
           <span class="temp-val ${tempFlag(reg, state.temp) ? "out" : ""}">${tempLabel(reg)}</span>
           <button class="small-btn" data-base="1">기준 기온으로</button></div></div>
         <div class="row seg"><span class="lab">1시간 강수</span>${DG.rain_grid.map((mm) => segBtn("rain", mm, mm === 0 ? "0" : `${mm}`)).join("")}<span class="hint">mm/h</span></div>
         <div class="flags">${directFlags(reg).map((f) => `<span class="out-range">${f}</span>`).join(" ")}</div>
         <div class="hint">강수는 ${rainLabel(state.rain)}로 계산합니다(${DG.rules.rain_to_terms.rain}mm 이상 = 강수일, ${DG.rules.rain_to_terms.rain_strong}mm 이상 = 강수일 + 강한 비).
           점추정만 보여 줍니다. ${PRESET_ONLY}은 프리셋에서만 제공합니다. 초록 = 2025년 관측 범위.</div>
         <div class="hint warn-line">프리셋과 계산 방식이 조금 달라 값이 약간 다를 수 있음 (프리셋 폭염 = 폭염일마다 기온 효과의 평균, 직접 조정 = 한 기온의 효과)</div>`);
  el.querySelectorAll("button[data-k]").forEach((b) => (b.onclick = () => {
    const k = b.dataset.k;
    state[k] = k === "rain" ? +b.dataset.v : b.dataset.v;
    if (k !== "mode" && k !== "sc") state.record = null;
    scenChanged(true);
  }));
  el.querySelectorAll("button[data-rec]").forEach((b) => (b.onclick = () => {
    const r = DG.records[b.dataset.rec];
    Object.assign(state, { mode: "direct", temp: r.temp === "base" ? null : r.temp, rain: r.rain_mmh, record: b.dataset.rec });
    scenChanged(true);
  }));
  const base = el.querySelector("button[data-base]");
  if (base) base.onclick = () => { state.temp = null; state.record = null; scenChanged(true); };
  const sl = el.querySelector("input[type=range]");
  if (sl) sl.oninput = () => { state.temp = DG.grid[+sl.value]; state.record = null; scenChanged(false); };
}
let rafPending = false;
function scenChanged(redraw) {   // redraw = false: 슬라이더를 끄는 중이라 조작부를 다시 그리지 않고 글자만 바꾼다
  const reg = state.region;
  ["scen1", "scen2"].forEach((id) => {
    const el = $(id);
    if (!el || !el.innerHTML) return;
    if (redraw) { renderScen(el); return; }
    const v = el.querySelector(".temp-val"), fl = el.querySelector(".flags"), s = el.querySelector("input[type=range]"), rn = el.querySelector(".rec-note");
    if (v) { v.textContent = tempLabel(reg); v.classList.toggle("out", !!tempFlag(reg, state.temp)); }
    if (fl) fl.innerHTML = directFlags(reg).map((f) => `<span class="out-range">${f}</span>`).join(" ");
    if (s && state.temp != null && +s.value !== tIdx()) s.value = tIdx();
    if (rn) rn.remove();
    el.querySelectorAll("button[data-rec]").forEach((b) => b.classList.remove("on"));
  });
  if (rafPending) return;
  rafPending = true;
  requestAnimationFrame(() => { rafPending = false; UPDATE[state.tab](); updateBanner(); });
}

// ------------------------------------------------------------------ 지도 도우미 (MapLibre, 밝은 배경지도: OpenFreeMap Positron 벡터, 키 없음)
// 배경지도를 못 불러오면 옅은 회색 바탕(BLANK)으로 바꾸고, 지역 경계와 단위는 그대로 그린다
const BASE = "https://tiles.openfreemap.org/styles/positron";
const BLANK = { version: 8, sources: {}, layers: [{ id: "bg", type: "background", paint: { "background-color": "#eef1f4" } }] };
const EMPTY = { type: "FeatureCollection", features: [] };
function regionFC(region) { return { type: "FeatureCollection", features: D.region_geo.features.filter((f) => f.properties.region === region) }; }
function unitFC(L, region, props) {
  return { type: "FeatureCollection", features: featuresOf(L, region)
    .map((f) => ({ ...f, properties: { ...f.properties, ...props(f.properties.market_id, f.properties) } })) };
}
function unitPointFC(L, region, props) {   // 상권 중심점 (구역이 작아 지역 전체 화면에서 잘 안 보이므로 점을 함께 그린다)
  return { type: "FeatureCollection", features: featuresOf(L, region)
    .map((f) => ({ type: "Feature", geometry: { type: "Point", coordinates: [f.properties.lon, f.properties.lat] },
      properties: { ...f.properties, ...props(f.properties.market_id, f.properties) } })) };
}
const DOT_R = ["interpolate", ["linear"], ["sqrt", ["get", "est_daily_manwon"]], 0, 3, 300, 15];
function viewBox(r, unit = "market") {   // 지도 범위: 상권 단위면 상권이 있는 곳에 맞춘다 (춘천은 시 면적이 넓고 상권이 도심에 모여 있다), 행정동이면 행정동 전체
  const b = [180, 90, -180, -90];
  const walk = (c) => (typeof c[0] === "number" ? (b[0] = Math.min(b[0], c[0]), b[1] = Math.min(b[1], c[1]), b[2] = Math.max(b[2], c[0]), b[3] = Math.max(b[3], c[1])) : c.forEach(walk));
  featuresOf(unitLayer(unit), r).forEach((f) => walk(f.geometry.coordinates));
  const bb = b[0] < b[2] ? b : D.bounds[r], dx = (bb[2] - bb[0]) * 0.08, dy = (bb[3] - bb[1]) * 0.08;
  return [[bb[0] - dx, bb[1] - dy], [bb[2] + dx, bb[3] + dy]];
}
function fit(map) {
  const unit = map.unitOf ? map.unitOf() : "market";
  map.fitKey = state.region + "|" + unit;
  map.fitBounds(viewBox(state.region, unit), { padding: 24, duration: 0 });
}
function makeMap(id, onReady, unitOf = null) {
  const map = new maplibregl.Map({ container: id, style: BASE, bounds: viewBox(state.region, unitOf ? unitOf() : "market"), fitBoundsOptions: { padding: 24 },
    attributionControl: { compact: true } });
  map.unitOf = unitOf;
  map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "top-right");
  map.addControl(new maplibregl.ScaleControl({ maxWidth: 120, unit: "metric" }), "bottom-right");   // 축척 막대: 확대·축소하면 저절로 바뀐다
  stationZoom(map);
  const tryReady = () => {   // 배경지도 타일을 다 받기 전이라도 지도 설정이 준비되면 곧바로 우리 층을 올린다
    if (map.ready) return;
    try { map.addSource("region", { type: "geojson", data: regionFC(state.region) }); } catch (e) { return; }
    map.addLayer({ id: "region-line", type: "line", source: "region", paint: { "line-color": "#445", "line-width": 1.5, "line-dasharray": [2, 1] } });
    map.ready = true;
    onReady(map);
    drawStations(map, stationsOf(state.region));
  };
  map.on("styledata", tryReady);
  map.on("load", tryReady);
  map.on("error", () => { if (!map.ready && !map.fallback) { map.fallback = true; map.setStyle(BLANK); } });
  return map;
}
function setRegionLayers(map) {
  if (!map || !map.ready) return;
  map.getSource("region").setData(regionFC(state.region));
  if (map.getSource("stores")) map.getSource("stores").setData(storesFC(state.region));
  drawStations(map, stationsOf(state.region));
  if (!map.syncFollower) fit(map);
}
function stationsOf(region) { return state.showStations ? (D.stations || {})[region] || [] : []; }   // 탭 1~4 지도의 역 (공식 데이터셋 15)
function clickable(map, layers, onPick, onEmpty) {
  layers.forEach((layer) => {
    map.on("click", layer, (e) => { if (e.defaultPrevented) return; e.preventDefault(); onPick(e.features[0].properties.market_id); });
    map.on("mouseenter", layer, () => (map.getCanvas().style.cursor = "pointer"));
    map.on("mouseleave", layer, () => (map.getCanvas().style.cursor = ""));
  });
  map.on("click", (e) => {
    if (e.defaultPrevented) return;
    const ls = layers.filter((l) => map.getLayer(l) && map.getLayoutProperty(l, "visibility") !== "none");
    if (!map.queryRenderedFeatures(e.point, { layers: ls }).length && onEmpty) onEmpty();
  });
}
function legend(el, M, lab, fmt = fmtPct) {
  el.innerHTML = `${lab}<br><span style="display:inline-block;width:160px;height:10px;background:linear-gradient(90deg,${divColor(-M, M)},${divColor(0, M)},${divColor(M, M)});vertical-align:middle"></span>
    <span style="margin-left:6px">${fmt(-M)} · 0 · ${fmt(M)}</span><br><span style="color:#8a939d">회색 = 추정 불가</span>`;
}
function addUnitLayers(map, withStores) {   // 단위 면(2D)·기둥(3D)·중심점 층
  map.addSource("u", { type: "geojson", data: EMPTY });
  map.addLayer({ id: "u-fill", type: "fill", source: "u", paint: { "fill-color": ["coalesce", ["get", "color"], "#ccc"], "fill-opacity": 0.82 } });
  map.addLayer({ id: "u-line", type: "line", source: "u", paint: { "line-color": "#333", "line-width": 0.5 } });
  map.addLayer({ id: "u-ext", type: "fill-extrusion", source: "u", layout: { visibility: "none" },
    paint: { "fill-extrusion-color": ["coalesce", ["get", "color"], "#ccc"], "fill-extrusion-height": ["get", "h"], "fill-extrusion-opacity": 0.9 } });
  map.addSource("upt", { type: "geojson", data: EMPTY });
  map.addLayer({ id: "u-dot", type: "circle", source: "upt", paint: { "circle-radius": DOT_R, "circle-color": ["coalesce", ["get", "color"], "#ccc"],
    "circle-opacity": 0.9, "circle-stroke-color": "#333", "circle-stroke-width": 0.6 } });
  if (withStores) addStores(map, "u-dot");
}
function drawUnits(map, L, reg, unit, view3d, props, sel = null) {
  if (!map || !map.ready) return;
  map.getSource("u").setData(unitFC(L, reg, props));
  map.getSource("upt").setData(unit === "market" ? unitPointFC(L, reg, props) : EMPTY);
  map.setLayoutProperty("u-fill", "visibility", view3d ? "none" : "visible");
  map.setLayoutProperty("u-ext", "visibility", view3d ? "visible" : "none");
  map.setLayoutProperty("u-dot", "visibility", view3d || unit !== "market" ? "none" : "visible");
  map.setPaintProperty("u-line", "line-width", ["case", ["==", ["get", "market_id"], sel || ""], 2.5, 0.5]);
  map.setPaintProperty("u-dot", "circle-stroke-width", ["case", ["==", ["get", "market_id"], sel || ""], 2.5, 0.6]);
  if (!map.syncFollower && map.fitKey !== reg + "|" + unit) fit(map);
  if (!map.syncFollower && (map.getPitch() > 1) !== view3d) map.easeTo({ pitch: view3d ? 55 : 0, duration: 400 });
}

// ------------------------------------------------------------------ 점포 점 (확인용): 상가정보 main_snapshot의 모든 점포
// t = 2: 상권 계산에 센 생활밀착 점포, 상권 안 / 1: 센 점포, 상권 밖 / 0: 세지 않는 점포 (상권 안팎은 지금 상권 정의 기준)
const STORE_COLOR = { 2: "#1b7f4b", 1: "#e67e22", 0: "#9aa5b1" };
const storeCache = {};
function storesFC(region) {
  const key = state.set + "|" + region;
  if (storeCache[key]) return storeCache[key];
  const s = D.stores[region], t = marketLayer().stores_t[region], feats = new Array(t.length);
  for (let i = 0; i < t.length; i++) feats[i] = { type: "Feature", geometry: { type: "Point", coordinates: [s.lon[i] / 1e5, s.lat[i] / 1e5] }, properties: { t: t[i] } };
  return (storeCache[key] = { type: "FeatureCollection", features: feats });
}
function storeFilter() {
  const ts = [...(state.showStores.target ? [2, 1] : []), ...(state.showStores.other ? [0] : [])];
  return ["in", ["get", "t"], ["literal", ts]];
}
function addStores(map, beforeId) {
  map.addSource("stores", { type: "geojson", data: storesFC(state.region) });
  map.addLayer({ id: "stores", type: "circle", source: "stores", filter: storeFilter(),
    paint: { "circle-radius": ["interpolate", ["linear"], ["zoom"], 11, 1, 14, 2.2, 17, 4],
      "circle-color": ["match", ["get", "t"], 2, STORE_COLOR[2], 1, STORE_COLOR[1], STORE_COLOR[0]], "circle-opacity": 0.8 } }, beforeId);
}
const storeControls = [];
function storeControl(wrapId) {   // 지도 왼쪽 위 체크박스. 모든 지도에서 같은 선택을 쓴다
  const el = document.createElement("div");
  el.className = "store-ctl";
  $(wrapId).appendChild(el);
  const draw = () => {
    const c = marketLayer().store_counts[state.region] || {};
    const n = (k) => (c[k] || 0).toLocaleString("ko-KR");
    el.innerHTML = `<b>점포 보기</b> <small>(상가정보 ${D.meta.snapshot.slice(0, 4)}년 ${+D.meta.snapshot.slice(4)}월)</small><br>
      <label><input type="checkbox" data-k="target" ${state.showStores.target ? "checked" : ""}> 생활밀착 점포 (배분에 센 점포)</label><br>
      <span class="ind"><span class="dot" style="background:${STORE_COLOR[2]}"></span>상권 안 ${n(2)}개
      <span class="dot" style="background:${STORE_COLOR[1]}"></span>상권 밖 ${n(1)}개</span><br>
      <label><input type="checkbox" data-k="other" ${state.showStores.other ? "checked" : ""}> <span class="dot" style="background:${STORE_COLOR[0]}"></span>그 밖의 점포 ${n(0)}개</label><br>
      <label><input type="checkbox" data-k="stations" ${state.showStations ? "checked" : ""}> <span class="stn-sw"></span>지하철·철도역 ${((D.stations || {})[state.region] || []).length}곳</label>`;
    el.querySelectorAll("input").forEach((i) => (i.onchange = () => {
      if (i.dataset.k === "stations") {
        state.showStations = i.checked;
        Object.values(maps).forEach((m) => { if (m.ready) drawStations(m, stationsOf(state.region)); });
        storeControls.forEach((f) => f());
        return;
      }
      state.showStores[i.dataset.k] = i.checked;
      Object.values(maps).forEach((m) => { if (m.ready && m.getLayer("stores")) m.setFilter("stores", storeFilter()); });
      storeControls.forEach((f) => f());
    }));
  };
  storeControls.push(draw);
  draw();
}

// ------------------------------------------------------------------ 탭 1. 지원 대상 찾기 (정책 담당자)
function renderView1() {
  $("view1").innerHTML = `<div class="seg"><span class="lab">단위</span>${segBtn("unit", "market", "상권")}${segBtn("unit", "dong", "행정동")}</div>
    <div class="seg"><span class="lab">지표</span>${segBtn("metric", "rate", "변화율")}${segBtn("metric", "amount", "하루 변화 금액")}</div>
    <div class="seg"><span class="lab">보기</span>${segBtn("view3d", "false", "2D")}${segBtn("view3d", "true", "3D")}</div>`;
  $("view1").querySelectorAll("button[data-k]").forEach((b) => (b.onclick = () => {
    const k = b.dataset.k;
    state[k] = k === "view3d" ? b.dataset.v === "true" : b.dataset.v;
    if (k === "unit") state.sel1 = null;
    renderView1(); update1(); setHash();
  }));
}
function init1() {
  renderScen($("scen1"));
  renderView1();
  $("rank1By").innerHTML = [["rate", "감소율"], ["amount", "하루 감소 금액"], ["avg", "두 순위의 평균"]]
    .map(([v, t]) => `<option value="${v}" ${v === state.rankBy ? "selected" : ""}>${t}</option>`).join("");
  $("rank1By").onchange = (e) => { state.rankBy = e.target.value; update1(); };
  storeControl("wrap1");
  maps.m1 = makeMap("map1", (map) => {
    addUnitLayers(map, true);
    clickable(map, ["u-fill", "u-dot", "u-ext"], (id) => { state.sel1 = id; update1(); setHash(); }, () => { state.sel1 = null; update1(); setHash(); });
    update1();
  }, () => state.unit);
  update1();
}
function update1() {
  const reg = state.region, L = unitLayer(), vals = unitValues(), preset = state.mode === "preset";
  const V = Object.values(vals).filter((v) => v.rate != null);
  const Mr = Math.max(...V.map((v) => Math.abs(v.rate)), 1e-9);
  const Ma = Math.max(...V.map((v) => Math.abs(v.change)), 1e-9);
  const colorOf = (v) => (!v || v.rate == null ? null : (!state.view3d && state.metric === "amount" ? divColor(v.change, Ma) : divColor(v.rate, Mr)));
  drawUnits(maps.m1, L, reg, state.unit, state.view3d,
    (id) => ({ color: colorOf(vals[id]), h: vals[id] && vals[id].change != null ? (Math.abs(vals[id].change) / Ma) * 900 + 5 : 0 }), state.sel1);
  const what = preset ? EVK[state.sc] : `${tempLabel(reg)} · ${rainLabel(state.rain)}`;
  const unitKr = state.unit === "dong" ? "행정동" : "상권";
  if (state.view3d) legend($("legend1"), Mr, `${reg} ${unitKr} ${what} 변화율 (색, 추정) · 높이 = 하루 변화 금액의 크기`);
  else if (state.metric === "amount") legend($("legend1"), Ma, `${reg} ${unitKr} ${what} 하루 변화 금액 (추정, 빨강 = 감소)`, (v) => fmtWon(v));
  else legend($("legend1"), Mr, `${reg} ${unitKr} ${what} 매출 변화율 (추정, 빨강 = 감소)`);
  const mu = majorityUp(vals);
  const notes = [];
  if (mu.up) notes.push(`${reg}은 ${unitKr} ${mu.total}개 중 ${mu.n === mu.total ? "모든 단위" : mu.n + "개"}에서 매출이 <b>늘어나는</b> 추정입니다. 등급은 지역 안 상대 순위라 늘어나는 곳도 1등급이 될 수 있어, 등급 대신 변화율만 봅니다. 순위표의 앞쪽은 덜 늘거나 줄어드는 곳입니다.`);
  if (!preset && state.temp == null && state.rain === 0) notes.push("기준 기온·강수 없음이라 모든 단위의 변화가 0입니다. 기온을 움직이거나 강수를 고르세요.");
  if (!preset) directFlags(reg).forEach((f) => notes.push(f));
  if (preset && state.sc === "rain_with_strong") notes.push(`강한 비(1시간 15mm 이상)가 온 날이 ${reg} ${D.region_box[reg].rain_with_strong.n_event_days}일뿐이라 흔들림이 큽니다.`);
  $("note1").innerHTML = notes.join("<br>");
  $("note1").classList.toggle("on", notes.length > 0);
  detail1(vals, mu.up);
  const by = state.rankBy;
  $("rank1By").value = by;
  const list = ranked(vals, by).slice(0, 15);
  $("rank1Title").textContent = (by === "rate" ? "감소율이 큰 순" : by === "amount" ? "하루 감소 금액이 큰 순" : "두 순위(감소율·금액)의 평균이 앞선 순") + ` (${unitKr} 상위 15)`;
  $("rank1").innerHTML = list.map((v) => `<div class="row ${v.id === state.sel1 ? "sel" : ""}" data-id="${v.id}"><span>${unitName(v.id)}</span>
    <span class="v">${fmtPct(v.rate)}${preset && HAS_CI ? ` <small>(${fmtRange(v.lo, v.hi)})</small>` : ""} · ${fmtWon(v.change)}${preset && !mu.up ? ` · ${v.grade}등급` : ""}</span></div>`).join("")
    || `<div class="hint">추정할 수 있는 단위가 없습니다.</div>`;
  $("rank1").querySelectorAll(".row").forEach((el) => (el.onclick = () => { state.sel1 = el.dataset.id; update1(); setHash(); }));
  $("foot1").innerHTML = `${unitKr} 변화율(%) = Σ(업종 묶음 추정 매출 비중 × 연령 비중 × 묶음·연령별 효과). 효과는 ${preset ? `관측된 이상기상일에서 낸 ${MODEL_KR}의 효과` :
    `${MODEL_KR}의 기온 효과(그 기온 vs 기준 기온)와 강수 단계의 효과(그 단계 날들의 평균)를 더한 값 (지역 × 분석 업종 칸, 프리셋과 같은 기준 기온·가중)`}이고, 하루 변화 금액 = 7~12월 하루 평균 추정 매출 × 변화율입니다.
    ${unitKr} 사이 차이는 업종 구성 차이에서 나오고(팀 모형의 효과는 연령대마다 같습니다), ${unitKr} 안에서 관측한 변화가 아닙니다. 팀 모형의 분석 업종 13개에 없는 업종 묶음은 효과가 없어 변화율 계산에서 뺍니다. 금액은 신한카드 결제 기준이고 배분할 수 있는 매출 기준입니다(짝이 되는 점포가 없는 7개 업종 제외).
    ${state.unit === "dong" ? "행정동 값은 상권 결과를 합친 값이 아니라 행정동 안 모든 생활밀착 점포로 따로 배분한 값입니다." : ""}
    ${preset ? (HAS_CI ? "하루 변화 금액 범위 = 감소율 95% 구간 × 점포당 매출 변동 폭(강남 행정동 비교)."
      : "하루 변화 금액 범위 = 점포당 매출 변동 폭(강남 행정동 비교)만 반영합니다. 이 결과에는 감소율의 95% 구간이 없어 감소율의 불확실성은 범위에 들어 있지 않습니다.") : ""}`;
}
function composition(L, id) {
  const comp = L.market_comp[id] || {};
  const est = Object.entries(comp).map(([b, c]) => ({ name: GNAME[b] || b, v: c.est })).sort((p, q) => q.v - p.v);
  const tot = est.reduce((s, x) => s + x.v, 0);
  const ages = L.market_age[id] || {};
  return `<h4>업종 구성 (추정 매출 비중, 상위 6)</h4>` + bars(est.slice(0, 6).map((x) => ({ name: x.name, v: (x.v / tot) * 100 })), { color: "#6aa88a", fmt: (v) => v.toFixed(0) + "%" }) +
    `<details><summary>연령 구성 (유동인구로 보정한 매출 비중, 20대 이상)</summary>` +
    bars(D.ages.map((a) => ({ name: a, v: (ages[a] || 0) * 100 })), { color: "#8a9bb0", fmt: (v) => v.toFixed(0) + "%" }) + `</details>`;
}
const partBars = (parts) => bars(parts.map((p) => ({ name: GNAME[p.b] || p.b, v: p.v })).sort((p, q) => Math.abs(q.v) - Math.abs(p.v)).slice(0, 6),
  { fmt: (x) => (x > 0 ? "+" : "") + x.toFixed(2) });
function detail1(vals, up) {
  const reg = state.region, L = unitLayer(), preset = state.mode === "preset";
  const id = state.sel1 && vals[state.sel1] ? state.sel1 : null;
  const badge = $("detail1Badge");
  const dflags = preset ? "" : directFlags(reg).map((f) => `<div class="out-range">${f}</div>`).join("");
  if (!id) {
    $("detail1Title").textContent = `${reg} 전체`;
    if (preset) {
      const b = D.region_box[reg][state.sc];
      badge.textContent = "지역: 실제 매출 × 추정 효과"; badge.className = "badge";
      $("detail1").innerHTML = `<div class="big">${EVK[state.sc]} 하루 매출 변화 <b>약 ${fmtWon(b.change_day_manwon)}</b> (${fmtPct(b.effect)}${HAS_CI ? `, 95% 구간 ${fmtRange(b.lo, b.hi)}` : ""})<br>
        <small>효과가 있는 업종 묶음의 하루 평균 매출 ${fmtWon(b.daily_manwon, false)} 기준 (${reg} 분석 업종 매출의 ${b.covered_share_pct}%) · 관측 기간 ${EVK[state.sc]} ${b.n_event_days}일</small></div>
        <div class="foot">지도나 순위표에서 단위를 고르면 단위 추정으로 바뀝니다.</div>`;
    } else {
      const r = directRegion(reg);
      badge.textContent = "지역 · 점추정"; badge.className = "badge";
      $("detail1").innerHTML = `<div class="big">${tempLabel(reg)} · ${rainLabel(state.rain)}: 매출 변화 <b>${fmtPct(r.rate)}</b>, 하루 <b>${fmtWon(r.change)}</b><br>
        <small>효과가 있는 업종 묶음의 하루 평균 매출 ${fmtWon(r.base, false)} 기준${r.covered ? ` (${reg} 분석 업종 매출의 ${(r.covered * 100).toFixed(1)}%)` : ""}</small></div>${dflags}
        <h4>업종 묶음별 기여 (%p, 크기 순 6)</h4>` + partBars(r.parts) +
        `<div class="foot">${PRESET_ONLY}은 프리셋에서만 제공합니다.</div>`;
    }
    return;
  }
  const v = vals[id], f = findFeature(id).properties;
  badge.textContent = "추정"; badge.className = "badge est";
  $("detail1Title").textContent = `${unitName(id)} · 생활밀착 점포 ${f.n_store}개`;
  const med = quantile(Object.values(vals).map((x) => x.rate).filter((x) => x != null).sort((p, q) => p - q), 0.5);
  if (v.rate == null) { $("detail1").innerHTML = `<div class="hint">추정 불가: 이 단위의 업종 묶음에 효과가 없습니다.</div>` + composition(L, id); return; }
  if (preset) {
    const con = L.contrib.filter((x) => x.market_id === id && x.event === state.sc).map((x) => ({ b: x.bundle, v: x.contrib }));
    $("detail1").innerHTML = `<div class="big">${EVK[state.sc]} 매출 변화율 <b>${fmtPct(v.rate)}</b>${HAS_CI ? ` (95% 구간 ${fmtRange(v.lo, v.hi)})` : ""}` +
      (up ? "" : ` · <b>${v.grade}등급</b>/${D.meta.grades}`) + `<br>하루 변화 약 <b>${fmtWon(v.change)}</b> (범위 ${fmtWonRange(v.clo, v.chi)})<br>
      <small>${reg} ${state.unit === "dong" ? "행정동" : "상권"} 중앙값 ${fmtPct(med)}</small></div>
      <h4>업종 묶음별 기여 (%p, 크기 순 6)</h4>` + partBars(con) + composition(L, id);
  } else {
    $("detail1").innerHTML = `<div class="big">${tempLabel(reg)} · ${rainLabel(state.rain)}: 매출 변화율 <b>${fmtPct(v.rate)}</b>, 하루 <b>${fmtWon(v.change)}</b><br>
      <small>7~12월 하루 평균 추정 매출 ${fmtWon(v.base, false)} · ${reg} 중앙값 ${fmtPct(med)} · ${PRESET_ONLY}은 프리셋에서만 제공</small></div>${dflags}
      <h4>업종 묶음별 기여 (%p, 크기 순 6, 지금 조작 값으로 다시 계산)</h4>` + partBars(v.parts) + composition(L, id);
  }
}

// ------------------------------------------------------------------ 탭 2. 우리 상권 (소상공인)
function series1(reg, m, g, a) {   // 매출선 (만 원): 지역 일별 × 상권의 몫 × 연령 보정 계수
  if (!m) return D.region_daily[reg][`${g}|${a}`] || new Array(N).fill(0);
  const comp = marketLayer().market_comp[m] || {};
  const bs = g === ALL ? Object.keys(comp) : comp[g] ? [g] : [];
  const out = new Array(N).fill(0);
  for (const b of bs) {
    const c = comp[b], base = D.region_daily[reg][`${b}|${a}`];
    if (!base) continue;
    const f = c.share * (a === ALL ? 1 : (c.k[a] ?? 0));
    for (let i = 0; i < N; i++) out[i] += base[i] * f;
  }
  return out;
}
function bands(reg, keys = ["humid", "rain", "heat"]) {
  const w = D.weather[reg], out = [];
  const col = { humid: "rgba(154,165,177,.18)", rain: "rgba(44,127,184,.22)", heat: "rgba(215,48,31,.22)" };
  keys.forEach((key) => {
    let i = 0;
    while (i < N) {
      if (!w[key][i]) { i++; continue; }
      let j = i; while (j + 1 < N && w[key][j + 1]) j++;
      out.push([{ xAxis: D.days[i], itemStyle: { color: col[key] } }, { xAxis: nextDay(D.days[j]) }]);
      i = j + 1;
    }
  });
  return out;
}
function fillSelect(el, items, val) {
  el.innerHTML = items.map(([v, t, dis]) => `<option value="${v}" ${dis ? "disabled" : ""} ${v === val ? "selected" : ""}>${t}</option>`).join("");
}
function fillFilters2() {
  const ms = featuresOf(marketLayer(), state.region).sort((a, b) => Number(a.properties.label) - Number(b.properties.label));
  fillSelect($("f2Market"), [["", `${state.region} 전체 (실제)`], ...ms.map((f) => [f.properties.market_id, `${unitName(f.properties.market_id)} · 점포 ${f.properties.n_store}개 (추정)`])], state.m2 || "");
  const comp = state.m2 ? marketLayer().market_comp[state.m2] : null;
  fillSelect($("f2Group"), [[ALL, "전체 업종"], ...D.groups.map((g) => [g.id, g.name, comp && !comp[g.id]])], state.g2);
  fillSelect($("f2Age"), [[ALL, "전체 (10대 포함)"], ...D.ages.map((a) => [a, a])], state.a2);
}
function init2() {
  fillFilters2();
  $("f2Market").onchange = (e) => { state.m2 = e.target.value || null; const c = state.m2 ? marketLayer().market_comp[state.m2] : null; if (c && state.g2 !== ALL && !c[state.g2]) state.g2 = ALL; update2(); setHash(); };
  $("f2Group").onchange = (e) => { state.g2 = e.target.value; update2(); };
  $("f2Age").onchange = (e) => { state.a2 = e.target.value; update2(); };
  renderScen($("scen2"));
  storeControl("wrap2");
  charts.c2 = echarts.init($("chart2"));
  maps.m2 = makeMap("map2", (map) => {
    map.addSource("mk", { type: "geojson", data: EMPTY });
    map.addLayer({ id: "mk-fill", type: "fill", source: "mk", paint: { "fill-color": "#6aa88a", "fill-opacity": 0.45 } });
    map.addLayer({ id: "mk-line", type: "line", source: "mk", paint: { "line-color": "#2d5d46", "line-width": 0.8 } });
    map.addLayer({ id: "mk-sel", type: "fill", source: "mk", paint: { "fill-color": "#1f8a5b", "fill-opacity": 0.85 }, filter: ["==", ["get", "market_id"], ""] });
    map.addSource("mkpt", { type: "geojson", data: EMPTY });
    map.addLayer({ id: "mk-dot", type: "circle", source: "mkpt", paint: { "circle-radius": DOT_R, "circle-color": "#6aa88a", "circle-opacity": 0.55,
      "circle-stroke-color": "#2d5d46", "circle-stroke-width": 0.8 } });
    addStores(map, "mk-dot");
    clickable(map, ["mk-fill", "mk-dot"], (id) => { state.m2 = id; if (state.g2 !== ALL && !marketLayer().market_comp[id][state.g2]) state.g2 = ALL; update2(); setHash(); },
      () => { state.m2 = null; update2(); setHash(); });
    update2();
  });
  update2();
}
function preset2Row(sc) {
  const reg = state.region, m = state.m2, g = state.g2;
  if (m) {
    if (g === ALL) {
      const r = marketLayer().amounts.find((x) => x.market_id === m && x.event === sc);
      return r ? { rate: r.rate, lo: r.lo, hi: r.hi, chg: r.change_day / 1e4, clo: r.change_day_lo / 1e4, chi: r.change_day_hi / 1e4 } : null;
    }
    const a = marketLayer().bundle_rates?.[m]?.[g]?.[sc];
    return a ? { rate: a[0], lo: a[1], hi: a[2], chg: a[3], clo: a[4], chi: a[5] } : null;
  }
  if (g === ALL) {
    const b = D.region_box[reg][sc];
    const noCi = b.lo == null || b.hi == null;   // 구간이 없으면 범위도 없다 (null을 숫자로 계산하면 0이 되므로 따로 둔다)
    return { rate: b.effect, lo: b.lo, hi: b.hi, chg: b.change_day_manwon, clo: noCi ? null : Math.min(b.change_day_lo_manwon, b.change_day_hi_manwon),
      chi: noCi ? null : Math.max(b.change_day_lo_manwon, b.change_day_hi_manwon) };
  }
  const f = D.filter_effects.find((r) => r.region === reg && r.group === g && r.age === ALL && r.event === sc);
  if (!f) return null;
  const daily = mean(D.region_daily[reg][`${g}|${ALL}`]);
  return { rate: f.effect, lo: f.lo, hi: f.hi, chg: (daily * f.effect) / 100, clo: f.lo == null ? null : (daily * f.lo) / 100, chi: f.hi == null ? null : (daily * f.hi) / 100 };
}
function direct2Value(ti = tIdx(), ri = rIdx()) {   // 탭 2의 고른 상권·묶음에 대한 직접 조정 값
  const reg = state.region, m = state.m2, g = state.g2;
  if (m) {
    const comp = marketLayer().market_comp[m] || {};
    return g === ALL ? directUnit(reg, comp, null, ti, ri) : comp[g] ? directUnit(reg, comp, g, ti, ri) : null;
  }
  return directRegion(reg, g, ti, ri);
}
function direct2() {
  const reg = state.region, r = direct2Value();
  const fl = directFlags(reg).map((f) => `<div class="out-range">${f}</div>`).join("");
  if (!r || r.rate == null) return `<div class="hint">추정 불가: 이 업종 묶음은 ${NO_EFFECT}(비워 둠).</div>`;
  return `${tempLabel(reg)} · ${rainLabel(state.rain)}: 매출 변화율 <b>${fmtPct(r.rate)}</b>, 하루 변화 <b>${fmtWon(r.change)}</b>
    <br><small>${state.m2 ? "7~12월 하루 평균 추정 매출" : state.g2 === ALL ? "효과가 있는 업종 묶음의 하루 평균 매출" : "지역 하루 평균 매출"} ${fmtWon(r.base, false)} 기준</small>${fl}`;
}
function cards2() {
  const reg = state.region, m = state.m2, g = state.g2;
  let ids, head = "";
  if (g !== ALL) ids = [g];
  else if (m) {
    ids = Object.entries(marketLayer().market_comp[m] || {}).sort((a, b) => b[1].est - a[1].est).slice(0, 3).map(([b]) => b);
    head = "업종 묶음을 고르면 그 묶음의 카드를 봅니다. 지금은 이 상권의 추정 매출이 큰 묶음 3개입니다.";
  } else {
    ids = D.groups.map((x) => [x.id, mean(D.region_daily[reg][`${x.id}|${ALL}`] || [0])]).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([b]) => b);
    head = `업종 묶음을 고르면 그 묶음의 카드를 봅니다. 지금은 ${reg} 매출이 큰 묶음 3개입니다.`;
  }
  const byId = Object.fromEntries(D.response_cards.map((c) => [c.industry_group, c]));
  return (head ? `<div class="hint">${head}</div>` : "") + ids.map((id) => {
    const c = byId[id] || { title: GNAME[id] || id, text: "", status: "placeholder" };
    const todo = c.status === "placeholder";
    return `<div class="rcard"><div class="rt"><span>${c.title || GNAME[id] || id}</span>${todo ? `<span class="badge todo">문구 작성 전</span>` : ""}</div>
      <div class="rx">${todo ? "문구 작성 전" : c.text}</div></div>`;
  }).join("");
}
function update2() {
  fillFilters2();
  const reg = state.region, m = state.m2, g = state.g2, a = state.a2, L = marketLayer();
  const map = maps.m2;
  if (map && map.ready) {
    map.getSource("mk").setData(unitFC(L, reg, () => ({})));
    map.getSource("mkpt").setData(unitPointFC(L, reg, () => ({})));
    map.setFilter("mk-sel", ["==", ["get", "market_id"], m || ""]);
    map.setPaintProperty("mk-dot", "circle-color", ["case", ["==", ["get", "market_id"], m || ""], "#1f8a5b", "#6aa88a"]);
    map.setPaintProperty("mk-dot", "circle-opacity", ["case", ["==", ["get", "market_id"], m || ""], 0.95, 0.55]);
  }
  const who = `${m ? unitName(m) : reg + " 전체"} · ${g === ALL ? "전체 업종" : GNAME[g]}`;
  $("p2Title").textContent = `시나리오별 예상 변화: ${who}`;
  $("p2Badge").textContent = m ? "추정" : "지역: 실제 매출 × 추정 효과";
  $("p2Badge").className = "badge" + (m ? " est" : "");
  const rows = D.meta.preset_order.map((sc) => ({ sc: EVK[sc], r: preset2Row(sc), ci: true }));
  Object.values(DG.records).forEach((rec) => {   // 2026년 기록 프리셋: 직접 조정 값 (구간 없음)
    const r = direct2Value(rec.temp === "base" ? NG : tIdx(rec.temp), rIdx(rec.rain_mmh));
    rows.push({ sc: rec.label, r: r && r.rate != null ? { rate: r.rate, chg: r.change } : null, ci: false });
  });
  $("preset2").innerHTML = table(rows, [
    { k: "sc", label: "시나리오" },
    { k: "r", label: HAS_CI ? "변화율 (95% 구간)" : "변화율", num: true, f: (r, row) => (r ? `${fmtPct(r.rate)}${HAS_CI ? ` <small>(${row.ci ? fmtRange(r.lo, r.hi) : "구간 없음"})</small>` : ""}` : `<span class="na">추정 불가</span>`) },
    { k: "r", label: "하루 변화 (범위)", num: true, f: (r, row) => (r ? `${fmtWon(r.chg)} <small>(${!row.ci ? "직접 조정 값" : r.clo == null || r.chi == null ? "범위 없음" : fmtWonRange(r.clo, r.chi)})</small>` : "–") }]) +
    `<div class="foot">${m ? `상권 값은 지역 매출과 효과를 상권의 업종·연령 구성으로 나눈 추정입니다. 범위 = ${HAS_CI ? "95% 구간 × " : ""}점포당 매출 변동 폭${HAS_CI ? "" : "(팀 모형은 95% 구간을 내지 않습니다)"}.`
      : `지역 값: 효과가 있는 업종 묶음의 하루 평균 실제 매출 × ${MODEL_KR} 효과. ${HAS_CI ? "범위 = 95% 구간." : "팀 모형은 95% 구간을 내지 않아 범위가 없습니다."}`}
      "추정 불가"로 나오는 업종 묶음은 ${NO_EFFECT}. 2026년 기록 두 줄은 직접 조정 값이라 ${PRESET_ONLY}이 없습니다.</div>`;
  $("direct2").innerHTML = direct2();
  const s = series1(reg, m, g, a);
  $("c2Title").textContent = `매출 추이: ${who} · ${a === ALL ? "전체 연령" : a}`;
  $("c2Badge").textContent = m ? "추정" : "실제 · 신한카드 결제 기준";
  $("c2Badge").className = "badge" + (m ? " est" : "");
  charts.c2.setOption({
    grid: { left: 52, right: 12, top: 18, bottom: 28 },
    tooltip: { trigger: "axis", valueFormatter: (v) => (v == null ? "–" : v.toFixed(2) + "억 원") },
    xAxis: { type: "time" }, yAxis: { type: "value", name: "억 원", nameGap: 8, scale: true },
    series: [{ type: "line", name: m ? "추정 매출" : "실제 매출", showSymbol: false, lineStyle: { width: 1.3, color: "#1f5f8b" },
      data: s.map((v, i) => [D.days[i], v / 1e4]), markArea: { silent: true, data: bands(reg) } }],
  }, true);
  $("cards2").innerHTML = cards2();
}

// ------------------------------------------------------------------ 탭 3. 날씨와 매출의 관계 (심사위원)
function init3() {
  fillSelect($("f3Group"), [[ALL, "전체 (분석 업종 모두)"], ...D.groups.map((g) => [g.id, g.name])], state.g3);
  $("f3Group").onchange = (e) => { state.g3 = e.target.value; update3(); };
  charts.c3a = echarts.init($("chart3a"));
  charts.c3b = echarts.init($("chart3b"));
  charts.c3c = echarts.init($("chart3c"));
  charts.c3c.getZr().on("click", (ev) => {   // 184일 선에서 날짜를 누르면 날짜로 보기(탭 4)가 그 날짜로 열린다
    const p = [ev.offsetX, ev.offsetY];
    if (!charts.c3c.containPixel("grid", p)) return;
    const x = charts.c3c.convertFromPixel({ seriesIndex: 0 }, p)[0];
    const d = ymd(new Date(x + 12 * 3600e3));   // 가장 가까운 날짜
    const i = D.days.indexOf(d) >= 0 ? D.days.indexOf(d) : D.days.findIndex((s) => s >= d);
    if (i >= 0) { state.day4 = i; showTab("t4"); }
  });
  update3();
}
function update3() {
  const g = state.g3, grid = CV.grid, series = [], missing = [];
  $("f3Group").value = g;
  const lo = DG.grid[0], hi = TMAX;
  const idx = grid.map((t, i) => [t, i]).filter(([t]) => t >= lo && t <= hi);
  D.regions.forEach((reg, ri) => {
    const arr = CV.band?.[reg]?.[g];
    if (!arr) { missing.push(reg); return; }
    const col = REG_COLOR[ri], om = CV.obs_max[reg];
    const val = (i, k) => (arr[i][k] == null ? null : (arr[i][k] - 1) * 100);
    const band = idx.map(([t, i]) => [t, val(i, 1), val(i, 2)]).filter((x) => x[1] != null && x[2] != null);
    series.push({ type: "custom", name: `${reg} 95% 구간`, silent: true, z: 1, data: [[0]], tooltip: { show: false },
      renderItem: (params, api) => {
        if (params.dataIndex !== 0 || !band.length) return null;
        const pts = band.map((x) => api.coord([x[0], x[2]])).concat(band.slice().reverse().map((x) => api.coord([x[0], x[1]])));
        return { type: "polygon", shape: { points: pts }, style: { fill: col, opacity: 0.15 } };
      } });
    series.push({ type: "line", name: reg, data: idx.map(([t, i]) => [t, t <= om + 1e-9 ? val(i, 0) : null]), lineStyle: { color: col, width: 2 }, itemStyle: { color: col },
      symbolSize: 4, z: 3, markLine: { symbol: "none", silent: true, lineStyle: { color: col, type: "dotted" },
        label: { formatter: `${reg} 기준 ${fmtT(CV.base_temp[reg])}`, fontSize: 10, position: "insideStartTop" }, data: [{ xAxis: CV.base_temp[reg] }] } });
    const k0 = idx.findIndex(([t]) => t > om);
    series.push({ type: "line", name: `${reg} (관측 범위 밖)`, data: idx.map(([t, i], j) => [t, k0 >= 0 && j >= k0 - 1 ? val(i, 0) : null]),
      lineStyle: { color: col, width: 2, type: "dashed", opacity: 0.6 }, itemStyle: { color: col, opacity: 0.5 }, symbolSize: 3 });
  });
  const tipRows = (t) => D.regions.map((reg) => {
    const arr = CV.band?.[reg]?.[g], i = grid.indexOf(t);
    if (!arr || i < 0 || arr[i][0] == null) return `${reg}: 추정 불가`;
    return `${reg}: ${fmtPct((arr[i][0] - 1) * 100)}${arr[i][1] == null || arr[i][2] == null ? "" : ` (${fmtRange((arr[i][1] - 1) * 100, (arr[i][2] - 1) * 100)})`}${t > CV.obs_max[reg] ? ` · ${fmtT(CV.obs_max[reg])}에서 멈춤` : ""}`;
  }).join("<br>");
  charts.c3a.setOption({
    grid: { left: 48, right: 16, top: 30, bottom: 58 },
    legend: { data: D.regions, bottom: 0 },
    tooltip: { trigger: "axis", formatter: (ps) => `일최고기온 ${ps[0].value[0]}℃<br>${tipRows(ps[0].value[0])}` },
    xAxis: { type: "value", min: lo, max: hi, name: "℃", nameGap: 4 }, yAxis: { type: "value", name: "%", nameGap: 6, scale: true },
    series,
  }, true);
  const mid = D.meta.fields.find((f) => f.key === "curves").model_id;
  $("badge3").textContent = `model_id: ${mid}`;
  $("note3a").innerHTML = (missing.length ? `<b>${missing.join("·")}: 추정 불가</b> (이 업종 묶음은 ${NO_EFFECT}). ` : "") +
    `선 = ${MODEL_KR}에 일최고기온 t를 넣은 예측 ÷ 기준 기온을 넣은 예측 − 1 (업종 묶음이 든 분석 업종의 값, "전체"는 효과가 있는 묶음을 지역 매출로 가중 평균).
    HGAM의 기온 곡선(업종 공통 곡선 + 지역 곡선)이라 1℃의 효과가 기온마다 다릅니다. 기준 기온 = 프리셋 폭염 효과의 기준(7~8월 폭염이 아닌 날 일최고기온의 중앙값:
    ${D.regions.map((r) => `${r} ${fmtT(CV.base_temp[r])}`).join(", ")}). 점선 = 2025년 관측 최고기온(${D.regions.map((r) => `${r} ${fmtT(CV.obs_max[r])}`).join(", ")}) 위, 모형 값이 끝값에서 멈춘 구간.
    ${HAS_CI ? "띠 = 95% 구간(08 노트북의 주 단위 블록 부트스트랩)." : "이 결과에는 95% 구간이 없어 띠가 없습니다. 이 선의 불확실성은 화면에서 알 수 없습니다."}`;
  const items = [];
  D.regions.forEach((reg, ri) => {
    const s = CV.summ?.[reg]?.[g];
    [["강수일", s?.rain], ["강한 비 추가", s?.rain_strong], ["강수일 + 강한 비", s?.rain_with_strong]].forEach(([lab, v]) =>
      items.push({ name: `${reg}\n${lab}`, v: v ? v[0] : null, lo: v ? v[1] : null, hi: v ? v[2] : null, col: REG_COLOR[ri] }));
  });
  charts.c3b.setOption({
    grid: { left: 44, right: 10, top: 16, bottom: 52 },
    tooltip: { trigger: "item", formatter: (p) => { const x = items[p.dataIndex]; return `${x.name.replace("\n", " ")}<br>${x.v == null ? "추정 불가" : `${fmtPct(x.v)}${x.lo == null || x.hi == null ? "" : ` (95% 구간 ${fmtRange(x.lo, x.hi)})`}`}`; } },
    xAxis: { type: "category", data: items.map((x) => x.name), axisLabel: { interval: 0, fontSize: 10 } }, yAxis: { type: "value", name: "%", nameGap: 6 },
    series: [{ type: "bar", data: items.map((x) => ({ value: x.v, itemStyle: { color: x.col, opacity: 0.75 } })), barWidth: "55%" },
      { type: "custom", z: 10, silent: true, data: items.map((x, i) => [i, x.lo, x.hi]),
        renderItem: (params, api) => {
          const l = api.value(1), h = api.value(2);
          if (l == null || h == null || Number.isNaN(l) || Number.isNaN(h)) return null;
          const a = api.coord([api.value(0), l]), b = api.coord([api.value(0), h]), w = api.size([1, 0])[0] * 0.12, st = { stroke: "#333", lineWidth: 1.2 };
          return { type: "group", children: [{ type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: st },
            { type: "line", shape: { x1: a[0] - w, y1: a[1], x2: a[0] + w, y2: a[1] }, style: st }, { type: "line", shape: { x1: b[0] - w, y1: b[1], x2: b[0] + w, y2: b[1] }, style: st }] };
        }, encode: { x: 0, y: [1, 2] } }],
  }, true);
  $("note3b").innerHTML = `강수일 = 일강수량 10mm 이상, 강한 비 = 1시간 15mm 이상인 시각이 있는 날(강수일에 더해지는 몫). 팀 모형의 강수 입력은 log(1 + 일강수량) 하나입니다.
    막대 = 그 날들마다 [실제 일강수량을 넣은 예측 ÷ 0mm를 넣은 예측]을 log 단위로 평균한 효과이고, "강한 비 추가"는 강한 비가 온 날에 일강수량이 더 많았던 만큼입니다(1시간 강도 자체의 효과가 아님).
    ${HAS_CI ? "막대의 선 = 95% 구간." : "이 결과에는 95% 구간이 없습니다."}`;
  const reg = state.region, rl = D.region_lines[reg];
  $("c3cTitle").textContent = `${reg}: 184일 실제 매출과 팀 모형 적합값 (분석 업종 전체, 날짜를 누르면 날짜로 보기)`;
  charts.c3c.setOption({
    grid: { left: 52, right: 12, top: 26, bottom: 28 }, legend: { top: 0, data: ["실제", "팀 모형 적합값"] },
    tooltip: { trigger: "axis", valueFormatter: (v) => (v == null ? "–" : v.toFixed(1) + "억 원") },
    xAxis: { type: "time" }, yAxis: { type: "value", name: "억 원", nameGap: 8, scale: true },
    series: [{ type: "line", name: "실제", showSymbol: false, lineStyle: { width: 1.3, color: "#1f2933" }, itemStyle: { color: "#1f2933" },
      data: rl.amount.map((v, i) => [D.days[i], v / 1e4]), markArea: { silent: true, data: bands(reg, ["rain", "heat"]) } },
    { type: "line", name: "팀 모형 적합값", showSymbol: false, lineStyle: { width: 1.3, color: "#d07a1a" }, itemStyle: { color: "#d07a1a" }, data: rl.fit.map((v, i) => [D.days[i], v / 1e4]) }],
  }, true);
  $("note3c").innerHTML = `적합값 = 지역 × 분석 업종 13개 칸마다 ${MODEL_KR}의 예측을 더한 값입니다(log 예측을 그대로 금액으로 바꿈). HGAM은 업종마다 10개 지역(강남·춘천 2025년, 경기 8개 시 2022~2025년)으로 맞췄습니다.
    분석 업종 밖 업종은 실제 매출을 그대로 더했습니다(12 노트북). 학습에 쓴 날의 적합값이라 예측 성능을 뜻하지 않습니다. 옆 표는 같은 분석 업종 자료로 다섯 모델의 예측 성능을 교차검증으로 비교한 것이고, 이 화면의 효과를 낸 팀 모형은 그 가운데 HGAM입니다. 그래프에서 날짜를 누르면 탭 4 "날짜로 보기"가 그 날짜로 열립니다.`;
  // 예측 성능 표 (09 노트북의 팀 모델링): 모델마다 한 줄, 자료(강남·춘천, 경기)마다 WAPE와 log-MAE
  const MM = D.modeling_meta;
  const scoreRows = modelScoreRows();
  const holdoutWape = D.holdout_scores.filter((r) => !r.is_baseline).map((r) => r.wape_holdout);
  $("cv3").innerHTML = table(scoreRows, [{ k: "model", label: "모델" },
    ...MM.datasets.map((d) => ({ k: `wape|${d}`, label: `${d} WAPE(%)`, num: true, f: fmtNum(1) })),
    ...MM.datasets.map((d) => ({ k: `log_mae|${d}`, label: `${d} log-MAE`, num: true, f: fmtNum(3) }))]) +
    `<div class="foot">날짜 단위 ${MM.n_folds}겹 교차검증(09 노트북): 관측 기간 안의 날을 맞히는 보간 성능입니다. WAPE = Σ|실제 − 예측| ÷ Σ실제(총매출을 몇 % 틀리나), log-MAE = 평균 |log 실제 − log 예측|.
    분석 업종마다 10개 지역(${MM.datasets.join(", ")})을 함께 학습하고 자료마다 나눠 셉니다. 이 화면의 효과를 낸 팀 모형은 이 가운데 HGAM입니다(팀원이 R로 짠 모형을 파이썬으로 옮긴 것).
    ${MM.holdout_dataset} ${MM.holdout_test_years.join("·")}년을 떼어 두고 맞히면 WAPE가 ${Math.min(...holdoutWape).toFixed(1)}~${Math.max(...holdoutWape).toFixed(1)}%로 나빠집니다(탭 5의 6절).</div>`;
}

// 예측 성능 표의 줄: 모델마다 한 줄, 열은 "wape|자료", "log_mae|자료" (탭 3)
function modelScoreRows() {
  const models = [...new Set(D.model_scores.map((r) => r.model))];
  return models.map((model) => {
    const row = { model };
    D.model_scores.filter((r) => r.model === model).forEach((r) => {
      row[`wape|${r.data}`] = r.wape;
      row[`log_mae|${r.data}`] = r.log_mae;
      if (r.from_team_r) row.model = `${model} (팀원 R 실행)`;
    });
    return row;
  });
}
const fmtNum = (digits) => (v) => (v == null ? "–" : v.toFixed(digits));              // 소수 자리를 맞춘 숫자
const fmtSigned = (digits) => (v) => (v == null ? "–" : (v > 0 ? "+" : "") + v.toFixed(digits));   // 부호를 붙인 숫자 (%p, 치우침)

// ------------------------------------------------------------------ 탭 4. 날짜로 보기 (그날 실제 비교 + 시나리오 예측)
const dvCache = {};
function dvKey(reg, d) { return `${+D.days[d].slice(5, 7)}|${D.weather[reg].is_offday[d]}`; }
function dvNormals(reg) {   // 평상시 = 같은 달·같은 날 유형(평일/쉬는 날) 중 폭염일·강수일이 아닌 날의 평균 (업종 묶음마다, 만 원)
  if (dvCache["n|" + reg]) return dvCache["n|" + reg];
  const w = D.weather[reg], ex = DV.normal.exclude_events, out = {};
  const keys = [...new Set(D.days.map((_, d) => dvKey(reg, d)))];
  for (const key of keys) {
    const idx = D.days.map((_, d) => d).filter((d) => dvKey(reg, d) === key && ex.every((e) => !w[e][d]));
    out[key] = { n: idx.length, g: {} };
    for (const g of D.groups) {
      const s = D.region_daily[reg][`${g.id}|${ALL}`];
      out[key].g[g.id] = idx.length ? mean(idx.map((d) => s[d])) : null;
    }
  }
  return (dvCache["n|" + reg] = out);
}
function lrAt(reg, g, t) {   // 곡선 log 비율 (강수 없음, 기준 기온 대비). 칸의 학습 기온 범위 끝값에서 멈추고, 격자 사이는 선형 보간
  const arr = CV.lr?.[reg]?.[g];
  if (!arr) return null;
  const G = CV.grid, step = G[1] - G[0], fr = CV.summ?.[reg]?.[g]?.fit_range;
  let x = Math.max(G[0], Math.min(G[G.length - 1], t));
  if (fr && fr[0] != null && fr[1] != null) x = Math.max(fr[0], Math.min(fr[1], x));   // 끝값(예: 38.2℃)과 그 위 기온이 같은 보간 값을 갖게 한다
  const i = Math.min(G.length - 2, Math.floor((x - G[0]) / step)), f = (x - G[i]) / step;
  return arr[i] == null || arr[i + 1] == null ? null : arr[i] * (1 - f) + arr[i + 1] * f;
}
function betaOf(reg, g, lev) {
  const b = CV.beta?.[reg]?.[g];
  if (!b) return null;
  if (lev === "none") return 0;
  if (lev === "rain") return b.rain;
  return b.rain == null || b.rain_strong == null ? null : b.rain + b.rain_strong;
}
function levActual(reg, d) { const w = D.weather[reg]; return w.rain[d] ? (w.rain_strong[d] ? "rain_with_strong" : "rain") : "none"; }
function dvScenario(reg, d) {   // 그날 실제 → 시나리오 조건 (기온 상한 = 직접 조정 기온 격자의 끝)
  const ta = D.weather[reg].tmax[d];
  const ts = state.dAbs != null ? state.dAbs : Math.min(ta + state.dT, TMAX);
  const la = levActual(reg, d), ls = state.dRain === "keep" ? la : levelOf(+state.dRain);
  return { ta, ts, la, ls };
}
function dvRatios(reg, d) {   // 업종 묶음마다 시나리오 비율 = exp(f(Ts) − f(Ta) + 강수 항 차이). 곡선·항이 없으면 1 (그 묶음은 그대로)
  const s = dvScenario(reg, d), out = {};
  for (const g of D.groups) {
    const a = lrAt(reg, g.id, s.ta), b = lrAt(reg, g.id, s.ts), ba = betaOf(reg, g.id, s.la), bs = betaOf(reg, g.id, s.ls);
    out[g.id] = a == null || b == null || ba == null || bs == null ? null : Math.exp(b - a + bs - ba);
  }
  return out;
}
function dvUnits(L, reg, d, ratios = null) {   // 단위마다 {sales, normal, scen}: 지역 묶음 일별 매출 × 단위의 몫 (연령 전체라 연령 보정 계수 1)
  const nm = dvNormals(reg)[dvKey(reg, d)], out = {};
  for (const f of featuresOf(L, reg)) {
    const id = f.properties.market_id, comp = L.market_comp[id] || {};
    let s = 0, n = 0, sc = 0, ok = true;
    for (const [b, c] of Object.entries(comp)) {
      const x = D.region_daily[reg][`${b}|${ALL}`][d] * c.share;
      s += x;
      sc += x * (ratios && ratios[b] != null ? ratios[b] : 1);
      if (nm.g[b] == null) ok = false; else n += nm.g[b] * c.share;
    }
    out[id] = { sales: s, normal: ok && n > 0 ? n : null, scen: sc };
  }
  return out;
}
function dvScale(reg, unit) {   // 색·높이 범위: 모든 날짜·단위의 |변화율|·|변화 금액|의 color_quantile 분위
  const key = `s|${reg}|${unit}|${state.set}`;
  if (dvCache[key]) return dvCache[key];
  const L = unitLayer(unit), r = [], a = [];
  for (let d = 0; d < N; d++) for (const v of Object.values(dvUnits(L, reg, d))) if (v.normal) { r.push(Math.abs(v.sales / v.normal - 1) * 100); a.push(Math.abs(v.sales - v.normal)); }
  r.sort((x, y) => x - y); a.sort((x, y) => x - y);
  return (dvCache[key] = { M: quantile(r, DV.color_quantile) || 1, H: quantile(a, DV.color_quantile) || 1 });
}
function renderDvControls() {
  const reg = state.region, w = D.weather[reg];
  const argmax = (arr) => arr.reduce((bi, x, i) => (x > arr[bi] ? i : bi), 0);
  const pres = [["가장 더운 날", argmax(w.tmax), (d) => `${fmtT(w.tmax[d])}`], ["일강수량이 가장 많은 날", argmax(w.rain_mm), (d) => `${w.rain_mm[d]}mm`],
    ["1시간 강수가 가장 센 날", argmax(w.rain1h), (d) => `시간당 ${w.rain1h[d]}mm`]];
  $("dvPresets").innerHTML = `<span class="lab">${reg} 날짜 프리셋</span>` + pres.map(([lab, d, f]) => `<button data-day="${d}">${lab} (${D.days[d].slice(5)}, ${f(d)})</button>`).join("");
  $("dvPresets").querySelectorAll("button").forEach((b) => (b.onclick = () => { stop4(); state.day4 = +b.dataset.day; update4(); setHash(); }));
  $("dvView").innerHTML = `<div class="seg"><span class="lab">단위</span>${segBtn("unit4", "market", "상권")}${segBtn("unit4", "dong", "행정동")}</div>
    <div class="seg"><span class="lab">보기</span>${segBtn("view3d4", "false", "2D")}${segBtn("view3d4", "true", "3D")}</div>`;
  $("dvView").querySelectorAll("button[data-k]").forEach((b) => (b.onclick = () => {
    const k = b.dataset.k;
    state[k] = k === "view3d4" ? b.dataset.v === "true" : b.dataset.v;
    renderDvControls(); update4();
  }));
  const td = DV.temp_delta;
  $("dvScen").innerHTML = `<div class="row"><span class="lab">기온</span><div class="temp-box"><input type="range" id="dvT" min="${td.min}" max="${td.max}" step="${td.step}" value="${state.dT}">
      <span class="temp-val" id="dvTval"></span><button class="small-btn" id="dvAbs">양산 ${fmtT(DG.records.yangsan_2026.temp)}로</button></div></div>
    <div class="row seg"><span class="lab">1시간 강수</span><button data-r="keep" class="${state.dRain === "keep" ? "on" : ""}">그날 그대로</button>${DG.rain_grid.map((mm) =>
      `<button data-r="${mm}" class="${String(state.dRain) === String(mm) ? "on" : ""}">${mm === 0 ? "0 (비 없앰)" : mm}</button>`).join("")}<span class="hint">mm/h</span></div>
    <div class="hint">기온 = 그날 실제 일최고기온 + 이 값(${fmtT(TMAX)}에서 멈춤). 강수는 ${DG.rules.rain_to_terms.rain}mm 이상 = 강수일, ${DG.rules.rain_to_terms.rain_strong}mm 이상 = 강수일 + 강한 비로 계산합니다.</div>`;
  $("dvT").oninput = () => { state.dT = +$("dvT").value; state.dAbs = null; update4(); };
  $("dvAbs").onclick = () => { state.dAbs = state.dAbs == null ? DG.records.yangsan_2026.temp : null; update4(); };
  $("dvScen").querySelectorAll("button[data-r]").forEach((b) => (b.onclick = () => { state.dRain = b.dataset.r === "keep" ? "keep" : +b.dataset.r; renderDvControls(); update4(); }));
}
function syncMaps(a, b) {   // 두 지도의 카메라(이동·확대·회전·기울기)를 맞춘다
  let lock = false;
  const follow = (src, dst) => () => {
    if (lock || !dst) return;
    lock = true;
    dst.jumpTo({ center: src.getCenter(), zoom: src.getZoom(), bearing: src.getBearing(), pitch: src.getPitch() });
    lock = false;
  };
  a.on("move", follow(a, b));
  b.on("move", follow(b, a));
}
function init4() {
  $("dvSlider").max = N - 1;
  $("dvSlider").oninput = () => { stop4(); state.day4 = +$("dvSlider").value; update4(); setHash(); };
  $("dvPlay").onclick = () => (state.timer ? stop4() : play4(null));
  DV.play_spans.forEach((n) => { const b = document.createElement("button"); b.className = "small-btn"; b.textContent = `${n}일 재생`; b.onclick = () => play4(n); $("dvSpans").appendChild(b); });
  // 재생 속도 버튼 (settings.md web.date_view.play_speeds: 하루를 넘기는 시간). 재생 중에 누르면 그 자리에서 속도만 바뀐다
  const speeds = Object.entries(DV.play_speeds || {});
  if (speeds.length) {
    const lab = document.createElement("span"); lab.className = "hint"; lab.textContent = "속도"; lab.style.marginLeft = "8px"; $("dvSpans").appendChild(lab);
    speeds.forEach(([name, ms]) => {
      const b = document.createElement("button");
      b.className = "small-btn" + (ms === state.playMs ? " on" : ""); b.dataset.ms = ms; b.textContent = name; b.title = `하루를 ${ms / 1000}초에 넘김`;
      b.onclick = () => {
        state.playMs = ms;
        $("dvSpans").querySelectorAll("button[data-ms]").forEach((x) => x.classList.toggle("on", +x.dataset.ms === ms));
        if (state.timer) { const left = state.playLeft; play4(left); }   // 재생 중이면 남은 날 수를 그대로 두고 새 속도로 다시 건다
      };
      $("dvSpans").appendChild(b);
    });
  }
  ["dvBadge", "dvBadge2"].forEach((id) => ($(id).title = "단위 값은 지역 합계(신한카드 결제)를 점포 무게와 유동인구 변환으로 나눈 추정(배분)입니다. 상권·행정동 안에서 관측한 매출이 아닙니다."));
  renderDvControls();
  maps.m4a = makeMap("map4a", (map) => { addUnitLayers(map, false); update4(); }, () => state.unit4);
  maps.m4b = makeMap("map4b", (map) => { map.syncFollower = true; addUnitLayers(map, false); update4(); }, () => state.unit4);
  syncMaps(maps.m4a, maps.m4b);
  update4();
}
function play4(span) {
  stop4();
  state.playLeft = span;
  $("dvPlay").textContent = "멈춤";
  state.timer = setInterval(() => {
    if (state.playLeft != null) { if (state.playLeft <= 0 || state.day4 >= N - 1) { stop4(); return; } state.playLeft -= 1; state.day4 += 1; }
    else state.day4 = (state.day4 + 1) % N;
    update4(); setHash();
  }, state.playMs);
}
function stop4() { if (state.timer) clearInterval(state.timer); state.timer = null; state.playLeft = null; if ($("dvPlay")) $("dvPlay").textContent = "재생"; }
function update4() {
  const reg = state.region, d = state.day4, w = D.weather[reg], L = unitLayer(state.unit4), unitKr = state.unit4 === "dong" ? "행정동" : "상권";
  $("dvSlider").value = d;
  const dt = new Date(D.days[d] + "T00:00:00"), s = dvScenario(reg, d);
  const kinds = [w.heat[d] ? "폭염일" : "", w.rain[d] ? "강수일" : "", w.rain_strong[d] ? "강한 비" : ""].filter(Boolean).join("·") || "이상기상 없음";
  const actual = D.region_daily[reg][`${ALL}|${ALL}`][d];
  $("dvInfo").innerHTML = `<b>${D.days[d]} (${WEEK[dt.getDay()]})</b> · 일최고기온 ${fmtT(w.tmax[d])} · 일강수량 ${w.rain_mm[d]}mm · 1시간 최대 ${w.rain1h[d]}mm · <b>${kinds}</b>
    · ${reg} 하루 매출(실제) ${fmtWon(actual, false)}${D.weather[reg].is_offday[d] ? " · 쉬는 날" : ""}`;
  const ratios = dvRatios(reg, d), U = dvUnits(L, reg, d, ratios), sc = dvScale(reg, state.unit4);
  const top = (id) => { const v = U[id]; return v.normal ? { r: (v.sales / v.normal - 1) * 100, a: v.sales - v.normal } : null; };
  const bot = (id) => { const v = U[id]; return v.normal ? { r: (v.scen / v.normal - 1) * 100, a: v.scen - v.normal } : null; };
  const props = (fn) => (id) => { const x = fn(id); return { color: x ? divColor(x.r, sc.M) : null, h: x ? Math.min(Math.abs(x.a) / sc.H, 1.5) * 900 + 5 : 0 }; };
  drawUnits(maps.m4a, L, reg, state.unit4, state.view3d4, props(top));
  drawUnits(maps.m4b, L, reg, state.unit4, state.view3d4, props(bot));
  const lab = state.view3d4 ? " · 높이 = 평상시 대비 하루 변화 금액의 크기" : "";
  legend($("legend4a"), sc.M, `${reg} ${unitKr} 그날 매출 ÷ 평상시 − 1 (실제 기반 배분)${lab}`);
  legend($("legend4b"), sc.M, `${reg} ${unitKr} 시나리오 매출 ÷ 평상시 − 1 (팀 모형 비율 적용)${lab}`);
  const nm = dvNormals(reg)[dvKey(reg, d)];
  $("dvNormalNote").textContent = `평상시 = ${+D.days[d].slice(5, 7)}월 ${D.weather[reg].is_offday[d] ? "쉬는 날" : "평일"} 중 폭염일·강수일이 아닌 ${nm.n}일의 평균`;
  // 비교 상자 (그날 실제 날씨 대비)
  let regScen = 0, regAct = 0, missing = [];   // 지역 매출 = 업종 묶음의 합 (전체 값과 반올림 차이가 있어 비교는 묶음 합끼리)
  for (const g of D.groups) { const x = D.region_daily[reg][`${g.id}|${ALL}`][d]; regAct += x; regScen += x * (ratios[g.id] ?? 1); if (ratios[g.id] == null && x > 0) missing.push(GNAME[g.id]); }
  const chg = regScen - regAct;
  const drops = Object.entries(U).map(([id, v]) => ({ id, r: v.sales > 0 ? (v.scen / v.sales - 1) * 100 : null, a: v.scen - v.sales })).filter((x) => x.r != null && x.r < -1e-9)
    .sort((x, y) => x.r - y.r).slice(0, 5);
  const flags = [tempFlag(reg, s.ts), ...(state.dRain === "keep" ? [] : rainFlags(+state.dRain))].filter(Boolean);
  const rainTxt = state.dRain === "keep" ? `그날 그대로 (${LEVEL_KR[s.la]})` : rainLabel(+state.dRain);
  $("dvTval").textContent = state.dAbs != null ? `양산 ${fmtT(state.dAbs)} (절대값)` : `그날 +${state.dT}℃ → ${fmtT(s.ts)}`;
  $("dvAbs").classList.toggle("on", state.dAbs != null);
  $("dvBox").innerHTML = `<div class="hint">그날 실제 날씨 대비 · ${D.days[d]}</div>
    ${table([{ k: "실제", t: fmtT(s.ta), r: `${w.rain_mm[d]}mm (1시간 ${w.rain1h[d]}mm, ${LEVEL_KR[s.la]})`, m: fmtWon(regAct, false) },
      { k: "시나리오", t: fmtT(s.ts), r: rainTxt, m: fmtWon(regScen, false) }],
      [{ k: "k", label: "" }, { k: "t", label: "일최고기온" }, { k: "r", label: "강수" }, { k: "m", label: `${reg} 하루 매출`, num: true }])}
    <div class="big">변화율 <b>${fmtPct(regAct > 0 ? (chg / regAct) * 100 : null, 2)}</b>, 변화 금액 <b>${fmtWon(chg)}</b></div>
    ${flags.map((f) => `<div class="out-range">${f}</div>`).join("")}
    ${missing.length ? `<div class="hint">팀 모형 효과가 없어 그대로 둔 업종 묶음: ${missing.join(", ")}</div>` : ""}
    <h4>그날 시나리오에서 감소가 큰 ${unitKr} 5개 (그날 실제 대비)</h4>
    ${drops.map((x) => `<div class="row"><span>${unitName(x.id)}</span><span class="v">${fmtPct(x.r, 2)} · ${fmtWon(x.a)}</span></div>`).join("") || `<div class="hint">그날 실제보다 줄어드는 ${unitKr}이 없습니다.</div>`}
    <div class="foot">비율 = (시나리오 기온의 값 ÷ 실제 기온의 값) × (시나리오 강수 단계의 값 ÷ 실제 강수 단계의 값), 지역 × 업종 묶음마다 ${MODEL_KR}의 값으로 계산합니다. 기온 +0, 강수 "그날 그대로"면 아래 지도는 위 지도와 같습니다.</div>`;
}

// ------------------------------------------------------------------ 탭 5. 방법과 한계
function init5() {
  const T = D.tests;
  const testRows = (source) => T.filter((r) => r["자료"] === source).length;   // 가설 검정 표의 줄 수 (대회, 경기)
  const MM = D.modeling_meta;                               // 팀 모델링(09·10 노트북)의 설정값: 겹 수, 목표 WAPE, 떼어 둔 해
  const trainYears = MM.holdout_train_years, testYears = MM.holdout_test_years;
  const band = D.meta.per_store_band, M = D.meta, R = DG.rules;
  const mainSet = D.market_sets[D.default_set];
  const pctTxt = (o) => D.regions.map((r) => `${r} ${o[r]}%`).join(", ");
  $("doc").innerHTML = `
  <h2>1. 데이터</h2>
  <ul>
    <li>신한카드 카드 소비 데이터 (대회 제공, 2025년 7~12월): 개인 결제만(법인 제외), 분석 업종 68개. 금액은 모두 신한카드 결제 기준입니다.</li>
    <li>기상청 기상자료개방포털 관측 자료: 강남은 AWS 400(빈 시각은 ASOS 108로 보완), 춘천은 ASOS 101. 기상특보 통보문(호우특보)</li>
    <li>소상공인시장진흥공단 상가(상권)정보 (2025년 10월): 상권 정의, 점포 구성, 행정동 층의 점포 수</li>
    <li>SK텔레콤 유동인구 (50m 격자, 성·연령, 월 단위, 대회 제공): 상권·행정동 연령 구성 보정</li>
    <li>서울특별시 상권분석서비스 추정매출-행정동 (2025년 3·4분기): 점포당 매출 변동 폭 (강남만)</li>
    <li>한국관광데이터랩 방문자, 지하철 승하차: 가설 검정 보조. 행정동 경계(2025-04-01): 지역 경계선과 행정동 층</li>
    <li><b>금액 단위</b>: ${M.amount_unit_note}. 화면의 "만 원"·"억 원"은 원 단위로 가정한 값입니다.</li>
  </ul>
  <h2>2. 이상기상 정의 (일 단위)</h2>
  ${table([
    { a: "폭염일", b: "일최고기온 33℃ 이상 (기상청 폭염일수 정의, 하루 기준)" },
    { a: "강수일", b: "일강수량 10mm 이상 (그날 0~23시 시간 강수의 합)" },
    { a: "강한 비", b: "1시간 강수량 15mm 이상인 시각이 있는 날 (기상청 예보용어). 강수일에 더하는 추가 항" },
    { a: "고습도일", b: "일평균 상대습도 80% 이상 (보조)" },
    { a: "한파", b: "일최저기온 −5℃ 이하. 0/1 항 그대로 둔 가설 검정의 통제 변수로만 씀" },
  ], [{ k: "a", label: "이상기상" }, { k: "b", label: "정의" }])}
  <h2>3. 모형</h2>
  <ul>
    <li><b>효과를 내는 모형: 팀 모형 (업종별 HGAM)</b>: 분석 업종 13개마다 하나이고, 10개 지역(강남·춘천 2025년, 경기 8개 시 2022~2025년)을 함께 맞춥니다(08 노트북).
      log(1 + 매출) = (지역 × 연도 × 월) + (지역 × 요일) + 지역별 (공휴일 + 추석 연휴 + 월말) + f(일최고기온) + g(log(1 + 일강수량)) + 지역별 곡선 f<sub>지역</sub>, g<sub>지역</sub>.
      날씨 입력이 연속값 곡선이라 폭염·강수 0/1 항이 없습니다. 95% 구간은 08 노트북의 주 단위 블록 부트스트랩에서 냅니다(11절).
      <b>연령대와 고습도 항이 없어 화면에서 그 값은 비워 둡니다</b>(모든 연령대에 같은 효과). 2026-10-23에 팀 모형을 업종별 HGAM으로 바꿨습니다(그전 모형은 preregistration.md 10절).</li>
    <li><b>프리셋 효과의 계산 방식</b>: 날씨 값만 바꿔 두 번 예측한 차이입니다. 폭염일 = exp(폭염일 평균[예측(그날 일최고기온) − 예측(T<sub>기준</sub>)]) − 1, 강수일 = exp(강수일 평균[예측(그날 일강수량) − 예측(0mm)]) − 1,
      강한 비 추가 = 강한 비가 함께 온 강수일의 같은 값에서 강수일 값을 뺀 몫입니다. 즉 한 기온·한 강수량의 효과가 아니라 <b>이상기상일 여러 날의 효과를 log 단위로 평균</b>한 값입니다.
      T<sub>기준</sub> = 7~8월 폭염이 아닌 날 일최고기온의 중앙값 (강남 ${fmtT(M.t_ref["강남"])}, 춘천 ${fmtT(M.t_ref["춘천"])}).
      업종 묶음은 그 묶음이 든 분석 업종(KSIC 소분류가 같은 것)의 값을 씁니다. 분석 업종에 없는 묶음 10개와 상권 추정 제외 업종은 효과가 없습니다("추정 불가").</li>
    <li><b>예측 성능을 비교한 모델</b> (5·6절): 기준(지역 × 요일 평균), 다중선형회귀, HGAM, XGBoost, LightGBM. 입력은 지역·요일·월·공휴일·추석 연휴·월말·추세·연도와 일최고기온·log(1 + 일강수량)입니다.
      분석 업종마다 10개 지역을 함께 학습합니다. 화면의 효과(탭 1~4)는 이 가운데 HGAM(팀 모형)에서 나옵니다. 설명할 수 있는 모델 가운데 성능이 가장 좋아 팀 모형으로 정했고, XGBoost·LightGBM은 비교표에만 둡니다(팀 결정 2026-10-23).</li>
    <li>가설 검정 모형: log(매출) = 칸마다 기본값 + 업종마다 달력 + 일최고기온 + log(1 + 일강수량) + 가설 항. 칸을 합쳐 공통 계수 하나를 봅니다. 95% 구간과 p값은 주 단위 wild 클러스터 부트스트랩(999회)으로 구합니다.</li>
  </ul>
  <h2>4. 가설 검정: 효과 크기와 95% 구간</h2>
  <p>가설마다 날씨가 바뀔 때 매출이 얼마나 달라지는지(효과)와 95% 구간을 봅니다. <b>채택·기각으로 가르지 않습니다.</b> 대회 자료는 184일뿐이라 "유의하다, 아니다"로 가르면 크기가 비슷한 효과도 우연에 따라 갈리기 때문입니다.
    날씨는 팀 모델링과 같은 연속값(일최고기온, log(1 + 일강수량))으로 넣고, 효과는 기온 30℃ → 35℃, 하루 강수량 0mm → 10mm에서 읽습니다. 기온·강수 연속값으로 옮길 수 없는 가설 6개는 처음 정한 0/1 항 그대로 봅니다(읽는 기준 = 가설 항 1 단위).
    p값은 여러 검정을 보정하지 않은 값이고, 구간이 0을 벗어났다고 "통계적으로 유의"라고 쓰지 않습니다. 가설은 결과를 보기 전에 preregistration.md에 적었습니다.
    대회(강남·춘천) ${testRows("대회")}줄, 경기 8개 시 ${testRows("경기")}줄입니다(05·06 노트북). 세 자료를 나란히 놓은 표와 그림은 07 노트북에 있습니다.
    업종마다 효과가 다른지 보는 검정(이질성)은 효과 대신 업종을 합친 공통 효과를 적습니다.</p>
  ${table(T, [
    { k: "자료", label: "자료" }, { k: "검정", label: "검정", f: (v, r) => (r["경기 검정"] ? `${r["경기 검정"]} (${v})` : v) }, { k: "지역", label: "지역" },
    { k: "가설 항", label: "가설 항" }, { k: "읽는 기준", label: "읽는 기준" }, { k: "방향(요구)", label: "방향" },
    { k: "효과(%)", label: "효과", num: true, f: (v, r) => (v != null ? fmtPct(v) : r["공통 효과(%)"] != null ? `업종 공통 ${fmtPct(r["공통 효과(%)"])}` : "–") },
    { k: "효과 95% 하한(%)", label: "95% 구간", num: true, f: (v, r) => (v == null ? "–" : fmtRange(v, r["효과 95% 상한(%)"])) },
    { k: "p", label: "p", num: true, f: (v) => (v == null ? "–" : v.toFixed(3)) }])}
  <h2>5. 예측 성능</h2>
  <p>날씨와 달력 정보로 그날 매출을 맞히는 다섯 모델을 같은 입력, 같은 겹으로 비교했습니다(09 노트북). 날짜 단위 ${MM.n_folds}겹 교차검증이고, 관측 기간 안의 날을 맞히는 <b>보간</b> 성능입니다.
    WAPE = Σ|실제 − 예측| ÷ Σ실제(총매출을 몇 % 틀리나), log-MAE = 평균 |log 실제 − log 예측|이고 둘 다 작을수록 좋습니다. 이상기상일은 폭염일 또는 강수일입니다.
    자료는 ${MM.datasets.join("과 ")}의 분석 업종 13개이고, 업종마다 10개 지역을 함께 학습한 뒤 자료마다 나눠 셉니다. 목표로 삼은 WAPE는 ${MM.wape_goal}% 미만입니다.</p>
  ${table(D.model_scores, [{ k: "data", label: "자료" }, { k: "model", label: "모델" }, { k: "wape", label: "WAPE(%)", num: true, f: fmtNum(1) },
    { k: "log_mae", label: "log-MAE", num: true, f: fmtNum(3) }, { k: "r2_log", label: "R²(log)", num: true, f: fmtNum(3) },
    { k: "wape_event", label: "이상기상일 WAPE(%)", num: true, f: fmtNum(1) }, { k: "source", label: "출처" }])}
  <p>HGAM은 팀원이 R(mgcv)로 짠 모형을 이 저장소에서 파이썬으로 옮겨 맞춘 값입니다. 팀원의 R 결과와 업종별 WAPE 차이가 0.12%p 안입니다. 화면의 효과를 낸 팀 모형이 이 HGAM입니다(3절).</p>
  <p>매출이 크게 떨어지는 날을 가려내는 분류 모델은 두지 않았습니다(2026-10-13에 뺌).</p>
  <h2>6. 조건을 바꿔도 같은가: 날씨를 빼면, 다음 해를 맞히면</h2>
  <p><b>날씨를 빼고 다시 학습하면</b> (10 노트북 1절): 날씨 기여(%p) = 날씨를 뺀 모델의 WAPE − 날씨를 넣은 모델의 WAPE. 양수면 날씨가 예측을 도운 것입니다.
    날씨 기여가 작다는 것은 날씨가 매출에 영향이 없다는 뜻이 아닙니다. 날마다의 매출 대부분은 요일·월·추세가 설명하고, 날씨는 그 위의 작은 변동입니다.</p>
  ${table(D.weather_contribution, [{ k: "data", label: "자료" }, { k: "model", label: "모델" }, { k: "wape", label: "WAPE(%)", num: true, f: fmtNum(2) },
    { k: "wape_without", label: "날씨 뺀 WAPE(%)", num: true, f: fmtNum(2) }, { k: "contribution_pp", label: "날씨 기여(%p)", num: true, f: fmtSigned(2) },
    { k: "contribution_event_pp", label: "이상기상일 날씨 기여(%p)", num: true, f: fmtSigned(2) }, { k: "source", label: "출처" }])}
  <p><b>다음 해를 맞히면</b> (10 노트북 2절): ${MM.holdout_dataset} ${trainYears[0]}~${trainYears[trainYears.length - 1]}년으로 학습하고 ${testYears.join("·")}년을 한 번만 예측했습니다. "보간"은 5절의 교차검증 값입니다.
    치우침 = Σ(예측 − 실제) ÷ Σ실제이고, 음수면 전체로 낮게 예측한 것입니다. 날씨는 그날 관측한 값을 넣었으므로(일기예보가 아님) 실제로 앞날을 맞힐 때는 이보다 나쁠 수 있습니다.</p>
  ${table(D.holdout_scores, [{ k: "model", label: "모델" }, { k: "wape_cv", label: "보간 WAPE(%)", num: true, f: fmtNum(1) },
    { k: "wape_holdout", label: `${testYears.join("·")}년 떼어 두기 WAPE(%)`, num: true, f: fmtNum(1) }, { k: "change_pp", label: "차이(%p)", num: true, f: fmtSigned(1) },
    { k: "bias_holdout", label: "치우침(%)", num: true, f: fmtSigned(1) }])}
  <h2>7. 상권 추정의 가정</h2>
  <ul>
    <li>상권 (${mainSet.label}): ${mainSet.desc}. 정의는 settings.md의 <code>market_area.method</code>와 <code>market_area.greedy</code>에 있고, 13 노트북이 data.js의 <code>market_sets.main</code>으로 넣습니다. 방법은 아래 7-1절.</li>
    <li>상권 추정 매출 = Σ(지역 업종 묶음 매출 × 상권의 몫). 몫 = Σ<sub>행정동</sub> (지역 → 행정동 몫 × 행정동 안 상권 조각의 몫). 종합 소매업은 편의점, 슈퍼·할인점, 기타로 나눕니다.</li>
    <li>지역 → 행정동 몫: 세세분류 점포 무게로 센 점포 점수와 20~39세 유동인구 변환(요일 보정 포함)으로 냅니다. 팀원 상원의 음식점 배분 틀을 분석 업종마다 경기 8개 시의 행정동 실제 매출로 배웠고,
      업종마다 다른 시 검증이 가장 낮은 방식을 골랐습니다(12 노트북 2-1절). 날마다의 몫을 184일 매출로 평균해 몫 하나로 둡니다. 분석 업종 밖 묶음은 점포 수 비중만 씁니다.</li>
    <li>행정동 → 상권 조각 몫: 같은 점포 무게로 센 점포 점수의 비중입니다(행정동 안에는 정답이 없어 유동인구는 쓰지 않음). 상권에 들지 않는 점포의 몫은 어느 상권에도 가지 않습니다.</li>
    <li>짝이 되는 점포가 없는 7개 업종(백화점·면세점·쇼핑몰·택시·고속버스·주차장·영화/공연)은 상권·행정동 추정에서 뺍니다: ${pctTxt(M.excluded_share_pct)} (카드 데이터에서 다시 계산).</li>
    <li>상권 안 점포의 추정 매출은 지역 배분 가능 매출의 ${pctTxt(mainSet.market_cover_pct)}입니다.</li>
    <li>연령: 업종 묶음마다 지역 카드 고객 연령 비중에 (단위 유동인구 연령 비중 ÷ 지역 유동인구 연령 비중)을 곱합니다. 유동인구는 손님이 아니라 그 자리에 있던 사람이라 상대적 차이만 씁니다.</li>
    <li>금액 범위: ${HAS_CI ? "감소율 95% 구간 × " : ""}점포당 매출 변동 폭 ${band[0].toFixed(2)}~${band[1].toFixed(2)}배 (강남 행정동별 점포당 매출의 25~75% 분위). 춘천도 같은 폭을 씁니다.
      ${HAS_CI ? "" : "이 결과에는 감소율의 95% 구간이 없어, 범위에 감소율의 불확실성은 들어 있지 않습니다."}</li>
    <li><b>"추정(배분)"의 뜻</b>: 상권·행정동 값은 지역 합계(신한카드 결제)를 점포 수·유동인구와 연령 비중으로 나눈 값입니다. 상권·행정동 안에서 관측한 매출이 아니고, 단위 사이 차이는 업종 구성 차이에서만 나옵니다(팀 모형의 효과는 연령대마다 같습니다).</li>
  </ul>
  <h2>7-1. 상권 정의: ${mainSet.label}</h2>
  <p>상권 정의는 팀 결정(2026-10-05)으로 하나입니다. 그전에 비교하던 정의(30m 연결, CNN 주소보정 등)와 상권 정의 비교 화면(탭 6)은 뺐습니다.
    경기 9개 시에도 같은 정의로 상권을 만들어 전처리 결과로 남겼지만(경기 자료의 분석·모형용), 이 웹페이지에는 넣지 않았습니다.
    지하철·철도역은 모든 지도에 표시합니다(OpenStreetMap 2025-12-31, 공식 데이터셋 15, 강남·춘천만).
    지도 오른쪽 아래의 축척 막대는 확대·축소에 따라 저절로 바뀝니다. 3D 보기로 지도를 기울이면 화면 위아래의 실제 거리가 달라지므로 축척은 대략값입니다.</p>
  <div class="def-cards">${defCard(M.market_note)}</div>
  ${table(D.regions.map((r) => ({ r, m: mainSet.summary[r]?.n_market, c: mainSet.summary[r]?.counted_inside_pct, a: mainSet.summary[r]?.area_km2 })),
    [{ k: "r", label: "지역" }, { k: "m", label: "상권 수", num: true }, { k: "c", label: "생활밀착 점포 중 상권 안(%)", num: true }, { k: "a", label: "면적 합(㎢)", num: true }])}
  <h2>8. 행정동 층의 배분 가정</h2>
  <ul>
    <li>행정동 값은 상권 결과를 합친 값이 아닙니다. 행정동 안의 <b>모든</b> 생활밀착 점포(상권 밖 점포 포함)로 지역 매출을 따로 배분합니다: 지역 업종 묶음 매출 × 행정동의 몫(7절의 지역 → 행정동 몫. 행정동은 지역 전체를 덮어 상권 밖의 몫이 없습니다), 연령은 상권과 같은 유동인구 보정.</li>
    <li>점포는 상가정보 ${M.snapshot.slice(0, 4)}년 ${+M.snapshot.slice(4)}월 기준, 점포 <code>행정동코드</code>(8자리) = 행정동 경계 <code>adm_cd2</code>(10자리)의 앞 8자리. 경계는 강남 22·춘천 25개 행정동만 뽑아 단순화했습니다.</li>
    <li>행정동 추정 매출 합은 지역 분석 업종 매출의 ${pctTxt(M.dong_alloc_pct)}입니다. 나머지는 짝이 되는 점포가 없는 7개 업종(${pctTxt(M.excluded_share_pct)})과 지역에 점포가 없는 묶음(${pctTxt(M.dong_nostore_share_pct)})입니다.</li>
    <li><b>상권 합계와 행정동 합계는 맞지 않습니다.</b> 상권은 생활밀착 점포가 모인 곳만 덮어 상권 밖 점포 몫(배분 가능 매출의 ${D.regions.map((r) => `${r} ${(100 - mainSet.market_cover_pct[r]).toFixed(1)}%`).join(", ")})이 빠지고, 행정동은 지역 전체를 덮기 때문입니다.
      또 한 상권이 두 행정동에 걸칠 수 있어 상권 값을 행정동으로 더하지 않습니다.</li>
  </ul>
  <h2>9. 직접 조정 모드의 계산 (탭 1·2)</h2>
  <ul>
    <li><b>시나리오 범위</b>: 기온 ${fmtT(DG.grid[0])}~${fmtT(TMAX)}, 1℃ 간격에 ${fmtT(DG.records.yangsan_2026.temp)}(2026년 양산)을 격자 점으로 더했습니다. 1시간 최대 강수량 격자: ${DG.rain_grid.join(", ")} mm/h.</li>
    <li><b>모형 항 대응 규칙</b> (settings.md <code>web.direct.rain_to_terms</code>): 시간당 ${R.rain_to_terms.rain_strong}mm 이상 → 강수일 + 강한 비, ${R.rain_to_terms.rain}mm 이상 → 강수일, 그 밖 → 강수 없음.
      화면의 강수 축은 이 세 단계로만 읽으므로 시간당 ${R.rain_to_terms.rain_strong}mm 이상은 세기를 구분하지 못합니다.
      단계의 값은 그 단계의 날들(강수일, 강한 비가 함께 온 강수일)에서 낸 팀 모형의 강수 효과 평균입니다(프리셋과 같은 날, 같은 평균). 2025년 자료에서 시간당 ${R.rain_rare_mmh}mm 이상인 날: ${D.regions.map((r) => `${r} ${DG.rain_days_ge[r][DG.rain_grid.indexOf(R.rain_rare_mmh)]}일`).join(", ")}.</li>
    <li><b>끝값 멈춤</b>: 기온이 2025년 관측 최고(${D.regions.map((r) => `${r} ${fmtT(DG.obs_max[r])}`).join(", ")})를 넘으면 값이 관측 범위 끝값에서 멈춥니다. 그 위의 값은 모두 같고, 화면에 "모형 관측 범위 밖"이라고 표시합니다.</li>
    <li><b>프리셋과 맞춘 기준</b>: 기준 기온 = 프리셋 폭염 효과의 기준(<code>model.gam.heat_effect_reference</code> = 7~8월 폭염이 아닌 날 일최고기온의 중앙값: ${D.regions.map((r) => `${r} ${fmtT(DG.base_temp[r])}`).join(", ")}).
      계산 단위 = 지역 × 분석 업종 칸(업종 묶음은 그 묶음이 든 분석 업종의 값, 모든 연령대에 같은 값), 칸 효과 = exp(기온 부분 + 강수 부분) − 1.
      기온 부분 = 예측(그 기온, 0mm) − 예측(기준 기온, 0mm), 강수 부분 = 그 단계 날들의 [예측(실제 강수량) − 예측(0mm)] 평균입니다(HGAM은 기온 곡선과 강수 곡선을 더하는 꼴).
      단위 가중(추정 매출 비중 × 연령 비중), 하루 변화 금액의 기준(7~12월 하루 평균 추정 매출)도 프리셋과 같습니다. 13 노트북이 08 노트북이 저장한 팀 모형을 12 노트북과 같은 호출로 읽습니다.</li>
    <li>그래서 기준 기온에서 강수 격자 ${R.rain_to_terms.rain}mm의 값은 프리셋 "강수일"과, ${R.rain_to_terms.rain_strong}mm 이상의 값은 프리셋 "강수일 + 강한 비"와 같습니다. 폭염은 프리셋이 여러 날 기온의 평균 효과라 한 기온의 직접 조정 값과 조금 다릅니다.</li>
    <li>점추정만 보여 줍니다. ${PRESET_ONLY}은 프리셋에서만 제공합니다. 팀 모형의 분석 업종 13개에 없는 업종 묶음은 "추정 불가"로 두고 채우지 않습니다.</li>
    <li><b>2026년 기록값 출처</b>: ${Object.values(DG.records).map((r) => `${r.label} (${r.date}), ${r.source}: <a href="${r.url}" target="_blank" rel="noopener">${r.url}</a>`).join("<br>")}</li>
  </ul>
  <h2>10. 날짜로 보기 (탭 4)</h2>
  <ul>
    <li><b>위 지도 (모형 아닌 실제 비교)</b>: 단위의 그날 추정 매출 ÷ 단위의 평상시 추정 매출 − 1. 단위 매출 = 지역 업종 묶음 일별 매출 × 단위의 몫(연령 전체라 연령 보정 계수 1), 행정동도 같은 식입니다.
      평상시 = 같은 달·같은 날 유형(평일/쉬는 날) 가운데 폭염일·강수일이 아닌 날의 평균. 색 범위 = 모든 날짜·단위 |변화율|의 ${Math.round(DV.color_quantile * 100)}분위.</li>
    <li><b>아래 지도 (매출 예측)</b>: 그날 추정 매출 × 비율, 비율 = exp(f(시나리오 기온) − f(실제 기온)) × (시나리오 강수 단계의 값 ÷ 실제 강수 단계의 값). f = 지역 × 업종 묶음의 팀 모형 기온 반응(log 단위, ${fmtT(CV.grid[0])}~${fmtT(CV.grid[CV.grid.length - 1])} 격자, 사이는 선형 보간, 관측 범위 밖은 끝값).
      실제 강수 단계는 그날의 강수일·강한 비 판정입니다. 팀 모형 효과가 없는 묶음(분석 업종 밖)은 그대로 둡니다.</li>
    <li>12 노트북의 반사실 계산과의 차이: 12 노트북은 그날의 실제 일강수량을 0mm로 바꿔 예측하지만, 이 탭은 강수를 세 단계의 값끼리 비교합니다(단계의 값 = 그 단계 날들의 효과 평균).
      그래서 같은 강수일이라도 그날 비가 많이 왔는지 적게 왔는지는 이 탭의 비율에 들어가지 않습니다.</li>
  </ul>
  <h2>11. 구간</h2>
  <p>화면의 효과를 내는 팀 모형(업종별 HGAM)의 95% 구간은 08 노트북의 주 단위 블록 부트스트랩(10개 지역이 같은 주를 함께 뽑아 200번 다시 맞춤)에서 냅니다.
    프리셋의 변화율·하루 변화 금액 범위와 기온 반응 선의 띠가 이 구간입니다. 직접 조정 값과 2026년 기록 프리셋에는 구간이 없습니다.
    <b>상권·행정동 배분의 오차는 구간에 들어 있지 않습니다.</b> 가설 검정(4절)은 따로 주 단위 wild 클러스터 부트스트랩으로 구간을 냅니다.</p>
  <h2>12. 모형 이름(model_id)과 더미 사용 현황</h2>
  <p>화면 위쪽에 model_id를 보여 줍니다. 값을 얻지 못해 더미로 채운 필드는 model_id = "dummy"이고, 그 필드를 쓰는 화면에 "더미 데이터 — 실제 결과 아님" 배너가 뜹니다. 지금 더미로 채운 필드: <b>${M.dummy_fields.length ? M.dummy_fields.join(", ") : "없음"}</b>.</p>
  ${table(M.fields, [{ k: "label", label: "필드" }, { k: "model_id", label: "model_id" }, { k: "tabs", label: "쓰는 탭", f: (v) => v.map((t) => t.replace("t", "탭 ")).join(", ") }, { k: "source", label: "만든 곳" }])}
  <h2>13. 한계</h2>
  <ul>
    <li>모든 결과는 탐색적입니다. 같은 기간 자료 안에서 비교한 결과이고 인과를 뜻하지 않습니다. 가설 N1~N15는 같은 자료의 탐색에서 나왔습니다.</li>
    <li>금액은 신한카드 결제 기준이고, 상권·행정동 금액은 배분할 수 있는 매출 기준입니다. 금액 단위는 확인되지 않았습니다(1절).</li>
    <li>상권·행정동 단위 정답 자료가 없어 추정값을 직접 검증할 수 없습니다. 단위 사이 차이는 구성 차이에서 나옵니다.</li>
    <li>2026년 기록값(42.5℃, 시간당 124.5mm)은 2025년 자료의 범위 밖입니다. 기온은 관측 범위 끝값에서 멈추고, 강수는 화면이 시간당 15mm 이상을 한 단계로 읽으므로, 이 값의 결과는 모형이 학습한 범위 안의 값입니다.</li>
    <li>카드 데이터의 빈 칸이 5건 미만 마스킹인지 확인되지 않았습니다. 상가정보 시점(2025년 10월)과 카드 기간(7~12월)이 다릅니다.</li>
    <li>폭염 기간 대부분이 휴가철과 겹칩니다. 7~12월 자료라 한파 사례가 적어 한파는 통제 변수로만 썼습니다.</li>
  </ul>
  <h2>14. 재현</h2>
  <p>모든 정의값은 settings.md 한 곳에 있고(웹페이지 값은 <code>web</code> 절), 가설은 preregistration.md에 결과를 보기 전에 적었습니다(채택·기각 판정은 하지 않습니다, 4절). 전처리는 code/preprocess.py 하나로 하고,
    분석은 5단계 판 노트북 01~13를 번호 순서대로 돌립니다. 이 페이지의 모든 숫자는 13 노트북(웹페이지 데이터 만들기)이 만든 data/data.js에서 옵니다. data.js의 키마다 뜻과 형식은 DATA_CONTRACT.md에 있습니다.</p>`;
}

// ------------------------------------------------------------------ 상권 정의 설명 카드 (탭 5, data.js meta.market_note, 13 노트북이 settings.md 값으로 만든 글)
function defCard(d) {
  const li = (xs) => `<ul>${xs.map((x) => `<li>${x}</li>`).join("")}</ul>`;
  return `<div class="def-card">
    <div class="def-h"><b>${d.name}</b> <span class="badge main">상권 정의</span> <span class="badge">규칙 (학습 없음)</span></div>
    <div class="def-idea">${d.idea}</div>
    <div class="def-sec">방법</div><ol>${d.steps.map((x) => `<li>${x}</li>`).join("")}</ol>
    <div class="def-sec">좋은 점</div>${li(d.pros)}
    <div class="def-sec">한계</div>${li(d.cons)}
    <div class="def-sec">재현</div><div>${d.repro}</div>
    <div class="def-sec">자료</div><div>${d.data}</div></div>`;
}

// ------------------------------------------------------------------ 지하철·철도역 (모든 지도, 2026-10-03). 글자 층 대신 HTML 표식이라 배경지도 없이도 보인다
function stationZoom(map) {   // 많이 축소하면 역 이름을 숨긴다
  const f = () => map.getContainer().classList.toggle("stn-small", map.getZoom() < 12.5);
  map.on("zoom", f); f();
}
function drawStations(map, list) {
  const key = list.map((s) => s.name + s.lon).join("|");
  if (map.stnKey === key) return;
  (map.stnMarkers || []).forEach((m) => m.remove());
  map.stnMarkers = list.map((s) => {
    const el = document.createElement("div");
    el.className = "stn";
    el.innerHTML = `<span class="stn-dot"></span><span class="stn-name">${s.name}</span>`;
    el.title = `${s.name} (지하철·철도역, OpenStreetMap)`;
    return new maplibregl.Marker({ element: el, anchor: "left", offset: [-5, 0] }).setLngLat([s.lon, s.lat]).addTo(map);
  });
  map.stnKey = key;
}

// ------------------------------------------------------------------ 예전 주소 안내 (?def=, ?compare=, #t6: 2026-10-05에 뺀 기능)
function renderDefNote(oldTab6) {
  const old = [...OLD_PARAMS.map((k) => `?${k}=`), ...(oldTab6 ? ["#t6"] : [])];
  const el = $("defNote");
  el.classList.toggle("on", old.length > 0);
  if (old.length) el.textContent = `상권 정의는 밀집 중심 하나로 정했습니다(2026-10-05). 예전 주소의 ${old.join(" · ")}는 더 쓰지 않아 기본 화면으로 엽니다.`;
}

// ------------------------------------------------------------------ 탭·지역 전환, model_id 표시, 더미 배너, 주소 상태
const INIT = { t1: init1, t2: init2, t3: init3, t4: init4, t5: init5 };
const UPDATE = { t1: update1, t2: update2, t3: update3, t4: update4, t5: () => {} };
const inited = {};
function screenFields() {   // 지금 화면이 쓰는 필드 (탭 1의 직접 조정 필드는 직접 조정 모드일 때만)
  return D.meta.fields.filter((f) => f.tabs.includes(state.tab) && !(f.key === "direct" && state.tab === "t1" && state.mode !== "direct"));
}
function updateBanner() {
  const d = screenFields().filter((f) => f.model_id === "dummy");
  const el = $("dummyBanner");
  el.classList.toggle("on", d.length > 0);
  el.textContent = "더미 데이터 — 실제 결과 아님";
  el.title = "더미로 채운 필드: " + d.map((f) => f.label).join(", ");
  const ids = [...new Set(screenFields().map((f) => f.model_id))];
  const mi = $("modelId");
  mi.textContent = `model_id: ${ids.join(" · ") || "(모형 없음: 실제 값)"}`;
  mi.title = "화면 필드와 모형 이름\n" + D.meta.fields.map((f) => `${f.label}: ${f.model_id}`).join("\n");
}
function setHash() {
  const sel = state.tab === "t1" ? state.sel1 : state.tab === "t2" ? state.m2 : state.tab === "t4" ? D.days[state.day4] : null;
  const q = new URLSearchParams(location.search);
  ["def", "compare"].forEach((k) => q.delete(k));             // 예전 주소의 상권 정의 매개변수는 지운다 (2026-10-05)
  const search = q.toString() ? "?" + q.toString() : "";
  history.replaceState(null, "", location.pathname + search + "#" + state.tab + (sel ? ":" + sel : ""));
}
function showTab(t) {
  state.tab = t;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === t));
  document.querySelectorAll(".tab").forEach((s) => s.classList.toggle("on", s.id === t));
  if (t !== "t4") stop4();
  if (!inited[t]) { inited[t] = true; INIT[t](); } else { if (t === "t1") renderScen($("scen1")); if (t === "t2") renderScen($("scen2")); if (t === "t4") renderDvControls(); UPDATE[t](); }
  Object.values(maps).forEach((m) => m.resize());
  Object.values(charts).forEach((c) => c.resize());
  updateBanner();
  setHash();
}
function setRegion(r) {
  if (state.region !== r) { state.region = r; state.sel1 = null; state.m2 = null; }
  $("regionSwitch").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.r === r));
  Object.values(maps).forEach(setRegionLayers);
  storeControls.forEach((f) => f());
  ["scen1", "scen2"].forEach((id) => { if ($(id).innerHTML) renderScen($(id)); });
  if (inited.t4) renderDvControls();
  Object.keys(inited).forEach((t) => UPDATE[t]());
  setHash();
}
$("regionSwitch").innerHTML = D.regions.map((r) => `<button data-r="${r}" class="${r === state.region ? "on" : ""}">${r}</button>`).join("");
$("regionSwitch").querySelectorAll("button").forEach((b) => (b.onclick = () => setRegion(b.dataset.r)));
document.querySelectorAll("#tabs button").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));
window.addEventListener("resize", () => Object.values(charts).forEach((c) => c.resize()));
// 주소 끝에 #t2처럼 탭을, #t1:강남_202510_094(상권)·#t1:강남_dong_11680510(행정동)처럼 탭과 단위를, #t4:2025-08-02처럼 날짜를 적으면 그 상태로 연다
const [hTab, hSel] = decodeURIComponent(location.hash.slice(1)).split(":");
renderDefNote(hTab === "t6");
const tab0 = INIT[hTab] ? hTab : "t1";
if (tab0 === "t4" && hSel && D.days.includes(hSel)) state.day4 = D.days.indexOf(hSel);
else if (hSel && findFeature(hSel)) {
  const reg = hSel.split("_")[0];
  if (D.regions.includes(reg)) { state.region = reg; $("regionSwitch").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.r === reg)); }
  if (tab0 === "t2" && !isDong(hSel)) state.m2 = hSel;
  else { state.sel1 = hSel; if (isDong(hSel)) state.unit = "dong"; }
}
showTab(tab0);
window.scrollTo(0, 0);
