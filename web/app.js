"use strict";
// 이상기상과 상권 매출 웹페이지 (탭 5개: 지원 대상 찾기, 우리 상권, 날씨와 매출의 관계, 날짜로 보기, 방법과 한계).
// 데이터는 09 노트북(웹페이지 데이터 만들기)이 만든 data/data.js(window.WEB_DATA)뿐이다. 지도는 행정동·상권 경계를 SVG로 그린다(배경지도 없음).
// 브라우저에서 모형을 다시 맞추지 않는다. 브라우저 계산은 아래뿐이다.
//   1) 날씨 효과: 업종 묶음마다 exp(기온 곡선(일최고기온) + 강수 곡선(일강수량)) − 1. 곡선은 팀 모형(업종별 HGAM)에 날씨 값 하나만 바꿔 넣은
//      log 비율이다(data.js curves). 격자 사이는 선형 보간이고, 2025년 관측 범위 밖은 끝값이다
//   2) 직접 조정(탭 1·2): 단위 변화율 = Σ 추정 매출 × 묶음 효과 ÷ Σ 추정 매출(효과가 있는 묶음), 하루 변화 = 7~12월 하루 평균 추정 매출 × 변화율 (프리셋과 같은 가중)
//   3) 날짜로 보기(탭 4): 단위의 그날 매출 = Σ 지역 묶음의 그날 매출 × 단위의 몫, 날씨를 바꾸면 = 그날 매출 × exp(곡선(바꾼 날씨) − 곡선(그날 실제 날씨))
//   4) 매출선(탭 2): 지역 일별 매출 × 상권의 몫 × 연령 보정 계수 (08 노트북의 배분 규칙과 같음)
// 프리셋(관측된 이상기상일의 효과, 95% 구간·등급)은 08·09 노트북이 계산한 값을 그대로 보여 준다. 금액은 만 원 단위로 다룬다
window.addEventListener("error", (e) => {   // 스크립트 오류를 화면에 알린다 (data.js 없음, 라이브러리 로드 실패 등)
  const box = document.getElementById("errbox");
  if (box) { box.classList.add("on"); box.textContent = "페이지를 여는 중 문제가 생겼습니다: " + (e.message || e) + " (data/data.js와 vendor/ 폴더를 확인하세요)"; }
});
const D = window.WEB_DATA;
const DAYS = D.days;
const N_DAYS = DAYS.length;
const ALL = "전체";
const OTHER = D.groups.find((g) => !g.market).id;          // 상권 추정 제외 업종 묶음
const GROUP_IDS = D.groups.map((g) => g.id);
const GROUP_NAME = Object.fromEntries(D.groups.map((g) => [g.id, g.name]));
const EVENT_KR = D.meta.event_kr;
const CURVES = D.curves;
const RECORDS = CURVES.records;
const MAP_SETTINGS = D.meta.map;
const PLAY = D.meta.date_view;
const MARKETS = D.market_sets[D.default_set];             // 상권 (밀집 중심)
const DONGS = D.dong_set;                                  // 행정동 층
const WEEK = ["일", "월", "화", "수", "목", "금", "토"];
const MODEL_KR = "팀 모형(업종별 HGAM)";
const NO_EFFECT = "팀 모형의 분석 업종 13개에 없어 효과가 없습니다";
const HAS_CI = D.filter_effects.some((r) => r.lo != null && r.hi != null);   // 프리셋 효과에 95% 구간이 있는가 (팀 모형 HGAM은 있음)
const PRESET_ONLY = HAS_CI ? "95% 구간·등급" : "등급";     // 프리셋에서만 보여 주는 것 (지역 안 상대 순위)
const REGION_COLOR = { [D.regions[0]]: "#227f77", [D.regions[1]]: "#c0843f" };
// 상권 정의는 밀집 중심 하나다 (data.js의 market_sets.main). 주소에 지금 쓰지 않는 ?def=, ?compare=, #t6이 있으면 메인 정의로 열고 안내만 한다
const OLD_PARAMS = ["def", "compare"].filter((k) => new URLSearchParams(location.search).has(k));
const state = {
  region: D.regions[0], tab: "t1",
  // 시나리오 (탭 1·2가 함께 씀): 프리셋(관측된 이상기상일) 또는 직접 조정. temp = null이면 기준 기온, rain = 일강수량 mm
  mode: "preset", event: D.meta.preset_order[0], temp: null, rain: 0, record: null,
  // 탭 1: 단위·지도 색·순위, 고른 단위(pick1), 확대한 행정동(dong1)과 그 안에서 고른 상권(piece1), 상세 표의 범위·비중·강조 업종
  unit1: "market", metric1: "rate", rankBy: "rate", pick1: null, dong1: null, piece1: null, scope1: "dong", ratio1: "store", industry1: null,
  // 탭 2: 상권·업종 묶음·연령대
  market2: null, group2: ALL, age2: ALL,
  // 탭 3: 업종 묶음
  group3: ALL,
  // 탭 4: 날짜, 바꾼 날씨(null이면 그날 실제), 확대한 행정동과 상권, 재생
  day4: 0, temp4: null, rain4: null, dong4: null, piece4: null, scope4: "dong", ratio4: "store", industry4: null,
  timer: null, playLeft: null, playMs: PLAY.play_ms,
};
const charts = {};
const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------ 표시 도우미
const formatNumber = (value, digits = 1) => Number(value).toLocaleString("ko-KR", { maximumFractionDigits: digits });
const signOf = (value) => (value > 0 ? "+" : value < 0 ? "−" : "");
function money(manwon, signed = false) {   // 만 원 → "1.23억 원", "456만 원", "3,200원"
  if (manwon == null || !Number.isFinite(manwon)) return "–";
  const size = Math.abs(manwon);
  const sign = manwon < 0 ? "−" : signed && size > 0 ? "+" : "";
  if (size >= 1e4) return sign + formatNumber(size / 1e4, 2) + "억 원";
  if (size >= 1) return sign + formatNumber(size, 0) + "만 원";
  return sign + formatNumber(size * 1e4, 0) + "원";
}
function percent(value, digits = 1) {
  if (value == null || !Number.isFinite(value)) return "–";
  const rounded = Number(Math.abs(value).toFixed(digits));
  return (rounded === 0 ? "" : signOf(value)) + rounded.toFixed(digits) + "%";
}
const percentRange = (low, high, digits = 1) => (low == null || high == null ? "–" : `${percent(low, digits)} ~ ${percent(high, digits)}`);
const temperature = (t) => `${formatNumber(t, 1)}℃`;
const rainText = (mm) => (mm <= 0 ? "비 없음" : `${formatNumber(mm, 1)}mm`);
const tone = (value) => (value == null || Math.abs(value) < 1e-9 ? "neutral" : value < 0 ? "down" : "up");
const mean = (values) => values.reduce((sum, v) => sum + v, 0) / Math.max(values.length, 1);
const sum = (values) => values.reduce((total, v) => total + v, 0);
function quantile(sorted, p) {
  if (!sorted.length) return null;
  const position = (sorted.length - 1) * p;
  const low = Math.floor(position);
  const high = Math.ceil(position);
  return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
}
function table(rows, cols) {   // 첫 열은 글, 나머지는 숫자(오른쪽 정렬). col.f(값, 행)로 칸 글을 만든다
  const head = cols.map((c) => `<th class="${c.text ? "text" : ""}">${c.label}</th>`).join("");
  const body = rows.map((r) => "<tr>" + cols.map((c) => `<td class="${c.text ? "text" : ""}">${c.f ? c.f(r[c.k], r) : (r[c.k] ?? "–")}</td>`).join("") + "</tr>").join("");
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}
function dateLabel(day) {
  const date = new Date(DAYS[day] + "T00:00:00");
  return `${DAYS[day]} (${WEEK[date.getDay()]})`;
}

// ------------------------------------------------------------------ 색 (A 화면과 같은 색: 기준 = 청록 농도, 감소 = 빨강, 증가 = 청록)
const NEUTRAL = [237, 243, 237];
const BASE_COLOR = [92, 150, 139];
const DOWN_COLOR = [202, 106, 91];
const UP_COLOR = [59, 146, 126];
const NO_VALUE = "#e3e7e3";                                // 추정 불가
function mixColor(target, amount) { return `rgb(${NEUTRAL.map((v, i) => Math.round(v + (target[i] - v) * amount)).join(",")})`; }
function amountFill(value, max, target = BASE_COLOR) {   // 금액의 크기 → 농도 (제곱근 눈금, A 화면과 같음)
  if (value == null || !Number.isFinite(value)) return NO_VALUE;
  return mixColor(target, Math.sqrt(Math.max(0, value) / (max || 1)) * 0.8);
}
function divergingFill(value, scale) {   // 감소 = 빨강, 증가 = 청록, |값| ÷ scale이 1이면 가장 진함
  if (value == null || !Number.isFinite(value)) return NO_VALUE;
  return mixColor(value < 0 ? DOWN_COLOR : UP_COLOR, Math.min(1, Math.abs(value) / (scale || 1)) * 0.85);
}
function divergingLegend(scale, format) {
  return `<span>${format(-scale)}</span><span class="colorbar" style="background:linear-gradient(90deg,${divergingFill(-scale, scale)},${divergingFill(0, scale)},${divergingFill(scale, scale)})"></span><span>${format(scale)}</span>`;
}
// 업종 색: 지도 상권 색·업종 표·구성 막대가 같은 색을 쓴다 (data.js groups 순서)
const INDUSTRY_PALETTE = ["#278d85", "#bf9966", "#8d79ac", "#d68165", "#6f9fbb", "#9ba956", "#a38369", "#63a99c", "#c19bbb", "#7b96a1", "#af9763", "#7d89bb", "#ab735f",
  "#99b18e", "#d0a74c", "#7d8c77", "#a85f8e", "#587a9e", "#ba844b", "#769b67", "#8d6a4b", "#5ca1b0", "#c06b74", "#6b76a7", "#8a9694", "#b5b2a2"];
const industryColor = (id) => INDUSTRY_PALETTE[GROUP_IDS.indexOf(id)] || "#aaa";
const shortName = (id) => (GROUP_NAME[id] || id || "").replace(/^\d+\s*/, "");

// ------------------------------------------------------------------ 단위 (상권: 밀집 중심, 행정동)
const featureById = {};
for (const layer of [MARKETS, DONGS]) for (const f of layer.markets_geo.features) featureById[f.properties.market_id] = f;
const dongIndexById = Object.fromEntries(DONGS.markets_geo.features.map((f, i) => [f.properties.market_id, i]));   // 점포의 행정동 번호와 같은 순서
const featureCache = {};
function featuresOf(layer, region) {
  const key = (layer === DONGS ? "dong|" : "market|") + region;
  if (!featureCache[key]) featureCache[key] = layer.markets_geo.features.filter((f) => f.properties.region === region);
  return featureCache[key];
}
const isDong = (id) => String(id).includes("_dong_");
const layerOf = (id) => (isDong(id) ? DONGS : MARKETS);
const compositionOf = (id) => layerOf(id).market_comp[id] || {};
function unitName(id) {
  const f = featureById[id];
  if (!f) return id;
  return isDong(id) ? f.properties.name : `상권 ${f.properties.label}`;
}
function dominantIndustry(marketId) {   // 상권 전체에서 점포가 가장 많은 업종 묶음 (상권 추정 제외 업종은 빼고)
  const entries = Object.entries(MARKETS.market_comp[marketId] || {}).filter(([g, c]) => c.n > 0 && g !== OTHER);
  entries.sort((a, b) => b[1].n - a[1].n || a[0].localeCompare(b[0]));
  return entries.length ? entries[0][0] : null;
}
const piecesOf = (dongId) => DONGS.pieces[dongId] || [];
const dailyBase = (comp) => sum(Object.values(comp).map((c) => c.est)) / N_DAYS;   // 7~12월 하루 평균 추정 매출 (만 원)

// ------------------------------------------------------------------ 날씨 곡선 (팀 모형, 지역 × 업종 묶음)
function interpolate(grid, values, x) {   // 격자 사이 선형 보간, 격자 밖은 끝값
  const last = grid.length - 1;
  if (x <= grid[0]) return values[0];
  if (x >= grid[last]) return values[last];
  let low = 0;
  let high = last;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (grid[middle] <= x) low = middle; else high = middle;
  }
  return values[low] + (values[high] - values[low]) * ((x - grid[low]) / (grid[high] - grid[low]));
}
function tempLog(region, group, temp) {   // 기온 곡선: log(예측(그 기온, 0mm) ÷ 예측(기준 기온, 0mm))
  const values = CURVES.temp.lr[region]?.[group];
  return values ? interpolate(CURVES.temp_grid, values, temp) : null;
}
function rainLog(region, group, mm) {   // 강수 곡선: log(예측(기준 기온, 그 일강수량) ÷ 예측(기준 기온, 0mm))
  const values = CURVES.rain.lr[region]?.[group];
  return values ? interpolate(CURVES.rain_grid, values, mm) : null;
}
function weatherLog(region, group, temp, rain) {   // HGAM은 두 곡선을 더하는 꼴 (기준 기온·0mm 대비 log 비율)
  const t = tempLog(region, group, temp);
  const r = rainLog(region, group, rain);
  return t == null || r == null ? null : t + r;
}
function groupEffect(region, group, temp, rain) {   // 묶음 효과 (비율 − 1). 곡선이 없으면 null
  const log = weatherLog(region, group, temp, rain);
  return log == null ? null : Math.expm1(log);
}
const modelGroups = (region) => GROUP_IDS.filter((g) => CURVES.temp.lr[region]?.[g] != null);   // 팀 모형 효과가 있는 업종 묶음
const baseTemp = (region) => CURVES.base_temp[region];
const monthCache = {};
function monthWeather(region, month) {   // 2025년 그 달의 일최고기온 범위와 최대 일강수량
  const key = region + month;
  if (!monthCache[key]) {
    const w = D.weather[region];
    const days = DAYS.map((_, i) => i).filter((i) => +DAYS[i].slice(5, 7) === month);
    monthCache[key] = { tmin: Math.min(...days.map((i) => w.tmax[i])), tmax: Math.max(...days.map((i) => w.tmax[i])), rainMax: Math.max(...days.map((i) => w.rain_mm[i])) };
  }
  return monthCache[key];
}
function weatherFlags(region, temp, rain, month = null) {   // 바꾼 날씨가 2025년 자료 밖이면 알림
  const flags = [];
  if (temp > CURVES.obs_max[region]) flags.push(`기온 곡선은 2025년 ${region} 관측 최고 ${temperature(CURVES.obs_max[region])}에서 멈춥니다. 그 위의 기온은 모두 같은 값입니다.`);
  if (temp < CURVES.obs_min[region]) flags.push(`기온 곡선은 2025년 ${region} 관측 최저 ${temperature(CURVES.obs_min[region])}에서 멈춥니다.`);
  if (rain > CURVES.rain_obs_max[region]) flags.push(`강수 곡선은 2025년 ${region} 관측 최대 일강수량 ${rainText(CURVES.rain_obs_max[region])}에서 멈춥니다. 그보다 많은 비는 모두 같은 값입니다.`);
  if (month != null) {
    const m = monthWeather(region, month);
    if (temp < m.tmin - 1e-9 || temp > m.tmax + 1e-9) {
      flags.push(`2025년 ${month}월 ${region}의 일최고기온은 ${temperature(m.tmin)}~${temperature(m.tmax)}였습니다. 이 기온은 그 달에 관측되지 않았고, 모형은 달마다 다른 기온 반응을 두지 않아 7~12월 전체에서 맞춘 곡선 하나를 그대로 씁니다.`);
    }
    if (rain > m.rainMax + 1e-9 && rain <= CURVES.rain_obs_max[region]) flags.push(`2025년 ${month}월 ${region}의 가장 많은 일강수량(${rainText(m.rainMax)})보다 많은 비입니다.`);
  }
  return flags;
}
const flagHtml = (flags) => flags.map((f) => `<div class="flag">${f}</div>`).join("");

// ------------------------------------------------------------------ 직접 조정 값 (탭 1·2): 기준 기온·0mm 대비, 프리셋과 같은 가중
const scenarioTemp = () => (state.temp == null ? baseTemp(state.region) : state.temp);
const scenarioLabel = () => (state.mode === "preset" ? EVENT_KR[state.event] : `${temperature(scenarioTemp())} · ${rainText(state.rain)}`);
function directUnitValue(region, comp, only = null) {   // → 변화율(%)·하루 변화(만 원)·하루 평균 추정 매출·묶음 기여(%p)
  const bundles = only ? (comp[only] ? [only] : []) : Object.keys(comp);
  let weighted = 0;
  let covered = 0;
  let total = 0;
  const parts = [];
  for (const bundle of bundles) {
    const est = comp[bundle].est;
    total += est;
    const effect = groupEffect(region, bundle, scenarioTemp(), state.rain);
    if (effect == null) continue;
    weighted += est * effect;
    covered += est;
    parts.push({ bundle, est, effect });
  }
  const base = total / N_DAYS;
  if (!(covered > 0)) return { rate: null, change: null, base, parts: [] };
  const rate = (weighted / covered) * 100;
  return { rate, change: (base * rate) / 100, base, parts: parts.map((p) => ({ bundle: p.bundle, value: ((p.est * p.effect) / covered) * 100 })) };
}
function regionDaily(region, group) { return mean(D.region_daily[region][`${group}|${ALL}`] || [0]); }   // 7~12월 하루 평균 실제 매출 (만 원)
function directRegionValue(region, group = ALL) {   // 지역: 효과가 있는 묶음의 매출로 가중 (효과가 없는 묶음 매출에는 곱하지 않음)
  if (group !== ALL) {
    const effect = groupEffect(region, group, scenarioTemp(), state.rain);
    const daily = regionDaily(region, group);
    return effect == null ? { rate: null, change: null, base: daily, parts: [] } : { rate: effect * 100, change: daily * effect, base: daily, parts: [] };
  }
  const having = modelGroups(region);
  const sales = having.map((g) => regionDaily(region, g));
  const covered = sum(sales);
  const effects = having.map((g) => groupEffect(region, g, scenarioTemp(), state.rain));
  const rate = (sum(effects.map((e, i) => e * sales[i])) / covered) * 100;
  const parts = having.map((g, i) => ({ bundle: g, value: ((effects[i] * sales[i]) / covered) * 100 }));
  return { rate, change: (covered * rate) / 100, base: covered, parts, coveredShare: covered / regionDaily(region, ALL) };
}
function presetUnitValues(layer, region, event) {   // 프리셋: 08·09 노트북이 계산한 단위 변화율·구간·등급·하루 변화
  const out = {};
  for (const r of layer.amounts) {
    if (r.region !== region || r.event !== event) continue;
    out[r.market_id] = { rate: r.rate, lo: r.lo, hi: r.hi, grade: r.grade, change: r.change_day / 1e4, changeLow: r.change_day_lo / 1e4,
      changeHigh: r.change_day_hi / 1e4, base: r.est_daily / 1e4, days: r.n_event_days };
  }
  return out;
}
function directUnitValues(layer, region) {
  const out = {};
  for (const f of featuresOf(layer, region)) out[f.properties.market_id] = directUnitValue(region, layer.market_comp[f.properties.market_id] || {});
  return out;
}

// ------------------------------------------------------------------ 지도 (SVG). 지역 전체 = 등각 투영(판 두께), 행정동 확대 = 북쪽 위 고정
const SVG_NS = "http://www.w3.org/2000/svg";
const MAP_W = 620;
const MAP_H = 440;
function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}
function svgTitle(node, text) { const t = svgEl("title"); t.textContent = text; node.append(t); return node; }
const polygonsOf = (geometry) => (geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates);
function boundsOf(features) {
  const b = [180, 90, -180, -90];
  for (const f of features) for (const polygon of polygonsOf(f.geometry)) for (const ring of polygon) for (const [lon, lat] of ring) {
    b[0] = Math.min(b[0], lon); b[1] = Math.min(b[1], lat); b[2] = Math.max(b[2], lon); b[3] = Math.max(b[3], lat);
  }
  return b;
}
function padBounds(b) {   // 범위 긴 변의 frame_pad만큼 바깥 여백 (경도는 위도 cos으로 맞춤)
  const cos = Math.cos((((b[1] + b[3]) / 2) * Math.PI) / 180);
  const pad = Math.max((b[2] - b[0]) * cos, b[3] - b[1]) * MAP_SETTINGS.frame_pad;
  return [b[0] - pad / cos, b[1] - pad, b[2] + pad / cos, b[3] + pad];
}
function makeProjection(points, isometric) {   // 경위도 → 화면 좌표. points(맞출 범위의 경위도 점들)가 가운데 510 × 330 안에 들게 맞춤
  const lons = points.map((p) => p[0]);
  const lats = points.map((p) => p[1]);
  const centerLon = (Math.min(...lons) + Math.max(...lons)) / 2;
  const centerLat = (Math.min(...lats) + Math.max(...lats)) / 2;
  const cos = Math.cos((centerLat * Math.PI) / 180);
  const raw = (point) => {
    const x = (point[0] - centerLon) * cos;
    const y = -(point[1] - centerLat);
    return isometric ? [(x - y) * 0.866, (x + y) * 0.5] : [x, y];
  };
  const projected = points.map(raw);
  const xs = projected.map((p) => p[0]);
  const ys = projected.map((p) => p[1]);
  const minX = Math.min(...xs);
  const minY = Math.min(...ys);
  const width = Math.max(...xs) - minX;
  const height = Math.max(...ys) - minY;
  const scale = Math.min(510 / Math.max(width, 1e-9), 330 / Math.max(height, 1e-9));
  const offsetX = (MAP_W - width * scale) / 2;
  const offsetY = (MAP_H - height * scale) / 2;
  return (point) => {
    const q = raw(point);
    return [offsetX + (q[0] - minX) * scale, offsetY + (q[1] - minY) * scale];
  };
}
function pathOf(geometry, project) {
  return polygonsOf(geometry).map((polygon) => polygon.map((ring) => "M" + ring.map((p) => project(p).map((v) => v.toFixed(1)).join(",")).join("L") + "Z").join("")).join("");
}
const inside = (q) => q[0] >= 0 && q[0] <= MAP_W && q[1] >= 0 && q[1] <= MAP_H;
function pickable(node, label, onPick) {
  node.setAttribute("tabindex", 0);
  node.setAttribute("role", "button");
  node.setAttribute("aria-label", label);
  node.onclick = onPick;
  node.onkeydown = (e) => { if (e.key === "Enter") onPick(); };
}
const overviewCache = {};
function overviewProjection(region) {   // 지역 전체 지도의 투영: 범위 = settings.md web.map.overview_frame의 경계 꼭짓점 전부 (등각 투영이라 상자 모서리가 아닌 실제 점으로 맞춤)
  if (!overviewCache[region]) {
    const frame = MAP_SETTINGS.overview_frame[region] === "markets" ? featuresOf(MARKETS, region) : featuresOf(DONGS, region);
    const points = [];
    for (const f of frame) for (const polygon of polygonsOf(f.geometry)) for (const ring of polygon) points.push(...ring);
    overviewCache[region] = makeProjection(points, true);
  }
  return overviewCache[region];
}
function drawOverview(svgId, view) {
  // view: region, unit("dong"·"market"), fill(id), labelLines(id) → [이름, 값] (행정동 단위만), tooltip(id), selected, onPick(id)
  const svg = $(svgId);
  svg.replaceChildren();
  svg.dataset.view = "overview";
  const project = overviewProjection(view.region);
  const dongs = featuresOf(DONGS, view.region);
  const slab = svgEl("g", { transform: "translate(0,6)" });
  for (const f of dongs) slab.append(svgEl("path", { d: pathOf(f.geometry, project), class: "slab", "fill-rule": "evenodd" }));
  svg.append(slab);
  if (view.unit === "dong") {
    for (const f of dongs) {
      const id = f.properties.market_id;
      const path = svgEl("path", { d: pathOf(f.geometry, project), fill: view.fill(id), class: "surface" + (view.selected === id ? " selected" : ""), "fill-rule": "evenodd" });
      pickable(path, unitName(id), () => view.onPick(id));
      svg.append(svgTitle(path, view.tooltip(id)));
    }
    drawDongLabels(svg, dongs, project, view);
    return;
  }
  for (const f of dongs) svg.append(svgEl("path", { d: pathOf(f.geometry, project), fill: "#eef3ee", class: "surface quiet", "fill-rule": "evenodd" }));
  const markets = featuresOf(MARKETS, view.region);
  for (const f of markets) {
    const id = f.properties.market_id;
    const path = svgEl("path", { d: pathOf(f.geometry, project), fill: view.fill(id), class: "unit-market" + (view.selected === id ? " selected" : ""), "fill-rule": "evenodd" });
    pickable(path, unitName(id), () => view.onPick(id));
    svg.append(svgTitle(path, view.tooltip(id)));
  }
  for (const f of markets) {
    const q = project([f.properties.lon, f.properties.lat]);
    const text = svgEl("text", { x: q[0], y: q[1] + 3, class: "marketname small", "text-anchor": "middle" });
    text.textContent = f.properties.label;
    svg.append(text);
  }
}
function drawDongLabels(svg, dongs, project, view) {   // 행정동 이름표: 서로 겹치지 않게 밀어 내고 지시선으로 잇는다 (A 화면과 같은 방식)
  const labels = dongs.map((f) => {
    const q = project([f.properties.lon, f.properties.lat]);
    return { id: f.properties.market_id, anchor: q, x: q[0], y: q[1] };
  }).filter((l) => inside(l.anchor));
  for (let step = 0; step < 130; step++) {
    for (let i = 0; i < labels.length; i++) for (let j = i + 1; j < labels.length; j++) {
      const a = labels[i];
      const b = labels[j];
      const dx = a.x - b.x;
      const dy = a.y - b.y;
      if (Math.abs(dx) < 75 && Math.abs(dy) < 34) {
        const sign = dy === 0 ? 1 : Math.sign(dy);
        a.y += sign; b.y -= sign;
        a.x += dx >= 0 ? 0.35 : -0.35; b.x -= dx >= 0 ? 0.35 : -0.35;
      }
    }
    for (const l of labels) {
      l.x = Math.max(42, Math.min(MAP_W - 42, l.x));
      l.y = Math.max(22, Math.min(MAP_H - 22, l.y));
      l.x += (l.anchor[0] - l.x) * 0.003;
      l.y += (l.anchor[1] - l.y) * 0.003;
    }
  }
  for (const l of labels) {
    svg.append(svgEl("line", { x1: l.anchor[0], y1: l.anchor[1], x2: l.x, y2: l.y, class: "leader" }));
    const group = svgEl("g", { transform: `translate(${l.x.toFixed(1)},${l.y.toFixed(1)})`, class: "dong-label" });
    group.append(svgEl("rect", { x: -35, y: -14, width: 70, height: 30, rx: 5 }));
    const lines = view.labelLines(l.id);
    [[lines[0], -3, "name"], [lines[1], 10, "value"]].forEach(([text, y, cls]) => {
      const node = svgEl("text", { x: 0, y, "text-anchor": "middle", class: cls });
      node.textContent = text;
      group.append(node);
    });
    pickable(group, unitName(l.id) + " 상세", () => view.onPick(l.id));
    svg.append(group);
  }
}
function detailCorners(dongId) {   // 행정동 확대 범위 = 행정동 + 그 안 상권 조각의 원래 상권 전체, 여백 frame_pad (북쪽 위라 상자 모서리 네 점)
  const features = [featureById[dongId], ...piecesOf(dongId).map((p) => featureById[p.market_id]).filter(Boolean)];
  const b = padBounds(boundsOf(features));
  return [[b[0], b[1]], [b[0], b[3]], [b[2], b[1]], [b[2], b[3]]];
}
function drawDetail(svgId, view) {
  // view: region, dongId, tint(행정동 바탕색), selectedMarket, industry(강조 업종), onPickMarket(id)
  // 상권 조각 = 원래 상권 경계를 행정동 경계로 잘라 그린 것(clipPath). 색 = 원래 상권 전체의 대표 업종. 회색 = 인접 행정동·상권
  const svg = $(svgId);
  svg.replaceChildren();
  svg.dataset.view = "detail";
  const project = makeProjection(detailCorners(view.dongId), false);
  const dong = featureById[view.dongId];
  const dongPath = pathOf(dong.geometry, project);
  const defs = svgEl("defs");
  const clip = svgEl("clipPath", { id: svgId + "-clip" });
  clip.append(svgEl("path", { d: dongPath, "fill-rule": "evenodd", "clip-rule": "evenodd" }));
  defs.append(clip);
  svg.append(defs);
  for (const f of featuresOf(DONGS, view.region)) {
    if (f.properties.market_id === view.dongId) continue;
    svg.append(svgEl("path", { d: pathOf(f.geometry, project), class: "context-dong", "fill-rule": "evenodd" }));
    const q = project([f.properties.lon, f.properties.lat]);
    if (inside(q)) {
      const name = svgEl("text", { x: q[0], y: q[1], class: "context-name", "text-anchor": "middle" });
      name.textContent = f.properties.name;
      svg.append(name);
    }
  }
  for (const f of featuresOf(MARKETS, view.region)) {
    svg.append(svgTitle(svgEl("path", { d: pathOf(f.geometry, project), class: "context-market", "fill-rule": "evenodd" }),
      `원래 상권 ${f.properties.label} · 선택 동 밖은 회색`));
  }
  svg.append(svgEl("path", { d: dongPath, fill: view.tint, class: "surface quiet", "fill-rule": "evenodd" }));
  const group = svgEl("g", { "clip-path": `url(#${svgId}-clip)` });
  const stores = D.stores[view.region];
  const dongIndex = dongIndexById[view.dongId];
  for (let i = 0; i < stores.dong.length; i++) {
    if (stores.dong[i] !== dongIndex) continue;
    const q = project([stores.lon[i] / 1e5, stores.lat[i] / 1e5]);
    group.append(svgEl("circle", { cx: q[0].toFixed(1), cy: q[1].toFixed(1), r: 1.3, class: "marker" }));
  }
  for (const piece of piecesOf(view.dongId)) {
    const market = featureById[piece.market_id];
    if (!market) continue;
    const industry = dominantIndustry(piece.market_id);
    const selected = view.selectedMarket === piece.market_id;
    const path = svgEl("path", { d: pathOf(market.geometry, project), class: "market" + (selected ? " selected" : ""), "fill-rule": "evenodd" });
    path.style.fill = industryColor(industry);
    path.style.stroke = industryColor(industry);
    path.style.fillOpacity = selected ? ".65" : ".38";
    if (view.industry && view.industry !== industry) path.style.opacity = ".15";
    pickable(path, `상권 ${piece.label} · 대표 업종 ${shortName(industry)}`, () => view.onPickMarket(piece.market_id));
    group.append(svgTitle(path, `상권 ${piece.label} · 원래 상권 전체 대표 업종: ${shortName(industry)} · 누르면 상권 표`));
    const q = project([piece.lon, piece.lat]);
    const name = svgEl("text", { x: q[0], y: q[1], class: "marketname", "text-anchor": "middle" });
    name.textContent = "상권 " + piece.label;
    group.append(name);
  }
  for (const station of D.stations[view.region] || []) {
    const q = project([station.lon, station.lat]);
    group.append(svgEl("rect", { x: q[0] - 4, y: q[1] - 4, width: 8, height: 8, rx: 2, class: "station" }));
    const text = svgEl("text", { x: q[0] + 6, y: q[1] - 5, class: "stationname" });
    text.textContent = station.name + "역";
    group.append(text);
  }
  svg.append(group);
  svg.append(svgEl("path", { d: dongPath, class: "selected-boundary", "fill-rule": "evenodd" }));
  const axis = svgEl("g", { class: "north-axis" });
  axis.append(svgEl("path", { d: "M24 46L24 22M20 28L24 22L28 28", fill: "none", stroke: "#617469", "stroke-width": 1.2 }));
  const north = svgEl("text", { x: 24, y: 16, "text-anchor": "middle" });
  north.textContent = "북";
  axis.append(north);
  svg.append(axis);
}

// ------------------------------------------------------------------ 업종 상세 카드 (탭 1·4): 구성 막대, 점포·매출 비중, 업종별 기준·변경 매출, 상권 목록
function countsOf(unitId, region) {   // 업종 묶음별 점포 수 (지역이면 행정동 구성의 합)
  if (unitId) return Object.fromEntries(Object.entries(compositionOf(unitId)).map(([g, c]) => [g, c.n || 0]));
  const counts = {};
  for (const f of featuresOf(DONGS, region)) for (const [g, c] of Object.entries(DONGS.market_comp[f.properties.market_id] || {})) counts[g] = (counts[g] || 0) + (c.n || 0);
  return counts;
}
function detailRows(counts, values) {   // values: {묶음: {base, change}} 만 원/일, change = null이면 모형 미적용
  const countTotal = sum(Object.values(counts));
  const salesTotal = sum(Object.values(values).map((v) => v.base || 0));
  return GROUP_IDS.map((id) => {
    const v = values[id];
    const base = v ? v.base : null;
    const change = v && v.change != null ? v.change : null;
    return { id, name: shortName(id), color: industryColor(id), count: counts[id] || 0, storeRatio: countTotal ? (counts[id] || 0) / countTotal : 0,
      salesRatio: base == null || !salesTotal ? null : base / salesTotal, base, change, changed: base == null || change == null ? null : base + change,
      rate: base > 0 && change != null ? (change / base) * 100 : null };
  });
}
function swatch(color) { return `<span class="industry-swatch" style="background:${color}" aria-hidden="true"></span>`; }
function renderDetail(containerId, view) {
  // view: empty(빈 화면 글, 있으면 그것만), title, subtitle, badge, scope({current, marketEnabled}), rows, ratio, industry, ratioNotes{store, sales},
  //   baseLabel·changedLabel(표 열 이름), pieces(상권 조각 목록 또는 null), selectedMarket, marketInfo, note, on{scope, ratio, industry, market}
  const el = $(containerId);
  if (view.empty) { el.innerHTML = `<div class="empty">${view.empty}</div>`; return; }
  const key = view.ratio === "store" ? "storeRatio" : "salesRatio";
  const bars = view.rows.filter((r) => r[key] > 0).map((r) =>
    `<span data-industry="${r.id}" style="width:${r[key] * 100}%;background:${r.color}" title="${r.name} ${formatNumber(r[key] * 100, 2)}%"></span>`).join("");
  const sorted = [...view.rows].sort((a, b) => (b[key] || 0) - (a[key] || 0) || b.count - a.count);
  const rowHtml = sorted.filter((r) => r.count > 0 || r.base != null).map((r) => `<tr class="${view.industry === r.id ? "industry-focused" : ""}">
      <td><button class="industry-link" data-industry="${r.id}" title="지도에서 이 대표 업종의 상권 강조">${swatch(r.color)}${r.name}</button>
        <small>${formatNumber(r.count, 0)}개${r.change == null ? " · 모형 미적용" : ""}</small></td>
      <td>${r[key] == null ? "–" : formatNumber(r[key] * 100, 2) + "%"}</td><td>${money(r.base)}</td><td>${money(r.changed)}</td>
      <td class="${tone(r.change)}">${r.change == null ? "–" : `${money(r.change, true)} (${percent(r.rate, 2)})`}</td></tr>`).join("");
  const scope = view.scope ? `<div class="detail-scope"><button data-scope="dong" class="${view.scope.current === "dong" ? "on" : ""}">행정동 전체</button>
      <button data-scope="market" class="${view.scope.current === "market" ? "on" : ""}" ${view.scope.marketEnabled ? "" : "disabled"}>선택 상권 전체</button></div>` : "";
  const pieces = view.pieces ? `<div class="market-tip">표의 색은 구성 막대와 지도 상권의 대표 업종 색입니다. 업종을 누르면 그 업종이 대표인 상권이 강조됩니다.</div>
      <div class="marketinfo">${view.marketInfo}</div><div class="market-list-caption">색 = 원래 상권 전체의 점포 수 기준 대표 업종</div>
      <div class="marketlist">${view.pieces.map((p) => { const industry = dominantIndustry(p.market_id);
        return `<button data-market="${p.market_id}" class="${view.selectedMarket === p.market_id ? "on" : ""}">${swatch(industryColor(industry))}상권 ${p.label} · ${shortName(industry)}</button>`; }).join("")}</div>` : "";
  el.innerHTML = `<div class="detailhead"><div><h2>${view.title}</h2><p>${view.subtitle}</p></div><span class="quiet">${view.badge}</span></div>${scope}
    <div class="composition"><div class="bars">${bars}</div></div>
    <div class="detailtools"><div class="ratios"><button data-ratio="store" class="${view.ratio === "store" ? "on" : ""}">점포 비중</button>
      <button data-ratio="sales" class="${view.ratio === "sales" ? "on" : ""}">매출 비중</button></div><span class="quiet">${view.ratioNotes[view.ratio]}</span></div>
    <div class="scroll"><table><thead><tr><th>업종 · 색</th><th>${view.ratio === "store" ? "점포 비중" : "매출 비중"}</th><th>${view.baseLabel}</th><th>${view.changedLabel}</th><th>증감액 (증감률)</th></tr></thead>
      <tbody>${rowHtml}</tbody></table></div>${pieces}<div class="detailnote">${view.note}</div>`;
  el.querySelectorAll("[data-scope]").forEach((b) => (b.onclick = () => view.on.scope(b.dataset.scope)));
  el.querySelectorAll("[data-ratio]").forEach((b) => (b.onclick = () => view.on.ratio(b.dataset.ratio)));
  el.querySelectorAll("[data-industry]").forEach((b) => (b.onclick = () => view.on.industry(b.dataset.industry)));
  el.querySelectorAll("[data-market]").forEach((b) => (b.onclick = () => view.on.market(b.dataset.market)));
}

// ------------------------------------------------------------------ 시나리오 조작부 (탭 1·2가 같은 상태를 씀)
function rangeTicks(values, format) { return values.map((v) => `<span>${format(v)}</span>`).join(""); }
function renderScenario(containerId, withPreset) {
  const region = state.region;
  const el = $(containerId);
  const preset = withPreset && state.mode === "preset";
  const recordButtons = Object.entries(RECORDS).map(([k, r]) => `<button class="wide ${state.record === k ? "on" : ""}" data-record="${k}">${r.label}</button>`).join("");
  let html = "";
  if (withPreset) {
    html += `<div class="control"><div class="label">시나리오 방식</div><div class="choices">
      <button data-mode="preset" class="${state.mode === "preset" ? "on" : ""}">프리셋</button><button data-mode="direct" class="${state.mode === "direct" ? "on" : ""}">직접 조정</button></div></div>`;
  }
  if (preset) {
    html += `<div class="control"><div class="label">관측된 이상기상일</div><div class="choices three">${D.meta.preset_order.map((sc) =>
      `<button data-event="${sc}" class="${state.event === sc ? "on" : ""}">${EVENT_KR[sc]}</button>`).join("")}</div>
      <div class="quiet" style="margin-top:8px">2025년에 관측된 그 이상기상일들의 효과 평균입니다. ${PRESET_ONLY}을 함께 보여 줍니다.</div></div>
      <div class="control"><div class="label">2026년 기록 (직접 조정 값)</div><div class="choices">${recordButtons}</div></div>`;
  } else {
    html += `<div class="control"><div class="label"><label for="${containerId}-temp">일최고기온</label><output id="${containerId}-tempValue">${temperature(scenarioTemp())}</output></div>
        <input id="${containerId}-temp" type="range" min="${CURVES.temp_grid[0]}" max="${CURVES.temp_grid[CURVES.temp_grid.length - 1]}" step="${CURVES.temp_slider_step}" value="${scenarioTemp()}">
        <div class="ticks">${rangeTicks([CURVES.temp_grid[0], CURVES.temp_grid[CURVES.temp_grid.length - 1]], temperature)}</div></div>
      <div class="control"><div class="label"><label for="${containerId}-rain">일강수량</label><output id="${containerId}-rainValue">${rainText(state.rain)}</output></div>
        <input id="${containerId}-rain" type="range" min="${CURVES.rain_grid[0]}" max="${CURVES.rain_grid[CURVES.rain_grid.length - 1]}" step="${CURVES.rain_slider_step}" value="${state.rain}">
        <div class="ticks">${rangeTicks([0, 50, 100, 150, 200], (v) => `${v}mm`)}</div></div>
      <div class="control"><button class="reset" data-reset="1">기준 날씨로 (${temperature(baseTemp(region))} · 비 없음)</button>
        <div class="choices" style="margin-top:6px">${recordButtons}</div>
        <div class="flags" id="${containerId}-flags">${flagHtml(weatherFlags(region, scenarioTemp(), state.rain))}</div>
        <div class="quiet" style="margin-top:8px">기준 날씨 = ${region} 7·8월 폭염이 아닌 날 일최고기온의 중앙값(${temperature(baseTemp(region))}), 비 없음. 변화는 이 날씨 대비이고 점추정만 보여 줍니다.</div></div>`;
  }
  el.innerHTML = html;
  el.querySelectorAll("[data-mode]").forEach((b) => (b.onclick = () => { state.mode = b.dataset.mode; state.record = null; scenarioChanged(true); }));
  el.querySelectorAll("[data-event]").forEach((b) => (b.onclick = () => { state.event = b.dataset.event; scenarioChanged(true); }));
  el.querySelectorAll("[data-record]").forEach((b) => (b.onclick = () => {
    const r = RECORDS[b.dataset.record];
    Object.assign(state, { mode: "direct", temp: r.temp, rain: r.rain_mm, record: b.dataset.record });
    scenarioChanged(true);
  }));
  const reset = el.querySelector("[data-reset]");
  if (reset) reset.onclick = () => { state.temp = null; state.rain = 0; state.record = null; scenarioChanged(true); };
  const tempInput = $(`${containerId}-temp`);
  const rainInput = $(`${containerId}-rain`);
  if (tempInput) tempInput.oninput = () => { state.temp = +tempInput.value; state.record = null; scenarioChanged(false); };
  if (rainInput) rainInput.oninput = () => { state.rain = +rainInput.value; state.record = null; scenarioChanged(false); };
}
let framePending = false;
function scenarioChanged(redraw) {   // redraw = false: 슬라이더를 끄는 중이라 조작부를 다시 그리지 않고 글자만 바꾼다
  for (const id of ["scen1", "scen2"]) {
    const el = $(id);
    if (!el.innerHTML) continue;
    if (redraw) { renderScenario(id, id === "scen1"); continue; }
    const tempValue = $(`${id}-tempValue`);
    const rainValue = $(`${id}-rainValue`);
    if (tempValue) tempValue.textContent = temperature(scenarioTemp());
    if (rainValue) rainValue.textContent = rainText(state.rain);
    const tempInput = $(`${id}-temp`);
    const rainInput = $(`${id}-rain`);
    if (tempInput && +tempInput.value !== scenarioTemp()) tempInput.value = scenarioTemp();
    if (rainInput && +rainInput.value !== state.rain) rainInput.value = state.rain;
    const flags = $(`${id}-flags`);
    if (flags) flags.innerHTML = flagHtml(weatherFlags(state.region, scenarioTemp(), state.rain));
    el.querySelectorAll("[data-record]").forEach((b) => b.classList.remove("on"));
  }
  if (framePending) return;
  framePending = true;
  requestAnimationFrame(() => { framePending = false; UPDATE[state.tab](); updateBanner(); setHash(); });
}
function choiceButtons(containerId, items, current, onPick) {
  const el = $(containerId);
  el.innerHTML = items.map(([v, t]) => `<button data-v="${v}" class="${String(current) === String(v) ? "on" : ""}">${t}</button>`).join("");
  el.querySelectorAll("button").forEach((b) => (b.onclick = () => onPick(b.dataset.v)));
}

// ------------------------------------------------------------------ 탭 1. 지원 대상 찾기 (정책 담당자)
function unitValues1() {
  const layer = state.unit1 === "dong" ? DONGS : MARKETS;
  return state.mode === "preset" ? presetUnitValues(layer, state.region, state.event) : directUnitValues(layer, state.region);
}
function regionValue1() {
  const region = state.region;
  if (state.mode !== "preset") return directRegionValue(region);
  const b = D.region_box[region][state.event];
  return { rate: b.effect, lo: b.lo, hi: b.hi, change: b.change_day_manwon, base: b.daily_manwon, days: b.n_event_days, coveredPct: b.covered_share_pct };
}
function industryValues1(unitId) {   // 업종 묶음별 {base: 하루 평균 매출, change: 시나리오 하루 변화} (만 원). unitId = null이면 지역 (실제 매출)
  const region = state.region;
  const out = {};
  if (!unitId) {
    for (const g of GROUP_IDS) {
      const base = regionDaily(region, g);
      if (!(base > 0)) continue;
      let change = null;
      if (state.mode === "preset") {
        const f = D.filter_effects.find((r) => r.region === region && r.group === g && r.age === ALL && r.event === state.event);
        if (f) change = (base * f.effect) / 100;
      } else {
        const effect = groupEffect(region, g, scenarioTemp(), state.rain);
        if (effect != null) change = base * effect;
      }
      out[g] = { base, change };
    }
    return out;
  }
  for (const [g, c] of Object.entries(compositionOf(unitId))) {
    const base = c.est / N_DAYS;
    let change = null;
    if (state.mode === "preset") {
      const r = layerOf(unitId).bundle_rates?.[unitId]?.[g]?.[state.event];
      if (r) change = r[3];
    } else {
      const effect = groupEffect(region, g, scenarioTemp(), state.rain);
      if (effect != null) change = base * effect;
    }
    out[g] = { base, change };
  }
  return out;
}
function majorityUp(values) {   // 단위의 절반 이상이 증가로 추정되면 등급(지역 안 상대 순위)을 숨긴다
  const v = Object.values(values).filter((x) => x.rate != null);
  const n = v.filter((x) => x.rate > 0).length;
  return { up: v.length > 0 && n * 2 >= v.length, n, total: v.length };
}
function ranked(values, by) {
  const list = Object.entries(values).filter(([, v]) => v.rate != null).map(([id, v]) => ({ id, ...v }));
  const byRate = [...list].sort((a, b) => a.rate - b.rate);
  byRate.forEach((x, i) => (x.rateRank = i + 1));
  const byAmount = [...list].sort((a, b) => a.change - b.change);
  byAmount.forEach((x, i) => (x.amountRank = i + 1));
  if (by === "rate") return byRate;
  if (by === "amount") return byAmount;
  return [...list].sort((a, b) => (a.rateRank + a.amountRank) / 2 - (b.rateRank + b.amountRank) / 2 || a.rateRank - b.rateRank);
}
function pickUnit1(id) {   // 행정동이면 확대, 상권이면 선택 (다시 누르면 해제)
  if (isDong(id)) { state.unit1 = "dong"; state.pick1 = id; state.dong1 = id; state.piece1 = null; state.scope1 = "dong"; state.industry1 = null; }
  else { state.unit1 = "market"; state.pick1 = state.pick1 === id ? null : id; state.dong1 = null; state.piece1 = null; state.scope1 = "market"; }
  renderUnitControls1();
  update1();
  setHash();
}
function back1() { state.pick1 = null; state.dong1 = null; state.piece1 = null; state.scope1 = "dong"; state.industry1 = null; update1(); setHash(); }
function renderUnitControls1() {
  choiceButtons("unit1", [["market", "상권"], ["dong", "행정동"]], state.unit1, (v) => { state.unit1 = v; back1(); renderUnitControls1(); });
  choiceButtons("metric1", [["rate", "변화율"], ["amount", "하루 변화 금액"]], state.metric1, (v) => { state.metric1 = v; renderUnitControls1(); update1(); });
}
function init1() {
  renderScenario("scen1", true);
  renderUnitControls1();
  $("rank1By").innerHTML = [["rate", "감소율"], ["amount", "하루 감소 금액"], ["avg", "두 순위의 평균"]].map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
  $("rank1By").onchange = (e) => { state.rankBy = e.target.value; update1(); };
  $("back1").onclick = back1;
  update1();
}
function update1() {
  const region = state.region;
  const preset = state.mode === "preset";
  const unitKr = state.unit1 === "dong" ? "행정동" : "상권";
  const values = unitValues1();
  const regionValue = regionValue1();
  const valid = Object.values(values).filter((v) => v.rate != null);
  const maxBase = Math.max(...Object.values(values).map((v) => v.base || 0), 1e-9);
  const scaleRate = Math.max(...valid.map((v) => Math.abs(v.rate)), 1e-9);
  const scaleAmount = Math.max(...valid.map((v) => Math.abs(v.change)), 1e-9);
  const metricOf = (v) => (!v || v.rate == null ? null : state.metric1 === "amount" ? v.change : v.rate);
  const metricText = (v) => (!v || v.rate == null ? "추정 불가" : state.metric1 === "amount" ? money(v.change, true) : percent(v.rate));
  const scale = state.metric1 === "amount" ? scaleAmount : scaleRate;
  const what = scenarioLabel();
  // 머리 줄과 큰 숫자: 고른 단위(확대 화면에서 상권을 고르면 그 상권 전체), 없으면 지역
  const shownId = state.dong1 && state.scope1 === "market" && state.piece1 ? state.piece1 : state.pick1;
  const shownValue = shownId ? (values[shownId] || (state.mode === "preset" ? presetUnitValues(MARKETS, region, state.event)[shownId] : directUnitValue(region, compositionOf(shownId)))) : regionValue;
  $("back1").hidden = !state.pick1;
  $("back1").textContent = `← ${region} 전체`;
  $("location1").textContent = shownId ? `${region} ${unitName(shownId)}` : `${region} 전체`;
  $("period1").textContent = preset ? `${what} (관측된 이상기상일 평균)` : `${what} · 기준 날씨 ${temperature(baseTemp(region))}·비 없음 대비`;
  $("deltaLabel1").textContent = shownId ? `${isDong(shownId) ? "행정동" : "상권"} 하루 매출 변화 (추정)` : `${region} 하루 매출 변화`;
  $("delta1").className = tone(shownValue?.change);
  $("delta1").innerHTML = shownValue && shownValue.rate != null ? `${money(shownValue.change, true)}<span>${percent(shownValue.rate, 2)}</span>` +
    (preset && HAS_CI && shownValue.lo != null ? `<em>95% 구간 ${percentRange(shownValue.lo, shownValue.hi)}</em>` : "") : "추정 불가";
  const leftTotal = shownValue ? shownValue.base : null;
  $("leftName1").textContent = shownId ? unitName(shownId) : region;
  $("rightName1").textContent = shownId ? unitName(shownId) : region;
  $("leftTotal1").textContent = money(leftTotal);
  $("rightTotal1").textContent = shownValue && shownValue.change != null ? money(leftTotal + shownValue.change) : "–";
  $("baseWeather1").innerHTML = preset ? "7~12월<br>하루 평균" : `${temperature(baseTemp(region))}<br>비 없음`;
  $("newWeather1").innerHTML = preset ? `${EVENT_KR[state.event]}<br>효과 평균` : `${temperature(scenarioTemp())}<br>${rainText(state.rain)}`;
  // 지도: 지역 전체(등각) 또는 행정동 확대(북쪽 위)
  document.querySelector("#t1").classList.toggle("view-detail", !!state.dong1);
  if (state.dong1) {
    const v = values[state.dong1];
    const common = { region, dongId: state.dong1, selectedMarket: state.piece1, industry: state.industry1,
      onPickMarket: (id) => { state.piece1 = id; state.scope1 = "market"; state.industry1 = null; update1(); } };
    drawDetail("map1a", { ...common, tint: amountFill(v?.base, maxBase) });
    drawDetail("map1b", { ...common, tint: divergingFill(metricOf(v), scale) });
    $("legend1").textContent = "상권 색 = 대표 업종(표) · 회색 = 인접 · 주황 점 = 점포 · 보라 = 역 · 북쪽 고정";
    $("scope1a").textContent = "원래 상권 경계를 행정동 경계로 잘라 그림 · 선택 동 밖은 회색";
    $("scope1b").textContent = `바탕색 = 이 행정동의 ${state.metric1 === "amount" ? "하루 변화 금액" : "변화율"}`;
  } else {
    const tooltip = (id) => `${unitName(id)} · 하루 평균 ${money(values[id]?.base)} · ${metricText(values[id])}`;
    drawOverview("map1a", { region, unit: state.unit1, fill: (id) => amountFill(values[id]?.base, maxBase), labelLines: (id) => [unitName(id), money(values[id]?.base)],
      tooltip, selected: state.pick1, onPick: pickUnit1 });
    drawOverview("map1b", { region, unit: state.unit1, fill: (id) => divergingFill(metricOf(values[id]), scale), labelLines: (id) => [unitName(id), metricText(values[id])],
      tooltip, selected: state.pick1, onPick: pickUnit1 });
    $("legend1").innerHTML = `${unitKr}을 누르면 ${state.unit1 === "dong" ? "상권까지 확대" : "선택"}<br>${divergingLegend(scale, state.metric1 === "amount" ? (x) => money(x, true) : (x) => percent(x))}`;
    $("scope1a").textContent = `${unitKr} 7~12월 하루 평균 추정 매출 (색이 진할수록 많음) · 원 가정`;
    $("scope1b").textContent = `${unitKr} ${state.metric1 === "amount" ? "하루 변화 금액" : "매출 변화율"} · 감소 빨강 / 증가 청록 · 회색 = 추정 불가`;
  }
  // 알림
  const mu = majorityUp(values);
  const notes = [];
  if (mu.up) notes.push(`${region}은 ${unitKr} ${mu.total}개 중 ${mu.n === mu.total ? "모든 단위" : mu.n + "개"}에서 매출이 <b>늘어나는</b> 추정입니다. 등급은 지역 안 상대 순위라 늘어나는 곳도 1등급이 될 수 있어, 등급 대신 변화율만 봅니다. 순위표의 앞쪽은 덜 늘거나 줄어드는 곳입니다.`);
  if (!preset && state.temp == null && state.rain === 0) notes.push("기준 날씨(기준 기온·비 없음)라 모든 단위의 변화가 0입니다. 기온이나 일강수량을 움직이세요.");
  if (!preset) weatherFlags(region, scenarioTemp(), state.rain).forEach((f) => notes.push(f));
  if (preset && state.event === "rain_with_strong") notes.push(`강한 비(1시간 15mm 이상)가 온 강수일이 ${region} ${D.region_box[region].rain_with_strong.n_event_days}일뿐이라 흔들림이 큽니다.`);
  $("note1").innerHTML = notes.join("<br>");
  $("note1").classList.toggle("on", notes.length > 0);
  renderDetail1(values, mu.up);
  renderRank1(values, mu.up);
  $("foot1").innerHTML = `${unitKr} 변화율(%) = Σ(업종 묶음 추정 매출 비중 × 연령 비중 × 묶음·연령별 효과). 효과는 ${preset ? `관측된 이상기상일에서 낸 ${MODEL_KR}의 효과` :
    `${MODEL_KR}의 기온 곡선(그 기온 vs 기준 기온)과 강수 곡선(그 일강수량 vs 0mm)을 더한 값 (지역 × 분석 업종 칸, 프리셋과 같은 기준 기온·가중)`}이고, 하루 변화 금액 = 7~12월 하루 평균 추정 매출 × 변화율입니다.
    ${unitKr} 사이 차이는 업종 구성 차이에서 나오고(팀 모형의 효과는 연령대마다 같습니다), ${unitKr} 안에서 관측한 변화가 아닙니다. 분석 업종 13개에 없는 업종 묶음은 효과가 없어 변화율 계산에서 뺍니다.
    금액은 신한카드 결제 기준이고 배분할 수 있는 매출 기준입니다(짝이 되는 점포가 없는 7개 업종 제외). 금액 단위는 원으로 가정했습니다.
    ${state.unit1 === "dong" ? " 행정동 값은 상권 결과를 합친 값이 아니라 행정동 안 모든 생활밀착 점포로 따로 배분한 값입니다." : ""}
    ${preset ? (HAS_CI ? " 하루 변화 금액 범위 = 감소율 95% 구간 × 점포당 매출 변동 폭(강남 행정동 비교)." : "") : ""}`;
}
function renderDetail1(values, up) {
  const region = state.region;
  const preset = state.mode === "preset";
  const marketMode = state.dong1 && state.scope1 === "market" && state.piece1;
  const unitId = state.dong1 ? (marketMode ? state.piece1 : state.dong1) : state.pick1;
  const rows = detailRows(countsOf(unitId, region), industryValues1(unitId));
  const v = unitId ? values[unitId] || (preset ? presetUnitValues(MARKETS, region, state.event)[unitId] : directUnitValue(region, compositionOf(unitId))) : regionValue1();
  let title;
  let subtitle;
  if (!unitId) {
    title = `${region} 전체 · 업종별 하루 매출과 변화`;
    subtitle = preset ? `효과가 있는 업종 묶음의 하루 평균 매출 ${money(v.base)} 기준 (${region} 분석 업종 매출의 ${v.coveredPct}%) · 관측 기간 ${EVENT_KR[state.event]} ${v.days}일`
      : `효과가 있는 업종 묶음의 하루 평균 매출 ${money(v.base)} 기준`;
  } else {
    const f = featureById[unitId].properties;
    title = `${isDong(unitId) ? f.name : "밀집 중심 상권 " + f.label + " 전체"} · 업종별 비율과 추정 매출`;
    const median = quantile(Object.values(values).map((x) => x.rate).filter((x) => x != null).sort((a, b) => a - b), 0.5);
    subtitle = `생활밀착 점포 ${formatNumber(f.n_store, 0)}개 · 변화율 ${percent(v?.rate, 2)}` + (preset && HAS_CI && v?.lo != null ? ` (95% 구간 ${percentRange(v.lo, v.hi)})` : "") +
      (preset && !up && v?.grade ? ` · ${v.grade}등급/${D.meta.grades}` : "") + (median != null ? ` · ${region} ${state.unit1 === "dong" ? "행정동" : "상권"} 중앙값 ${percent(median)}` : "") +
      (preset && v?.changeLow != null ? ` · 하루 변화 범위 ${money(v.changeLow, true)} ~ ${money(v.changeHigh, true)}` : "");
  }
  const pieces = state.dong1 ? piecesOf(state.dong1) : null;
  const selectedPiece = pieces?.find((p) => p.market_id === state.piece1);
  renderDetail("detail1", {
    title, subtitle, badge: unitId ? "추정(배분)" : "지역: 실제 매출 × 추정 효과",
    scope: state.dong1 ? { current: marketMode ? "market" : "dong", marketEnabled: !!state.piece1 } : null,
    rows, ratio: state.ratio1, industry: state.industry1,
    ratioNotes: { store: unitId ? (isDong(unitId) ? "행정동 전체 분류 점포 수 기준" : "원래 상권 전체 분류 점포 수 기준") : "행정동 점포 수의 합", sales: "7~12월 하루 평균 추정 매출 기준" },
    baseLabel: "하루 평균 매출", changedLabel: preset ? "이상기상일 매출" : "바꾼 날씨 매출",
    pieces, selectedMarket: state.piece1,
    marketInfo: selectedPiece ? `선택: 밀집 중심 상권 ${selectedPiece.label} · 이 행정동 안 부분의 하루 평균 추정 매출 ${money(pieceBase(selectedPiece))}` +
      ` (상권 전체 ${money(dailyBase(compositionOf(selectedPiece.market_id)))})` : pieces ? `${unitName(state.dong1)} 안 밀집 중심 상권 ${pieces.length}개 · 회색은 인접 행정동·상권` : "",
    note: unitId ? (marketMode ? "표는 행정동 경계 밖까지 포함한 원래 상권 전체의 점포·추정 매출입니다. 이 행정동 안 부분의 매출은 위 줄에 따로 적었습니다(행정동 몫 × 행정동 안 조각 몫)."
      : "표는 고른 단위 전체의 점포·추정 매출입니다. 단위 매출 = 지역 업종 묶음 매출 × 단위의 몫이고, 단위 안에서 관측한 매출이 아닙니다.")
      : "표는 지역 실제 매출(신한카드 결제)에 업종 묶음별 효과를 곱한 값입니다. 지도에서 단위를 고르면 그 단위의 추정으로 바뀝니다.",
    on: {
      scope: (s) => { state.scope1 = s; update1(); },
      ratio: (r) => { state.ratio1 = r; renderDetail1(values, up); },
      industry: (id) => { state.industry1 = state.industry1 === id ? null : id; update1(); },
      market: (id) => { state.piece1 = id; state.scope1 = "market"; state.industry1 = null; update1(); },
    },
  });
}
function pieceBase(piece) {   // 상권 조각(행정동 안 부분)의 하루 평균 추정 매출 = Σ 지역 묶음 하루 평균 매출 × 조각 몫
  return sum(Object.entries(piece.share).map(([g, share]) => regionDaily(state.region, g) * share));
}
function renderRank1(values, up) {
  const preset = state.mode === "preset";
  const unitKr = state.unit1 === "dong" ? "행정동" : "상권";
  const by = state.rankBy;
  $("rank1By").value = by;
  const list = ranked(values, by).slice(0, 15);
  $("rank1Title").textContent = (by === "rate" ? "감소율이 큰 순" : by === "amount" ? "하루 감소 금액이 큰 순" : "두 순위(감소율·금액)의 평균이 앞선 순") + ` · ${unitKr} 상위 15`;
  $("rank1Sub").textContent = `${scenarioLabel()} · 누르면 지도에서 ${state.unit1 === "dong" ? "확대" : "선택"}`;
  $("rank1").innerHTML = list.map((v, i) => `<div class="rankrow ${v.id === state.pick1 ? "on" : ""}" data-id="${v.id}"><b>${i + 1}</b><span>${unitName(v.id)}</span>
      <span class="v ${tone(v.change)}">${percent(v.rate)} · ${money(v.change, true)}${preset && HAS_CI ? `<small>${percentRange(v.lo, v.hi)}${!up && v.grade ? ` · ${v.grade}등급` : ""}</small>` : ""}</span></div>`).join("")
    || `<div class="empty">추정할 수 있는 단위가 없습니다.</div>`;
  $("rank1").querySelectorAll(".rankrow").forEach((el) => (el.onclick = () => pickUnit1(el.dataset.id)));
}

// ------------------------------------------------------------------ 탭 2. 우리 상권 (소상공인)
function salesLine(region, marketId, group, age) {   // 매출선 (만 원): 지역 일별 × 상권의 몫 × 연령 보정 계수
  if (!marketId) return D.region_daily[region][`${group}|${age}`] || new Array(N_DAYS).fill(0);
  const comp = MARKETS.market_comp[marketId] || {};
  const bundles = group === ALL ? Object.keys(comp) : comp[group] ? [group] : [];
  const out = new Array(N_DAYS).fill(0);
  for (const b of bundles) {
    const base = D.region_daily[region][`${b}|${age}`];
    if (!base) continue;
    const factor = comp[b].share * (age === ALL ? 1 : comp[b].k[age] ?? 0);
    for (let i = 0; i < N_DAYS; i++) out[i] += base[i] * factor;
  }
  return out;
}
function eventBands(region, keys = ["humid", "rain", "heat"]) {   // 이상기상일 띠 (그래프 배경)
  const w = D.weather[region];
  const color = { humid: "rgba(138,150,148,.16)", rain: "rgba(70,120,170,.18)", heat: "rgba(202,106,91,.2)" };
  const out = [];
  const nextDay = (s) => { const d = new Date(s + "T00:00:00"); d.setDate(d.getDate() + 1); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; };
  for (const key of keys) {
    let i = 0;
    while (i < N_DAYS) {
      if (!w[key][i]) { i++; continue; }
      let j = i;
      while (j + 1 < N_DAYS && w[key][j + 1]) j++;
      out.push([{ xAxis: DAYS[i], itemStyle: { color: color[key] } }, { xAxis: nextDay(DAYS[j]) }]);
      i = j + 1;
    }
  }
  return out;
}
function fillSelect(el, items, value) {
  el.innerHTML = items.map(([v, t, disabled]) => `<option value="${v}" ${disabled ? "disabled" : ""} ${v === value ? "selected" : ""}>${t}</option>`).join("");
}
function fillFilters2() {
  const markets = [...featuresOf(MARKETS, state.region)].sort((a, b) => Number(a.properties.label) - Number(b.properties.label));
  fillSelect($("f2Market"), [["", `${state.region} 전체 (실제)`], ...markets.map((f) => [f.properties.market_id, `상권 ${f.properties.label} · 점포 ${f.properties.n_store}개 (추정)`])], state.market2 || "");
  const comp = state.market2 ? MARKETS.market_comp[state.market2] : null;
  fillSelect($("f2Group"), [[ALL, "전체 업종"], ...D.groups.map((g) => [g.id, g.name, comp && !comp[g.id]])], state.group2);
  fillSelect($("f2Age"), [[ALL, "전체 (10대 포함)"], ...D.ages.map((a) => [a, a])], state.age2);
}
function pickMarket2(id) {
  state.market2 = id && state.market2 !== id ? id : null;
  const comp = state.market2 ? MARKETS.market_comp[state.market2] : null;
  if (comp && state.group2 !== ALL && !comp[state.group2]) state.group2 = ALL;
  update2();
  setHash();
}
function init2() {
  $("f2Market").onchange = (e) => pickMarket2(e.target.value || null);
  $("f2Group").onchange = (e) => { state.group2 = e.target.value; update2(); };
  $("f2Age").onchange = (e) => { state.age2 = e.target.value; update2(); };
  $("back2").onclick = () => pickMarket2(null);
  renderScenario("scen2", false);
  charts.c2 = echarts.init($("chart2"));
  update2();
}
function presetRow2(event) {   // 고른 상권·묶음(또는 지역)의 프리셋 값
  const region = state.region;
  const marketId = state.market2;
  const group = state.group2;
  if (marketId) {
    if (group === ALL) {
      const r = MARKETS.amounts.find((x) => x.market_id === marketId && x.event === event);
      return r ? { rate: r.rate, lo: r.lo, hi: r.hi, change: r.change_day / 1e4, low: r.change_day_lo / 1e4, high: r.change_day_hi / 1e4 } : null;
    }
    const a = MARKETS.bundle_rates?.[marketId]?.[group]?.[event];
    return a ? { rate: a[0], lo: a[1], hi: a[2], change: a[3], low: a[4], high: a[5] } : null;
  }
  if (group === ALL) {
    const b = D.region_box[region][event];
    const noCi = b.lo == null || b.hi == null;
    return { rate: b.effect, lo: b.lo, hi: b.hi, change: b.change_day_manwon, low: noCi ? null : Math.min(b.change_day_lo_manwon, b.change_day_hi_manwon),
      high: noCi ? null : Math.max(b.change_day_lo_manwon, b.change_day_hi_manwon) };
  }
  const f = D.filter_effects.find((r) => r.region === region && r.group === group && r.age === ALL && r.event === event);
  if (!f) return null;
  const daily = regionDaily(region, group);
  return { rate: f.effect, lo: f.lo, hi: f.hi, change: (daily * f.effect) / 100, low: f.lo == null ? null : (daily * f.lo) / 100, high: f.hi == null ? null : (daily * f.hi) / 100 };
}
function directValue2() {   // 탭 2의 고른 상권·묶음에 대한 직접 조정 값 (지금 조작부의 날씨)
  const region = state.region;
  const marketId = state.market2;
  const group = state.group2;
  if (marketId) {
    const comp = MARKETS.market_comp[marketId] || {};
    return group === ALL ? directUnitValue(region, comp) : comp[group] ? directUnitValue(region, comp, group) : null;
  }
  return directRegionValue(region, group);
}
function withScenario(temp, rain, compute) {   // 잠시 다른 날씨로 계산 (2026년 기록 줄)
  const saved = [state.temp, state.rain];
  state.temp = temp;
  state.rain = rain;
  try { return compute(); } finally { [state.temp, state.rain] = saved; }
}
function update2() {
  fillFilters2();
  const region = state.region;
  const marketId = state.market2;
  const group = state.group2;
  const who = `${marketId ? unitName(marketId) : region + " 전체"} · ${group === ALL ? "전체 업종" : GROUP_NAME[group]}`;
  $("back2").hidden = !marketId;
  $("location2").textContent = who;
  $("period2").textContent = `${temperature(scenarioTemp())} · ${rainText(state.rain)} · 기준 날씨 ${temperature(baseTemp(region))}·비 없음 대비`;
  const direct = directValue2();
  $("deltaLabel2").textContent = `직접 조정: 하루 매출 변화${marketId ? " (추정)" : ""}`;
  $("delta2").className = tone(direct?.change);
  $("delta2").innerHTML = direct && direct.rate != null ? `${money(direct.change, true)}<span>${percent(direct.rate, 2)}</span>` : `추정 불가<em>이 업종 묶음은 ${NO_EFFECT}</em>`;
  $("legend2").innerHTML = direct && direct.rate != null ? `${marketId ? "7~12월 하루 평균 추정 매출" : group === ALL ? "효과가 있는 업종 묶음의 하루 평균 매출" : "지역 하루 평균 매출"} ${money(direct.base)} 기준` : "";
  // 지도: 상권마다 하루 평균 추정 매출의 농도, 고른 상권은 테두리
  const bases = Object.fromEntries(featuresOf(MARKETS, region).map((f) => [f.properties.market_id, dailyBase(MARKETS.market_comp[f.properties.market_id] || {})]));
  const maxBase = Math.max(...Object.values(bases), 1e-9);
  drawOverview("map2", { region, unit: "market", fill: (id) => amountFill(bases[id], maxBase, id === marketId ? [24, 92, 84] : BASE_COLOR), labelLines: () => [],
    tooltip: (id) => `${unitName(id)} · 하루 평균 추정 매출 ${money(bases[id])}`, selected: marketId, onPick: pickMarket2 });
  $("mapName2").textContent = marketId ? unitName(marketId) : `${region} 상권 ${Object.keys(bases).length}개`;
  $("mapTotal2").textContent = marketId ? money(bases[marketId]) : money(sum(Object.values(bases)));
  $("mapNote2").innerHTML = marketId ? `점포 ${featureById[marketId].properties.n_store}개<br>하루 평균 추정` : "상권 합계<br>하루 평균 추정";
  // 프리셋 표 (관측된 이상기상일) + 2026년 기록 + 지금 직접 조정
  $("p2Title").textContent = "시나리오별 예상 변화";
  $("p2Sub").textContent = who;
  $("p2Badge").textContent = marketId ? "추정(배분)" : "지역: 실제 매출 × 추정 효과";
  $("p2Badge").className = "badge" + (marketId ? " est" : "");
  const rows = D.meta.preset_order.map((sc) => ({ name: EVENT_KR[sc], value: presetRow2(sc), ci: true }));
  for (const record of Object.values(RECORDS)) {
    const v = withScenario(record.temp, record.rain_mm, directValue2);
    rows.push({ name: record.label, value: v && v.rate != null ? { rate: v.rate, change: v.change } : null, ci: false });
  }
  rows.push({ name: `직접 조정 (${temperature(scenarioTemp())} · ${rainText(state.rain)})`, value: direct && direct.rate != null ? { rate: direct.rate, change: direct.change } : null, ci: false });
  $("preset2").innerHTML = table(rows, [
    { k: "name", label: "시나리오", text: true },
    { k: "value", label: HAS_CI ? "변화율 (95% 구간)" : "변화율", f: (v, row) => (v ? `<span class="${tone(v.rate)}">${percent(v.rate)}</span>${HAS_CI ? `<small>${row.ci ? percentRange(v.lo, v.hi) : "구간 없음"}</small>` : ""}` : `<span class="na">추정 불가</span>`) },
    { k: "value", label: "하루 변화 (범위)", f: (v, row) => (v ? `<span class="${tone(v.change)}">${money(v.change, true)}</span><small>${!row.ci ? "직접 조정 값" : v.low == null || v.high == null ? "범위 없음" : `${money(v.low, true)} ~ ${money(v.high, true)}`}</small>` : "–") }]);
  $("p2Note").innerHTML = `${marketId ? `상권 값은 지역 매출과 효과를 상권의 업종·연령 구성으로 나눈 추정입니다. 범위 = ${HAS_CI ? "95% 구간 × " : ""}점포당 매출 변동 폭.`
    : `지역 값: 효과가 있는 업종 묶음의 하루 평균 실제 매출 × ${MODEL_KR} 효과.${HAS_CI ? " 범위 = 95% 구간." : ""}`}
    프리셋은 관측된 이상기상일들의 효과 평균이고, 아래 두 줄(2026년 기록, 직접 조정)은 한 날씨의 값이라 ${PRESET_ONLY}이 없습니다. "추정 불가"는 ${NO_EFFECT}.`;
  // 매출 추이
  const line = salesLine(region, marketId, group, state.age2);
  $("c2Title").textContent = "매출 추이";
  $("c2Sub").textContent = `${who} · ${state.age2 === ALL ? "전체 연령" : state.age2}`;
  $("c2Badge").textContent = marketId ? "추정(배분)" : "실제 · 신한카드 결제 기준";
  $("c2Badge").className = "badge" + (marketId ? " est" : "");
  charts.c2.setOption({
    textStyle: { fontFamily: "Noto Sans KR, Malgun Gothic, sans-serif" },
    grid: { left: 56, right: 14, top: 18, bottom: 28 },
    tooltip: { trigger: "axis", valueFormatter: (v) => (v == null ? "–" : money(v * 1e4)) },
    xAxis: { type: "time", axisLine: { lineStyle: { color: "#b9c7c1" } } },
    yAxis: { type: "value", name: "억 원", nameGap: 8, scale: true, splitLine: { lineStyle: { color: "#eef2ef" } } },
    series: [{ type: "line", name: marketId ? "추정 매출" : "실제 매출", showSymbol: false, lineStyle: { width: 1.4, color: "#18323c" }, itemStyle: { color: "#18323c" },
      data: line.map((v, i) => [DAYS[i], v / 1e4]), markArea: { silent: true, data: eventBands(region) } }],
  }, true);
  $("c2Note").innerHTML = `배경 띠: 빨강 = 폭염일, 파랑 = 강수일, 회색 = 고습도일. ${marketId ? "상권 매출선 = 지역 일별 매출 × 상권의 몫 × 연령 보정 계수(추정)." : "지역 매출선은 실제 값입니다."}`;
  $("cards2").innerHTML = responseCards2();
}
function responseCards2() {
  const region = state.region;
  const marketId = state.market2;
  const group = state.group2;
  let ids;
  let head = "";
  if (group !== ALL) ids = [group];
  else if (marketId) {
    ids = Object.entries(MARKETS.market_comp[marketId] || {}).sort((a, b) => b[1].est - a[1].est).slice(0, 3).map(([b]) => b);
    head = "업종 묶음을 고르면 그 묶음의 카드를 봅니다. 지금은 이 상권의 추정 매출이 큰 묶음 3개입니다.";
  } else {
    ids = D.groups.map((x) => [x.id, regionDaily(region, x.id)]).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([b]) => b);
    head = `업종 묶음을 고르면 그 묶음의 카드를 봅니다. 지금은 ${region} 매출이 큰 묶음 3개입니다.`;
  }
  $("cards2Sub").textContent = head;
  const byId = Object.fromEntries(D.response_cards.map((c) => [c.industry_group, c]));
  return ids.map((id) => {
    const c = byId[id] || { title: GROUP_NAME[id] || id, text: "", status: "placeholder" };
    const todo = c.status === "placeholder";
    return `<div class="rcard"><div class="rt"><span>${swatch(industryColor(id))}${c.title || GROUP_NAME[id] || id}</span>${todo ? `<span class="badge">문구 작성 전</span>` : ""}</div>
      <div class="rx">${todo ? "문구 작성 전" : c.text}</div></div>`;
  }).join("");
}

// ------------------------------------------------------------------ 탭 3. 날씨와 매출의 관계 (심사위원)
function init3() {
  fillSelect($("f3Group"), [[ALL, "전체 (분석 업종 모두)"], ...D.groups.map((g) => [g.id, g.name])], state.group3);
  $("f3Group").onchange = (e) => { state.group3 = e.target.value; update3(); };
  for (const id of ["chart3a", "chart3b", "chart3c", "chart3d"]) charts[id] = echarts.init($(id));
  charts.chart3c.getZr().on("click", (ev) => {   // 184일 선에서 날짜를 누르면 날짜로 보기(탭 4)가 그 날짜로 열린다
    const point = [ev.offsetX, ev.offsetY];
    if (!charts.chart3c.containPixel("grid", point)) return;
    const x = charts.chart3c.convertFromPixel({ seriesIndex: 0 }, point)[0];
    const date = new Date(x + 12 * 3600e3);
    const text = `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;
    const day = DAYS.indexOf(text) >= 0 ? DAYS.indexOf(text) : DAYS.findIndex((s) => s >= text);
    if (day >= 0) { state.day4 = day; state.temp4 = null; state.rain4 = null; showTab("t4"); }
  });
  update3();
}
function curveSeries(kind, group, xMin, xMax) {   // 지역마다 곡선(관측 범위 안 실선, 밖 점선)과 95% 구간 띠
  const grid = kind === "temp" ? CURVES.temp_grid : CURVES.rain_grid;
  const series = [];
  const missing = [];
  D.regions.forEach((region) => {
    const values = CURVES[kind].lr[region]?.[group];
    const band = CURVES[kind].band[region]?.[group];
    if (!values) { missing.push(region); return; }
    const color = REGION_COLOR[region];
    const limitLow = kind === "temp" ? CURVES.obs_min[region] : -Infinity;
    const limitHigh = kind === "temp" ? CURVES.obs_max[region] : CURVES.rain_obs_max[region];
    const points = grid.map((x, i) => [x, Math.expm1(values[i]) * 100, band?.[i]]).filter((p) => p[0] >= xMin && p[0] <= xMax);
    const fill = points.filter((p) => p[2] && p[2][0] != null && p[0] >= limitLow - 1e-9 && p[0] <= limitHigh + 1e-9).map((p) => [p[0], (p[2][0] - 1) * 100, (p[2][1] - 1) * 100]);
    series.push({ type: "custom", name: `${region} 95% 구간`, silent: true, z: 1, data: [[0]], tooltip: { show: false },
      renderItem: (params, api) => {
        if (params.dataIndex !== 0 || !fill.length) return null;
        const polygon = fill.map((p) => api.coord([p[0], p[2]])).concat(fill.slice().reverse().map((p) => api.coord([p[0], p[1]])));
        return { type: "polygon", shape: { points: polygon }, style: { fill: color, opacity: 0.14 } };
      } });
    const solid = points.map((p) => [p[0], p[0] >= limitLow - 1e-9 && p[0] <= limitHigh + 1e-9 ? p[1] : null]);
    series.push({ type: "line", name: region, data: solid, lineStyle: { color, width: 2 }, itemStyle: { color }, showSymbol: false, z: 3,
      markLine: kind === "temp" ? { symbol: "none", silent: true, lineStyle: { color, type: "dotted" }, label: { formatter: `${region} 기준 ${temperature(baseTemp(region))}`, fontSize: 10, position: "insideStartTop" },
        data: [{ xAxis: baseTemp(region) }] } : undefined });
    series.push({ type: "line", name: `${region} (관측 범위 밖)`, data: points.map((p) => [p[0], p[0] < limitLow - 1e-9 || p[0] > limitHigh + 1e-9 ||
      Math.abs(p[0] - limitLow) < 1e-9 || Math.abs(p[0] - limitHigh) < 1e-9 ? p[1] : null]), lineStyle: { color, width: 2, type: "dashed", opacity: 0.55 }, itemStyle: { color }, showSymbol: false });
  });
  return { series, missing };
}
function curveTooltip(kind, group) {
  return (params) => {
    const first = params.find((p) => Array.isArray(p.value) && p.value.length >= 2);
    if (!first) return "";
    const x = first.value[0];
    const rows = D.regions.map((region) => {
      const values = CURVES[kind].lr[region]?.[group];
      if (!values) return `${region}: 추정 불가`;
      const grid = kind === "temp" ? CURVES.temp_grid : CURVES.rain_grid;
      const i = grid.indexOf(x);
      const band = CURVES[kind].band[region]?.[group]?.[i];
      return `${region}: ${percent(Math.expm1(values[i]) * 100, 2)}${band && band[0] != null ? ` (${percentRange((band[0] - 1) * 100, (band[1] - 1) * 100)})` : ""}`;
    });
    return `${kind === "temp" ? "일최고기온 " + temperature(x) : "일강수량 " + rainText(x)}<br>${rows.join("<br>")}`;
  };
}
function update3() {
  const group = state.group3;
  const region = state.region;
  $("f3Group").value = group;
  $("location3").textContent = group === ALL ? "분석 업종 전체" : GROUP_NAME[group];
  $("badge3").textContent = `model_id: ${D.meta.fields.find((f) => f.key === "curves").model_id}`;
  const axis = { axisLine: { lineStyle: { color: "#b9c7c1" } }, splitLine: { lineStyle: { color: "#eef2ef" } } };
  const font = { fontFamily: "Noto Sans KR, Malgun Gothic, sans-serif" };
  // 기온 곡선
  const temp = curveSeries("temp", group, CURVES.temp_grid[0], CURVES.temp_grid[CURVES.temp_grid.length - 1]);
  charts.chart3a.setOption({ textStyle: font, grid: { left: 48, right: 34, top: 30, bottom: 58 }, legend: { data: D.regions, bottom: 0 },
    tooltip: { trigger: "axis", formatter: curveTooltip("temp", group) },
    xAxis: { type: "value", min: CURVES.temp_grid[0], max: CURVES.temp_grid[CURVES.temp_grid.length - 1], name: "℃", nameGap: 4, ...axis },
    yAxis: { type: "value", name: "%", nameGap: 6, scale: true, ...axis }, series: temp.series }, true);
  $("note3a").innerHTML = (temp.missing.length ? `<b>${temp.missing.join("·")}: 추정 불가</b> (이 업종 묶음은 ${NO_EFFECT}). ` : "") +
    `선 = ${MODEL_KR}에 일최고기온 t를 넣은 예측 ÷ 기준 기온을 넣은 예측 − 1 (비 없음, 업종 묶음이 든 분석 업종의 값, "전체"는 효과가 있는 묶음을 지역 매출로 가중 평균).
    HGAM의 기온 곡선(업종 공통 곡선 + 지역 곡선)이라 1℃의 효과가 기온마다 다릅니다. 기준 기온 = 7~8월 폭염이 아닌 날 일최고기온의 중앙값(${D.regions.map((r) => `${r} ${temperature(baseTemp(r))}`).join(", ")}).
    점선 = 2025년 관측 범위(${D.regions.map((r) => `${r} ${temperature(CURVES.obs_min[r])}~${temperature(CURVES.obs_max[r])}`).join(", ")}) 밖, 값이 끝값에서 멈춘 구간.
    ${HAS_CI ? "띠 = 95% 구간(04 노트북의 주 단위 블록 부트스트랩)." : ""}`;
  // 일강수량 곡선
  const rain = curveSeries("rain", group, 0, CURVES.rain_grid[CURVES.rain_grid.length - 1]);
  charts.chart3b.setOption({ textStyle: font, grid: { left: 48, right: 34, top: 30, bottom: 58 }, legend: { data: D.regions, bottom: 0 },
    tooltip: { trigger: "axis", formatter: curveTooltip("rain", group) },
    xAxis: { type: "value", min: 0, max: CURVES.rain_grid[CURVES.rain_grid.length - 1], name: "mm", nameGap: 4, ...axis },
    yAxis: { type: "value", name: "%", nameGap: 6, scale: true, ...axis }, series: rain.series }, true);
  $("note3b").innerHTML = `선 = ${MODEL_KR}에 일강수량 r을 넣은 예측 ÷ 0mm를 넣은 예측 − 1 (기준 기온). 팀 모형의 강수 입력은 log(1 + 일강수량) 하나라, 적은 비에서 빨리 변하고 많은 비에서 천천히 변합니다.
    점선 = 2025년 관측 최대 일강수량(${D.regions.map((r) => `${r} ${rainText(CURVES.rain_obs_max[r])}`).join(", ")}) 위, 값이 끝값에서 멈춘 구간. 1시간 강도(강한 비)는 모형 입력이 아니라 이 곡선에 없습니다.
    ${HAS_CI ? "띠 = 95% 구간." : ""}`;
  // 프리셋 효과 (관측된 이상기상일 평균): filter_effects
  const items = [];
  D.regions.forEach((r) => D.meta.preset_order.forEach((sc) => {
    const f = D.filter_effects.find((x) => x.region === r && x.group === group && x.age === ALL && x.event === sc);
    items.push({ name: `${r}\n${EVENT_KR[sc]}`, value: f ? f.effect : null, low: f ? f.lo : null, high: f ? f.hi : null, color: REGION_COLOR[r] });
  }));
  charts.chart3d.setOption({ textStyle: font, grid: { left: 44, right: 10, top: 16, bottom: 52 },
    tooltip: { trigger: "item", formatter: (p) => { const x = items[p.dataIndex]; return `${x.name.replace("\n", " ")}<br>${x.value == null ? "추정 불가" : `${percent(x.value)}${x.low == null ? "" : ` (95% 구간 ${percentRange(x.low, x.high)})`}`}`; } },
    xAxis: { type: "category", data: items.map((x) => x.name), axisLabel: { interval: 0, fontSize: 10 }, ...axis }, yAxis: { type: "value", name: "%", nameGap: 6, ...axis },
    series: [{ type: "bar", data: items.map((x) => ({ value: x.value, itemStyle: { color: x.color, opacity: 0.75, borderRadius: 3 } })), barWidth: "52%" },
      { type: "custom", z: 10, silent: true, data: items.map((x, i) => [i, x.low, x.high]),
        renderItem: (params, api) => {
          const low = api.value(1);
          const high = api.value(2);
          if (low == null || high == null || Number.isNaN(low) || Number.isNaN(high)) return null;
          const a = api.coord([api.value(0), low]);
          const b = api.coord([api.value(0), high]);
          const w = api.size([1, 0])[0] * 0.12;
          const style = { stroke: "#18323c", lineWidth: 1.2 };
          return { type: "group", children: [{ type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style },
            { type: "line", shape: { x1: a[0] - w, y1: a[1], x2: a[0] + w, y2: a[1] }, style }, { type: "line", shape: { x1: b[0] - w, y1: b[1], x2: b[0] + w, y2: b[1] }, style }] };
        }, encode: { x: 0, y: [1, 2] } }] }, true);
  $("note3d").innerHTML = `막대 = 2025년에 관측된 그 이상기상일마다 [실제 날씨를 넣은 예측 ÷ 기준 날씨(기준 기온 또는 0mm)를 넣은 예측]을 log 단위로 평균한 효과(08 노트북). 탭 1·2의 프리셋 값입니다.
    강수일 = 일강수량 10mm 이상, 강한 비 = 1시간 15mm 이상인 시각이 있는 날, 폭염일 = 일최고기온 33℃ 이상. 한 날씨의 값인 위 곡선과 달리 여러 날의 평균입니다.`;
  // 184일 실제와 적합값
  const lines = D.region_lines[region];
  $("c3cTitle").textContent = `${region}: 184일 실제 매출과 팀 모형 적합값`;
  charts.chart3c.setOption({ textStyle: font, grid: { left: 56, right: 14, top: 30, bottom: 28 }, legend: { top: 0, data: ["실제", "팀 모형 적합값"] },
    tooltip: { trigger: "axis", valueFormatter: (v) => (v == null ? "–" : money(v * 1e4)) },
    xAxis: { type: "time", ...axis }, yAxis: { type: "value", name: "억 원", nameGap: 8, scale: true, ...axis },
    series: [{ type: "line", name: "실제", showSymbol: false, lineStyle: { width: 1.4, color: "#18323c" }, itemStyle: { color: "#18323c" },
      data: lines.amount.map((v, i) => [DAYS[i], v / 1e4]), markArea: { silent: true, data: eventBands(region, ["rain", "heat"]) } },
    { type: "line", name: "팀 모형 적합값", showSymbol: false, lineStyle: { width: 1.4, color: "#c0843f" }, itemStyle: { color: "#c0843f" }, data: lines.fit.map((v, i) => [DAYS[i], v / 1e4]) }] }, true);
  $("note3c").innerHTML = `적합값 = 지역 × 분석 업종 13개 칸마다 ${MODEL_KR}의 예측을 더한 값입니다(log 예측을 그대로 금액으로 바꿈). HGAM은 업종마다 10개 지역(강남·춘천 2025년, 경기 8개 시 2022~2025년)으로 맞췄습니다.
    분석 업종 밖 업종은 실제 매출을 그대로 더했습니다(08 노트북). 학습에 쓴 날의 적합값이라 예측 성능을 뜻하지 않습니다. 배경 띠: 빨강 = 폭염일, 파랑 = 강수일. 날짜를 누르면 탭 4 "날짜로 보기"가 그 날짜로 열립니다.`;
  // 예측 성능 표 (05 노트북의 팀 모델링)
  const meta = D.modeling_meta;
  const holdoutWape = D.holdout_scores.filter((r) => !r.is_baseline).map((r) => r.wape_holdout);
  $("cv3").innerHTML = table(modelScoreRows(), [{ k: "model", label: "모델", text: true },
    ...meta.datasets.map((d) => ({ k: `wape|${d}`, label: `${d} WAPE(%)`, f: fmtNum(1) })),
    ...meta.datasets.map((d) => ({ k: `log_mae|${d}`, label: `${d} log-MAE`, f: fmtNum(3) }))]);
  $("note3e").innerHTML = `날짜 단위 ${meta.n_folds}겹 교차검증(05 노트북): 관측 기간 안의 날을 맞히는 보간 성능입니다. WAPE = Σ|실제 − 예측| ÷ Σ실제(총매출을 몇 % 틀리나), log-MAE = 평균 |log 실제 − log 예측|.
    분석 업종마다 10개 지역(${meta.datasets.join(", ")})을 함께 학습하고 자료마다 나눠 셉니다. 이 화면의 효과를 낸 팀 모형은 이 가운데 HGAM입니다.
    ${meta.holdout_dataset} ${meta.holdout_test_years.join("·")}년을 떼어 두고 맞히면 WAPE가 ${Math.min(...holdoutWape).toFixed(1)}~${Math.max(...holdoutWape).toFixed(1)}%로 나빠집니다(탭 5의 5절).`;
  $("aside3").innerHTML = `곡선 두 개는 한 날씨 값의 효과이고, 탭 1·2의 직접 조정과 탭 4가 이 곡선을 씁니다. 프리셋 막대는 관측된 이상기상일 여러 날의 평균입니다.<br><br>184일 그래프의 지역은 위쪽 지역 단추로 바꿉니다.`;
}
// 예측 성능 표의 줄: 모델마다 한 줄, 열은 "wape|자료", "log_mae|자료"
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
const fmtNum = (digits) => (v) => (v == null ? "–" : v.toFixed(digits));                // 소수 자리를 맞춘 숫자
const fmtSigned = (digits) => (v) => (v == null ? "–" : (v > 0 ? "+" : "") + v.toFixed(digits));   // 부호를 붙인 숫자 (%p, 치우침)

// ------------------------------------------------------------------ 탭 4. 날짜로 보기 (그날 실제 매출 + 날씨를 바꾼 매출)
function actualWeather4() { const w = D.weather[state.region]; return { temp: w.tmax[state.day4], rain: w.rain_mm[state.day4] }; }
function scenarioWeather4() { const a = actualWeather4(); return { temp: state.temp4 ?? a.temp, rain: state.rain4 ?? a.rain }; }
function dayRatios4() {   // 업종 묶음마다 {sales: 그날 지역 매출(만 원), ratio: exp(곡선(바꾼 날씨) − 곡선(그날 실제 날씨))}
  const region = state.region;
  const actual = actualWeather4();
  const scenario = scenarioWeather4();
  const out = {};
  for (const g of modelGroups(region)) {
    const now = weatherLog(region, g, scenario.temp, scenario.rain);
    const was = weatherLog(region, g, actual.temp, actual.rain);
    out[g] = { sales: D.region_daily[region][`${g}|${ALL}`][state.day4], ratio: Math.exp(now - was) };
  }
  return out;
}
function dayValue4(shares, ratios) {   // 단위의 그날 매출과 변화 (만 원): Σ 지역 묶음 매출 × 단위 몫, 변화 = × (비율 − 1). 모형 적용 묶음만
  let base = 0;
  let change = 0;
  for (const [g, r] of Object.entries(ratios)) {
    const share = shares[g] || 0;
    base += r.sales * share;
    change += r.sales * share * (r.ratio - 1);
  }
  return { base, change, rate: base > 0 ? (change / base) * 100 : null };
}
const sharesOf = (id) => Object.fromEntries(Object.entries(compositionOf(id)).map(([g, c]) => [g, c.share]));
function industryValues4(unitId, ratios) {   // 업종 묶음별 {base, change} (만 원): 모형 적용 묶음만 (A 화면과 같음)
  const shares = sharesOf(unitId);
  const out = {};
  for (const [g, r] of Object.entries(ratios)) {
    const share = shares[g] || 0;
    if (!(share > 0)) continue;
    out[g] = { base: r.sales * share, change: r.sales * share * (r.ratio - 1) };
  }
  return out;
}
function init4() {
  $("dvSlider").max = N_DAYS - 1;
  $("dvSlider").oninput = () => { stop4(); state.day4 = +$("dvSlider").value; update4(); setHash(); };
  const temp = $("dvTemp");
  temp.min = CURVES.temp_grid[0];
  temp.max = CURVES.temp_grid[CURVES.temp_grid.length - 1];
  temp.step = CURVES.temp_slider_step;
  const rain = $("dvRain");
  rain.min = CURVES.rain_grid[0];
  rain.max = CURVES.rain_grid[CURVES.rain_grid.length - 1];
  rain.step = CURVES.rain_slider_step;
  const monthStarts = [...new Set(DAYS.map((d) => +d.slice(5, 7)))].map((m) => [m, DAYS.findIndex((d) => +d.slice(5, 7) === m)]);
  $("dvDateTicks").innerHTML = monthStarts.map(([m, i]) => `<span style="position:absolute;left:${(i / (N_DAYS - 1)) * 100}%">${m}월</span>`).join("");
  $("dvTempTicks").innerHTML = rangeTicks([+temp.min, +temp.max], temperature);
  $("dvRainTicks").innerHTML = rangeTicks([0, 50, 100, 150, 200], (v) => `${v}mm`);
  temp.oninput = () => { state.temp4 = +temp.value; schedule4(); };
  rain.oninput = () => { state.rain4 = +rain.value; schedule4(); };
  $("dvReset").onclick = () => { state.temp4 = null; state.rain4 = null; update4(); };
  $("back4").onclick = () => { state.dong4 = null; state.piece4 = null; state.scope4 = "dong"; state.industry4 = null; update4(); setHash(); };
  renderPlayRow4();
  update4();
}
function renderPlayRow4() {
  const speeds = Object.entries(PLAY.play_speeds || {});
  $("dvPlayRow").innerHTML = `<button data-play="all">${state.timer ? "멈춤" : "재생"}</button>` + PLAY.play_spans.map((n) => `<button data-play="${n}">${n}일 재생</button>`).join("") +
    speeds.map(([name, ms]) => `<button data-ms="${ms}" class="${ms === state.playMs ? "on" : ""}" title="하루를 ${ms / 1000}초에 넘김">${name}</button>`).join("");
  $("dvPlayRow").querySelectorAll("[data-play]").forEach((b) => (b.onclick = () => (b.dataset.play === "all" ? (state.timer ? stop4() : play4(null)) : play4(+b.dataset.play))));
  $("dvPlayRow").querySelectorAll("[data-ms]").forEach((b) => (b.onclick = () => {
    state.playMs = +b.dataset.ms;
    if (state.timer) play4(state.playLeft);   // 재생 중이면 남은 날 수를 그대로 두고 새 속도로 다시 건다
    renderPlayRow4();
  }));
}
function play4(span) {
  stop4();
  state.playLeft = span;
  state.timer = setInterval(() => {
    if (state.playLeft != null) {
      if (state.playLeft <= 0 || state.day4 >= N_DAYS - 1) { stop4(); return; }
      state.playLeft -= 1;
      state.day4 += 1;
    } else state.day4 = (state.day4 + 1) % N_DAYS;
    update4();
    setHash();
  }, state.playMs);
  renderPlayRow4();
}
function stop4() {
  if (state.timer) clearInterval(state.timer);
  state.timer = null;
  state.playLeft = null;
  if ($("dvPlayRow").innerHTML) renderPlayRow4();
}
let pending4 = null;
function schedule4() {   // 슬라이더를 끄는 동안 글자는 바로, 지도는 60ms 뒤에 다시 그림
  const scenario = scenarioWeather4();
  $("dvTempValue").textContent = temperature(scenario.temp);
  $("dvRainValue").textContent = rainText(scenario.rain);
  clearTimeout(pending4);
  pending4 = setTimeout(update4, 60);
}
function update4() {
  const region = state.region;
  const day = state.day4;
  const month = +DAYS[day].slice(5, 7);
  const w = D.weather[region];
  const actual = actualWeather4();
  const scenario = scenarioWeather4();
  const ratios = dayRatios4();
  const dongs = featuresOf(DONGS, region);
  const rows = Object.fromEntries(dongs.map((f) => [f.properties.market_id, dayValue4(sharesOf(f.properties.market_id), ratios)]));
  const total = { base: sum(Object.values(rows).map((r) => r.base)), change: sum(Object.values(rows).map((r) => r.change)) };
  total.rate = total.base > 0 ? (total.change / total.base) * 100 : null;
  // 조작부
  $("dvSlider").value = day;
  $("dvDate").textContent = DAYS[day].slice(5).replace("-", "/") + ` (${WEEK[new Date(DAYS[day] + "T00:00:00").getDay()]})`;
  const kinds = [w.heat[day] ? "폭염일" : "", w.rain[day] ? "강수일" : "", w.rain_strong[day] ? "강한 비" : ""].filter(Boolean).join("·") || "이상기상 없음";
  $("dvActual").innerHTML = `그날 실제: 일최고기온 ${temperature(actual.temp)} · 일강수량 ${rainText(actual.rain)} · 1시간 최대 ${formatNumber(w.rain1h[day], 1)}mm<br>${kinds}${w.is_offday[day] ? " · 쉬는 날" : ""}`;
  $("dvTemp").value = scenario.temp;
  $("dvRain").value = scenario.rain;
  $("dvTempValue").textContent = temperature(scenario.temp);
  $("dvRainValue").textContent = rainText(scenario.rain);
  $("dvFlags").innerHTML = flagHtml(weatherFlags(region, scenario.temp, scenario.rain, month));
  // 머리 줄
  const marketMode = state.dong4 && state.scope4 === "market" && state.piece4;
  const shownId = state.dong4 ? (marketMode ? state.piece4 : state.dong4) : null;
  const shown = shownId ? (isDong(shownId) ? rows[shownId] : dayValue4(sharesOf(shownId), ratios)) : total;
  const name = shownId ? unitName(shownId) : `${region} 전체`;
  $("back4").hidden = !state.dong4;
  $("back4").textContent = `← ${region} 전체`;
  $("location4").textContent = state.dong4 ? `${unitName(state.dong4)} · 밀집 중심 상권` : `${region} 전체`;
  $("period4").textContent = `${dateLabel(day)}${w.is_offday[day] ? " · 쉬는 날" : ""}`;
  $("delta4").className = tone(shown.change);
  $("delta4").innerHTML = `${money(shown.change, true)}<span>${percent(shown.rate, 2)}</span>`;
  $("leftName4").textContent = name;
  $("rightName4").textContent = name;
  $("leftTotal4").textContent = money(shown.base);
  $("rightTotal4").textContent = money(shown.base + shown.change);
  $("baseWeather4").innerHTML = `${temperature(actual.temp)}<br>${rainText(actual.rain)}`;
  $("newWeather4").innerHTML = `${temperature(scenario.temp)}<br>${rainText(scenario.rain)}`;
  // 지도 (A 화면: 왼쪽 = 그날 매출 농도, 오른쪽 = 바꾼 매출 농도 × 증감 색)
  const max = Math.max(...Object.values(rows).flatMap((r) => [r.base, r.base + r.change]), 1e-9);
  const changedFill = (r) => amountFill(r.base + r.change, max, r.change < -1e-9 ? DOWN_COLOR : r.change > 1e-9 ? UP_COLOR : [115, 164, 145]);
  document.querySelector("#t4").classList.toggle("view-detail", !!state.dong4);
  if (state.dong4) {
    const r = rows[state.dong4];
    const common = { region, dongId: state.dong4, selectedMarket: state.piece4, industry: state.industry4,
      onPickMarket: (id) => { state.piece4 = id; state.scope4 = "market"; state.industry4 = null; update4(); setHash(); } };
    drawDetail("map4a", { ...common, tint: mixColor(BASE_COLOR, 0.12) });
    drawDetail("map4b", { ...common, tint: mixColor(r.change < 0 ? DOWN_COLOR : UP_COLOR, 0.12) });
    $("legend4").textContent = "상권 색 = 대표 업종(표) · 회색 = 인접 · 주황 점 = 점포 · 보라 = 역 · 북쪽 고정";
    $("scope4a").textContent = "같은 축·같은 범위 고정 · 선택 동 밖은 회색";
    $("scope4b").textContent = "상권 전체 경계 유지 · 업종 표 색과 같음";
  } else {
    const pick = (id) => { state.dong4 = id; state.piece4 = null; state.scope4 = "dong"; state.industry4 = null; update4(); setHash(); };
    drawOverview("map4a", { region, unit: "dong", fill: (id) => amountFill(rows[id].base, max), labelLines: (id) => [unitName(id), money(rows[id].base)],
      tooltip: (id) => `${unitName(id)} · ${money(rows[id].base)}`, selected: null, onPick: pick });
    drawOverview("map4b", { region, unit: "dong", fill: (id) => changedFill(rows[id]), labelLines: (id) => [unitName(id), money(rows[id].base + rows[id].change)],
      tooltip: (id) => `${unitName(id)} · ${money(rows[id].base + rows[id].change)} (${money(rows[id].change, true)}, ${percent(rows[id].rate, 2)})`, selected: null, onPick: pick });
    $("legend4").innerHTML = "행정동을 누르면 상권 확대<br>두 지도 같은 눈금";
    $("scope4a").textContent = "분석 업종 13개 · 그날 추정 매출(색이 진할수록 많음) · 원 가정";
    $("scope4b").textContent = "같은 눈금 · 감소 빨강 / 증가 청록";
  }
  renderDetail4(ratios, rows);
  $("foot4").innerHTML = `${MODEL_KR}의 날씨 곡선으로 계산한 조건부 시나리오이며 인과적인 피해액이 아닙니다. 그날 실제 매출 = 지역 업종 묶음의 그날 실제 매출(신한카드 결제) × 행정동 몫(추정 배분),
    날씨를 바꾸면 = 그날 실제 매출 × exp(곡선(바꾼 날씨) − 곡선(그날 실제 날씨)). 분석 업종 13개(웹 업종 묶음 15개)만 더합니다. 금액 단위는 원으로 가정했습니다.`;
}
function renderDetail4(ratios, rows) {
  const region = state.region;
  if (!state.dong4) {
    renderDetail("detail4", { empty: "행정동을 선택하면<br>밀집 중심 상권과 업종별 비율·추정 매출을 볼 수 있습니다." });
    return;
  }
  const marketMode = state.scope4 === "market" && state.piece4;
  const unitId = marketMode ? state.piece4 : state.dong4;
  const pieces = piecesOf(state.dong4);
  const selectedPiece = pieces.find((p) => p.market_id === state.piece4);
  const counts = countsOf(unitId, region);
  const v = isDong(unitId) ? rows[unitId] : dayValue4(sharesOf(unitId), ratios);
  const piece = selectedPiece ? dayValue4(selectedPiece.share, ratios) : null;
  const whole = selectedPiece ? dayValue4(sharesOf(selectedPiece.market_id), ratios) : null;
  renderDetail("detail4", {
    title: `${marketMode ? "밀집 중심 상권 " + featureById[unitId].properties.label + " 전체" : unitName(unitId)} · 업종별 비율과 추정 매출`,
    subtitle: `점포 ${formatNumber(sum(Object.values(counts)), 0)}개 · ` + (marketMode ? "행정동 밖까지 이어지는 원래 상권 전체 기준" : `밀집 중심 상권 ${pieces.length}개와 겹침`) +
      ` · 그날 ${money(v.base)} → ${money(v.base + v.change)} (${percent(v.rate, 2)})`,
    badge: marketMode ? "원래 상권 전체" : "행정동 전체",
    scope: { current: marketMode ? "market" : "dong", marketEnabled: !!state.piece4 },
    rows: detailRows(counts, industryValues4(unitId, ratios)), ratio: state.ratio4, industry: state.industry4,
    ratioNotes: { store: marketMode ? "원래 상권 전체 분류 점포 수 기준" : "행정동 전체 분류 점포 수 기준", sales: "모형 적용 업종의 그날 추정 매출 기준" },
    baseLabel: "그날 매출", changedLabel: "바꾼 날씨 매출",
    pieces, selectedMarket: state.piece4,
    marketInfo: selectedPiece ? `선택: 밀집 중심 상권 ${selectedPiece.label} · 이 행정동 안 부분 ${money(piece.base)} → ${money(piece.base + piece.change)}` +
      ` (상권 전체 ${money(whole.base)}의 ${whole.base > 0 ? formatNumber((piece.base / whole.base) * 100, 1) : "–"}%)` : `${unitName(state.dong4)} 안 밀집 중심 상권 ${pieces.length}개 · 회색은 인접 행정동·상권`,
    note: marketMode ? "표는 행정동 경계 밖까지 포함한 원래 상권 전체의 점포·추정 매출입니다. 이 행정동 안 부분의 매출은 위 줄에 따로 적었습니다(행정동 몫 × 행정동 안 조각 몫). 모형 미적용 업종은 비워 둡니다."
      : "표는 선택한 행정동 전체의 점포·추정 매출입니다. 지도 상권을 누르면 그 원래 상권 전체의 업종을 따로 볼 수 있습니다. 상권 전체 대표 업종을 행정동 안 부분의 업종이라고 단정하지 않습니다.",
    on: {
      scope: (s) => { state.scope4 = s; update4(); },
      ratio: (r) => { state.ratio4 = r; renderDetail4(ratios, rows); },
      industry: (id) => { state.industry4 = state.industry4 === id ? null : id; update4(); },
      market: (id) => { state.piece4 = id; state.scope4 = "market"; state.industry4 = null; update4(); setHash(); },
    },
  });
}

// ------------------------------------------------------------------ 탭 5. 방법과 한계
function init5() {
  const meta = D.modeling_meta;
  const trainYears = meta.holdout_train_years;
  const testYears = meta.holdout_test_years;
  const band = D.meta.per_store_band;
  const M = D.meta;
  const mainSet = MARKETS;
  const pctText = (o) => D.regions.map((r) => `${r} ${o[r]}%`).join(", ");
  const tbl = (rows, cols) => `<div class="tblwrap">${table(rows, cols)}</div>`;
  const pieceCount = (region) => sum(Object.entries(DONGS.pieces).filter(([k]) => k.startsWith(region)).map(([, v]) => v.length));
  $("doc").innerHTML = `
  <h2 id="doc1">1. 데이터</h2>
  <ul>
    <li>신한카드 카드 소비 데이터 (대회 제공, 2025년 7~12월): 개인 결제만(법인 제외), 분석 업종 68개. 금액은 모두 신한카드 결제 기준입니다.</li>
    <li>기상청 기상자료개방포털 관측 자료: 강남은 AWS 400(빈 시각은 ASOS 108로 보완), 춘천은 ASOS 101. 기상특보 통보문(호우특보)</li>
    <li>소상공인시장진흥공단 상가(상권)정보 (2025년 10월): 상권 정의, 점포 구성, 행정동 층의 점포 수, 확대 지도의 점포 점</li>
    <li>SK텔레콤 유동인구 (50m 격자, 성·연령, 월 단위, 대회 제공): 상권·행정동 연령 구성 보정</li>
    <li>서울특별시 상권분석서비스 추정매출-행정동 (2025년 3·4분기): 점포당 매출 변동 폭 (강남만)</li>
    <li>행정동 경계(2025-04-01): 지도의 행정동과 지역 경계. 지도는 행정동·상권 경계만 그린 그림이고 배경지도는 쓰지 않습니다.</li>
    <li><b>금액 단위</b>: ${M.amount_unit_note}. 화면의 "만 원"·"억 원"은 원 단위로 가정한 값입니다.</li>
  </ul>
  <h2 id="doc2">2. 이상기상 정의 (일 단위)</h2>
  ${tbl([
    { a: "폭염일", b: "일최고기온 33℃ 이상 (기상청 폭염일수 정의, 하루 기준)" },
    { a: "강수일", b: "일강수량 10mm 이상 (그날 0~23시 시간 강수의 합)" },
    { a: "강한 비", b: "1시간 강수량 15mm 이상인 시각이 있는 날 (기상청 예보용어). 강수일에 더하는 추가 항" },
    { a: "고습도일", b: "일평균 상대습도 80% 이상 (보조)" },
    { a: "한파", b: "일최저기온 −5℃ 이하. 7~12월이라 사례가 적어 03 노트북의 탐색용 회귀에서 통제 변수로만 씀" },
  ], [{ k: "a", label: "이상기상", text: true }, { k: "b", label: "정의", text: true }])}
  <p>이 정의는 프리셋(관측된 이상기상일의 효과 평균)과 그래프의 배경 띠에 씁니다. 직접 조정과 날짜로 보기는 팀 모형의 입력(일최고기온, 일강수량)을 그대로 조작합니다(8·9절).</p>
  <h2 id="doc3">3. 모형</h2>
  <ul>
    <li><b>효과를 내는 모형: 팀 모형 (업종별 HGAM)</b>: 분석 업종 13개마다 하나이고, 10개 지역(강남·춘천 2025년, 경기 8개 시 2022~2025년)을 함께 맞춥니다(04 노트북).
      log(1 + 매출) = (지역 × 연도 × 월) + (지역 × 요일) + 지역별 (공휴일 + 추석 연휴 + 월말) + f(일최고기온) + g(log(1 + 일강수량)) + 지역별 곡선 f<sub>지역</sub>, g<sub>지역</sub>.
      날씨 입력이 연속값 곡선이라 폭염·강수 0/1 항이 없습니다. 95% 구간은 04 노트북의 주 단위 블록 부트스트랩에서 냅니다(10절).
      <b>연령대와 고습도 항이 없어 화면에서 그 값은 비워 둡니다</b>(모든 연령대에 같은 효과). 달 × 기온 항도 없어, 기온 곡선 하나가 7~12월 모든 달에 같습니다.</li>
    <li><b>프리셋 효과의 계산 방식</b>: 날씨 값만 바꿔 두 번 예측한 차이입니다. 폭염일 = exp(폭염일 평균[예측(그날 일최고기온) − 예측(T<sub>기준</sub>)]) − 1, 강수일 = exp(강수일 평균[예측(그날 일강수량) − 예측(0mm)]) − 1,
      강한 비 추가 = 강한 비가 함께 온 강수일의 같은 값에서 강수일 값을 뺀 몫입니다. 즉 한 기온·한 강수량의 효과가 아니라 <b>이상기상일 여러 날의 효과를 log 단위로 평균</b>한 값입니다.
      T<sub>기준</sub> = 7~8월 폭염이 아닌 날 일최고기온의 중앙값 (강남 ${temperature(M.t_ref["강남"])}, 춘천 ${temperature(M.t_ref["춘천"])}).
      업종 묶음은 그 묶음이 든 분석 업종(KSIC 소분류가 같은 것)의 값을 씁니다. 분석 업종에 없는 묶음 10개와 상권 추정 제외 업종은 효과가 없습니다("추정 불가").</li>
    <li><b>예측 성능을 비교한 모델</b> (4·5절): 기준(지역 × 요일 평균), 다중선형회귀, HGAM, XGBoost, LightGBM. 입력은 지역·요일·월·공휴일·추석 연휴·월말·추세·연도와 일최고기온·log(1 + 일강수량)입니다.
      분석 업종마다 10개 지역을 함께 학습합니다. 화면의 효과(탭 1~4)는 이 가운데 HGAM(팀 모형)에서 나옵니다. 설명할 수 있는 모델 가운데 성능이 가장 좋아 팀 모형으로 정했고, XGBoost·LightGBM은 비교표에만 둡니다(팀 결정).</li>
    <li>탐색용 회귀 (03 노트북): log(매출) = 칸마다 기본값 + 업종마다 달력 + 이상기상 0/1 항. 칸을 합쳐 공통 계수 하나를 보고, 95% 구간은 주 단위 클러스터 표준오차로 냅니다. 화면의 값에는 쓰지 않습니다.</li>
  </ul>
  <h2 id="doc4">4. 예측 성능</h2>
  <p>날씨와 달력 정보로 그날 매출을 맞히는 다섯 모델을 같은 입력, 같은 겹으로 비교했습니다(05 노트북). 날짜 단위 ${meta.n_folds}겹 교차검증이고, 관측 기간 안의 날을 맞히는 <b>보간</b> 성능입니다.
    WAPE = Σ|실제 − 예측| ÷ Σ실제(총매출을 몇 % 틀리나), log-MAE = 평균 |log 실제 − log 예측|이고 둘 다 작을수록 좋습니다. 이상기상일은 폭염일 또는 강수일입니다.
    자료는 ${meta.datasets.join("과 ")}의 분석 업종 13개이고, 업종마다 10개 지역을 함께 학습한 뒤 자료마다 나눠 셉니다. 목표로 삼은 WAPE는 ${meta.wape_goal}% 미만입니다.</p>
  ${tbl(D.model_scores, [{ k: "data", label: "자료", text: true }, { k: "model", label: "모델", text: true }, { k: "wape", label: "WAPE(%)", f: fmtNum(1) },
    { k: "log_mae", label: "log-MAE", f: fmtNum(3) }, { k: "r2_log", label: "R²(log)", f: fmtNum(3) },
    { k: "wape_event", label: "이상기상일 WAPE(%)", f: fmtNum(1) }, { k: "source", label: "출처", text: true }])}
  <p>HGAM은 팀원이 R(mgcv)로 짠 모형을 이 저장소에서 파이썬으로 옮겨 맞춘 값입니다. 팀원의 R 결과와 업종별 WAPE 차이가 0.12%p 안입니다. 화면의 효과를 낸 팀 모형이 이 HGAM입니다(3절).</p>
  <p>매출이 크게 떨어지는 날을 가려내는 분류 모델은 두지 않았습니다.</p>
  <h2 id="doc5">5. 조건을 바꿔도 같은가: 날씨를 빼면, 다음 해를 맞히면</h2>
  <p><b>날씨를 빼고 다시 학습하면</b> (06 노트북 1절): 날씨 기여(%p) = 날씨를 뺀 모델의 WAPE − 날씨를 넣은 모델의 WAPE. 양수면 날씨가 예측을 도운 것입니다.
    날씨 기여가 작다는 것은 날씨가 매출에 영향이 없다는 뜻이 아닙니다. 날마다의 매출 대부분은 요일·월·추세가 설명하고, 날씨는 그 위의 작은 변동입니다.</p>
  ${tbl(D.weather_contribution, [{ k: "data", label: "자료", text: true }, { k: "model", label: "모델", text: true }, { k: "wape", label: "WAPE(%)", f: fmtNum(2) },
    { k: "wape_without", label: "날씨 뺀 WAPE(%)", f: fmtNum(2) }, { k: "contribution_pp", label: "날씨 기여(%p)", f: fmtSigned(2) },
    { k: "contribution_event_pp", label: "이상기상일 날씨 기여(%p)", f: fmtSigned(2) }, { k: "source", label: "출처", text: true }])}
  <p><b>다음 해를 맞히면</b> (06 노트북 2절): ${meta.holdout_dataset} ${trainYears[0]}~${trainYears[trainYears.length - 1]}년으로 학습하고 ${testYears.join("·")}년을 한 번만 예측했습니다. "보간"은 4절의 교차검증 값입니다.
    치우침 = Σ(예측 − 실제) ÷ Σ실제이고, 음수면 전체로 낮게 예측한 것입니다. 날씨는 그날 관측한 값을 넣었으므로(일기예보가 아님) 실제로 앞날을 맞힐 때는 이보다 나쁠 수 있습니다.</p>
  ${tbl(D.holdout_scores, [{ k: "model", label: "모델", text: true }, { k: "wape_cv", label: "보간 WAPE(%)", f: fmtNum(1) },
    { k: "wape_holdout", label: `${testYears.join("·")}년 떼어 두기 WAPE(%)`, f: fmtNum(1) }, { k: "change_pp", label: "차이(%p)", f: fmtSigned(1) },
    { k: "bias_holdout", label: "치우침(%)", f: fmtSigned(1) }])}
  <h2 id="doc6">6. 상권 추정의 가정</h2>
  <ul>
    <li>상권 (${mainSet.label}): ${mainSet.desc}. 정의는 settings.md의 <code>market_area.method</code>와 <code>market_area.greedy</code>에 있고, 09 노트북이 data.js의 <code>market_sets.main</code>으로 넣습니다. 방법은 아래 6-1절.</li>
    <li>상권 추정 매출 = Σ(지역 업종 묶음 매출 × 상권의 몫). 몫 = Σ<sub>행정동</sub> (지역 → 행정동 몫 × 행정동 안 상권 조각의 몫). 종합 소매업은 편의점, 슈퍼·할인점, 기타로 나눕니다.</li>
    <li>지역 → 행정동 몫: 세세분류 점포 무게로 센 점포 점수와 20~39세 유동인구 변환(요일 보정 포함)으로 냅니다. 팀원이 음식점 매출로 만든 배분 틀을 분석 업종마다 경기 8개 시의 행정동 실제 매출로 배웠고,
      업종마다 다른 시 검증이 가장 낮은 방식을 골랐습니다(08 노트북 2-1절). 날마다의 몫을 184일 매출로 평균해 몫 하나로 둡니다. 분석 업종 밖 묶음은 점포 수 비중만 씁니다.</li>
    <li>행정동 → 상권 조각 몫: 같은 점포 무게로 센 점포 점수의 비중입니다(행정동 안에는 정답이 없어 유동인구는 쓰지 않음). 상권에 들지 않는 점포의 몫은 어느 상권에도 가지 않습니다.</li>
    <li><b>상권 조각</b> (탭 1·4의 행정동 확대 화면): 원래 상권 경계를 행정동 경계로 자른 부분입니다(강남 ${pieceCount("강남")}개, 춘천 ${pieceCount("춘천")}개. 겹친 면적 ${MAP_SETTINGS.min_piece_m2}m² 이상이거나 점포로 몫을 낸 조각).
      조각 매출 = 지역 업종 묶음 매출 × 행정동 몫 × 행정동 안 조각 몫이고, 한 상권의 조각을 모두 더하면 상권 매출입니다. 확대 화면의 표는 행정동 전체 또는 원래 상권 전체 기준이고, 조각 매출은 상권 정보 줄에 따로 적습니다.
      조각의 색은 원래 상권 전체에서 점포가 가장 많은 업종(대표 업종)입니다.</li>
    <li>짝이 되는 점포가 없는 7개 업종(백화점·면세점·쇼핑몰·택시·고속버스·주차장·영화/공연)은 상권·행정동 추정에서 뺍니다: ${pctText(M.excluded_share_pct)} (카드 데이터에서 다시 계산).</li>
    <li>상권 안 점포의 추정 매출은 지역 배분 가능 매출의 ${pctText(mainSet.market_cover_pct)}입니다.</li>
    <li>연령: 업종 묶음마다 지역 카드 고객 연령 비중에 (단위 유동인구 연령 비중 ÷ 지역 유동인구 연령 비중)을 곱합니다. 유동인구는 손님이 아니라 그 자리에 있던 사람이라 상대적 차이만 씁니다.</li>
    <li>금액 범위: ${HAS_CI ? "감소율 95% 구간 × " : ""}점포당 매출 변동 폭 ${band[0].toFixed(2)}~${band[1].toFixed(2)}배 (강남 행정동별 점포당 매출의 25~75% 분위). 춘천도 같은 폭을 씁니다.</li>
    <li><b>"추정(배분)"의 뜻</b>: 상권·행정동 값은 지역 합계(신한카드 결제)를 점포 수·유동인구와 연령 비중으로 나눈 값입니다. 상권·행정동 안에서 관측한 매출이 아니고, 단위 사이 차이는 업종 구성 차이에서만 나옵니다(팀 모형의 효과는 연령대마다 같습니다).</li>
  </ul>
  <h2 id="doc61">6-1. 상권 정의: ${mainSet.label}</h2>
  <p>상권 정의는 팀 결정으로 하나입니다. 경기 9개 시에도 같은 정의로 상권을 만들어 전처리 결과로 남겼지만(경기 자료의 분석·모형용), 이 웹페이지에는 넣지 않았습니다.
    지하철·철도역은 행정동 확대 지도에 표시합니다(OpenStreetMap 2025-12-31, 공식 데이터셋 15, 강남·춘천만).
    지역 전체 지도는 ${D.regions.map((r) => `${r}은 ${MAP_SETTINGS.overview_frame[r] === "markets" ? "모든 상권" : "모든 행정동"}`).join(", ")}이 들어가는 범위로 맞춥니다(춘천은 시 면적이 넓고 상권이 도심에 모여 있습니다).</p>
  <div class="def-card">${defCard(M.market_note)}</div>
  ${tbl(D.regions.map((r) => ({ r, m: mainSet.summary[r]?.n_market, c: mainSet.summary[r]?.counted_inside_pct, a: mainSet.summary[r]?.area_km2 })),
    [{ k: "r", label: "지역", text: true }, { k: "m", label: "상권 수" }, { k: "c", label: "생활밀착 점포 중 상권 안(%)" }, { k: "a", label: "면적 합(㎢)" }])}
  <h2 id="doc7">7. 행정동 층의 배분 가정</h2>
  <ul>
    <li>행정동 값은 상권 결과를 합친 값이 아닙니다. 행정동 안의 <b>모든</b> 생활밀착 점포(상권 밖 점포 포함)로 지역 매출을 따로 배분합니다: 지역 업종 묶음 매출 × 행정동의 몫(6절의 지역 → 행정동 몫. 행정동은 지역 전체를 덮어 상권 밖의 몫이 없습니다), 연령은 상권과 같은 유동인구 보정.</li>
    <li>점포는 상가정보 ${M.snapshot.slice(0, 4)}년 ${+M.snapshot.slice(4)}월 기준, 점포 <code>행정동코드</code>(8자리) = 행정동 경계 <code>adm_cd2</code>(10자리)의 앞 8자리. 경계는 강남 22·춘천 25개 행정동만 뽑아 단순화했습니다.</li>
    <li>행정동 추정 매출 합은 지역 분석 업종 매출의 ${pctText(M.dong_alloc_pct)}입니다. 나머지는 짝이 되는 점포가 없는 7개 업종(${pctText(M.excluded_share_pct)})과 지역에 점포가 없는 묶음(${pctText(M.dong_nostore_share_pct)})입니다.</li>
    <li><b>상권 합계와 행정동 합계는 맞지 않습니다.</b> 상권은 생활밀착 점포가 모인 곳만 덮어 상권 밖 점포 몫(배분 가능 매출의 ${D.regions.map((r) => `${r} ${(100 - mainSet.market_cover_pct[r]).toFixed(1)}%`).join(", ")})이 빠지고, 행정동은 지역 전체를 덮기 때문입니다.
      또 한 상권이 두 행정동에 걸칠 수 있어 상권 값을 행정동으로 더하지 않습니다(행정동 안 부분은 상권 조각, 6절).</li>
  </ul>
  <h2 id="doc8">8. 날씨 조작의 계산 (탭 1·2 직접 조정, 탭 4 날짜로 보기)</h2>
  <ul>
    <li><b>조작하는 값 = 팀 모형의 날씨 입력</b>: 일최고기온(℃)과 일강수량(mm). 1시간 강수 강도는 모형 입력이 아니라 조작하지 않습니다.
      범위는 기온 ${temperature(CURVES.temp_grid[0])}~${temperature(CURVES.temp_grid[CURVES.temp_grid.length - 1])}, 일강수량 ${rainText(CURVES.rain_grid[0])}~${CURVES.rain_grid[CURVES.rain_grid.length - 1]}mm입니다(settings.md <code>web.direct</code>).</li>
    <li><b>곡선 두 개</b>: HGAM은 기온 곡선과 강수 곡선을 더하는 꼴이라, 지역 × 업종 묶음마다 두 곡선을 따로 냅니다(09 노트북, 04 노트북이 저장한 팀 모형을 08 노트북과 같은 호출로 읽음).
      기온 곡선 = log[예측(T, 0mm) ÷ 예측(기준 기온, 0mm)], 강수 곡선 = log[예측(기준 기온, R) ÷ 예측(기준 기온, 0mm)]. 묶음 효과 = exp(기온 곡선(T) + 강수 곡선(R)) − 1.
      기온은 1℃ 격자(지역마다 관측 최저·최고·기준 기온을 격자 점으로 더함), 일강수량은 1mm 격자이고 사이는 선형 보간합니다.</li>
    <li><b>끝값 멈춤</b>: 기온이 2025년 관측 범위(${D.regions.map((r) => `${r} ${temperature(CURVES.obs_min[r])}~${temperature(CURVES.obs_max[r])}`).join(", ")}) 밖이거나
      일강수량이 관측 최대(${D.regions.map((r) => `${r} ${rainText(CURVES.rain_obs_max[r])}`).join(", ")})보다 많으면 곡선이 끝값에서 멈추고, 화면에 알림을 띄웁니다.</li>
    <li><b>직접 조정(탭 1·2)의 기준</b>: 기준 날씨 = 기준 기온(<code>model.gam.heat_effect_reference</code> = 7~8월 폭염이 아닌 날 일최고기온의 중앙값: ${D.regions.map((r) => `${r} ${temperature(baseTemp(r))}`).join(", ")})·비 없음.
      단위 변화율 = Σ 추정 매출 × 묶음 효과 ÷ Σ 추정 매출(효과가 있는 묶음), 하루 변화 금액 = 7~12월 하루 평균 추정 매출 × 변화율로 프리셋과 같은 가중입니다. 점추정만 보여 줍니다.</li>
    <li><b>프리셋과의 차이</b>: 프리셋은 관측된 이상기상일 여러 날의 효과 평균이고, 직접 조정은 한 날씨의 효과입니다. 그래서 직접 조정에서 일강수량 10mm의 값은 프리셋 "강수일"(10mm 이상인 날들의 평균)과 같지 않습니다.</li>
    <li><b>2026년 기록값 출처</b>: ${Object.values(RECORDS).map((r) => `${r.label} (${r.date}), ${r.source}: <a href="${r.url}" target="_blank" rel="noopener">${r.url}</a>`).join("<br>")}</li>
  </ul>
  <h2 id="doc9">9. 날짜로 보기 (탭 4)</h2>
  <ul>
    <li><b>날짜</b>: 2025-07-01~12-31의 184일을 막대로 고릅니다. 팀 모형의 달력 항(지역 × 연 × 월, 지역 × 요일, 공휴일)이 날짜 하나로 정해지므로, 그날 실제 매출이 그날의 달력을 그대로 담습니다.</li>
    <li><b>왼쪽 지도 (그날 실제)</b>: 행정동의 그날 매출 = Σ 지역 업종 묶음의 그날 실제 매출 × 행정동 몫(추정 배분). 분석 업종 13개(웹 업종 묶음 15개)만 더합니다.</li>
    <li><b>오른쪽 지도 (날씨를 바꾸면)</b>: 그날 매출 × exp(곡선(바꾼 기온, 바꾼 일강수량) − 곡선(그날 실제 기온, 그날 실제 일강수량)). 조작부의 처음 값은 그날 실제 날씨이고, 그대로면 두 지도가 같습니다.
      다른 날짜로 옮겨도 직접 바꾼 날씨는 그대로 두고, "그날 날씨로"를 누르면 그날 실제 날씨로 돌아갑니다.</li>
    <li><b>그 달에 없던 날씨</b>: 모형에는 달 × 기온 항이 없어 기온 곡선 하나를 모든 달에 씁니다. 바꾼 기온이 2025년 그 달의 관측 범위 밖(예: 12월 33℃)이면 화면에 알리고, 그 값은 곡선을 그대로 옮겨 쓴 것으로 읽습니다.</li>
    <li><b>행정동 확대</b>: 행정동을 누르면 그 행정동과 겹치는 상권까지 북쪽을 위로 고정해 확대합니다(회색 = 인접 행정동·상권, 주황 점 = 점포, 보라 = 역). 상권을 누르면 원래 상권 전체의 업종 표를 보고, 이 행정동 안 부분(조각)의 매출은 상권 정보 줄에 적습니다(6절).</li>
    <li>조건부 시나리오이며 인과적인 피해액이 아닙니다. 상권·행정동 값은 추정(배분)입니다.</li>
  </ul>
  <h2 id="doc10">10. 구간</h2>
  <p>화면의 효과를 내는 팀 모형(업종별 HGAM)의 95% 구간은 04 노트북의 주 단위 블록 부트스트랩(10개 지역이 같은 주를 함께 뽑아 200번 다시 맞춤)에서 냅니다.
    프리셋의 변화율·하루 변화 금액 범위와 탭 3 곡선의 띠가 이 구간입니다. 직접 조정 값, 2026년 기록 프리셋, 날짜로 보기 값에는 구간이 없습니다.
    <b>상권·행정동 배분의 오차는 구간에 들어 있지 않습니다.</b></p>
  <h2 id="doc11">11. 모형 이름(model_id)과 더미 사용 현황</h2>
  <p>화면 위쪽에 model_id를 보여 줍니다. 값을 얻지 못해 더미로 채운 필드는 model_id = "dummy"이고, 그 필드를 쓰는 화면에 "더미 데이터 — 실제 결과 아님" 배너가 뜹니다. 지금 더미로 채운 필드: <b>${M.dummy_fields.length ? M.dummy_fields.join(", ") : "없음"}</b>.</p>
  ${tbl(M.fields, [{ k: "label", label: "필드", text: true }, { k: "model_id", label: "model_id", text: true }, { k: "tabs", label: "쓰는 탭", text: true, f: (v) => v.map((t) => t.replace("t", "탭 ")).join(", ") }, { k: "source", label: "만든 곳", text: true }])}
  <h2 id="doc12">12. 한계</h2>
  <ul>
    <li>모든 결과는 탐색적입니다. 같은 기간 자료 안에서 비교한 결과이고 인과를 뜻하지 않습니다.</li>
    <li>금액은 신한카드 결제 기준이고, 상권·행정동 금액은 배분할 수 있는 매출 기준입니다. 금액 단위는 확인되지 않았습니다(1절).</li>
    <li>상권·행정동 단위 정답 자료가 없어 추정값을 직접 검증할 수 없습니다. 단위 사이 차이는 구성 차이에서 나옵니다.</li>
    <li>2026년 기록값(42.5℃)은 2025년 자료의 범위 밖이라 기온 곡선이 관측 최고에서 멈춘 값입니다. 일강수량도 관측 최대보다 많으면 같은 값입니다.</li>
    <li>모형에 달 × 기온 항이 없어, 그 달에 관측되지 않은 기온(예: 12월 33℃)의 값은 7~12월 전체에서 맞춘 곡선을 그대로 쓴 값입니다(9절).</li>
    <li>카드 데이터의 빈 칸이 5건 미만 마스킹인지 확인되지 않았습니다. 상가정보 시점(2025년 10월)과 카드 기간(7~12월)이 다릅니다.</li>
    <li>폭염 기간 대부분이 휴가철과 겹칩니다. 7~12월 자료라 한파 사례가 적어 한파는 통제 변수로만 썼습니다.</li>
  </ul>
  <h2 id="doc13">13. 재현</h2>
  <p>모든 정의값은 settings.md 한 곳에 있습니다(웹페이지 값은 <code>web</code> 절). 전처리는 code/preprocess.py 하나로 하고,
    분석은 노트북 01~11을 번호 순서대로 돌립니다. 이 페이지의 모든 숫자는 09 노트북(웹페이지 데이터 만들기)이 만든 data/data.js에서 옵니다.</p>`;
  $("toc5").innerHTML = [...$("doc").querySelectorAll("h2")].map((h) => `<a href="#t5" data-target="${h.id}">${h.textContent}</a>`).join("");
  $("toc5").querySelectorAll("a").forEach((a) => (a.onclick = (e) => { e.preventDefault(); $(a.dataset.target).scrollIntoView({ behavior: "smooth", block: "start" }); }));
}
// 상권 정의 설명 카드 (탭 5, data.js meta.market_note, 09 노트북이 settings.md 값으로 만든 글)
function defCard(d) {
  const list = (xs) => `<ul>${xs.map((x) => `<li>${x}</li>`).join("")}</ul>`;
  return `<div><b>${d.name}</b> <span class="badge">상권 정의</span> <span class="badge">규칙 (학습 없음)</span></div>
    <div>${d.idea}</div>
    <div class="def-sec">방법</div><ol>${d.steps.map((x) => `<li>${x}</li>`).join("")}</ol>
    <div class="def-sec">좋은 점</div>${list(d.pros)}
    <div class="def-sec">한계</div>${list(d.cons)}
    <div class="def-sec">재현</div><div>${d.repro}</div>
    <div class="def-sec">자료</div><div>${d.data}</div>`;
}

// ------------------------------------------------------------------ 지금 쓰지 않는 주소 안내 (?def=, ?compare=, #t6)
function renderDefNote(oldTab6) {
  const old = [...OLD_PARAMS.map((k) => `?${k}=`), ...(oldTab6 ? ["#t6"] : [])];
  const el = $("defNote");
  el.classList.toggle("on", old.length > 0);
  if (old.length) el.textContent = `상권 정의는 밀집 중심 하나입니다. 주소의 ${old.join(" · ")}는 지금 쓰지 않아 기본 화면으로 엽니다.`;
}

// ------------------------------------------------------------------ 탭·지역 전환, model_id 표시, 더미 배너, 주소 상태
const INIT = { t1: init1, t2: init2, t3: init3, t4: init4, t5: init5 };
const UPDATE = { t1: update1, t2: update2, t3: update3, t4: update4, t5: () => {} };
const inited = {};
function screenFields() {   // 지금 화면이 쓰는 필드 (탭 1의 곡선 필드는 직접 조정 모드일 때만)
  return D.meta.fields.filter((f) => f.tabs.includes(state.tab) && !(f.key === "curves" && state.tab === "t1" && state.mode !== "direct"));
}
function updateBanner() {
  const dummy = screenFields().filter((f) => f.model_id === "dummy");
  const el = $("dummyBanner");
  el.classList.toggle("on", dummy.length > 0);
  el.textContent = "더미 데이터 — 실제 결과 아님";
  el.title = "더미로 채운 필드: " + dummy.map((f) => f.label).join(", ");
  const ids = [...new Set(screenFields().map((f) => f.model_id))];
  const modelId = $("modelId");
  modelId.textContent = `model_id: ${ids.join(" · ") || "(모형 없음: 실제 값)"}`;
  modelId.title = "화면 필드와 모형 이름\n" + D.meta.fields.map((f) => `${f.label}: ${f.model_id}`).join("\n");
}
function setHash() {
  let selection = null;
  if (state.tab === "t1") selection = state.pick1;
  if (state.tab === "t2") selection = state.market2;
  if (state.tab === "t4") selection = DAYS[state.day4] + (state.dong4 ? ":" + state.dong4 : "");
  const query = new URLSearchParams(location.search);
  ["def", "compare"].forEach((k) => query.delete(k));         // 지금 쓰지 않는 상권 정의 매개변수는 주소에서 지운다
  const search = query.toString() ? "?" + query.toString() : "";
  history.replaceState(null, "", location.pathname + search + "#" + state.tab + (selection ? ":" + selection : ""));
}
function showTab(tab) {
  state.tab = tab;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.tab === tab));
  document.querySelectorAll(".tab").forEach((s) => s.classList.toggle("on", s.id === tab));
  if (tab !== "t4" && inited.t4) stop4();
  if (!inited[tab]) { inited[tab] = true; INIT[tab](); }
  else {
    if (tab === "t1") renderScenario("scen1", true);
    if (tab === "t2") renderScenario("scen2", false);
    UPDATE[tab]();
  }
  Object.values(charts).forEach((c) => c.resize());
  updateBanner();
  setHash();
  window.scrollTo(0, 0);
}
function setRegion(region) {
  if (state.region !== region) {
    Object.assign(state, { region, pick1: null, dong1: null, piece1: null, scope1: "dong", industry1: null, market2: null, dong4: null, piece4: null, scope4: "dong", industry4: null });
  }
  $("regionSwitch").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.r === region));
  for (const id of ["scen1", "scen2"]) if ($(id).innerHTML) renderScenario(id, id === "scen1");
  Object.keys(inited).forEach((t) => UPDATE[t]());
  setHash();
}
$("regionSwitch").innerHTML = D.regions.map((r) => `<button data-r="${r}" class="${r === state.region ? "on" : ""}">${r}</button>`).join("");
$("regionSwitch").querySelectorAll("button").forEach((b) => (b.onclick = () => setRegion(b.dataset.r)));
document.querySelectorAll("#tabs button").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));
window.addEventListener("resize", () => Object.values(charts).forEach((c) => c.resize()));
// 주소 끝에 #t2처럼 탭을, #t1:강남_202510_094(상권)·#t1:강남_dong_11680510(행정동)처럼 탭과 단위를, #t4:2025-08-02(:행정동)처럼 날짜를 적으면 그 상태로 연다
const [hashTab, hashSelection, hashExtra] = decodeURIComponent(location.hash.slice(1)).split(":");
renderDefNote(hashTab === "t6");
const firstTab = INIT[hashTab] ? hashTab : "t1";
if (firstTab === "t4" && hashSelection && DAYS.includes(hashSelection)) {
  state.day4 = DAYS.indexOf(hashSelection);
  if (hashExtra && featureById[hashExtra] && isDong(hashExtra)) { state.region = hashExtra.split("_")[0]; state.dong4 = hashExtra; }
} else if (hashSelection && featureById[hashSelection]) {
  const region = hashSelection.split("_")[0];
  if (D.regions.includes(region)) state.region = region;
  if (firstTab === "t2" && !isDong(hashSelection)) state.market2 = hashSelection;
  else if (isDong(hashSelection)) Object.assign(state, { unit1: "dong", pick1: hashSelection, dong1: hashSelection });
  else Object.assign(state, { unit1: "market", pick1: hashSelection, scope1: "market" });
}
$("regionSwitch").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.r === state.region));
showTab(firstTab);
