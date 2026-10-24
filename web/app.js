"use strict";
// 이상기상과 상권 매출 웹페이지: 날짜로 보기 화면 하나. 2025-07-01~12-31 가운데 한 날을 골라, 그날 실제 매출(왼쪽)과 날씨를 바꾼 매출(오른쪽)을 견준다.
// 데이터는 09 노트북(웹페이지 데이터 만들기)이 만든 data/data.js(window.WEB_DATA)뿐이다. 지도는 행정동·상권 경계를 SVG로 그린다(배경지도 없음).
// 브라우저에서 모형을 다시 맞추지 않는다. 브라우저 계산은 아래뿐이다.
//   1) 날씨 비율: 업종 묶음마다 exp(곡선(바꾼 기온, 바꾼 일강수량) − 곡선(그날 실제 기온, 그날 실제 일강수량)).
//      곡선 = 기온 곡선 + 강수 곡선(팀 모형 업종별 HGAM에 날씨 값 하나만 바꿔 넣은 log 비율, data.js curves). 격자 사이는 선형 보간, 2025년 관측 범위 밖은 끝값
//   2) 단위(행정동·상권·상권 조각)의 그날 매출 = Σ 지역 업종 묶음의 그날 실제 매출 × 단위의 몫, 바꾼 날씨의 매출 = 그날 매출 × 날씨 비율
// 금액은 만 원 단위로 다룬다
window.addEventListener("error", (e) => {   // 스크립트 오류를 화면에 알린다 (data.js 없음 등)
  const box = document.getElementById("errbox");
  if (box) { box.classList.add("on"); box.textContent = "페이지를 여는 중 문제가 생겼습니다: " + (e.message || e) + " (data/data.js와 vendor/ 폴더를 확인하세요)"; }
});
const D = window.WEB_DATA;
const DAYS = D.days;
const N_DAYS = DAYS.length;
const OTHER = D.groups.find((g) => !g.market).id;          // 상권 추정 제외 업종 묶음
const GROUP_IDS = D.groups.map((g) => g.id);
const GROUP_NAME = Object.fromEntries(D.groups.map((g) => [g.id, g.name]));
const CURVES = D.curves;
const MAP_SETTINGS = D.meta.map;
const ZOOM = MAP_SETTINGS.zoom;                            // 지도 확대: max 최대 배율, step 단추 한 번, markets 지역 전체 지도에 상권·역이 나타나는 배율
const PLAY = D.meta.date_view;
const MARKETS = D.markets;                                 // 상권 (밀집 중심)
const DONGS = D.dongs;                                     // 행정동 층과 행정동 안 상권 조각
const WEEK = ["일", "월", "화", "수", "목", "금", "토"];
const MODEL_KR = "팀 모형(업종별 HGAM)";
const state = {
  region: D.regions[0],
  day: 0, temp: null, rain: null,                          // 바꾼 날씨 (null이면 그날 실제)
  dong: null, piece: null, scope: "dong", ratio: "store", industry: null,   // 확대한 행정동, 그 안에서 고른 상권, 상세 표의 범위·비중·강조 업종
  timer: null, playLeft: null, playMs: PLAY.play_ms,
};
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
const temperature = (t) => `${formatNumber(t, 1)}℃`;
const rainText = (mm) => (mm <= 0 ? "비 없음" : `${formatNumber(mm, 1)}mm`);
const tone = (value) => (value == null || Math.abs(value) < 1e-9 ? "neutral" : value < 0 ? "down" : "up");
const sum = (values) => values.reduce((total, v) => total + v, 0);
function dateLabel(day) {
  const date = new Date(DAYS[day] + "T00:00:00");
  return `${DAYS[day]} (${WEEK[date.getDay()]})`;
}

// ------------------------------------------------------------------ 색: 왼쪽 지도 = 그날 매출 크기(청록 한 색 농도), 오른쪽 지도 = 행정동 변화율(감소 빨강 ↔ 0 회색 ↔ 증가 파랑)
// 두 지도의 색은 뜻이 달라 겹치지 않게 한다 (증가에 청록을 쓰지 않음). 빨강·파랑 쌍은 색각이상에서도 갈린다
const NEUTRAL = [237, 243, 237];                           // 매출 0 쪽 끝
const BASE_COLOR = [92, 150, 139];                         // 매출 많은 쪽 끝 (청록)
const MIDPOINT = [240, 239, 236];                          // 변화 없음 (회색)
const DOWN_COLOR = [227, 73, 72];                          // 감소 끝 (빨강)
const UP_COLOR = [42, 120, 214];                           // 증가 끝 (파랑)
const rgb = (color) => `rgb(${color.map(Math.round).join(",")})`;
const blend = (from, to, amount) => from.map((v, i) => v + (to[i] - v) * amount);
function mixColor(target, amount) { return rgb(blend(NEUTRAL, target, amount)); }
function amountFill(value, max) {   // 금액의 크기 → 청록 농도 (제곱근 눈금: 0 = 연한 바탕, max = 80% 농도)
  if (value == null || !Number.isFinite(value)) return "#e3e7e3";
  return mixColor(BASE_COLOR, Math.sqrt(Math.max(0, value) / (max || 1)) * 0.8);
}
function changeFill(rate, scale, strength = 0.85) {   // 변화율(%) → 감소 빨강 ↔ 0 회색 ↔ 증가 파랑 (선형, ±scale%에서 strength 농도)
  if (rate == null || !Number.isFinite(rate)) return "#e3e7e3";
  const t = Math.max(-1, Math.min(1, rate / scale));
  return rgb(blend(MIDPOINT, t < 0 ? DOWN_COLOR : UP_COLOR, Math.abs(t) * strength));
}
function colorKey(title, stops, labels) {   // 색 범례 막대: stops = 왼쪽 → 오른쪽 색, labels = [왼쪽, 가운데, 오른쪽] 글
  return `<span>${title}</span><span class="keyscale"><span class="keybar" style="background:linear-gradient(90deg,${stops.join(",")})"></span>` +
    `<span class="keylabels">${labels.map((text) => `<span>${text}</span>`).join("")}</span></span>`;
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
const compositionOf = (id) => (isDong(id) ? DONGS : MARKETS).market_comp[id] || {};
const unitName = (id) => featureById[id]?.properties.name || id;
function dominantIndustry(marketId) {   // 상권 전체에서 점포가 가장 많은 업종 묶음 (상권 추정 제외 업종은 빼고)
  const entries = Object.entries(MARKETS.market_comp[marketId] || {}).filter(([g, c]) => c.n > 0 && g !== OTHER);
  entries.sort((a, b) => b[1].n - a[1].n || a[0].localeCompare(b[0]));
  return entries.length ? entries[0][0] : null;
}
const piecesOf = (dongId) => DONGS.pieces[dongId] || [];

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
function weatherLog(region, group, temp, rain) {   // 기온 곡선 + 강수 곡선 (기준 기온·0mm 대비 log 비율). 곡선이 없으면 null
  const temps = CURVES.temp.lr[region]?.[group];
  const rains = CURVES.rain.lr[region]?.[group];
  if (!temps || !rains) return null;
  return interpolate(CURVES.temp_grid, temps, temp) + interpolate(CURVES.rain_grid, rains, rain);
}
const modelGroups = (region) => GROUP_IDS.filter((g) => CURVES.temp.lr[region]?.[g] != null);   // 팀 모형 효과가 있는 업종 묶음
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
function weatherFlags(region, temp, rain, month) {   // 바꾼 날씨가 2025년 자료 밖이면 알림
  const flags = [];
  if (temp > CURVES.obs_max[region]) flags.push(`기온 곡선은 2025년 ${region} 관측 최고 ${temperature(CURVES.obs_max[region])}에서 멈춥니다. 그 위의 기온은 모두 같은 값입니다.`);
  if (temp < CURVES.obs_min[region]) flags.push(`기온 곡선은 2025년 ${region} 관측 최저 ${temperature(CURVES.obs_min[region])}에서 멈춥니다.`);
  if (rain > CURVES.rain_obs_max[region]) flags.push(`강수 곡선은 2025년 ${region} 관측 최대 일강수량 ${rainText(CURVES.rain_obs_max[region])}에서 멈춥니다. 그보다 많은 비는 모두 같은 값입니다.`);
  const m = monthWeather(region, month);
  if (temp < m.tmin - 1e-9 || temp > m.tmax + 1e-9) {
    flags.push(`2025년 ${month}월 ${region}의 일최고기온은 ${temperature(m.tmin)}~${temperature(m.tmax)}였습니다. 이 기온은 그 달에 관측되지 않았고, 모형은 달마다 다른 기온 반응을 두지 않아 7~12월 전체에서 맞춘 곡선 하나를 그대로 씁니다.`);
  }
  if (rain > m.rainMax + 1e-9 && rain <= CURVES.rain_obs_max[region]) flags.push(`2025년 ${month}월 ${region}의 가장 많은 일강수량(${rainText(m.rainMax)})보다 많은 비입니다.`);
  return flags;
}

// ------------------------------------------------------------------ 그날 매출과 날씨를 바꾼 매출
function actualWeather() { const w = D.weather[state.region]; return { temp: w.tmax[state.day], rain: w.rain_mm[state.day] }; }
function scenarioWeather() { const a = actualWeather(); return { temp: state.temp ?? a.temp, rain: state.rain ?? a.rain }; }
function dayRatios() {   // 업종 묶음마다 {sales: 그날 지역 매출(만 원), ratio: exp(곡선(바꾼 날씨) − 곡선(그날 실제 날씨))}
  const region = state.region;
  const actual = actualWeather();
  const scenario = scenarioWeather();
  const out = {};
  for (const g of modelGroups(region)) {
    const now = weatherLog(region, g, scenario.temp, scenario.rain);
    const was = weatherLog(region, g, actual.temp, actual.rain);
    out[g] = { sales: D.region_daily[region][g][state.day], ratio: Math.exp(now - was) };
  }
  return out;
}
function dayValue(shares, ratios) {   // 단위의 그날 매출과 변화 (만 원): Σ 지역 묶음 매출 × 단위 몫, 변화 = × (비율 − 1). 모형 적용 묶음만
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
function industryValues(unitId, ratios) {   // 업종 묶음별 {base, change} (만 원): 모형 적용 묶음만
  const shares = sharesOf(unitId);
  const out = {};
  for (const [g, r] of Object.entries(ratios)) {
    const share = shares[g] || 0;
    if (!(share > 0)) continue;
    out[g] = { base: r.sales * share, change: r.sales * share * (r.ratio - 1) };
  }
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
const FIT_W = 590;                                         // 지도를 맞추는 가운데 칸 (그림판 620 × 440 안, 여백 15)
const FIT_H = 410;
function makeProjection(points, isometric) {   // 경위도 → 화면 좌표. points(맞출 범위의 경위도 점들)가 가운데 FIT_W × FIT_H 안에 들게 맞춤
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
  const scale = Math.min(FIT_W / Math.max(width, 1e-9), FIT_H / Math.max(height, 1e-9));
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
function pickable(node, label, onPick) {   // onPick(누른 사건, 키보드로 고르면 null)
  node.setAttribute("tabindex", 0);
  node.setAttribute("role", "button");
  node.setAttribute("aria-label", label);
  node.onclick = (e) => onPick(e);
  node.onkeydown = (e) => { if (e.key === "Enter") onPick(null); };
}
const textWidth = (text, size) => [...text].reduce((total, ch) => total + (ch.charCodeAt(0) > 0x1100 ? 1 : 0.6) * size, 0);   // 글자 폭 어림 (한글 = 글자 크기, 그 밖 = 0.6배)
const LABEL_GAP = 2;                                       // 글자 상자 사이 최소 여백 (화면 좌표)
const freeBox = (box, taken) => !taken.some((t) => box[0] < t[2] + LABEL_GAP && box[2] > t[0] - LABEL_GAP && box[1] < t[3] + LABEL_GAP && box[3] > t[1] - LABEL_GAP);
const boxInside = (box) => box[0] >= 0 && box[1] >= 0 && box[2] <= MAP_W && box[3] <= MAP_H;   // 글자 상자가 지도 안에 다 들어감
function drawMarketNames(layer, items, screen, taken, always) {   // 상권 이름 [글, 경위도]: 화면 밖은 뺌. always가 아니면 지도 끝에 걸리거나 다른 글자와 겹치는 이름도 뺌
  for (const [text, point] of items) {
    const q = screen(point);
    const half = textWidth(text, 10) / 2 + 2;
    const box = [q[0] - half, q[1] - 10, q[0] + half, q[1] + 3];
    if (!inside(q) || (!always && !(boxInside(box) && freeBox(box, taken)))) continue;
    taken.push(box);
    const node = svgEl("text", { x: q[0].toFixed(1), y: q[1].toFixed(1), class: "marketname", "text-anchor": "middle" });
    node.textContent = text;
    layer.append(node);
  }
}
function drawStationMarks(layer, region, screen, taken) {   // 역 네모: 화면 안의 역은 행정동 밖이어도 모두 그리고, 네모 자리는 뒤에 놓는 글자가 피함. 돌려줌: [화면 좌표, 역 이름, 네모 상자]
  const shown = [];
  for (const station of D.stations[region] || []) {
    const q = screen([station.lon, station.lat]);
    if (!inside(q)) continue;
    const name = station.name + "역";
    layer.append(svgTitle(svgEl("rect", { x: (q[0] - 4).toFixed(1), y: (q[1] - 4).toFixed(1), width: 8, height: 8, rx: 2, class: "station" }), name));
    const mark = [q[0] - 4, q[1] - 4, q[0] + 4, q[1] + 4];
    taken.push(mark);
    shown.push([q, name, mark]);
  }
  return shown;
}
function drawStationNames(layer, shown, taken) {   // 역 이름: 지도 안에 다 들고 다른 글자·네모와 겹치지 않을 때만 (제 네모는 빼고 봄)
  for (const [q, name, mark] of shown) {
    const box = [q[0] + 5, q[1] - 13, q[0] + 7 + textWidth(name, 8), q[1] - 2];
    if (!boxInside(box) || !freeBox(box, taken.filter((t) => t !== mark))) continue;
    taken.push(box);
    const text = svgEl("text", { x: (q[0] + 6).toFixed(1), y: (q[1] - 5).toFixed(1), class: "stationname" });
    text.textContent = name;
    layer.append(text);
  }
}

// ------------------------------------------------------------------ 지도 확대: 휠(커서 기준)·끌기·단추. 두 지도가 같은 배율과 위치를 쓴다 (settings.md web.map.zoom)
// 경계는 transform으로 키우고(선 굵기는 non-scaling-stroke로 그대로), 이름표·역은 확대한 자리에 같은 글자 크기로 다시 그린다
const zoom = { k: 1, x: 0, y: 0, key: null };   // 화면 좌표 = 투영 좌표 × k + (x, y). key(지역|행정동)가 바뀌면 처음 배율로
const mapLayers = {};                             // svg id → { project, worlds: [[g, 앞에 붙는 transform]], markets(지역 전체 지도의 상권 층), overlay, drawOverlay(층, 화면 좌표 함수) }
function drawOverlays() {
  const transform = `translate(${zoom.x.toFixed(2)},${zoom.y.toFixed(2)}) scale(${zoom.k.toFixed(4)})`;
  const screen = (project) => (point) => { const q = project(point); return [q[0] * zoom.k + zoom.x, q[1] * zoom.k + zoom.y]; };
  for (const [id, layer] of Object.entries(mapLayers)) {
    for (const [g, before] of layer.worlds) g.setAttribute("transform", before + transform);
    if (layer.markets) layer.markets.style.display = zoom.k >= ZOOM.markets ? "" : "none";
    layer.overlay.replaceChildren();
    layer.drawOverlay(layer.overlay, screen(layer.project));
    $(id).classList.toggle("zoomed", zoom.k > 1);
  }
  $("zoomOut").disabled = zoom.k <= 1;
  $("zoomReset").disabled = zoom.k <= 1;
  $("zoomIn").disabled = zoom.k >= ZOOM.max;
  $("zoomLevel").textContent = `${formatNumber(zoom.k, 1)}배`;
}
let zoomFrame = null;
function scheduleZoom() { if (!zoomFrame) zoomFrame = requestAnimationFrame(() => { zoomFrame = null; drawOverlays(); }); }
function panBy(dx, dy) {   // 지도 밖 빈 곳이 보이지 않게 이동 범위를 막음
  zoom.x = Math.min(0, Math.max(MAP_W * (1 - zoom.k), zoom.x + dx));
  zoom.y = Math.min(0, Math.max(MAP_H * (1 - zoom.k), zoom.y + dy));
  scheduleZoom();
}
function zoomAt(point, factor) {   // point(화면 좌표) 자리를 그대로 둔 채 배율을 factor배 (1~ZOOM.max)
  const k = Math.min(ZOOM.max, Math.max(1, zoom.k * factor));
  zoom.x = point[0] - (point[0] - zoom.x) * (k / zoom.k);
  zoom.y = point[1] - (point[1] - zoom.y) * (k / zoom.k);
  zoom.k = k;
  panBy(0, 0);
}
function initZoom() {
  for (const id of ["mapBase", "mapScenario"]) {
    const svg = $(id);
    const toSvg = (e) => { const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse()); return [p.x, p.y]; };
    svg.addEventListener("wheel", (e) => {
      const factor = Math.exp(-e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? MAP_H : 1) * 0.002);
      if (factor < 1 && zoom.k <= 1) return;   // 가장 작은 배율에서 축소 쪽 휠은 페이지 스크롤로 넘김
      e.preventDefault();
      zoomAt(toSvg(e), factor);
    }, { passive: false });
    let drag = null;
    let dragged = false;
    svg.addEventListener("pointerdown", (e) => { if (e.button === 0 && zoom.k > 1) drag = { id: e.pointerId, start: [e.clientX, e.clientY], last: toSvg(e), moving: false }; });
    svg.addEventListener("pointermove", (e) => {
      if (!drag || drag.id !== e.pointerId) return;
      if (!drag.moving && Math.hypot(e.clientX - drag.start[0], e.clientY - drag.start[1]) < 4) return;
      if (!drag.moving) { drag.moving = true; svg.setPointerCapture(e.pointerId); svg.classList.add("dragging"); }
      const now = toSvg(e);
      panBy(now[0] - drag.last[0], now[1] - drag.last[1]);
      drag.last = now;
    });
    const end = () => {
      if (drag?.moving) { dragged = true; setTimeout(() => (dragged = false), 0); }
      drag = null;
      svg.classList.remove("dragging");
    };
    svg.addEventListener("pointerup", end);
    svg.addEventListener("pointercancel", end);
    svg.addEventListener("click", (e) => { if (dragged) { e.stopPropagation(); e.preventDefault(); } }, true);   // 끌어서 옮긴 뒤의 누름은 행정동·상권 고르기로 치지 않음
  }
  $("zoomIn").onclick = () => zoomAt([MAP_W / 2, MAP_H / 2], ZOOM.step);
  $("zoomOut").onclick = () => zoomAt([MAP_W / 2, MAP_H / 2], 1 / ZOOM.step);
  $("zoomReset").onclick = () => { Object.assign(zoom, { k: 1, x: 0, y: 0 }); scheduleZoom(); };
}

// ------------------------------------------------------------------ 지역 전체 지도 (등각 투영, 판 두께). 확대하면 상권 경계·상권 이름·역이 나타난다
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
const marketHome = {};   // 상권 → 그 상권 조각이 가장 넓은 행정동 (지역 전체 지도에서 상권을 키보드로 고를 때 여는 행정동)
for (const [dongId, pieces] of Object.entries(DONGS.pieces)) for (const p of pieces) {
  if (!marketHome[p.market_id] || p.area_m2 > marketHome[p.market_id].area) marketHome[p.market_id] = { dong: dongId, area: p.area_m2 };
}
function drawOverview(svgId, view) {
  // view: region, fill(행정동 id), labelLines(id) → [이름, 값], tooltip(id), onPick(행정동 id), onPickMarket(상권 id, 행정동 id)
  // 상권은 테두리만 그린다(진회색, 채움 없음): 바탕 색이 행정동 값이라 상권 위를 덮으면 그 동의 색이 달라 보인다. 모양은 그림용 테두리(markets.outlines, 점포 원 사이 틈을 메운 것)
  // 상권을 누르면 누른 자리의 행정동을 연다 (키보드로 고르면 marketHome)
  const svg = $(svgId);
  svg.replaceChildren();
  const project = overviewProjection(view.region);
  const dongs = featuresOf(DONGS, view.region);
  const markets = featuresOf(MARKETS, view.region);
  const slab = svgEl("g");
  for (const f of dongs) slab.append(svgEl("path", { d: pathOf(f.geometry, project), class: "slab", "fill-rule": "evenodd" }));
  const world = svgEl("g");
  for (const f of dongs) {
    const id = f.properties.market_id;
    const path = svgEl("path", { d: pathOf(f.geometry, project), fill: view.fill(id), class: "surface", "fill-rule": "evenodd", "data-dong": id });
    pickable(path, unitName(id), () => view.onPick(id));
    world.append(svgTitle(path, view.tooltip(id)));
  }
  const marketLayer = svgEl("g");
  for (const f of markets) {
    const id = f.properties.market_id;
    const home = marketHome[id]?.dong;
    const industry = dominantIndustry(id);
    const path = svgEl("path", { d: pathOf(MARKETS.outlines[id] || f.geometry, project), class: "market overview", "fill-rule": "evenodd" });
    if (home) {
      pickable(path, `${f.properties.label} · 대표 업종 ${shortName(industry)}`, (e) => {
        const under = e && document.elementsFromPoint(e.clientX, e.clientY).find((node) => node.getAttribute?.("data-dong"));
        view.onPickMarket(id, under ? under.getAttribute("data-dong") : home);
      });
    }
    marketLayer.append(svgTitle(path, `${f.properties.label} · 원래 상권 전체 대표 업종: ${shortName(industry)} · 누르면 누른 자리의 행정동 확대`));
  }
  world.append(marketLayer);
  const overlay = svgEl("g");
  svg.append(slab, world, overlay);
  mapLayers[svgId] = { project, worlds: [[slab, "translate(0,6) "], [world, ""]], markets: marketLayer, overlay, drawOverlay: (layer, screen) => {
    // 자리 잡는 순서: 행정동 이름표 → 역 네모 → 상권 이름 → 역 이름(station_names 배율부터). 그리는 순서는 행정동 이름표가 맨 위
    const under = svgEl("g");
    const top = svgEl("g");
    layer.append(under, top);
    const taken = drawDongLabels(top, dongs, screen, view);
    if (zoom.k < ZOOM.markets) return;
    const shown = drawStationMarks(under, view.region, screen, taken);
    drawMarketNames(under, markets.map((f) => [f.properties.label, [f.properties.lon, f.properties.lat]]), screen, taken, false);
    if (zoom.k >= ZOOM.station_names) drawStationNames(under, shown, taken);
  } };
}
const DONG_LABEL = { w: 64, h: 27 };                       // 행정동 이름표 상자 (화면 좌표): 이름 줄 + 금액 줄
function drawDongLabels(layer, dongs, screen, view) {   // 행정동 이름표: 서로 겹치지 않게 밀어 내고 지시선으로 잇는다. 돌려줌: 이름표 상자들 (다른 글자가 피할 자리)
  const labels = dongs.map((f) => {
    const q = screen([f.properties.lon, f.properties.lat]);
    return { id: f.properties.market_id, anchor: q, x: q[0], y: q[1] };
  }).filter((l) => inside(l.anchor));
  for (let step = 0; step < 130; step++) {
    for (let i = 0; i < labels.length; i++) for (let j = i + 1; j < labels.length; j++) {
      const a = labels[i];
      const b = labels[j];
      const dx = a.x - b.x;
      const dy = a.y - b.y;
      if (Math.abs(dx) < DONG_LABEL.w + 5 && Math.abs(dy) < DONG_LABEL.h + 4) {
        const sign = dy === 0 ? 1 : Math.sign(dy);
        a.y += sign; b.y -= sign;
        a.x += dx >= 0 ? 0.35 : -0.35; b.x -= dx >= 0 ? 0.35 : -0.35;
      }
    }
    for (const l of labels) {
      l.x = Math.max(DONG_LABEL.w / 2 + 7, Math.min(MAP_W - DONG_LABEL.w / 2 - 7, l.x));
      l.y = Math.max(DONG_LABEL.h / 2 + 7, Math.min(MAP_H - DONG_LABEL.h / 2 - 7, l.y));
      l.x += (l.anchor[0] - l.x) * 0.003;
      l.y += (l.anchor[1] - l.y) * 0.003;
    }
  }
  for (const l of labels) {
    layer.append(svgEl("line", { x1: l.anchor[0].toFixed(1), y1: l.anchor[1].toFixed(1), x2: l.x.toFixed(1), y2: l.y.toFixed(1), class: "leader" }));
    const group = svgEl("g", { transform: `translate(${l.x.toFixed(1)},${l.y.toFixed(1)})`, class: "dong-label" });
    group.append(svgEl("rect", { x: -DONG_LABEL.w / 2, y: -13, width: DONG_LABEL.w, height: DONG_LABEL.h, rx: 5 }));
    const lines = view.labelLines(l.id);
    [[lines[0], -3, "name"], [lines[1], 9, "value"]].forEach(([text, y, cls]) => {
      const node = svgEl("text", { x: 0, y, "text-anchor": "middle", class: cls });
      node.textContent = text;
      group.append(node);
    });
    pickable(group, unitName(l.id) + " 상세", () => view.onPick(l.id));
    layer.append(group);
  }
  return labels.map((l) => [l.x - DONG_LABEL.w / 2, l.y - 13, l.x + DONG_LABEL.w / 2, l.y - 13 + DONG_LABEL.h]);
}

// ------------------------------------------------------------------ 행정동 확대 지도 (북쪽 위 고정): 상권 조각, 점포, 인접 행정동·상권, 역
const detailCache = {};
function detailProjection(dongId) {   // 행정동 확대 범위 = 행정동 + 그 안 상권 조각의 원래 상권 전체, 여백 frame_pad (북쪽 위라 상자 모서리 네 점)
  if (!detailCache[dongId]) {
    const features = [featureById[dongId], ...piecesOf(dongId).map((p) => featureById[p.market_id]).filter(Boolean)];
    const b = padBounds(boundsOf(features));
    detailCache[dongId] = makeProjection([[b[0], b[1]], [b[0], b[3]], [b[2], b[1]], [b[2], b[3]]], false);
  }
  return detailCache[dongId];
}
function drawDetail(svgId, view) {
  // view: region, dongId, tint(행정동 바탕색), selectedMarket, industry(강조 업종), onPickMarket(id)
  // 상권 조각 = 원래 상권 경계를 행정동 경계로 잘라 그린 것(clipPath). 색 = 원래 상권 전체의 대표 업종. 회색 = 인접 행정동·상권. 역은 자르지 않는다
  const svg = $(svgId);
  svg.replaceChildren();
  const project = detailProjection(view.dongId);
  const dong = featureById[view.dongId];
  const dongPath = pathOf(dong.geometry, project);
  const defs = svgEl("defs");
  const clip = svgEl("clipPath", { id: svgId + "-clip" });
  clip.append(svgEl("path", { d: dongPath, "fill-rule": "evenodd", "clip-rule": "evenodd" }));
  defs.append(clip);
  const world = svgEl("g");
  const neighbors = featuresOf(DONGS, view.region).filter((f) => f.properties.market_id !== view.dongId);
  for (const f of neighbors) world.append(svgEl("path", { d: pathOf(f.geometry, project), class: "context-dong", "fill-rule": "evenodd" }));
  for (const f of featuresOf(MARKETS, view.region)) {
    world.append(svgTitle(svgEl("path", { d: pathOf(f.geometry, project), class: "context-market", "fill-rule": "evenodd" }),
      `${f.properties.label} (원래 상권 전체) · 선택 동 밖은 회색`));
  }
  world.append(svgEl("path", { d: dongPath, fill: view.tint, class: "surface quiet", "fill-rule": "evenodd" }));
  const group = svgEl("g", { "clip-path": `url(#${svgId}-clip)` });
  const stores = D.stores[view.region];
  const dongIndex = dongIndexById[view.dongId];
  let dots = "";   // 점포 = 길이 0인 선의 둥근 끝 (확대해도 점 크기 그대로)
  for (let i = 0; i < stores.dong.length; i++) {
    if (stores.dong[i] !== dongIndex) continue;
    const q = project([stores.lon[i] / 1e5, stores.lat[i] / 1e5]);
    dots += `M${q[0].toFixed(1)} ${q[1].toFixed(1)}h0`;
  }
  group.append(svgEl("path", { d: dots, class: "marker" }));
  const pieces = piecesOf(view.dongId);
  for (const piece of pieces) {
    const market = featureById[piece.market_id];
    if (!market) continue;
    const industry = dominantIndustry(piece.market_id);
    const selected = view.selectedMarket === piece.market_id;
    const path = svgEl("path", { d: pathOf(market.geometry, project), class: "market" + (selected ? " selected" : ""), "fill-rule": "evenodd" });
    path.style.fill = industryColor(industry);
    path.style.stroke = industryColor(industry);
    path.style.fillOpacity = selected ? ".65" : ".38";
    if (view.industry && view.industry !== industry) path.style.opacity = ".15";
    pickable(path, `${piece.label} · 대표 업종 ${shortName(industry)}`, () => view.onPickMarket(piece.market_id));
    group.append(svgTitle(path, `${piece.label} · 원래 상권 전체 대표 업종: ${shortName(industry)} · 누르면 상권 표`));
  }
  world.append(group);
  world.append(svgEl("path", { d: dongPath, class: "selected-boundary", "fill-rule": "evenodd" }));
  const overlay = svgEl("g");
  const axis = svgEl("g", { class: "north-axis" });
  axis.append(svgEl("path", { d: "M24 46L24 22M20 28L24 22L28 28", fill: "none", stroke: "#617469", "stroke-width": 1.2 }));
  const north = svgEl("text", { x: 24, y: 16, "text-anchor": "middle" });
  north.textContent = "북";
  axis.append(north);
  svg.append(defs, world, overlay, axis);
  mapLayers[svgId] = { project, worlds: [[world, ""]], markets: null, overlay, drawOverlay: (layer, screen) => {
    // 자리 잡는 순서: 상권 조각 이름(늘 그림, 맨 위) → 역 네모 → 역 이름 → 인접 행정동 이름 (앞 글자와 겹치면 뺌)
    const under = svgEl("g");
    const top = svgEl("g");
    layer.append(under, top);
    const taken = [];
    drawMarketNames(top, pieces.filter((p) => featureById[p.market_id]).map((p) => [p.label, [p.lon, p.lat]]), screen, taken, true);
    drawStationNames(under, drawStationMarks(under, view.region, screen, taken), taken);
    for (const f of neighbors) {
      const q = screen([f.properties.lon, f.properties.lat]);
      const half = textWidth(f.properties.name, 10) / 2;
      const box = [q[0] - half, q[1] - 10, q[0] + half, q[1] + 3];
      if (!boxInside(box) || !freeBox(box, taken)) continue;
      taken.push(box);
      const name = svgEl("text", { x: q[0].toFixed(1), y: q[1].toFixed(1), class: "context-name", "text-anchor": "middle" });
      name.textContent = f.properties.name;
      under.append(name);
    }
  } };
}

// ------------------------------------------------------------------ 업종 상세 카드: 구성 막대, 점포·매출 비중, 업종별 그날·바꾼 날씨 매출, 상권 목록
function countsOf(unitId) { return Object.fromEntries(Object.entries(compositionOf(unitId)).map(([g, c]) => [g, c.n || 0])); }   // 업종 묶음별 점포 수
function detailRows(counts, values) {   // values: {묶음: {base, change}} 만 원/일. 값이 없는 묶음은 모형 미적용
  const countTotal = sum(Object.values(counts));
  const salesTotal = sum(Object.values(values).map((v) => v.base || 0));
  return GROUP_IDS.map((id) => {
    const v = values[id];
    const base = v ? v.base : null;
    const change = v ? v.change : null;
    return { id, name: shortName(id), color: industryColor(id), count: counts[id] || 0, storeRatio: countTotal ? (counts[id] || 0) / countTotal : 0,
      salesRatio: base == null || !salesTotal ? null : base / salesTotal, base, change, changed: base == null || change == null ? null : base + change,
      rate: base > 0 && change != null ? (change / base) * 100 : null };
  });
}
function swatch(color) { return `<span class="industry-swatch" style="background:${color}" aria-hidden="true"></span>`; }
function renderDetail(view) {
  // view: empty(빈 화면 글, 있으면 그것만), title, subtitle, badge, scope({current, marketEnabled}), rows, ratio, industry, ratioNotes{store, sales},
  //   pieces(상권 조각 목록), selectedMarket, marketInfo, note, on{scope, ratio, industry, market}
  const el = $("detail");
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
  const scope = `<div class="detail-scope"><button data-scope="dong" class="${view.scope.current === "dong" ? "on" : ""}">행정동 전체</button>
      <button data-scope="market" class="${view.scope.current === "market" ? "on" : ""}" ${view.scope.marketEnabled ? "" : "disabled"}>선택 상권 전체</button></div>`;
  const pieces = `<div class="market-tip">표의 색은 구성 막대와 지도 상권의 대표 업종 색입니다. 업종을 누르면 그 업종이 대표인 상권이 강조됩니다.</div>
      <div class="marketinfo">${view.marketInfo}</div><div class="market-list-caption">색 = 원래 상권 전체의 점포 수 기준 대표 업종</div>
      <div class="marketlist">${view.pieces.map((p) => { const industry = dominantIndustry(p.market_id);
        return `<button data-market="${p.market_id}" class="${view.selectedMarket === p.market_id ? "on" : ""}">${swatch(industryColor(industry))}${p.label} · ${shortName(industry)}</button>`; }).join("")}</div>`;
  el.innerHTML = `<div class="detailhead"><div><h2>${view.title}</h2><p>${view.subtitle}</p></div><span class="quiet">${view.badge}</span></div>${scope}
    <div class="composition"><div class="bars">${bars}</div></div>
    <div class="detailtools"><div class="ratios"><button data-ratio="store" class="${view.ratio === "store" ? "on" : ""}">점포 비중</button>
      <button data-ratio="sales" class="${view.ratio === "sales" ? "on" : ""}">매출 비중</button></div><span class="quiet">${view.ratioNotes[view.ratio]}</span></div>
    <div class="scroll"><table><thead><tr><th>업종 · 색</th><th>${view.ratio === "store" ? "점포 비중" : "매출 비중"}</th><th>그날 매출</th><th>바꾼 날씨 매출</th><th>증감액 (증감률)</th></tr></thead>
      <tbody>${rowHtml}</tbody></table></div>${pieces}<div class="detailnote">${view.note}</div>`;
  el.querySelectorAll("[data-scope]").forEach((b) => (b.onclick = () => view.on.scope(b.dataset.scope)));
  el.querySelectorAll("[data-ratio]").forEach((b) => (b.onclick = () => view.on.ratio(b.dataset.ratio)));
  el.querySelectorAll("[data-industry]").forEach((b) => (b.onclick = () => view.on.industry(b.dataset.industry)));
  el.querySelectorAll("[data-market]").forEach((b) => (b.onclick = () => view.on.market(b.dataset.market)));
}

// ------------------------------------------------------------------ 조작부: 날짜 막대와 재생, 기온·일강수량 슬라이더
const rangeTicks = (values, format) => values.map((v) => `<span>${format(v)}</span>`).join("");
function initControls() {
  $("dvSlider").max = N_DAYS - 1;
  $("dvSlider").oninput = () => { stop(); state.day = +$("dvSlider").value; update(); setHash(); };
  const monthStarts = [...new Set(DAYS.map((d) => +d.slice(5, 7)))].map((m) => [m, DAYS.findIndex((d) => +d.slice(5, 7) === m)]);
  $("dvDateTicks").innerHTML = monthStarts.map(([m, i]) => `<span style="position:absolute;left:${(i / (N_DAYS - 1)) * 100}%">${m}월</span>`).join("");
  const temp = $("dvTemp");
  temp.min = CURVES.temp_grid[0];
  temp.max = CURVES.temp_grid[CURVES.temp_grid.length - 1];
  temp.step = CURVES.temp_slider_step;
  const rain = $("dvRain");
  rain.min = CURVES.rain_grid[0];
  rain.max = CURVES.rain_grid[CURVES.rain_grid.length - 1];
  rain.step = CURVES.rain_slider_step;
  $("dvTempTicks").innerHTML = rangeTicks([+temp.min, +temp.max], temperature);
  $("dvRainTicks").innerHTML = rangeTicks([0, 50, 100, 150, 200], (v) => `${v}mm`);
  temp.oninput = () => { state.temp = +temp.value; schedule(); };
  rain.oninput = () => { state.rain = +rain.value; schedule(); };
  $("dvReset").onclick = () => { state.temp = null; state.rain = null; update(); };
  $("back").onclick = () => { Object.assign(state, { dong: null, piece: null, scope: "dong", industry: null }); update(); setHash(); };
  renderPlayRow();
}
function renderPlayRow() {
  const speeds = Object.entries(PLAY.play_speeds || {});
  $("dvPlayRow").innerHTML = `<button data-play="all">${state.timer ? "멈춤" : "재생"}</button>` + PLAY.play_spans.map((n) => `<button data-play="${n}">${n}일 재생</button>`).join("") +
    speeds.map(([name, ms]) => `<button data-ms="${ms}" class="${ms === state.playMs ? "on" : ""}" title="하루를 ${ms / 1000}초에 넘김">${name}</button>`).join("");
  $("dvPlayRow").querySelectorAll("[data-play]").forEach((b) => (b.onclick = () => (b.dataset.play === "all" ? (state.timer ? stop() : play(null)) : play(+b.dataset.play))));
  $("dvPlayRow").querySelectorAll("[data-ms]").forEach((b) => (b.onclick = () => {
    state.playMs = +b.dataset.ms;
    if (state.timer) play(state.playLeft);   // 재생 중이면 남은 날 수를 그대로 두고 새 속도로 다시 건다
    renderPlayRow();
  }));
}
function play(span) {
  stop();
  state.playLeft = span;
  state.timer = setInterval(() => {
    if (state.playLeft != null) {
      if (state.playLeft <= 0 || state.day >= N_DAYS - 1) { stop(); return; }
      state.playLeft -= 1;
      state.day += 1;
    } else state.day = (state.day + 1) % N_DAYS;
    update();
    setHash();
  }, state.playMs);
  renderPlayRow();
}
function stop() {
  if (state.timer) clearInterval(state.timer);
  state.timer = null;
  state.playLeft = null;
  renderPlayRow();
}
let pending = null;
function schedule() {   // 슬라이더를 끄는 동안 글자는 바로, 지도는 60ms 뒤에 다시 그림
  const scenario = scenarioWeather();
  $("dvTempValue").textContent = temperature(scenario.temp);
  $("dvRainValue").textContent = rainText(scenario.rain);
  clearTimeout(pending);
  pending = setTimeout(update, 60);
}

// ------------------------------------------------------------------ 화면 그리기
function update() {
  const region = state.region;
  const day = state.day;
  const month = +DAYS[day].slice(5, 7);
  const w = D.weather[region];
  const actual = actualWeather();
  const scenario = scenarioWeather();
  const ratios = dayRatios();
  const dongs = featuresOf(DONGS, region);
  const rows = Object.fromEntries(dongs.map((f) => [f.properties.market_id, dayValue(sharesOf(f.properties.market_id), ratios)]));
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
  $("dvFlags").innerHTML = weatherFlags(region, scenario.temp, scenario.rain, month).map((f) => `<div class="flag">${f}</div>`).join("");
  // 머리 줄
  const marketMode = state.dong && state.scope === "market" && state.piece;
  const shownId = state.dong ? (marketMode ? state.piece : state.dong) : null;
  const shown = shownId ? (isDong(shownId) ? rows[shownId] : dayValue(sharesOf(shownId), ratios)) : total;
  const name = shownId ? unitName(shownId) : `${region} 전체`;
  $("back").hidden = !state.dong;
  $("back").textContent = `← ${region} 전체`;
  $("location").textContent = state.dong ? `${unitName(state.dong)} · 밀집 중심 상권` : `${region} 전체`;
  $("period").textContent = `${dateLabel(day)}${w.is_offday[day] ? " · 쉬는 날" : ""}`;
  $("delta").className = tone(shown.change);
  $("delta").innerHTML = `${money(shown.change, true)}<span>${percent(shown.rate, 2)}</span>`;
  $("leftName").textContent = name;
  $("rightName").textContent = name;
  $("leftTotal").textContent = money(shown.base);
  $("rightTotal").textContent = money(shown.base + shown.change);
  $("baseWeather").innerHTML = `${temperature(actual.temp)}<br>${rainText(actual.rain)}`;
  $("newWeather").innerHTML = `${temperature(scenario.temp)}<br>${rainText(scenario.rain)}`;
  // 지도: 왼쪽 = 그날 매출 크기(청록 농도, 끝 = 가장 많은 행정동), 오른쪽 = 행정동 변화율(눈금 끝 ±scale% = max(change_color_min_pct, 가장 큰 변화율 크기))
  const max = Math.max(...Object.values(rows).map((r) => r.base), 1e-9);
  const scale = Math.max(MAP_SETTINGS.change_color_min_pct, ...Object.values(rows).map((r) => Math.abs(r.rate ?? 0)));
  $("keyBase").hidden = !!state.dong;
  $("keyScenario").hidden = !!state.dong;
  document.querySelector("main").classList.toggle("view-detail", !!state.dong);
  const zoomKey = region + "|" + (state.dong || "");
  if (zoom.key !== zoomKey) Object.assign(zoom, { k: 1, x: 0, y: 0, key: zoomKey });
  if (state.dong) {
    const r = rows[state.dong];
    const common = { region, dongId: state.dong, selectedMarket: state.piece, industry: state.industry,
      onPickMarket: (id) => { Object.assign(state, { piece: id, scope: "market", industry: null }); update(); setHash(); } };
    drawDetail("mapBase", { ...common, tint: mixColor(BASE_COLOR, 0.12) });
    drawDetail("mapScenario", { ...common, tint: changeFill(r.rate, scale, 0.3) });
    $("legend").textContent = "상권 색 = 대표 업종(표) · 회색 = 인접 · 주황 점 = 점포 · 보라 = 역 · 북쪽 고정";
    $("scopeBase").textContent = "같은 축·같은 범위 고정 · 선택 동 밖은 회색";
    $("scopeScenario").textContent = "상권 전체 경계 유지 · 업종 표 색과 같음";
  } else {
    const pick = (id) => { Object.assign(state, { dong: id, piece: null, scope: "dong", industry: null }); update(); setHash(); };
    const pickMarket = (id, dong) => {   // 상권을 누르면 그 행정동을 열고, 그 행정동 안에 그 상권 조각이 있으면 상권까지 고름
      const piece = piecesOf(dong).some((p) => p.market_id === id) ? id : null;
      Object.assign(state, { dong, piece, scope: piece ? "market" : "dong", industry: null });
      update();
      setHash();
    };
    drawOverview("mapBase", { region, fill: (id) => amountFill(rows[id].base, max), labelLines: (id) => [unitName(id), money(rows[id].base)],
      tooltip: (id) => `${unitName(id)} · ${money(rows[id].base)}`, onPick: pick, onPickMarket: pickMarket });
    drawOverview("mapScenario", { region, fill: (id) => changeFill(rows[id].rate, scale), labelLines: (id) => [unitName(id), money(rows[id].base + rows[id].change)],
      tooltip: (id) => `${unitName(id)} · ${money(rows[id].base + rows[id].change)} (${money(rows[id].change, true)}, ${percent(rows[id].rate, 2)})`, onPick: pick, onPickMarket: pickMarket });
    $("legend").innerHTML = `행정동을 누르면 상권 확대<br>${formatNumber(ZOOM.markets, 1)}배 넘게 키우면 상권·역 표시`;
    $("scopeBase").textContent = "분석 업종 13개 · 색 = 그날 추정 매출(진할수록 많음) · 원 가정";
    $("scopeScenario").textContent = "색 = 행정동별 변화율 (감소 빨강 · 변화 없음 회색 · 증가 파랑) · 이름표 = 바꾼 날씨의 매출";
    $("keyBase").innerHTML = colorKey("그날 매출", [0, 0.25, 0.5, 0.75, 1].map((f) => amountFill(f * max, max)), ["0", money(max / 2), money(max)]);
    $("keyScenario").innerHTML = colorKey("변화율", [-1, -0.5, 0, 0.5, 1].map((f) => changeFill(f * scale, scale)), [percent(-scale, 1), "0%", percent(scale, 1)]);
  }
  drawOverlays();
  renderDetailCard(ratios, rows);
  $("foot").innerHTML = `${MODEL_KR}의 날씨 곡선으로 계산한 조건부 시나리오이며 인과적인 피해액이 아닙니다. 그날 실제 매출 = 지역 업종 묶음의 그날 실제 매출(신한카드 결제) × 행정동·상권 몫(추정 배분),
    날씨를 바꾸면 = 그날 실제 매출 × exp(곡선(바꾼 날씨) − 곡선(그날 실제 날씨)). 분석 업종 13개(웹 업종 묶음 15개)만 더합니다.
    곡선은 2025년 관측 범위(${D.regions.map((r) => `${r} 일최고기온 ${temperature(CURVES.obs_min[r])}~${temperature(CURVES.obs_max[r])}, 일강수량 ${rainText(CURVES.rain_obs_max[r])}까지`).join(" / ")}) 밖에서 끝값에 멈춥니다.
    ${D.meta.amount_unit_note}. 계산 방법은 09 노트북에 있습니다.`;
}
function renderDetailCard(ratios, rows) {
  if (!state.dong) {
    renderDetail({ empty: "행정동을 선택하면<br>밀집 중심 상권과 업종별 비율·추정 매출을 볼 수 있습니다." });
    return;
  }
  const marketMode = state.scope === "market" && state.piece;
  const unitId = marketMode ? state.piece : state.dong;
  const pieces = piecesOf(state.dong);
  const selectedPiece = pieces.find((p) => p.market_id === state.piece);
  const counts = countsOf(unitId);
  const v = isDong(unitId) ? rows[unitId] : dayValue(sharesOf(unitId), ratios);
  const piece = selectedPiece ? dayValue(selectedPiece.share, ratios) : null;
  const whole = selectedPiece ? dayValue(sharesOf(selectedPiece.market_id), ratios) : null;
  renderDetail({
    title: `${marketMode ? featureById[unitId].properties.label + " 전체" : unitName(unitId)} · 업종별 비율과 추정 매출`,
    subtitle: `점포 ${formatNumber(sum(Object.values(counts)), 0)}개 · ` + (marketMode ? "행정동 밖까지 이어지는 원래 상권 전체 기준" : `밀집 중심 상권 ${pieces.length}개와 겹침`) +
      ` · 그날 ${money(v.base)} → ${money(v.base + v.change)} (${percent(v.rate, 2)})`,
    badge: marketMode ? "원래 상권 전체" : "행정동 전체",
    scope: { current: marketMode ? "market" : "dong", marketEnabled: !!state.piece },
    rows: detailRows(counts, industryValues(unitId, ratios)), ratio: state.ratio, industry: state.industry,
    ratioNotes: { store: marketMode ? "원래 상권 전체 분류 점포 수 기준" : "행정동 전체 분류 점포 수 기준", sales: "모형 적용 업종의 그날 추정 매출 기준" },
    pieces, selectedMarket: state.piece,
    marketInfo: selectedPiece ? `선택: ${selectedPiece.label} · 이 행정동 안 부분 ${money(piece.base)} → ${money(piece.base + piece.change)}` +
      ` (상권 전체 ${money(whole.base)}의 ${whole.base > 0 ? formatNumber((piece.base / whole.base) * 100, 1) : "–"}%)` : `${unitName(state.dong)} 안 밀집 중심 상권 ${pieces.length}개 · 회색은 인접 행정동·상권`,
    note: marketMode ? "표는 행정동 경계 밖까지 포함한 원래 상권 전체의 점포·추정 매출입니다. 이 행정동 안 부분의 매출은 위 줄에 따로 적었습니다(행정동 몫 × 행정동 안 조각 몫). 모형 미적용 업종은 비워 둡니다."
      : "표는 선택한 행정동 전체의 점포·추정 매출입니다. 지도 상권을 누르면 그 원래 상권 전체의 업종을 따로 볼 수 있습니다. 상권 전체 대표 업종을 행정동 안 부분의 업종이라고 단정하지 않습니다.",
    on: {
      scope: (s) => { state.scope = s; update(); },
      ratio: (r) => { state.ratio = r; renderDetailCard(ratios, rows); },
      industry: (id) => { state.industry = state.industry === id ? null : id; update(); },
      market: (id) => { Object.assign(state, { piece: id, scope: "market", industry: null }); update(); setHash(); },
    },
  });
}

// ------------------------------------------------------------------ 지역 전환, model_id 표시, 더미 배너, 주소 상태
function updateBanner() {
  const dummy = D.meta.fields.filter((f) => f.model_id === "dummy");
  $("dummyBanner").classList.toggle("on", dummy.length > 0);
  $("dummyBanner").textContent = "더미 데이터 — 실제 결과 아님";
  $("dummyBanner").title = "더미로 채운 필드: " + dummy.map((f) => f.label).join(", ");
  $("modelId").textContent = `model_id: ${[...new Set(D.meta.fields.map((f) => f.model_id))].join(" · ")}`;
  $("modelId").title = D.meta.fields.map((f) => `${f.label}: ${f.model_id}`).join("\n");
}
function setHash() {   // 주소 끝: #2025-08-02 또는 #2025-08-02:행정동 id
  history.replaceState(null, "", location.pathname + location.search + "#" + DAYS[state.day] + (state.dong ? ":" + state.dong : ""));
}
function setRegion(region) {
  if (state.region !== region) Object.assign(state, { region, dong: null, piece: null, scope: "dong", industry: null });
  $("regionSwitch").querySelectorAll("button").forEach((b) => b.classList.toggle("on", b.dataset.r === region));
  update();
  setHash();
}
$("regionSwitch").innerHTML = D.regions.map((r) => `<button data-r="${r}">${r}</button>`).join("");
$("regionSwitch").querySelectorAll("button").forEach((b) => (b.onclick = () => setRegion(b.dataset.r)));
// 주소에서 날짜와 행정동을 읽음 (예전 주소 #t4:2025-08-02:행정동도 읽음)
const hashParts = decodeURIComponent(location.hash.slice(1)).split(":").filter((part) => !/^t\d$/.test(part));
if (DAYS.includes(hashParts[0])) state.day = DAYS.indexOf(hashParts[0]);
if (hashParts[1] && featureById[hashParts[1]] && isDong(hashParts[1])) {
  state.region = hashParts[1].split("_")[0];
  state.dong = hashParts[1];
}
initControls();
initZoom();
updateBanner();
setRegion(state.region);
