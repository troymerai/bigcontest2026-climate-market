"use strict";
// 상권 기상영향 대시보드 웹페이지: 탭 두 개.
//   날짜로 보기: 2025-07-01~12-31 가운데 한 날을 골라, 그날 실제 매출(왼쪽)과 날씨를 바꾼 매출(오른쪽)을 견준다.
//   월 임대료 부담률: 한국부동산원 임대료와 연결한 상권마다 점포 한 곳의 한 달 임대료 ÷ 한 달 매출이 그 달 이상기상(또는 가정한 비·더위)으로 얼마나 바뀌는지 본다.
// 데이터는 09 노트북(웹페이지 데이터 만들기)이 만든 data/data.js(window.WEB_DATA)뿐이다. 지도는 행정동·상권 경계를 SVG로 그린다(배경지도 없음).
// 브라우저에서 모형을 다시 맞추지 않는다. 브라우저 계산은 아래뿐이다.
//   1) 날씨 비율: 업종 묶음마다 exp(곡선(바꾼 기온, 바꾼 일강수량) − 곡선(그날 실제 기온, 그날 실제 일강수량)).
//      곡선 = 기온 곡선 + 강수 곡선(팀 모형 업종별 HGAM에 날씨 값 하나만 바꿔 넣은 log 비율, data.js curves). 격자 사이는 선형 보간, 2025년 관측 범위 밖은 끝값
//   2) 단위(행정동·상권·상권 조각)의 그날 매출 = Σ 지역 업종 묶음의 그날 실제 매출 × 단위의 몫, 바꾼 날씨의 매출 = 그날 매출 × 날씨 비율
//   3) 월 임대료 부담률: 아래 "월 임대료 부담률" 구역의 식 (같은 날씨 곡선과 그 달 날마다의 매출을 더함, 임대료는 data.js rent)
// 금액은 만 원 단위로 다룬다
window.addEventListener("error", (e) => {   // 스크립트 오류를 화면에 알린다 (data.js 없음 등)
  const box = document.getElementById("errbox");
  if (box) { box.classList.add("on"); box.textContent = "페이지를 여는 중 문제가 생겼습니다: " + (e.message || e) + " (data/data.js와 vendor/ 폴더를 확인하세요)"; }
});
const D = window.WEB_DATA;
const DAYS = D.days;
const N_DAYS = DAYS.length;
const GROUP_IDS = D.groups.map((g) => g.id);
const N_INDUSTRIES = new Set(GROUP_IDS.map((id) => id.split("-")[0])).size;   // 분석 업종(KSIC 소분류) 수. 종합 소매업은 묶음 셋이 한 업종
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
  sorts: { detail: "share", industry: "weight", market: "label" },          // 표 정렬 단추: 상세 업종 표, 임대료 탭의 업종 표·상권 표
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

// ------------------------------------------------------------------ 색: 왼쪽 지도 = 그날 매출 크기(파랑 한 색 농도), 오른쪽 지도 = 행정동 변화율(감소 빨강 ↔ 0 회색 ↔ 증가 초록)
// 두 지도의 색은 뜻이 달라 겹치지 않게 한다 (매출 크기에 빨강·초록을 쓰지 않음). 빨강은 주황빛, 초록은 청록빛으로 두고 밝기를 달리해 적록 색각이상에서도 덜 겹치게 한다
// 왼쪽 지도의 가장 진한 파랑에서도 상권 테두리가 보이게, 지역 전체 지도의 상권 테두리에는 흰 테를 두른다 (style.css .market.overview)
const NEUTRAL = [238, 242, 247];                           // 매출 0 쪽 끝
const BASE_COLOR = [52, 106, 170];                         // 매출 많은 쪽 끝 (파랑)
const MIDPOINT = [240, 239, 236];                          // 변화 없음 (회색)
const DOWN_COLOR = [222, 84, 56];                          // 감소 끝 (주황빛 빨강)
const UP_COLOR = [22, 138, 98];                            // 증가 끝 (청록빛 초록)
const rgb = (color) => `rgb(${color.map(Math.round).join(",")})`;
const blend = (from, to, amount) => from.map((v, i) => v + (to[i] - v) * amount);
function mixColor(target, amount) { return rgb(blend(NEUTRAL, target, amount)); }
function amountFill(value, max) {   // 금액의 크기 → 파랑 농도 (제곱근 눈금: 0 = 연한 바탕, max = 80% 농도)
  if (value == null || !Number.isFinite(value)) return "#e3e7e3";
  return mixColor(BASE_COLOR, Math.sqrt(Math.max(0, value) / (max || 1)) * 0.8);
}
function changeFill(rate, scale, strength = 0.85) {   // 변화율(%) → 감소 빨강 ↔ 0 회색 ↔ 증가 초록 (선형, ±scale%에서 strength 농도)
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
function dominantIndustry(marketId) {   // 상권 전체에서 점포가 가장 많은 업종 묶음 (분석 업종 안에서)
  const entries = Object.entries(MARKETS.market_comp[marketId] || {}).filter(([, c]) => c.n > 0);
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
function drawMarketNames(layer, items, screen, taken, always) {   // 상권 이름 [글, 경위도, 더할 class(없어도 됨)]: 화면 밖은 뺌. always가 아니면 지도 끝에 걸리거나 다른 글자와 겹치는 이름도 뺌
  for (const [text, point, extraClass] of items) {
    const q = screen(point);
    const half = textWidth(text, 10) / 2 + 2;
    const box = [q[0] - half, q[1] - 10, q[0] + half, q[1] + 3];
    if (!inside(q) || (!always && !(boxInside(box) && freeBox(box, taken)))) continue;
    taken.push(box);
    const node = svgEl("text", { x: q[0].toFixed(1), y: q[1].toFixed(1), class: extraClass ? "marketname " + extraClass : "marketname", "text-anchor": "middle" });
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
let flight = null;   // 행정동으로 들어가거나 나오는 움직임 중이면 {frame} (그동안 이름표를 그리지 않고 휠·끌기·단추·누름을 받지 않음)
const mapLayers = {};                             // svg id → { project, worlds: [[g, 앞에 붙는 transform]], markets(지역 전체 지도의 상권 층), overlay, drawOverlay(층, 화면 좌표 함수) }
function drawOverlays() {
  const transform = `translate(${zoom.x.toFixed(2)},${zoom.y.toFixed(2)}) scale(${zoom.k.toFixed(4)})`;
  const screen = (project) => (point) => { const q = project(point); return [q[0] * zoom.k + zoom.x, q[1] * zoom.k + zoom.y]; };
  for (const [id, layer] of Object.entries(mapLayers)) {
    for (const [g, before] of layer.worlds) g.setAttribute("transform", before + transform);
    if (layer.markets) layer.markets.style.display = zoom.k >= ZOOM.markets ? "" : "none";
    layer.overlay.replaceChildren();
    if (!flight) layer.drawOverlay(layer.overlay, screen(layer.project));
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
  if (flight) return;
  const k =Math.min(ZOOM.max, Math.max(1, zoom.k * factor));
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
      if (flight) { e.preventDefault(); return; }
      const factor = Math.exp(-e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? MAP_H : 1) * 0.002);
      if (factor < 1 && zoom.k <= 1) return;   // 가장 작은 배율에서 축소 쪽 휠은 페이지 스크롤로 넘김
      e.preventDefault();
      zoomAt(toSvg(e), factor);
    }, { passive: false });
    let drag = null;
    let dragged = false;
    svg.addEventListener("pointerdown", (e) => { if (e.button === 0 && zoom.k > 1 && !flight) drag = { id: e.pointerId, start: [e.clientX, e.clientY], last: toSvg(e), moving: false }; });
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
  $("zoomReset").onclick = () => { if (!flight) { Object.assign(zoom, { k: 1, x: 0, y: 0 }); scheduleZoom(); } };
}

// ------------------------------------------------------------------ 행정동으로 들어가고 나오는 움직임
// 지역 전체 지도(등각 투영)와 행정동 확대 지도(북쪽 위)는 투영이 달라 한 장을 키워 이어 갈 수 없다. 그래서 지역 전체 지도를 그 행정동이 그림판을 채울 때까지
// 키우고(끝 무렵 흐리게), 확대 지도로 바꿔 흐린 데서 또렷하게 한다. 돌아올 때는 거꾸로 그 행정동을 채운 배율에서 1배로 줄인다. 두 지도가 같이 움직인다.
// 주소로 연 화면·월 임대료 부담률 탭·지역 전환은 움직이지 않고, 운영체제의 "동작 줄이기"가 켜져 있으면 바로 바꾼다
const FLY_MS = 450;          // 키우거나 줄이는 시간 (밀리초)
const FLY_DIM = 0.4;         // 바꾸는 순간의 지도 진하기 (1 = 그대로)
const FLY_DIM_SHARE = 0.3;   // 움직임 가운데 흐려지는(나올 때는 또렷해지는) 몫 (끝 또는 처음)
const reduceMotion = () => !!window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const mapStages = () => [$("mapBase"), $("mapScenario")];
function dongFrame(region, dongId) {   // 지역 전체 지도에서 그 행정동이 지도를 맞추는 칸(FIT_W × FIT_H)을 채우는 배율과 위치 {k, x, y}
  const project = overviewProjection(region);
  let [minX, minY, maxX, maxY] = [Infinity, Infinity, -Infinity, -Infinity];
  for (const polygon of polygonsOf(featureById[dongId].geometry)) for (const ring of polygon) for (const point of ring) {
    const [x, y] = project(point);
    [minX, minY, maxX, maxY] = [Math.min(minX, x), Math.min(minY, y), Math.max(maxX, x), Math.max(maxY, y)];
  }
  const k = Math.min(FIT_W / Math.max(maxX - minX, 1e-9), FIT_H / Math.max(maxY - minY, 1e-9));
  return { k, x: MAP_W / 2 - ((minX + maxX) / 2) * k, y: MAP_H / 2 - ((minY + maxY) / 2) * k };
}
function animateZoom(from, to, onFrame, done) {   // 배율은 곱셈으로, 그림판 가운데에 오는 지도 자리는 직선으로 옮김 (천천히 출발해 천천히 멈춤)
  const start = performance.now();
  const centerOf = (z) => [(MAP_W / 2 - z.x) / z.k, (MAP_H / 2 - z.y) / z.k];
  const [fromCenter, toCenter] = [centerOf(from), centerOf(to)];
  const step = (now) => {
    const t = Math.min(1, (now - start) / FLY_MS);
    const eased = t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2;
    const k = from.k * (to.k / from.k) ** eased;
    const center = [fromCenter[0] + (toCenter[0] - fromCenter[0]) * eased, fromCenter[1] + (toCenter[1] - fromCenter[1]) * eased];
    Object.assign(zoom, { k, x: MAP_W / 2 - center[0] * k, y: MAP_H / 2 - center[1] * k });
    onFrame(t);
    drawOverlays();
    if (t < 1) flight.frame = requestAnimationFrame(step);
    else { flight = null; done(); }
  };
  flight = { frame: requestAnimationFrame(step) };
}
function arrive() {   // 새로 그린 지도를 흐린 데서 또렷하게 (style.css .stage.arriving)
  for (const stage of mapStages()) {
    stage.style.opacity = "";
    stage.classList.remove("arriving");
    void stage.getBoundingClientRect();   // 같은 class를 다시 붙여도 처음부터 움직이도록
    stage.classList.add("arriving");
  }
}
function flyIn(dongId, open) {   // 지역 전체 지도를 그 행정동까지 키운 뒤 open()으로 확대 지도를 그림. 움직이는 중이면 누름을 받지 않음
  if (flight) return;
  if (reduceMotion()) { open(); return; }
  const region = state.region;
  animateZoom({ k: zoom.k, x: zoom.x, y: zoom.y }, dongFrame(region, dongId),
    (t) => { for (const stage of mapStages()) stage.style.opacity = t > 1 - FLY_DIM_SHARE ? String(1 - ((t - (1 - FLY_DIM_SHARE)) / FLY_DIM_SHARE) * (1 - FLY_DIM)) : ""; },
    () => {
      if (state.region !== region || state.dong) { for (const stage of mapStages()) stage.style.opacity = ""; drawOverlays(); return; }   // 움직이는 사이 지역이나 화면이 바뀜
      open();
      arrive();
    });
}
function flyOut(dongId) {   // 확대 지도에서 돌아온 직후: 지역 전체 지도를 그 행정동을 채운 배율에서 1배로 줄임
  if (flight || reduceMotion() || !dongId || !featureById[dongId]) return;
  const from = dongFrame(state.region, dongId);
  Object.assign(zoom, from);
  animateZoom(from, { k: 1, x: 0, y: 0 },
    (t) => { for (const stage of mapStages()) stage.style.opacity = t < FLY_DIM_SHARE ? String(FLY_DIM + (t / FLY_DIM_SHARE) * (1 - FLY_DIM)) : ""; },
    () => drawOverlays());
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
  // 상권 조각 = 원래 상권 경계를 행정동 경계로 잘라 그린 것(clipPath). 회색 = 인접 행정동·상권. 역은 자르지 않는다
  //   고르기 전: 중립색 + 진한 테두리. 업종을 누르면 그 업종이 대표인 상권만 업종 색, 나머지는 회색
  //   상권을 고르면: 그 상권을 남색으로 띄움(흰 겹선 + 그림자), 행정동 밖까지 이어지는 원래 상권 전체는 점선, 나머지 상권과 상권 밖 점포는 회색
  const svg = $(svgId);
  svg.replaceChildren();
  const project = detailProjection(view.dongId);
  const dong = featureById[view.dongId];
  const dongPath = pathOf(dong.geometry, project);
  const defs = svgEl("defs");
  const clip = svgEl("clipPath", { id: svgId + "-clip" });
  clip.append(svgEl("path", { d: dongPath, "fill-rule": "evenodd", "clip-rule": "evenodd" }));
  defs.append(clip);
  const pieces = piecesOf(view.dongId);
  const chosen = pieces.some((p) => p.market_id === view.selectedMarket) && featureById[view.selectedMarket] ? view.selectedMarket : null;
  const chosenPath = chosen ? pathOf(featureById[chosen].geometry, project) : "";
  if (chosen) {
    const marketClip = svgEl("clipPath", { id: svgId + "-market-clip" });
    marketClip.append(svgEl("path", { d: chosenPath, "fill-rule": "evenodd", "clip-rule": "evenodd" }));
    defs.append(marketClip);
  }
  const world = svgEl("g");
  const neighbors = featuresOf(DONGS, view.region).filter((f) => f.properties.market_id !== view.dongId);
  for (const f of neighbors) world.append(svgEl("path", { d: pathOf(f.geometry, project), class: "context-dong", "fill-rule": "evenodd" }));
  for (const f of featuresOf(MARKETS, view.region)) {
    world.append(svgTitle(svgEl("path", { d: pathOf(f.geometry, project), class: "context-market", "fill-rule": "evenodd" }),
      `${f.properties.label} (원래 상권 전체) · 선택 동 밖은 회색`));
  }
  if (chosen) world.append(svgEl("path", { d: chosenPath, class: "market-whole", "fill-rule": "evenodd" }));   // 원래 상권 전체 (행정동 안은 아래 바탕이 덮음)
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
  group.append(svgEl("path", { d: dots, class: chosen ? "marker muted" : "marker" }));
  if (chosen) {   // 고른 상권 안 점포만 주황 (같은 점을 고른 상권 모양으로 한 번 더 잘라 그림. 남색 조각 아래라 비쳐 보임)
    const chosenDots = svgEl("g", { "clip-path": `url(#${svgId}-market-clip)` });
    chosenDots.append(svgEl("path", { d: dots, class: "marker" }));
    group.append(chosenDots);
  }
  let chosenPiece = null;
  for (const piece of pieces) {
    const market = featureById[piece.market_id];
    if (!market) continue;
    const industry = dominantIndustry(piece.market_id);
    const selected = piece.market_id === chosen;
    const industryOn = !selected && view.industry && view.industry === industry;
    const faded = !selected && !industryOn && (chosen || view.industry);
    const path = svgEl("path", { d: selected ? chosenPath : pathOf(market.geometry, project), "fill-rule": "evenodd",
      class: "piece" + (selected ? " selected" : industryOn ? " industry-on" : faded ? " faded" : "") });
    if (industryOn) {
      path.style.fill = industryColor(industry);
      path.style.stroke = industryColor(industry);
    }
    pickable(path, `${piece.label} · 대표 업종 ${shortName(industry)}`, () => view.onPickMarket(piece.market_id));
    svgTitle(path, `${piece.label} · 원래 상권 전체 대표 업종: ${shortName(industry)} · 누르면 상권 표`);
    if (selected) chosenPiece = path;
    else group.append(path);
  }
  if (chosenPiece) group.append(svgEl("path", { d: chosenPath, class: "piece-halo", "fill-rule": "evenodd" }), chosenPiece);   // 고른 상권은 맨 위에: 흰 겹선 → 남색 조각(그림자)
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
    drawMarketNames(top, pieces.filter((p) => featureById[p.market_id]).map((p) => [p.label, [p.lon, p.lat], chosen && p.market_id !== chosen ? "faded" : ""]), screen, taken, true);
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
function detailRows(counts, values) {   // values: {묶음: {base, change}} 만 원/일. 값이 없는 묶음은 그 단위의 몫이 없음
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

// 표 정렬 단추. options: [{key, name(단추 글), hint(정렬의 뜻), value(줄 → 숫자·글자·null), direction(1 = 작은 것·가나다부터, −1 = 큰 것부터)}]
// value가 없는 정렬은 받은 순서 그대로다. 줄은 통째로 움직이고, 값이 없는 줄은 늘 맨 아래, 같은 값끼리는 받은 순서를 지킨다
function sortChoice(options, chosenKey) { return options.find((option) => option.key === chosenKey) || options[0]; }
function sortedRows(rows, options, chosenKey) {
  const choice = sortChoice(options, chosenKey);
  if (!choice.value) return rows;
  const isMissing = (value) => value == null || (typeof value === "number" && !Number.isFinite(value));
  return [...rows].sort((a, b) => {
    const left = choice.value(a);
    const right = choice.value(b);
    if (isMissing(left) || isMissing(right)) return isMissing(left) - isMissing(right);
    if (typeof left === "string") return choice.direction * left.localeCompare(right, "ko", { numeric: true });
    return choice.direction * (left - right);
  });
}
function sortButtonsHtml(table, options, chosenKey) {   // "정렬 [단추…] 뜻" 한 줄. 단추는 data-sort-table = table, data-sort = key
  const choice = sortChoice(options, chosenKey);
  const buttons = options.map((option) =>
    `<button data-sort-table="${table}" data-sort="${option.key}" class="${option.key === choice.key ? "on" : ""}">${option.name}</button>`).join("");
  return `<div class="sorttools"><span class="sortlabel">정렬</span><div class="ratios" role="group" aria-label="정렬">${buttons}</div>` +
    `<span class="quiet">${choice.hint}</span></div>`;
}

function renderDetail(view) {
  // view: empty(빈 화면 글, 있으면 그것만), title, subtitle, scope({current, marketEnabled}), rows, ratio, industry, ratioNotes{store, sales},
  //   marketInfo(고른 상권 줄, 없으면 빈 글), note(표 아래 글, 없으면 빈 글), sort(정렬 단추 key), on{scope, ratio, industry, sort}
  const el = $("detail");
  if (view.empty) { el.innerHTML = `<div class="empty">${view.empty}</div>`; return; }
  const key = view.ratio === "store" ? "storeRatio" : "salesRatio";
  const ratioName = view.ratio === "store" ? "점포 비중" : "매출 비중";
  const bars = view.rows.filter((r) => r[key] > 0).map((r) =>
    `<span data-industry="${r.id}" style="width:${r[key] * 100}%;background:${r.color}" title="${r.name} ${formatNumber(r[key] * 100, 2)}%"></span>`).join("");
  const sortOptions = [
    { key: "share", name: "비중순", hint: `${ratioName}이 큰 업종부터` },
    { key: "base", name: "그날 매출순", hint: "그날 매출이 큰 업종부터", value: (r) => r.base, direction: -1 },
    { key: "changed", name: "바꾼 날씨 매출순", hint: "바꾼 날씨의 매출이 큰 업종부터", value: (r) => r.changed, direction: -1 },
    { key: "change", name: "증감액순", hint: "매출이 많이 줄어든 업종부터", value: (r) => r.change, direction: 1 },
  ];
  const byShare = [...view.rows].sort((a, b) => (b[key] || 0) - (a[key] || 0) || b.count - a.count);
  const sorted = sortedRows(byShare, sortOptions, view.sort);
  const rowHtml = sorted.filter((r) => r.count > 0 || r.base != null).map((r) => `<tr class="${view.industry === r.id ? "industry-focused" : ""}">
      <td><button class="industry-link" data-industry="${r.id}" title="지도에서 이 대표 업종의 상권 강조">${swatch(r.color)}${r.name}</button>
        <small>${formatNumber(r.count, 0)}개</small></td>
      <td>${r[key] == null ? "–" : formatNumber(r[key] * 100, 2) + "%"}</td><td>${money(r.base)}</td><td>${money(r.changed)}</td>
      <td class="${tone(r.change)}">${r.change == null ? "–" : `${money(r.change, true)} (${percent(r.rate, 2)})`}</td></tr>`).join("");
  const scope = `<div class="detail-scope"><button data-scope="dong" class="${view.scope.current === "dong" ? "on" : ""}">행정동 전체</button>
      <button data-scope="market" class="${view.scope.current === "market" ? "on" : ""}" ${view.scope.marketEnabled ? "" : "disabled"}>선택 상권 전체</button></div>`;
  const marketInfo = view.marketInfo ? `<div class="marketinfo">${view.marketInfo}</div>` : "";
  el.innerHTML = `<div class="detailhead"><div><h2>${view.title}</h2><p>${view.subtitle}</p></div></div>${scope}
    <div class="composition"><div class="bars">${bars}</div></div>
    <div class="detailtools"><div class="ratios"><button data-ratio="store" class="${view.ratio === "store" ? "on" : ""}">점포 비중</button>
      <button data-ratio="sales" class="${view.ratio === "sales" ? "on" : ""}">매출 비중</button></div><span class="quiet">${view.ratioNotes[view.ratio]}</span></div>
    ${sortButtonsHtml("detail", sortOptions, view.sort)}
    <div class="scroll"><table><thead><tr><th>업종</th><th>${ratioName}</th><th>그날 매출</th><th>바꾼 날씨 매출</th><th>증감액 (증감률)</th></tr></thead>
      <tbody>${rowHtml}</tbody></table></div>${marketInfo}${view.note ? `<div class="detailnote">${view.note}</div>` : ""}`;
  el.querySelectorAll("[data-scope]").forEach((b) => (b.onclick = () => view.on.scope(b.dataset.scope)));
  el.querySelectorAll("[data-ratio]").forEach((b) => (b.onclick = () => view.on.ratio(b.dataset.ratio)));
  el.querySelectorAll("[data-sort-table]").forEach((b) => (b.onclick = () => view.on.sort(b.dataset.sort)));
  el.querySelectorAll("[data-industry]").forEach((b) => (b.onclick = () => view.on.industry(b.dataset.industry)));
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
  // 직접 입력: 엔터를 누르거나 칸을 벗어나면 그 값으로 옮긴다. 날짜는 기간 밖이면 가까운 끝 날, 기온·일강수량은 슬라이더 범위 밖이면 끝값
  const dateInput = $("dvDateInput");
  dateInput.min = DAYS[0];
  dateInput.max = DAYS[N_DAYS - 1];
  dateInput.onchange = () => {
    const value = dateInput.value;
    if (!value) { showValueInputs(); return; }
    const index = DAYS.indexOf(value);
    stop();
    state.day = index >= 0 ? index : value < DAYS[0] ? 0 : N_DAYS - 1;
    update();
    setHash();
  };
  for (const [inputId, slider, key] of [["dvTempInput", temp, "temp"], ["dvRainInput", rain, "rain"]]) {
    const box = $(inputId);
    box.min = slider.min;
    box.max = slider.max;
    box.step = slider.step;
    box.onchange = () => {
      const value = parseFloat(box.value);
      if (!Number.isFinite(value)) { showValueInputs(); return; }
      state[key] = Math.min(+slider.max, Math.max(+slider.min, value));
      update();
    };
  }
  $("dvReset").onclick = () => { state.temp = null; state.rain = null; update(); };
  $("back").onclick = () => {
    if (flight) return;
    const leaving = state.dong;
    Object.assign(state, { dong: null, piece: null, scope: "dong", industry: null });
    update();
    setHash();
    flyOut(leaving);
  };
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
function showValueInputs() {   // 날짜·일최고기온·일강수량 입력 칸에 지금 값을 씀 (입력 중인 칸은 건드리지 않음)
  const scenario = scenarioWeather();
  const put = (id, value) => { if (document.activeElement !== $(id)) $(id).value = value; };
  put("dvDateInput", DAYS[state.day]);
  put("dvTempInput", Number(scenario.temp.toFixed(1)));
  put("dvRainInput", Number(scenario.rain.toFixed(1)));
  $("dvWeekday").textContent = `(${WEEK[new Date(DAYS[state.day] + "T00:00:00").getDay()]})`;
}
let pending = null;
function schedule() {   // 슬라이더를 끄는 동안 글자는 바로, 지도는 60ms 뒤에 다시 그림
  showValueInputs();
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
  const kinds = [w.heat[day] ? "폭염일" : "", w.rain[day] ? "강수일" : "", w.rain_strong[day] ? "강한 비" : ""].filter(Boolean).join("·") || "이상기상 없음";
  $("dvActual").innerHTML = `그날 실제: 일최고기온 ${temperature(actual.temp)} · 일강수량 ${rainText(actual.rain)} · 1시간 최대 ${formatNumber(w.rain1h[day], 1)}mm<br>${kinds}${w.is_offday[day] ? " · 쉬는 날" : ""}`;
  $("dvTemp").value = scenario.temp;
  $("dvRain").value = scenario.rain;
  showValueInputs();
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
  // 지도: 왼쪽 = 그날 매출 크기(파랑 농도, 끝 = 가장 많은 행정동), 오른쪽 = 행정동 변화율(눈금 끝 ±scale% = max(change_color_min_pct, 가장 큰 변화율 크기))
  const max = Math.max(...Object.values(rows).map((r) => r.base), 1e-9);
  const scale = Math.max(MAP_SETTINGS.change_color_min_pct, ...Object.values(rows).map((r) => Math.abs(r.rate ?? 0)));
  $("keyBase").hidden = !!state.dong;
  $("keyScenario").hidden = !!state.dong;
  $("scopeBase").hidden = !!state.dong;
  $("scopeScenario").hidden = !!state.dong;
  document.querySelector("main").classList.toggle("view-detail", !!state.dong);
  const zoomKey = region + "|" + (state.dong || "");
  if (zoom.key !== zoomKey) Object.assign(zoom, { k: 1, x: 0, y: 0, key: zoomKey });
  if (state.dong) {
    const r = rows[state.dong];
    const common = { region, dongId: state.dong, selectedMarket: state.piece, industry: state.industry,
      onPickMarket: (id) => { Object.assign(state, { piece: id, scope: "market", industry: null }); update(); setHash(); } };
    drawDetail("mapBase", { ...common, tint: mixColor(BASE_COLOR, 0.12) });
    drawDetail("mapScenario", { ...common, tint: changeFill(r.rate, scale, 0.3) });
    $("legend").textContent = "";
  } else {
    const pick = (id) => flyIn(id, () => { Object.assign(state, { dong: id, piece: null, scope: "dong", industry: null }); update(); setHash(); });
    const pickMarket = (id, dong) => {   // 상권을 누르면 그 행정동을 열고, 그 행정동 안에 그 상권 조각이 있으면 상권까지 고름
      const piece = piecesOf(dong).some((p) => p.market_id === id) ? id : null;
      flyIn(dong, () => {
        Object.assign(state, { dong, piece, scope: piece ? "market" : "dong", industry: null });
        update();
        setHash();
      });
    };
    drawOverview("mapBase", { region, fill: (id) => amountFill(rows[id].base, max), labelLines: (id) => [unitName(id), money(rows[id].base)],
      tooltip: (id) => `${unitName(id)} · ${money(rows[id].base)}`, onPick: pick, onPickMarket: pickMarket });
    drawOverview("mapScenario", { region, fill: (id) => changeFill(rows[id].rate, scale), labelLines: (id) => [unitName(id), money(rows[id].base + rows[id].change)],
      tooltip: (id) => `${unitName(id)} · ${money(rows[id].base + rows[id].change)} (${money(rows[id].change, true)}, ${percent(rows[id].rate, 2)})`, onPick: pick, onPickMarket: pickMarket });
    $("legend").innerHTML = `행정동을 누르면 상권 확대<br>${formatNumber(ZOOM.markets, 1)}배 넘게 키우면 상권·역 표시`;
    $("scopeBase").textContent = `분석 업종 ${N_INDUSTRIES}개 · 색 = 그날 추정 매출(진할수록 많음) · 원 가정`;
    $("scopeScenario").textContent = "색 = 행정동별 변화율 (감소 빨강 · 변화 없음 회색 · 증가 초록) · 이름표 = 바꾼 날씨의 매출";
    $("keyBase").innerHTML = colorKey("그날 매출", [0, 0.25, 0.5, 0.75, 1].map((f) => amountFill(f * max, max)), ["0", money(max / 2), money(max)]);
    $("keyScenario").innerHTML = colorKey("변화율", [-1, -0.5, 0, 0.5, 1].map((f) => changeFill(f * scale, scale)), [percent(-scale, 1), "0%", percent(scale, 1)]);
  }
  drawOverlays();
  renderDetailCard(ratios, rows);
  renderBurdenPanel();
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
    subtitle: `분석 업종 점포 ${formatNumber(sum(Object.values(counts)), 0)}개 · ` + (marketMode ? "행정동 밖까지 이어지는 원래 상권 전체 기준" : `밀집 중심 상권 ${pieces.length}개와 겹침`) +
      ` · 그날 ${money(v.base)} → ${money(v.base + v.change)} (${percent(v.rate, 2)})`,
    scope: { current: marketMode ? "market" : "dong", marketEnabled: !!state.piece },
    rows: detailRows(counts, industryValues(unitId, ratios)), ratio: state.ratio, industry: state.industry,
    ratioNotes: { store: marketMode ? "원래 상권 전체 분석 업종 점포 수 기준" : "행정동 전체 분석 업종 점포 수 기준", sales: "그날 추정 매출 기준" },
    sort: state.sorts.detail,
    marketInfo: selectedPiece ? `선택: ${selectedPiece.label} · 이 행정동 안 부분 ${money(piece.base)} → ${money(piece.base + piece.change)}` +
      ` (상권 전체 ${money(whole.base)}의 ${whole.base > 0 ? formatNumber((piece.base / whole.base) * 100, 1) : "–"}%)` : "",
    note: marketMode ? "표는 행정동 경계 밖까지 포함한 원래 상권 전체의 점포·추정 매출입니다. 이 행정동 안 부분의 매출은 위 줄에 따로 적었습니다(행정동 몫 × 행정동 안 조각 몫)." : "",
    on: {
      scope: (s) => { state.scope = s; update(); },
      ratio: (r) => { state.ratio = r; renderDetailCard(ratios, rows); },
      sort: (key) => { state.sorts.detail = key; renderDetailCard(ratios, rows); },
      industry: (id) => { state.industry = state.industry === id ? null : id; update(); },
    },
  });
  addRentLine();
}

// ------------------------------------------------------------------ 월 임대료 부담률 (두 번째 탭). 순위는 매기지 않는다
// 임대료 부담률(%) = 점포 한 곳의 한 달 임대료 ÷ 그 점포 한 달 매출 × 100. 상권 m, 달 M, 웹 업종 묶음 b:
//   한 달 임대료(원) = 평수 × 1평 면적(㎡) × 그 달 ㎡당 임대료(rent.links[].rent[달], 천원/㎡ × 1,000). 모든 점포가 같은 면적이라고 둔다
//   S_b = Σ_{날 d∈M} (지역 묶음 b의 그날 매출 × 상권 몫)                              그 달 실제 매출 (만 원)
//   실제 이상기상: S0_b = Σ_d (그날 실제 매출 × exp(곡선_b(이상기상이 없었다면의 날씨) − 곡선_b(그날 실제 날씨)))
//     이상기상이 없었다면의 날씨(08 노트북과 같음): 폭염일은 일최고기온 → 기준 기온, 강수일은 일강수량 → 0mm, 그 밖의 날은 그대로
//     r = Σ_b w_b × r_b (w_b = S0_b ÷ Σ S0, r_b = S_b ÷ S0_b − 1) = Σ S ÷ Σ S0 − 1, c = 한 달 임대료 ÷ (Σ S0 ÷ 점포 수) × 100, c_s = c ÷ (1 + r)
//     날짜별 기여 e_d = (S_d − S0_d) ÷ Σ S0 (모두 더하면 r), 부담률 기여 = −c × e_d ÷ (1 + r) (모두 더하면 c_s − c)
//   가정 시나리오: 실제 그 달에 일강수량 X mm인 날 n일, 일최고기온 T℃인 날 m일을 더한다
//     비는 강수일이 아닌 날에서 먼저 n일, 더위는 폭염일이 아닌 날에서 먼저 m일을 무작위로 고른다고 본 기댓값(넘치면 남은 수만큼 실제 강수일·폭염일). 둘은 따로 골라 같은 날 겹칠 수 있다
//     S'_{d,b} = S_{d,b} × (1 + p_d^비 × (ρ^비 − 1)) × (1 + p_d^더위 × (ρ^더위 − 1)), p_d = 그날이 뽑힐 확률, ρ = exp(바꾼 날씨의 곡선 − 그날 실제 날씨의 곡선)
//     r_s = Σ_b w_b(실제 그 달 매출 비중) × (Σ_d S' ÷ Σ_d S − 1), c = 실제 그 달 부담률, c_s = c ÷ (1 + r_s)
const RENT = D.rent;
const WON_PER_MANWON = 1e4;                                // 만 원 → 원
const WON_PER_THOUSAND = 1e3;                              // 천원 → 원
const MONTHS = [...new Set(DAYS.map((d) => +d.slice(5, 7)))];
const KIND_ORDER = ["heat", "rain", "both"];
const KIND_LABEL = { heat: "폭염일", rain: "강수일", both: "폭염일·강수일" };
const KIND_ONLY_LABEL = { heat: "폭염만 온 날", rain: "강수만 온 날", both: "둘 다 온 날" };   // 겹친 날이 있는 달에 씀
const SCENARIO_FIELDS = [["scenRain", "rain_mm"], ["scenRainDays", "rain_days"], ["scenTemp", "temp_c"], ["scenHeatDays", "heat_days"]];
const linkById = Object.fromEntries(RENT.links.map((link) => [link.market_id, link]));
const linksOf = (region) => RENT.links.filter((link) => link.region === region && MARKETS.market_comp[link.market_id] && featureById[link.market_id]);
const monthOf = (day) => +DAYS[day].slice(5, 7);
const daysOfMonth = (month) => DAYS.map((_, i) => i).filter((i) => monthOf(i) === month);
const rentPerM2 = (link, month) => link.rent[String(month)] * WON_PER_THOUSAND;   // 원/㎡
const quarterLabel = (month) => RENT.month_quarter[String(month)];
const wonText = (won) => money(won / WON_PER_MANWON);
const burdenText = (value) => `${value.toFixed(1)}%`;
function pointText(value, digits = 1) {   // %p, 반올림해 0이면 부호 없이
  const size = Math.abs(value).toFixed(digits);
  return `${Number(size) === 0 ? "" : value > 0 ? "+" : "−"}${size}%p`;
}
const deltaTone = (delta, digits = 1) => (Number(Math.abs(delta).toFixed(digits)) === 0 ? "neutral" : tone(-delta));   // 부담률이 오르면 빨강
function withTopic(text) {   // 받침에 맞춰 "은"·"는"을 붙임 (끝이 숫자면 읽는 소리로: 1 일, 2 이, …)
  const last = text.slice(-1);
  const digitHasFinal = { 0: true, 1: true, 2: false, 3: true, 4: false, 5: false, 6: true, 7: true, 8: true, 9: false };
  const code = last.charCodeAt(0) - 0xac00;
  const hasFinal = last in digitHasFinal ? digitHasFinal[last] : code >= 0 && code < 11172 ? code % 28 !== 0 : false;
  return text + (hasFinal ? "은" : "는");
}
function kindOfDay(region, day) {   // "heat"(폭염만), "rain"(강수만), "both"(둘 다), 이상기상이 아니면 null
  const w = D.weather[region];
  return w.heat[day] && w.rain[day] ? "both" : w.heat[day] ? "heat" : w.rain[day] ? "rain" : null;
}
function eventCounts(region, month) {   // 그 달 폭염일·강수일 수 (지역 날씨)
  const w = D.weather[region];
  const days = daysOfMonth(month);
  return { heat: days.filter((d) => w.heat[d]).length, rain: days.filter((d) => w.rain[d]).length };
}
const salesCache = {};
function monthSales(marketId, month) {   // 묶음마다 그 달 실제 매출 S_b와 이상기상이 없었다면의 매출 S0_b, 날마다 합 (만 원). 평수·임대료와 무관해 저장해 둠
  const key = `${state.region}|${marketId}|${month}`;
  if (salesCache[key]) return salesCache[key];
  const region = state.region;
  const composition = MARKETS.market_comp[marketId];
  const w = D.weather[region];
  const groups = modelGroups(region).filter((group) => (composition[group]?.share || 0) > 0);
  const actual = Object.fromEntries(groups.map((group) => [group, 0]));
  const noEvent = Object.fromEntries(groups.map((group) => [group, 0]));
  const perDay = {};
  for (const day of daysOfMonth(month)) {
    const quietTemp = w.heat[day] ? CURVES.base_temp[region] : w.tmax[day];
    const quietRain = w.rain[day] ? 0 : w.rain_mm[day];
    const today = { actual: 0, noEvent: 0 };
    for (const group of groups) {
      const sales = D.region_daily[region][group][day] * composition[group].share;
      const ratio = Math.exp(weatherLog(region, group, quietTemp, quietRain) - weatherLog(region, group, w.tmax[day], w.rain_mm[day]));
      actual[group] += sales;
      noEvent[group] += sales * ratio;
      today.actual += sales;
      today.noEvent += sales * ratio;
    }
    perDay[day] = today;
  }
  const stores = sum(Object.entries(composition).filter(([group]) => modelGroups(region).includes(group)).map(([, c]) => c.n || 0));
  return (salesCache[key] = { groups, actual, noEvent, stores, perDay });
}
function monthBurden(marketId, month) {   // 연결 상권의 그 달 실제 이상기상 부담률: c, r, c_s와 날짜별·종류별·업종별 값
  const link = linkById[marketId];
  const composition = MARKETS.market_comp[marketId];
  const { groups, actual, noEvent, stores, perDay } = monthSales(marketId, month);
  const totalActual = sum(groups.map((group) => actual[group]));
  const totalNoEvent = sum(groups.map((group) => noEvent[group]));
  const changeRate = totalNoEvent > 0 ? sum(groups.filter((group) => noEvent[group] > 0)
    .map((group) => (noEvent[group] / totalNoEvent) * (actual[group] / noEvent[group] - 1))) : null;   // r = Σ_b w_b × r_b
  const monthlyRent = state.pyeong * RENT.m2_per_pyeong * rentPerM2(link, month);
  const valid = totalNoEvent > 0 && stores > 0;
  const burden = valid ? (monthlyRent / ((totalNoEvent * WON_PER_MANWON) / stores)) * 100 : null;   // c
  const burdenActual = valid ? burden / (1 + changeRate) : null;                                    // c_s = c ÷ (1 + r)
  const dayRows = valid ? daysOfMonth(month).filter((day) => kindOfDay(state.region, day)).map((day) => {
    const today = perDay[day];
    const contrib = (today.actual - today.noEvent) / totalNoEvent;
    return { day, kind: kindOfDay(state.region, day), contrib, burdenContrib: (-burden * contrib) / (1 + changeRate),
      dayRate: today.noEvent > 0 ? today.actual / today.noEvent - 1 : null };
  }) : [];
  const kinds = Object.fromEntries(KIND_ORDER.map((kind) => {
    const ofKind = dayRows.filter((d) => d.kind === kind);
    return [kind, { days: ofKind.length, contrib: sum(ofKind.map((d) => d.contrib)), burdenContrib: sum(ofKind.map((d) => d.burdenContrib)) }];
  }));
  const industryRows = valid ? groups.filter((group) => noEvent[group] > 0).map((group) => {
    const groupStores = composition[group].n || 0;
    const weight = noEvent[group] / totalNoEvent;
    const groupRate = actual[group] / noEvent[group] - 1;
    const groupBurden = groupStores > 0 ? (monthlyRent / ((noEvent[group] * WON_PER_MANWON) / groupStores)) * 100 : null;
    return { group, stores: groupStores, weight, rate: groupRate, contrib: weight * groupRate, burden: groupBurden,
      burdenAfter: groupBurden == null ? null : groupBurden / (1 + groupRate) };
  }).sort((a, b) => b.weight - a.weight || a.group.localeCompare(b.group)) : [];
  return { ...link, label: featureById[marketId].properties.label, month, stores, rentPerM2: rentPerM2(link, month), monthlyRent,
    salesActual: (totalActual * WON_PER_MANWON) / stores, totalActual, totalNoEvent, burden, changeRate, burdenAfter: burdenActual,
    events: eventCounts(state.region, month), dayRows, kinds, industryRows };
}
function pickChance(days, isEvent, count) {   // 가정 시나리오에서 날마다 뽑힐 확률: 이상기상이 아닌 날에서 먼저 count일, 넘치면 남은 수만큼 이상기상인 날에서
  const plain = days.filter((d) => !isEvent(d));
  const already = days.filter((d) => isEvent(d));
  const chance = {};
  for (const d of plain) chance[d] = Math.min(count, plain.length) / plain.length;
  for (const d of already) chance[d] = count > plain.length ? (count - plain.length) / already.length : 0;
  return chance;
}
function scenarioBurden(marketId, month) {   // 연결 상권의 그 달 가정 시나리오: c(실제 그 달 부담률), r_s, c_s와 업종별 값
  const region = state.region;
  const w = D.weather[region];
  const s = state.scenario;
  const days = daysOfMonth(month);
  const rainCount = Math.min(s.rain_days, days.length);
  const heatCount = Math.min(s.heat_days, days.length);
  const rainChance = pickChance(days, (d) => w.rain[d], rainCount);
  const heatChance = pickChance(days, (d) => w.heat[d], heatCount);
  const link = linkById[marketId];
  const composition = MARKETS.market_comp[marketId];
  const { groups, actual, stores } = monthSales(marketId, month);
  const changed = Object.fromEntries(groups.map((group) => [group, 0]));
  for (const d of days) {
    for (const group of groups) {
      const sales = D.region_daily[region][group][d] * composition[group].share;
      const now = weatherLog(region, group, w.tmax[d], w.rain_mm[d]);
      const rainRatio = Math.exp(weatherLog(region, group, w.tmax[d], s.rain_mm) - now);
      const heatRatio = Math.exp(weatherLog(region, group, s.temp_c, w.rain_mm[d]) - now);
      changed[group] += sales * (1 + rainChance[d] * (rainRatio - 1)) * (1 + heatChance[d] * (heatRatio - 1));
    }
  }
  const total = sum(groups.map((group) => actual[group]));
  const live = groups.filter((group) => actual[group] > 0);
  const changeRate = total > 0 ? sum(live.map((group) => (actual[group] / total) * (changed[group] / actual[group] - 1))) : null;   // r_s
  const monthlyRent = state.pyeong * RENT.m2_per_pyeong * rentPerM2(link, month);
  const valid = total > 0 && stores > 0;
  const burden = valid ? (monthlyRent / ((total * WON_PER_MANWON) / stores)) * 100 : null;   // c = 실제 그 달 부담률
  const burdenAfter = valid ? burden / (1 + changeRate) : null;                            // c_s = c ÷ (1 + r_s)
  const industryRows = valid ? live.map((group) => {
    const groupStores = composition[group].n || 0;
    const weight = actual[group] / total;
    const groupRate = changed[group] / actual[group] - 1;
    const groupBurden = groupStores > 0 ? (monthlyRent / ((actual[group] * WON_PER_MANWON) / groupStores)) * 100 : null;
    return { group, stores: groupStores, weight, rate: groupRate, contrib: weight * groupRate, burden: groupBurden,
      burdenAfter: groupBurden == null ? null : groupBurden / (1 + groupRate) };
  }).sort((a, b) => b.weight - a.weight || a.group.localeCompare(b.group)) : [];
  return { ...link, label: featureById[marketId].properties.label, month, stores, rentPerM2: rentPerM2(link, month), monthlyRent,
    salesActual: (total * WON_PER_MANWON) / stores, totalActual: total, totalScenario: sum(live.map((group) => changed[group])),
    burden, changeRate, burdenAfter, industryRows, rainCount, heatCount };
}

// 문장
function eventPhrase(events) {   // "폭염일 15일·강수일 6일", 없으면 null
  const parts = [];
  if (events.heat) parts.push(`폭염일 ${events.heat}일`);
  if (events.rain) parts.push(`강수일 ${events.rain}일`);
  return parts.length ? parts.join("·") : null;
}
function breakdownText(row) {   // 종류가 둘 이상인 달만: ": 폭염일 17일 −2.8%, 강수일 5일 −1.9%" (겹친 날이 있으면 "폭염만 온 날 …")
  const present = KIND_ORDER.filter((kind) => row.kinds[kind].days > 0);
  if (present.length < 2) return "";
  const names = row.kinds.both.days > 0 ? KIND_ONLY_LABEL : KIND_LABEL;
  return ": " + present.map((kind) => `${names[kind]} ${row.kinds[kind].days}일 ${percent(row.kinds[kind].contrib * 100, 1)}`).join(", ");
}
function changeWords(before, after, past) {   // "5.1%에서 5.3%로 올랐다" (past = 거짓이면 "오른다")
  const from = burdenText(before);
  const to = burdenText(after);
  if (from === to) return `${from}로 거의 그대로다`;
  return `${from}에서 ${to}로 ${after > before ? (past ? "올랐다" : "오른다") : (past ? "내렸다" : "내린다")}`;
}
function burdenSentence(row) {   // 실제 이상기상. 예: "폭염일 17일·강수일 5일 때문에 임대료 부담률이 5.1%에서 5.3%로 올랐다 (그 달 매출 −4.7%: …)"
  const head = `${row.label} · 2025년 ${row.month}월 · ${state.pyeong}평:`;
  if (row.burden == null) return `${head} 그 달 매출이 없어 임대료 부담률을 낼 수 없다.`;
  const phrase = eventPhrase(row.events);
  if (!phrase) return `${head} 이 달에는 폭염일·강수일이 없어 임대료 부담률이 ${burdenText(row.burden)}로 그대로다.`;
  return `${head} ${phrase} 때문에 임대료 부담률이 ${changeWords(row.burden, row.burdenAfter, true)} (그 달 매출 ${percent(row.changeRate * 100, 1)}${breakdownText(row)}).`;
}
function scenarioPhrase(row) {   // "비 50mm인 날 3일과 35℃인 날 5일", 더한 날이 없으면 null
  const parts = [];
  if (row.rainCount > 0) parts.push(`비 ${formatNumber(state.scenario.rain_mm, 1)}mm인 날 ${row.rainCount}일`);
  if (row.heatCount > 0) parts.push(`${temperature(state.scenario.temp_c)}인 날 ${row.heatCount}일`);
  return parts.length ? parts.join("과 ") : null;
}
function scenarioSentence(row) {   // 가정 시나리오. 예: "실제 7월에 비 50mm인 날 3일과 35℃인 날 5일을 더하면 임대료 부담률이 5.3%에서 5.5%로 오른다"
  const head = `${row.label} · 2025년 ${row.month}월 · ${state.pyeong}평:`;
  if (row.burden == null) return `${head} 그 달 매출이 없어 임대료 부담률을 낼 수 없다.`;
  const phrase = scenarioPhrase(row);
  if (!phrase) return `${head} 더한 날이 없어 실제 그 달 임대료 부담률 ${burdenText(row.burden)} 그대로다.`;
  return `${head} 실제 ${row.month}월에 ${phrase}을 더하면 임대료 부담률이 ${changeWords(row.burden, row.burdenAfter, false)} (그 달 매출 ${percent(row.changeRate * 100, 1)}).`;
}

// 표
const MARKET_SORTS = [   // 연결 상권 표의 정렬 단추. 부담률은 상권 순위로 읽히지 않게 정렬에 넣지 않는다
  { key: "label", name: "이름순", hint: "상권 이름 가나다순", value: (row) => row.label, direction: 1 },
  { key: "sales", name: "점포당 매출순", hint: "점포당 그 달 매출이 큰 상권부터", value: (row) => (row.burden == null ? null : row.salesActual), direction: -1 },
  { key: "rent", name: "한 달 임대료순", hint: "한 달 임대료가 큰 상권부터", value: (row) => (row.burden == null ? null : row.monthlyRent), direction: -1 },
];
const INDUSTRY_SORTS = [   // 업종별 효과 표의 정렬 단추. 합계 줄은 늘 맨 아래
  { key: "weight", name: "비중순", hint: "매출 비중이 큰 업종부터" },
  { key: "rate", name: "매출 변화순", hint: "매출이 많이 줄어든 업종부터", value: (d) => d.rate, direction: 1 },
  { key: "burden", name: "부담률 변화순", hint: "부담률이 많이 오른 업종부터 (점포 없는 업종은 맨 아래)",
    value: (d) => (d.burden == null ? null : d.burdenAfter - d.burden), direction: -1 },
];
function marketRowHtml(row, presentKinds, scenarioMode) {   // 연결 상권 한 줄. 실제 이상기상이면 종류별 기여 열(presentKinds)을 더함
  const open = `<button class="industry-link" data-open="${row.market_id}">${row.label}</button>`;
  const cells = `<td>${open}</td><td>${row.name}</td><td>${formatNumber(row.rentPerM2, 0)}원</td><td>${formatNumber(row.stores, 0)}개</td>`;
  if (row.burden == null) return `<tr data-market="${row.market_id}" data-empty="1">${cells}<td colspan="${6 + presentKinds.length}" class="quiet">그 달 매출이 없어 계산하지 않음</td></tr>`;
  const delta = row.burdenAfter - row.burden;
  const kindCells = presentKinds.map((kind) => `<td class="${tone(row.kinds[kind].contrib)}">${percent(row.kinds[kind].contrib * 100, 1)}</td>`).join("");
  return `<tr class="${row.market_id === state.piece ? "industry-focused" : ""}" data-market="${row.market_id}" data-c="${row.burden}" data-r="${row.changeRate}" data-cs="${row.burdenAfter}">` +
    `${cells}<td>${wonText(row.salesActual)}</td><td>${wonText(row.monthlyRent)}</td><td>${burdenText(row.burden)}</td>` +
    `<td class="${tone(row.changeRate)}">${percent(row.changeRate * 100, 1)}</td>${scenarioMode ? "" : kindCells}` +
    `<td>${burdenText(row.burdenAfter)}</td><td class="${deltaTone(delta)}">${pointText(delta)}</td></tr>`;
}
function industryTableHtml(row, scenarioMode) {   // 고른 상권 × 고른 달의 업종 묶음별 매출 비중, 매출 변화, 기여, 부담률. 아래에 합계(= 상권 값)
  const title = `<h3 class="rentsub">${row.label} · ${row.month}월 업종별 효과${scenarioMode ? " (가정 시나리오)" : ""}</h3>`;
  if (!row.industryRows.length) return title + `<div class="burdensentence muted">그 달 매출이 없어 업종별 효과를 낼 수 없습니다.</div>`;
  const body = sortedRows(row.industryRows, INDUSTRY_SORTS, state.sorts.industry).map((d) => {
    const delta = d.burden == null ? null : d.burdenAfter - d.burden;
    return `<tr data-group="${d.group}" data-w="${d.weight}" data-rb="${d.rate}" data-gcontrib="${d.contrib}">` +
      `<td>${swatch(industryColor(d.group))}${shortName(d.group)}</td><td>${formatNumber(d.stores, 0)}개</td><td>${formatNumber(d.weight * 100, 1)}%</td>` +
      `<td class="${tone(d.rate)}">${percent(d.rate * 100, 1)}</td><td class="${tone(d.contrib)}">${percent(d.contrib * 100, 2)}</td>` +
      (d.burden == null ? `<td colspan="3" class="quiet">점포 없음</td>`
        : `<td>${burdenText(d.burden)}</td><td>${burdenText(d.burdenAfter)}</td><td class="${deltaTone(delta)}">${pointText(delta)}</td>`) + "</tr>";
  }).join("");
  const contribTotal = sum(row.industryRows.map((d) => d.contrib));
  const total = `<tr class="kind-total" data-group-total="1" data-gcontrib="${contribTotal}"><td>합계 (= 상권 값)</td>` +
    `<td>${formatNumber(sum(row.industryRows.map((d) => d.stores)), 0)}개</td><td>100%</td><td class="${tone(row.changeRate)}">${percent(row.changeRate * 100, 1)}</td>` +
    `<td class="${tone(contribTotal)}">${percent(contribTotal * 100, 2)}</td><td>${burdenText(row.burden)}</td><td>${burdenText(row.burdenAfter)}</td>` +
    `<td class="${deltaTone(row.burdenAfter - row.burden)}">${pointText(row.burdenAfter - row.burden)}</td></tr>`;
  const head = scenarioMode
    ? ["매출 비중 (실제 그 달)", "가정으로 바뀐 매출", "업종 기여", "실제", "가정"]
    : ["매출 비중 (이상기상이 없었다면)", "그 달 매출 변화", "업종 기여", "이상기상이 없었다면", "실제"];
  return title + `<div class="rentsort">${sortButtonsHtml("industry", INDUSTRY_SORTS, state.sorts.industry)}</div>` +
    `<div class="scroll full"><table><thead><tr><th>업종</th><th>점포 수</th>${head.map((h) => `<th>${h}</th>`).join("")}` +
    `<th>부담률 변화 (${state.pyeong}평)</th></tr></thead><tbody>${body}${total}</tbody></table></div>`;
}
function dayTableHtml(row) {   // 고른 상권 × 고른 달의 이상기상일마다 그날 매출 변화, 그 달 매출에 대한 기여, 부담률 기여. 아래에 종류별 합과 합계
  const title = `<h3 class="rentsub">${row.label} · ${row.month}월 날짜별 효과</h3>`;
  if (!row.dayRows.length) return title + `<div class="burdensentence muted">이 달에는 폭염일·강수일이 없어 날짜별 효과가 없습니다.</div>`;
  const w = D.weather[state.region];
  const body = row.dayRows.map((d) =>
    `<tr class="${d.day === state.day ? "month-on" : ""}" data-day="${d.day}" data-kind="${d.kind}" data-contrib="${d.contrib}" data-burden-contrib="${d.burdenContrib}">` +
    `<td><button class="industry-link" data-day-go="${d.day}">${dateLabel(d.day)}</button></td><td>${KIND_LABEL[d.kind]}</td>` +
    `<td>${temperature(w.tmax[d.day])}</td><td>${rainText(w.rain_mm[d.day])}</td><td class="${tone(d.dayRate)}">${percent(d.dayRate * 100, 1)}</td>` +
    `<td class="${tone(d.contrib)}">${percent(d.contrib * 100, 2)}</td><td class="${deltaTone(d.burdenContrib, 2)}">${pointText(d.burdenContrib, 2)}</td></tr>`).join("");
  const totalRow = (key, label, days, contrib, burdenContrib) =>
    `<tr class="kind-total" data-kind-total="${key}" data-contrib="${contrib}" data-burden-contrib="${burdenContrib}"><td>${label}</td><td>${days}일</td><td></td><td></td><td></td>` +
    `<td class="${tone(contrib)}">${percent(contrib * 100, 2)}</td><td class="${deltaTone(burdenContrib, 2)}">${pointText(burdenContrib, 2)}</td></tr>`;
  const names = row.kinds.both.days > 0 ? KIND_ONLY_LABEL : KIND_LABEL;
  const totals = KIND_ORDER.filter((kind) => row.kinds[kind].days > 0)
    .map((kind) => totalRow(kind, `합: ${names[kind]}`, row.kinds[kind].days, row.kinds[kind].contrib, row.kinds[kind].burdenContrib)).join("") +
    totalRow("all", "합계 (= r, c_s − c)", row.dayRows.length, sum(row.dayRows.map((d) => d.contrib)), sum(row.dayRows.map((d) => d.burdenContrib)));
  return title + `<div class="scroll full"><table><thead><tr><th>날</th><th>종류</th><th>일최고기온</th><th>일강수량</th><th>그날 매출 변화</th>` +
    `<th>그 달 매출에 대한 기여</th><th>부담률 기여 (${state.pyeong}평)</th></tr></thead><tbody>${body}${totals}</tbody></table></div>`;
}
function monthsTableHtml(marketId) {   // 고른 상권의 7~12월 (실제 이상기상)
  const body = MONTHS.map((month) => {
    const row = monthBurden(marketId, month);
    if (row.burden == null) return `<tr><td>${month}월</td><td colspan="7" class="quiet">그 달 매출이 없어 계산하지 않음</td></tr>`;
    const delta = row.burdenAfter - row.burden;
    return `<tr class="${month === monthOf(state.day) ? "month-on" : ""}" data-month="${month}" data-c="${row.burden}" data-r="${row.changeRate}" data-cs="${row.burdenAfter}">` +
      `<td><button class="industry-link" data-month-go="${month}">${month}월</button></td><td>${row.events.heat}일</td><td>${row.events.rain}일</td>` +
      `<td>${formatNumber(row.rentPerM2, 0)}원</td><td>${burdenText(row.burden)}</td><td class="${tone(row.changeRate)}">${percent(row.changeRate * 100, 1)}</td>` +
      `<td>${burdenText(row.burdenAfter)}</td><td class="${deltaTone(delta)}">${pointText(delta)}</td></tr>`;
  }).join("");
  return `<h3 class="rentsub">${featureById[marketId].properties.label} · 7~12월</h3>` +
    `<div class="scroll full"><table><thead><tr><th>달</th><th>폭염일</th><th>강수일</th><th>㎡당 월임대료</th><th>이상기상이 없었다면</th><th>그 달 매출 변화</th>` +
    `<th>실제</th><th>부담률 변화</th></tr></thead><tbody>${body}</tbody></table></div>`;
}

// 칸 그리기: 머리(상권 고르기·보기·달) + 평수·가정 시나리오 슬라이더(index.html에 고정, 다시 만들지 않음) + 본문. 슬라이더를 끌 때는 본문과 상세 카드 줄만 다시 그림
function openMarket(id) {   // 상권을 고름 (그 상권 조각이 가장 넓은 행정동을 열어 날짜로 보기 탭에도 이어짐)
  const home = marketHome[id]?.dong;
  if (!home) return;
  Object.assign(state, { dong: home, piece: id, scope: "market", industry: null });
  update();
  setHash();
}
function clearMarket() {   // 상권 고르기를 비움 (날짜로 보기 탭도 지역 전체로)
  Object.assign(state, { dong: null, piece: null, scope: "dong", industry: null });
  update();
  setHash();
}
function goToDay(day) {   // 날짜를 옮김 (날짜로 보기 탭에도 이어짐)
  stop();
  state.day = day;
  update();
  setHash();
}
const goToMonth = (month) => goToDay(DAYS.findIndex((d) => +d.slice(5, 7) === month));   // 그 달 1일로
function syncScenarioControls() {   // 가정 시나리오 슬라이더·입력 칸의 범위(그 달 날 수)·값·안내 글을 맞춤 (입력 중인 칸은 건드리지 않음)
  const month = monthOf(state.day);
  const days = daysOfMonth(month);
  const s = state.scenario;
  s.rain_days = Math.min(s.rain_days, days.length);
  s.heat_days = Math.min(s.heat_days, days.length);
  for (const id of ["scenRainDays", "scenHeatDays"]) { $(id).max = days.length; $(id + "Input").max = days.length; }
  for (const [id, key] of SCENARIO_FIELDS) {
    if (+$(id).value !== s[key]) $(id).value = s[key];
    if (document.activeElement !== $(id + "Input")) $(id + "Input").value = s[key];
  }
  const w = D.weather[state.region];
  const events = eventCounts(state.region, month);
  $("scenNote").textContent = `실제 ${month}월: 강수일 ${events.rain}일, 폭염일 ${events.heat}일 (${days.length}일 가운데). ` +
    `비는 강수일이 아닌 ${days.filter((d) => !w.rain[d]).length}일에서, 더위는 폭염일이 아닌 ${days.filter((d) => !w.heat[d]).length}일에서 먼저 무작위로 고른다고 본 평균이고, ` +
    `넘치면 실제 강수일·폭염일의 값을 X·T로 바꾼다. 비와 더위는 같은 날 겹칠 수 있다. ` +
    `곡선은 일강수량 ${rainText(CURVES.rain_obs_max[state.region])}, 일최고기온 ${temperature(CURVES.obs_max[state.region])} 위에서 멈춰 그보다 큰 값은 효과가 같다.`;
}
function setScenarioValue(key, value) {   // 가정 시나리오 값을 범위 안으로 맞춰 넣고 본문만 다시 그림
  const dayCount = daysOfMonth(monthOf(state.day)).length;
  const range = { rain_mm: RENT.scenario_range.rain_mm, temp_c: RENT.scenario_range.temp_c, rain_days: [0, dayCount], heat_days: [0, dayCount] }[key];
  const clamped = Math.min(range[1], Math.max(range[0], value));
  state.scenario[key] = key.endsWith("_days") ? Math.round(clamped) : clamped;
  syncScenarioControls();
  renderBurdenBody();
  refreshRentLine();
}
function clampPyeong(value) {   // 평수를 슬라이더 범위(RENT.pyeong.min ~ max) 안, step평 간격으로 맞춤
  const { min, max, step } = RENT.pyeong;
  const stepped = min + Math.round((value - min) / step) * step;
  return Math.min(max, Math.max(min, stepped));
}
function syncPyeongControls() {   // 평수 슬라이더·입력 칸의 값과 ㎡ 환산 글을 맞춤 (입력 중인 칸은 건드리지 않음)
  if (+$("pyeongSlider").value !== state.pyeong) $("pyeongSlider").value = state.pyeong;
  if (document.activeElement !== $("pyeongInput")) $("pyeongInput").value = state.pyeong;
  $("pyeongNote").textContent = `≈ ${formatNumber(state.pyeong * RENT.m2_per_pyeong, 1)}㎡ · 모든 점포가 같은 면적이라고 둡니다`;
}
function setPyeong(value) {   // 평수를 범위 안으로 맞춰 넣고 본문과 상세 카드 줄만 다시 그림 (끄는 동안 슬라이더를 다시 만들지 않음)
  state.pyeong = clampPyeong(value);
  syncPyeongControls();
  renderBurdenBody();
  refreshRentLine();
}
function renderBurdenPanel() {
  const month = monthOf(state.day);
  const scenarioMode = state.burdenMode === "scenario";
  const links = linksOf(state.region).map((link) => [link.market_id, featureById[link.market_id].properties.label]).sort((a, b) => a[1].localeCompare(b[1], "ko"));
  const marketSelect = links.length
    ? `<select id="burdenMarket" class="rentselect" aria-label="상권 고르기"><option value="">상권 고르기 (연결 상권 ${links.length}곳)</option>` +
      links.map(([id, label]) => `<option value="${id}" ${id === state.piece ? "selected" : ""}>${label}</option>`).join("") + "</select>"
    : "";
  const modeButtons = [["actual", "실제 이상기상"], ["scenario", "가정 시나리오"]]
    .map(([mode, name]) => `<button data-mode="${mode}" class="${state.burdenMode === mode ? "on" : ""}">${name}</button>`).join("");
  const monthButtons = MONTHS.map((m) => `<button data-month-go="${m}" class="${m === month ? "on" : ""}">${m}월</button>`).join("");
  $("burdenHead").innerHTML = `<div class="detailhead"><div><h2>월 임대료 부담률</h2>
    <p>점포 한 곳의 한 달 임대료가 그 점포 한 달 매출의 몇 %인가</p></div>
    <div class="renttools">${marketSelect}<div class="ratios" role="group" aria-label="보기">${modeButtons}</div><div class="ratios" role="group" aria-label="달">${monthButtons}</div></div></div>`;
  const head = $("burdenHead");
  head.querySelectorAll("[data-month-go]").forEach((b) => (b.onclick = () => goToMonth(+b.dataset.monthGo)));
  head.querySelectorAll("[data-mode]").forEach((b) => (b.onclick = () => { state.burdenMode = b.dataset.mode; update(); }));
  if ($("burdenMarket")) $("burdenMarket").onchange = (e) => (e.target.value ? openMarket(e.target.value) : clearMarket());
  $("burdenControls").hidden = !scenarioMode || !links.length;
  $("pyeongBox").hidden = !links.length;
  syncScenarioControls();
  syncPyeongControls();
  renderBurdenBody();
}
function renderBurdenBody() {
  const body = $("burdenBody");
  const month = monthOf(state.day);
  const links = linksOf(state.region);
  if (!links.length) {
    body.innerHTML = `<div class="empty">${withTopic(state.region)} 한국부동산원 임대료와 연결한 상권이 없습니다.</div>`;
    return;
  }
  const scenarioMode = state.burdenMode === "scenario";
  const rows = sortedRows(links.map((link) => (scenarioMode ? scenarioBurden : monthBurden)(link.market_id, month)), MARKET_SORTS, state.sorts.market);
  const selected = state.piece ? rows.find((row) => row.market_id === state.piece) : null;
  const focus = selected
    ? `<div class="burdensentence" data-sentence="1">${(scenarioMode ? scenarioSentence : burdenSentence)(selected)}</div>`
    : state.piece
      ? `<div class="burdensentence muted">${withTopic(featureById[state.piece]?.properties.label || "고른 상권")} 한국부동산원 임대료와 연결된 상권이 아닙니다. 위 목록 상자나 아래 표에서 연결 상권을 고르면 그 상권의 문장을 보여 줍니다.</div>`
      : `<div class="burdensentence muted">상권을 고르면(위 목록 상자 또는 아래 표의 상권 이름) 그 상권의 문장과 업종별 표${scenarioMode ? "" : "·날짜별 표·7~12월 표"}를 보여 줍니다.</div>`;
  const valid = rows.filter((row) => row.burden != null);
  const deltas = valid.map((row) => row.burdenAfter - row.burden);
  const range = valid.length ? `연결 상권 ${valid.length}곳의 부담률 변화 ${pointText(Math.min(...deltas))} ~ ${pointText(Math.max(...deltas))} (${state.pyeong}평)` : "";
  let summary;
  if (scenarioMode) {
    const phrase = valid.length ? scenarioPhrase(valid[0]) : null;
    summary = phrase ? `2025년 ${month}월 · 가정: ${phrase} 더함 · ${range}` : `2025년 ${month}월 · 더한 날이 없어 가정 시나리오의 부담률은 실제 그 달 부담률과 같습니다.`;
  } else {
    const phrase = eventPhrase(eventCounts(state.region, month));
    summary = phrase ? `2025년 ${month}월 · ${state.region} ${phrase} · ${range}` : `2025년 ${month}월 · ${state.region}에 폭염일·강수일이 없어 c_s = c입니다.`;
  }
  const presentKinds = scenarioMode ? [] : KIND_ORDER.filter((kind) => daysOfMonth(month).some((day) => kindOfDay(state.region, day) === kind));
  const kindNames = presentKinds.includes("both") ? KIND_ONLY_LABEL : KIND_LABEL;
  const columns = scenarioMode
    ? ["실제 그 달", "가정으로 바뀐 그 달 매출", "가정 시나리오"]
    : ["이상기상이 없었다면", "그 달 매출 변화", ...presentKinds.map((kind) => `${kindNames[kind]} 기여`), "실제"];
  body.innerHTML = focus + `<div class="rentinfo">${summary}</div>` +
    `<div class="rentsort">${sortButtonsHtml("market", MARKET_SORTS, state.sorts.market)}</div>` +
    `<div class="scroll full"><table><thead><tr><th>상권</th><th>한국부동산원 상권</th><th>㎡당 월임대료</th><th>점포 수</th><th>점포당 그 달 매출</th>` +
    `<th>한 달 임대료 (${state.pyeong}평)</th>${columns.map((c) => `<th>${c}</th>`).join("")}<th>부담률 변화</th></tr></thead>` +
    `<tbody>${rows.map((row) => marketRowHtml(row, presentKinds, scenarioMode)).join("")}</tbody></table></div>` +
    (selected ? industryTableHtml(selected, scenarioMode) + (scenarioMode
      ? `<div class="rentinfo">가정 시나리오는 날짜를 정하지 않은 평균이라 날짜별 효과 표는 보여 주지 않습니다. "실제 이상기상" 보기에서 볼 수 있습니다.</div>`
      : dayTableHtml(selected) + monthsTableHtml(selected.market_id)) : "");
  body.querySelectorAll("[data-month-go]").forEach((b) => (b.onclick = () => goToMonth(+b.dataset.monthGo)));
  body.querySelectorAll("[data-day-go]").forEach((b) => (b.onclick = () => goToDay(+b.dataset.dayGo)));
  body.querySelectorAll("[data-open]").forEach((b) => (b.onclick = () => openMarket(b.dataset.open)));
  body.querySelectorAll("[data-sort-table]").forEach((b) => (b.onclick = () => { state.sorts[b.dataset.sortTable] = b.dataset.sort; renderBurdenBody(); }));
}
function rentLineText() {   // 날짜로 보기 상세 카드 줄의 글 (보기에 따라 실제 이상기상 또는 가정 시나리오 문장)
  if (!(linkById[state.piece] && MARKETS.market_comp[state.piece])) return "월 임대료 부담률: 이 상권은 한국부동산원 상권과 연결되지 않았습니다.";
  const month = monthOf(state.day);
  return state.burdenMode === "scenario"
    ? "월 임대료 부담률 (가정 시나리오) · " + scenarioSentence(scenarioBurden(state.piece, month))
    : "월 임대료 부담률 · " + burdenSentence(monthBurden(state.piece, month));
}
function addRentLine() {   // 상권을 고르면 상세 카드 머리 밑에 그 달 부담률 문장과 탭 이동 단추를 더함
  if (!state.dong || !state.piece) return;
  const head = $("detail").querySelector(".detailhead");
  if (!head) return;
  const line = document.createElement("div");
  line.className = "rentline";
  line.innerHTML = `<span class="rentline-text"></span>` +
    (linkById[state.piece] && MARKETS.market_comp[state.piece] ? `<button class="rentline-go" type="button">월 임대료 부담률 탭에서 보기 →</button>` : "");
  line.querySelector(".rentline-text").textContent = rentLineText();
  const go = line.querySelector(".rentline-go");
  if (go) go.onclick = () => { setTab("burden"); window.scrollTo(0, 0); };
  head.after(line);
}
function refreshRentLine() {   // 슬라이더를 끌 때 상세 카드 줄의 글만 바꿈
  const text = $("detail").querySelector(".rentline-text");
  if (text) text.textContent = rentLineText();
}

// 탭: 날짜로 보기(원래 화면) / 월 임대료 부담률(왼쪽 조작부·지도·상세 카드를 숨기고 이 칸만). 탭을 바꿔도 상권·달·평수·가정 시나리오 값은 그대로다
function setTab(tab) {
  state.tab = tab;
  document.querySelector("main").classList.toggle("tab-burden", tab === "burden");
  document.querySelectorAll("#tabBar [data-tab]").forEach((b) => {
    b.classList.toggle("on", b.dataset.tab === tab);
    b.setAttribute("aria-selected", String(b.dataset.tab === tab));
  });
  const query = new URLSearchParams(location.search);
  if (tab === "burden") query.set("tab", "burden");
  else query.delete("tab");
  const search = query.toString();
  history.replaceState(null, "", location.pathname + (search ? "?" + search : "") + location.hash);
}
function initBurden() {   // 월 임대료 부담률 탭의 처음 상태, 탭 단추, 가정 시나리오 슬라이더·입력 칸, 주석
  Object.assign(state, { tab: "day", pyeong: RENT.pyeong.start, burdenMode: "actual", scenario: { ...RENT.scenario } });
  document.querySelectorAll("#tabBar [data-tab]").forEach((b) => (b.onclick = () => setTab(b.dataset.tab)));
  for (const box of [$("pyeongSlider"), $("pyeongInput")]) Object.assign(box, { min: RENT.pyeong.min, max: RENT.pyeong.max, step: RENT.pyeong.step });
  $("pyeongSlider").oninput = () => setPyeong(+$("pyeongSlider").value);
  $("pyeongInput").onchange = () => {   // 직접 입력: 엔터를 누르거나 칸을 벗어나면 그 값으로 (범위 밖이면 끝값, step평 간격으로 반올림)
    const value = parseFloat($("pyeongInput").value);
    if (Number.isFinite(value)) setPyeong(value);
    else syncPyeongControls();
  };
  const ranges = { scenRain: RENT.scenario_range.rain_mm, scenTemp: RENT.scenario_range.temp_c };
  for (const [id, key] of SCENARIO_FIELDS) {
    if (ranges[id]) for (const box of [$(id), $(id + "Input")]) { box.min = ranges[id][0]; box.max = ranges[id][1]; }
    if (id === "scenTemp") { $(id).step = CURVES.temp_slider_step; $(id + "Input").step = CURVES.temp_slider_step; }
    $(id).oninput = () => setScenarioValue(key, +$(id).value);
    $(id + "Input").onchange = () => {   // 직접 입력: 엔터를 누르거나 칸을 벗어나면 그 값으로 (범위 밖이면 끝값)
      const value = parseFloat($(id + "Input").value);
      if (Number.isFinite(value)) setScenarioValue(key, value);
      else syncScenarioControls();
    };
  }
}

// ------------------------------------------------------------------ 지역 전환, 더미 배너, 주소 상태
function updateBanner() {
  const dummy = D.meta.fields.filter((f) => f.model_id === "dummy");
  $("dummyBanner").classList.toggle("on", dummy.length > 0);
  $("dummyBanner").textContent = "더미 데이터 — 실제 결과 아님";
  $("dummyBanner").title = "더미로 채운 필드: " + dummy.map((f) => f.label).join(", ");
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
initBurden();
// 주소의 ?tab=burden·py=·mode=scenario·sx=·sn=·st=·sm=·market=: 탭, 평수, 월 임대료 부담률 보기, 가정 시나리오(X mm, n일, T℃, m일), 처음 고를 상권
const query = new URLSearchParams(location.search);
setTab(query.get("tab") === "burden" ? "burden" : "day");
if (query.has("py") && Number.isFinite(parseFloat(query.get("py")))) state.pyeong = clampPyeong(parseFloat(query.get("py")));
if (query.get("mode") === "scenario") state.burdenMode = "scenario";
for (const [param, key] of [["sx", "rain_mm"], ["sn", "rain_days"], ["st", "temp_c"], ["sm", "heat_days"]]) if (query.has(param)) state.scenario[key] = +query.get(param);
setRegion(state.region);
if (query.has("market") && marketHome[query.get("market")] && featureById[query.get("market")]?.properties.region === state.region) openMarket(query.get("market"));
