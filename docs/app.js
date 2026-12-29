import { T, $, bars, scene, load, slider, syncOut, clamp } from './lib.js';

const M = await load('model.json');
const raw = new Uint16Array(await (await fetch('districts.bin')).arrayBuffer());
const N = M.n, at = (c, i) => M.min[c] + (raw[c * N + i] / 65535) * (M.max[c] - M.min[c]);
const LAT = M.cols.indexOf('Latitude'), LNG = M.cols.indexOf('Longitude'), VAL = M.cols.indexOf('MedHouseVal');
const usd = (v) => `$${Math.round(v * 100).toLocaleString('en')},000`; // the data is in $100,000s
const parts = (x) => x.map((v, j) => ((v - M.mean[j]) / M.scale[j]) * M.coef[j]);
const predict = (x) => M.intercept + parts(x).reduce((a, b) => a + b, 0);

const FIELDS = [['Median income', 0.5, 15, 0.1, ''], ['Median house age', 1, 52, 1, ' years'], ['Rooms per household', 1, 12, 0.1, ''], ['Bedrooms per household', 0.5, 3, 0.05, ''], ['People in the district', 10, 8000, 10, ''], ['People per household', 1, 8, 0.1, '']];
$('#controls').innerHTML = FIELDS.map(([l, a, b, st, u], j) => slider(`f${j}`, l, a, b, st, M.median[j], u)).join('');
const inputs = FIELDS.map((_, j) => $(`#f${j}`));
inputs[0].dataset.pre = '$'; inputs[0].dataset.times = 10000; // the data counts income in tens of thousands
let x = [...M.median], picked = -1;

function show() {
  const p = predict(x), c = parts(x);
  $('#price').textContent = p > 0 ? usd(p) : 'Below $0';
  $('#actual').textContent = p <= 0 ? 'This mix is outside what a linear model can handle.'
    : picked >= 0 ? `The real value here was ${usd(at(VAL, picked))}${at(VAL, picked) >= 5 ? ' or more: the data stops at $500,000' : ''}.` : 'This is not a real district.';
  bars($('#why'), FIELDS.map(([l], j) => ({ label: l, value: c[j], text: `${c[j] < 0 ? '−' : '+'}$${Math.round(Math.abs(c[j]) * 100)}k` })).sort((a, b) => Math.abs(b.value) - Math.abs(a.value)), { diverge: true });
}
const setX = (v, i) => { x = v; picked = i; inputs.forEach((el, j) => { el.value = v[j]; syncOut(el); }); show(); paintMap(); hero?.redraw(); };
inputs.forEach((el, j) => el.addEventListener('input', () => { x[j] = Number(el.value); picked = -1; show(); paintMap(); }));
$('#typical').addEventListener('click', () => setX([...M.median], -1));
const choose = (i) => setX(M.features.map((_, j) => at(j, i)), i);

/* ── the map: every district, dim to bright by real value ── */
const LA0 = 32.4, LA1 = 42.05, LO0 = -124.45, LO1 = -114.2, K = Math.cos(37 * Math.PI / 180);
const px = new Float32Array(N), py = new Float32Array(N), tone = new Uint8Array(N);
for (let i = 0; i < N; i++) { px[i] = (at(LNG, i) - LO0) * K; py[i] = LA1 - at(LAT, i); tone[i] = Math.min(6, Math.floor(at(VAL, i) / 0.72)); }
const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => tone[a] - tone[b]);
const RAMP = ['#4a1c10', '#6d2612', '#933115', '#bb3f18', '#e8501f', '#ff8a5e', '#ffd2bf'];
const W = (LO1 - LO0) * K, H = LA1 - LA0;
function plot(g, box, size, s) {
  let last = -1;
  for (const i of order) {
    let X = box.x + px[i] * box.k, Y = box.y + py[i] * box.k, r = size;
    if (s?.inside) { // the pointer works as a lens
      const dx = X - s.px, dy = Y - s.py, d = Math.hypot(dx, dy);
      if (d < 130) { const m = 1 - d / 130; X += dx * m * 1.1; Y += dy * m * 1.1; r = size * (1 + m * 1.2); }
    }
    if (tone[i] !== last) g.fillStyle = RAMP[last = tone[i]];
    g.fillRect(X, Y, r, r);
  }
  if (picked >= 0) { const X = box.x + px[picked] * box.k, Y = box.y + py[picked] * box.k; g.strokeStyle = T.ink; g.lineWidth = 2.5; g.beginPath(); g.arc(X, Y, 11, 0, 7); g.stroke(); }
}
const nearest = (box, X, Y) => { let b = -1, bd = 1e9; for (let i = 0; i < N; i++) { const d = (box.x + px[i] * box.k - X) ** 2 + (box.y + py[i] * box.k - Y) ** 2; if (d < bd) { bd = d; b = i; } } return bd < 900 ? b : -1; };
const map = $('#map');
let mbox;
function paintMap() {
  const d = Math.min(devicePixelRatio || 1, 2), r = map.getBoundingClientRect(), g = map.getContext('2d');
  map.width = r.width * d; map.height = r.height * d; g.setTransform(d, 0, 0, d, 0, 0);
  const k = Math.min(r.width / W, r.height / H); mbox = { k, x: (r.width - W * k) / 2, y: 4 };
  plot(g, mbox, 1.6);
}
addEventListener('resize', paintMap);
map.addEventListener('click', (e) => { const r = map.getBoundingClientRect(), i = nearest(mbox, e.clientX - r.left, e.clientY - r.top); if (i >= 0) choose(i); });

let hbox;
const hero = scene($('#scene'), (g, s) => {
  const wide = s.w > 800, k = wide ? Math.min((s.h * 1.02) / H, (s.w * 0.62) / W) : Math.max(s.w / W, (s.h * 0.62) / H);
  hbox = { k, x: wide ? s.w - W * k - s.w * 0.03 : (s.w - W * k) / 2, y: wide ? (s.h - H * k) / 2 : 60 };
  plot(g, hbox, wide ? 2.2 : 1.9, s);
});
$('#scene').addEventListener('click', (e) => { const r = e.currentTarget.getBoundingClientRect(), i = nearest(hbox, e.clientX - r.left, e.clientY - r.top); if (i >= 0) { choose(i); $('#dash').scrollIntoView(); } });

/* ── income table ── */
const bands = [[0, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 8], [8, 20]];
const med = (a) => { a.sort((p, q) => p - q); return a.length % 2 ? a[a.length >> 1] : (a[a.length / 2 - 1] + a[a.length / 2]) / 2; };
const rows = bands.map(([a, b]) => { const real = [], mod = []; for (let i = 0; i < N; i++) { const m = at(0, i); if (m >= a && m < b) { real.push(at(VAL, i)); mod.push(predict(M.features.map((_, j) => at(j, i)))); } } return { a, b, n: real.length, r: med(real), m: med(mod) }; });
const top = Math.max(...rows.flatMap((r) => [r.r, r.m]));
const bar = (v, c) => `<i style="display:block;height:12px;border-radius:0 4px 4px 0;background:var(--${c});width:${clamp(v / top, 0, 1) * 100}%"></i>`;
$('#inc').innerHTML = `<thead><tr><th>Median income</th><th class="num">Districts</th><th style="width:44%"></th><th class="num">Real</th><th class="num">Model</th></tr></thead><tbody>${rows.map((r) => `<tr><td>${r.b > 15 ? `Over $${r.a * 10}k` : `$${r.a * 10}k to $${r.b * 10}k`}</td><td class="num">${r.n.toLocaleString('en')}</td><td>${bar(r.r, 'a')}<span style="display:block;height:2px"></span>${bar(r.m, 'b')}</td><td class="num">${usd(r.r)}</td><td class="num">${usd(r.m)}</td></tr>`).join('')}</tbody>`;
$('#score').textContent = `These six measures explain about ${Math.round(M.cv_r2 * 100)}% of the variation in prices on districts the model has not seen. Half of its estimates land within ${usd(M.median_abs_err)} of the real value. It ignores location, which matters a lot in California.`;

const start = Array.from({ length: N }, (_, i) => i).find((i) => Math.abs(at(LAT, i) - 37.77) < 0.03 && Math.abs(at(LNG, i) + 122.43) < 0.04 && at(VAL, i) < 5 && Math.abs(at(VAL, i) - predict(M.features.map((_, j) => at(j, i)))) < 0.4);
start === undefined ? setX([...M.median], -1) : choose(start);
