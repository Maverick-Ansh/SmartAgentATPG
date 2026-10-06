/* w_core.js : shared helpers, the wafer, the defect-level chart, the NAND table, the c17 explorer */
(function () {
  'use strict';
  var NS = 'http://www.w3.org/2000/svg';
  var reduceMotion = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;

  function tok(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888'; }
  function el(tag, attrs, parent, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function onTheme(fn) {
    try { matchMedia('(prefers-color-scheme: dark)').addEventListener('change', fn); } catch (e) {}
    new MutationObserver(fn).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  }
  function fitCanvas(cv, h) {
    var dpr = window.devicePixelRatio || 1, w = cv.clientWidth || 600;
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.height = h + 'px';
    var ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }
  function fmtInt(n) { return Math.round(n).toLocaleString('en-US'); }
  function fmtSig(x, d) {
    if (!isFinite(x)) return '∞';
    if (x === 0) return '0';
    var a = Math.abs(x);
    if (a >= 1e4) return fmtInt(x);
    return (+x.toPrecision(d || 3)).toLocaleString('en-US', { maximumFractionDigits: 6 });
  }
  window.UI = { tok: tok, el: el, onTheme: onTheme, fitCanvas: fitCanvas, fmtInt: fmtInt, fmtSig: fmtSig, reduceMotion: reduceMotion };

  /* =========================================================
     Wafer: dies on a 300 mm wafer, random point defects, pass/fail bins
     ========================================================= */
  function makeWafer(cv, opts) {
    var st = { area: opts.area, d0: opts.d0, seed: opts.seed || 1, revealed: Infinity, dies: [], fail: [], defects: [] };
    function build() {
      var s = Math.sqrt(st.area), R = 150, Ru = R - 3, rand = ATPG.rng(st.seed);
      var dies = [], n = Math.ceil(R / s) + 1;
      for (var r = -n; r < n; r++) for (var c = -n; c < n; c++) {
        var x0 = c * s, y0 = r * s, ok = true;
        [[x0, y0], [x0 + s, y0], [x0, y0 + s], [x0 + s, y0 + s]].forEach(function (p) { if (p[0] * p[0] + p[1] * p[1] > Ru * Ru) ok = false; });
        if (ok) dies.push({ x: x0, y: y0, r: r, c: c });
      }
      // serpentine probe order, like a prober stepping row by row
      dies.sort(function (a, b) { return a.r - b.r || (a.r % 2 ? b.c - a.c : a.c - b.c); });
      var index = new Map(); dies.forEach(function (d, i) { index.set(d.r + ',' + d.c, i); });
      var lambda = st.d0 * Math.PI * 15 * 15;   // expected defects on the wafer (cm^2)
      // Poisson sample via inversion for moderate lambda, normal approx for large
      var N;
      if (lambda < 60) { var L = Math.exp(-lambda), k = 0, p = 1; do { k++; p *= rand() / 4294967296; } while (p > L); N = k - 1; }
      else { var u1 = (rand() + 1) / 4294967297, u2 = rand() / 4294967296; N = Math.max(0, Math.round(lambda + Math.sqrt(lambda) * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2))); }
      var fail = new Uint8Array(dies.length), defects = [];
      for (var i = 0; i < N; i++) {
        var rr = R * Math.sqrt(rand() / 4294967296), th = 2 * Math.PI * rand() / 4294967296;
        var x = rr * Math.cos(th), y = rr * Math.sin(th);
        defects.push([x, y]);
        var key = Math.floor(y / s) + ',' + Math.floor(x / s);
        if (index.has(key)) fail[index.get(key)] = 1;
      }
      st.dies = dies; st.fail = fail; st.defects = defects; st.s = s; st.lambda = lambda;
    }
    function draw() {
      var f = fitCanvas(cv, opts.height), ctx = f.ctx, w = f.w, h = f.h;
      var R = 150, sc = Math.min(w, h) / (2 * R + 14), cx = w / 2, cy = h / 2;
      ctx.clearRect(0, 0, w, h);
      ctx.beginPath(); ctx.arc(cx, cy, R * sc, 0, 2 * Math.PI);
      ctx.fillStyle = tok('--wafer'); ctx.fill();
      ctx.lineWidth = 1; ctx.strokeStyle = tok('--rule'); ctx.stroke();
      // notch
      ctx.beginPath(); ctx.arc(cx, cy + R * sc, 4, Math.PI, 2 * Math.PI); ctx.fillStyle = tok('--paper'); ctx.fill();
      var pass = tok('--pass'), bad = tok('--fault'), idle = tok('--die-idle'), gap = Math.max(0.6, st.s * sc * 0.08);
      for (var i = 0; i < st.dies.length; i++) {
        var d = st.dies[i];
        ctx.fillStyle = i < st.revealed ? (st.fail[i] ? bad : pass) : idle;
        ctx.fillRect(cx + d.x * sc + gap / 2, cy + d.y * sc + gap / 2, st.s * sc - gap, st.s * sc - gap);
      }
      if (opts.showDefects) {
        ctx.fillStyle = tok('--ink');
        for (var j = 0; j < st.defects.length; j++) {
          ctx.beginPath(); ctx.arc(cx + st.defects[j][0] * sc, cy + st.defects[j][1] * sc, 1.3, 0, 2 * Math.PI); ctx.fill();
        }
      }
      if (opts.onDraw) opts.onDraw(st);
    }
    build();
    return {
      st: st, draw: draw,
      set: function (area, d0, seed) { st.area = area; st.d0 = d0; if (seed !== undefined) st.seed = seed; build(); draw(); },
      reseed: function () { st.seed = (st.seed * 1103515245 + 12345) >>> 0; build(); draw(); },
      counts: function (upto) {
        var n = Math.min(upto, st.dies.length), f = 0;
        for (var i = 0; i < n; i++) f += st.fail[i];
        return { probed: n, fail: f, pass: n - f, total: st.dies.length };
      }
    };
  }

  function initHeroWafer() {
    var cv = document.getElementById('hero-wafer'); if (!cv) return;
    var out = document.getElementById('hero-wafer-read');
    var wf = makeWafer(cv, { area: 100, d0: 0.1, seed: 7, height: 300 });
    function readout() {
      var k = wf.counts(wf.st.revealed);
      out.innerHTML = '<span><b>' + k.probed + '</b> of ' + k.total + ' dies probed</span><span class="pass-t"><b>' + k.pass + '</b> pass</span><span class="fail-t"><b>' + k.fail + '</b> fail</span>';
    }
    if (reduceMotion) { wf.st.revealed = Infinity; wf.draw(); readout(); onTheme(wf.draw); window.addEventListener('resize', wf.draw); return; }
    var t0 = null, total = wf.st.dies.length, dur = 7000, hold = 2500;
    function frame(ts) {
      if (t0 === null) t0 = ts;
      var e = ts - t0;
      if (e > dur + hold) { wf.reseed(); total = wf.st.dies.length; t0 = ts; e = 0; }
      wf.st.revealed = Math.min(total, Math.floor(total * e / dur));
      wf.draw(); readout();
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
    window.addEventListener('resize', wf.draw);
  }

  function initYield() {
    var cv = document.getElementById('yield-wafer'); if (!cv) return;
    var a = document.getElementById('y-area'), d = document.getElementById('y-d0'), out = document.getElementById('y-read');
    var wf = makeWafer(cv, { area: +a.value, d0: +d.value / 100, seed: 3, height: 320, showDefects: true });
    function readout() {
      var k = wf.counts(Infinity), A = wf.st.area / 100, D0 = wf.st.d0, model = Math.exp(-A * D0);
      document.getElementById('y-area-v').textContent = wf.st.area + ' mm²';
      document.getElementById('y-d0-v').textContent = D0.toFixed(2) + ' per cm²';
      out.innerHTML =
        '<div><dt>Whole dies on the wafer</dt><dd>' + fmtInt(k.total) + '</dd></div>' +
        '<div><dt>Defects thrown</dt><dd>' + fmtInt(wf.st.defects.length) + '</dd></div>' +
        '<div><dt>Good dies</dt><dd>' + fmtInt(k.pass) + '</dd></div>' +
        '<div><dt>Yield on this wafer</dt><dd>' + (100 * k.pass / k.total).toFixed(1) + '%</dd></div>' +
        '<div><dt>Model e<sup>−A·D₀</sup></dt><dd>' + (100 * model).toFixed(1) + '%</dd></div>';
    }
    function upd() { wf.set(+a.value, +d.value / 100); readout(); }
    a.addEventListener('input', upd); d.addEventListener('input', upd);
    document.getElementById('y-new').addEventListener('click', function () { wf.reseed(); readout(); });
    wf.draw(); readout(); onTheme(wf.draw); window.addEventListener('resize', wf.draw);
  }

  /* =========================================================
     Defect level: DL = 1 - Y^(1-T)   (Williams and Brown, 1981)
     ========================================================= */
  function initDPPM() {
    var svg = document.getElementById('dl-chart'); if (!svg) return;
    var ys = document.getElementById('dl-y'), ts = document.getElementById('dl-t');
    function Tof(u) { return 1 - Math.pow(10, -1 - 3 * u / 1000); }   // slider 0..1000 -> 90% .. 99.99%
    function render() {
      var Y = +ys.value / 100, T = Tof(+ts.value), DL = 1 - Math.pow(Y, 1 - T), ppm = DL * 1e6;
      document.getElementById('dl-y-v').textContent = (+ys.value).toFixed(0) + '%';
      document.getElementById('dl-t-v').textContent = (100 * T).toFixed(T > 0.9995 ? 3 : 2) + '%';
      document.getElementById('dl-out').textContent = fmtSig(ppm, 3);
      document.getElementById('dl-out-2').textContent = ppm >= 1 ? '1 bad chip in every ' + fmtInt(1e6 / ppm) + ' shipped' : 'fewer than 1 bad chip per million shipped';
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      var W = 660, H = 260, L = 96, Rm = 18, Tp = 16, B = 40;
      svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
      // x: log10(1-T) from -1 (90%) to -4 (99.99%); y: log10(DPPM) from 0 to 6
      function X(t) { return L + (W - L - Rm) * (-Math.log10(1 - t) - 1) / 3; }
      function Yp(p) { return Tp + (H - Tp - B) * (1 - Math.log10(Math.max(p, 1)) / 6); }
      var g = el('g', {}, svg);
      for (var e = 0; e <= 6; e++) {
        el('line', { x1: L, x2: W - Rm, y1: Yp(Math.pow(10, e)), y2: Yp(Math.pow(10, e)), class: 'grid' }, g);
        el('text', { x: L - 8, y: Yp(Math.pow(10, e)) + 4, class: 'tick', 'text-anchor': 'end' }, g, e === 6 ? '1,000,000' : fmtInt(Math.pow(10, e)));
      }
      [0.9, 0.99, 0.999, 0.9999].forEach(function (t) {
        el('line', { x1: X(t), x2: X(t), y1: Tp, y2: H - B, class: 'grid' }, g);
        el('text', { x: X(t), y: H - B + 18, class: 'tick', 'text-anchor': 'middle' }, g, (100 * t) + '%');
      });
      el('text', { x: (L + W - Rm) / 2, y: H - 4, class: 'axis-label', 'text-anchor': 'middle' }, g, 'fault coverage T');
      el('text', { x: 14, y: Tp + (H - Tp - B) / 2, class: 'axis-label', 'text-anchor': 'middle', transform: 'rotate(-90 14 ' + (Tp + (H - Tp - B) / 2) + ')' }, g, 'defective parts per million');
      [[0.5, 'y-faint'], [0.9, 'y-faint'], [Y, 'y-main']].forEach(function (pair, idx) {
        var yy = pair[0], pts = [];
        for (var i = 0; i <= 120; i++) { var t = 1 - Math.pow(10, -1 - 3 * i / 120); pts.push(X(t).toFixed(1) + ',' + Yp((1 - Math.pow(yy, 1 - t)) * 1e6).toFixed(1)); }
        el('polyline', { points: pts.join(' '), class: pair[1], fill: 'none' }, g);
        if (idx < 2) el('text', { x: X(0.9) + 6, y: Yp((1 - Math.pow(yy, 0.1)) * 1e6) - 6, class: 'tick' }, g, 'Y = ' + (yy * 100) + '%');
      });
      el('circle', { cx: X(T), cy: Yp(ppm), r: 5, class: 'pt' }, g);
    }
    ys.addEventListener('input', render); ts.addEventListener('input', render);
    render();
  }

  /* =========================================================
     One NAND gate: every stuck-at fault against every vector
     ========================================================= */
  function initNand() {
    var host = document.getElementById('nand-table'); if (!host) return;
    var faults = [['A', 0], ['A', 1], ['B', 0], ['B', 1], ['Z', 0], ['Z', 1]];
    var picked = { row: 1, fault: 0 };
    function out(a, b, f) {
      if (f && f[0] === 'A') a = f[1];
      if (f && f[0] === 'B') b = f[1];
      var z = (a & b) ? 0 : 1;
      if (f && f[0] === 'Z') z = f[1];
      return z;
    }
    function render() {
      var h = '<table class="ftab"><thead><tr><th>A B</th><th>good Z</th>';
      faults.forEach(function (f, i) { h += '<th><button class="fbtn' + (picked.fault === i ? ' on' : '') + '" data-f="' + i + '">' + f[0] + ' SA' + f[1] + '</button></th>'; });
      h += '</tr></thead><tbody>';
      for (var v = 0; v < 4; v++) {
        var a = v >> 1, b = v & 1, g = out(a, b, null);
        h += '<tr class="' + (picked.row === v ? 'on' : '') + '" data-r="' + v + '"><td class="mono">' + a + ' ' + b + '</td><td class="mono">' + g + '</td>';
        faults.forEach(function (f) {
          var z = out(a, b, f), det = z !== g;
          h += '<td class="' + (det ? 'det' : 'nodet') + '"><span class="mono">' + z + '</span>' + (det ? '<i>caught</i>' : '') + '</td>';
        });
        h += '</tr>';
      }
      h += '</tbody></table>';
      host.innerHTML = h;
      var f = faults[picked.fault], a2 = picked.row >> 1, b2 = picked.row & 1, gz = out(a2, b2, null), fz = out(a2, b2, f);
      document.getElementById('nand-read').innerHTML = 'Apply <b class="mono">A=' + a2 + ', B=' + b2 + '</b>. A good gate gives <b class="mono">Z=' + gz + '</b>. With <b>' + f[0] + ' stuck-at-' + f[1] + '</b> the gate gives <b class="mono">Z=' + fz + '</b>. ' + (gz !== fz ? '<span class="pass-t">The tester sees a difference, so this vector detects this fault.</span>' : '<span class="muted">Same output. This vector cannot see this fault.</span>');
      drawNandGate(a2, b2, f);
    }
    host.addEventListener('click', function (e) {
      var b = e.target.closest('[data-f]'); if (b) { picked.fault = +b.dataset.f; render(); return; }
      var r = e.target.closest('tr[data-r]'); if (r) { picked.row = +r.dataset.r; render(); }
    });
    render();
  }
  function drawNandGate(a, b, f) {
    var svg = document.getElementById('nand-svg'); if (!svg) return;
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    svg.setAttribute('viewBox', '0 0 300 130');
    var fa = f[0] === 'A' ? f[1] : a, fb = f[0] === 'B' ? f[1] : b, gz = (a & b) ? 0 : 1, fz = (fa & fb) ? 0 : 1;
    if (f[0] === 'Z') fz = f[1];
    function lab(gv, fv) { return gv === fv ? String(gv) : gv + '/' + fv; }
    function cls(gv, fv) { return gv === fv ? 'w' : 'w d'; }
    el('line', { x1: 30, y1: 45, x2: 110, y2: 45, class: cls(a, fa) }, svg);
    el('line', { x1: 30, y1: 85, x2: 110, y2: 85, class: cls(b, fb) }, svg);
    el('path', { d: 'M110 25 H150 A40 40 0 0 1 150 105 H110 Z', class: 'gate' }, svg);
    el('circle', { cx: 196, cy: 65, r: 6, class: 'gate' }, svg);
    el('line', { x1: 202, y1: 65, x2: 270, y2: 65, class: cls(gz, fz) }, svg);
    el('text', { x: 18, y: 49, class: 'pin' }, svg, 'A');
    el('text', { x: 18, y: 89, class: 'pin' }, svg, 'B');
    el('text', { x: 276, y: 69, class: 'pin' }, svg, 'Z');
    el('text', { x: 60, y: 38, class: 'val' + (a !== fa ? ' dv' : '') }, svg, lab(a, fa));
    el('text', { x: 60, y: 78, class: 'val' + (b !== fb ? ' dv' : '') }, svg, lab(b, fb));
    el('text', { x: 222, y: 58, class: 'val' + (gz !== fz ? ' dv' : '') }, svg, lab(gz, fz));
    var fx = f[0] === 'Z' ? 240 : 95, fy = f[0] === 'A' ? 45 : f[0] === 'B' ? 85 : 65;
    el('circle', { cx: fx, cy: fy, r: 9, class: 'fmark' }, svg);
    el('text', { x: fx, y: fy + 26, class: 'fmark-t', 'text-anchor': 'middle' }, svg, 'SA' + f[1]);
  }

  /* =========================================================
     c17: click inputs, inject a fault, watch D travel, run PODEM
     ========================================================= */
  function initC17() {
    var svg = document.getElementById('c17-svg'); if (!svg) return;
    var c = ATPG.parseBench(window.BENCH.c17), X = ATPG.X;
    var id = function (nm) { return c.names.indexOf(nm); };
    var faults = ATPG.faultList(c);
    var piOrder = ['1', '2', '3', '6', '7'];
    var vals = [1, 0, 1, 1, 0];   // indexed by c.piList order
    var fault = faults.find(function (f) { return f.pin < 0 && c.names[f.node] === '16' && f.sv === 0; });
    var podemTimer = null;

    var gates = { '10': [250, 85], '11': [250, 215], '16': [450, 170], '19': [450, 290], '22': [650, 110], '23': [650, 240] };
    var piY = { '2': 30, '1': 75, '3': 150, '6': 225, '7': 330 };
    function pinPos(g, k) { var p = gates[g]; return [p[0] - 28, p[1] + (k ? 10 : -10)]; }
    function outPos(nm) { if (gates[nm]) return [gates[nm][0] + 35, gates[nm][1]]; return [70, piY[nm]]; }
    // branch routes: [net, gate, pin, x of the vertical run]
    var routes = [
      ['1', '10', 0, 150], ['3', '10', 1, 190], ['3', '11', 0, 190], ['6', '11', 1, 150],
      ['2', '16', 0, 395], ['11', '16', 1, 340], ['11', '19', 0, 340], ['7', '19', 1, 395],
      ['10', '22', 0, 590], ['16', '22', 1, 560], ['16', '23', 0, 560], ['19', '23', 1, 590]
    ];
    var faultSel = document.getElementById('c17-fault');
    faults.forEach(function (f, i) {
      var o = document.createElement('option'); o.value = i; o.textContent = (f.pin < 0 ? 'stem ' : 'branch ') + label(f); faultSel.appendChild(o);
    });
    faultSel.value = faults.indexOf(fault);
    faultSel.addEventListener('change', function () { stopPodem(); fault = faults[+faultSel.value]; render(); });

    function label(f) {
      if (f.pin < 0) return 'G' + c.names[f.node] + ' stuck-at-' + f.sv;
      return 'G' + c.names[c.fi[c.fiStart[f.node] + f.pin]] + ' → G' + c.names[f.node] + ' stuck-at-' + f.sv;
    }
    function v2s(g, f) { if (g === X || f === X) return (g === X && f === X) ? 'X' : (g === X ? 'X' : g) + '/' + (f === X ? 'X' : f); return g === f ? String(g) : (g === 1 ? 'D' : 'D̅'); }
    function wcls(g, f) { if (g === X || f === X) return 'w x'; return g === f ? 'w' : 'w d'; }

    function render() {
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      svg.setAttribute('viewBox', '0 0 800 360');
      var piv = Int8Array.from(vals);
      var ev = ATPG.evalWithFault(c, piv, fault), gv = ev.gv, fv = ev.fv;
      var layerW = el('g', {}, svg), layerG = el('g', {}, svg), layerT = el('g', {}, svg);
      // wires
      routes.forEach(function (r) {
        var net = id(r[0]), gate = id(r[1]), s = outPos(r[0]), p = pinPos(r[1], r[2]);
        var bg = gv[net], bf = fv[net];
        var isBranchFault = fault.pin >= 0 && fault.node === gate && c.fi[c.fiStart[gate] + fault.pin] === net;
        if (isBranchFault) bf = fault.sv;
        var d = 'M' + s[0] + ' ' + s[1] + ' H' + r[3] + ' V' + p[1] + ' H' + p[0];
        var path = el('path', { d: d, class: wcls(bg, bf) + ' hit' }, layerW);
        path.addEventListener('click', function () { pickSite(gate, net, true); });
        if (isBranchFault) { el('circle', { cx: r[3] + (p[0] - r[3]) / 2, cy: p[1], r: 8, class: 'fmark' }, layerT); }
        el('text', { x: r[3] + 6, y: p[1] - 5, class: 'val sm' + (bg !== bf && bg !== X && bf !== X ? ' dv' : '') }, layerT, v2s(bg, bf));
      });
      // fanout dots
      [['3', 190], ['11', 340], ['16', 560]].forEach(function (q) { var s = outPos(q[0]); el('circle', { cx: q[1], cy: s[1], r: 3.2, class: 'dot' }, layerW); });
      // PO wires
      ['22', '23'].forEach(function (nm) {
        var n = id(nm), s = outPos(nm);
        el('path', { d: 'M' + s[0] + ' ' + s[1] + ' H760', class: wcls(gv[n], fv[n]) + ' hit' }, layerW).addEventListener('click', function () { pickSite(n, n, false); });
        el('text', { x: 768, y: s[1] + 4, class: 'pin' }, layerT, 'G' + nm);
        el('text', { x: s[0] + 8, y: s[1] - 7, class: 'val' + (gv[n] !== fv[n] && gv[n] !== X && fv[n] !== X ? ' dv' : '') }, layerT, v2s(gv[n], fv[n]));
      });
      // gates
      Object.keys(gates).forEach(function (nm) {
        var p = gates[nm], n = id(nm);
        var gg = el('g', { class: 'gate-g' }, layerG);
        el('path', { d: 'M' + (p[0] - 28) + ' ' + (p[1] - 22) + ' H' + (p[0] + 2) + ' A22 22 0 0 1 ' + (p[0] + 2) + ' ' + (p[1] + 22) + ' H' + (p[0] - 28) + ' Z', class: 'gate' }, gg);
        el('circle', { cx: p[0] + 28, cy: p[1], r: 4.5, class: 'gate' }, gg);
        el('text', { x: p[0] - 12, y: p[1] + 4, class: 'gname', 'text-anchor': 'middle' }, gg, 'G' + nm);
        if (fault.pin < 0 && fault.node === n) el('circle', { cx: p[0] + 46, cy: p[1], r: 9, class: 'fmark' }, layerT);
        gg.addEventListener('click', function () { pickSite(n, n, false); });
      });
      // primary inputs as toggles
      piOrder.forEach(function (nm) {
        var n = id(nm), k = c.piIndex[n], y = piY[nm];
        var b = el('g', { class: 'pi-btn', tabindex: 0, role: 'button', 'aria-label': 'toggle input G' + nm }, layerG);
        el('rect', { x: 14, y: y - 13, width: 52, height: 26, rx: 4, class: 'pi-box' + (vals[k] === X ? ' xv' : '') }, b);
        el('text', { x: 40, y: y + 5, 'text-anchor': 'middle', class: 'pi-t' }, b, 'G' + nm + '=' + (vals[k] === X ? 'X' : vals[k]));
        b.addEventListener('click', function () { stopPodem(); vals[k] = vals[k] === 1 ? 0 : 1; render(); });
        b.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); stopPodem(); vals[k] = vals[k] === 1 ? 0 : 1; render(); } });
        if (fault.pin < 0 && fault.node === n) el('circle', { cx: 100, cy: y, r: 9, class: 'fmark' }, layerT);
      });
      status(gv, fv);
    }
    function pickSite(gate, net, branch) {
      stopPodem();
      var cand;
      if (branch && gate !== net) {
        var k = -1;
        for (var q = c.fiStart[gate]; q < c.fiStart[gate + 1]; q++) if (c.fi[q] === net) k = q - c.fiStart[gate];
        cand = faults.filter(function (f) { return f.node === gate && f.pin === k; });
        if (!cand.length) cand = faults.filter(function (f) { return f.node === net && f.pin < 0; });
      } else cand = faults.filter(function (f) { return f.node === net && f.pin < 0; });
      var cur = cand.indexOf(fault);
      fault = cand[(cur + 1) % cand.length];
      faultSel.value = faults.indexOf(fault);
      render();
    }
    function status(gv, fv) {
      var line = fault.pin < 0 ? fault.node : c.fi[c.fiStart[fault.node] + fault.pin];
      var exc = gv[line] === 1 - fault.sv, unk = gv[line] === X;
      var det = [];
      c.poList.forEach(function (p) { if (gv[p] !== X && fv[p] !== X && gv[p] !== fv[p]) det.push('G' + c.names[p]); });
      var chips = '<span class="chip ' + (exc ? 'ok' : unk ? 'idle' : 'no') + '">1 excite: ' + (exc ? 'yes, the line is ' + (1 - fault.sv) + ' in the good circuit' : unk ? 'not decided yet' : 'no, the good value is already ' + fault.sv) + '</span>';
      chips += '<span class="chip ' + (det.length ? 'ok' : 'no') + '">2 propagate and 3 observe: ' + (det.length ? 'the difference reaches ' + det.join(' and ') : 'the difference dies before any output') + '</span>';
      document.getElementById('c17-status').innerHTML = chips;
      var vec = piOrder.map(function (nm) { var v = vals[c.piIndex[id(nm)]]; return 'G' + nm + '=' + (v === X ? 'X' : v); }).join('  ');
      document.getElementById('c17-vec').textContent = vec;
    }
    function stopPodem() { if (podemTimer) { clearTimeout(podemTimer); podemTimer = null; } }
    document.getElementById('c17-podem').addEventListener('click', function () {
      stopPodem();
      var r = ATPG.makePodem(c)(fault, 1000, true), log = document.getElementById('c17-log'), i = 0;
      for (var k = 0; k < vals.length; k++) vals[k] = X;
      log.innerHTML = '';
      render();
      function nm(pi) { return 'G' + c.names[c.piList[pi]]; }
      function step() {
        if (i >= r.log.length) {
          var li = document.createElement('li');
          li.className = r.status === 'detected' ? 'ok' : 'no';
          li.textContent = r.status === 'detected'
            ? 'Test found after ' + r.decisions + ' decisions and ' + r.backtracks + ' backtracks. Inputs still at X are free. Fill them with anything.'
            : 'No test exists. PODEM tried every branch, so this fault is redundant (untestable).';
          log.appendChild(li); podemTimer = null; return;
        }
        var s = r.log[i++], li2 = document.createElement('li');
        if (s.op === 'decide') { vals[s.pi] = s.v; li2.textContent = 'Goal: make G' + c.names[s.obj[0]] + ' = ' + s.obj[1] + '. Backtrace to an input. Try ' + nm(s.pi) + ' = ' + s.v + '.'; }
        else if (s.op === 'flip') { vals[s.pi] = s.v; li2.className = 'warn'; li2.textContent = 'Dead end. Flip ' + nm(s.pi) + ' to ' + s.v + '.'; }
        else { vals[s.pi] = X; li2.className = 'warn'; li2.textContent = 'Both values of ' + nm(s.pi) + ' failed. Undo it.'; }
        log.appendChild(li2); render();
        podemTimer = setTimeout(step, reduceMotion ? 0 : 650);
      }
      podemTimer = setTimeout(step, reduceMotion ? 0 : 300);
    });
    document.getElementById('c17-random').addEventListener('click', function () {
      stopPodem(); for (var k = 0; k < vals.length; k++) vals[k] = Math.random() < 0.5 ? 0 : 1; render();
    });
    render();
    onTheme(render);
  }

  document.addEventListener('DOMContentLoaded', function () {
    [initHeroWafer, initYield, initDPPM, initNand, initC17].forEach(function (f) {
      try { f(); } catch (e) { console.error(f.name, e); }
    });
  });
})();
