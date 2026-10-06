/* w_dft.js : scan chain stepper, test-time calculator, care bits and fill, March C- MBIST, Amdahl ceiling */
(function () {
  'use strict';
  var U = window.UI, el = U.el;

  /* =========================================================
     Scan chain: shift in, capture, shift out
     ========================================================= */
  function initScan() {
    var svg = document.getElementById('scan-svg'); if (!svg) return;
    var N = 6, pattern = [1, 0, 1, 1, 0, 1], chain = [0, 0, 0, 0, 0, 0];
    var cycle = 0, outBits = [], expected = null, timer = null, faulty = false;
    // the logic between the flops: next[i] = NAND(q[i], q[i+1]), the last one wraps to q[0]
    function logic(q, bad) {
      var r = q.map(function (v, i) { return (v & q[(i + 1) % N]) ? 0 : 1; });
      if (bad) r[3] = 0;   // a stuck-at-0 on the logic that feeds flop 4
      return r;
    }
    var TOTAL = N + 1 + N;
    function phaseOf(k) { return k < N ? 'shift' : k === N ? 'capture' : 'unload'; }
    function step() {
      if (cycle >= TOTAL) return false;
      var ph = phaseOf(cycle);
      if (ph === 'shift') { chain = [pattern[N - 1 - cycle]].concat(chain.slice(0, N - 1)); }
      else if (ph === 'capture') { expected = logic(pattern, false); chain = logic(chain, faulty); }
      else { outBits.push(chain[N - 1]); chain = [0].concat(chain.slice(0, N - 1)); }
      cycle++;
      return true;
    }
    function draw() {
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      svg.setAttribute('viewBox', '0 0 780 270');
      var ph = cycle === 0 ? 'idle' : phaseOf(cycle - 1);
      el('rect', { x: 120, y: 18, width: 560, height: 70, rx: 30, class: 'cloud' }, svg);
      el('text', { x: 400, y: 50, 'text-anchor': 'middle', class: 'cloud-t' }, svg, 'combinational logic');
      el('text', { x: 400, y: 70, 'text-anchor': 'middle', class: 'tick' }, svg, 'the only part ATPG has to reason about');
      if (faulty) { el('circle', { cx: 150 + 3 * 90 + 14, cy: 112, r: 8, class: 'fmark' }, svg); }
      for (var i = 0; i < N; i++) {
        var x = 150 + i * 90, y = 150;
        var cap = ph === 'capture';
        el('line', { x1: x + 14, y1: 88, x2: x + 14, y2: y, class: 'w' + (cap ? ' hot' : '') }, svg);
        el('line', { x1: x + 42, y1: y, x2: x + 42, y2: 88, class: 'w' }, svg);
        el('rect', { x: x, y: y, width: 56, height: 52, rx: 4, class: 'ff' }, svg);
        el('text', { x: x + 28, y: y + 33, 'text-anchor': 'middle', class: 'ff-v' }, svg, String(chain[i]));
        el('text', { x: x + 28, y: y + 70, 'text-anchor': 'middle', class: 'tick' }, svg, 'flop ' + (i + 1));
        if (i < N - 1) el('path', { d: 'M' + (x + 56) + ' ' + (y + 40) + ' H' + (x + 90), class: 'w chain' + (ph === 'shift' || ph === 'unload' ? ' hot' : '') }, svg);
      }
      el('path', { d: 'M60 190 H150', class: 'w chain' + (ph === 'shift' ? ' hot' : '') }, svg);
      el('text', { x: 20, y: 186, class: 'pin' }, svg, 'scan in');
      el('path', { d: 'M' + (150 + 5 * 90 + 56) + ' 190 H740', class: 'w chain' + (ph === 'unload' ? ' hot' : '') }, svg);
      el('text', { x: 700, y: 214, class: 'pin' }, svg, 'scan out');
      el('text', { x: 20, y: 250, class: 'tick' }, svg, 'scan_enable = ' + (ph === 'capture' ? '0  (capture: flops load the logic outputs)' : '1  (shift: flops form one long shift register)'));
      var msg = cycle === 0 ? 'Ready. The pattern ' + pattern.join('') + ' will be shifted in, one bit per clock.'
        : ph === 'shift' ? 'Shift cycle ' + cycle + ' of ' + N + '. One more pattern bit enters the chain.'
        : ph === 'capture' ? 'Capture cycle. One functional clock. Every flop stores what the logic computed from the pattern.'
        : 'Unload cycle ' + (cycle - N - 1) + ' of ' + N + '. The response leaves through scan out. (In real tests the next pattern shifts in at the same time.)';
      document.getElementById('scan-msg').textContent = msg;
      var exp = expected ? expected.slice().reverse() : null, got = outBits;
      var h = 'expected response  <b>' + (exp ? exp.join(' ') : '· · · · · ·') + '</b><br>observed at pin    <b>';
      for (var k = 0; k < N; k++) {
        if (k < got.length) h += '<span class="' + (exp && got[k] !== exp[k] ? 'fail-t' : '') + '">' + got[k] + '</span> ';
        else h += '· ';
      }
      h += '</b>';
      if (got.length === N && exp) {
        var bad = got.some(function (v, k2) { return v !== exp[k2]; });
        h += '<br>' + (bad ? '<span class="fail-t">FAIL. The mismatch position points at flop 4, so diagnosis knows where to look.</span>' : '<span class="pass-t">PASS. Every bit matches.</span>');
      }
      document.getElementById('scan-io').innerHTML = h;
    }
    function reset() { stop(); cycle = 0; outBits = []; expected = null; chain = [0, 0, 0, 0, 0, 0]; draw(); }
    function stop() { if (timer) { clearInterval(timer); timer = null; } document.getElementById('scan-play').textContent = 'Play'; }
    document.getElementById('scan-step').addEventListener('click', function () { stop(); if (!step()) reset(); else draw(); });
    document.getElementById('scan-play').addEventListener('click', function () {
      if (timer) { stop(); return; }
      if (cycle >= TOTAL) reset();
      this.textContent = 'Pause';
      timer = setInterval(function () { if (!step()) stop(); draw(); }, U.reduceMotion ? 150 : 700);
    });
    document.getElementById('scan-reset').addEventListener('click', reset);
    document.getElementById('scan-fault').addEventListener('change', function () { faulty = this.checked; reset(); });
    draw();
  }

  /* =========================================================
     Test time: cycles = (P + 1) * L + P
     ========================================================= */
  function initTestTime() {
    var ids = ['tt-flops', 'tt-chains', 'tt-pats', 'tt-mhz'], inp = ids.map(function (i) { return document.getElementById(i); });
    if (!inp[0]) return;
    var presets = {
      small: [10000, 1, 2000, 50],
      big: [2000000, 16, 20000, 50],
      comp: [2000000, 3200, 20000, 50]
    };
    function render() {
      var F = Math.max(1, +inp[0].value), C = Math.max(1, +inp[1].value), P = Math.max(1, +inp[2].value), f = Math.max(0.1, +inp[3].value);
      var L = Math.ceil(F / C), cyc = (P + 1) * L + P, sec = cyc / (f * 1e6);
      document.getElementById('tt-out').innerHTML =
        '<div><dt>Longest chain</dt><dd>' + U.fmtInt(L) + ' flops</dd></div>' +
        '<div><dt>Tester clock cycles</dt><dd>' + U.fmtInt(cyc) + '</dd></div>' +
        '<div><dt>Scan test time per chip</dt><dd>' + (sec < 1 ? (sec * 1000).toFixed(1) + ' ms' : sec < 120 ? sec.toFixed(1) + ' s' : (sec / 60).toFixed(1) + ' min') + '</dd></div>' +
        '<div><dt>Bits stored per pattern</dt><dd>' + U.fmtInt(F) + '</dd></div>';
    }
    inp.forEach(function (i) { i.addEventListener('input', render); });
    document.querySelectorAll('[data-tt]').forEach(function (b) {
      b.addEventListener('click', function () { presets[b.dataset.tt].forEach(function (v, k) { inp[k].value = v; }); render(); });
    });
    render();
  }

  /* =========================================================
     Care bits, fill, and shift toggles
     ========================================================= */
  function initFill() {
    var cv = document.getElementById('fill-canvas'); if (!cv) return;
    var dens = document.getElementById('fill-d'), mode = 'random', ROWS = 24, COLS = 64, seed = 5;
    var care = null, cval = null;
    function gen() {
      var r = ATPG.rng(seed), p = +dens.value / 100, total = ROWS * COLS, want = Math.round(p * total);
      care = new Uint8Array(total); cval = new Uint8Array(total);
      // care bits cluster: they sit in the input cone of the faults this pattern targets
      var clusters = Math.max(1, Math.round(want / 14)), placed = 0, guard = 0;
      var cs = []; for (var k = 0; k < clusters; k++) cs.push([r() % ROWS, r() % COLS]);
      while (placed < want && guard++ < 100000) {
        var cc = cs[r() % clusters];
        var dr = Math.round(gauss(r) * 2.2), dc = Math.round(gauss(r) * 5);
        var rr = cc[0] + dr, c2 = cc[1] + dc;
        if (rr < 0 || rr >= ROWS || c2 < 0 || c2 >= COLS) continue;
        var i = rr * COLS + c2; if (care[i]) continue;
        care[i] = 1; cval[i] = r() & 1; placed++;
      }
    }
    function gauss(r) { var u = (r() + 1) / 4294967297, v = r() / 4294967296; return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
    function filled(m) {
      var out = new Uint8Array(ROWS * COLS), r = ATPG.rng(seed + 99);
      for (var row = 0; row < ROWS; row++) {
        var lastV = -1;
        // adjacent fill copies the nearest care bit to the left, or the first care bit on the right
        var firstCare = -1;
        for (var c0 = 0; c0 < COLS; c0++) if (care[row * COLS + c0]) { firstCare = cval[row * COLS + c0]; break; }
        for (var c = 0; c < COLS; c++) {
          var i = row * COLS + c;
          if (care[i]) { out[i] = cval[i]; lastV = cval[i]; }
          else if (m === 'random') out[i] = r() & 1;
          else if (m === 'zero') out[i] = 0;
          else out[i] = lastV >= 0 ? lastV : (firstCare >= 0 ? firstCare : 0);
        }
      }
      return out;
    }
    function toggles(b) { var t = 0; for (var row = 0; row < ROWS; row++) for (var c = 1; c < COLS; c++) if (b[row * COLS + c] !== b[row * COLS + c - 1]) t++; return t; }
    function draw() {
      var cw = cv.clientWidth || 600, cell = Math.min((cw - 4) / COLS, 14), hh = Math.ceil(ROWS * cell + 8);
      var f = U.fitCanvas(cv, hh), ctx = f.ctx, w = f.w;
      var ox = 2, oy = 4;
      var bits = filled(mode), C1 = U.tok('--cobalt'), INK = U.tok('--ink'), FILL1 = U.tok('--fill-1'), FILL0 = U.tok('--fill-0');
      ctx.clearRect(0, 0, w, hh);
      for (var row = 0; row < ROWS; row++) for (var c = 0; c < COLS; c++) {
        var i = row * COLS + c, x = ox + c * cell, y = oy + row * cell;
        if (care[i]) {
          ctx.fillStyle = C1; ctx.fillRect(x + 0.5, y + 0.5, cell - 1, cell - 1);
          if (!cval[i]) { ctx.fillStyle = U.tok('--panel'); ctx.fillRect(x + 2.2, y + 2.2, cell - 4.4, cell - 4.4); }
        } else {
          ctx.fillStyle = bits[i] ? FILL1 : FILL0; ctx.fillRect(x + 0.5, y + 0.5, cell - 1, cell - 1);
        }
      }
      var nCare = 0; for (var k = 0; k < care.length; k++) nCare += care[k];
      var tr = toggles(filled('random')), tz = toggles(filled('zero')), ta = toggles(filled('adjacent'));
      var mx = Math.max(tr, tz, ta, 1);
      document.getElementById('fill-d-v').textContent = (+dens.value) + '%';
      document.getElementById('fill-stats').innerHTML =
        '<div><dt>Bits in this pattern</dt><dd>' + U.fmtInt(ROWS * COLS) + '</dd></div>' +
        '<div><dt>Care bits</dt><dd>' + nCare + '</dd></div>' +
        '<div><dt>Seed bits the tester stores</dt><dd>about ' + (nCare + 20) + '</dd></div>' +
        '<div><dt>Compression for this pattern</dt><dd>about ' + Math.floor(ROWS * COLS / (nCare + 20)) + '×</dd></div>';
      document.getElementById('fill-bars').innerHTML = [['random', 'Random fill', tr], ['zero', 'Fill with 0', tz], ['adjacent', 'Repeat the last care bit', ta]].map(function (q) {
        return '<div class="tbar' + (q[0] === mode ? ' on' : '') + '"><span class="tl">' + q[1] + '</span><span class="tt"><i style="width:' + (100 * q[2] / mx) + '%"></i></span><b class="mono">' + U.fmtInt(q[2]) + '</b></div>';
      }).join('');
    }
    document.querySelectorAll('[data-fill]').forEach(function (b) {
      b.addEventListener('click', function () {
        mode = b.dataset.fill;
        document.querySelectorAll('[data-fill]').forEach(function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
        draw();
      });
    });
    dens.addEventListener('input', function () { gen(); draw(); });
    document.getElementById('fill-new').addEventListener('click', function () { seed += 17; gen(); draw(); });
    gen(); draw(); U.onTheme(draw); window.addEventListener('resize', draw);
  }

  /* =========================================================
     March C- on an 8 x 8 memory
     ========================================================= */
  function initMbist() {
    var grid = document.getElementById('mb-grid'); if (!grid) return;
    var N = 64, cells = [], timer = null;
    for (var i = 0; i < N; i++) { var d = document.createElement('span'); grid.appendChild(d); cells.push(d); }
    var EL = [
      { dir: 0, ops: [['w', 0]], txt: '⇕(w0)' },
      { dir: 1, ops: [['r', 0], ['w', 1]], txt: '⇑(r0,w1)' },
      { dir: 1, ops: [['r', 1], ['w', 0]], txt: '⇑(r1,w0)' },
      { dir: -1, ops: [['r', 0], ['w', 1]], txt: '⇓(r0,w1)' },
      { dir: -1, ops: [['r', 1], ['w', 0]], txt: '⇓(r1,w0)' },
      { dir: 0, ops: [['r', 0]], txt: '⇕(r0)' }
    ];
    var elHost = document.getElementById('mb-elems');
    elHost.innerHTML = EL.map(function (e, k) { return '<span data-e="' + k + '">' + e.txt + '</span>'; }).join('<i>;</i>');
    var sel = document.getElementById('mb-fault'), log = document.getElementById('mb-log');
    var mem, fault, ops, opIdx, fails;
    function setup() {
      mem = new Int8Array(N).fill(-1);
      var r = Math.random, v = Math.floor(r() * N), a = Math.floor(r() * N);
      while (a === v) a = Math.floor(r() * N);
      fault = { kind: sel.value, v: v, a: a };
      ops = [];
      EL.forEach(function (e, k) {
        for (var s = 0; s < N; s++) {
          var addr = e.dir === -1 ? N - 1 - s : s;
          e.ops.forEach(function (o) { ops.push({ e: k, addr: addr, op: o[0], val: o[1] }); });
        }
      });
      opIdx = 0; fails = []; log.innerHTML = '';
      paint(-1);
    }
    function write(addr, val) {
      var old = mem[addr];
      if (fault.kind === 'tf' && addr === fault.v && old === 0 && val === 1) return;   // cannot rise
      mem[addr] = val;
      if (fault.kind === 'saf0' && addr === fault.v) mem[addr] = 0;
      if (fault.kind === 'saf1' && addr === fault.v) mem[addr] = 1;
      if (fault.kind === 'cf' && addr === fault.a && old === 0 && val === 1) mem[fault.v] = mem[fault.v] === 1 ? 0 : 1;   // aggressor rises, victim flips
    }
    function read(addr) {
      if (fault.kind === 'saf0' && addr === fault.v) return 0;
      if (fault.kind === 'saf1' && addr === fault.v) return 1;
      return mem[addr];
    }
    function exec() {
      var o = ops[opIdx++];
      if (o.op === 'w') write(o.addr, o.val);
      else {
        var got = read(o.addr);
        if (got !== o.val) {
          fails.push(o.addr);
          if (log.children.length < 6) { var li = document.createElement('li'); li.textContent = 'Element ' + (o.e + 1) + ' ' + EL[o.e].txt + ' at address ' + o.addr + ': read ' + got + ', expected ' + o.val + '.'; log.appendChild(li); }
        }
      }
      return o;
    }
    function paint(cur) {
      for (var i = 0; i < N; i++) {
        var c = cells[i];
        c.className = (mem[i] === 1 ? 'one' : mem[i] === 0 ? 'zero' : 'unk') + (i === cur ? ' cur' : '') + (fails.indexOf(i) >= 0 ? ' bad' : '');
        if (fault.kind !== 'none' && i === fault.v && opIdx >= ops.length) c.className += ' victim';
        if (fault.kind === 'cf' && i === fault.a && opIdx >= ops.length) c.className += ' aggr';
      }
      var e = opIdx > 0 && opIdx <= ops.length ? ops[Math.min(opIdx, ops.length) - 1].e : -1;
      elHost.querySelectorAll('[data-e]').forEach(function (s) { s.className = +s.dataset.e === e ? 'on' : ''; });
      var done = opIdx >= ops.length;
      document.getElementById('mb-read').innerHTML = 'Operation <b class="mono">' + opIdx + '</b> of <b class="mono">' + ops.length + '</b> (10 per cell, so 10N with N = 64). ' +
        (done ? (fails.length ? '<span class="fail-t">Fault detected at ' + uniq(fails).length + ' address' + (uniq(fails).length > 1 ? 'es' : '') + '. The cell is marked for repair.</span>' : (fault.kind === 'none' ? '<span class="pass-t">Memory passes.</span>' : '<span class="fail-t">Not detected.</span>')) : '');
    }
    function uniq(a) { return a.filter(function (v, i) { return a.indexOf(v) === i; }); }
    function stop() { if (timer) { cancelAnimationFrame(timer); timer = null; } }
    document.getElementById('mb-run').addEventListener('click', function () {
      stop(); setup();
      var per = U.reduceMotion ? 640 : 3;
      function frame() {
        var o = null;
        for (var k = 0; k < per && opIdx < ops.length; k++) o = exec();
        paint(o ? o.addr : -1);
        if (opIdx < ops.length) timer = requestAnimationFrame(frame); else timer = null;
      }
      timer = requestAnimationFrame(frame);
    });
    sel.addEventListener('change', function () { stop(); setup(); });
    setup();
  }

  /* =========================================================
     Amdahl ceiling for a learned heuristic inside the search loop
     ========================================================= */
  function initAmdahl() {
    var svg = document.getElementById('am-chart'); if (!svg) return;
    var b = document.getElementById('am-b');
    function render() {
      var beta = +b.value / 100, cap = 1 / (1 - beta);
      document.getElementById('am-b-v').textContent = (+b.value) + '%';
      document.getElementById('am-out').textContent = cap.toFixed(1) + '×';
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      var W = 520, H = 200, L = 44, R = 16, T = 12, B = 36, ymax = 20;
      svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
      function X(s) { return L + (W - L - R) * Math.log10(s) / 3; }
      function Y(v) { return T + (H - T - B) * (1 - Math.min(v, ymax) / ymax); }
      [0, 5, 10, 15, 20].forEach(function (v) { el('line', { x1: L, x2: W - R, y1: Y(v), y2: Y(v), class: 'grid' }, svg); el('text', { x: L - 6, y: Y(v) + 4, class: 'tick', 'text-anchor': 'end' }, svg, v + '×'); });
      [1, 10, 100, 1000].forEach(function (s) { el('text', { x: X(s), y: H - B + 16, class: 'tick', 'text-anchor': 'middle' }, svg, s + '×'); });
      el('text', { x: (L + W - R) / 2, y: H - 2, class: 'axis-label', 'text-anchor': 'middle' }, svg, 'how much faster the learned decision is (s)');
      el('line', { x1: L, x2: W - R, y1: Y(cap), y2: Y(cap), class: 'ref-line' }, svg);
      el('text', { x: W - R, y: Y(cap) - 6, class: 'tick strong cob', 'text-anchor': 'end' }, svg, 'ceiling ' + cap.toFixed(1) + '×');
      var pts = [];
      for (var i = 0; i <= 90; i++) { var s = Math.pow(10, 3 * i / 90), S = 1 / ((1 - beta) + beta / s); pts.push(X(s).toFixed(1) + ',' + Y(S).toFixed(1)); }
      el('polyline', { points: pts.join(' '), class: 'y-main', fill: 'none' }, svg);
    }
    b.addEventListener('input', render); render();
  }

  document.addEventListener('DOMContentLoaded', function () {
    [initScan, initTestTime, initFill, initMbist, initAmdahl].forEach(function (f) { try { f(); } catch (e) { console.error(f.name, e); } });
  });
})();
