/* w_lab.js : the live ATPG lab. Random patterns with fault dropping, then PODEM on the rest. */
(function () {
  'use strict';
  var U = window.UI, el = U.el;
  var INFO = {
    c432: '27-channel interrupt controller',
    c880: '8-bit ALU',
    c1908: '16-bit error detector and corrector',
    c2670: '12-bit ALU and controller',
    c7552: '32-bit adder and comparator'
  };
  var MAXP = 32768;

  function initLab() {
    var svg = document.getElementById('lab-chart'); if (!svg) return;
    var selC = document.getElementById('lab-circuit'), selL = document.getElementById('lab-limit'), btn = document.getElementById('lab-run');
    var job = 0, last = null;

    function counts() { var a = []; for (var i = 0; i <= 150; i++) a.push(Math.max(1, Math.round(Math.pow(MAXP, i / 150)))); return a; }
    var CNT = counts();

    function drawChart(curve, upto, final) {
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      var W = 720, H = 300, L = 52, R = 110, T = 14, B = 40;
      svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
      function X(n) { return L + (W - L - R) * Math.log(n) / Math.log(MAXP); }
      function Y(f) { return T + (H - T - B) * (1 - f); }
      var g = el('g', {}, svg);
      [0, 0.25, 0.5, 0.75, 1].forEach(function (f) {
        el('line', { x1: L, x2: W - R, y1: Y(f), y2: Y(f), class: 'grid' }, g);
        el('text', { x: L - 8, y: Y(f) + 4, class: 'tick', 'text-anchor': 'end' }, g, (f * 100) + '%');
      });
      [1, 10, 100, 1000, 10000, 32768].forEach(function (n) {
        el('line', { x1: X(n), x2: X(n), y1: T, y2: H - B, class: 'grid' }, g);
        el('text', { x: X(n), y: H - B + 18, class: 'tick', 'text-anchor': 'middle' }, g, n === 32768 ? '32,768' : U.fmtInt(n));
      });
      el('text', { x: (L + W - R) / 2, y: H - 4, class: 'axis-label', 'text-anchor': 'middle' }, g, 'random patterns applied (log scale)');
      if (!curve) return;
      var pts = [], area = ['M' + X(1) + ' ' + Y(0)];
      for (var i = 0; i < CNT.length && CNT[i] <= upto; i++) { pts.push(X(CNT[i]).toFixed(1) + ',' + Y(curve[i]).toFixed(1)); area.push('L' + X(CNT[i]).toFixed(1) + ' ' + Y(curve[i]).toFixed(1)); }
      if (pts.length > 1) {
        var lastX = pts[pts.length - 1].split(',')[0];
        area.push('L' + lastX + ' ' + Y(0) + ' Z');
        el('path', { d: area.join(' '), class: 'area' }, g);
        el('polyline', { points: pts.join(' '), class: 'y-main', fill: 'none' }, g);
        var lp = pts[pts.length - 1].split(',');
        el('circle', { cx: lp[0], cy: lp[1], r: 4, class: 'pt' }, g);
        el('text', { x: W - R + 8, y: +lp[1] + 4, class: 'tick strong' }, g, (100 * curve[Math.min(i, CNT.length) - 1]).toFixed(1) + '% random');
      }
      if (final) {
        var yy = Y(final.fc);
        el('line', { x1: L, x2: W - R, y1: yy, y2: yy, class: 'ref-line' }, g);
        el('text', { x: W - R + 8, y: yy - 6, class: 'tick strong cob' }, g, (100 * final.fc).toFixed(1) + '% after');
        el('text', { x: W - R + 8, y: yy + 8, class: 'tick cob' }, g, 'PODEM top-off');
      }
    }

    function bar(st) {
      var host = document.getElementById('lab-bar'), n = st.total;
      var segs = [['random', st.random, 'seg-r', 'found by random patterns'], ['podem', st.podem, 'seg-p', 'found by PODEM'],
                  ['unt', st.unt, 'seg-u', 'proved untestable'], ['abort', st.abort, 'seg-a', 'aborted'], ['open', st.open, 'seg-o', 'not tried yet']];
      var h = '<div class="sbar">';
      segs.forEach(function (s) { if (s[1] > 0) h += '<span class="' + s[2] + '" style="width:' + (100 * s[1] / n) + '%" title="' + s[3] + ': ' + s[1] + '"></span>'; });
      h += '</div><ul class="slegend">';
      segs.forEach(function (s) { if (s[0] !== 'open' || s[1] > 0) h += '<li><i class="' + s[2] + '"></i>' + s[3] + ' <b class="mono">' + U.fmtInt(s[1]) + '</b></li>'; });
      host.innerHTML = h + '</ul>';
    }

    function stats(c, F, extra) {
      var s = document.getElementById('lab-stats');
      var rows = [
        ['Gates', U.fmtInt(c.gateCount)], ['Primary inputs', c.piList.length], ['Primary outputs', c.poList.length],
        ['Logic depth', c.depth], ['Stuck-at faults', U.fmtInt(F.length)]
      ].concat(extra || []);
      s.innerHTML = rows.map(function (r) { return '<div><dt>' + r[0] + '</dt><dd>' + r[1] + '</dd></div>'; }).join('');
    }

    function run() {
      var my = ++job, name = selC.value, limit = +selL.value;
      var c = ATPG.parseBench(window.BENCH[name]), F = ATPG.faultList(c);
      document.getElementById('lab-desc').textContent = name + ' is a ' + INFO[name] + '. Exhaustive testing would need 2^' + c.piList.length + ' input patterns.';
      var phase = document.getElementById('lab-phase');
      stats(c, F);
      var t0 = performance.now(), rr = ATPG.randomRun(c, F, 1, MAXP);
      btn.disabled = true;
      function randomFrame() {
        if (my !== job) return;
        rr.step(24);
        var upto = rr.word * 32, curve = rr.curveAt(CNT);
        drawChart(curve, upto, null);
        bar({ total: F.length, random: rr.detected, podem: 0, unt: 0, abort: 0, open: F.length - rr.detected });
        phase.textContent = 'Phase 1 of 2. Random patterns with fault simulation: ' + U.fmtInt(upto) + ' patterns applied.';
        if (!rr.done) { requestAnimationFrame(randomFrame); return; }
        var tRandom = performance.now() - t0;
        var at = ATPG.atpgRun(c, F, rr.detAt, 1, limit), t1 = performance.now();
        function atpgFrame() {
          if (my !== job) return;
          at.step(40);
          var open = 0; for (var i = 0; i < at.status.length; i++) if (!at.status[i]) open++;
          bar({ total: F.length, random: rr.detected, podem: at.byAtpg, unt: at.untestable, abort: at.aborted, open: open });
          phase.textContent = 'Phase 2 of 2. PODEM on the faults random patterns missed: ' + Math.min(at.idx, at.targets.length) + ' of ' + at.targets.length + ' targets visited.';
          if (!at.done) { setTimeout(atpgFrame, 0); return; }
          var det = rr.detected + at.byAtpg, fc = det / F.length, tc = det / (F.length - at.untestable);
          drawChart(curve, MAXP, { fc: fc });
          var tAtpg = performance.now() - t1;
          stats(c, F, [
            ['Fault coverage', (100 * fc).toFixed(2) + '%'], ['Test coverage', (100 * tc).toFixed(2) + '%'],
            ['Deterministic patterns', at.patterns],
            ['Care bits per pattern', at.patterns ? (at.careBits / at.patterns).toFixed(1) + ' of ' + c.piList.length + ' (' + (100 * at.careBits / at.patterns / c.piList.length).toFixed(0) + '%)' : 'none needed'],
            ['Backtracks spent', U.fmtInt(at.backtracks)],
            ['Time in your browser', (tRandom / 1000).toFixed(2) + ' s random, ' + (tAtpg / 1000).toFixed(2) + ' s PODEM']
          ]);
          phase.textContent = 'Done. ' + (at.aborted ? at.aborted + ' faults hit the backtrack limit of ' + limit + ' and were aborted.' : 'No fault was aborted.');
          var ab = [];
          for (var q = 0; q < F.length && ab.length < 6; q++) if (at.status[q] === 4) ab.push(ATPG.faultName(c, F[q]).replace(/(^|→)(\w)/g, '$1G$2'));
          document.getElementById('lab-aborted').textContent = ab.length ? 'A few aborted faults: ' + ab.join(', ') + (at.aborted > ab.length ? ', and more.' : '.') : '';
          btn.disabled = false;
          last = { name: name, limit: limit };
        }
        atpgFrame();
      }
      requestAnimationFrame(randomFrame);
    }
    btn.addEventListener('click', run);
    selC.addEventListener('change', run);
    selL.addEventListener('change', run);
    drawChart(null, 0, null);
    run();
  }

  document.addEventListener('DOMContentLoaded', function () { try { initLab(); } catch (e) { console.error('lab', e); } });
})();
