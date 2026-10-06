/* engine.js : a small, real ATPG engine for ISCAS-85 .bench netlists.
   Parser, bit-parallel fault simulator (32 patterns per word),
   SCOAP testability, and PODEM with a backtrack limit.
   Runs in the browser (window.ATPG) and in Node (module.exports). */
(function (root) {
  'use strict';

  var INPUT = 0, AND = 1, NAND = 2, OR = 3, NOR = 4, NOT = 5, BUFF = 6, XOR = 7, XNOR = 8;
  var TYPE_NAMES = ['INPUT', 'AND', 'NAND', 'OR', 'NOR', 'NOT', 'BUFF', 'XOR', 'XNOR'];
  var TYPE_ID = { AND: AND, NAND: NAND, OR: OR, NOR: NOR, NOT: NOT, INV: NOT, BUFF: BUFF, BUF: BUFF, XOR: XOR, XNOR: XNOR };
  var X = 2;

  /* ---------- seeded PRNG (mulberry32) ---------- */
  function rng(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0);
    };
  }

  /* ---------- parse .bench into a levelised circuit ---------- */
  function parseBench(text) {
    var ids = new Map(), names = [], defs = new Map(), pis = [], pos = [];
    function id(nm) {
      var i = ids.get(nm);
      if (i === undefined) { i = names.length; ids.set(nm, i); names.push(nm); }
      return i;
    }
    var lines = text.split(/\r?\n/);
    for (var li = 0; li < lines.length; li++) {
      var line = lines[li].replace(/#.*/, '').trim();
      if (!line) continue;
      var m;
      if ((m = /^INPUT\s*\(\s*([^)\s]+)\s*\)$/i.exec(line))) pis.push(id(m[1]));
      else if ((m = /^OUTPUT\s*\(\s*([^)\s]+)\s*\)$/i.exec(line))) pos.push(id(m[1]));
      else if ((m = /^([^=\s]+)\s*=\s*([A-Za-z]+)\s*\(([^)]*)\)$/.exec(line))) {
        var t = TYPE_ID[m[2].toUpperCase()];
        if (t === undefined) throw new Error('unknown gate type ' + m[2]);
        var out = id(m[1]);
        var ins = m[3].split(',').map(function (s) { return id(s.trim()); });
        defs.set(out, { t: t, ins: ins });
      } else throw new Error('cannot parse line: ' + line);
    }
    var n0 = names.length, isPI = new Uint8Array(n0);
    pis.forEach(function (p) { isPI[p] = 1; });
    for (var i = 0; i < n0; i++) if (!isPI[i] && !defs.has(i)) throw new Error('undriven net ' + names[i]);

    // levelise (iterative DFS)
    var lev = new Int32Array(n0).fill(-1);
    for (var s = 0; s < n0; s++) {
      if (lev[s] >= 0) continue;
      var stack = [s];
      while (stack.length) {
        var v = stack[stack.length - 1];
        if (lev[v] >= 0) { stack.pop(); continue; }
        if (isPI[v]) { lev[v] = 0; stack.pop(); continue; }
        var d = defs.get(v), ready = true, mx = 0;
        for (var k = 0; k < d.ins.length; k++) {
          var u = d.ins[k];
          if (lev[u] < 0) { ready = false; stack.push(u); } else if (lev[u] > mx) mx = lev[u];
        }
        if (ready) { lev[v] = mx + 1; stack.pop(); }
        if (stack.length > 4 * n0 + 10) throw new Error('combinational loop');
      }
    }
    // renumber in topological (level) order
    var order = []; for (i = 0; i < n0; i++) order.push(i);
    order.sort(function (a, b) { return lev[a] - lev[b] || a - b; });
    var newId = new Int32Array(n0);
    order.forEach(function (old, nw) { newId[old] = nw; });

    var n = n0, type = new Int8Array(n), level = new Int32Array(n), nm = new Array(n);
    var fiStart = new Int32Array(n + 1), fiList = [];
    for (var nw = 0; nw < n; nw++) {
      var old = order[nw];
      nm[nw] = names[old]; level[nw] = lev[old];
      fiStart[nw] = fiList.length;
      if (isPI[old]) type[nw] = INPUT;
      else {
        var dd = defs.get(old); type[nw] = dd.t;
        for (k = 0; k < dd.ins.length; k++) fiList.push(newId[dd.ins[k]]);
      }
    }
    fiStart[n] = fiList.length;
    var fi = Int32Array.from(fiList);

    var piList = Int32Array.from(pis.map(function (p) { return newId[p]; }));
    var poList = Int32Array.from(pos.map(function (p) { return newId[p]; }));
    var piIndex = new Int32Array(n).fill(-1);
    piList.forEach(function (p, k) { piIndex[p] = k; });
    var isPO = new Uint8Array(n); poList.forEach(function (p) { isPO[p] = 1; });

    // fanout CSR
    var foCount = new Int32Array(n);
    for (k = 0; k < fi.length; k++) foCount[fi[k]]++;
    var foStart = new Int32Array(n + 1);
    for (i = 0; i < n; i++) foStart[i + 1] = foStart[i] + foCount[i];
    var fo = new Int32Array(fi.length), fill = foStart.slice(0, n);
    for (var g = 0; g < n; g++) for (k = fiStart[g]; k < fiStart[g + 1]; k++) fo[fill[fi[k]]++] = g;

    var c = {
      n: n, type: type, level: level, names: nm, fiStart: fiStart, fi: fi,
      foStart: foStart, fo: fo, piList: piList, poList: poList, piIndex: piIndex, isPO: isPO,
      depth: level.reduce(function (a, b) { return Math.max(a, b); }, 0)
    };
    c.gateCount = 0; c.typeCount = {};
    for (i = 0; i < n; i++) if (type[i] !== INPUT) {
      c.gateCount++; c.typeCount[TYPE_NAMES[type[i]]] = (c.typeCount[TYPE_NAMES[type[i]]] || 0) + 1;
    }
    scoap(c);
    c.coneCache = new Map();
    return c;
  }

  /* ---------- SCOAP controllability / observability ---------- */
  function scoap(c) {
    var n = c.n, CC0 = new Float64Array(n), CC1 = new Float64Array(n), CO = new Float64Array(n).fill(Infinity);
    for (var i = 0; i < n; i++) {
      var t = c.type[i], s = c.fiStart[i], e = c.fiStart[i + 1], k, j;
      if (t === INPUT) { CC0[i] = 1; CC1[i] = 1; continue; }
      var sum0 = 0, sum1 = 0, min0 = Infinity, min1 = Infinity;
      for (k = s; k < e; k++) { j = c.fi[k]; sum0 += CC0[j]; sum1 += CC1[j]; if (CC0[j] < min0) min0 = CC0[j]; if (CC1[j] < min1) min1 = CC1[j]; }
      if (t === AND) { CC0[i] = min0 + 1; CC1[i] = sum1 + 1; }
      else if (t === NAND) { CC0[i] = sum1 + 1; CC1[i] = min0 + 1; }
      else if (t === OR) { CC0[i] = sum0 + 1; CC1[i] = min1 + 1; }
      else if (t === NOR) { CC0[i] = min1 + 1; CC1[i] = sum0 + 1; }
      else if (t === NOT) { j = c.fi[s]; CC0[i] = CC1[j] + 1; CC1[i] = CC0[j] + 1; }
      else if (t === BUFF) { j = c.fi[s]; CC0[i] = CC0[j] + 1; CC1[i] = CC1[j] + 1; }
      else { // XOR / XNOR, folded pairwise
        var a0 = CC0[c.fi[s]], a1 = CC1[c.fi[s]];
        for (k = s + 1; k < e; k++) {
          j = c.fi[k];
          var b0 = Math.min(a0 + CC0[j], a1 + CC1[j]), b1 = Math.min(a0 + CC1[j], a1 + CC0[j]);
          a0 = b0; a1 = b1;
        }
        if (t === XOR) { CC0[i] = a0 + 1; CC1[i] = a1 + 1; } else { CC0[i] = a1 + 1; CC1[i] = a0 + 1; }
      }
    }
    for (i = 0; i < c.poList.length; i++) CO[c.poList[i]] = 0;
    for (var g = n - 1; g >= 0; g--) {
      var tg = c.type[g]; if (tg === INPUT || CO[g] === Infinity) continue;
      var sg = c.fiStart[g], eg = c.fiStart[g + 1];
      for (var kk = sg; kk < eg; kk++) {
        var other = 0;
        for (var k2 = sg; k2 < eg; k2++) if (k2 !== kk) {
          var jj = c.fi[k2];
          if (tg === AND || tg === NAND) other += CC1[jj];
          else if (tg === OR || tg === NOR) other += CC0[jj];
          else if (tg === XOR || tg === XNOR) other += Math.min(CC0[jj], CC1[jj]);
        }
        var v = CO[g] + other + 1, src = c.fi[kk];
        if (v < CO[src]) CO[src] = v;
      }
    }
    c.CC0 = CC0; c.CC1 = CC1; c.CO = CO;
  }

  /* ---------- fanout cone of a node, in topological order (node first) ---------- */
  function cone(c, node) {
    var hit = c.coneCache.get(node);
    if (hit) return hit;
    var mark = new Uint8Array(c.n), list = [], q = [node]; mark[node] = 1;
    while (q.length) {
      var v = q.pop(); list.push(v);
      for (var k = c.foStart[v]; k < c.foStart[v + 1]; k++) { var g = c.fo[k]; if (!mark[g]) { mark[g] = 1; q.push(g); } }
    }
    list.sort(function (a, b) { return a - b; });   // ids are topological
    var arr = Int32Array.from(list), hasPO = false;
    for (var i = 0; i < arr.length; i++) if (c.isPO[arr[i]]) { hasPO = true; break; }
    var res = { nodes: arr, hasPO: hasPO };
    c.coneCache.set(node, res);
    return res;
  }

  /* ---------- fault list: stem faults on every net, branch faults on fanout branches ---------- */
  function faultList(c) {
    var F = [], i, k;
    for (i = 0; i < c.n; i++) { F.push({ node: i, pin: -1, sv: 0 }); F.push({ node: i, pin: -1, sv: 1 }); }
    for (var g = 0; g < c.n; g++) {
      for (k = c.fiStart[g]; k < c.fiStart[g + 1]; k++) {
        var d = c.fi[k], fanout = c.foStart[d + 1] - c.foStart[d] + c.isPO[d];
        if (fanout > 1) { F.push({ node: g, pin: k - c.fiStart[g], sv: 0 }); F.push({ node: g, pin: k - c.fiStart[g], sv: 1 }); }
      }
    }
    return F;
  }
  function faultName(c, f) {
    if (f.pin < 0) return c.names[f.node] + ' SA' + f.sv;
    return c.names[c.fi[c.fiStart[f.node] + f.pin]] + '→' + c.names[f.node] + ' SA' + f.sv;
  }

  /* ---------- bit-parallel good simulation of one 32-pattern word ---------- */
  function goodSimWord(c, piWords, out) {
    var n = c.n, type = c.type, fs = c.fiStart, fi = c.fi;
    for (var i = 0; i < n; i++) {
      var t = type[i], s = fs[i], e = fs[i + 1], v, k;
      switch (t) {
        case INPUT: v = piWords[c.piIndex[i]]; break;
        case AND: case NAND: v = -1; for (k = s; k < e; k++) v &= out[fi[k]]; if (t === NAND) v = ~v; break;
        case OR: case NOR: v = 0; for (k = s; k < e; k++) v |= out[fi[k]]; if (t === NOR) v = ~v; break;
        case NOT: v = ~out[fi[s]]; break;
        case BUFF: v = out[fi[s]]; break;
        default: v = 0; for (k = s; k < e; k++) v ^= out[fi[k]]; if (t === XNOR) v = ~v;
      }
      out[i] = v | 0;
    }
  }

  /* ---------- fault simulator: one fault, one word -> word of detecting patterns ---------- */
  function makeFaultSim(c) {
    var n = c.n, type = c.type, fs = c.fiStart, fi = c.fi, isPO = c.isPO;
    var fv = new Int32Array(n), st = new Int32Array(n), stamp = 0;
    return function (good, f) {
      stamp++;
      var site = f.node, cn = cone(c, site);
      if (!cn.hasPO) return 0;
      var nodes = cn.nodes, v, k, s, e, t, j;
      var diff = 0;
      if (f.pin < 0) {
        v = f.sv ? -1 : 0;
        if (v === good[site]) return 0;
        fv[site] = v; st[site] = stamp;
        if (isPO[site]) diff |= v ^ good[site];
      } else {
        t = type[site]; s = fs[site]; e = fs[site + 1];
        var pinK = s + f.pin, forced = f.sv ? -1 : 0;
        if (forced === good[fi[pinK]]) return 0;
        switch (t) {
          case AND: case NAND: v = -1; for (k = s; k < e; k++) v &= (k === pinK ? forced : good[fi[k]]); if (t === NAND) v = ~v; break;
          case OR: case NOR: v = 0; for (k = s; k < e; k++) v |= (k === pinK ? forced : good[fi[k]]); if (t === NOR) v = ~v; break;
          case NOT: v = ~forced; break;
          case BUFF: v = forced; break;
          default: v = 0; for (k = s; k < e; k++) v ^= (k === pinK ? forced : good[fi[k]]); if (t === XNOR) v = ~v;
        }
        v |= 0;
        if (v === good[site]) return 0;
        fv[site] = v; st[site] = stamp;
        if (isPO[site]) diff |= v ^ good[site];
      }
      for (var ci = 1; ci < nodes.length; ci++) {
        var g = nodes[ci]; t = type[g]; s = fs[g]; e = fs[g + 1];
        var touched = false;
        for (k = s; k < e; k++) if (st[fi[k]] === stamp) { touched = true; break; }
        if (!touched) continue;
        switch (t) {
          case AND: case NAND: v = -1; for (k = s; k < e; k++) { j = fi[k]; v &= (st[j] === stamp ? fv[j] : good[j]); } if (t === NAND) v = ~v; break;
          case OR: case NOR: v = 0; for (k = s; k < e; k++) { j = fi[k]; v |= (st[j] === stamp ? fv[j] : good[j]); } if (t === NOR) v = ~v; break;
          case NOT: j = fi[s]; v = ~(st[j] === stamp ? fv[j] : good[j]); break;
          case BUFF: j = fi[s]; v = (st[j] === stamp ? fv[j] : good[j]); break;
          default: v = 0; for (k = s; k < e; k++) { j = fi[k]; v ^= (st[j] === stamp ? fv[j] : good[j]); } if (t === XNOR) v = ~v;
        }
        v |= 0;
        if (v !== good[g]) { fv[g] = v; st[g] = stamp; if (isPO[g]) diff |= v ^ good[g]; }
      }
      return diff | 0;
    };
  }

  function ctz(w) { return 31 - Math.clz32(w & -w); }

  /* ---------- random-pattern phase, steppable ---------- */
  function randomRun(c, faults, seed, maxPatterns) {
    var W = Math.ceil(maxPatterns / 32), next = rng(seed), good = new Int32Array(c.n);
    var piWords = new Int32Array(c.piList.length), sim = makeFaultSim(c);
    var detAt = new Int32Array(faults.length).fill(-1), live = [];
    for (var i = 0; i < faults.length; i++) live.push(i);
    var run = { word: 0, W: W, detAt: detAt, detected: 0, live: live, done: false, curve: [] };
    run.step = function (words) {
      var end = Math.min(W, run.word + words);
      for (; run.word < end; run.word++) {
        for (var p = 0; p < piWords.length; p++) piWords[p] = next() | 0;
        goodSimWord(c, piWords, good);
        var keep = [];
        for (var q = 0; q < run.live.length; q++) {
          var fiIdx = run.live[q], d = sim(good, faults[fiIdx]);
          if (d) { detAt[fiIdx] = run.word * 32 + ctz(d); run.detected++; } else keep.push(fiIdx);
        }
        run.live = keep;
      }
      if (run.word >= W) run.done = true;
      return run;
    };
    run.curveAt = function (counts) {   // cumulative coverage at given pattern counts
      var sorted = []; for (var i = 0; i < detAt.length; i++) if (detAt[i] >= 0) sorted.push(detAt[i]);
      sorted.sort(function (a, b) { return a - b; });
      var out = [], j = 0;
      for (var k = 0; k < counts.length; k++) { while (j < sorted.length && sorted[j] < counts[k]) j++; out.push(j / faults.length); }
      return out;
    };
    return run;
  }

  /* ---------- three-valued gate evaluation (0, 1, X=2) ---------- */
  function eval3(t, fi, s, e, vals, ovK, ovV) {
    var k, v, r;
    switch (t) {
      case AND: case NAND: case OR: case NOR: {
        var ctrl = (t === AND || t === NAND) ? 0 : 1, sawX = false, hit = false;
        for (k = s; k < e; k++) { v = (k === ovK) ? ovV : vals[fi[k]]; if (v === ctrl) { hit = true; break; } if (v === X) sawX = true; }
        r = hit ? ctrl : (sawX ? X : 1 - ctrl);
        if (r !== X && (t === NAND || t === NOR)) r = 1 - r;
        return r;
      }
      case NOT: v = (s === ovK) ? ovV : vals[fi[s]]; return v === X ? X : 1 - v;
      case BUFF: return (s === ovK) ? ovV : vals[fi[s]];
      default: {
        r = 0;
        for (k = s; k < e; k++) { v = (k === ovK) ? ovV : vals[fi[k]]; if (v === X) return X; r ^= v; }
        return t === XNOR ? 1 - r : r;
      }
    }
  }

  /* ---------- PODEM ---------- */
  function makePodem(c) {
    var n = c.n, type = c.type, fs = c.fiStart, fi = c.fi;
    var gv = new Int8Array(n), fv = new Int8Array(n), inCone = new Uint8Array(n), xmark = new Int32Array(n), xstamp = 0;
    var assign = new Int8Array(c.piList.length);

    return function podem(f, limit, trace) {
      var site = f.node, cn = cone(c, site), nodes = cn.nodes;
      var res = { status: 'untestable', backtracks: 0, decisions: 0, vector: null, log: trace ? [] : null };
      if (!cn.hasPO) { res.reason = 'no path to any output'; return res; }
      inCone.fill(0); for (var i = 0; i < nodes.length; i++) inCone[nodes[i]] = 1;
      var stemNode = f.pin < 0 ? site : -1, brGate = f.pin < 0 ? -1 : site;
      var brK = f.pin < 0 ? -1 : fs[site] + f.pin, sv = f.sv;
      var lineNode = f.pin < 0 ? site : fi[brK];   // the net whose good value must be !sv
      assign.fill(X);

      function imply() {
        for (var i = 0; i < n; i++) {
          var t = type[i];
          if (t === INPUT) gv[i] = assign[c.piIndex[i]];
          else gv[i] = eval3(t, fi, fs[i], fs[i + 1], gv, -1, 0);
          if (!inCone[i]) fv[i] = gv[i];
          else if (i === stemNode) fv[i] = sv;
          else if (t === INPUT) fv[i] = gv[i];
          else fv[i] = eval3(t, fi, fs[i], fs[i + 1], fv, i === brGate ? brK : -1, sv);
        }
      }
      function detected() {
        for (var q = 0; q < c.poList.length; q++) {
          var p = c.poList[q];
          if (inCone[p] && gv[p] !== X && fv[p] !== X && gv[p] !== fv[p]) return true;
        }
        return false;
      }
      function dFrontier() {
        var D = [];
        for (var q = 0; q < nodes.length; q++) {
          var g = nodes[q]; if (type[g] === INPUT) continue;
          if (gv[g] !== X && fv[g] !== X) continue;
          for (var k = fs[g]; k < fs[g + 1]; k++) {
            var j = fi[k], a = gv[j], b = (k === brK) ? sv : fv[j];
            if (a !== X && b !== X && a !== b) { D.push(g); break; }
          }
        }
        return D;
      }
      function xPath(D) {
        xstamp++;
        var st = D.slice();
        for (var q = 0; q < st.length; q++) xmark[st[q]] = xstamp;
        while (st.length) {
          var v = st.pop();
          if (c.isPO[v]) return true;
          for (var k = c.foStart[v]; k < c.foStart[v + 1]; k++) {
            var g = c.fo[k];
            if (xmark[g] !== xstamp && (gv[g] === X || fv[g] === X)) { xmark[g] = xstamp; st.push(g); }
          }
        }
        return false;
      }
      function backtrace(node, v) {
        while (type[node] !== INPUT) {
          var t = type[node], s = fs[node], e = fs[node + 1], k, j, pick = -1;
          if (t === NAND || t === NOR || t === NOT || t === XNOR) v = 1 - v;
          if (t === NOT || t === BUFF) { pick = fi[s]; }
          else if (t === XOR || t === XNOR) {
            var par = 0;
            for (k = s; k < e; k++) { j = fi[k]; if (pick < 0 && (gv[j] === X || fv[j] === X)) pick = j; else if (gv[j] !== X) par ^= gv[j]; }
            v = v ^ par;
          } else {
            var ctrl = (t === AND || t === NAND) ? 0 : 1, best = 0, CC = v ? c.CC1 : c.CC0;
            var easiest = (v === ctrl);
            for (k = s; k < e; k++) {
              j = fi[k];
              if (gv[j] !== X && fv[j] !== X) continue;
              if (pick < 0 || (easiest ? CC[j] < best : CC[j] > best)) { pick = j; best = CC[j]; }
            }
          }
          if (pick < 0) return null;
          node = pick;
        }
        if (assign[c.piIndex[node]] !== X) return null;
        return [c.piIndex[node], v];
      }

      var stack = [];
      imply();
      for (;;) {
        if (detected()) {
          res.status = 'detected'; res.vector = Int8Array.from(assign);
          return res;
        }
        var fail = false, obj = null, lv = gv[lineNode];
        if (lv === sv) fail = true;
        else if (lv === X) obj = [lineNode, 1 - sv];
        else {
          var D = dFrontier();
          if (!D.length || !xPath(D)) fail = true;
          else {
            var bestG = D[0];
            for (var q = 1; q < D.length; q++) if (c.CO[D[q]] < c.CO[bestG]) bestG = D[q];
            var tg = type[bestG], nc = (tg === AND || tg === NAND) ? 1 : 0;
            for (var k = fs[bestG]; k < fs[bestG + 1]; k++) {
              var j = fi[k];
              if (k !== brK && (gv[j] === X || fv[j] === X)) { obj = [j, nc]; break; }
            }
            if (!obj) fail = true;
          }
        }
        if (!fail) {
          var bt = backtrace(obj[0], obj[1]);
          if (!bt) fail = true;
          else {
            stack.push({ pi: bt[0], v: bt[1], flipped: false });
            assign[bt[0]] = bt[1]; res.decisions++;
            if (trace) res.log.push({ op: 'decide', pi: bt[0], v: bt[1], obj: obj.slice() });
            imply();
            continue;
          }
        }
        // backtrack
        while (stack.length && stack[stack.length - 1].flipped) {
          var top = stack.pop(); assign[top.pi] = X;
          if (trace) res.log.push({ op: 'undo', pi: top.pi });
        }
        if (!stack.length) { res.status = 'untestable'; return res; }
        var tp = stack[stack.length - 1];
        tp.flipped = true; tp.v = 1 - tp.v; assign[tp.pi] = tp.v;
        res.backtracks++;
        if (trace) res.log.push({ op: 'flip', pi: tp.pi, v: tp.v });
        if (res.backtracks > limit) { res.status = 'aborted'; return res; }
        imply();
      }
    };
  }

  /* ---------- deterministic phase: PODEM on what random patterns missed ---------- */
  function atpgRun(c, faults, detAt, seed, limit) {
    var podem = makePodem(c), sim = makeFaultSim(c), next = rng(seed ^ 0x9e3779b9);
    var good = new Int32Array(c.n), piWords = new Int32Array(c.piList.length);
    var status = new Int8Array(faults.length);   // 0 open, 1 detected-random, 2 detected-atpg, 3 untestable, 4 aborted
    for (var i = 0; i < faults.length; i++) if (detAt[i] >= 0) status[i] = 1;
    var targets = []; for (i = 0; i < faults.length; i++) if (!status[i]) targets.push(i);
    var run = { idx: 0, targets: targets, status: status, patterns: 0, careBits: 0, done: !targets.length,
                byAtpg: 0, untestable: 0, aborted: 0, backtracks: 0, careHist: [] };
    run.step = function (budgetMs) {
      var t0 = Date.now();
      while (run.idx < targets.length && Date.now() - t0 < budgetMs) {
        var fIdx = targets[run.idx++];
        if (status[fIdx]) continue;
        var r = podem(faults[fIdx], limit, false);
        run.backtracks += r.backtracks;
        if (r.status === 'untestable') { status[fIdx] = 3; run.untestable++; continue; }
        if (r.status === 'aborted') { status[fIdx] = 4; run.aborted++; continue; }
        var care = 0;
        for (var p = 0; p < piWords.length; p++) {
          var b = r.vector[p];
          if (b === X) b = next() & 1; else care++;
          piWords[p] = b ? -1 : 0;
        }
        run.patterns++; run.careBits += care; run.careHist.push(care);
        goodSimWord(c, piWords, good);
        var hitTarget = false;
        for (var q = 0; q < faults.length; q++) {
          if (status[q] !== 0 && status[q] !== 4) continue;   // aborted faults stay in the fault-sim list
          if (sim(good, faults[q])) {
            if (status[q] === 4) run.aborted--;
            status[q] = 2; run.byAtpg++; if (q === fIdx) hitTarget = true;
          }
        }
        if (!hitTarget) run.mismatch = (run.mismatch || 0) + 1;   // must never happen
      }
      if (run.idx >= targets.length) run.done = true;
      return run;
    };
    return run;
  }

  /* ---------- scalar evaluation with a fault, for small interactive circuits ---------- */
  function evalWithFault(c, piVals, f) {
    var n = c.n, gv = new Int8Array(n), fv = new Int8Array(n);
    var stemNode = f && f.pin < 0 ? f.node : -1, brGate = f && f.pin >= 0 ? f.node : -1;
    var brK = brGate >= 0 ? c.fiStart[brGate] + f.pin : -1, sv = f ? f.sv : 0;
    for (var i = 0; i < n; i++) {
      var t = c.type[i];
      if (t === INPUT) { gv[i] = piVals[c.piIndex[i]]; fv[i] = gv[i]; }
      else {
        gv[i] = eval3(t, c.fi, c.fiStart[i], c.fiStart[i + 1], gv, -1, 0);
        fv[i] = eval3(t, c.fi, c.fiStart[i], c.fiStart[i + 1], fv, i === brGate ? brK : -1, sv);
      }
      if (i === stemNode) fv[i] = sv;
    }
    return { gv: gv, fv: fv };
  }

  var api = {
    parseBench: parseBench, faultList: faultList, faultName: faultName, randomRun: randomRun,
    atpgRun: atpgRun, makePodem: makePodem, makeFaultSim: makeFaultSim, goodSimWord: goodSimWord,
    evalWithFault: evalWithFault, cone: cone, rng: rng, TYPE_NAMES: TYPE_NAMES, X: X
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.ATPG = api;
})(this);
