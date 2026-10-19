"""Symmetry probe: do structurally identical PIs get identical embeddings, and does that block detection?

For each held-out fault (techmap, the project's 2,459) and a checkpoint:
  * PI embeddings H[is_pi] from the encoder; PIs whose embeddings are equal (to 1e-5)
    form a "tie group". The head is a function of the embedding only, so a tie group
    ALWAYS gets one bit value: any test that needs two tied PIs to differ is unreachable.
  * det: the deterministic vector detects (checked against the committed det_bits).
  * cube_split: PODEM's cube assigns different care values inside one tie group.
  * miss + one flip of a tied PI detects (a "symmetry-break" near miss).
  * tie-respecting random vectors vs plain random vectors: detection rate (64 each).
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from hgat_sweep import load  # noqa
from src.vector_data import circuit_tensors, collate  # noqa
from src.simulate import detect_lanes  # noqa
import stage6_train as s6  # noqa

HELD = ["c2670", "c3540", "c5315", "c7552", "c6288"]
ckpt = Path(sys.argv[1])
which = sys.argv[2] if len(sys.argv) > 2 else "best"
out = Path(sys.argv[3])
TOL = 1e-5

ck = torch.load(ckpt, map_location="cpu", weights_only=False)
a = ck["args"]
circuits, sets = {}, {}
for c in HELD:
    g = load(c, "techmap", ROOT / "build" / "iscas85")
    circuits[c] = circuit_tensors(g)
    exs = torch.load(ROOT / "build" / "stage4" / f"{c}.pt", weights_only=False)["examples"]
    sets[c] = [e for e in exs if e.status == "detected"]
in_dim = circuits[HELD[0]].x_struct.size(1) + sets[HELD[0]][0].fault_x.size(1)
if which == "best":
    pol = s6.load_policy(ckpt, in_dim, "cpu")
else:
    pol = s6.make_policy(s6.encoder_of(a), a.get("head", "independent"), in_dim, a.get("seed", 0))
    pol.load_state_dict(ck["current"], strict=True)
    pol.eval()
enc = pol.encoder

rng = random.Random(0)
rows = []
with torch.no_grad():
    for c in HELD:
        ct = circuits[c]
        items = sets[c]
        for i in range(0, len(items), 16):
            chunk = items[i:i + 16]
            b = collate(chunk, circuits, pol.relations, "cpu")
            h = enc.encode(b["x"], b["node_type"], b["edge_index"])
            hp = h[b["is_pi"]]
            logits = pol.head(hp) if hasattr(pol, "head") else None
            counts = torch.bincount(b["pi_graph"], minlength=len(chunk)).tolist()
            for ex, H, L in zip(chunk, torch.split(hp, counts), torch.split(logits, counts)):
                P = H.size(0)
                # tie groups: exact-equal embeddings (to TOL)
                key = torch.round(H / TOL).long()
                groups = defaultdict(list)
                for j in range(P):
                    groups[tuple(key[j].tolist())].append(j)
                gl = [g for g in groups.values()]
                gid = [0] * P
                for k, g in enumerate(gl):
                    for j in g:
                        gid[j] = k
                tied = [len(gl[gid[j]]) > 1 for j in range(P)]
                v = (torch.sigmoid(L) >= 0.5).long().tolist()
                # cube split inside a tie group
                care, tgt = ex.care.tolist(), ex.target.tolist()
                need = defaultdict(set)
                for j in range(P):
                    if care[j]:
                        need[gid[j]].add(tgt[j])
                cube_split = any(len(s) > 1 for s in need.values())
                # deterministic + all single flips + tie-respecting/plain random vectors
                vecs = [v]
                flips = list(range(P))
                for j in flips:
                    w = list(v); w[j] ^= 1; vecs.append(w)
                R = 64
                for _ in range(R):
                    vecs.append([rng.randint(0, 1) for _ in range(P)])
                for _ in range(R):
                    gv = [rng.randint(0, 1) for _ in range(len(gl))]
                    vecs.append([gv[gid[j]] for j in range(P)])
                det, _ = detect_lanes(ct.graph, [ex.fault] * len(vecs), vecs)
                d0 = det[0]
                fl = det[1:1 + P]
                rnd = det[1 + P:1 + P + R]
                tie_rnd = det[1 + P + R:]
                rows.append(dict(
                    circuit=c, det=d0, P=P, groups=len(gl),
                    tied_pis=sum(tied), max_group=max(len(g) for g in gl),
                    cube_split=cube_split,
                    flip_any=any(fl), flip_tied=any(fl[j] for j in range(P) if tied[j]),
                    flip_untied=any(fl[j] for j in range(P) if not tied[j]),
                    rnd=sum(rnd) / R, tie_rnd=sum(tie_rnd) / R))
        print(c, "done", flush=True)

out.write_text(json.dumps(dict(ckpt=str(ckpt), which=which, rows=rows)))
by = defaultdict(list)
for r in rows:
    by[r["circuit"]].append(r)
by["ALL"] = rows
for c, rs in by.items():
    n = len(rs)
    miss = [r for r in rs if not r["det"]]
    m = max(1, len(miss))
    print(f"{c:6s} n={n} det={100*sum(r['det'] for r in rs)/n:.1f} "
          f"tiedPI%={100*sum(r['tied_pis'] for r in rs)/sum(r['P'] for r in rs):.1f} "
          f"groups/P={sum(r['groups'] for r in rs)/sum(r['P'] for r in rs):.2f} "
          f"cube_split%={100*sum(r['cube_split'] for r in rs)/n:.1f} "
          f"miss_cube_split%={100*sum(r['cube_split'] for r in miss)/m:.1f} "
          f"miss_fix_by_tied_flip%={100*sum(r['flip_tied'] for r in miss)/m:.1f} "
          f"miss_fix_only_by_tied%={100*sum(r['flip_tied'] and not r['flip_untied'] for r in miss)/m:.1f} "
          f"rnd={100*sum(r['rnd'] for r in rs)/n:.1f} tie_rnd={100*sum(r['tie_rnd'] for r in rs)/n:.1f}")
