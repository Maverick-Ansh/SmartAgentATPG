"""Stage 5 control: is the PPO gain the exact reward, or just more fine-tuning?

    python scripts/stage5_sl_control.py --seed 0

Continues model F (seed s) with F's OWN objective, care-bit BCE against the
PODEM cube + 0.1 x the soft-simulation surrogate (CPU, one circuit per step,
exactly Stage 4.5's F recipe), and matches PPO on everything else:
  * the same start (F seed s, loaded strictly) and the same KL-to-F anchor (0.1)
  * the same optimiser and learning rate (Adam, 3e-5, gradient clip 1.0)
  * the same number of policy updates on the same minibatch size: PPO made
    4 epochs x 2 minibatches of 32 faults on 390 iterations (10 critic-only),
    3,120 updates; here 3,200 updates of 32 training faults
  * the same validation path (`stage5_ppo.stochastic_eval`, every 200 updates
    ~ every 25 PPO iterations) and the same selection (`select_best`, validation only)
Only the objective differs: imitation + surrogate here, exact-reward policy
gradient in PPO. Writes results/stage5/slcontrol_s<seed>.json and the two
selected checkpoints in the PPO checkpoint format.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.ppo_atpg import ExactReward, PPOPolicy, per_example, per_pi_kl, select_best, set_seed  # noqa: E402
from src.vector_data import collate  # noqa: E402
from src.vector_policy import vector_loss  # noqa: E402
from stage45_train import Surrogate, fwd, prand_table  # noqa: E402
from stage4_train import DATA, load_data  # noqa: E402
from stage5_ppo import (BUILD, F_DIR, F_RUN, OUT, SIZES, load_f, md5, save_ckpt,  # noqa: E402
                        stochastic_eval, val_row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--surrogate", type=float, default=0.1)
    ap.add_argument("--kl-ref", type=float, default=0.1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-samples", type=int, default=16)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    set_seed(a.seed)
    from stage4_build import HELDOUT_CIRCUITS
    circuits, train, val, test, heldout_sets, _ = load_data([c for c in HELDOUT_CIRCUITS
                                                             if (DATA / f"{c}.pt").exists()])
    sizes = dict(train=len(train), val=len(val), test_fault=len(test),
                 **{k: len(v) for k, v in heldout_sets.items()})
    assert sizes == SIZES, sizes
    dev = torch.device(a.device)
    cdev = {c: ct.to(dev) for c, ct in circuits.items()}
    s_cols = circuits["c17"].x_struct.size(1)
    in_dim = s_cols + train[0].fault_x.size(1)
    init_path = F_DIR / f"{F_RUN}_s{a.seed}.pt"
    init_md5 = md5(init_path)
    policy, ck = load_f(init_path, in_dim, dev)
    ref = copy.deepcopy(policy).eval().requires_grad_(False)
    model = PPOPolicy(policy, site_col=s_cols).to(dev)        # critic unused: checkpoint format only
    opt = torch.optim.Adam(policy.parameters(), lr=a.lr)
    sur = Surrogate(cdev, dev, "cpu", one_circuit=True)
    reward = ExactReward(circuits)
    prand = prand_table(circuits, {"val": val})
    rng = random.Random(4000 + a.seed)
    run = f"slcontrol_{a.steps}_s{a.seed}"
    ckdir = BUILD / "ckpt" / run
    print(f"{run}: init {init_path.name} md5 {init_md5}", flush=True)

    def evaluate(it):
        s = stochastic_eval(model, ref, val, cdev, dev, reward, a.eval_samples, prand=prand)
        row = val_row(it, s)
        print("VAL", json.dumps(row), flush=True)
        save_ckpt(ckdir / f"iter_{it:04d}.pt", model, a, it, init_path, init_md5)
        return row

    hist, log = [evaluate(0)], []
    t0 = time.time()
    for step in range(1, a.steps + 1):
        policy.eval()                                     # no dropout anywhere; same mode as PPO
        items = [train[rng.randrange(len(train))] for _ in range(a.batch)]
        b = collate(items, cdev, policy.relations, dev)
        z = fwd(policy, b)
        sup = vector_loss(z, b["target"], b["pi_graph"], b["num_graphs"], care=b["care"])
        sl, _ = sur(z, b, items)
        with torch.no_grad():
            zr = fwd(ref, b)
        kl = per_example(per_pi_kl(z, zr), b["pi_graph"], b["num_graphs"]).mean()
        loss = sup + a.surrogate * sl + a.kl_ref * kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), a.max_grad_norm)
        opt.step()
        log.append(dict(step=step, loss=float(loss), sup=float(sup), sur=float(sl), kl=float(kl), grad_norm=float(gn)))
        if step % a.eval_every == 0 or step == a.steps:
            row = evaluate(step)
            row["minutes"] = round((time.time() - t0) / 60, 2)
            hist.append(row)
    train_minutes = (time.time() - t0) / 60
    sel = {}
    for name, key, tie in (("bestdet", "val_det", "val_sample_det"), ("bestsample", "val_sample_det", "val_det")):
        h = select_best(hist, key, tie)
        dst = OUT / "ckpt" / f"{run}_{name}.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ckdir / f"iter_{h['iter']:04d}.pt").read_bytes())
        sel[name] = dict(h, path=str(dst.relative_to(ROOT)))
    assert md5(init_path) == init_md5
    (OUT / f"{run}.json").write_text(json.dumps(dict(
        run=run, args=vars(a), init_ckpt=str(init_path.relative_to(ROOT)), init_md5=init_md5,
        history=hist, steps=log[::10], selected=sel, train_minutes=train_minutes), indent=1))
    print("SELECT", json.dumps({k: v["iter"] for k, v in sel.items()}), flush=True)
    print("TRAIN_DONE", run, f"{train_minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
