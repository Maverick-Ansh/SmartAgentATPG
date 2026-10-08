"""Plant bugs in the encoder (and its Stage 3.5 helpers) and check the tests kill every one.

A test suite that never fails proves nothing. Each mutant below is a plausible
wrong way to write the HGAT, applied as a one-line text edit to a COPY of the
prototype in a temp directory (the real src/hgat.py is never touched). A
mutant is killed when the HGAT tests fail on it.

    python scripts/hgat_mutants.py            # -> results/hgat_mutants.md
    python scripts/hgat_mutants.py --semantic # -> results/hgat_mutants_semantic.md

`--semantic` deselects the two tests that compare the layer against a
hand-written reference of the equation. What is left are the behavioural
tests (direction, locality, blocks, symmetries, fault distinctness), so the
second run asks whether THOSE catch the bugs on their own, without help from
a test that would catch almost any edit.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (name, what it breaks, old text, new text). Every old text must occur
# exactly once in its file, so a stale mutant fails loudly, not silently.
# These edit src/hgat.py; STAGE35_MUTANTS below name their own file.
MUTANTS = [
    ("shared-W",
     "JUSTIFY reuses DRIVE's projection: one W for both directions",
     "            self.W[r] = nn.Linear(in_dim, heads * out_dim, bias=False)\n",
     "            self.W[r] = self.W[self.relations[0]] if r != self.relations[0] "
     "else nn.Linear(in_dim, heads * out_dim, bias=False)\n"),
    ("one-adjacency",
     "every relation reads the DRIVE edge set: direction collapsed",
     "            ei = edge_index[r]\n",
     "            ei = edge_index[self.relations[0]]\n"),
    ("undirected",
     "each relation sees the union of both edge sets",
     "            ei = edge_index[r]\n",
     "            ei = torch.cat([edge_index[q] for q in self.relations], 1)\n"),
    ("reversed-messages",
     "messages flow target -> source: DRIVE hears the fan-out",
     "            j, i = ei[0], ei[1]                    # message j -> i\n",
     "            i, j = ei[0], ei[1]\n"),
    ("global-softmax",
     "attention normalised over all edges of the relation, not per target",
     "            alpha = segment_softmax(logit, i, n)   # normalised within (r, target)\n",
     "            alpha = segment_softmax(logit, torch.zeros_like(i), n)\n"),
    ("source-softmax",
     "attention normalised over the edges leaving a node, not entering it",
     "            alpha = segment_softmax(logit, i, n)   # normalised within (r, target)\n",
     "            alpha = segment_softmax(logit, j, n)\n"),
    ("self-message",
     "the message is the target's own state W_r h_i, not the neighbour's",
     "            msg = z[j]                             # [E, H, C]\n",
     "            msg = z[i]\n"),
    ("no-phi",
     "the gate-type pair term is dropped from the logit",
     "                logit = logit + self.phi(pair) @ a_phi.t()\n",
     "                pass\n"),
    ("phi-unordered",
     "phi indexes the pair (t_j, t_i): NAND-reads-PI == PI-read-by-NAND swapped",
     "                pair = node_type[i] * self.num_types + node_type[j]\n",
     "                pair = node_type[j] * self.num_types + node_type[i]\n"),
    ("a-layout",
     "a_r sliced in the wrong order: target and neighbour halves swapped",
     "        return a[:, :c], a[:, c:2 * c], a[:, 2 * c:2 * c + t], a[:, 2 * c + t:]\n",
     "        return a[:, c:2 * c], a[:, :c], a[:, 2 * c:2 * c + t], a[:, 2 * c + t:]\n"),
    ("no-leaky",
     "LeakyReLU removed from the attention logit",
     "            logit = F.leaky_relu(logit, self.negative_slope)\n",
     "            pass\n"),
    ("unstable-softmax",
     "the max shift removed: exp() of a raw logit",
     "    ex = (logits - m.detach()[index]).exp()\n",
     "    ex = logits.exp()\n"),
    ("sum-relations",
     "relations summed into one block instead of concatenated",
     "        return torch.cat(blocks, dim=-1), attention\n",
     "        return torch.cat([sum(blocks)] * len(blocks), dim=-1), attention\n"),
    ("no-activation",
     "sigma dropped: each relation block is linear in its messages",
     "            blocks.append(act(out.reshape(n, hd * c)))\n",
     "            blocks.append(out.reshape(n, hd * c))\n"),
    ("edge-logit-only",
     "edge features enter the logit but not the message",
     "                msg = msg + self.U[r](ea).view(-1, hd, c)\n",
     "                pass\n"),
    ("dropout-in-eval",
     "attention dropout also applied at evaluation time",
     "            alpha = F.dropout(alpha, self.attn_dropout, self.training)\n",
     "            alpha = F.dropout(alpha, self.attn_dropout, True)\n"),
    ("no-residual",
     "the skip path silently dropped",
     "            h = self.norms[b](self.skips[b](h) + m if self.residual else m)\n",
     "            h = self.norms[b](m)\n"),
    ("tie-ignored",
     "tie_relations accepted but ignored",
     "            if tie_relations and shared is not None:\n",
     "            if False:\n"),
]

MUTANTS = [("src/hgat.py",) + m for m in MUTANTS]

# Stage 3.5: the shared-weight encoder, the diagnostics, the new label oracles
# and the probe's cone mask. (file, name, what it breaks, old, new)
STAGE35_MUTANTS = [
    ("src/hgat.py", "shared-not-shared",
     "shared_weights builds K blocks: parameters scale with K, step 0's block reused",
     "        for _ in range(1 if shared_weights else steps):\n",
     "        for _ in range(steps):\n"),
    ("src/hgat.py", "steps-override-ignored",
     "encode(num_steps=K') silently runs the built K",
     "        steps = self.num_steps if num_steps is None else num_steps\n",
     "        steps = self.num_steps\n"),
    ("src/hgat.py", "input-reinjected",
     "the shared loop adds H_0 back at every step (an undocumented input injection)",
     "            h = self.norms[b](self.skips[b](h) + m if self.residual else m)\n",
     "            h = self.norms[b](self.skips[b](h) + m + (hidden[0] if self.shared_weights "
     "else 0) if self.residual else m)\n"),
    ("src/hgat.py", "hidden-records-message",
     "return_hidden records the message, not the state",
     "            hidden.append(h)\n",
     "            hidden.append(m)\n"),
    ("src/hgat.py", "attention-last-step-only",
     "return_attention keeps only the last step",
     "            attention.append(att)\n",
     "            attention = [att]\n"),
    ("src/hgat.py", "injection-ignored",
     "input_injection=True silently runs the plain shared loop",
     "            if self.input_injection:\n",
     "            if False:\n"),
    ("src/hgat.py", "injection-of-previous-state",
     "injection adds H_{k-1} (a doubled skip) instead of H_0",
     "                m = m + hidden[0]\n",
     "                m = m + hidden[-1]\n"),
    ("src/oversmoothing.py", "cosine-keeps-diagonal",
     "mean pairwise cosine counts each row against itself",
     "    return float(((u.sum(0).norm() ** 2) - diag) / (n * (n - 1)))\n",
     "    return float((u.sum(0).norm() ** 2) / (n * n))\n"),
    ("src/oversmoothing.py", "variance-over-features",
     "node variance taken across features instead of across nodes",
     "    return float(h.double().var(dim=0, unbiased=False).mean())\n",
     "    return float(h.double().var(dim=1, unbiased=False).mean())\n"),
    ("src/probes.py", "branch-hops-unshifted",
     "a branch fault's FO hops counted from branch_to, not from the driver",
     "    return {n: d + 1 for n, d in _bfs(fault.branch_to, g.successors).items()}\n",
     "    return _bfs(fault.branch_to, g.successors)\n"),
    ("src/probes.py", "side-hops-no-justify-hop",
     "side-input distance forgets the last JUSTIFY hop back from the reader",
     "            out[u] = min(out[u], d_fo[k] + 1)\n",
     "            out[u] = min(out[u], d_fo[k])\n"),
    ("scripts/hgat_depth_probe.py", "mask-not-applied",
     "the no-cone ablation silently keeps the cone columns",
     "    return IndicatorFaultEncoder(include_cones=False)\n",
     "    return IndicatorFaultEncoder(include_cones=True)\n"),
]

TEST_FILES = ["tests/test_hgat.py", "tests/test_hgat_shared.py", "tests/test_oversmoothing.py",
              "tests/test_cone_ablation.py", "tests/test_probes.py"]

# tests that compare against a hand-written reference implementation
REFERENCE_TESTS = ("not test_layer_is_the_equation and not test_the_equation_holds"
                   " and not hand_written and not test_one_step_works"
                   " and not stage3_stack")


def run(workdir: Path, semantic: bool = False) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "pytest", *TEST_FILES, "-x", "-q",
           "-p", "no:cacheprovider"]
    if semantic:
        cmd += ["-k", REFERENCE_TESTS]
    return subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)


def first_failure(out: str) -> str:
    for line in out.splitlines():
        if line.startswith("FAILED"):
            return line.split("::", 1)[-1].split(" - ")[0]
    return "?"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--semantic", action="store_true",
                    help="deselect the reference-equation tests")
    ap.add_argument("--only", nargs="*", help="run only these mutants (no report written)")
    args = ap.parse_args()
    mutants = MUTANTS + STAGE35_MUTANTS
    if args.only:
        mutants = [m for m in mutants if m[1] in args.only]
    sources = {f: (ROOT / f).read_text(encoding="utf-8") for f in {m[0] for m in mutants}}
    rows, survivors = [], []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "prototype"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(
            "__pycache__", ".pytest_cache", "iscas85", "results", "docs", "ckpt",
            "probe_parts"))
        (work / "circuits" / "iscas85").mkdir()
        for bench in (ROOT / "circuits" / "iscas85").glob("*.bench"):
            shutil.copy(bench, work / "circuits" / "iscas85")

        t0 = time.time()
        clean = run(work, args.semantic)
        print(f"unmutated: rc={clean.returncode} ({time.time() - t0:.0f}s)")
        if clean.returncode != 0:
            print(clean.stdout[-3000:])
            return 1

        for path, name, why, old, new in mutants:
            source = sources[path]
            if source.count(old) != 1:
                raise SystemExit(f"mutant {name}: target text occurs "
                                 f"{source.count(old)} times in {path}")
            target = work / path
            # newline="" keeps LF on Windows, so line-based edits stay exact
            target.write_text(source.replace(old, new), encoding="utf-8", newline="")
            t0 = time.time()
            res = run(work, args.semantic)
            target.write_text(source, encoding="utf-8", newline="")
            killed = res.returncode != 0
            by = first_failure(res.stdout) if killed else "-"
            rows.append((path, name, why, killed, by, time.time() - t0))
            print(f"{'KILLED ' if killed else 'SURVIVED'} {name:24s} by {by}", flush=True)
            if not killed:
                survivors.append(name)

    title = "behavioural tests only" if args.semantic else "full test file"
    lines = [f"# HGAT mutation check: {title}", "",
             "Each mutant is a one-line edit to a copy of the prototype (mostly "
             "`src/hgat.py`); the encoder, diagnostics, ablation and oracle tests ("
             + ", ".join(f"`{t}`" for t in TEST_FILES) + ") must fail on it."
             + (" The two reference-equation tests are deselected (`-k \"" + REFERENCE_TESTS
                + "\"`), so only behavioural tests can kill." if args.semantic else ""), "",
             f"**{len(rows) - len(survivors)} / {len(rows)} killed.**", "",
             "| file | mutant | what it breaks | killed | first failing test |",
             "|---|---|---|---|---|"]
    for path, name, why, killed, by, _ in rows:
        lines.append(f"| `{path}` | `{name}` | {why} | {'yes' if killed else '**NO**'} "
                     f"| `{by}` |")
    if args.only:
        print("\n".join(lines))
        return 1 if survivors else 0
    name = "hgat_mutants_semantic.md" if args.semantic else "hgat_mutants.md"
    (ROOT / "results" / name).write_text("\n".join(lines) + "\n", encoding="utf-8",
                                         newline="")
    print(f"\n{len(rows) - len(survivors)}/{len(rows)} killed")
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())
