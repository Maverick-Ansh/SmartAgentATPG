"""Plant bugs in src/hgat.py and check that tests/test_hgat.py kills every one.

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
# exactly once in src/hgat.py, so a stale mutant fails loudly, not silently.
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
     "            h = self.norms[k](self.skips[k](h) + m if self.residual else m)\n",
     "            h = self.norms[k](m)\n"),
    ("tie-ignored",
     "tie_relations accepted but ignored",
     "            if tie_relations and shared is not None:\n",
     "            if False:\n"),
]


REFERENCE_TESTS = "not test_layer_is_the_equation and not test_the_equation_holds"


def run(workdir: Path, semantic: bool = False) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "pytest", "tests/test_hgat.py", "-x", "-q",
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
    args = ap.parse_args()
    source = (ROOT / "src" / "hgat.py").read_text()
    rows, survivors = [], []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "prototype"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(
            "__pycache__", ".pytest_cache", "iscas85", "results", "docs"))
        (work / "circuits" / "iscas85").mkdir()
        shutil.copy(ROOT / "circuits" / "iscas85" / "c432.bench",
                    work / "circuits" / "iscas85")
        target = work / "src" / "hgat.py"

        t0 = time.time()
        clean = run(work, args.semantic)
        print(f"unmutated: rc={clean.returncode} ({time.time() - t0:.0f}s)")
        if clean.returncode != 0:
            print(clean.stdout[-3000:])
            return 1

        for name, why, old, new in MUTANTS:
            if source.count(old) != 1:
                raise SystemExit(f"mutant {name}: target text occurs "
                                 f"{source.count(old)} times in src/hgat.py")
            # newline="" keeps LF on Windows, so line-based edits stay exact
            target.write_text(source.replace(old, new), newline="")
            t0 = time.time()
            res = run(work, args.semantic)
            killed = res.returncode != 0
            by = first_failure(res.stdout) if killed else "-"
            rows.append((name, why, killed, by, time.time() - t0))
            print(f"{'KILLED ' if killed else 'SURVIVED'} {name:18s} by {by}")
            if not killed:
                survivors.append(name)
        target.write_text(source, newline="")

    title = "behavioural tests only" if args.semantic else "full test file"
    lines = [f"# HGAT mutation check: {title}", "",
             "Each mutant is a one-line edit to a copy of `src/hgat.py`; "
             "`tests/test_hgat.py` must fail on it."
             + (" The two reference-equation tests are deselected (`-k \"" + REFERENCE_TESTS
                + "\"`), so only behavioural tests can kill." if args.semantic else ""), "",
             f"**{len(rows) - len(survivors)} / {len(rows)} killed.**", "",
             "| mutant | what it breaks | killed | first failing test |",
             "|---|---|---|---|"]
    for name, why, killed, by, _ in rows:
        lines.append(f"| `{name}` | {why} | {'yes' if killed else '**NO**'} | `{by}` |")
    name = "hgat_mutants_semantic.md" if args.semantic else "hgat_mutants.md"
    (ROOT / "results" / name).write_text("\n".join(lines) + "\n", encoding="utf-8",
                                         newline="")
    print(f"\n{len(rows) - len(survivors)}/{len(rows)} killed")
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())
