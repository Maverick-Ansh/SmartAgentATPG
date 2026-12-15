# SmartAgentATPG

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25236543.svg)](https://doi.org/10.5281/zenodo.25236543)

## SmartPODEM: code and data for the paper

**SmartPODEM: Self-Supervised Circuit Adaptation for Neural-Guided Automatic Test
Pattern Generation.** Ansh Vivek, P Manoj Kumar, Keshav Mohta and Sakthivel R,
School of Electronics Engineering, Vellore Institute of Technology. Corresponding
author: Sakthivel R (rsakthivel@vit.ac.in).

| Path | What it is |
|---|---|
| `paper/ieee_access/` | The paper in IEEE Access format (`.tex` and `.pdf`) |
| `paper/smartpodem.tex` | LaTeX master of the paper (IEEE conference format) |
| `prototype/src/hybrid_podem.py` | SmartPODEM: PODEM whose backtrace is steered by the network's predicted vector. Every reported test is verified by fault simulation |
| `prototype/src/podem.py` | The classical PODEM baseline |
| `prototype/src/hgat.py`, `prototype/src/topo_encoder.py` | The graph encoders |
| `prototype/Stage13.md`, `Stage14.md`, `Stage15_18.md` | Experiment reports behind the paper's results (protocols and verdicts in `prototype/results/stage13` to `stage15_18`) |
| `prototype/circuits/` | ISCAS-85 and the other benchmark netlists used |

Archived on Zenodo: DOI [10.5281/zenodo.25236543](https://doi.org/10.5281/zenodo.25236543) (v1.0.0).

Run the tests with `cd prototype && python -m pytest tests -q` (requirements in
[`prototype/README.md`](prototype/README.md#requirements)). Everything below
describes the earlier survey and the build stages that led to SmartPODEM.

---

Survey paper and proposed architecture for **learning-based Automatic Test
Pattern Generation (ATPG)**.

The paper argues that sixty years of ATPG research — and, critically, all of
the recent machine-learning work built on top of it — has been solving the
same problem: *make the branching decision inside a branch-and-bound search
cheaper*. It then proposes **MARL–HGAT**, an architecture designed to remove
the search rather than accelerate it.

---

## Contents

| Path | What it is |
|---|---|
| `paper/survey_full.tex` / `.pdf` | **Full version**, 10 pages, 43 references (42 conference + 1 journal). Complete history, six-family taxonomy, six flaws, full solution, analysis, open problems. |
| `paper/survey_short.tex` / `.pdf` | **Condensed version**, 8 pages, 31 references (30 conference + 1 journal). Same argument, tighter. |
| `docs/PPO_pipeline_architecture_diagram.pdf` | The original source diagram the proposed solution is expanded from. |
| `refs/refs.bib` | Master bibliography, 43 entries — 42 conference + Roth 1966. Reusable across papers. |
| `refs/manual.bib` | The hand-verified half (pre-1995 IEEE, and ICLR/NeurIPS/ICML — none of which deposit to Crossref). |
| `tools/fetchbib.py` | DOI/title → BibTeX from Crossref, with an automatic conference-vs-arXiv check. |
| `tools/paper.sh` | build / pdflatex / diff / submit / docx. |
| `build.sh` | One-command rebuild of both PDFs. |
| `prototype/` | **Stage 01 of MARL–HGAT, implemented.** Verilog → Yosys → circuit graph → fault-conditioned PyG `HeteroData`. See `prototype/README.md`. |

Both `.tex` files are standalone — no `.bib`, no external images, no
`\input`. Everything (including both figures, drawn in TikZ) lives in the one
file, so you can edit and recompile immediately.

---

## Paper structure

| § | Section | What it does |
|---|---|---|
| I | Introduction | The problem in one sentence; contributions |
| II | The Problem, Built From Scratch | Derives ATPG from nothing: what a fault model is, the three simultaneous conditions (excite / propagate / observe), where the exponent comes from, the five-valued D-algebra |
| III | Fifty-Nine Years of ATPG | History 1966 → 2026: D-algorithm, PODEM, FAN, TOPS, SOCRATES, EST, recursive learning, the SAT turn, EDT, the learning era. Timeline table. |
| IV | Existing Techniques: A Taxonomy | Six families, separated by *what object the method manipulates* |
| V | **The Flaw** | Six structural flaws shared by the current literature |
| VI | Motivation | What a method free of those flaws would need |
| VII | **Proposed Solution: MARL–HGAT** | Full mechanism, equations, build order |
| VIII | Analysis: How This Could Fail | Self-critique at the same severity as §V |
| IX | Conclusion | |

### The six flaws (§V)

1. **Search is accelerated, not replaced.** Every learned method
   (`SmartATPG`, RL-PODEM, FPGNN-ATPG, agentic LLM) puts the model *inside*
   the PODEM/SAT loop. An Amdahl ceiling `S_max = 1/(1-β)` bounds the win, and
   the exponential worst case does not move at all.
2. **Isotropic aggregation destroys Boolean structure.** GCN-family encoders
   average the neighbourhood. But direction *is* semantics (drive vs. justify)
   and controlling ≠ non-controlling. The mean discards exactly what ATPG
   needs.
3. **The fault list is a fixed input.** Nothing ever asks which fault is worth
   attacking next.
4. **The reward is blind to the physics.** Coverage only; IR drop, toggle
   rate and X-tolerance are post-hoc DRC filters.
5. **A six-order-of-magnitude evaluation gap.** ISCAS-85 vs. industrial
   designs of millions of gates.
6. **A learned policy cannot prove a negative** — it cannot prove
   untestability.

### The proposed architecture (§VII)

```
01 REPRESENT  Yosys -> PyG heterogeneous DAG; cone-of-influence truncation;
              hierarchical pooling
02 ENCODE     HGAT: separate learned attention per relation
              (drive = forward/propagation, justify = backward/excitation)
03 ACT        Adversary  : pointer network -> (node, SA0/SA1)
              Detector   : actor MLP -> Straight-Through Gumbel-Softmax
                           -> hard vector in {0,1}^N, still differentiable
                           + action masking from deterministic VLSI rules
04 EVALUATE   Batched GPU logic simulation; Boolean difference; reward
              includes toggle rate and a learned human-preference term
05 LEARN      PPO; gradients travel back through the discrete snap into the
              HGAT attention matrices themselves

BOOTSTRAP     Behavioural cloning on 100k PODEM trajectories (cold-start)
RLHF          Test engineers rank vectors on IR drop / toggle / X-tolerance
```

---

## Building

Requires a LaTeX engine with `IEEEtran`, `newtx`, `tikz`, `booktabs` and
`balance`. [Tectonic](https://tectonic-typesetting.github.io/) fetches all of
these automatically and is the easiest route:

```bash
./build.sh                       # builds both PDFs
tectonic -X compile paper/survey_short.tex    # or just one
```

`pdflatex` works too — run it twice so cross-references settle:

```bash
cd paper && pdflatex survey_short.tex && pdflatex survey_short.tex
```

---

## Workflow

Run these from **Git Bash**, not PowerShell — `latexmk` and `latexdiff` are
Perl scripts and MiKTeX cannot locate a Perl interpreter from PowerShell.

```bash
./tools/paper.sh build    paper/survey_short.tex   # fast build (tectonic)
./tools/paper.sh pdflatex paper/survey_short.tex   # pdflatex + bibtex
./tools/paper.sh diff     v1.tex v2.tex            # marked-up change PDF
./tools/paper.sh submit   paper/survey_full.pdf    # IEEE PDF eXpress prep
./tools/paper.sh docx     paper/survey_short.tex   # .docx for Word markup
```

`diff` is the one worth knowing: it produces a PDF with additions underlined
in blue and deletions struck through in red, with change bars in the margin —
what you hand a supervisor who asks what changed between drafts.

### Keeping the reference rule enforced

```bash
python tools/fetchbib.py search "smartatpg graph convolutional"  # find it
python tools/fetchbib.py add refs/refs.bib 10.1145/3649329.3656526 li2024smartatpg
python tools/fetchbib.py audit refs/refs.bib                      # check all
```

`audit` re-queries Crossref for every entry that has a DOI and reports its
`type`. Current state:

```
43 entries, 1 not conference papers.
  roth1966   WARN  @article, no DOI - journal reference, verify by hand
```

That one warning is the intended, documented exception. Two traps the tool
handles because they came up for real:

- **arXiv DOIs (`10.48550/*`) are registered at DataCite, not Crossref**, so a
  plain lookup 404s rather than telling you it's a preprint. `fetchbib.py`
  rejects them up front.
- **Title search alone is not safe.** Searching for `rajski2002` returned the
  *IEEE Design & Test* journal version, not the ITC 2002 conference paper.
  The type check caught it. Pin anything important by DOI.

## References

Both versions cite **30+ peer-reviewed conference papers** — DAC, ITC, ICCAD,
FTCS, DATE, ATS, GLSVLSI, ISCAS, SAT, ICLR, ICML, NeurIPS, WWW. No arXiv
preprints.

The one exception is `[1]`, Roth's 1966 D-algorithm paper, which appeared in
*IBM Journal of Research and Development* and has no conference version. It is
the founding paper of the field and cannot be omitted from a survey; every
other reference is a conference publication.

---

## Implementation

`prototype/` is Stage 01 (**Represent**) of the pipeline in §VII, built on c17
and validated on all eleven ISCAS-85 circuits:

```
Verilog -> Yosys -> JSON netlist -> CircuitGraph -> DRIVE/JUSTIFY relations
        -> fault conditioning -> PyG HeteroData
```

No neural network, no PPO, no adversary. The deliverable is the structured
object `HeteroData(G, fault)` that the HGAT of §VII-B consumes, plus the
fan-in / fan-out cones the cone-of-influence truncation needs. It accepts any
combinational Yosys JSON, including word-level cells, which it splits per bit.
674 tests, including exhaustive equivalence of the graph against the source
Verilog under five synthesis flows, and an ISCAS-85 sweep (55 graphs, up to
4,496 nodes) checked against the `.bench` files at every named internal net.

```bash
cd prototype
python inspect_graph.py                       # canonical c17, fault G16 SA0
python scripts/iscas85_sweep.py               # all of ISCAS-85
python -m pytest tests -q
```

---

## Status

Survey paper: **drafted, not submitted.** MARL–HGAT: Stage 01 (represent)
**implemented and validated**; Stages 02 (encode) and 03 (act) **proposed, not
yet implemented** — §VIII states plainly which claims are hypotheses and what
the evaluation protocol will be.
