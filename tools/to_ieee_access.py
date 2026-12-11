"""to_ieee_access.py - build the IEEE Access version of SmartPODEM from the
IEEEtran conference master (paper/smartpodem.tex).

What changes, and why (IEEE Access template 2026-05-13 + author guidelines):
  - class ieeeaccess, its own Times/Formata fonts (no newtx)
  - Access title block: \\history, \\doi, uppercase authors, \\address,
    \\corresp, \\markboth running head
  - abstract cut to 150-250 words, one paragraph, no math, no citations
  - index terms in alphabetical order
  - figures included as the vector PDFs made by tools/render_figs.py
  - an Acknowledgment section (AI-use disclosure is mandatory at IEEE)
  - author biographies after the references (required at submission)

  python tools/to_ieee_access.py paper/smartpodem.tex FIGDIR OUTDIR
"""
import re
import sys
from pathlib import Path

src, figdir, outdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
tex = src.read_text(encoding="utf8")

body = tex[tex.index("\\section{Introduction}"):tex.index("\\balance")]
bib = tex[tex.index("\\begin{thebibliography}"):tex.index("\\end{thebibliography}")
          + len("\\end{thebibliography}")]

# figures: TikZ -> the rendered vector PDFs (same drawings, same fonts)
pics = re.findall(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", body, re.S)
assert len(pics) == 4, len(pics)
WIDTH = {1: "[width=\\columnwidth]", 2: "", 3: "", 4: "[width=\\columnwidth]"}
for i, p in enumerate(pics, 1):
    body = body.replace(p, f"\\includegraphics{WIDTH[i]}{{fig{i}.pdf}}", 1)

# Access rule: define every acronym at its first use in the body
for old, new in [
        ("PODEM \\cite{goel1980} is the best known",
         "Path-oriented decision making (PODEM) \\cite{goel1980} is the best known"),
        ("and SAT-based ATPG \\cite{larrabee1989",
         "and ATPG based on Boolean satisfiability (SAT) \\cite{larrabee1989"),
        ("SCOAP \\cite{goldstein1979} gives a better measure",
         "The Sandia controllability/observability analysis program (SCOAP)\n"
         "\\cite{goldstein1979} gives a better measure")]:
    assert body.count(old) == 1, old
    body = body.replace(old, new)

# drop-cap on the first paragraph, as the Access template does
first = "Every chip that leaves a factory may carry defects."
assert body.count(first) == 1
body = body.replace(first, "\\PARstart{E}{very} chip that leaves a factory may carry defects.")

bib = bib.replace("\\footnotesize\n", "")

# Table 4 (tab:dev) is 9 pt wider than the Access column (85.29 mm): scale it
i = body.index("\\label{tab:dev}")
a = body.index("\\begin{tabular}", i)
b = body.index("\\end{tabular}", a) + len("\\end{tabular}")
body = body[:a] + "\\resizebox{\\columnwidth}{!}{%\n" + body[a:b] + "}" + body[b:]

ABSTRACT = r"""Manufactured chips can contain defects, so each chip is tested.
Automatic test pattern generation finds input patterns that expose these
defects. The classic path-oriented decision making (PODEM) search sets inputs
one by one and backtracks at dead ends, so it can give up on hard faults. We ask whether a graph neural network can make this search
succeed more often without changing its answers. Our network reads a circuit
and a target fault and proposes one complete input vector. On unseen circuits
this vector alone detects only 38\% to 44\% of faults, so we use it as a guide.
SmartPODEM combines three ideas. A cheap PODEM run with a 10-backtrack limit
settles most faults. On the hard faults that remain, the network's vector
steers the backtrace of PODEM, and every answer stays exact because PODEM still
explores every branch. Finally, the network is fine-tuned on each new circuit
with test cubes the cheap run already found, so the circuit supplies
its own labels. On circuits seen in training, SmartPODEM raises fault coverage
from 92.59\% to 99.64\%, loses no fault, and runs in 0.92 times the time of
PODEM. On 23 unseen circuits with 281,188 faults, adapted SmartPODEM detects
more hard faults than a matched classical flow in each of three adaptation
seeds, and on four new designs of up to 50,281 nodes it confirms two
pre-registered hypotheses. Without adaptation the network gives no gain on new
circuits. The adapted flow costs 1.5 to 1.7 times the classical run time."""
words = len(re.sub(r"\\%", "%", ABSTRACT).split())
assert 150 <= words <= 250, words

KEYWORDS = ("Automatic test pattern generation, graph neural networks, PODEM, SCOAP, "
            "self-supervised learning, stuck-at faults, test-time adaptation")
kw = [k.strip().lower() for k in KEYWORDS.split(",")]
assert kw == sorted(kw), kw

HEAD = r"""\documentclass{ieeeaccess}
\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{textcomp}
\usepackage{booktabs}
\usepackage{array}
\usepackage{xcolor}

% method names: uppercase at a smaller size (the Access Times has no small caps)
\newcommand{\sm}[1]{{\footnotesize\MakeUppercase{#1}}}
\newcommand{\pv}[2]{$#1{\times}10^{#2}$}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcommand{\fillin}[1]{\textcolor{red}{[#1]}}

\begin{document}
\history{Date of publication xxxx 00, 0000, date of current version xxxx 00, 0000.}
\doi{10.1109/ACCESS.2026.DOI}

\title{SmartPODEM: Self-Supervised Circuit Adaptation for Neural-Guided
Automatic Test Pattern Generation}
\author{\uppercase{Ansh Vivek}\authorrefmark{1},
\uppercase{P Manoj Kumar}\authorrefmark{1},
\uppercase{Keshav Mohta}\authorrefmark{1}, AND
\uppercase{Sakthivel R}\authorrefmark{1}}

\address[1]{School of Electronics Engineering, Vellore Institute of Technology,
Vellore 632014, India (e-mail: ansh.vivek2024@vitstudent.ac.in,
pragallapati.manoj2024@vitstudent.ac.in, keshav.mohta2024@vitstudent.ac.in,
rsakthivel@vit.ac.in)}

\markboth
{Vivek \headeretal: SmartPODEM: Self-Supervised Circuit Adaptation for Neural-Guided ATPG}
{Vivek \headeretal: SmartPODEM: Self-Supervised Circuit Adaptation for Neural-Guided ATPG}

\corresp{Corresponding author: Ansh Vivek (e-mail: ansh.vivek2024@vitstudent.ac.in).}

\begin{abstract}
""" + ABSTRACT + r"""
\end{abstract}

\begin{keywords}
""" + KEYWORDS + r""".
\end{keywords}

\titlepgskip=-21pt

\maketitle

"""

TAIL = r"""
\section*{Acknowledgment}
The experiments ran on free cloud machines with two NVIDIA T4 GPUs.
\fillin{AI-use disclosure, required by IEEE. Edit to match what was actually
done, for example:} The authors used Claude (Anthropic), an AI assistant, to help
write and edit the text of all sections, draw the figures and write parts of the
experiment code. The authors checked every result, number and reference and take
full responsibility for the content.

""" + bib + r"""

\begin{IEEEbiographynophoto}{Ansh Vivek}
is pursuing the B.Tech. degree in VLSI design and technology at the School of
Electronics Engineering, Vellore Institute of Technology, Vellore, India, which
began in 2024. Research interests include VLSI testing, automatic test pattern generation
and machine learning for electronic design automation.
\end{IEEEbiographynophoto}

\begin{IEEEbiographynophoto}{P Manoj Kumar}
is pursuing the B.Tech. degree in VLSI design and technology at the School of
Electronics Engineering, Vellore Institute of Technology, Vellore, India, which
began in 2024. Research interests include VLSI testing, automatic test pattern generation
and machine learning for electronic design automation.
\end{IEEEbiographynophoto}

\begin{IEEEbiographynophoto}{Keshav Mohta}
is pursuing the B.Tech. degree in VLSI design and technology at the School of
Electronics Engineering, Vellore Institute of Technology, Vellore, India, which
began in 2024. Research interests include VLSI testing, automatic test pattern generation
and machine learning for electronic design automation.
\end{IEEEbiographynophoto}

\begin{IEEEbiographynophoto}{Sakthivel R}
is with the School of Electronics Engineering, Vellore Institute of Technology,
Vellore, India. \fillin{Degrees with year and institution, present position,
research interests. To be written by Sakthivel R.}
\end{IEEEbiographynophoto}

\EOD

\end{document}
"""

out = outdir / "SmartPODEM_IEEE_Access.tex"
out.write_text(HEAD + body + TAIL, encoding="utf8", newline="\n")
print("abstract words:", words)
print("wrote", out)
