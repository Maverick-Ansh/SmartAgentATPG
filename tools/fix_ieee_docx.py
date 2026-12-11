"""fix_ieee_docx.py - bring the Word version of the normal (IEEE conference
format) paper in line with the LaTeX master after the 2026-12-11 format fixes.

  python tools/fix_ieee_docx.py paper/smartpodem.tex IN.docx OUT.docx

  1. abstract = the master's abstract (249 words, no math: IEEE rule <= 250)
  2. index terms = the master's, alphabetical
  3. PODEM, SAT and SCOAP defined at their first use in the body
Every replacement must hit exactly once, or the script stops.
"""
import re
import sys
from docx import Document

tex_path, src, dst = sys.argv[1:4]
tex = open(tex_path, encoding="utf8").read()


def plain(s):
    s = s[s.index("\n") + 1:] if s.startswith("\n") else s
    s = s.replace("\\%", "%").replace("'", "’")
    assert "\\" not in s and "$" not in s, s
    return " ".join(s.split())


abstract = plain(tex[tex.index("\\begin{abstract}") + 16:tex.index("\\end{abstract}")])
keywords = plain(tex[tex.index("\\begin{IEEEkeywords}") + 20:tex.index("\\end{IEEEkeywords}")])
assert 150 <= len(abstract.split()) <= 250

doc = Document(src)
paras = doc.paragraphs


def head_para(label):
    hits = [p for p in paras if p.text.startswith(label + "—")]
    assert len(hits) == 1, label
    p = hits[0]
    assert p.runs[0].text == label, p.runs[0].text
    return p


def set_body(p, text):
    """keep run 0 (the bold italic label), put the text in run 1, drop the rest"""
    p.runs[1].text = "—" + text
    for r in p.runs[2:]:
        r._r.getparent().remove(r._r)


set_body(head_para("Abstract"), abstract)
set_body(head_para("Index Terms"), keywords)

for old, new in [
        ("PODEM [3] is the best known",
         "Path-oriented decision making (PODEM) [3] is the best known"),
        ("and SAT-based ATPG [7]",
         "and ATPG based on Boolean satisfiability (SAT) [7]"),
        ("SCOAP [18] gives a better measure",
         "The Sandia controllability/observability analysis program (SCOAP) [18] "
         "gives a better measure")]:
    if any(new in p.text for p in paras):      # already fixed: run is idempotent
        continue
    runs = [r for p in paras for r in p.runs if old in r.text]
    assert len(runs) == 1, (old, len(runs))
    runs[0].text = runs[0].text.replace(old, new)

# layout: the shorter abstract pulls the text up, and Fig. 2 (a tall inline
# picture) no longer fits under the Pre-Search paragraph, leaving a gap in the
# left column of page 4. Put Fig. 2 and its caption right after the paragraph
# that introduces it ("Fig. 2 shows the flow.").
cap = [p for p in paras if p.text.startswith("Fig. 2. The SmartPODEM flow")]
assert len(cap) == 1
cap = cap[0]._p
img = cap.getprevious()
assert img.xpath(".//*[local-name()='drawing']"), "picture paragraph not found"
anchor = [p for p in paras if p.text.startswith("Fig. 2 shows the flow.")]
assert len(anchor) == 1
anchor[0]._p.addnext(img)
img.addnext(cap)

# the same then happens to Fig. 3 at the end of that column: put it after the
# first paragraph of the Steered Backtrace section, where it has room.
cap = [p for p in paras if p.text.startswith("Fig. 3. The steered backtrace")]
assert len(cap) == 1
cap = cap[0]._p
img = cap.getprevious()
assert img.xpath(".//*[local-name()='drawing']"), "picture paragraph not found"
anchor = [p for p in paras if p.text.startswith("If pre-search fails, we simulate")]
assert len(anchor) == 1
anchor[0]._p.addnext(img)
img.addnext(cap)

doc.save(dst)
print("abstract words:", len(abstract.split()))
print("index terms:", keywords)
