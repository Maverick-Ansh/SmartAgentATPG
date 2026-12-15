"""Write the submission guide and the IEEE Access cover letter (.docx).
python make_docs.py OUTDIR COURSE_DIR
Style: simple English, no em dashes, no semicolons."""
import sys
from pathlib import Path
from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

out, course = Path(sys.argv[1]), sys.argv[2]
LETTER_DATE = "15 December 2026"   # cover letter date = the day of submission
CORR_NAME, CORR_MAIL = "Sakthivel R", "rsakthivel@vit.ac.in"   # corresponding author
RED = RGBColor(0xC0, 0x00, 0x00)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
AMBER = RGBColor(0xB2, 0x6A, 0x00)


def base_doc():
    d = Document()
    st = d.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    for s in d.sections:
        s.left_margin = s.right_margin = Cm(2.2)
        s.top_margin = s.bottom_margin = Cm(2.0)
    return d


def para(d, parts, style=None, space_after=4):
    """parts: str or list of (text, dict(bold/italic/color))"""
    p = d.add_paragraph(style=style)
    if isinstance(parts, str):
        parts = [(parts, {})]
    for text, f in parts:
        r = p.add_run(text)
        r.bold = f.get("bold")
        r.italic = f.get("italic")
        if "color" in f:
            r.font.color.rgb = f["color"]
        if "mono" in f:
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
    p.paragraph_format.space_after = Pt(space_after)
    return p


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def table(d, header, rows, widths, status_col=None):
    t = d.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(9.5)
        shade(c, "DCE6F2")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(v)
            r.font.size = Pt(9.5)
            if status_col is not None and i == status_col:
                r.bold = True
                r.font.color.rgb = (GREEN if v.startswith("Yes") else
                                    RED if v.startswith("No") else AMBER)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    d.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def bullets(d, items, style="List Bullet"):
    for it in items:
        para(d, it, style=style, space_after=2)


# ---------------------------------------------------------------- guide
g = base_doc()
g.add_heading("SmartPODEM: journal submission guide", 0)
para(g, [("Paper: ", {"bold": True}),
         ("SmartPODEM: Self-Supervised Circuit Adaptation for Neural-Guided "
          "Automatic Test Pattern Generation", {"italic": True})])
para(g, [("Authors: ", {"bold": True}),
         ("Ansh Vivek, P Manoj Kumar, Keshav Mohta, Sakthivel R "
          "(School of Electronics Engineering, VIT Vellore)", {})])
para(g, [("Prepared: ", {"bold": True}), (LETTER_DATE + ". Fees and rules "
          "change, so check the journal pages again on the day you submit.", {})])
para(g, [("Short answer: ", {"bold": True}),
         ("submit to IEEE Access first. The upload-ready files are in "
          "01_IEEE_Access_Upload. The paper has no red text left. Before uploading, "
          "do the to-do list in Section 4.", {})])

g.add_heading("1. What is in this folder", 1)
table(g, ["Folder / file", "What it is"], [
    ["00_READ_ME_FIRST_Submission_Guide", "This guide (.docx and .pdf)."],
    ["01_IEEE_Access_Upload/SmartPODEM_IEEE_Access.pdf",
     "The paper in the official IEEE Access format. 10 pages. Upload this as the manuscript PDF."],
    ["01_IEEE_Access_Upload/SmartPODEM_IEEE_Access_LaTeX_source.zip",
     "The LaTeX source for that PDF (paper, 4 figure PDFs, author photos, IEEE Access "
     "class and fonts). "
     "Upload this as the source file. It compiles on its own with pdfLaTeX."],
    ["01_IEEE_Access_Upload/LaTeX_source/",
     "The same files unzipped. Edit SmartPODEM_IEEE_Access.tex here, then rebuild "
     "the PDF and the zip."],
    ["01_IEEE_Access_Upload/Cover_Letter_IEEE_Access.docx",
     "Cover letter, dated " + LETTER_DATE + ", from the corresponding author "
     + CORR_NAME + ". Upload it with the paper."],
    ["02_Figures/", "Figs. 1 to 4 as vector PDF and 600 dpi PNG. IEEE may ask for "
     "separate figure files after acceptance."],
    ["03_IEEE_Paper_Normal_Format/", "The normal paper in the IEEE conference format, "
     "as before but with the fixes in Section 3. SmartPODEM_IEEE_Paper.docx and its PDF "
     "(9 pages), plus LaTeX/ with the source and its PDF (10 pages). Use this wherever a "
     "normal IEEE paper is asked for. For IEEE Access, upload the files in 01."],
    ["04_Official_IEEE_Access_Templates/", "The official IEEE Access LaTeX template "
     "(13 May 2026) and Word template, downloaded from the IEEE Access site."],
    ["Code, data, simulation results", "Not copied. They stay in the course folder: "
     + course],
], [6.2, 10.4])

g.add_heading("2. Which journal", 1)
para(g, "All five journals on the list are fully open access. The authors pay an "
        "article processing charge (APC) only if the paper is accepted. Send the "
        "paper to one journal at a time. Sending it to two at once is not allowed.")
table(g, ["Journal", "Fit for this paper", "APC (approx.)", "Notes"], [
    ["1. IEEE Access (recommended)",
     "Best. Covers design automation and chip test. The paper already cites "
     "3 IEEE Access papers on ATPG and design automation.",
     "US$2,160 (2026) plus tax",
     "Fast review with a yes/no decision. Target 4 to 6 weeks from submission to "
     "publication. About 20% of papers accepted (IEEE Access site). Files are ready."],
    ["2. PeerJ Computer Science",
     "Good for the machine learning and search side. Paper cites 2 SAT-solver papers "
     "from it.",
     "US$1,395 to 2,155 (sources disagree)",
     "Own format. Reformat needed."],
    ["3. Scientific Reports",
     "Good. Broad journal that has published ATPG and logic-fault papers "
     "(2 cited).",
     "Up to US$2,850",
     "Nature Portfolio. Own format. Most expensive."],
    ["4. Results in Engineering",
     "Fair. Broad engineering journal (Elsevier). 1 cited paper.",
     "About US$1,940 (indicative)",
     "Own format."],
    ["5. Frontiers in Electronics",
     "Topic fits its Integrated Circuits and VLSI section, but no ATPG papers "
     "were found there.",
     "Not found",
     "Own format. Check the fee before choosing."],
], [3.4, 5.6, 2.8, 4.8])
para(g, "If IEEE Access rejects the paper, read the reviews, improve the paper, "
        "and then go to the next journal in the table with that journal's template.")

g.add_heading("3. Format check: does the paper match IEEE Access?", 1)
para(g, "The normal paper uses the IEEE conference template. Its abstract (288 words "
        "with a formula), keyword order, undefined acronyms and one table that ran past "
        "its column broke general IEEE rules. These are now fixed in the Word and LaTeX "
        "copies in 03. The IEEE Access version is built from the same LaTeX master and "
        "also uses the official IEEE Access template. This table checks both against "
        "the IEEE Access rules.")
table(g, ["IEEE Access rule", "Normal IEEE paper (fixed)", "IEEE Access version"], [
    ["Official IEEE Access template, two columns", "No. IEEE conference template, by design",
     "Yes. ieeeaccess.cls of 13 May 2026"],
    ["Source file plus a PDF that matches it exactly", "Yes. Word or LaTeX, each with its PDF",
     "Yes. Zip and PDF from the same source"],
    ["Abstract 150 to 250 words, one paragraph, no equations, tables or references",
     "Yes. Fixed, 249 words, no math", "Yes. 249 words"],
    ["Abstract free of unexplained abbreviations", "Yes. Fixed",
     "Yes. PODEM is spelled out"],
    ["Keywords (index terms) in alphabetical order", "Yes. Fixed",
     "Yes. 7 keywords"],
    ["Every acronym defined at its first use in the body",
     "Yes. Fixed (PODEM, SAT, SCOAP)", "Yes"],
    ["Author names, affiliation, e-mails, corresponding author line",
     "Not used in this format", "Yes. Corresponding author Sakthivel R"],
    ["Short biography of every author below the references", "Not used in this format",
     "Yes. All four written, each with a photo"],
    ["Use of AI tools disclosed in the Acknowledgment", "No. Add it if this copy goes to an IEEE venue",
     "Yes. Figures and parts of the code"],
    ["Length under 20 pages (no hard limit)", "Yes. 9 pages (Word), 10 (LaTeX)",
     "Yes. 10 pages"],
    ["Figure captions below, table titles above, figures as vector art",
     "Yes", "Yes"],
    ["References in IEEE style, numbered in order of first citation",
     "Yes (40)", "Yes (40)"],
    ["Compiles cleanly, nothing past the margins", "Yes. Table 4 overflow fixed",
     "Yes. The few warnings left also appear in IEEE's own sample, so they come "
     "from the class"],
], [6.6, 4.2, 5.8], status_col=2)
para(g, [("Verdict: ", {"bold": True}),
         ("the IEEE Access version matches the format and has no red text left.", {})])

g.add_heading("4. Before you submit (to-do list)", 1)
bullets(g, [
    [("Check the biographies. ", {"bold": True}),
     ("Sakthivel R's biography was written from the LinkedIn profile (Ph.D. 2014, "
      "at VIT since 2004, Associate Dean, visiting professor at Tor Vergata). Ask "
      "Sakthivel R to confirm the Ph.D. institution and the research interests. "
      "To change any text, edit LaTeX_source/SmartPODEM_IEEE_Access.tex and rebuild. "
      "Easiest: upload the zip to Overleaf as a new project, compiler pdfLaTeX, and "
      "download the PDF and source zip. Or run pdflatex three times in the folder.", {})],
    [("Corresponding author: Sakthivel R. ", {"bold": True}),
     ("Set in the paper (first-page footnote, e-mail rsakthivel@vit.ac.in) and in the "
      "cover letter, which Sakthivel R signs on behalf of all authors. IEEE sends the "
      "editor's e-mails, the decision, the open access licence form and the APC "
      "invoice to the corresponding author, so Sakthivel R must watch that inbox. "
      "Sakthivel R is listed under the School of Electronics Engineering. Check this.", {})],
    [("All four authors read and approve the final PDF. ", {"bold": True}),
     ("The author list cannot change easily after submission.", {})],
    [("ORCID iD. ", {"bold": True}),
     ("The submitting author must have one, filled in and public (orcid.org, free). "
      "Sakthivel R, as corresponding author, should have one linked to the IEEE "
      "account. It is good if every author has one.", {})],
    [("Plan the fee. ", {"bold": True}),
     ("US$2,160 plus tax, due only after acceptance. Ask Sakthivel R whether VIT pays "
      "or reimburses APCs. IEEE members get 5% off and members of an IEEE society 20% "
      "off. Check the current rules when paying.", {})],
    [("Code and data. ", {"bold": True}),
     ("The GitHub repository is private. Reviewers often ask for code. Choose one: "
      "make it public, upload it as supplementary material, or write \"available on "
      "request\".", {})],
    [("One journal at a time. ", {"bold": True}),
     ("The paper must not be under review anywhere else. If an earlier version "
      "appeared at a conference, it must be cited and disclosed in the cover letter, "
      "and the overlap must stay under 35%. A course report that was never published "
      "is not a prior publication. A preprint (for example on arXiv) is allowed.", {})],
    [("Cover letter. ", {"bold": True}),
     ("Dated " + LETTER_DATE + ". If you submit on another day, change the date. Check "
      "every declaration in Cover_Letter_IEEE_Access.docx (funding, conflicts, prior "
      "publication).", {})],
    [("English check. ", {"bold": True}),
     ("Run the IEEE grammar checker that the portal offers. Poor English is a "
      "common reason for rejection at the first check.", {})],
])

g.add_heading("5. How to submit to IEEE Access, step by step", 1)
bullets(g, [
    "Open the IEEE Author Portal for IEEE Access: "
    "https://publishingportal.ieee.org/app/publication-venue?id=J-6287639 "
    "(also linked from the IEEE Access submission guidelines page).",
    "Sign in or create a free IEEE account. Link your ORCID iD. Simplest: "
    "Sakthivel R submits from their own account. A student may submit instead, "
    "as long as Sakthivel R is selected as the corresponding author in the next "
    "steps and sees every e-mail from the journal.",
    "Choose the article type Research Article.",
    "Enter the title, the abstract (copy it from the PDF) and 3 to 10 keywords. "
    "The keywords are used to pick the Associate Editor.",
    "Add the four authors in the same order as the PDF, with e-mails and "
    "affiliations. Select Sakthivel R (rsakthivel@vit.ac.in) as the corresponding "
    "author. The portal allows only one.",
    "Upload the files: SmartPODEM_IEEE_Access.pdf (manuscript), "
    "SmartPODEM_IEEE_Access_LaTeX_source.zip (source) and the cover letter.",
    "Answer the questions: prior publication or preprint, use of AI (describe it as "
    "in the Acknowledgment), funding, conflicts of interest. Suggested or opposed "
    "reviewers are optional.",
    "Run the grammar checker, check the PDF the portal builds, and submit.",
], style="List Number")

g.add_heading("6. What happens after submission", 1)
bullets(g, [
    "First check by the journal office: template, format, English and a similarity "
    "(plagiarism) scan. Papers that fail this come back quickly.",
    "An Associate Editor sends the paper to at least 2 reviewers. Reviewers see the "
    "author names (single-anonymized review).",
    "The decision is yes or no. Accept means only small edits. Reject can say "
    "\"updates required\". Then you may resubmit once, with a point-by-point answer "
    "to every reviewer comment.",
    "The journal aims for 4 to 6 weeks from submission to publication. This is not "
    "a promise.",
    "After acceptance: pay the APC, sign the open access licence form, upload the "
    "final files (author photos for the biographies are optional), and check the "
    "proofs. The paper then appears on IEEE Xplore.",
])

g.add_heading("7. Questions reviewers will likely ask", 1)
para(g, "Prepare answers now. These are the weak spots of the paper as it stands.")
bullets(g, [
    "Baseline strength. The classical methods are our own Python PODEM and SCOAP "
    "flows. A reviewer may ask for a comparison with an established open-source "
    "ATPG tool or a SAT-based ATPG.",
    "Run time. The adapted flow costs 1.5 to 1.7 times the classical run. Why is "
    "that worth paying?",
    "Size of the gain. On unseen circuits whole-circuit coverage rises by about "
    "0.03 to 0.1 percentage points. The hard-fault gain is clear, but the "
    "headline number is small.",
    "Scale. The largest design has 50,281 nodes. Industrial designs are far larger.",
    "Code and data availability (see Section 4).",
])

g.add_heading("8. Sources", 1)
for s in [
    "IEEE Access submission guidelines: https://ieeeaccess.ieee.org/authors/submission-guidelines/",
    "IEEE Access preparing your article: https://ieeeaccess.ieee.org/authors/preparing-your-article/",
    "IEEE Access stages of peer review: https://ieeeaccess.ieee.org/authors/stages-of-peer-review/",
    "IEEE 2026 APC list: https://journals.ieeeauthorcenter.ieee.org/wp-content/uploads/sites/7/IEEE-Article-Processing-Charges-List.pdf",
    "IEEE open access APC discounts: https://open.ieee.org/for-authors/article-processing-charges/",
    "Scientific Reports in DOAJ: https://doaj.org/toc/2045-2322",
    "PeerJ Computer Science in DOAJ: https://www.doaj.org/toc/2376-5992",
    "PeerJ Computer Science FAQ: https://peerj.com/computer-science/faq-cs",
    "Results in Engineering (indicative APC): https://www.journalmetrics.org/journal/results-in-engineering",
    "Frontiers in Electronics, Integrated Circuits and VLSI: https://frontiersin.org/journals/electronics/sections/integrated-circuits-and-vlsi",
]:
    para(g, s, style="List Bullet", space_after=1)
g.save(out / "00_READ_ME_FIRST_Submission_Guide.docx")

# ---------------------------------------------------------- cover letter
c = base_doc()
para(c, LETTER_DATE, space_after=10)
para(c, "The Editor-in-Chief\nIEEE Access", space_after=10)
para(c, [("Subject: ", {"bold": True}),
         ("Submission of a Research Article, \"SmartPODEM: Self-Supervised Circuit "
          "Adaptation for Neural-Guided Automatic Test Pattern Generation\"", {})],
     space_after=10)
para(c, "Dear Editor,", space_after=8)
for t in [
    "We submit the manuscript named above for consideration as a Research Article "
    "in IEEE Access.",
    "Every manufactured chip is tested with input patterns that automatic test "
    "pattern generation (ATPG) computes. Classical search methods such as "
    "path-oriented decision making (PODEM) give up on a small set of hard faults. "
    "Our paper asks whether a graph neural network can help this search without "
    "changing its answers. SmartPODEM runs a cheap classical screen first. On the "
    "hard faults only, the input vector predicted by the network steers the "
    "backtrace of PODEM, and the network is fine-tuned on each new circuit with the "
    "test cubes that the screen has already found. Every reported test stays exact. "
    "On 23 unseen circuits with 281,188 faults, the adapted flow detects more hard "
    "faults than a matched classical flow in each of three seeds, and on four new "
    "designs of up to 50,281 nodes it confirms two pre-registered hypotheses. The "
    "paper also reports where the method gives no gain and what it costs in run time.",
    "We believe the paper suits IEEE Access because it joins electronic design "
    "automation and machine learning, and because it builds on test generation work "
    "already published in the journal, such as the multi-threaded and parallel test "
    "pattern generators of Lin and Wen (2018) and Lin, Hsu and Wen (2019).",
]:
    para(c, t, space_after=8)
para(c, "We confirm that:", space_after=2)
for t in [
    [("the manuscript is original, has not been published before, and is not under "
      "consideration at any other journal or conference.", {})],
    [("all four authors have read and approved the manuscript and agree to its "
      "submission.", {})],
    [("the authors have no conflicts of interest to declare.", {})],
    [("the work received no external funding. ", {})],
    [("the use of AI tools in preparing the manuscript is disclosed in the "
      "Acknowledgment, as IEEE requires.", {})],
]:
    para(c, t, style="List Bullet", space_after=2)
para(c, "", space_after=2)
para(c, [("Corresponding author: ", {"bold": True}),
         (CORR_NAME + ", School of Electronics Engineering, Vellore Institute of "
          "Technology, Vellore 632014, India. E-mail: " + CORR_MAIL, {})],
     space_after=8)
para(c, "Thank you for considering our manuscript.", space_after=8)
para(c, "Sincerely,\n" + CORR_NAME + ", on behalf of all authors\n"
        "School of Electronics Engineering, Vellore Institute of Technology\n"
        "Authors: Ansh Vivek, P Manoj Kumar, Keshav Mohta and Sakthivel R")
c.save(out / "01_IEEE_Access_Upload" / "Cover_Letter_IEEE_Access.docx")
print("ok")
