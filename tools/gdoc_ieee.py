"""gdoc_ieee.py - finish the IEEE conference layout of a Google Doc imported
from `tex2doc.py --ieee` HTML.

Google's HTML import ignores page margins, columns, small caps, negative
(hanging) indents and heading weight. This script reads a documents.get dump
of the imported doc and writes the documents.batchUpdate requests that apply
them, in one batch:

  page      IEEEtran geometry: letter, 49pt sides, 47pt top, 75pt bottom
  columns   continuous section break before the abstract, two columns 12pt apart
  headings  section heads in small caps, no bold, kept with the next line
  tables    column widths that fit one 251pt column, rules from the HTML kept;
            each caption + table wrapper row may not break across columns
  indents   "1)" list items and [n] references hang
  spacing   100% lines (Docs does not hyphenate, so 104% ran to a 10th page)

  python tools/gdoc_ieee.py style  DUMP.json [PARTS] > requests.json
  python tools/gdoc_ieee.py images DUMP.json HTML.tex > urls.json

PARTS is a comma list from page,text,tables,keep,spacing,columns (default all,
for a fresh import). Every part but `columns` can be rerun on a finished doc.

`images` maps the inline images of an existing doc to their png names (in the
order the .tex includes them), so a rebuilt doc can reuse Google's copies
instead of a public host. Those URIs live about 30 minutes.
"""
import json
import re
import sys

PT = "PT"
PAGE = {"width": 612, "height": 792}
MARGINS = {"marginLeft": 49, "marginRight": 49, "marginTop": 47, "marginBottom": 75}
COLUMN_GAP = 12
COLUMN = (PAGE["width"] - MARGINS["marginLeft"] - MARGINS["marginRight"] - COLUMN_GAP) / 2
EQ_COLS = (15, 221, 15)      # same as tex2doc.EQ_COLS
CELL_PAD = 7                 # left + right cell padding, plus slack
LINE_SPACING = 100           # Docs does not hyphenate; 100 (not 104) keeps 9 pages


def text_width(s, size=8):
    """Width in pt of s in Times Roman, from the font's average advance per
    character class (capitals ~0.68 em, lower case ~0.45 em, digits 0.5 em)."""
    em = 0.0
    for c in s:
        em += (0.68 if c.isupper() else 0.5 if c.isdigit() else 0.25 if c == " "
               else 0.45 if c.isalpha() else 0.33)
    return em * size


def dim(x):
    return {"magnitude": round(x, 2), "unit": PT}


def load(path):
    raw = json.load(open(path, encoding="utf-8"))
    tab = raw.get("content", raw)["tabs"][0]["documentTab"]
    return tab


def text_of(par):
    return "".join(e.get("textRun", {}).get("content", "") for e in par["elements"])


def has_image(par):
    return any("inlineObjectElement" in e for e in par["elements"])


def cell_text(cell):
    return "".join(text_of(c["paragraph"]) for c in cell["content"] if "paragraph" in c).strip()


def para_style(s, e, fields, **style):
    return {"updateParagraphStyle": {"range": {"startIndex": s, "endIndex": e},
                                     "paragraphStyle": style, "fields": fields}}


def text_style(s, e, fields, **style):
    return {"updateTextStyle": {"range": {"startIndex": s, "endIndex": e},
                                "textStyle": style, "fields": fields}}


def col_widths(table, start, widths):
    """One request per distinct width."""
    out = {}
    for j, w in enumerate(widths):
        out.setdefault(round(w, 1), []).append(j)
    return [{"updateTableColumnProperties": {
        "tableStartLocation": {"index": start}, "columnIndices": cols,
        "tableColumnProperties": {"widthType": "FIXED_WIDTH", "width": dim(w)},
        "fields": "width,widthType"}} for w, cols in out.items()]


def data_widths(table):
    """Each column as wide as its longest single-span cell (wrapping columns
    capped), then scaled so the table fills one column."""
    n = table["columns"]
    need = [20.0] * n
    for row in table["tableRows"]:
        for j, cell in enumerate(row["tableCells"]):
            if cell["tableCellStyle"].get("columnSpan", 1) != 1:
                continue
            need[j] = max(need[j], min(text_width(cell_text(cell)) + CELL_PAD, 150))
    k = COLUMN / sum(need)
    return [w * k for w in need]


def is_eq_table(t):
    rows = t["tableRows"]
    if len(rows) != 1 or len(rows[0]["tableCells"]) != 3:
        return False
    mid = rows[0]["tableCells"][1]["content"]
    return any("paragraph" in c and has_image(c["paragraph"]) for c in mid)


PARTS = ("page", "text", "tables", "keep", "spacing", "columns")


def is_wrapper(t):
    """tex2doc's one-cell borderless table around a caption and a data table."""
    rows = t["tableRows"]
    return (len(rows) == 1 and len(rows[0]["tableCells"]) == 1
            and any("table" in c for c in rows[0]["tableCells"][0]["content"]))


def flatten(body):
    """Paragraphs and tables in reading order, with each float wrapper opened
    up so its caption and data table are handled like top-level ones."""
    pars, tables, wrappers, wrapped = [], [], [], set()
    for el in body:
        if "paragraph" in el:
            pars.append(el)
        elif "table" in el and is_wrapper(el["table"]):
            wrappers.append(el)
            for c in el["table"]["tableRows"][0]["tableCells"][0]["content"]:
                if "paragraph" in c:
                    pars.append(c)
                elif "table" in c:
                    tables.append(c)
                    wrapped.add(c["startIndex"])
        elif "table" in el:
            tables.append(el)
    return pars, tables, wrappers, wrapped


def style_requests(tab, parts=PARTS):
    """All parts on a fresh import. On a doc that already has its columns,
    rerun selected parts (each is idempotent except `columns`)."""
    body = tab["body"]["content"]
    reqs = []
    if "page" in parts:
        reqs.append({"updateDocumentStyle": {
            "documentStyle": {"pageSize": {k: dim(v) for k, v in PAGE.items()},
                              **{k: dim(v) for k, v in MARGINS.items()}},
            "fields": "pageSize," + ",".join(MARGINS)}})
    text, keep = [], []                 # requests of the "text" and "keep" parts

    els, tables, wrappers, wrapped = flatten(body)
    pars = [(el["startIndex"], el["endIndex"], el["paragraph"]) for el in els]
    abstract = refs_from = refs_head = None
    refs = []
    for i, (s, e, p) in enumerate(pars):
        t = text_of(p)
        named = p["paragraphStyle"].get("namedStyleType")
        if named == "HEADING_1":
            text.append(para_style(s, e, "spaceAbove,spaceBelow,keepWithNext,indentFirstLine",
                                   spaceAbove=dim(10), spaceBelow=dim(4), keepWithNext=True,
                                   indentFirstLine=dim(0)))
            text.append(text_style(s, e - 1, "bold,smallCaps", bold=False, smallCaps=True))
            if t.strip() == "References":
                refs_head, refs_from = s, e
        elif named == "HEADING_2":
            text.append(para_style(s, e, "spaceAbove,spaceBelow,keepWithNext,indentFirstLine",
                                   spaceAbove=dim(6), spaceBelow=dim(3), keepWithNext=True,
                                   indentFirstLine=dim(0)))
            text.append(text_style(s, e - 1, "bold", bold=False))
        elif re.fullmatch(r"TABLE [IVX]+\n", t):
            ns, ne, _ = pars[i + 1]
            text.append(text_style(ns, ne - 1, "smallCaps", smallCaps=True))
            keep.append(para_style(s, ne, "keepWithNext,keepLinesTogether",
                                   keepWithNext=True, keepLinesTogether=True))
        elif has_image(p):
            text.append(para_style(s, e, "keepWithNext", keepWithNext=True))
        elif re.match(r"Fig\. \d+\. ", t):
            keep.append(para_style(s, e, "keepLinesTogether", keepLinesTogether=True))
        elif re.match(r"\d+\) ", t):
            text.append(para_style(s, e, "indentStart,indentFirstLine",
                                   indentStart=dim(22), indentFirstLine=dim(10)))
        elif t.startswith("Abstract—"):
            abstract = s
        elif refs_from is not None and re.match(r"\[\d+\] ", t):
            refs.append((s, e))
    if refs:
        text.append(para_style(refs[0][0], refs[-1][1], "indentStart,indentFirstLine",
                               indentStart=dim(18), indentFirstLine=dim(0)))
    if abstract is None:
        sys.exit("no paragraph starts with 'Abstract—'")
    if "text" in parts:
        reqs += text
    if "spacing" in parts:                 # main text, not the 8pt references
        reqs.append(para_style(abstract, refs_head, "lineSpacing", lineSpacing=LINE_SPACING))

    if "tables" in parts:
        for el in wrappers:                # one column wide, and never split
            reqs += col_widths(el["table"], el["startIndex"], [COLUMN])
            reqs.append({"updateTableRowStyle": {
                "tableStartLocation": {"index": el["startIndex"]}, "rowIndices": [0],
                "tableRowStyle": {"preventOverflow": True}, "fields": "preventOverflow"}})
    starts = {s: (s, e, p) for s, e, p in pars}
    for n, el in enumerate(tables):
        t, start = el["table"], el["startIndex"]
        if n == 0:                                   # author blocks span the page
            w = PAGE["width"] - MARGINS["marginLeft"] - MARGINS["marginRight"]
            if "tables" in parts:
                reqs += col_widths(t, start, [w / t["columns"]] * t["columns"])
        elif is_eq_table(t):
            if "tables" in parts:
                reqs += col_widths(t, start, EQ_COLS)
                reqs.append({"updateTableCellStyle": {
                    "tableCellStyle": {"contentAlignment": "MIDDLE"},
                    "fields": "contentAlignment",
                    "tableRange": {"tableCellLocation": {"tableStartLocation": {"index": start},
                                                         "rowIndex": 0, "columnIndex": 0},
                                   "rowSpan": 1, "columnSpan": 3}}})
        else:
            if "tables" in parts:
                reqs += col_widths(t, start, data_widths(t))
            if start in wrapped:           # the wrapper keeps it whole and spaced
                continue
            nxt = starts.get(el["endIndex"])          # float separation below a table
            if "tables" in parts and nxt and \
                    nxt[2]["paragraphStyle"].get("namedStyleType") == "NORMAL_TEXT":
                reqs.append(para_style(nxt[0], nxt[1], "spaceAbove", spaceAbove=dim(8)))
            last_row = t["tableRows"][-1]["startIndex"]
            keep.append(para_style(start + 1, last_row, "keepWithNext", keepWithNext=True))
    if "keep" in parts:
        reqs += keep

    if "columns" in parts:
        # last: the break shifts every later index by two (a newline, then the break)
        reqs.append({"insertSectionBreak": {"location": {"index": abstract},
                                            "sectionType": "CONTINUOUS"}})
        reqs.append({"updateSectionStyle": {
            "range": {"startIndex": abstract + 4, "endIndex": abstract + 5},
            "sectionStyle": {"columnProperties": [{"paddingEnd": dim(COLUMN_GAP)},
                                                  {"paddingEnd": dim(0)}],
                             "columnSeparatorStyle": "NONE"},
            "fields": "columnProperties,columnSeparatorStyle"}})
    return reqs


def image_urls(tab, html_tex):
    names = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+\.png)\}",
                       open(html_tex, encoding="utf-8").read())
    ids = []

    def walk(content):
        for el in content:
            if "paragraph" in el:
                ids.extend(e["inlineObjectElement"]["inlineObjectId"]
                           for e in el["paragraph"]["elements"] if "inlineObjectElement" in e)
            elif "table" in el:
                for row in el["table"]["tableRows"]:
                    for c in row["tableCells"]:
                        walk(c["content"])

    walk(tab["body"]["content"])
    if len(ids) != len(names):
        sys.exit(f"{len(ids)} images in the doc, {len(names)} in {html_tex}")
    objs = tab["inlineObjects"]
    return {n: objs[i]["inlineObjectProperties"]["embeddedObject"]["imageProperties"]["contentUri"]
            for n, i in zip(names, ids)}


if __name__ == "__main__":
    cmd, dump = sys.argv[1], load(sys.argv[2])
    if cmd == "style":
        out = style_requests(dump, sys.argv[3].split(",") if len(sys.argv) > 3 else PARTS)
        print(f"{len(out)} requests", file=sys.stderr)
    else:
        out = image_urls(dump, sys.argv[3])
    print(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
