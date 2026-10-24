"""tex2doc.py - turn a self-contained IEEEtran paper into .docx and .html.

pandoc alone drops every TikZ figure, prints \\ref and \\cite as raw keys and
loses the IEEE author block. This script fixes those in a copy of the source,
then hands the copy to pandoc:

  - each tikzpicture is compiled on its own (tectonic, standalone class) and
    rasterised to PNG with Ghostscript, then replaced by \\includegraphics
  - sections, figures, tables and equations get the numbers the PDF shows
    (I, A, Fig. 1, TABLE I, (1)) and \\ref prints them
  - \\cite{a,b} becomes [1], [2] in \\bibitem order, and thebibliography
    becomes a plain numbered References section
  - the IEEE author block, abstract and index terms become ordinary text

The .docx keeps equations as Word equations. The .html renders math as
Unicode text, which is what Google Docs can import. Pass --img-base to point
the HTML's <img> tags at a public folder holding the PNGs (Google's HTML
import fetches images by URL, it cannot read local files).

  python tools/tex2doc.py paper/smartpodem.tex [--img-base URL] [--out DIR]
"""
import argparse
import io
import json
import re
import zipfile
import shutil
import subprocess
import sys
from pathlib import Path

GS = Path(r"C:\Users\ANSH\gs\bin\gswin64c.exe")
TECTONIC = Path.home() / "bin" / "tectonic.exe"
DPI = 300
FIG_SCALE = 1.4   # figures were drawn for a 3.5in column; the doc page is 6.5in
CONTINUE = "CONTINUEPARA"   # marks a paragraph that continues after an equation or list
ROMAN =["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
         "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX"]


def braced(s, i):
    """s[i] is '{'. Return (inside, index just past the matching '}')."""
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1
    raise ValueError(f"unbalanced brace at {i}")


def command_arg(s, name):
    """Content of the first \\name{...} in s, or None."""
    m = re.search(r"\\" + name + r"\s*\{", s)
    return braced(s, m.end() - 1)[0] if m else None


def drop_command(s, name):
    """Remove every \\name{...} from s."""
    while True:
        m = re.search(r"\\" + name + r"\s*\{", s)
        if not m:
            return s
        _, end = braced(s, m.end() - 1)
        s = s[:m.start()] + s[end:]


def strip_comments(tex):
    return re.sub(r"(?<!\\)%.*", "", tex)


# ---------------------------------------------------------------- numbering
def number_labels(body):
    """Walk the body in order and give each \\label the number the PDF prints."""
    labels, sec, sub, fig, tab, eq = {}, 0, 0, 0, 0, 0
    last = None
    pat = re.compile(r"\\(section|subsection)\*?\s*\{|"
                     r"\\begin\{(figure\*?|table\*?|equation)\}|"
                     r"\\label\{([^}]*)\}")
    for m in pat.finditer(body):
        if m.group(1) == "section":
            sec, sub = sec + 1, 0
            last = ROMAN[sec - 1]
        elif m.group(1) == "subsection":
            sub += 1
            last = f"{ROMAN[sec - 1]}-{chr(64 + sub)}"
        elif m.group(2):
            env = m.group(2).rstrip("*")
            if env == "figure":
                fig += 1
                last = str(fig)
            elif env == "table":
                tab += 1
                last = ROMAN[tab - 1]
            else:
                eq += 1
                last = str(eq)
        else:
            labels[m.group(3)] = last
    return labels


def number_sections(body):
    out, pos, sec, sub = [], 0, 0, 0
    for m in re.finditer(r"\\(section|subsection)(\*?)\s*\{", body):
        if m.start() < pos:
            continue
        title, end = braced(body, m.end() - 1)
        if m.group(2):
            new = m.group(0) + title + "}"
        elif m.group(1) == "section":
            sec, sub = sec + 1, 0
            new = f"\\section*{{{ROMAN[sec - 1]}. {title}}}"
        else:
            sub += 1
            new = f"\\subsection*{{{chr(64 + sub)}. {title}}}"
        out += [body[pos:m.start()], new]
        pos = end
    return "".join(out) + body[pos:]


# ---------------------------------------------------------------- figures
def standalone_preamble(preamble, size="10pt"):
    keep = []
    for line in preamble.splitlines():
        line = line.strip()
        if re.match(r"\\usepackage(\[[^\]]*\])?\{(cite|balance)\}", line):
            continue
        if re.match(r"\\(usepackage|usetikzlibrary|pgfplotsset|definecolor|"
                    r"newcommand|newcolumntype)", line):
            keep.append(line)
    return (f"\\documentclass[{size},border=4pt]{{standalone}}\n" + "\n".join(keep)
            + "\n\\begin{document}\n\\setlength{\\columnwidth}{252pt}"
              "\\setlength{\\linewidth}{252pt}\n")


def render_tikz(tikz, preamble, work, name, size="10pt"):
    """Compile one snippet (a tikzpicture or a math formula) to a PNG."""
    tex = work / f"{name}.tex"
    tex.write_text(standalone_preamble(preamble, size) + tikz + "\n\\end{document}\n",
                   encoding="utf-8", newline="\n")
    r = subprocess.run([str(TECTONIC), "-X", "compile", tex.name], cwd=work,
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"tectonic failed on {name}:\n{r.stdout}\n{r.stderr}")
    png = work / f"{name}.png"
    subprocess.run([str(GS), "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=png16m",
                    f"-r{DPI}", "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
                    f"-sOutputFile={png}", str(work / f"{name}.pdf")], check=True)
    return png


def png_size(png):
    """(width, height) in pixels from the IHDR chunk."""
    head = png.read_bytes()[16:24]
    return int.from_bytes(head[:4], "big"), int.from_bytes(head[4:], "big")


def replace_figures(body, preamble, work):
    figs, n = [], 0

    def one(m):
        nonlocal n
        n += 1
        env = m.group(0)
        tikz = re.search(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", env, re.S)
        png = render_tikz(tikz.group(0), preamble, work, f"fig{n}")
        w, h = png_size(png)
        figs.append((png.name, w, h))
        cap = command_arg(env, "caption") or ""
        return ("\\begin{figure}\n\\centering\n"
                f"\\includegraphics[width={w / DPI * FIG_SCALE:.2f}in]{{{png.name}}}\n"
                f"\\caption{{Fig. {n}. {cap}}}\n\\end{{figure}}")

    body = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", one, body, flags=re.S)
    return body, figs


def replace_tables(body):
    n = 0

    def one(m):
        nonlocal n
        n += 1
        env = m.group(0)
        cap = command_arg(env, "caption") or ""
        env = drop_command(env, "caption")
        # custom ragged p{} columns: pandoc does not know \newcolumntype
        env = re.sub(r"\bL\{", "p{", env)
        # pandoc gives up on the whole table when a \multicolumn spec has @{}
        env = re.sub(r"(\\multicolumn\{\d+\}\{)@\{\}", r"\1", env)
        return env.replace("\\centering", f"\\centering\n\\caption{{TABLE {ROMAN[n - 1]}. {cap}}}", 1)

    return re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", one, body, flags=re.S)


def replace_equations(body, preamble=None, work=None):
    """Numbered display equations. With work set (the HTML build) each one is
    rendered to PNG instead, because Google Docs cannot import math markup."""
    n, eqs = 0, []

    def one(m):
        nonlocal n
        n += 1
        inner = re.sub(r"\\label\{[^}]*\}", "", m.group(1)).strip()
        if work is None:
            return f"\\[ {inner} \\qquad \\text{{({n})}} \\]"
        png = render_tikz(f"$\\displaystyle {inner}$", preamble, work, f"eq{n}",
                          size="11pt")
        w, h = png_size(png)
        eqs.append((png.name, w, h))
        return f"\n\n\\includegraphics{{{png.name}}}\\qquad ({n})\n\n"

    body = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", one, body, flags=re.S)
    return body, eqs


# ---------------------------------------------------------------- citations
def bib_order(body):
    return re.findall(r"\\bibitem\{([^}]*)\}", body)


def cite_text(keys, order):
    nums = sorted(order.index(k.strip()) + 1 for k in keys.split(","))
    runs, out = [], []
    for x in nums:
        if runs and x == runs[-1][-1] + 1:
            runs[-1].append(x)
        else:
            runs.append([x])
    for r in runs:
        if len(r) >= 3:
            out.append(f"[{r[0]}]--[{r[-1]}]")
        else:
            out += [f"[{x}]" for x in r]
    return ", ".join(out)


def replace_bibliography(body):
    m = re.search(r"\\begin\{thebibliography\}\{[^}]*\}(.*?)\\end\{thebibliography\}",
                  body, re.S)
    items = re.split(r"\\bibitem\{[^}]*\}", m.group(1))[1:]
    # braced brackets: pandoc reads a bare "[1]" after a command as its optional argument
    refs = "\n\n".join(f"{{[}}{i}{{]}} {t.strip()}" for i, t in enumerate(items, 1))
    return body[:m.start()] + "\\section*{References}\n\n" + refs + "\n" + body[m.end():]


# ---------------------------------------------------------------- front matter
def front_matter(body):
    """Returns the body with plain-text front matter, and the author blocks as
    [(name, [(line, italic), ...]), ...] for the IEEE HTML."""
    author = command_arg(body, "author")
    names = re.findall(r"\\IEEEauthorblockN\{([^}]*)\}", author)
    blocks, styled = [], []
    for m in re.finditer(r"\\IEEEauthorblockA\s*\{", author):
        raw = [x.strip() for x in braced(author, m.end() - 1)[0].split("\\\\")]
        raw = [x for x in raw if x]
        styled.append([(re.sub(r"\\textit\{(.*?)\}", r"\1", x), x.startswith("\\textit"))
                       for x in raw])
        blocks.append([t for t, _ in styled[-1]])
    affil = ", ".join(blocks[0][:-1])
    emails = ", ".join(b[-1] for b in blocks)
    body = drop_command(body, "author")
    body = body.replace("\\maketitle",
                        "\\maketitle\n\n\\begin{center}\n" + affil + "\n\n" + emails
                        + "\n\\end{center}\n", 1)
    body = body.replace("\\title{", "\\author{" + " \\and ".join(names) + "}\n\\title{", 1)

    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S)
    body = (body[:m.start()] + "\\noindent\\textbf{\\textit{Abstract}}---"
            + m.group(1).strip() + body[m.end():])
    m = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", body, re.S)
    body = (body[:m.start()] + "\\noindent\\textbf{\\textit{Index Terms}}---"
            + m.group(1).strip() + body[m.end():])
    return body, list(zip(names, styled))


def mark_continuations(body):
    """Text right after an equation or a list with no blank line continues the
    paragraph in LaTeX, so it gets no indent. pandoc splits it off as a new
    paragraph; this marker tells the IEEE HTML not to indent it."""
    return re.sub(r"(\\end\{(?:equation|enumerate)\})[ \t]*\n(?=[ \t]*[^\s\\])",
                  rf"\1\n{CONTINUE} ", body)


# ---------------------------------------------------------------- html
def times_reference(work):
    """pandoc's default reference.docx with Times New Roman as the theme font
    (its styles point at the theme, which ships Aptos)."""
    ref = work / "reference.docx"
    data = subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                          capture_output=True, check=True).stdout
    with zipfile.ZipFile(io.BytesIO(data)) as zin, \
            zipfile.ZipFile(ref, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            buf = zin.read(item.filename)
            if item.filename == "word/theme/theme1.xml":
                buf = re.sub(rb'<a:latin typeface="[^"]*"', b'<a:latin typeface="Times New Roman"', buf)
            zout.writestr(item, buf)
    return ref


def image_tags(html, images, img_src, fig_scale, eq_scale=1.0):
    """Absolute image URLs with explicit pixel sizes (the import needs both)."""
    for name, w, h in images:
        k = fig_scale if name.startswith("fig") else eq_scale
        css_w, css_h = round(w / DPI * 96 * k), round(h / DPI * 96 * k)
        html = re.sub(rf'<img src="{re.escape(name)}"[^>]*>',
                      f'<img src="{img_src(name)}" width="{css_w}" height="{css_h}">', html)
    return html


def compact(html):
    """The import ignores <style>, classes and ids: drop them so the upload
    stays small, and unwrap pandoc's helper spans."""
    html = re.sub(r"<style>.*?</style>\s*", "", html, flags=re.S)
    html = html.replace("<span>[</span>", "[").replace("<span>]</span>", "]")
    html = html.replace('<span class="smallcaps">', '<span style="font-variant:small-caps">')
    html = re.sub(r'<span\s+class="math inline">(.*?)</span>', r"\1", html, flags=re.S)
    return re.sub(r'<(h[1-6]) class="unnumbered"\s+id="[^"]*">', r"<\1>", html)


def polish_html(html, images, img_src):
    """Google's HTML import keeps inline styles but drops <style>, <caption>
    and <figcaption>. So: absolute image URLs with explicit pixel sizes,
    captions as centred paragraphs, inline Times text and table rules."""
    html = image_tags(html.replace(f"{CONTINUE} ", ""), images, img_src, FIG_SCALE)
    center = 'style="text-align:center"'
    small = 'style="text-align:center;font-size:9pt"'
    html = re.sub(r'<p>(<img src="[^"]*eq\d+\.png"[^>]*>)\s*\((\d+)\)',
                  rf'<p {center}>\1  (\2)', html)
    html = re.sub(r"<figure>\s*(<img[^>]*>)\s*<figcaption[^>]*>(.*?)</figcaption>\s*</figure>",
                  rf"<p {center}>\1</p>\n<p {small}>\2</p>", html, flags=re.S)
    html = re.sub(r"(<table[^>]*>)\s*<caption[^>]*>(.*?)</caption>",
                  rf"<p {small}>\2</p>\n\1", html, flags=re.S)
    html = re.sub(r'<(h1 class="title"|p class="author")>', rf"<\1 {center}>", html)
    html = re.sub(r'<div class="center">(.*?)</div>',
                  lambda m: m.group(1).replace("<p>", f"<p {center}>"), html, flags=re.S)
    html = compact(html)

    def cell(m):
        attrs = m.group(2) or ""
        rule = "border:1px solid #444;padding:2pt 5pt;"
        if 'style="' in attrs:
            attrs = attrs.replace('style="', f'style="{rule}', 1)
        else:
            attrs += f' style="{rule}"'
        return f"<{m.group(1)}{attrs}>"

    html = re.sub(r"<(td|th)(\s[^>]*)?>", cell, html)
    html = html.replace("<table>", '<table style="border-collapse:collapse;font-size:9pt">')
    html = re.sub(r"<body([^>]*)>",
                  lambda m: f"<body{m.group(1)} style=\"font-family:'Times New Roman',serif;"
                            "font-size:11pt\">", html, count=1)
    return html


# ---------------------------------------------------------------- IEEE html
# IEEEtran conference, read from the class: 10pt type on a 12pt baseline,
# \parindent 10pt, two 252pt columns 12pt apart. Docs' single spacing for Times
# is 1.15 em, so 1.04 of it gives the 12pt baseline. The import drops margins,
# columns, small caps, hanging indents and heading weight: gdoc_ieee.py applies
# those afterwards through the Docs API.
TEXT = "font-size:10pt;line-height:1.04"
BODY_P = f"margin:0;text-indent:10pt;text-align:justify;{TEXT}"
CONT_P = f"margin:0;text-align:justify;{TEXT}"
SMALL = "font-size:8pt;line-height:1.04"
HEAD = "font-family:'Times New Roman';font-size:10pt;font-weight:normal;color:#000000;margin:0"
EQ_COLS = (15, 221, 15)   # pt: equation centred in the column, number flush right
IEEE_EQ_SCALE = 10 / 11   # equations are rendered at 11pt for the plain HTML


def author_table(authors):
    """IEEE puts the author blocks side by side: a borderless one-row table."""
    cells = []
    for name, lines in authors:
        ps = [f'<p style="margin:0;text-align:center;font-size:11pt;line-height:1.0">{name}</p>']
        for text, italic in lines:
            text = text.replace("\\&", "&amp;")
            ps.append('<p style="margin:0;text-align:center;font-size:10pt;line-height:1.0">'
                      + (f"<em>{text}</em>" if italic else text) + "</p>")
        cells.append('<td style="border:none;padding:0 2pt;vertical-align:top">'
                     + "".join(ps) + "</td>")
    return ('<table style="border-collapse:collapse;width:100%"><tr>'
            + "".join(cells) + "</tr></table>\n")


def booktabs(table):
    """Top rule, header rule and bottom rule only, 8pt type, as in the PDF.
    A full-width row that starts a group (\\multicolumn after \\midrule) gets
    a thin rule above it."""
    rows = re.findall(r"<tr[^>]*>.*?</tr>", table, re.S)
    out, first_body = [], True
    for i, row in enumerate(rows):
        head = "<th" in row
        last = i == len(rows) - 1
        rule = ""
        if head:
            rule = "border-top:1pt solid #000;border-bottom:0.5pt solid #000;"
        else:
            if "colspan" in row and not first_body:
                rule += "border-top:0.5pt solid #000;"
            if last:
                rule += "border-bottom:1pt solid #000;"
            first_body = False

        def cell(m):
            align = re.search(r"text-align:\s*(right|center)", m.group(2) or "")
            span = re.search(r'colspan="\d+"', m.group(2) or "")
            style = f"border:none;{rule}padding:0.5pt 3pt" + (
                f";text-align:{align.group(1)}" if align else "")
            return f'<td{" " + span.group(0) if span else ""} style="{style}">'

        row = re.sub(r"<(td|th)(\s[^>]*)?>", cell, row).replace("</th>", "</td>")
        out.append(row)
    return ('<table style="border-collapse:collapse;width:100%;font-size:8pt;line-height:1.0">'
            + "".join(out) + "</table>")


def ieee_html(html, images, img_src, authors):
    html = compact(html)
    title = re.search(r'<h1 class="title">(.*?)</h1>', html, re.S).group(1)
    html = re.sub(r'<header id="title-block-header">.*?</header>\s*', "", html, flags=re.S)
    html = re.sub(r'<div class="center">.*?</div>\s*', "", html, count=1, flags=re.S)
    front = (f'<p style="margin:0 0 12pt 0;text-align:center;font-size:24pt;line-height:1.0">'
             f'{title}</p>\n' + author_table(authors))
    html = re.sub(r"(<body[^>]*>)", lambda m: m.group(1) + "\n" + front, html, count=1)

    # abstract and index terms: 9pt bold, the lead word italic
    html = re.sub(r"<p><strong><em>(Abstract|Index Terms)</em></strong>—(.*?)</p>",
                  lambda m: (f'<p style="margin:0;text-indent:10pt;text-align:justify;'
                             f'font-size:9pt;line-height:1.04"><strong><em>{m.group(1)}</em>'
                             f'—{m.group(2)}</strong></p>'), html, flags=re.S)
    html = re.sub(r"<h1>(.*?)</h1>", rf'<h1 style="{HEAD};text-align:center">\1</h1>', html,
                  flags=re.S)
    html = re.sub(r"<h2>(.*?)</h2>", rf'<h2 style="{HEAD}"><em>\1</em></h2>', html, flags=re.S)

    # display equations: [blank | formula | (n)] in a borderless row
    w0, w1, w2 = EQ_COLS
    html = re.sub(r'<p>(<img src="eq\d+\.png"[^>]*>)\s*\((\d+)\)\s*</p>',
                  lambda m: ('<table style="border-collapse:collapse;width:100%"><tr>'
                             f'<td style="border:none;padding:0;width:{w0}pt"></td>'
                             f'<td style="border:none;padding:3pt 0;text-align:center;'
                             f'vertical-align:middle;width:{w1}pt">{m.group(1)}</td>'
                             f'<td style="border:none;padding:0;text-align:right;'
                             f'vertical-align:middle;{TEXT};width:{w2}pt">({m.group(2)})</td>'
                             '</tr></table>'), html)

    # lists: IEEE labels items "1)"; plain paragraphs, hanging indent via the API
    def one_list(m):
        items = re.findall(r"<li>(.*?)</li>", m.group(1), re.S)
        return "\n".join(re.sub(r"<p>", f'<p style="{CONT_P}">{i}) ', it.strip(), count=1)
                         for i, it in enumerate(items, 1))

    html = re.sub(r"<ol[^>]*>(.*?)</ol>", one_list, html, flags=re.S)

    html = re.sub(r"<figure>\s*(<img[^>]*>)\s*<figcaption[^>]*>(.*?)</figcaption>\s*</figure>",
                  lambda m: (f'<p style="margin:0;padding-top:6pt;text-align:center;'
                             f'line-height:1.0">{m.group(1)}</p>\n'
                             f'<p style="margin:0 0 8pt 0;padding-top:4pt;text-align:justify;'
                             f'{SMALL}">{m.group(2)}</p>'), html, flags=re.S)
    # "TABLE I" on its own line, the title under it (small caps via the API)
    html = re.sub(r"<table>\s*<caption[^>]*>TABLE ([IVX]+)\. (.*?)</caption>",
                  lambda m: (f'<p style="margin:0;padding-top:8pt;text-align:center;{SMALL}">'
                             f'TABLE {m.group(1)}</p>\n<p style="margin:0 0 4pt 0;'
                             f'text-align:center;{SMALL}">{m.group(2)}</p>\n<table>'),
                  html, flags=re.S)
    html = re.sub(r"(<table>.*?</table>)", lambda m: booktabs(m.group(1)), html, flags=re.S)
    # a LaTeX float never breaks. Docs can only keep a table ROW whole, so each
    # caption + table goes into a one-cell borderless table (gdoc_ieee.py sets
    # that row's preventOverflow)
    html = re.sub(r'(<p style="margin:0;padding-top:8pt;[^"]*">TABLE [IVX]+</p>\n<p [^>]*>.*?</p>\n'
                  r'<table style="[^"]*font-size:8pt[^"]*">.*?</table>)',
                  r'<table style="border-collapse:collapse;width:100%"><tr>'
                  r'<td style="border:none;padding:0">\1</td></tr></table>', html, flags=re.S)

    refs = html.index(">References</h1>")
    html = html[:refs] + re.sub(r"<p>(\[\d+\])",
                                rf'<p style="margin:0;text-align:justify;font-size:8pt;'
                                rf'line-height:1.0">\1', html[refs:])
    html = html.replace(f"<p>{CONTINUE} ", f'<p style="{CONT_P}">')
    html = html.replace("<p>", f'<p style="{BODY_P}">')
    # sources last: the patterns above find equations and figures by file name
    html = image_tags(html, images, img_src, 1.0, IEEE_EQ_SCALE)
    return re.sub(r"<body([^>]*)>",
                  lambda m: f"<body{m.group(1)} style=\"font-family:'Times New Roman';"
                            "font-size:10pt\">", html, count=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tex", type=Path)
    ap.add_argument("--out", type=Path, help="output dir (default: next to the .tex)")
    ap.add_argument("--img-base", default="", help="public URL folder holding fig*.png")
    ap.add_argument("--img-urls", type=Path,
                    help="JSON {png name: URL}, e.g. from gdoc_ieee.py images")
    ap.add_argument("--ieee", action="store_true",
                    help="HTML in the IEEE conference look (finish with gdoc_ieee.py)")
    a = ap.parse_args()
    urls = json.loads(a.img_urls.read_text()) if a.img_urls else {}

    def img_src(name):
        if name in urls:
            return urls[name]
        return f"{a.img_base.rstrip('/')}/{name}" if a.img_base else name

    src = strip_comments(a.tex.read_text(encoding="utf-8"))
    preamble, body = src.split("\\begin{document}", 1)
    body = mark_continuations(body)
    out = (a.out or a.tex.parent).resolve()
    work = out / f"{a.tex.stem}_docbuild"
    work.mkdir(parents=True, exist_ok=True)

    labels = number_labels(body)
    order = bib_order(body)
    body, figs = replace_figures(body, preamble, work)
    body = replace_tables(body)
    body = number_sections(body)
    body = re.sub(r"\\ref\{([^}]*)\}", lambda m: labels[m.group(1)], body)
    body = re.sub(r"\\cite\{([^}]*)\}", lambda m: cite_text(m.group(1), order), body)
    body = replace_bibliography(body)
    body, authors = front_matter(body)
    for cmd in ("balance", "IEEEoverridecommandlockouts"):
        body = body.replace("\\" + cmd, "")

    # equations last: their \label must survive until the numbering above
    docx_body, _ = replace_equations(body.replace(f"{CONTINUE} ", ""))
    html_body, eqs = replace_equations(body, preamble, work)
    docx_body, html_body = (re.sub(r"\\label\{[^}]*\}", "", b) for b in (docx_body, html_body))

    stem = a.tex.stem
    (work / f"{stem}_docx.tex").write_text(preamble + "\\begin{document}" + docx_body,
                                           encoding="utf-8", newline="\n")
    (work / f"{stem}_html.tex").write_text(preamble + "\\begin{document}" + html_body,
                                           encoding="utf-8", newline="\n")
    # single column with Word equations; the IEEE-layout .docx is exported
    # from the finished Google Doc (see gdoc_ieee.py)
    docx = out / f"{stem}_pandoc.docx"
    subprocess.run(["pandoc", f"{stem}_docx.tex", "-o", str(docx), "--resource-path", str(work),
                    "--reference-doc", str(times_reference(work))], cwd=work, check=True)
    html = work / f"{stem}{'_ieee' if a.ieee else ''}.html"
    subprocess.run(["pandoc", f"{stem}_html.tex", "-s", "--wrap=none", "-o", str(html)],
                   cwd=work, check=True)
    raw = html.read_text(encoding="utf-8")
    html.write_text(ieee_html(raw, figs + eqs, img_src, authors) if a.ieee
                    else polish_html(raw, figs + eqs, img_src),
                    encoding="utf-8", newline="\n")
    print(f"wrote {docx}\nwrote {html}\nimages in {work}: "
          + ", ".join(f[0] for f in figs + eqs))


if __name__ == "__main__":
    main()
