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
    author = command_arg(body, "author")
    names = re.findall(r"\\IEEEauthorblockN\{([^}]*)\}", author)
    blocks = []
    for m in re.finditer(r"\\IEEEauthorblockA\s*\{", author):
        lines = [re.sub(r"\\textit\{(.*?)\}", r"\1", x).strip()
                 for x in braced(author, m.end() - 1)[0].split("\\\\")]
        blocks.append([x for x in lines if x])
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
    return body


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


def polish_html(html, images, img_base):
    """Google's HTML import keeps inline styles but drops <style>, <caption>
    and <figcaption>. So: absolute image URLs with explicit pixel sizes,
    captions as centred paragraphs, inline Times text and table rules."""
    for name, w, h in images:
        k = FIG_SCALE if name.startswith("fig") else 1.0
        css_w, css_h = round(w / DPI * 96 * k), round(h / DPI * 96 * k)
        src = f"{img_base.rstrip('/')}/{name}" if img_base else name
        html = re.sub(rf'<img src="{re.escape(name)}"[^>]*>',
                      f'<img src="{src}" width="{css_w}" height="{css_h}">', html)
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
    html = re.sub(r"<style>.*?</style>\s*", "", html, flags=re.S)
    html = html.replace("<span>[</span>", "[").replace("<span>]</span>", "]")
    html = html.replace('<span class="smallcaps">', '<span style="font-variant:small-caps">')
    # the import ignores classes and ids: drop them so the upload stays small
    html = re.sub(r'<span\s+class="math inline">(.*?)</span>', r"\1", html, flags=re.S)
    html = re.sub(r'<(h[1-6]) class="unnumbered"\s+id="[^"]*">', r"<\1>", html)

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tex", type=Path)
    ap.add_argument("--out", type=Path, help="output dir (default: next to the .tex)")
    ap.add_argument("--img-base", default="", help="public URL folder holding fig*.png")
    a = ap.parse_args()

    src = strip_comments(a.tex.read_text(encoding="utf-8"))
    preamble, body = src.split("\\begin{document}", 1)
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
    body = front_matter(body)
    for cmd in ("balance", "IEEEoverridecommandlockouts"):
        body = body.replace("\\" + cmd, "")

    # equations last: their \label must survive until the numbering above
    docx_body, _ = replace_equations(body)
    html_body, eqs = replace_equations(body, preamble, work)
    docx_body, html_body = (re.sub(r"\\label\{[^}]*\}", "", b) for b in (docx_body, html_body))

    stem = a.tex.stem
    (work / f"{stem}_docx.tex").write_text(preamble + "\\begin{document}" + docx_body,
                                           encoding="utf-8", newline="\n")
    (work / f"{stem}_html.tex").write_text(preamble + "\\begin{document}" + html_body,
                                           encoding="utf-8", newline="\n")
    docx = out / f"{stem}.docx"
    subprocess.run(["pandoc", f"{stem}_docx.tex", "-o", str(docx), "--resource-path", str(work),
                    "--reference-doc", str(times_reference(work))], cwd=work, check=True)
    html = work / f"{stem}.html"
    subprocess.run(["pandoc", f"{stem}_html.tex", "-s", "--wrap=none", "-o", str(html)],
                   cwd=work, check=True)
    html.write_text(polish_html(html.read_text(encoding="utf-8"), figs + eqs, a.img_base),
                    encoding="utf-8", newline="\n")
    print(f"wrote {docx}\nwrote {html}\nimages in {work}: "
          + ", ".join(f[0] for f in figs + eqs))


if __name__ == "__main__":
    main()
