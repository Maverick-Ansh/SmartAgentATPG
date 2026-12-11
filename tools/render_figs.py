import re, subprocess, sys, json
from pathlib import Path
import pypdfium2 as pdfium
tex = Path(sys.argv[1]).read_text(encoding='utf8')
out = Path(sys.argv[2]); out.mkdir(exist_ok=True)
pre = tex[:tex.index('\\begin{document}')]
keep = []
for line in pre.splitlines():
    l = line.strip()
    if re.match(r'\\usepackage(\[[^\]]*\])?\{(cite|balance)\}', l): continue
    if re.match(r'\\(usepackage|usetikzlibrary|pgfplotsset|definecolor|colorlet|ctikzset|newcolumntype)', l): keep.append(line)
    if re.match(r'\\newcommand\{\\(sm|pv)\}', l): keep.append(line)
head = ("\\documentclass[10pt,border=2pt]{standalone}\n" + "\n".join(keep) +
        "\n\\begin{document}\n\\setlength{\\columnwidth}{252pt}\\setlength{\\linewidth}{252pt}\n")
pics = re.findall(r'\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}', tex, re.S)
info = {}
for i, p in enumerate(pics, 1):
    f = out / f'fig{i}.tex'
    f.write_text(head + p + "\n\\end{document}\n", encoding='utf8', newline='\n')
    r = subprocess.run([str(Path.home()/'bin'/'tectonic.exe'), '-X', 'compile', f.name], cwd=out, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-2000:], r.stderr[-2000:]); sys.exit(1)
    pdf = pdfium.PdfDocument(str(out / f'fig{i}.pdf'))
    w, h = pdf[0].get_size()
    pdf[0].render(scale=600/72).to_pil().convert('RGB').save(out / f'fig{i}.png', dpi=(600, 600))
    info[f'fig{i}'] = (w, h)
    print(f'fig{i}: {w:.1f} x {h:.1f} pt')
json.dump(info, open(out/'sizes.json','w'))
