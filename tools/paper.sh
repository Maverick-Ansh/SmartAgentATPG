#!/usr/bin/env bash
# paper.sh - the four things we actually do to a paper.
#
#   ./tools/paper.sh build  paper/survey_short.tex     fast build (tectonic)
#   ./tools/paper.sh pdflatex paper/survey_short.tex   pdflatex+bibtex build
#   ./tools/paper.sh diff   old.tex new.tex            marked-up change PDF
#   ./tools/paper.sh submit paper/survey_short.pdf     IEEE PDF eXpress prep
#   ./tools/paper.sh docx   paper/survey_short.tex     .docx for Word markup
#
# Run from the repo root. Must run under Git Bash: latexmk and latexdiff are
# Perl scripts and MiKTeX cannot find a Perl interpreter from PowerShell.
set -euo pipefail

MIKTEX="/c/Users/ANSH/AppData/Local/Programs/MiKTeX/miktex/bin/x64"
GSBIN="/c/Users/ANSH/gs/bin"
export PATH="$MIKTEX:$GSBIN:$PATH"

cmd="${1:-}"; shift || true

case "$cmd" in
  build)
    tectonic -X compile "$1"
    ;;

  pdflatex)
    d=$(dirname "$1"); f=$(basename "$1")
    ( cd "$d" && latexmk -pdf -interaction=nonstopmode -halt-on-error "$f" )
    ;;

  diff)
    # $1 = old .tex, $2 = new .tex -> diff.pdf with additions underlined and
    # deletions struck through. This is what you send a supervisor who asks
    # "what changed?".
    out="${3:-diff}"
    latexdiff "$1" "$2" > "$out.tex"
    d=$(dirname "$out"); f=$(basename "$out")
    ( cd "$d" && latexmk -pdf -interaction=nonstopmode "$f.tex" >/dev/null )
    echo "wrote $out.pdf"
    ;;

  submit)
    # IEEE PDF eXpress rejects PDFs with unembedded fonts or a too-new PDF
    # version. Normalise to 1.4 and force every font to embed.
    # MSYS_NO_PATHCONV stops Git Bash rewriting /prepress into a Windows path.
    in="$1"; out="${in%.pdf}_ieee.pdf"
    MSYS_NO_PATHCONV=1 gswin64c -q -dNOPAUSE -dBATCH -sDEVICE=pdfwrite \
      -dCompatibilityLevel=1.4 -dPDFSETTINGS=/prepress \
      -dEmbedAllFonts=true -dSubsetFonts=true \
      -sOutputFile="$out" "$in"
    python - "$out" <<'PY'
import sys, pypdf
r = pypdf.PdfReader(sys.argv[1]); bad = set()
for pg in r.pages:
    for k, v in (pg.get("/Resources", {}).get("/Font", {}) or {}).items():
        d = v.get_object()
        fd = d.get("/FontDescriptor") or (
            d.get("/DescendantFonts") and
            d["/DescendantFonts"][0].get_object().get("/FontDescriptor"))
        if not (fd and any(x in fd for x in ("/FontFile", "/FontFile2", "/FontFile3"))):
            bad.add(str(d.get("/BaseFont")))
print(f"{sys.argv[1]}: {len(r.pages)} pages, "
      + ("ALL FONTS EMBEDDED - ok for PDF eXpress" if not bad
         else f"NOT EMBEDDED: {sorted(bad)}"))
PY
    ;;

  docx)
    # figures, numbering and citations survive only through tex2doc.py
    # (plain pandoc drops TikZ and prints \ref / \cite keys). Writes
    # <stem>_pandoc.docx and the Google Docs HTML; extra args (--ieee,
    # --img-urls, --img-base) are passed through. IEEE look in Google Docs:
    # import the --ieee HTML, then apply tools/gdoc_ieee.py's requests.
    python tools/tex2doc.py "$@"
    ;;

  *)
    sed -n '2,14p' "$0" | sed 's/^# \?//'
    exit 1
    ;;
esac
