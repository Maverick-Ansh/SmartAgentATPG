#!/usr/bin/env python3
"""
fetchbib.py - fetch verified BibTeX from Crossref and enforce the
"conference papers only, no arXiv" rule.

Why this exists: hand-typing a reference list means hand-verifying every
venue, year and page range. Crossref gives all of that from a DOI or a title
search, plus a `type` field that tells us whether a work is actually a
conference paper.

Usage
-----
  python tools/fetchbib.py doi 10.1145/3649329.3656526
  python tools/fetchbib.py search "SmartATPG graph convolutional test pattern"
  python tools/fetchbib.py add  refs/refs.bib  10.1145/3649329.3656526  li2024smartatpg
  python tools/fetchbib.py audit refs/refs.bib

`audit` re-checks every entry in a .bib and flags anything that is not a
conference paper - the check a rigid reviewer will run by hand otherwise.
"""
import re
import sys

from habanero import Crossref, cn

MAILTO = "anshvivek2003@gmail.com"          # Crossref polite pool
CONFERENCE_TYPES = {"proceedings-article", "proceedings"}
cr = Crossref(mailto=MAILTO)


def _fmt(item):
    """One-line human summary of a Crossref record."""
    title = (item.get("title") or ["?"])[0]
    venue = (item.get("container-title") or ["?"])[0]
    year = item.get("issued", {}).get("date-parts", [[None]])[0][0]
    return f"{title}\n    venue : {venue}\n    year  : {year}\n    type  : {item.get('type')}\n    doi   : {item.get('DOI')}"


def lookup(doi):
    """Crossref lookup with the two failure modes that actually happen."""
    if doi.lower().startswith("10.48550"):
        raise SystemExit(
            "REJECT: 10.48550/* is an arXiv DOI (registered at DataCite, not\n"
            "Crossref). arXiv preprints violate the conference-only rule.\n"
            "If the work was later published, search for that version:\n"
            f'  python tools/fetchbib.py search "<title>"'
        )
    try:
        return cr.works(ids=doi)["message"]
    except Exception as exc:                            # noqa: BLE001
        if "404" in str(exc):
            raise SystemExit(
                f"Not in Crossref: {doi}\n"
                "Pre-~1995 IEEE conference papers often have no registered DOI.\n"
                "Search by title instead, or hand-write the entry:\n"
                '  python tools/fetchbib.py search "<title>"'
            ) from exc
        raise


def verdict(item):
    """Is this citable under the conference-only rule?"""
    t = item.get("type", "")
    venue = " ".join(item.get("container-title") or []).lower()
    if "arxiv" in venue or "arxiv" in (item.get("DOI") or "").lower():
        return "REJECT", "arXiv preprint"
    if t in CONFERENCE_TYPES:
        return "OK", "conference paper"
    # Springer registers LNCS/LNAI conference proceedings as book chapters.
    if t == "book-chapter" and ("lecture notes" in venue or "lncs" in venue):
        return "OK", "conference paper (LNCS proceedings, typed as book-chapter)"
    if t == "journal-article":
        return "WARN", "journal article - allowed only if no conference version exists"
    return "WARN", f"type '{t}'"


def bibtex_for(doi, key=None):
    bib = cn.content_negotiation(ids=doi, format="bibtex").strip()
    if key:
        bib = re.sub(r"^(@\w+\{)[^,]*,", rf"\g<1>{key},", bib, count=1)
    return bib


def cmd_doi(doi):
    item = lookup(doi)
    print(_fmt(item))
    v, why = verdict(item)
    print(f"    CHECK : {v} ({why})\n")
    print(bibtex_for(doi))


def cmd_search(query, n=5):
    res = cr.works(query_bibliographic=query, limit=n)
    for i, item in enumerate(res["message"]["items"], 1):
        v, why = verdict(item)
        print(f"[{i}] {v:6} {_fmt(item)}\n    ({why})\n")


def cmd_add(bibfile, doi, key):
    item = lookup(doi)
    v, why = verdict(item)
    print(f"{v}: {why}")
    if v == "REJECT":
        print("Refusing to add - violates the conference-only rule.")
        return 1
    entry = bibtex_for(doi, key)
    with open(bibfile, "a", encoding="utf-8") as fh:
        fh.write("\n" + entry + "\n")
    print(f"appended {key} -> {bibfile}")
    return 0


def parse_entries(text):
    """Split a .bib into (type, key, body) by counting braces.

    A regex like `@\\w+\\{.*?\\n\\}` silently drops every entry that Crossref
    returns on a single line - i.e. exactly the entries that have DOIs and are
    therefore the only ones the audit can actually check.
    """
    out = []
    for m in re.finditer(r"@(\w+)\s*\{", text):
        i = m.end() - 1                      # at the opening brace
        depth = 0
        for j in range(i, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    break
        else:
            continue                         # unbalanced; skip
        inner = text[i + 1:j]
        key = inner.split(",", 1)[0].strip()
        body = inner.split(",", 1)[1] if "," in inner else ""
        out.append((m.group(1), key, body))
    return out


def cmd_audit(bibfile):
    text = open(bibfile, encoding="utf-8").read()
    entries = parse_entries(text)
    bad = 0
    for etype, key, body in entries:
        m = re.search(r"(?:doi|DOI)\s*=\s*[{\"]([^}\"]+)", body)
        if not m:
            # No DOI means no Crossref check, so fall back to the entry type.
            # @article with no DOI is the case worth surfacing: it is a
            # journal reference hiding where the audit cannot reach it.
            if etype.lower() == "article":
                bad += 1
                print(f"  {key:22} WARN   @article, no DOI - journal reference, "
                      f"verify by hand")
            else:
                print(f"  {key:22} no DOI - not on Crossref (type @{etype})")
            continue
        try:
            item = cr.works(ids=m.group(1))["message"]
        except Exception as exc:                       # noqa: BLE001
            print(f"  {key:22} lookup failed: {exc}")
            continue
        v, why = verdict(item)
        if v != "OK":
            bad += 1
        print(f"  {key:22} {v:6} {why}")
    print(f"\n{len(entries)} entries, {bad} not conference papers.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    c = sys.argv[1]
    if c == "doi":
        cmd_doi(sys.argv[2])
    elif c == "search":
        cmd_search(sys.argv[2])
    elif c == "add":
        sys.exit(cmd_add(sys.argv[2], sys.argv[3], sys.argv[4]))
    elif c == "audit":
        sys.exit(cmd_audit(sys.argv[2]))
    else:
        print(__doc__)
        sys.exit(1)
