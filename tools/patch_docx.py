"""Patch the submitted SmartPODEM .docx in place of a rebuild.

Fixes the Google-Docs export font bug (runs with math symbols were set in
Gungsuh), drops the degree line from the author block, adds Sakthivel R,
swaps Figs. 1-4 for the new LaTeX renders, rewrites the Fig. 1 and Fig. 3
captions, renumbers citations and inserts 8 journal references.

  python patch_docx.py IN.docx FIGDIR OUT.docx
"""
import copy
import json
import re
import sys
import zipfile
from lxml import etree

src, figdir, dst = sys.argv[1:4]
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS = {'w': W,
      'wp': 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing',
      'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
      'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
q = lambda tag: '{%s}%s' % (W, tag)

zin = zipfile.ZipFile(src)
xml = zin.read('word/document.xml').decode('utf8')

# 1. font bug: every Gungsuh run back to Times New Roman --------------------
n_g = xml.count('"Gungsuh"')
xml = xml.replace('"Gungsuh"', '"Times New Roman"')
print('Gungsuh attrs replaced:', n_g)

root = etree.fromstring(xml.encode('utf8'))
body = root.find(q('body'))


def ptext(p):
    return ''.join(t.text or '' for t in p.iter(q('t')))


def all_paras():
    return list(root.iter(q('p')))


def find_para(start):
    hits = [p for p in all_paras() if ptext(p).startswith(start)]
    assert len(hits) == 1, (start, len(hits))
    return hits[0]


def replace_in_runs(old, new):
    hits = [t for t in root.iter(q('t')) if t.text and old in t.text]
    assert len(hits) == 1, (old, len(hits))
    hits[0].text = hits[0].text.replace(old, new)


# 2. author block ------------------------------------------------------------
tbl = body.find(q('tbl'))
row1 = tbl.find(q('tr'))
for tc in row1.findall(q('tc')):
    for p in tc.findall(q('p')):
        if ptext(p).startswith('B.Tech'):
            tc.remove(p)
row2 = copy.deepcopy(row1)
cells = row2.findall(q('tc'))
for tc in (cells[0], cells[2]):
    ps = tc.findall(q('p'))
    for p in ps[1:]:
        tc.remove(p)
    for r in ps[0].findall(q('r')):
        ps[0].remove(r)
mid = cells[1].findall(q('p'))
assert ptext(mid[0]) == 'P Manoj Kumar' and ptext(mid[-1]).startswith('pragallapati')
list(mid[0].iter(q('t')))[0].text = 'Sakthivel R'
list(mid[-1].iter(q('t')))[0].text = 'rsakthivel@vit.ac.in'
for t in list(mid[0].iter(q('t')))[1:] + list(mid[-1].iter(q('t')))[1:]:
    t.text = ''
# a little air between the two author rows
for tc in cells:
    p0 = tc.find(q('p'))
    ppr = p0.find(q('pPr'))
    sp = ppr.find(q('spacing'))
    if sp is None:
        sp = etree.SubElement(ppr, q('spacing'))
        ppr.remove(sp)
        ppr.insert(2, sp)
    sp.set(q('before'), '200')
row1.addnext(row2)

# 3. small wording fixes -----------------------------------------------------
replace_in_runs('If the outputs don’t match', 'If the outputs do not match')
replace_in_runs('If there’s a tie', 'If there is a tie')

# 4. citation renumbering (8 new refs at 10, 11, 21-24, 26, 28) -------------
def newnum(k):
    if k <= 9:
        return k
    if k <= 18:
        return k + 2
    if k == 19:
        return 25
    if k == 20:
        return 27
    return k + 8


n_c = 0
for t in root.iter(q('t')):
    if t.text and re.search(r'\[\d+\]', t.text):
        t.text, n = re.subn(r'\[(\d+)\]', lambda m: '[%d]' % newnum(int(m.group(1))), t.text)
        n_c += n
print('citation brackets renumbered:', n_c)

replace_in_runs('all improve how this search chooses and prunes.',
                'all improve how this search chooses and prunes. Parallel ATPG splits the '
                'fault list across many processor threads to cut the run time [10], [11].')
old_rw = ('Large language models have been tried as ATPG agents [20]. In satisfiability solving, '
          'NeuroSAT learned to predict whether a formula can be satisfied [25], and network '
          'predictions have guided the branching of a classical SAT solver [27].')
new_rw = ('Large language models have been tried as ATPG agents [20]. Learning and search also '
          'appear around the test flow, outside the search for a single fault. A stacking '
          'ensemble, which combines the votes of several classifiers, detects faults in digital '
          'logic circuits from features inspired by SAT solving [21]. Ant colony optimization '
          'orders and trims test patterns to lower the power drawn during test [22], and a '
          'feedback-driven choice of test clock keeps pattern sets compact for small delay '
          'defects [23]. A recent survey covers machine learning across the design automation '
          'flow for FPGAs [24]. In satisfiability solving, NeuroSAT learned to predict whether a '
          'formula can be satisfied [25], and a later model adds Transformer and recurrent layers '
          'to the same prediction [26]. Network predictions have also guided the branching of a '
          'classical SAT solver [27], and a self-organizing map network clusters the structure '
          'of a SAT problem so that it can be split into parts and solved faster [28].')
replace_in_runs(old_rw, new_rw)

# 5. new reference entries --------------------------------------------------
NEW = {
    '[12] Y. Ma': [
        ('[10] L. Y.-Z. Lin and C. H.-P. Wen, “Unleashing parallelism with minimal test '
         'inflation in multi-threaded test pattern generation,” ', 'IEEE Access',
         ', vol. 6, pp. 49269–49281, 2018.'),
        ('[11] L. Y.-Z. Lin, C. C.-H. Hsu, and C. H.-P. Wen, “P4-TPG: Accelerating '
         'deterministic parallel test pattern generation by preemptive, proactive, and '
         'preventive schedulings,” ', 'IEEE Access', ', vol. 7, pp. 6816–6830, 2019.')],
    '[25] D. Selsam, M. Lamm': [
        ('[21] S. Thangaganesan Chandradevi and D. Ramachandran, “SAT-inspired feature '
         'engineering with stacking ensemble learning for fault detection in digital logic '
         'circuits,” ', 'Sci. Rep.', ', vol. 16, Art. no. 20600, May 2026.'),
        ('[22] S. Asha Pon and V. Jeyalakshmi, “Test pattern optimization scheme based on '
         'hybrid ant colony optimization,” ', 'Sci. Rep.', ', vol. 15, Art. no. 34453, Oct. 2025.'),
        ('[23] P. Muthukrishnan and S. Sathasivam, “Compact pattern set generation for '
         'accelerated small delay defect testing,” ', 'Results Eng.',
         ', vol. 23, Art. no. 102810, Sep. 2024.'),
        ('[24] A. Biscontini, E. Popovici, and A. Temko, “Machine learning for FPGA electronic '
         'design automation,” ', 'IEEE Access', ', vol. 12, pp. 182640–182662, 2024.')],
    '[27] D. Selsam and N. Bj': [
        ('[26] W. Chang, M. Guo, and J. Luo, “Predicting the satisfiability of Boolean formulas '
         'by incorporating gated recurrent unit (GRU) in the Transformer framework,” ',
         'PeerJ Comput. Sci.', ', vol. 10, Art. no. e2169, Aug. 2024.')],
    '[29] Y. Sun': [
        ('[28] S. Yun and X. Wang, “Multi-step partitioning combined with SOM neural '
         'network-based clustering technique effectively improves SAT solver performance,” ',
         'PeerJ Comput. Sci.', ', vol. 11, Art. no. e3076, Aug. 2025.')],
}
template = find_para('[12] Y. Ma')
truns = template.findall(q('r'))
assert len(truns) == 3 and truns[1].find(q('rPr')).find(q('i')) is not None
for anchor, entries in NEW.items():
    ap = find_para(anchor)
    for a, b, c in entries:
        p = copy.deepcopy(template)
        for r, txt in zip(p.findall(q('r')), (a, b, c)):
            ts = list(r.iter(q('t')))
            ts[0].text = txt
            ts[0].set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
        ap.addprevious(p)

# check the reference list now runs [1]..[40] in order
refs = [ptext(p) for p in all_paras() if re.match(r'\[\d+\] [A-Z]', ptext(p))]
nums = [int(re.match(r'\[(\d+)\]', r).group(1)) for r in refs]
assert nums == list(range(1, 41)), nums
print('reference list: [1]..[40] in order')

# 6. captions ------------------------------------------------------------------
def rebuild_caption(start, segs):
    p = find_para(start)
    rs = p.findall(q('r'))
    plain = next(r for r in rs if r.find(q('rPr')).find(q('i')) is None)
    ital = next(r for r in rs if r.find(q('rPr')).find(q('i')) is not None)
    for r in rs:
        p.remove(r)
    for txt, it in segs:
        r = copy.deepcopy(ital if it else plain)
        t = list(r.iter(q('t')))[0]
        t.text = txt
        t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
        p.append(r)


I = lambda s: (s, True)
P = lambda s: (s, False)
rebuild_caption('Fig. 1. A test for the fault', [
    P('Fig. 1. A test for the fault '), I('s'), P('/0. Activation needs '), I('s'), P(' = 1, so '),
    I('a'), P(' = '), I('b'), P(' = 1 (blue wires). Propagation needs the side inputs (green wires) '
    'at their non-controlling values, 1 on the second AND gate (here '), I('c'),
    P(' = 1) and 0 on the OR gate ('), I('e'), P(' = 0). '), I('D'),
    P(' marks a wire that is 1 in the good circuit and 0 in the faulty one, and the red wires carry '
      'it to the output. Input '), I('d'), P(' is a don’t-care.')])
rebuild_caption('Fig. 3. The steered backtrace', [
    P('Fig. 3. The steered backtrace at one gate. '), I('v̂'),
    P(' is the input’s value when the network’s vector is simulated, and '), I('CC'),
    P(' is its SCOAP cost for the needed value. The thick blue wire is the input the steered '
      'backtrace follows, and the thin gray wire is the input SCOAP alone would follow. In (a) it '
      'follows the input that the vector has already set to 0. In (b) it first follows the input '
      'that the vector sets wrong.')])

# 7. figures -----------------------------------------------------------------
sizes = json.load(open(figdir + '/sizes.json'))
FIGS = {'rId7': ('image5.png', 'fig1'), 'rId9': ('image8.png', 'fig2'),
        'rId11': ('image6.png', 'fig3'), 'rId13': ('image7.png', 'fig4')}
for rid, (media, fig) in FIGS.items():
    blip = root.xpath('//a:blip[@r:embed="%s"]' % rid, namespaces=NS)
    assert len(blip) == 1, rid
    inline = blip[0].xpath('ancestor::wp:inline', namespaces=NS)[0]
    w_pt, h_pt = sizes[fig]
    cx, cy = str(round(w_pt * 12700)), str(round(h_pt * 12700))
    for e in inline.xpath('./wp:extent | .//a:xfrm/a:ext', namespaces=NS):
        e.set('cx', cx)
        e.set('cy', cy)

# 8. layout ----------------------------------------------------------------
# Fig. 2 is taller now: let section IV-A and IV-B text fill the column first.
fig2_img = root.xpath('//a:blip[@r:embed="rId9"]', namespaces=NS)[0].xpath(
    'ancestor::w:p', namespaces=NS)[0]
fig2_cap = fig2_img.getnext()
assert ptext(fig2_cap).startswith('Fig. 2. The SmartPODEM flow')
presearch = find_para('One forward pass gives ')
presearch.addnext(fig2_img)
fig2_img.addnext(fig2_cap)
# the hard page break before Table III was a fix for the old Google Docs
# layout. It now leaves half a column empty.
tab3_para = find_para('Table III lists the methods.')
brs = tab3_para.findall('.//' + q('br'))
assert len(brs) == 1 and brs[0].get(q('type')) == 'page'
brs[0].getparent().remove(brs[0])
# keep the Table III block whole
tab3 = tab3_para.getnext()
while tab3.tag != q('tbl'):
    tab3 = tab3.getnext()
assert ptext(tab3).startswith('TABLE III')
for tr in tab3.iter(q('tr')):
    trpr = tr.find(q('trPr'))
    if trpr is None:
        trpr = etree.SubElement(tr, q('trPr'))
        tr.remove(trpr)
        tr.insert(0, trpr)
    cs = trpr.find(q('cantSplit'))
    if cs is None:
        cs = etree.SubElement(trpr, q('cantSplit'))
    cs.set(q('val'), '1')

out_xml = etree.tostring(root, xml_declaration=True, encoding='UTF-8', standalone=True)
assert b'Gungsuh' not in out_xml
repl = {'word/document.xml': out_xml}
for rid, (media, fig) in FIGS.items():
    repl['word/media/' + media] = open(f'{figdir}/{fig}.png', 'rb').read()

with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        zout.writestr(item, repl.get(item.filename, zin.read(item.filename)))
print('wrote', dst)
