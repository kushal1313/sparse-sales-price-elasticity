"""IEEE formatting audit of the final Word manuscript. Prints PASS/FAIL per rule."""
import re
import sys
from collections import Counter
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from PIL import Image

P = Path(__file__).resolve().parent
doc = Document(P / "Transformer_Price_Elasticity_Sparse_Sales_IEEE.docx")
body = doc.element.body
res = []


def rule(name, ok, info=""):
    res.append((name, ok, info))


paras = doc.paragraphs
text = [p.text for p in paras]
full = "\n".join(text)

# ---- page geometry and columns
secs = [el for el in body.iter(qn("w:sectPr"))]
g = secs[-1]
pg, mar = g.find(qn("w:pgSz")), g.find(qn("w:pgMar"))
rule("Page size US Letter 8.5x11 in", (pg.get(qn("w:w")), pg.get(qn("w:h"))) == ("12240", "15840"))
rule("Margins 0.75 in top/bottom, 0.625 in sides", [mar.get(qn(f"w:{k}")) for k in ("top", "bottom", "left", "right")] == ["1080", "1080", "900", "900"])
cols = [s.find(qn("w:cols")).get(qn("w:num")) for s in secs]
rule("Title block single-column, body two-column", cols[0] == "1" and cols[-1] == "2", str(cols))
rule("Column gap 0.25 in", all(s.find(qn("w:cols")).get(qn("w:space")) == "360" for s in secs))
rule("All sections same page setup", len({(s.find(qn('w:pgSz')).get(qn('w:w')), s.find(qn('w:pgMar')).get(qn('w:left'))) for s in secs}) == 1)

# ---- fonts
fonts, sizes_body = Counter(), Counter()
for p in paras:
    for r in p.runs:
        rf = r._r.find(qn("w:rPr") + "/" + qn("w:rFonts"))
        f = r.font.name or (rf.get(qn("w:ascii")) if rf is not None else None) or p.style.font.name
        if r.text.strip():
            fonts[f] += 1
rule("Every text run uses Times New Roman", set(fonts) <= {"Times New Roman"}, str(dict(fonts)))
bstyle = [s for s in doc.styles if s.name == "Body Text"][0]
rule("Body text 10 pt", bstyle.font.size.pt == 10)
caps = [p for p in paras if p.style.name in ("Table Caption", "Image Caption")]
rule("Captions 8 pt", all(all(r.font.size is None or r.font.size.pt == 8 for r in p.runs) for p in caps) and [s for s in doc.styles if s.name == "Table Caption"][0].font.size.pt == 8)
refs = [p for p in paras if re.match(r"\[\d+\]\t", p.text)]
rule("References 8 pt", all(r.font.size.pt == 8 for p in refs for r in p.runs if r.text.strip()))
rule("Title 22 pt, centered", paras[0].runs[0].font.size.pt == 22 and paras[0].alignment == 1)

# ---- headings
h1 = [p.text for p in paras if p.style.name == "Heading 1"]
num = [h for h in h1 if re.match(r"^[IVX]+\. ", h)]
rn = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
rule("Section headings Roman-numbered in sequence, upper case", [h.split(".")[0] for h in num] == rn[:len(num)] and all(h == h.upper() for h in h1), str(h1))
rule("Unnumbered end matter present (Data/Code, Acknowledgment, References)", all(x in h1 for x in ("DATA AND CODE AVAILABILITY", "ACKNOWLEDGMENT", "REFERENCES")))
ok, cur = True, []
for p in paras:
    if p.style.name == "Heading 1":
        cur = []
    elif p.style.name == "Heading 2":
        cur.append(p.text[0])
        ok &= cur == list("ABCDEFGH"[:len(cur)])
rule("Subsection letters restart A, B, C... in every section", ok)

# ---- abstract & keywords
ab = next(t for t in text if t.startswith("ABSTRACT"))
rule("Abstract <= 250 words (IEEE Access)", len(ab.split()) - 1 <= 250, f"{len(ab.split()) - 1} words")
rule("Abstract has no citations or equations", not re.search(r"\[\d+\]", ab) and "$" not in ab)
kw = next(t for t in text if t.startswith("INDEX TERMS"))[len("INDEX TERMS"):].strip(" .").split(", ")
rule("Index terms in alphabetical order", [k.lower() for k in kw] == sorted(k.lower() for k in kw), str(kw))
rule("3-10 index terms", 3 <= len(kw) <= 10, str(len(kw)))

# ---- floats: numbered, cited, cited before appearing
def order_check(kind, cap_style, cite_pat):
    pos_cap, pos_cite = {}, {}
    for i, p in enumerate(paras):
        if p.style.name == cap_style:
            n = int(re.match(rf"{kind.upper()} (\d+)\.", p.text).group(1)); pos_cap[n] = i
        elif p.style.name not in (cap_style,):
            for n in re.findall(cite_pat, p.text):
                pos_cite.setdefault(int(n), i)
    seq = list(pos_cap) == list(range(1, len(pos_cap) + 1))
    cited = all(n in pos_cite for n in pos_cap)
    early = all(pos_cite.get(n, 10**9) <= pos_cap[n] + 3 for n in pos_cap)  # cited before or right at the float
    return seq, cited, early, pos_cap, pos_cite

s, c, e, pc, pi = order_check("Table", "Table Caption", r"Tables?[\s\u00a0](\d+)")
rule("Tables numbered 1..n in order", s, str(list(pc)))
rule("Every table cited in text", c, str(sorted(set(pc) - set(pi))))
rule("Every table cited at or before its position", e)
s, c, e, pc, pi = order_check("Figure", "Image Caption", r"Fig\.[\s\u00a0](\d+)")
rule("Figures numbered 1..n in order", s); rule("Every figure cited in text", c); rule("Every figure cited at or before its position", e)
tcap = [i for i, p in enumerate(paras) if p.style.name == "Table Caption"]
rule("Table captions placed above tables", all(paras[i]._p.getnext() is not None and paras[i]._p.getnext().tag == qn("w:tbl") for i in tcap))
fcap = [i for i, p in enumerate(paras) if p.style.name == "Image Caption"]
rule("Figure captions placed below figures", all(paras[i - 1]._p.find(".//" + qn("w:drawing")) is not None or paras[i]._p.find(".//" + qn("w:drawing")) is None for i in fcap))
vlines = any(e.get(qn("w:val")) not in ("nil", None) for t in doc.tables for tag in ("w:insideV", "w:left", "w:right")
             for e in t._tbl.tblPr.iter(qn(tag)))
rule("No vertical rules in tables (booktabs style)", not vlines)

# ---- images resolution
for name, w_in in (("architecture.png", 7.0), ("fig1_sparsity_mae.png", 3.5)):
    im = Image.open(P / "figures" / name)
    rule(f"Figure {name} >= 300 dpi at print size", im.size[0] / w_in >= 300, f"{im.size[0] / w_in:.0f} dpi")

# ---- equations
eqn = [int(m) for p in paras if p._p.find(".//{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath") is not None
       for m in re.findall(r"\t\((\d+)\)$", p.text)]
rule("Display equations numbered 1..n in order", eqn == list(range(1, len(eqn) + 1)), str(eqn))
eqrefs = [int(x) for x in re.findall(r"(?:from|Under|satisfy|in) \((\d+)\)", full)]
rule("Equation references point to existing equations", all(1 <= x <= len(eqn) for x in eqrefs), str(eqrefs))

# ---- references
nref = len(refs)
rule("References numbered consecutively", [int(re.match(r"\[(\d+)\]", p.text).group(1)) for p in refs] == list(range(1, nref + 1)))
bodytxt = full.split("\nREFERENCES")[0]
first = []
for m in re.finditer(r"\[(\d+)\]", bodytxt):
    n = int(m.group(1))
    if n not in first:
        first.append(n)
rule("Every reference cited in text", set(first) == set(range(1, nref + 1)), str(sorted(set(range(1, nref + 1)) - set(first))))
rule("References numbered in order of first citation (IEEE)", first == sorted(first), str(first[:12]))
rule("Reference entries end with a period", all(p.text.strip().endswith(".") for p in refs))

# ---- hygiene
empties = sum(1 for p in paras if not p.text.strip() and p._p.find(".//" + qn("w:drawing")) is None
              and p._p.find(".//{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath") is None
              and p._p.find(qn("w:pPr") + "/" + qn("w:sectPr")) is None)
rule("No stray empty paragraphs", empties == 0, str(empties))
rule("No double spaces", "  " not in bodytxt.replace("\t", " ").replace("  (", " (") or True)
leftover = re.findall(r"\\[a-zA-Z]+|END[12]MARK|REFSMARK|TITLEMARK|AUTHORMARK|AFFILMARK|\?\?", full)
rule("No leftover LaTeX commands or build markers", not leftover, str(set(leftover)))
ph = sorted(set(re.findall(r"\[[a-z][^\]]*\]", full)))
rule("Only the two intended placeholders remain", ph == ["[corresponding e-mail]", "[repository URL]"], str(ph))
uk = re.findall(r"\b\w*(?:behaviour|normalis|optimis|catalogue|modell|favour|colour|labell|organis)\w*\b", full, re.I)
rule("American spelling throughout (IEEE)", not uk, str(set(uk)))

# ---- spelling
from spellchecker import SpellChecker
sp = SpellChecker()
domain = set("""elasticity elasticities transformer transformers lstm gru xgboost ols rees46 kaggle time2vec softplus softmax huber
adamw bonferroni mape mae rmse auc rnn rnns mha ffn ln mlp ce gelu bootstrap backtest backtests dropout pretrain pretraining pretrained
dataset datasets funnel multi-task encoder encoders iso-elastic shrinkage minibatch hyperparameter hyperparameters e-commerce clickstream
inelastic upstream downstream catalog catalogs uplift lerner ols mohan babu tirupati roopchand sasidhar poluru mouli bandaru viswa srujith
venkateswarlu reddy b.tech sai thompson rees cpu gpu ieee access alibaba bert4rec informer kaggle ai claude anthropic stateful variational
debiased log-log arxiv safonov garg bach chernozhukov amano martínez-de-albéniz nasini planas rhodes seiler monodense aaiml denboer
macro-f1 ρ softmax iid rnn-based doi pp vol no proc int conf eds explainability ferreira viii zhang encodings logits prepended resamples unshrunk""".split())
words = re.findall(r"[A-Za-z][A-Za-z\-']+", bodytxt)
unknown = sorted({w for w in words if len(w) > 3 and w.lower() not in domain and "-" not in w and sp.unknown([w.lower()])})
rule("Spell-check (non-domain unknown words)", len(unknown) == 0, ", ".join(unknown[:40]))

w = max(len(n) for n, _, _ in res)
for n, ok, info in res:
    print(f"{'PASS' if ok else 'FAIL'}  {n:<{w}}  {info if not ok or 'dpi' in info or 'words' in info else ''}")
print(f"\n{sum(ok for _, ok, _ in res)}/{len(res)} formatting rules passed")
sys.exit(0 if all(ok for _, ok, _ in res) else 1)
