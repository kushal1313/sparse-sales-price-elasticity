"""Build the IEEE-Access-style Word manuscript from the LaTeX sources.

LaTeX -> (flatten, resolve refs/cites from preview.aux) -> pandoc (native Word equations) -> python-docx layout:
Letter page, single-column title block, two-column body, full-width wide floats, Times New Roman,
IEEE heading numbering, numbered equations, 'TABLE n.'/'FIGURE n.' captions, booktabs-style tables,
IEEE reference list, author biographies.

    python paper/build_docx.py     (run preview.tex through pdflatex+bibtex first, for preview.aux)
"""
import copy
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

P = Path(__file__).resolve().parent
OUT = P / "Behavioral_Elasticity_Transformer_IEEE.docx"
FONT = "Times New Roman"
ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]

# ---------------------------------------------------------------- 1. labels and citation numbers
aux = (P / "preview.aux").read_text()
labels = {k: v for k, v in re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}", aux)}
cites = {k: int(v) for k, v in re.findall(r"\\bibcite\{([^}]+)\}\{(\d+)\}", aux)}


def sec_ref(num):
    parts = num.split(".")
    s = ROMAN[int(parts[0])]
    if len(parts) > 1:
        s += "-" + "ABCDEFGH"[int(parts[1]) - 1]
    return s


def cite_repl(m):
    nums = sorted(cites[k.strip()] for k in m.group(1).split(","))
    return ", ".join(f"[{n}]" for n in nums)


# ---------------------------------------------------------------- 2. flatten + rewrite LaTeX
def inp(name):
    return (P / name).read_text()


body = inp("sec_method.tex") + "\n" + inp("sec_results.tex")
body = body.replace(r"\input{seeds_text.tex}", inp("seeds_text.tex"))
for f in re.findall(r"\\input\{(tables/[^}]+)\}", body):
    body = body.replace(r"\input{%s}" % f, inp(f))

# wide floats -> full-width single-column region markers
body = re.sub(r"\\begin\{figure\*\}.*?\\input\{figures/architecture.tex\}.*?\\caption\{(.*?)\}\s*\\label\{fig:arch\}\s*\\end\{figure\*\}",
              lambda m: "\n\nEND2MARK\n\n\\begin{figure}\\centering\\includegraphics[width=7in]{figures/architecture.png}\\caption{%s}\\end{figure}\n\nEND1MARK\n\n" % m.group(1),
              body, flags=re.S)
body = re.sub(r"\\begin\{table\*\}(.*?)\\end\{table\*\}", lambda m: "\n\nEND2MARK\n\n\\begin{table}" + m.group(1) + "\\end{table}\n\nEND1MARK\n\n", body, flags=re.S)
body = re.sub(r"\\resizebox\{\\columnwidth\}\{!\}\{(\\begin\{tabular\}.*?\\end\{tabular\})\}", r"\1", body, flags=re.S)
body = body.replace(r"\IEEEPARstart{D}{ynamic}", "Dynamic")
body = re.sub(r"(?<!\\)%[^\n]*", "", body)  # comments

# cross references
body = re.sub(r"\\cite\{([^}]+)\}", cite_repl, body)
body = re.sub(r"Section~\\ref\{([^}]+)\}", lambda m: "Section~" + sec_ref(labels[m.group(1)]), body)
body = re.sub(r"Sections~\\ref\{([^}]+)\}", lambda m: "Sections~" + sec_ref(labels[m.group(1)]), body)
body = re.sub(r"\\ref\{(tab:[^}]+|fig:[^}]+|eq:[^}]+)\}", lambda m: labels[m.group(1)], body)
body = re.sub(r"\\label\{[^}]+\}", "", body)
body = body.replace(r"\scriptsize", "")
body = re.sub(r"\\operatorname\{([^}]*)\}", r"\\text{\1}", body)

# headings: IEEE numbering
cnt = {"s": 0, "ss": 0}


def head(m):
    kind, star, title = m.group(1), m.group(2), m.group(3)
    if star:
        return "\\section*{%s}" % title.upper()
    if kind == "section":
        cnt["s"] += 1; cnt["ss"] = 0
        return "\\section*{%s. %s}" % (ROMAN[cnt["s"]], title.upper())
    cnt["ss"] += 1
    return "\\subsection*{%s. %s}" % ("ABCDEFGH"[cnt["ss"] - 1], title)


body = re.sub(r"\\(section|subsection)(\*?)\{([^}]*)\}", head, body)

# align -> separate equations (each gets its own number)
body = re.sub(r"\\begin\{align\}(.*?)\\end\{align\}",
              lambda m: "\n".join("\\begin{equation}%s\\end{equation}" % l.replace("&", "") for l in m.group(1).split(r"\\")),
              body, flags=re.S)

# abstract / keywords
ab = inp("abstract.tex")
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", ab, re.S).group(1).strip()
keywords = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", ab, re.S).group(1).strip()
title = re.search(r"\\title\{([^}]*)\}", inp("main.tex")).group(1)

front = (f"TITLEMARK {title}\n\n"
         "AUTHORMARK Bandaru Viswa Srujith Sai, V. Roopchand, V. Sasidhar, Poluru Mouli, and P. Venkateswarlu Reddy\n\n"
         "AFFILMARK Department of Computer Science and Engineering, School of Computing, Mohan Babu University, Tirupati 517102, India\n\n"
         "AFFILMARK Corresponding author: P. Venkateswarlu Reddy ([corresponding e-mail])\n\n"
         f"\\textbf{{ABSTRACT}} {abstract}\n\n\\textbf{{INDEX TERMS}} {keywords}\n\nEND1MARK\n\n")


# ---------------------------------------------------------------- 3. IEEE references from bib
def parse_bib(txt):
    out = {}
    for entry in re.split(r"\n(?=@)", "\n" + txt):
        mm = re.match(r"\s*@(\w+)\{([^,]+),(.*)", entry, re.S)
        if not mm:
            continue
        typ, key, fields = mm.groups()
        d = {"_etype": typ.lower()}
        for k, v in re.findall(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", fields):
            d[k.lower()] = re.sub(r"[{}]", "", v).replace("\\&", "&").replace("--", "–").replace('\\"e', "ë").replace("\\i", "ı").replace('\\"O', "Ö").replace("\\L", "Ł").replace("\\url", "").replace("\\'i", "í").replace("\\'e", "é")
        out[key.strip()] = d
    return out


def ieee_names(a):
    names = []
    for n in a.split(" and "):
        last, first = [x.strip() for x in n.split(",", 1)]
        names.append(f"{first} {last}")
    if len(names) > 6:
        return names[0] + " et al."
    return names[0] if len(names) == 1 else (", ".join(names[:-1]) + (", and " if len(names) > 2 else " and ") + names[-1])


bib = parse_bib(inp("refs.bib"))
refs = []
for key, n in sorted(cites.items(), key=lambda kv: kv[1]):
    b = bib[key]
    a, t, y = ieee_names(b["author"]), b["title"], b["year"]
    if b["_etype"] == "article":
        j = b["journal"]
        if j.startswith("arXiv"):
            s = f"{a}, “{t},” {j}, {y}."
        else:
            s = f"{a}, “{t},” *{j}*"
            s += f", vol. {b['volume']}" if "volume" in b else ""
            s += f", no. {b['number']}" if "number" in b else ""
            s += f", pp. {b['pages']}" if "pages" in b else ""
            s += f", {y}."
            if "doi" in b:
                s += f" doi: {b['doi']}."
    elif b["_etype"] == "inproceedings":
        s = f"{a}, “{t},” in *{b['booktitle']}*"
        s += f", vol. {b['volume']}" if "volume" in b else ""
        s += f", pp. {b['pages']}" if "pages" in b else ""
        s += f", {y}."
        s += f" {b['note']}." if "note" in b else ""
    elif b["_etype"] == "techreport":
        s = f"{a}, “{t},” {b['type']} {b['number']}, {b['institution']}, London, U.K., {y}."
    elif b["_etype"] == "book":
        s = f"{a}, *{t}*. {b['address']}: {b['publisher']}, {y}."
    else:
        s = f"{a}, “{t},” {b['howpublished']}, {y}."
    refs.append((n, s))

# ---------------------------------------------------------------- 4. pandoc
bios = re.sub(r"(?<!\\)%[^\n]*", "", inp("bios.tex")).replace(r"\section*{Author Biographies}", "")
tex = (r"\documentclass{article}\usepackage{amsmath,amssymb,booktabs,graphicx}\begin{document}" + "\n" + front + body
       + "\n\\section*{REFERENCES}\n\nREFSMARK\n\n\\section*{AUTHOR BIOGRAPHIES}\n" + bios + "\n\\end{document}")
(P / "build").mkdir(exist_ok=True)
(P / "build" / "flat.tex").write_text(tex)
subprocess.run(["pandoc", "build/flat.tex", "-f", "latex", "-t", "docx", "-o", "build/raw.docx", "--resource-path", str(P)],
               cwd=P, check=True)

# ---------------------------------------------------------------- 5. layout with python-docx
doc = Document(P / "build" / "raw.docx")
st = doc.styles


def style_font(name, size, bold=None, italic=None, color=RGBColor(0, 0, 0), caps=None):
    if name not in [s.name for s in st]:
        return None
    s = next(x for x in st if x.name == name)
    f = s.font
    f.name = FONT; f.size = Pt(size); f.color.rgb = color
    if bold is not None: f.bold = bold
    if italic is not None: f.italic = italic
    if caps is not None: f.all_caps = caps
    rpr = s.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    return s


for name in ("Normal", "Body Text", "First Paragraph", "Compact"):
    s = style_font(name, 10)
    if s:
        pf = s.paragraph_format
        pf.space_before = Pt(0); pf.space_after = Pt(0); pf.line_spacing = 1.0
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf.first_line_indent = Inches(0.17) if name in ("Body Text",) else (Inches(0) if name == "First Paragraph" else None)
for name, size, b, i in (("Heading 1", 10, True, False), ("Heading 2", 10, False, True)):
    s = style_font(name, size, b, i)
    pf = s.paragraph_format
    pf.space_before = Pt(10 if name == "Heading 1" else 6); pf.space_after = Pt(4); pf.keep_with_next = True
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT; pf.first_line_indent = Inches(0)
for name in ("Table Caption", "Image Caption", "Caption"):
    s = style_font(name, 8, italic=False)
    if s:
        s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        s.paragraph_format.space_before = Pt(4); s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.first_line_indent = Inches(0)
for name in ("Captioned Figure", "Figure"):
    if name in [x.name for x in st]:
        next(x for x in st if x.name == name).paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

body_el = doc.element.body


def set_cols(sectPr, n):
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols"); sectPr.append(cols)
    cols.set(qn("w:num"), str(n)); cols.set(qn("w:space"), str(int(0.25 * 1440)))


def page_setup(sectPr):
    for tag in ("w:pgSz", "w:pgMar", "w:type"):
        e = sectPr.find(qn(tag))
        if e is not None:
            sectPr.remove(e)
    t = OxmlElement("w:type"); t.set(qn("w:val"), "continuous")
    pg = OxmlElement("w:pgSz"); pg.set(qn("w:w"), "12240"); pg.set(qn("w:h"), "15840")
    mar = OxmlElement("w:pgMar")
    for k, v in (("top", 1080), ("bottom", 1080), ("left", 900), ("right", 900), ("header", 720), ("footer", 720), ("gutter", 0)):
        mar.set(qn(f"w:{k}"), str(v))
    sectPr.insert(0, t); sectPr.insert(1, pg); sectPr.insert(2, mar)


final = body_el.find(qn("w:sectPr"))
page_setup(final); set_cols(final, 2)

# markers -> section breaks / title block
for p in list(doc.paragraphs):
    txt = p.text.strip()
    if txt in ("END1MARK", "END2MARK"):
        for r in p.runs:
            r.text = ""
        sp = copy.deepcopy(final)
        set_cols(sp, 1 if txt == "END1MARK" else 2)
        p._p.get_or_add_pPr().append(sp)
        p.paragraph_format.space_after = Pt(0)
        for r in p._p.findall(qn("w:r")):
            p._p.remove(r)
    elif txt.startswith(("TITLEMARK", "AUTHORMARK", "AFFILMARK")):
        kind = txt.split()[0]
        content = txt[len(kind):].strip()
        for r in p._p.findall(qn("w:r")):
            p._p.remove(r)
        run = p.add_run(content)
        run.font.name = FONT
        run.font.size = Pt({"TITLEMARK": 22, "AUTHORMARK": 11, "AFFILMARK": 8}[kind])
        run.font.bold = False
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Inches(0)
        p.paragraph_format.space_after = Pt({"TITLEMARK": 10, "AUTHORMARK": 6, "AFFILMARK": 2}[kind])
        if kind == "AFFILMARK" and "Corresponding" in content:
            p.paragraph_format.space_after = Pt(12)
    elif txt.startswith(("ABSTRACT", "INDEX TERMS")):
        p.paragraph_format.first_line_indent = Inches(0)
        p.paragraph_format.space_after = Pt(8)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        for r in p.runs:
            r.font.size = Pt(9)
            if r.text.strip() in ("ABSTRACT", "INDEX TERMS"):
                r.text = r.text.strip() + " "

# equation numbering: [center tab] equation [right tab] (n)
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
eq_n = 0
for p in doc.paragraphs:
    omp = p._p.find(f"{{{M}}}oMathPara")
    if omp is None:
        continue
    eq_n += 1
    om = omp.find(f"{{{M}}}oMath")
    p._p.remove(omp)
    pf = p.paragraph_format
    pf.first_line_indent = Inches(0); pf.space_before = Pt(4); pf.space_after = Pt(4)
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    ts = pf.tab_stops
    ts.add_tab_stop(Inches(1.75), WD_TAB_ALIGNMENT.CENTER)
    ts.add_tab_stop(Inches(3.5), WD_TAB_ALIGNMENT.RIGHT)
    r1 = p.add_run("\t")
    p._p.append(om)
    r2 = p.add_run(f"\t({eq_n})")
    r2.font.name = FONT; r2.font.size = Pt(10)

# captions: TABLE n. above (already above in pandoc), FIGURE n. below
tab_n = fig_n = 0
for p in doc.paragraphs:
    sname = p.style.name
    if sname == "Table Caption":
        tab_n += 1
        r = p.runs[0] if p.runs else p.add_run("")
        new = p.runs[0]._r.addprevious if p.runs else None
        lab = p.add_run(f"TABLE {tab_n}. ")
        lab.font.bold = True; lab.font.name = FONT; lab.font.size = Pt(8)
        p._p.remove(lab._r); p.runs[0]._r.addprevious(lab._r)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.keep_with_next = True
    elif sname == "Image Caption":
        fig_n += 1
        lab = p.add_run(f"FIGURE {fig_n}. ")
        lab.font.bold = True; lab.font.name = FONT; lab.font.size = Pt(8)
        p._p.remove(lab._r); p.runs[0]._r.addprevious(lab._r)

# which tables sit in a full-width (single-column) region
wide_list, region = [], 1
for el in body_el.iterchildren():
    if el.tag == qn("w:tbl"):
        wide_list.append(region == 1)
    elif el.tag == qn("w:p"):
        sp = el.find(qn("w:pPr") + "/" + qn("w:sectPr"))
        if sp is not None:
            region = 2 if sp.find(qn("w:cols")).get(qn("w:num")) == "1" else 1

# tables: booktabs borders, 8 pt, fixed widths sized to content
for t_index, tbl in enumerate(doc.tables):
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = tbl._tbl.tblPr
    for e in tblPr.findall(qn("w:tblStyle")):
        tblPr.remove(e)
    b = OxmlElement("w:tblBorders")
    for edge, val in (("top", "single"), ("bottom", "single"), ("left", "nil"), ("right", "nil"), ("insideH", "nil"), ("insideV", "nil")):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), val); e.set(qn("w:sz"), "8"); e.set(qn("w:color"), "000000")
        b.append(e)
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(b)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "autofit"); tblPr.append(lay)
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), "50"); e.set(qn("w:type"), "dxa"); mar.append(e)
    tblPr.append(mar)
    w = tblPr.find(qn("w:tblW"))
    if w is None:
        w = OxmlElement("w:tblW"); tblPr.append(w)
    w.set(qn("w:type"), "pct"); w.set(qn("w:w"), "5000")  # 100% of the column / page width: wrap, never overflow
    avail = (7.0 if wide_list[t_index] else 3.5) * 1440
    ncol = len(tbl.columns)
    need = [4] * ncol
    for row in tbl.rows:
        cells = row.cells
        for j in range(ncol):
            if j < len(cells) and cells[j]._tc.find(qn("w:tcPr")) is not None and cells[j]._tc.tcPr.find(qn("w:gridSpan")) is not None:
                continue
            words = cells[j].text.split() if j < len(cells) else []
            need[j] = max(need[j], min(len(cells[j].text), 24) if j == 0 else max(7, min(len(cells[j].text), 18)))
    tot = sum(need)
    widths = [int(avail * n / tot) for n in need]
    w.set(qn("w:type"), "dxa"); w.set(qn("w:w"), str(int(avail)))
    lay.set(qn("w:type"), "fixed")
    grid = tbl._tbl.find(qn("w:tblGrid"))
    for gc, wd in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(wd))
    for i, row in enumerate(tbl.rows):
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); trPr.append(cs)
        j = 0
        for tc in row._tr.findall(qn("w:tc")):
            tcPr = tc.get_or_add_tcPr()
            span = tcPr.find(qn("w:gridSpan"))
            k = int(span.get(qn("w:val"))) if span is not None else 1
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None:
                tcW = OxmlElement("w:tcW"); tcPr.insert(0, tcW)
            tcW.set(qn("w:type"), "dxa"); tcW.set(qn("w:w"), str(sum(widths[j:j + k])))
            j += k
            if i < len(tbl.rows) - 1:
                for p in tc.findall(qn("w:p")):
                    pPr = p.get_or_add_pPr()
                    kn = OxmlElement("w:keepNext"); pPr.insert(0, kn)
    # rule under the header row(s): last row that contains a header label
    hdr_last = 0
    for i, row in enumerate(tbl.rows[:2]):
        if any(c.text.strip() in ("Model", "Label", "Parameter", "Traffic") for c in row.cells):
            hdr_last = i
    for ci, cell in enumerate(tbl.rows[hdr_last].cells):
        tcPr = cell._tc.get_or_add_tcPr()
        bd = OxmlElement("w:tcBorders"); e = OxmlElement("w:bottom")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "000000"); bd.append(e); tcPr.append(bd)
    for row in tbl.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.first_line_indent = Inches(0)
                p.paragraph_format.space_after = Pt(0)
                for r in p.runs:
                    r.font.size = Pt(8); r.font.name = FONT

# images: fit to column / page width
for p in doc.paragraphs:
    for d in p._p.iter(qn("wp:extent")):
        cx, cy = int(d.get("cx")), int(d.get("cy"))
        maxw = int((7.0 if cx > 4 * 914400 else 3.5) * 914400)
        if cx > maxw:
            d.set("cy", str(int(cy * maxw / cx))); d.set("cx", str(maxw))
            for ext in p._p.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}ext"):
                ext.set("cx", str(maxw)); ext.set("cy", str(int(cy * maxw / cx)))

# references
for p in doc.paragraphs:
    if p.text.strip() == "REFSMARK":
        anchor = p
        for n, s in refs:
            np_ = anchor.insert_paragraph_before("")
            np_.paragraph_format.left_indent = Inches(0.3)
            np_.paragraph_format.first_line_indent = Inches(-0.3)
            np_.paragraph_format.space_after = Pt(1)
            np_.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            r = np_.add_run(f"[{n}]\t"); r.font.size = Pt(8); r.font.name = FONT
            for k, part in enumerate(s.split("*")):
                r = np_.add_run(part); r.font.size = Pt(8); r.font.name = FONT; r.italic = (k % 2 == 1)
            np_.paragraph_format.tab_stops.add_tab_stop(Inches(0.3))
        anchor._p.getparent().remove(anchor._p)
        break

# biographies smaller font
in_bio = False
for p in doc.paragraphs:
    if p.text.strip() == "AUTHOR BIOGRAPHIES":
        in_bio = True; continue
    if in_bio:
        for r in p.runs:
            r.font.size = Pt(8)
        p.paragraph_format.first_line_indent = Inches(0)
        p.paragraph_format.space_after = Pt(4)

# drop empty spacer paragraphs (pandoc inserts one between consecutive tables; captions already separate them)
for p in list(doc.paragraphs):
    el = p._p
    if (not p.text.strip() and el.find(".//" + qn("w:drawing")) is None and el.find(f".//{{{M}}}oMath") is None
            and el.find(qn("w:pPr") + "/" + qn("w:sectPr")) is None):
        nxt = el.getnext()
        if nxt is not None and nxt.tag == qn("w:p"):
            el.getparent().remove(el)

# core properties
cp = doc.core_properties
cp.title = title; cp.author = "Bandaru Viswa Srujith Sai; V. Roopchand; V. Sasidhar; Poluru Mouli; P. Venkateswarlu Reddy"
cp.subject = "Price elasticity estimation from behavioral signals"; cp.keywords = keywords
doc.save(OUT)
print("saved", OUT, "equations:", eq_n, "tables:", tab_n, "figures:", fig_n, "refs:", len(refs))
