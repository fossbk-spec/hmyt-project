"""Pure-Python OOXML (.docx) generator using zipfile + lxml (no python-pptx/docx needed)."""

import re
import zipfile
from pathlib import Path
from lxml import etree

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{W_NS}}}"


def make_el(tag: str, attrib: dict | None = None):
    return etree.Element(f"{W}{tag}", attrib or {}, nsmap={"w": W_NS})


def add_paragraph(body, text: str, style: str | None = None, bold: bool = False, color: str | None = None, size_half_pt: int | None = None, space_after: int = 120):
    p = etree.SubElement(body, f"{W}p")
    pPr = etree.SubElement(p, f"{W}pPr")
    if style:
        etree.SubElement(pPr, f"{W}pStyle", {f"{W}val": style})
    etree.SubElement(pPr, f"{W}spacing", {f"{W}after": str(space_after), f"{W}line": "276", f"{W}lineRule": "auto"})

    # Parse simple **bold** and `code` spans
    tokens = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for tok in tokens:
        if not tok:
            continue
        r = etree.SubElement(p, f"{W}r")
        rPr = etree.SubElement(r, f"{W}rPr")
        is_b = bold
        is_code = False
        clean = tok
        if tok.startswith("**") and tok.endswith("**"):
            is_b = True
            clean = tok[2:-2]
        elif tok.startswith("`") and tok.endswith("`"):
            is_code = True
            clean = tok[1:-1]

        if is_b:
            etree.SubElement(rPr, f"{W}b")
        if is_code:
            etree.SubElement(rPr, f"{W}rFonts", {f"{W}ascii": "Consolas", f"{W}hAnsi": "Consolas"})
            etree.SubElement(rPr, f"{W}color", {f"{W}val": "1E3A8A"})
        elif color:
            etree.SubElement(rPr, f"{W}color", {f"{W}val": color})
        if size_half_pt:
            etree.SubElement(rPr, f"{W}sz", {f"{W}val": str(size_half_pt)})
            etree.SubElement(rPr, f"{W}szCs", {f"{W}val": str(size_half_pt)})

        t = etree.SubElement(r, f"{W}t")
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = clean
    return p


def build_docx(md_path: Path, out_docx: Path) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()

    doc = etree.Element(f"{W}document", nsmap={"w": W_NS})
    body = etree.SubElement(doc, f"{W}body")

    for line in lines:
        s = line.strip()
        if not s or s == "---":
            continue
        if s.startswith("# "):
            add_paragraph(body, s[2:], style="Title", bold=True, color="1E3A8A", size_half_pt=40, space_after=180)
        elif s.startswith("## "):
            add_paragraph(body, s[3:], style="Heading1", bold=True, color="991B1B", size_half_pt=30, space_after=140)
        elif s.startswith("### "):
            add_paragraph(body, s[4:], style="Heading2", bold=True, color="1E3A8A", size_half_pt=24, space_after=100)
        elif s.startswith("- "):
            add_paragraph(body, "• " + s[2:], size_half_pt=22, space_after=80)
        elif s.startswith("> "):
            add_paragraph(body, s[2:], size_half_pt=22, color="334155", space_after=90)
        elif re.match(r"^\d+\.\s+", s):
            add_paragraph(body, s, size_half_pt=22, space_after=80)
        else:
            add_paragraph(body, s, size_half_pt=22, space_after=100)

    sectPr = etree.SubElement(body, f"{W}sectPr")
    etree.SubElement(sectPr, f"{W}pgSz", {f"{W}w": "12240", f"{W}h": "15840"})
    etree.SubElement(sectPr, f"{W}pgMar", {f"{W}top": "1440", f"{W}right": "1440", f"{W}bottom": "1440", f"{W}left": "1440"})

    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>"""

    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

    doc_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"""

    styles = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>
        <w:sz w:val="22"/>
      </w:rPr>
    </w:rPrDefault>
  </w:docDefaults>
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>
  <w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/></w:style>
  <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/></w:style>
  <w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/></w:style>
</w:styles>"""

    with zipfile.ZipFile(out_docx, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
        zf.writestr("word/styles.xml", styles)
        zf.writestr("word/document.xml", etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone="yes"))

    print(f"Created Word document: {out_docx} ({out_docx.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build_docx(
        root / "reports" / "PROJECT_GUIDE_EXPLAINED.md",
        root / "reports" / "PTBXL_MI_Detailed_Documentation.docx",
    )
