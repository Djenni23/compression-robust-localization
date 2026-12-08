"""Convert the project's Markdown paper into an editable Word document.

Scope is deliberately narrow: exactly the constructs paper.md uses (headings,
paragraphs, pipe tables, bullets, numbered items, blockquotes, horizontal rules,
and inline bold / italic / code / links). Anything unexpected is reported rather
than silently dropped, so the conversion cannot quietly lose content.
"""

import re
import sys
import pathlib

import docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

INK = RGBColor(0x1A, 0x22, 0x38)
GREY = RGBColor(0x5A, 0x5A, 0x5A)
CODE_BG = "F2F2EF"

INLINE = re.compile(
    r"(`[^`]+`)"                     # code
    r"|(\[[^\]]+\]\([^)]+\))"        # link
    r"|(\*\*[^*]+\*\*)"              # bold
    r"|(\*(?!\*)[^*\n]+\*)"          # italic
)


def add_hyperlink(paragraph, text, url):
    part = paragraph.part
    r_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "2D6A8E")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rpr.append(color)
    rpr.append(underline)
    run.append(rpr)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    link.append(run)
    paragraph._p.append(link)


def emit_inline(paragraph, text, bold=False, italic=False):
    """Write `text` into `paragraph`, honouring inline markup.

    Recursive, so that markup nested inside other markup keeps both effects --
    a code span inside a bold span is the common case in this paper, and a
    flat parser silently leaves its backticks in the output.
    """
    def plain(chunk):
        if not chunk:
            return
        run = paragraph.add_run(chunk)
        run.bold = bold
        run.italic = italic

    pos = 0
    for m in INLINE.finditer(text):
        if m.start() > pos:
            plain(text[pos:m.start()])
        code, link, strong, emph = m.groups()
        if code:
            run = paragraph.add_run(code[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
            run.bold = bold
            run.italic = italic
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:fill"), CODE_BG)
            run._element.get_or_add_rPr().append(shd)
        elif link:
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", link).groups()
            if url.startswith(("http://", "https://")):
                add_hyperlink(paragraph, label, url)
            else:
                # A relative path, e.g. a file in the repository. Keep the label
                # and let it be parsed again: it is usually a code span.
                emit_inline(paragraph, label, bold=bold, italic=italic)
        elif strong:
            emit_inline(paragraph, strong[2:-2], bold=True, italic=italic)
        elif emph:
            emit_inline(paragraph, emph[1:-1], bold=bold, italic=True)
        pos = m.end()
    if pos < len(text):
        plain(text[pos:])


def horizontal_rule(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(10)
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:color"), "D8D2C6")
    pbdr.append(bottom)
    p._p.get_or_add_pPr().append(pbdr)


def shade(cell, fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shd)


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def add_table(doc, rows):
    header, body = rows[0], rows[1:]
    table = doc.add_table(rows=len(rows), cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for j, text in enumerate(header):
        cell = table.cell(0, j)
        cell.text = ""
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.space_before = Pt(2)
        emit_inline(p, text)
        for run in p.runs:
            run.bold = True
            run.font.size = Pt(9.5)
        shade(cell, "EDEAE3")
    for i, row in enumerate(body, start=1):
        for j in range(len(header)):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)
            emit_inline(p, row[j] if j < len(row) else "")
            for run in p.runs:
                run.font.size = Pt(9.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def build_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.line_spacing = 1.15

    for name, size, space_before in (
        ("Heading 1", 18, 20),
        ("Heading 2", 14, 16),
        ("Heading 3", 12, 14),
    ):
        st = doc.styles[name]
        st.font.name = "Calibri"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = INK
        st.paragraph_format.space_before = Pt(space_before)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.keep_with_next = True

    section = doc.sections[0]
    section.page_width = Inches(8.27)      # A4
    section.page_height = Inches(11.69)
    for attr in ("top_margin", "bottom_margin"):
        setattr(section, attr, Inches(1.0))
    for attr in ("left_margin", "right_margin"):
        setattr(section, attr, Inches(1.0))


def convert(md_path, out_path):
    text = pathlib.Path(md_path).read_text(encoding="utf-8")
    lines = text.split("\n")

    doc = docx.Document()
    build_styles(doc)

    i = 0
    para_buf = []
    quote_buf = []
    unknown = []
    # The author block sits between the title and the first horizontal rule.
    # Its lines are separate lines on the page, not one wrapped paragraph.
    front_matter = [True]

    def flush_para():
        if not para_buf:
            return
        p = doc.add_paragraph()
        emit_inline(p, " ".join(para_buf))
        para_buf.clear()

    def flush_quote():
        if not quote_buf:
            return
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(10)
        pbdr = OxmlElement("w:pBdr")
        left = OxmlElement("w:left")
        left.set(qn("w:val"), "single")
        left.set(qn("w:sz"), "18")
        left.set(qn("w:space"), "8")
        left.set(qn("w:color"), "2D6A8E")
        pbdr.append(left)
        p._p.get_or_add_pPr().append(pbdr)
        emit_inline(p, " ".join(quote_buf))
        for run in p.runs:
            run.font.size = Pt(10)
            if run.font.color.rgb is None:
                run.font.color.rgb = GREY
        quote_buf.clear()

    while i < len(lines):
        raw = lines[i]
        s = raw.rstrip()
        stripped = s.strip()

        if stripped == "":
            flush_para()
            flush_quote()
            i += 1
            continue

        if stripped in ("---", "***", "___"):
            flush_para()
            flush_quote()
            horizontal_rule(doc)
            front_matter[0] = False
            i += 1
            continue

        m = re.match(r"^(#{1,6}) (.*)$", s)
        if m:
            flush_para()
            flush_quote()
            level = len(m.group(1))
            title = m.group(2).strip()
            if level == 1:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = p.add_run(title)
                run.bold = True
                run.font.size = Pt(22)
                run.font.color.rgb = INK
                p.paragraph_format.space_after = Pt(14)
            else:
                p = doc.add_heading(level=min(level - 1, 3))
                emit_inline(p, title)
            i += 1
            continue

        if s.startswith("|"):
            flush_para()
            flush_quote()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = lines[i].strip()
                if not re.match(r"^\|[\s:\-|]+\|?$", row):
                    rows.append(split_row(row))
                i += 1
            if rows:
                add_table(doc, rows)
            continue

        if stripped.startswith(">"):
            flush_para()
            quote_buf.append(stripped.lstrip(">").strip())
            i += 1
            continue

        m = re.match(r"^[-*] (.*)$", s)
        if m:
            flush_para()
            flush_quote()
            item = [m.group(1).strip()]
            i += 1
            while i < len(lines) and re.match(r"^\s{2,}\S", lines[i]) and not lines[i].strip().startswith(("-", "*", "|", "#")):
                item.append(lines[i].strip())
                i += 1
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(4)
            emit_inline(p, " ".join(item))
            continue

        m = re.match(r"^(\d+)\. (.*)$", s)
        if m:
            flush_para()
            flush_quote()
            item = [m.group(2).strip()]
            i += 1
            while (
                i < len(lines)
                and re.match(r"^\s{2,}\S", lines[i])
                and not re.match(r"^\s*([-*]\s|\d+\.\s|\||#)", lines[i].strip())
            ):
                item.append(lines[i].strip())
                i += 1
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.space_after = Pt(4)
            emit_inline(p, " ".join(item))
            continue

        if re.match(r"^\s{2,}\S", raw) and para_buf:
            para_buf.append(stripped)
            i += 1
            continue

        if raw.startswith("```"):
            unknown.append((i + 1, "code fence — not expected in this paper"))
            i += 1
            continue

        if front_matter[0]:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.0
            emit_inline(p, stripped)
            for run in p.runs:
                run.font.color.rgb = GREY
            i += 1
            continue

        para_buf.append(stripped)
        i += 1

    flush_para()
    flush_quote()

    doc.save(out_path)
    return unknown


if __name__ == "__main__":
    md, out = sys.argv[1], sys.argv[2]
    problems = convert(md, out)
    print("written:", out)
    if problems:
        print("UNHANDLED LINES:")
        for ln, why in problems:
            print("  line %d: %s" % (ln, why))
    else:
        print("every line handled")
