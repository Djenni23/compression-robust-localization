"""Shared design and helpers for this project's slide decks.

Both decks -- the intermediate presentation and the final one -- are built from this
module, so they cannot drift apart in palette, type scale or layout. Keeping the builders
in the repository rather than generating the .pptx by hand is what makes the decks
reproducible: `python scripts/build_final_deck.py` rewrites the file from the numbers in
results/, exactly as the tables are.

Usage: import the helpers, call `new_presentation()`, add slides, call `prs.save(path)`.
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

INK = RGBColor(0x1A, 0x22, 0x38)
PAPER = RGBColor(0xFA, 0xF8, 0xF4)
BODY = RGBColor(0x43, 0x4F, 0x6B)
RULE = RGBColor(0xD8, 0xD2, 0xC6)
RED = RGBColor(0xC4, 0x45, 0x36)
BLUE = RGBColor(0x2D, 0x6A, 0x8E)
DIM = RGBColor(0x8A, 0x85, 0x78)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CARD_DARK = RGBColor(0x23, 0x2C, 0x47)
EDGE_DARK = RGBColor(0x3C, 0x47, 0x66)
TEXT_DARK = RGBColor(0xC7, 0xCE, 0xDE)
PALE = RGBColor(0xE8, 0xED, 0xF5)
LABEL_DARK = RGBColor(0x9F, 0xB4, 0xD0)
SALMON = RGBColor(0xE8, 0xA5, 0x98)
SKY = RGBColor(0x8F, 0xC7, 0xE8)

HEAD_FONT = "Georgia"
BODY_FONT = "Calibri"
MONO_FONT = "Consolas"

L = 0.75           # left margin, inches
W = 11.83          # content width
SLIDE_W = 13.333
SLIDE_H = 7.5

_PRS = None
BLANK = None


def new_presentation():
    """Create the 16:9 presentation every deck in this project uses."""
    global _PRS, BLANK
    _PRS = Presentation()
    _PRS.slide_width = Inches(SLIDE_W)
    _PRS.slide_height = Inches(SLIDE_H)
    BLANK = _PRS.slide_layouts[6]
    return _PRS


def new_slide(dark=False):
    s = _PRS.slides.add_slide(BLANK)
    fill = s.background.fill
    fill.solid()
    fill.fore_color.rgb = INK if dark else PAPER
    return s


def tb(slide, x, y, w, h):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    return tf


def write(tf, parts, size=15, color=BODY, font=BODY_FONT, bold=False,
          align=PP_ALIGN.LEFT, space_after=6, line=1.25, first=True):
    """parts: a string, or a list of (text, {overrides}) pieces."""
    p = tf.paragraphs[0] if first and not tf.paragraphs[0].runs else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    p.line_spacing = line
    if isinstance(parts, str):
        parts = [(parts, {})]
    for text, over in parts:
        r = p.add_run()
        r.text = text
        f = r.font
        f.name = over.get("font", font)
        f.size = Pt(over.get("size", size))
        f.bold = over.get("bold", bold)
        f.italic = over.get("italic", False)
        f.color.rgb = over.get("color", color)
    return p


def eyebrow(slide, text, dark=False):
    tf = tb(slide, L, 0.42, W, 0.3)
    write(tf, [(text, {"font": MONO_FONT, "size": 11, "bold": True,
                       "color": SALMON if dark else RED})], space_after=0)


def title(slide, text, dark=False, size=32, y=0.82, h=1.0):
    tf = tb(slide, L, y, W, h)
    write(tf, [(text, {"font": HEAD_FONT, "size": size, "bold": True,
                       "color": PAPER if dark else INK})],
          space_after=0, line=1.08)


def footer(slide, text, dark=False):
    tf = tb(slide, L, SLIDE_H - 0.62, W, 0.3)
    write(tf, [(text, {"font": MONO_FONT, "size": 10,
                       "color": RGBColor(0x8D, 0x93, 0xA6) if dark else DIM})],
          space_after=0)


def card(slide, x, y, w, h, accent=None, dark=False):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.04
    sh.fill.solid()
    sh.fill.fore_color.rgb = CARD_DARK if dark else WHITE
    sh.line.color.rgb = accent if accent else (EDGE_DARK if dark else RULE)
    sh.line.width = Pt(1.25)
    sh.shadow.inherit = False
    sh.text_frame.text = ""
    return sh


def card_text(slide, x, y, w, h):
    return tb(slide, x + 0.28, y + 0.24, w - 0.56, h - 0.48)


def hline(slide, y, color=RULE):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                Inches(L), Inches(y), Inches(W), Pt(1.25))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def bar(slide, x, y, w, h, color):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.18
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def table(slide, x, y, w, rows, col_w, header_fill=RGBColor(0xED, 0xEA, 0xE3),
          size=11.5, row_h=0.32):
    shape = slide.shapes.add_table(len(rows), len(rows[0]),
                                   Inches(x), Inches(y), Inches(w),
                                   Inches(row_h * len(rows)))
    t = shape.table
    t.first_row = True
    t.horz_banding = False
    for j, cw in enumerate(col_w):
        t.columns[j].width = Emu(int(Inches(cw)))
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, cell_spec in enumerate(row):
            cell = t.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if i == 0 else WHITE
            cell.margin_left = Inches(0.10)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            text, over = cell_spec if isinstance(cell_spec, tuple) else (cell_spec, {})
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = text
            f = r.font
            f.name = over.get("font", BODY_FONT)
            f.size = Pt(over.get("size", size))
            f.bold = over.get("bold", i == 0)
            f.color.rgb = over.get("color", INK if i == 0 else BODY)
    return t



MONO = {"font": MONO_FONT}
B = {"bold": True, "color": INK}
