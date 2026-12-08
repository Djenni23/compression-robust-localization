"""Build the intermediate presentation (Sprint A, 15 minutes).

    python scripts/build_intermediate_deck.py --out paper/presentation_intermediate.pptx

The course's Sprint A asks for the proposal -- one falsifiable question, the primary
reference, the frozen comparison, the metrics and the ablation -- plus baseline results,
code and an environment specification. This deck covers exactly that and deliberately
stops before the hypothesis results, which belong to Sprint B and to the final deck.

Design is shared with the final deck through scripts/deck_style.py, so the two cannot
drift apart.
"""

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.deck_style import (  # noqa: E402
    new_presentation, new_slide, tb, write, eyebrow, title, footer, card, card_text,
    hline, notes, table, MONO, B,
    INK, PAPER, BODY, RULE, RED, BLUE, DIM, CARD_DARK, EDGE_DARK, TEXT_DARK, PALE,
    LABEL_DARK, SALMON, HEAD_FONT, BODY_FONT, MONO_FONT, L, W, SLIDE_H,
)
from pptx.util import Inches, Pt  # noqa: E402
from pptx.enum.text import PP_ALIGN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "paper" / "presentation_intermediate.pptx"))
args = ap.parse_args()

prs = new_presentation()
TOTAL = 10

# ------------------------------------------------------------------ 1. cover
s = new_slide(dark=True)
eyebrow(s, "INTERMEDIATE PRESENTATION  ·  SPRINT A  ·  15 MINUTES", dark=True)
tf = tb(s, L, 1.45, W, 2.2)
write(tf, [("Compression-Robust Localization\nof Partially Edited Speech",
            {"font": HEAD_FONT, "size": 40, "bold": True, "color": PAPER})],
      space_after=0, line=1.08)
tf = tb(s, L, 4.5, 9.6, 1.6)
write(tf, [("The question, the protocol, and why the pipeline cannot fake its own result.",
            {"size": 19, "color": PAPER})], line=1.3, space_after=14)
write(tf, [("Djeneba Diallo   ·   Istanbul Atlas University",
            {"size": 15, "color": TEXT_DARK})], first=False, space_after=0)
footer(s, "Protocol frozen  ·  pipeline validated  ·  hypotheses not yet tested", dark=True)
notes(s, "This is the mid-point presentation. I am not here to show you results on the "
         "hypotheses - those belong to Sprint B. I am here to show you that the question "
         "is worth asking, that the protocol is frozen before I look at any outcome, and "
         "that the measurement pipeline cannot manufacture the result I am hoping for. "
         "That last part is most of the work so far.")

# ---------------------------------------------------------------- 2. problem
s = new_slide()
eyebrow(s, "THE PROBLEM")
title(s, "Detecting an edit is studied. Finding where it is, on real audio, is not.")
cw, gap = 3.73, 0.32
for i, (head, body, accent) in enumerate([
    ("What neural editors can do now",
     "Systems like VoiceCraft replace a few words inside an otherwise authentic "
     "recording. The voice, the room and the rest of the sentence stay real.", None),
    ("Why a yes/no answer is not enough",
     "“This message was edited” is not actionable. A journalist, a court or a "
     "moderator needs the span: which seconds were replaced.", BLUE),
    ("What the lab leaves out",
     "Localization is measured on clean 16 kHz audio. Every voice message that matters "
     "has been through Opus, MP3 or AMR first.", RED),
]):
    x = L + i * (cw + gap)
    card(s, x, 2.3, cw, 2.75, accent=accent)
    tf = card_text(s, x, 2.3, cw, 2.75)
    write(tf, [(head, {"size": 15, "bold": True, "color": INK})], space_after=9)
    write(tf, [(body, {"size": 13.5})], first=False, space_after=0, line=1.3)
footer(s, f"1 / {TOTAL}")
notes(s, "Editors are good now - they change a few words and leave everything else "
         "authentic. Telling someone a file was edited does not help them; they need to "
         "know which part. And all the published localization numbers are on clean audio, "
         "while nobody listens to clean audio. WhatsApp uses Opus, a phone call uses AMR.")

# -------------------------------------------------------------------- 3. gap
s = new_slide()
eyebrow(s, "WHY THE QUESTION IS STILL OPEN")
title(s, "Two different things are both called “codec”")
cw = 5.75
for i, (label, head, body, accent) in enumerate([
    ("WHAT PRIOR WORK TESTED", "Neural codec, inside the editor",
     "Encodec re-synthesises the audio as part of making the fake. It is a property of "
     "the forgery.", BLUE),
    ("WHAT THIS PROJECT TESTS", "Transmission codec, after the edit",
     "Opus, MP3, AMR-NB compress the finished file on its way to you. It is a property "
     "of the channel.", RED),
]):
    x = L + i * (cw + 0.33)
    card(s, x, 2.25, cw, 2.2, accent=accent)
    tf = card_text(s, x, 2.25, cw, 2.2)
    write(tf, [(label, {"font": MONO_FONT, "size": 10, "color": DIM})], space_after=7)
    write(tf, [(head, {"size": 18, "bold": True, "color": INK})], first=False, space_after=8)
    write(tf, [(body, {"size": 13.5})], first=False, space_after=0, line=1.3)
hline(s, 4.82)
tf = tb(s, L, 5.0, W, 1.3)
write(tf, [("The PartialEdit corpus ships a condition labelled ", {}), ("-Codec", MONO),
           (". It is the ", {}), ("first", {"italic": True}),
           (" kind. So the published robustness result does not answer the channel "
            "question — and I checked this in their paper and their code rather "
            "than assuming it.", {})], line=1.35)
footer(s, f"2 / {TOTAL}")
notes(s, "This is the slide I expect a question on. PartialEdit has a condition called "
         "Codec and at first glance the problem looks solved. It is not the same thing. "
         "Theirs is Encodec inside the editing pipeline, part of how the fake is built. "
         "Mine is Opus or AMR applied afterwards by the network. Different stage, "
         "different question.")

# --------------------------------------------------------------- 4. question
s = new_slide(dark=True)
eyebrow(s, "THE FALSIFIABLE QUESTION", dark=True)
title(s, "Written down before any experiment runs", dark=True)
tf = tb(s, L, 1.95, W, 1.0)
write(tf, [("Does frame-level localization of edited speech survive lossy transmission "
            "codecs — including codecs never seen in training — and does codec "
            "augmentation recover what is lost?", {"size": 19, "color": PAPER})],
      line=1.3, space_after=0)
cw = 5.75
for i, (label, body, fail) in enumerate([
    ("HYPOTHESIS 1",
     [("A localizer trained on clean audio ", {}),
      ("loses a substantial part of its performance", {"bold": True}),
      (" under Opus, MP3 and AMR-NB.", {})],
     "Fails if the clean-to-compressed gap is small."),
    ("HYPOTHESIS 2",
     [("Training with randomized codec augmentation ", {}),
      ("improves compressed-audio performance", {"bold": True}),
      (", including on unseen codecs, ", {}),
      ("without a drop on clean audio", {"bold": True}), (".", {})],
     "Fails if it does not close the gap, or closes it at the cost of clean audio."),
]):
    x = L + i * (cw + 0.33)
    card(s, x, 3.3, cw, 2.5, dark=True)
    tf = card_text(s, x, 3.3, cw, 2.5)
    write(tf, [(label, {"font": MONO_FONT, "size": 10, "color": LABEL_DARK})], space_after=9)
    write(tf, [(t, {**o, "size": 14.5, "color": PALE}) for t, o in body],
          first=False, space_after=10, line=1.3)
    write(tf, [(fail, {"size": 12, "color": DIM})], first=False, space_after=0, line=1.25)
footer(s, f"3 / {TOTAL}", dark=True)
notes(s, "Both hypotheses and both failure conditions are written down now, before any "
         "result exists. That is the point of presenting them at the mid-point: if I "
         "rewrite them later to match what I find, you will be able to tell.")

# ------------------------------------------------------------------- 5. data
s = new_slide()
eyebrow(s, "DATA")
title(s, "PartialEdit, and two things its description got wrong")
card(s, L, 2.25, 3.3, 2.3)
tf = card_text(s, L, 2.25, 3.3, 2.3)
write(tf, [("VERIFIED AT LOAD TIME", {"font": MONO_FONT, "size": 10, "color": DIM})],
      space_after=6)
write(tf, [("42,471", {"font": HEAD_FONT, "size": 38, "bold": True, "color": INK})],
      first=False, space_after=8, line=1.0)
write(tf, [("annotation rows checked against audio. Zero missing, zero unparsable, zero "
            "duration mismatches.", {"size": 13})], first=False, space_after=0, line=1.28)
table(s, 4.45, 2.3, 8.13,
      [["Split", "Speakers", "Utterances", "Hours"],
       ["train", "20", "7,850", "7.8"],
       ["dev", "20", "7,780", "7.8"],
       ["test", "69", "26,841", "26.3"]],
      col_w=[2.2, 1.9, 2.2, 1.83], row_h=0.34)
tf = tb(s, 4.45, 3.95, 8.13, 0.7)
write(tf, [("Official speaker-disjoint partition, re-checked in code rather than trusted.",
            {"size": 12, "color": DIM})], line=1.25, space_after=0)
hline(s, 4.85)
for i, txt in enumerate([
    [("The duration is the last field, not the fourth. ", B),
     ("Rows can carry two or three edited regions, so a fixed column index silently "
      "mislabels them.", {})],
    [("One speaker is called ", B), ("s5", {**MONO, **B}), (", not ", B),
     ("pNNN", {**MONO, **B}),
     (". Code that pattern-matched speakers would have filed those files under the wrong "
      "one and broken the split invisibly.", {})],
]):
    tf = tb(s, L + i * 6.05, 5.05, 5.7, 1.3)
    write(tf, [(t, {**o, "size": 13.5}) for t, o in txt], line=1.3, space_after=0)
footer(s, f"4 / {TOTAL}")
notes(s, "Two details I would not have found by reading the documentation. The published "
         "format says duration is the fourth field; it is the last, and some rows carry "
         "three regions, so a fixed index would read a region boundary as a duration. And "
         "VCTK contains a speaker called s5 - my parser refused those files, which is how "
         "I found it. Had it guessed instead of refusing, the speaker-disjoint split would "
         "have broken with no symptom.")

# ----------------------------------------------------------------- 6. method
s = new_slide()
eyebrow(s, "MODEL")
title(s, "Frozen WavLM-Base+, and a frame grid that lines up exactly")
cw = 3.73
for i, (big, head, body, accent) in enumerate([
    ("20 ms", "The grid is not a coincidence",
     "WavLM's convolutional front end has a total stride of 320 samples at 16 kHz "
     "— exactly 20 ms. One encoder frame is one label frame, with no resampling.", BLUE),
    ("94.4M", "Frozen encoder, trained head",
     "The encoder is frozen; only a small frame classifier trains. This is the lighter "
     "substitute the course allows in place of a GPU.", None),
    ("5 ms", "Declared lookahead",
     "The 25 ms receptive field means each frame sees 5 ms past its own label, so "
     "boundaries can legitimately be reported that much early. I state it rather than "
     "hide it.", None),
]):
    x = L + i * (cw + 0.32)
    card(s, x, 2.25, cw, 2.6, accent=accent)
    tf = card_text(s, x, 2.25, cw, 2.6)
    write(tf, [(big, {"font": HEAD_FONT, "size": 30, "bold": True,
                      "color": BLUE if accent else INK})], space_after=6, line=1.0)
    write(tf, [(head, {"size": 14.5, "bold": True, "color": INK})], first=False, space_after=7)
    write(tf, [(body, {"size": 12.5})], first=False, space_after=0, line=1.28)
hline(s, 5.12)
tf = tb(s, L, 5.3, W, 0.9)
write(tf, [("Also disabled explicitly: SpecAugment and LayerDrop, which are on by default "
            "and would inject training-time randomness into a frozen encoder.", {})],
      size=12.5, color=DIM, line=1.3, space_after=0)
footer(s, f"5 / {TOTAL}")
notes(s, "The 20 millisecond number is why this architecture is the right choice and not "
         "just a fashionable one. WavLM's stride is exactly 320 samples, which at 16 kHz "
         "is exactly 20 milliseconds, which is exactly the annotation resolution. No "
         "interpolation anywhere.")

# -------------------------------------------------------------- 7. alignment
s = new_slide()
eyebrow(s, "THE ARTEFACT THAT WOULD HAVE FAKED MY RESULT")
title(s, "A codec adds delay. Delay moves the labels.")
dx = L
for y, shift, aligned in [(2.35, 0.0, True), (3.25, 0.33, False), (4.15, 0.0, True)]:
    base = dx + shift
    from pptx.enum.shapes import MSO_SHAPE
    track = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                               Inches(base), Inches(y), Inches(4.85), Inches(0.33))
    track.adjustments[0] = 0.25
    track.fill.solid(); track.fill.fore_color.rgb = RULE
    track.line.fill.background(); track.shadow.inherit = False
    region = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                Inches(base + 2.35), Inches(y), Inches(1.04), Inches(0.33))
    region.adjustments[0] = 0.25
    region.fill.solid(); region.fill.fore_color.rgb = RED
    region.line.fill.background(); region.shadow.inherit = False
    lbl = s.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                             Inches(dx + 2.35), Inches(y - 0.05), Inches(1.04), Inches(0.43))
    lbl.fill.background(); lbl.line.color.rgb = BLUE; lbl.line.width = Pt(1.75)
    if not aligned:
        lbl.line.dash_style = 4
    lbl.shadow.inherit = False
for i, (lab, txt) in enumerate([
    ("ROW 1 — ORIGINAL", "Edited region (red) sits under its label (blue outline)."),
    ("ROW 2 — AFTER THE CODEC",
     "Audio shifts right. The label does not. The model is now trained to call clean "
     "audio “edited”."),
    ("ROW 3 — AFTER ALIGNMENT",
     "Cross-correlate, shift back, pad or trim to the exact original length."),
]):
    tf = tb(s, 7.2, 2.3 + i * 0.9, 5.4, 0.8)
    write(tf, [(lab, {"font": MONO_FONT, "size": 10, "color": DIM})], space_after=3)
    write(tf, [(txt, {"size": 13})], first=False, space_after=0, line=1.25)
hline(s, 5.1)
tf = tb(s, L, 5.28, W, 1.1)
write(tf, [("Measuring the shift is not enough: on a flat surface a correlation peak is a "
            "coin toss. A lag counts only if its correlation ", {}),
           ("beats zero-lag by a real margin", B),
           (". Without this, a large “drop under compression” would have been an "
            "artefact of my own pipeline.", {})], size=13.5, line=1.3, space_after=0)
footer(s, f"6 / {TOTAL}")
notes(s, "This is the most important engineering decision so far. If I compress the audio "
         "and keep the original labels, the codec's own delay shifts everything and the "
         "model learns to flag the wrong frames. I would then measure a big drop under "
         "compression and report it as my hypothesis confirmed - and it would be entirely "
         "my own bug. Validated on real speech: zero windows above half a label frame.")

# --------------------------------------------------------------- 8. protocol
s = new_slide()
eyebrow(s, "THE FROZEN PROTOCOL")
title(s, "Seven conditions, one threshold, three seeds")
cw = 3.73
specs = [
    (BLUE, "SEEN IN TRAINING (AUGMENTED ARM ONLY)", "opus_24k   opus_12k\nmp3_64k   mp3_32k",
     [("Plus ", {"size": 12, "color": DIM}), ("clean", {**MONO, "size": 12, "color": DIM}),
      (", which both arms train on.", {"size": 12, "color": DIM})]),
    (RED, "NEVER SEEN BY EITHER ARM", "opus_6k\namrnb_12k2",
     [("The code ", {"size": 12, "color": DIM}),
      ("refuses to start", {"size": 12, "bold": True, "color": INK}),
      (" if an unseen codec enters a training pool.", {"size": 12, "color": DIM})]),
]
for i, (accent, label, mono_text, tail) in enumerate(specs):
    x = L + i * (cw + 0.32)
    card(s, x, 2.25, cw, 2.72, accent=accent)
    tf = card_text(s, x, 2.25, cw, 2.72)
    write(tf, [(label, {"font": MONO_FONT, "size": 10, "color": DIM})], space_after=10)
    write(tf, [(mono_text, {"font": MONO_FONT, "size": 15, "color": accent})],
          first=False, space_after=10, line=1.5)
    write(tf, tail, first=False, space_after=0, line=1.25)
x = L + 2 * (cw + 0.32)
card(s, x, 2.25, cw, 2.72)
tf = card_text(s, x, 2.25, cw, 2.72)
write(tf, [("THE RULE THAT MAKES IT A TEST", {"font": MONO_FONT, "size": 10, "color": DIM})],
      space_after=7)
write(tf, [("The threshold is frozen", {"size": 15, "bold": True, "color": INK})],
      first=False, space_after=7)
write(tf, [("Chosen once on clean dev, reused unchanged for all seven conditions. "
            "Re-tuning per condition would hide exactly what H1 measures.", {"size": 12.5})],
      first=False, space_after=7, line=1.25)
write(tf, [("EER is reported alongside, because it needs no threshold.",
            {"size": 11.5, "color": DIM})], first=False, space_after=0, line=1.2)
hline(s, 5.24)
tf = tb(s, L, 5.42, W, 1.0)
write(tf, [("Metrics: ", B),
           ("frame EER and F1, segment IoU, and boundary error in milliseconds reported as "
            "a signed bias — the last two are not reported by prior work on this "
            "corpus. Ablation: with against without codec augmentation, paired by seed, "
            "three seeds per arm.", {})], size=13.5, line=1.3, space_after=0)
footer(s, f"7 / {TOTAL}")
notes(s, "Three choices to defend. Two conditions are never trained on by anyone, so they "
         "test generalisation; the loader raises an error if I ever put them in a training "
         "pool. The threshold is chosen once on clean development data and frozen - "
         "re-tuning per condition would paper over the degradation I am trying to measure. "
         "And three seeds per arm, compared pairwise.")

# ------------------------------------------------------------- 9. where we are
s = new_slide()
eyebrow(s, "WHERE THE WORK STANDS")
title(s, "Built and validated; hypotheses not yet tested")
rows = [["Component", "State"],
        ["Metrics: EER, Frame F1, Segment IoU, Boundary Error", "done, unit tested"],
        ["Compression pipeline with label-preserving alignment", "done, validated on real speech"],
        ["WavLM frame geometry against the 20 ms grid", "done, checked against the checkpoint"],
        ["Data loader, frame labels, speaker-disjoint splits", "done, corrected against the real CSV"],
        ["Training, evaluation, frozen-threshold procedure", "done, runs end to end"],
        ["H1 and H2 results", "Sprint B"]]
table(s, L, 2.2, W, rows, col_w=[7.4, 4.43], size=13, row_h=0.42)
hline(s, 5.45)
tf = tb(s, L, 5.62, W, 1.0)
write(tf, [("Three artefacts that could each have faked a result were measured, not "
            "assumed: ", {}),
           ("codec delay shifting the labels, variable-length padding altering the "
            "features, and a class weight computed from the wrong distribution", B),
           (".", {})], size=13.5, line=1.3, space_after=0)
footer(s, f"8 / {TOTAL}")
notes(s, "The honest summary at the mid-point: the measurement apparatus is built and "
         "checked, and no hypothesis has been tested yet. I would rather show you a "
         "pipeline I trust and no results, than results from a pipeline I have not "
         "checked. The three artefacts on this slide are the ones that could each have "
         "produced a convincing but meaningless answer.")

# ------------------------------------------------------------------ 10. next
s = new_slide(dark=True)
eyebrow(s, "SPRINT B", dark=True)
title(s, "What happens next", dark=True)
cw = 3.73
for i, (label, body) in enumerate([
    ("1 — RUN THE FROZEN PROTOCOL",
     "Both arms, three seeds each, all seven conditions, with the threshold chosen once "
     "on clean development data and never re-tuned."),
    ("2 — COMPARE AGAINST OTHER MODELS",
     "A classical baseline with no pretraining, and the boundary-aware mechanism of a "
     "recent competitive model, at the scale this pilot can run."),
    ("3 — REPORT WHAT CAME OUT",
     "Including a negative result if that is what the numbers say. The course states "
     "explicitly that a negative result is acceptable if the method is sound."),
]):
    x = L + i * (cw + 0.32)
    card(s, x, 2.3, cw, 2.25, dark=True)
    tf = card_text(s, x, 2.3, cw, 2.25)
    write(tf, [(label, {"font": MONO_FONT, "size": 9.5, "color": LABEL_DARK})], space_after=9)
    write(tf, [(body, {"size": 13, "color": PALE})], first=False, space_after=0, line=1.3)
hline(s, 4.9, color=EDGE_DARK)
tf = tb(s, L, 5.1, W, 1.1)
write(tf, [("THE RISK I AM WATCHING", {"font": MONO_FONT, "size": 10, "color": LABEL_DARK})],
      space_after=8)
write(tf, [("That the measured drop under compression turns out to be an artefact of my "
            "own pipeline rather than a property of compression. Everything on slide 7 "
            "exists to rule that out before the result is believed.", {"color": PALE})],
      first=False, size=14, line=1.3, space_after=0)
footer(s, f"9 / {TOTAL}  ·  protocol frozen before any result was seen", dark=True)
notes(s, "To close: next comes running the frozen protocol, comparing against a classical "
         "baseline and a recent competitive mechanism, and reporting whatever comes out. "
         "The course says a negative result is acceptable if the method is sound, and I am "
         "taking that at face value. The risk I am watching is that my own pipeline "
         "manufactures the answer I am hoping for - which is why most of the work so far "
         "has gone into ruling that out. Thank you; questions.")

prs.save(args.out)
print("written:", args.out)
print("slides :", len(prs.slides._sldIdLst))
