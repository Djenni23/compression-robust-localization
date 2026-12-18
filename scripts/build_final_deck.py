"""Rebuild the final presentation (19 slides) from this project's results.

    python scripts/build_final_deck.py --out paper/presentation.pptx         --figure results/figures/demo_h1.png

Numbers here are transcribed from results/paper_tables.md and
results/model_comparison.md; when those change, update this file and re-run it. The
design lives in scripts/deck_style.py and is shared with the intermediate deck.
"""

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.deck_style import *  # noqa: F401,F403
from scripts.deck_style import (
    new_presentation, new_slide, tb, write, eyebrow, title, footer, card, card_text,
    hline, notes, bar, table, MONO, B,
)

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "paper" / "presentation.pptx"))
ap.add_argument("--figure", default=str(ROOT / "results" / "figures" / "demo_h1.png"))
args = ap.parse_args()
OUT, FIGURE = args.out, args.figure

prs = new_presentation()

# ---------------------------------------------------------------- 1. cover
s = new_slide(dark=True)
eyebrow(s, "MASTER'S PROJECT  ·  ARTIFICIAL INTELLIGENCE AND INTELLIGENT SYSTEMS", dark=True)
tf = tb(s, L, 1.45, W, 2.2)
write(tf, [("Compression-Robust Localization\nof Partially Edited Speech",
            {"font": HEAD_FONT, "size": 40, "bold": True, "color": PAPER})],
      space_after=0, line=1.08)
tf = tb(s, L, 4.5, 9.6, 1.6)
write(tf, [("Can we still find ", {"size": 19, "color": PAPER}),
           ("where", {"size": 19, "color": PAPER, "italic": True}),
           (" a voice message was edited, after it has been through a phone codec?",
            {"size": 19, "color": PAPER})], line=1.3, space_after=14)
write(tf, [("Djeneba Diallo   ·   262168023   ·   Istanbul Atlas University",
            {"size": 15, "color": TEXT_DARK})], first=False, space_after=0)
footer(s, "One hypothesis supported, one rejected  ·  3 seeds  ·  7 conditions", dark=True)
notes(s, "Good morning. This project asks a question that sounds small but is not: every "
         "result we have on finding edited speech was measured on clean studio audio, and "
         "no voice message you have ever received is clean. I will show you that compression "
         "does break the system, how it breaks it, and that the obvious fix did not work. "
         "I will also show you the mistake I made and had to undo.")

# -------------------------------------------------------------- 2. problem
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
     "Localization is measured on clean 16 kHz audio. Every voice message that "
     "matters has been through Opus, MP3 or AMR first.", RED),
]):
    x = L + i * (cw + gap)
    card(s, x, 2.3, cw, 2.75, accent=accent)
    tf = card_text(s, x, 2.3, cw, 2.75)
    write(tf, [(head, {"size": 15, "bold": True, "color": INK})], space_after=9)
    write(tf, [(body, {"size": 13.5})], first=False, space_after=0, line=1.3)
footer(s, "2 / 18")
notes(s, "Three steps. First, editors are good now - they change a few words and leave "
         "everything else authentic. Second, telling someone a file was edited does not "
         "help them; they need to know which part. Third, and this is the gap: all the "
         "published localization numbers are on clean audio, and nobody listens to clean "
         "audio. WhatsApp uses Opus. A phone call uses AMR.")

# ------------------------------------------------------------------ 3. gap
s = new_slide()
eyebrow(s, "WHY THE QUESTION IS STILL OPEN")
title(s, "Two different things are both called “codec”")
cw = 5.75
for i, (label, head, body, accent) in enumerate([
    ("WHAT PRIOR WORK TESTED", "Neural codec, inside the editor",
     "Encodec re-synthesises the audio as part of making the fake. "
     "It is a property of the forgery.", BLUE),
    ("WHAT THIS PROJECT TESTS", "Transmission codec, after the edit",
     "Opus, MP3, AMR-NB compress the finished file on its way to you. "
     "It is a property of the channel.", RED),
]):
    x = L + i * (cw + 0.33)
    card(s, x, 2.25, cw, 2.2, accent=accent)
    tf = card_text(s, x, 2.25, cw, 2.2)
    write(tf, [(label, {"font": MONO_FONT, "size": 10, "color": DIM})], space_after=7)
    write(tf, [(head, {"size": 18, "bold": True, "color": INK})], first=False, space_after=8)
    write(tf, [(body, {"size": 13.5})], first=False, space_after=0, line=1.3)
hline(s, 4.82)
tf = tb(s, L, 5.0, W, 1.3)
write(tf, [("The PartialEdit corpus ships a condition labelled ", {}),
           ("-Codec", MONO), (". It is the ", {}),
           ("first", {"italic": True}),
           (" kind. So the published robustness result does not answer the channel "
            "question — and I checked this rather than assuming it.", {})], line=1.35)
footer(s, "3 / 18")
notes(s, "This is the slide I would most expect a question on. PartialEdit has a condition "
         "called Codec and at first glance you would think the problem is solved. It is not "
         "the same thing. Theirs is Encodec running inside the editing pipeline - it is part "
         "of how the fake is built. Mine is Opus or AMR applied afterwards, to the finished "
         "file, by the network. Different stage, different question. I verified this in their "
         "paper and their code before building anything.")

# ------------------------------------------------------------- 4. question
s = new_slide(dark=True)
eyebrow(s, "RESEARCH QUESTION AND HYPOTHESES", dark=True)
title(s, "Stated before the experiments were run", dark=True)
tf = tb(s, L, 1.95, W, 1.0)
write(tf, [("Does frame-level localization of edited speech survive lossy transmission "
            "codecs — including codecs never seen in training — and does codec "
            "augmentation recover what is lost?",
            {"size": 19, "color": PAPER})], line=1.3, space_after=0)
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
    write(tf, [(fail, {"size": 12, "color": RGBColor(0x8D, 0x93, 0xA6)})],
          first=False, space_after=0, line=1.25)
footer(s, "4 / 18", dark=True)
notes(s, "I want to be clear that both hypotheses, and both failure conditions, were "
         "written down before any result existed. That matters for the second half of this "
         "talk, because H2 failed exactly on the clause I wrote for it - the clean-audio "
         "clause. If I had written H2 loosely I could have called the outcome a success.")

# ----------------------------------------------------------------- 5. data
s = new_slide()
eyebrow(s, "DATA")
title(s, "PartialEdit, and two things its description got wrong")
card(s, L, 2.25, 3.3, 2.3)
tf = card_text(s, L, 2.25, 3.3, 2.3)
write(tf, [("VERIFIED AT LOAD TIME", {"font": MONO_FONT, "size": 10, "color": DIM})],
      space_after=6)
write(tf, [("42,471", {"font": HEAD_FONT, "size": 38, "bold": True, "color": INK})],
      first=False, space_after=8, line=1.0)
write(tf, [("annotation rows checked against audio. Zero missing, zero unparsable, "
            "zero duration mismatches.", {"size": 13})], first=False, space_after=0, line=1.28)
table(s, 4.45, 2.3, 8.13,
      [["Split", "Speakers", "Utterances", "Hours"],
       ["train", "20", "7,850", "7.8"],
       ["dev", "20", "7,780", "7.8"],
       ["test", "69", "26,841", "26.3"]],
      col_w=[2.2, 1.9, 2.2, 1.83], row_h=0.34)
tf = tb(s, 4.45, 3.95, 8.13, 0.7)
write(tf, [("Official speaker-disjoint partition, re-checked in code rather than trusted: "
            "WavLM features carry speaker identity strongly.",
            {"size": 12, "color": DIM})], line=1.25, space_after=0)
hline(s, 4.85)
for i, txt in enumerate([
    [("The duration is the last field, not the fourth. ", B),
     ("Rows can carry two or three edited regions, so a fixed column index silently "
      "mislabels them.", {})],
    [("One speaker is called ", B), ("s5", {**MONO, **B}), (", not ", B),
     ("pNNN", {**MONO, **B}),
     (". Code that pattern-matched speakers would have filed those files under the "
      "wrong one and broken the split invisibly.", {})],
]):
    tf = tb(s, L + i * 6.05, 5.05, 5.7, 1.3)
    write(tf, [(t, {**o, "size": 13.5}) for t, o in txt], line=1.3, space_after=0)
footer(s, "5 / 18")
notes(s, "Two details here that I would not have found by reading the documentation. The "
         "published format description says duration is the fourth field. It is the last "
         "field, and some rows have three regions instead of one, so a fixed index would "
         "have read a region boundary as a duration. And VCTK contains a speaker called s5 "
         "- my first speaker parser refused those files, which is how I found it. Had it "
         "guessed instead of refusing, the speaker-disjoint split would have been broken "
         "with no symptom at all.")

# --------------------------------------------------------------- 6. method
s = new_slide()
eyebrow(s, "MODEL")
title(s, "Frozen WavLM-Base+, and a frame grid that lines up exactly")
cw = 3.73
for i, (big, head, body, accent) in enumerate([
    ("20 ms", "The grid is not a coincidence",
     "WavLM's convolutional front end has a total stride of 320 samples at 16 kHz "
     "— exactly 20 ms. One encoder frame is one label frame, with no resampling.", BLUE),
    ("94.4M", "Frozen encoder, trained head",
     "The encoder is frozen; only a two-layer frame classifier is trained. This is the "
     "lighter substitute the course allows in place of a GPU.", None),
    ("5 ms", "Declared lookahead",
     "The 25 ms receptive field means each frame sees 5 ms past its own label. Boundaries "
     "can legitimately be reported that much early, so I say so rather than hiding it.", None),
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
            "and would inject training-time randomness into a frozen encoder. ", {}),
           ("train()", MONO),
           (" is overridden so the encoder stays in eval mode.", {})],
      size=12.5, color=DIM, line=1.3, space_after=0)
footer(s, "6 / 18")
notes(s, "The 20 millisecond number is the reason this architecture was the right choice "
         "and not just a fashionable one. WavLM's stride is exactly 320 samples, which at "
         "16 kHz is exactly 20 milliseconds, which is exactly the annotation resolution. No "
         "interpolation anywhere. The frozen encoder is the compute compromise - and I had "
         "to override train() because PyTorch would otherwise put a frozen module back into "
         "training mode and switch SpecAugment back on.")

# ------------------------------------------------------------ 7. alignment
s = new_slide()
eyebrow(s, "THE ARTEFACT THAT WOULD HAVE FAKED H1")
title(s, "A codec adds delay. Delay moves the labels.")
dx, dw = L, 6.1
rows = [(2.35, 0.0, True), (3.25, 0.33, False), (4.15, 0.0, True)]
for y, shift, aligned in rows:
    base = slide_x = dx + shift
    track = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                               Inches(base), Inches(y), Inches(4.85), Inches(0.33))
    track.adjustments[0] = 0.25
    track.fill.solid()
    track.fill.fore_color.rgb = RGBColor(0xE3, 0xE8, 0xF0)
    track.line.fill.background()
    track.shadow.inherit = False
    region = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                Inches(base + 2.35), Inches(y), Inches(1.04), Inches(0.33))
    region.adjustments[0] = 0.25
    region.fill.solid()
    region.fill.fore_color.rgb = RED
    region.line.fill.background()
    region.shadow.inherit = False
    lbl = s.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                             Inches(dx + 2.35), Inches(y - 0.05),
                             Inches(1.04), Inches(0.43))
    lbl.fill.background()
    lbl.line.color.rgb = BLUE
    lbl.line.width = Pt(1.75)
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
           (". Without this, H1 would have been an artefact of my own pipeline rather than "
            "a property of compression.", {})], size=13.5, line=1.3, space_after=0)
footer(s, "7 / 18")
notes(s, "This is the single most important engineering decision in the project. If I "
         "compress the audio and keep the original labels, the codec's own delay shifts "
         "everything and my model learns to flag the wrong frames. I would then have "
         "measured a big drop under compression and reported it as H1 - and it would have "
         "been entirely my own bug. So I align by cross-correlation, and critically, I "
         "require the winning lag to beat zero-lag by a margin. Otherwise on a noisy flat "
         "correlation surface you pick a random peak and shift perfectly good audio.")

# ------------------------------------------------------------- 8. protocol
s = new_slide()
eyebrow(s, "PROTOCOL")
title(s, "Seven conditions, one threshold, three seeds")
cw = 3.73
x = L
card(s, x, 2.25, cw, 2.72, accent=BLUE)
tf = card_text(s, x, 2.25, cw, 2.72)
write(tf, [("SEEN IN TRAINING (H2 ARM ONLY)", {"font": MONO_FONT, "size": 10, "color": DIM})],
      space_after=10)
write(tf, [("opus_24k   opus_12k\nmp3_64k   mp3_32k",
            {"font": MONO_FONT, "size": 15, "color": BLUE})],
      first=False, space_after=10, line=1.5)
write(tf, [("Plus ", {"size": 12, "color": DIM}), ("clean", {**MONO, "size": 12, "color": DIM}),
           (", which both arms train on.", {"size": 12, "color": DIM})],
      first=False, space_after=0)
x = L + cw + 0.32
card(s, x, 2.25, cw, 2.72, accent=RED)
tf = card_text(s, x, 2.25, cw, 2.72)
write(tf, [("NEVER SEEN BY EITHER ARM", {"font": MONO_FONT, "size": 10, "color": DIM})],
      space_after=10)
write(tf, [("opus_6k\namrnb_12k2", {"font": MONO_FONT, "size": 15, "color": RED})],
      first=False, space_after=10, line=1.5)
write(tf, [("The code ", {"size": 12, "color": DIM}),
           ("refuses to start", {"size": 12, "bold": True, "color": INK}),
           (" if an unseen codec appears in a training pool.", {"size": 12, "color": DIM})],
      first=False, space_after=0, line=1.25)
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
tf = tb(s, L, 5.42, 7.4, 1.0)
write(tf, [("3 seeds per arm, paired within each seed", B),
           (" — seed ", {}), ("k", {"italic": True}),
           (" of both arms shares a split and an initialisation stream, so differencing "
            "first removes that shared variation.", {})],
      size=13.5, line=1.3, space_after=0)
tf = tb(s, 8.9, 5.42, 3.7, 1.0)
write(tf, [("Two arms, one line of configuration apart: ", {"size": 12, "color": DIM}),
           ("training.codec_pool", {**MONO, "size": 12, "color": DIM}),
           (". Everything else held fixed and diff-verified.", {"size": 12, "color": DIM})],
      line=1.25, space_after=0)
footer(s, "8 / 18")
notes(s, "Three design choices to defend here. One: two of the seven conditions are never "
         "trained on by anyone, so they test generalisation and not memorisation - and the "
         "loader raises an error if I ever accidentally put them in a training pool. Two: "
         "the decision threshold is picked once on clean development data and then frozen. "
         "If I re-tuned it per condition I would be papering over the exact degradation I "
         "am trying to measure. Three: three seeds, compared pairwise, because the H2 effect "
         "turned out to be small and an unpaired comparison would have buried it.")

# --------------------------------------------------------------- 9. figure
s = new_slide()
eyebrow(s, "WHAT IT ACTUALLY LOOKS LIKE")
title(s, "One utterance, three channels, one frozen threshold", size=27, h=0.6)
s.shapes.add_picture(FIGURE, Inches(L), Inches(1.65), height=Inches(4.75))
tf = tb(s, 7.3, 1.75, 5.3, 4.5)
write(tf, [("0.337", {"font": HEAD_FONT, "size": 34, "bold": True, "color": RED})],
      space_after=2, line=1.0)
write(tf, [("frame F1, clean", {"size": 12, "color": DIM})], first=False, space_after=18)
write(tf, [("0.253", {"font": HEAD_FONT, "size": 34, "bold": True, "color": DIM})],
      first=False, space_after=2, line=1.0)
write(tf, [("frame F1, Opus 6 kbit/s", {"size": 12, "color": DIM})],
      first=False, space_after=20)
write(tf, [("The true region (blue) does get high scores. So does much of the rest of the "
            "sentence — and more of it as the bitrate drops.", {"size": 13})],
      first=False, space_after=0, line=1.3)
footer(s, "9 / 18")
notes(s, "This is one real file from the test set, scored by the trained model with the "
         "frozen threshold. Look at the bottom curve in each block. The edited region at six "
         "seconds is genuinely elevated - the model is not wrong about it. But the curve "
         "swings above the threshold all over the sentence, and as I drop the bitrate from "
         "clean to 12k to 6k, more and more red bands appear everywhere. That picture is "
         "both of my results at once, and I will now put numbers on each.")

# ------------------------------------------------------------ 10. h1 result
s = new_slide()
eyebrow(s, "RESULT 1")
title(s, "H1 is supported — and the loss tracks the bitrate", size=29, h=0.6)
tf = tb(s, L, 1.72, W, 0.3)
write(tf, [("INCREASE IN FRAME EER AGAINST CLEAN  ·  MEAN OF 3 SEEDS  ·  LONGER IS WORSE",
            {"font": MONO_FONT, "size": 10, "color": DIM})], space_after=0)
BAR_X, BAR_MAX, SCALE = 3.15, 5.3, 0.0280
for i, (name, rate, delta, unseen) in enumerate([
    ("mp3_64k", "64k", 0.0032, False),
    ("opus_24k", "24k", 0.0041, False),
    ("mp3_32k", "32k", 0.0098, False),
    ("opus_12k", "12k", 0.0100, False),
    ("amrnb_12k2", "12.2k", 0.0196, True),
    ("opus_6k", "6k", 0.0280, True),
]):
    y = 2.2 + i * 0.52
    colour = RED if unseen else BLUE
    tf = tb(s, L, y + 0.02, 2.25, 0.3)
    write(tf, [("%s  %s" % (name, rate),
                {"font": MONO_FONT, "size": 12, "color": colour if unseen else BODY})],
          align=PP_ALIGN.RIGHT, space_after=0)
    w = BAR_MAX * delta / SCALE
    bar(s, BAR_X, y, w, 0.27, colour)
    tf = tb(s, BAR_X + w + 0.12, y + 0.02, 2.6, 0.3)
    write(tf, [("+%.4f%s" % (delta, "   unseen" if unseen else ""),
                {"font": MONO_FONT, "size": 12, "color": colour if unseen else BODY})],
          space_after=0)
hline(s, 5.55)
for i, txt in enumerate([
    [("Monotone within each family. ", B),
     ("Opus: +0.0041, +0.0100, +0.0280 as the bitrate falls. MP3: +0.0032, +0.0098. "
      "It tracks how much the codec discards, not which encoder it is.", {})],
    [("Larger than the seed spread ", B),
     ("(±0.003 to ±0.005), and every one of the six conditions is worse than "
      "clean in all three seeds.", {})],
]):
    tf = tb(s, L + i * 6.05, 5.72, 5.7, 1.0)
    write(tf, [(t, {**o, "size": 13}) for t, o in txt], line=1.3, space_after=0)
footer(s, "10 / 18")
notes(s, "Clean frame EER is 0.2101. Every compressed condition is worse, in every seed, "
         "and the size of the loss follows the bitrate inside each codec family - so this is "
         "not an artefact of one encoder, it tracks information thrown away. The two red bars "
         "are the conditions nobody trained on. One caution I will state before I am asked: "
         "opus_6k is both unseen and the lowest bitrate, so I cannot use it to argue that "
         "unseen-ness as such is what hurts. The clean comparison is amrnb at 12.2k against "
         "opus at 12k - same bitrate, roughly double the loss.")

# --------------------------------------------------------- 11. h1 mechanism
s = new_slide(dark=True)
eyebrow(s, "RESULT 1, THE PART I DID NOT EXPECT", dark=True)
title(s, "Compression does not make it blind. It makes it trigger-happy.", dark=True)
cw = 3.73
for i, (label, big, colour, body) in enumerate([
    ("FRAME RECALL", "0.689 → 0.764", SKY, "Goes up as the bitrate falls."),
    ("FRAME PRECISION", "0.451 → 0.337", SALMON, "Collapses at the same time."),
    ("MISSED REGIONS, OF 263", "1 → 0", PALE,
     "It misses fewer regions under compression, not more."),
]):
    x = L + i * (cw + 0.32)
    card(s, x, 2.3, cw, 2.1, dark=True)
    tf = card_text(s, x, 2.3, cw, 2.1)
    write(tf, [(label, {"font": MONO_FONT, "size": 10, "color": LABEL_DARK})], space_after=10)
    write(tf, [(big, {"font": HEAD_FONT, "size": 26, "bold": True, "color": colour})],
          first=False, space_after=10, line=1.0)
    write(tf, [(body, {"size": 13, "color": TEXT_DARK})], first=False, space_after=0, line=1.28)
hline(s, 4.75, color=EDGE_DARK)
tf = tb(s, L, 4.95, W, 1.4)
write(tf, [("The compressed signal does not hide the edit. It pushes the model's "
            "frame-wise cue past the threshold in more places.",
            {"size": 18, "color": PAPER})], line=1.3, space_after=12)
write(tf, [("This matters for the remedy: the answer is calibration and score smoothing, "
            "not simply “train on more distortion”.",
            {"size": 12.5, "color": RGBColor(0x8D, 0x93, 0xA6)})],
      first=False, space_after=0, line=1.25)
footer(s, "11 / 18", dark=True)
notes(s, "I had assumed H1 would fail the way you would guess - the codec smears the "
         "evidence and the model stops seeing the edit. That is not what happens. Recall "
         "goes up. Missed regions go down to zero. What collapses is precision. Compression "
         "is adding false positives, not removing true ones. That changed what I think the "
         "fix is, and it is also why my second hypothesis was aimed at slightly the wrong "
         "target.")

# ------------------------------------------------------------ 12. h2 result
s = new_slide()
eyebrow(s, "RESULT 2  ·  THE ABLATION")
title(s, "H2 is rejected. Augmentation did not recover the loss.", size=28, h=0.6)
rows = [["Condition", "Clean-trained", "Augmented", "Difference", "Seeds improved"]]
data = [
    ("clean", "0.2101", "0.2147", "+0.0045", "0 / 3", RED, True),
    ("opus_12k", "0.2201", "0.2215", "+0.0014", "2 / 3", None, False),
    ("opus_24k", "0.2142", "0.2179", "+0.0038", "1 / 3", None, False),
    ("mp3_32k", "0.2199", "0.2209", "+0.0010", "2 / 3", None, False),
    ("mp3_64k", "0.2133", "0.2164", "+0.0031", "1 / 3", None, False),
    ("opus_6k", "0.2381", "0.2353", "−0.0028", "3 / 3", BLUE, True),
    ("amrnb_12k2", "0.2297", "0.2317", "+0.0021", "1 / 3", None, False),
]
for name, a, b, d, seeds, colour, strong in data:
    c = colour if colour else BODY
    rows.append([
        (name, {"font": MONO_FONT, "color": c, "bold": False}),
        (a, {"bold": False}), (b, {"bold": False}),
        (d, {"color": c, "bold": strong}),
        (seeds, {"color": c, "bold": strong}),
    ])
table(s, L, 1.95, W, rows, col_w=[2.6, 2.4, 2.3, 2.3, 2.23], size=12, row_h=0.33)
hline(s, 4.65)
for i, txt in enumerate([
    [("Both clauses of H2 fail. ", {"bold": True, "color": RED}),
     ("It costs +0.0045 on clean audio — the drop H2 explicitly disallowed — and "
      "on five of six compressed conditions the difference is positive and "
      "seed-inconsistent.", {})],
    [("One condition survives. ", {"bold": True, "color": BLUE}),
     ("At 6 kbit/s it helps in all three seeds. But the spread (0.0025) nearly equals the "
      "mean (0.0028): a consistent direction, not a measured size.", {})],
]):
    tf = tb(s, L + i * 6.05, 4.85, 5.7, 1.4)
    write(tf, [(t, {**o, "size": 13}) for t, o in txt], line=1.3, space_after=0)
footer(s, "12 / 18")
notes(s, "Negative result, reported as one. Augmentation helps in exactly one place: the "
         "most violent condition, Opus at 6k, where all three seeds agree. Everywhere else "
         "it is noise or slightly harmful, and on clean audio it costs performance in every "
         "single seed - which is the clause I wrote into H2 before I ran anything. One more "
         "thing I will not oversell: even the opus_6k win has a spread almost as large as "
         "its mean. With three seeds I can tell you the direction was consistent. I cannot "
         "tell you the size.")

# ------------------------------------------------------- 13. baseline 2x2
s = new_slide()
eyebrow(s, "RESULT 3  \u00b7  AGAINST A CLASSICAL BASELINE")
title(s, "The two model families rank in opposite orders", size=28, h=0.6)
tf = tb(s, L, 1.52, W, 0.4)
write(tf, [("LFCC + a small CNN: 40,000 parameters, no pretraining. Same frame grid, same "
            "labels, same metrics, same frozen-threshold rule.", {"size": 13, "color": DIM})],
      space_after=0)
rows = [["Clean frame EER", "no context", "context (180 ms)", "context is worth"]]
for name, a, b, gain, colour in [
    ("WavLM features", "0.2101", "0.1893", "\u22120.0208  (3/3)", None),
    ("LFCC features", "0.2343", "0.1484", "\u22120.0860  (3/3)", BLUE),
]:
    rows.append([
        (name, {"bold": True, "color": INK}),
        (a, {"bold": False}), (b, {"bold": False, "color": colour or BODY}),
        (gain, {"color": colour or BODY, "bold": colour is not None}),
    ])
rows.append([
    ("features are worth", {"bold": True, "color": INK}),
    ("+0.0242  (0/3)", {"color": RED, "bold": True}),
    ("\u22120.0410  (3/3)", {"color": BLUE, "bold": True}),
    ("the ranking flips", {"color": DIM, "bold": False}),
])
table(s, L, 2.05, W, rows, col_w=[3.3, 2.9, 3.1, 3.53], size=12.5, row_h=0.38)
card(s, L, 3.75, 5.75, 1.75, accent=RED)
tf = card_text(s, L, 3.75, 5.75, 1.75)
write(tf, [("ON CLEAN AUDIO, THE BASELINE WINS", {"font": MONO_FONT, "size": 10, "color": DIM})],
      space_after=7)
write(tf, [("0.1484 against 0.2101 \u2014 and on every other metric too. Taken alone this "
            "says the foundation model is not earning its place.", {"size": 13})],
      first=False, space_after=0, line=1.26)
card(s, L + 6.05, 3.75, 5.7, 1.75, accent=BLUE)
tf = card_text(s, L + 6.05, 3.75, 5.7, 1.75)
write(tf, [("UNDER COMPRESSION, IT COLLAPSES", {"font": MONO_FONT, "size": 10, "color": DIM})],
      space_after=7)
write(tf, [("Worst case +0.3015 against +0.0280: ", {"size": 13}),
           ("eleven times", {"size": 13, "bold": True, "color": BLUE}),
           (" the loss. By MP3 at 64 kbit/s \u2014 the mildest condition \u2014 it is "
            "already behind.", {"size": 13})],
      first=False, space_after=0, line=1.26)
hline(s, 5.72)
tf = tb(s, L, 5.9, W, 0.8)
write(tf, [("Why this justifies the whole question. ", B),
           ("Every published localization result on this corpus is a clean-audio result. "
            "The ordering those results induce between model families does not survive "
            "the channel a real voice message passes through.", {})],
      size=13.5, line=1.3, space_after=0)
footer(s, "13 / 18")
notes(s, "This is the result I would lead with. I did not use 'frozen WavLM plus a linear "
         "head' as the baseline, because that varies the head and measures the head. I used "
         "LFCC with a small CNN - no pretraining at all - because only a model without WavLM "
         "can tell you whether WavLM is doing the work. On clean audio it beat my model on "
         "every single metric, which was not what I expected. Then I found a confound I had "
         "made myself: the baseline had 180 ms of context and my head had none. So I ran all "
         "four cells. Context helps both families, and it helps the classical one four times "
         "more, which means the ranking depends on context - an interaction, not a main "
         "effect. But the robustness gap is a feature effect and it is huge. Eleven times "
         "the degradation. A reader of the clean-only table would draw the opposite "
         "conclusion from the one the compressed table supports.")

# -------------------------------------------------------- 14. boundary / BAM
s = new_slide()
eyebrow(s, "RESULT 4  \u00b7  THE COMPETITIVE MODEL")
title(s, "A boundary-aware mechanism adds nothing at this scale", size=28, h=0.6)
card(s, L, 1.75, 5.75, 2.5, accent=BLUE)
tf = card_text(s, L, 1.75, 5.75, 2.5)
write(tf, [("WHAT BAM DOES, AND WHAT I BUILT", {"font": MONO_FONT, "size": 10, "color": DIM})],
      space_after=8)
write(tf, [("BAM predicts a boundary per frame and uses it to ", {"size": 13}),
           ("gate message passing", {"size": 13, "bold": True, "color": INK}),
           (" between neighbours, so information stops mixing across an edge. Their "
            "network at 20 ms needs ~2.6 GB of activations and 1,600 ResNet passes per "
            "step \u2014 a GPU workload.", {"size": 13})],
      first=False, space_after=6, line=1.26)
write(tf, [("I reimplemented the mechanism at CPU scale: same gating, same auxiliary "
            "loss at 0.5, on my frozen encoder.", {"size": 13})],
      first=False, space_after=0, line=1.26)
rows = [["Clean audio, 3 seeds", "Frame EER", "Segments", "Boundary"]]
for name, eer, segs, bnd, strong in [
    ("WavLM + conv head", "0.1893", "1,690", "168.4 ms", False),
    ("WavLM + boundary gate", "0.1929", "1,623", "176.5 ms", True),
]:
    rows.append([
        (name, {"bold": strong, "color": INK if strong else BODY}),
        (eer, {"bold": False}), (segs, {"bold": False}), (bnd, {"bold": False}),
    ])
table(s, L + 6.05, 1.75, 5.7, rows, col_w=[2.3, 1.2, 1.1, 1.1], size=12, row_h=0.38)
tf = tb(s, L + 6.05, 3.05, 5.7, 1.3)
write(tf, [("Paired by seed the gate costs ", {"size": 13}),
           ("+0.0036 EER", {"size": 13, "bold": True, "color": RED}),
           (" on clean audio (1 of 3 seeds improved) and +0.0034 at opus_6k (0 of 3). "
            "Both differences are smaller than the seed spread.", {"size": 13})],
      line=1.28, space_after=0)
hline(s, 4.5)
for i, txt in enumerate([
    [("This is a substitute, not BAM. ", {"bold": True, "color": RED}),
     ("Frozen WavLM-Base+ rather than fine-tuned Large, convolutions rather than graph "
      "attention, 10\u2075 parameters rather than 10\u2077. No number from it may be "
      "reported as a BAM result.", {})],
    [("What it does support. ", {"bold": True, "color": BLUE}),
     ("At this scale the gating adds nothing the convolution does not already give. "
      "notebooks/kaggle_run_bam.py runs the real thing on a GPU \u2014 written, pinned "
      "to their commit, never executed.", {})],
]):
    tf = tb(s, L + i * 6.05, 4.7, 5.7, 1.5)
    write(tf, [(x, {**o, "size": 13}) for x, o in txt], line=1.3, space_after=0)
footer(s, "14 / 18")
notes(s, "The protocol asks for a recent competitive model and names BAM. I want to be "
         "exact about what I did and did not do. I read their code at a pinned commit, I "
         "measured what running it at 20 ms would cost, and it is a GPU workload - about "
         "2.6 gigabytes of activations per step. So I did what the course allows: a lighter "
         "substitute. I took their actual mechanism, the boundary-gated message passing and "
         "the auxiliary loss at weight 0.5, and put it on my frozen encoder. The answer is "
         "that it adds nothing here. It emits the fewest segments of any arm, but only four "
         "percent fewer than a plain convolution, and it is slightly worse on EER. I am not "
         "claiming this refutes BAM. I am claiming that at this scale the convolution "
         "already provides what the gate was meant to provide. The Kaggle script is in the "
         "repository so the real comparison can be run; it has never been executed and it "
         "says so at the top.")

# -------------------------------------------------------- 13. fragmentation
s = new_slide()
eyebrow(s, "THE FINDING I WAS NOT LOOKING FOR")
title(s, "The biggest problem has nothing to do with compression")
card(s, L, 2.3, 3.1, 2.4, accent=RED)
tf = card_text(s, L, 2.3, 3.1, 2.4)
write(tf, [("ON CLEAN AUDIO", {"font": MONO_FONT, "size": 10, "color": DIM})], space_after=6)
write(tf, [("11×", {"font": HEAD_FONT, "size": 46, "bold": True, "color": RED})],
      first=False, space_after=8, line=1.0)
write(tf, [("predicted segments per true edited region. 3,018 predictions for 263 regions.",
            {"size": 13})], first=False, space_after=0, line=1.28)
x2 = L + 3.42
for i, (head, body, accent, note) in enumerate([
    ("It starts late and stops early",
     "Signed boundary bias: +162 ms at the start, −194 ms at the end. Predictions sit "
     "inside the true span, shrunk by about a third of a second.", None,
     "An absolute boundary error would have hidden this entirely."),
    ("So what did the model actually learn?",
     "A frame-wise cue that fires in bursts inside an edited region — not a "
     "region-level representation with boundaries. It is a frame classifier being "
     "evaluated as a localizer.", BLUE, None),
]):
    y = 2.3 + i * 1.26
    h = 1.16
    card(s, x2, y, 8.41, h, accent=accent)
    tf = card_text(s, x2, y, 8.41, h)
    write(tf, [(head, {"size": 14, "bold": True, "color": INK})], space_after=5)
    write(tf, [(body, {"size": 12.5})], first=False, space_after=4, line=1.25)
    if note:
        write(tf, [(note, {"size": 11, "color": DIM})], first=False, space_after=0)
hline(s, 4.95)
tf = tb(s, L, 5.15, W, 1.2)
write(tf, [("Scale of the two problems. ", B),
           ("Compression moves frame EER by 0.003 to 0.028. Fragmentation is present on "
            "clean audio at first order. Slide 13 is the first evidence on the fix: "
            "180 ms of context nearly halves it, to 1,690 segments — still six times "
            "the 263 real regions.", {})],
      size=13.5, line=1.3, space_after=0)
footer(s, "15 / 18")
notes(s, "This is the thing I would put first if I were starting again. Eleven predicted "
         "fragments for every real region, and they sit inside the true span rather than "
         "covering it. Compression changes EER in the third decimal place; this is a "
         "first-order failure that is already there on clean audio. I did not add a "
         "smoothing step, and I want to say why: it was not part of the pre-registered "
         "comparison, and adding it after seeing the results would have turned a controlled "
         "ablation into a search for a better number.")

# ------------------------------------------------------------- 14. validity
s = new_slide()
eyebrow(s, "THREATS TO VALIDITY")
title(s, "Three I ruled out in advance, one I only caught afterwards")
card(s, L, 2.3, 5.75, 2.65, accent=BLUE)
tf = card_text(s, L, 2.3, 5.75, 2.65)
write(tf, [("MEASURED, NOT ASSUMED", {"font": MONO_FONT, "size": 10, "color": DIM})],
      space_after=9)
for head, rest in [
    ("Codec delay", " shifting the labels — aligned, with a correlation-margin test."),
    ("Variable-length padding", " altering features — 0.55 feature drift at 3× "
                               "padding, so all crops are equal length."),
    ("Class weight", " from the wrong distribution — measured on crops (19.77%), "
                     "not files (15.86%)."),
]:
    write(tf, [("•  ", {"color": BLUE}), (head, B), (rest, {})],
          first=False, size=12.5, space_after=7, line=1.25)
card(s, L + 6.08, 2.3, 5.75, 2.65, accent=RED)
tf = card_text(s, L + 6.08, 2.3, 5.75, 2.65)
write(tf, [("FOUND AFTER THE FIRST RESULTS EXISTED",
            {"font": MONO_FONT, "size": 10, "color": DIM})], space_after=7)
write(tf, [("My test set was 4 speakers, not 69", {"size": 16, "bold": True, "color": INK})],
      first=False, space_after=7)
write(tf, [("I sampled the first 250 rows of the evaluation split. That split is ordered by "
            "speaker, so the sample covered ", {}),
           ("4 of 69 speakers", B),
           (" while being reported as a test-set result. Nothing in the output said so.", {})],
      first=False, size=12.5, space_after=7, line=1.25)
write(tf, [("First round discarded. Sampler replaced with a round-robin over speakers, plus "
            "regression tests. Every number in this talk is from the corrected sampler.",
            {"size": 11, "color": DIM})], first=False, space_after=0, line=1.2)
hline(s, 5.15)
tf = tb(s, L, 5.35, W, 0.8)
write(tf, [("A speaker-disjoint protocol is only as good as the sampling that feeds it "
            "— and that failure was completely silent.", {})],
      size=14, line=1.3, space_after=0)
footer(s, "16 / 18")
notes(s, "I want to show you this rather than hide it. I had a full set of results, tables "
         "written, and then noticed that my 250-file test sample was taking the first 250 "
         "rows of a file list that happens to be sorted by speaker. So I was reporting a "
         "69-speaker test result computed on four voices. I threw those numbers away, "
         "rewrote the sampler to go round-robin across speakers, added tests so it cannot "
         "regress, and re-ran everything - which is also when I went from one seed to three. "
         "Every number you have seen today is from after that fix.")

# --------------------------------------------------------------- 15. limits
s = new_slide()
eyebrow(s, "WHAT THIS STUDY CANNOT TELL YOU")
title(s, "Limits I would rather state than be asked")
specs = [
    (L, 2.3, "The effects and the noise are the same size",
     "H2's differences are of the same order as the seed spread. I can say augmentation "
     "did not produce a large reliable gain. I cannot say the true effect is zero."),
    (L, 4.05, "Two metrics are confounded",
     "Segment IoU and boundary error appear to improve under compression. They are computed "
     "on matched segments, and compression makes the model emit more segments."),
    (L + 6.08, 2.3, "Unseen-ness is partly confounded with severity",
     "opus_6k is also the lowest bitrate; amrnb_12k2 is also the only narrowband one. Only "
     "the 12k-against-12.2k comparison is controlled."),
    (L + 6.08, 4.05, "Scope",
     "One editing system (E1, VoiceCraft). Substitutions only, no deletions. ffmpeg round "
     "trips, not real network conditions. Read speech in quiet. CPU-scale pilot with a "
     "frozen encoder and a 250-file test sample."),
]
for x, y, head, body in specs:
    card(s, x, y, 5.75, 1.6)
    tf = card_text(s, x, y, 5.75, 1.6)
    write(tf, [(head, {"size": 14.5, "bold": True, "color": INK})], space_after=6)
    write(tf, [(body, {"size": 12.5})], first=False, space_after=0, line=1.25)
footer(s, "17 / 18")
notes(s, "I would rather put these up myself than have them come out in questions. The "
         "honest summary of H2 is: if codec augmentation helps this task, it helps by less "
         "than this experiment can resolve. And two of my own metrics mislead in a specific "
         "direction, which I found by checking the segment counts alongside them - I kept "
         "them in the paper with that warning attached rather than quietly removing the ones "
         "that disagreed.")

# --------------------------------------------------------- 16. contribution
s = new_slide(dark=True)
eyebrow(s, "WHAT THIS ADDS, AND WHAT I WOULD DO NEXT", dark=True)
title(s, "Contribution", dark=True)
cw = 3.73
for i, (label, body) in enumerate([
    ("1 — A QUESTION NOBODY HAD ASKED",
     "Transmission-codec robustness of frame-level edit localization, separated carefully "
     "from the neural-codec condition prior work already ships."),
    ("2 — A PIPELINE THAT DOES NOT CORRUPT LABELS",
     "Label-preserving compression with a correlation-margin alignment test, and metrics "
     "— segment IoU, signed boundary bias — that this corpus's prior work does "
     "not report."),
    ("3 — TWO RESULTS, ONE NEGATIVE",
     "Compression degrades localization monotonically with bitrate, by over-triggering. "
     "The standard channel-robustness remedy did not fix it."),
]):
    x = L + i * (cw + 0.32)
    card(s, x, 2.3, cw, 2.25, dark=True)
    tf = card_text(s, x, 2.3, cw, 2.25)
    write(tf, [(label, {"font": MONO_FONT, "size": 9.5, "color": LABEL_DARK})], space_after=9)
    write(tf, [(body, {"size": 13, "color": PALE})], first=False, space_after=0, line=1.3)
hline(s, 4.9, color=EDGE_DARK)
tf = tb(s, L, 5.1, W, 1.1)
write(tf, [("THE NEXT EXPERIMENT, IN ORDER", {"font": MONO_FONT, "size": 10,
                                              "color": LABEL_DARK})], space_after=8)
write(tf, [("1. ", {"bold": True, "color": PAPER}),
           ("Temporal coherence on the output — the first-order problem.    ",
            {"color": PALE}),
           ("2. ", {"bold": True, "color": PAPER}),
           ("Unfreeze the top encoder layers, to test whether H2 failed for lack of "
            "capacity rather than lack of signal.", {"color": PALE})],
      first=False, size=14, line=1.3, space_after=0)
footer(s, "18 / 18  ·  307 tests  ·  3 seeds  ·  every number traceable to a run directory",
       dark=True)
notes(s, "To close. The contribution is a question that had not been asked cleanly, a "
         "pipeline that answers it without corrupting its own labels, and two results - one "
         "supported, one rejected. And an ordering for what comes next: fix the "
         "fragmentation first, because it is larger than anything compression does; then "
         "unfreeze the top encoder layers, because the most likely reason H2 failed is that "
         "a two-layer head on a frozen encoder has nowhere to put an invariance. Thank you - "
         "I am happy to take questions.")

# ------------------------------------------------------------- 19. thank you
s = new_slide(dark=True)
eyebrow(s, "THANK YOU  ·  QUESTIONS WELCOME", dark=True)
tf = tb(s, L, 1.5, W, 1.9)
write(tf, [("Thank you.", {"font": HEAD_FONT, "size": 54, "bold": True,
                           "color": PAPER})], space_after=0, line=1.05)
tf = tb(s, L, 2.95, 10.2, 1.5)
write(tf, [("Compression does not hide the edit — it makes the localizer "
            "over-trigger. Finding ", {"size": 18, "color": PALE}),
           ("where", {"size": 18, "color": PALE, "italic": True}),
           (" is still an open problem.", {"size": 18, "color": PALE})],
      line=1.35, space_after=0)
hline(s, 4.7, color=EDGE_DARK)
cw = 3.73
for i, (label, body) in enumerate([
    ("HYPOTHESES", "H1 supported. H2 rejected, and reported as such."),
    ("EVIDENCE", "5 arms  ·  3 seeds  ·  7 conditions  ·  307 tests."),
    ("TRACEABLE", "Every number comes from a run directory in the repository."),
]):
    x = L + i * (cw + 0.32)
    tf = tb(s, x, 4.95, cw, 1.0)
    write(tf, [(label, {"font": MONO_FONT, "size": 9.5, "color": LABEL_DARK})],
          space_after=7)
    write(tf, [(body, {"size": 13, "color": PALE})], first=False,
          space_after=0, line=1.3)
tf = tb(s, L, 6.05, W, 0.6)
write(tf, [("Djeneba Diallo", {"font": HEAD_FONT, "size": 17, "bold": True,
                               "color": PAPER}),
           ("   ·   262168023   ·   Istanbul Atlas University",
            {"size": 15, "color": TEXT_DARK})], space_after=0)
footer(s, "github.com/Djenni23/compression-robust-localization", dark=True)
notes(s, "Thank you for listening. I am happy to take questions.")

prs.save(OUT)
print("written:", OUT)
print("slides :", len(prs.slides._sldIdLst))
