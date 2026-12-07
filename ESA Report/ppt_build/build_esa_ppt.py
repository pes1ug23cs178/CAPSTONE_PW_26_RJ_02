"""End Semester Assessment deck (Capstone Phase 3) on the department template ESA_Phase3_PPT-Template.pptx.

Keeps the template's slides 1, 2 and "Thank You", copies its header, title style, PES logo and footer onto every
content slide, and removes the guidance slides. Numbers come from the same loaders as the report and the poster.
Run: python "ESA Report/ppt_build/build_esa_ppt.py"
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ESA = HERE.parent
sys.path.insert(0, str(ESA / "build"))
from ch10_11 import _fauc, _fcross, _pair  # noqa: E402
from data import R  # noqa: E402

TPL = ESA / "ESA_Phase3_PPT-Template.pptx"
OUT = ESA / "output" / "PW26_RJ_02_ESA_Phase3.pptx"
FIG = ESA / "build" / "figs"
RES = ESA.parent / "results"

TITLE = "Generalized Deepfake Detection Framework with Scalable Multimodal Integration"
SHORT = "Generalized Deepfake Detection Framework"
FOOT = "Charan L_Deepak S N_Samrudh N Shindhe_Samarth Gowda G M"
FONT = "Calibri"
ORANGE, RUST, BLUE, GREEN = RGBColor(0xE4, 0x6C, 0x0A), RGBColor(0xBD, 0x58, 0x2C), RGBColor(0x1F, 0x4E, 0x9C), RGBColor(0x2F, 0x7D, 0x4F)
INK, MUTED, GREY = RGBColor(0x26, 0x26, 0x26), RGBColor(0x59, 0x59, 0x59), RGBColor(0x9A, 0x9A, 0x9A)
TINT, TINT2, TINT3, WHITE = RGBColor(0xFD, 0xF0, 0xE2), RGBColor(0xEA, 0xF0, 0xFB), RGBColor(0xE6, 0xF3, 0xEA), RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation(TPL)
SL = list(prs.slides)
OBJ = SL[2].slide_layout
_src = {sh.name: sh for sh in SL[2].shapes}
HEADER_EL = next(sh for sh in SL[2].shapes if sh.has_text_frame and sh.text_frame.text.startswith("Title of the Project"))._element
FOOTER_EL = next(sh for sh in SL[2].shapes if sh.is_placeholder and "name1" in sh.text_frame.text)._element
LOGO = HERE / "logo_esa.png"
LOGO.write_bytes(next(sh for sh in SL[2].shapes if sh.shape_type == 13).image.blob)


# ------------------------------------------------------------------ helpers
def _font(run, size, color=INK, bold=False, italic=False, name=FONT):
    run.font.name, run.font.size, run.font.bold, run.font.italic = name, Pt(size), bold, italic
    run.font.color.rgb = color


def bullet(p, indent=0.28):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent))))
    pPr.set("indent", str(int(-Inches(indent))))
    for t in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for e in pPr.findall(qn(t)):
            pPr.remove(e)
    bf = etree.SubElement(pPr, qn("a:buFont")); bf.set("typeface", "Arial")
    bc = etree.SubElement(pPr, qn("a:buChar")); bc.set("char", "•")


def text(slide, x, y, w, h, paras, size=16, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, bullets=False,
         space=6, name=None):
    """paras: list of str or list of (text, dict(bold, color, size, italic)) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        runs = para if isinstance(para, list) else [(para, {})]
        for t, o in runs:
            r = p.add_run()
            r.text = t
            _font(r, o.get("size", size), o.get("color", color), o.get("bold", False), o.get("italic", False))
        if bullets:
            bullet(p)
    return tb


def box(slide, x, y, w, h, fill=TINT, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line; s.line.width = Pt(1)
    s.shadow.inherit = False
    s.adjustments[0] = 0.06
    s.text_frame.text = ""
    return s


def card(slide, x, y, w, h, head, body, fill=TINT, head_color=RUST, size=15, num=None):
    box(slide, x, y, w, h, fill)
    top = y + 0.12
    hx = x + 0.2
    if num is not None:
        c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.18), Inches(top + 0.02), Inches(0.42), Inches(0.42))
        c.fill.solid(); c.fill.fore_color.rgb = ORANGE; c.line.fill.background()
        tf = c.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        r = tf.paragraphs[0].add_run(); r.text = str(num); _font(r, 14, WHITE, True)
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        hx = x + 0.7
    text(slide, hx, top, x + w - hx - 0.15, 0.46, [[(head, {"bold": True, "color": head_color})]], size=size + 2,
         anchor=MSO_ANCHOR.MIDDLE)
    is_list = isinstance(body, list)
    text(slide, x + 0.2, top + 0.55, w - 0.35, h - 0.7, body if is_list else [body], size=size, bullets=is_list,
         space=5 if is_list else 4)


def stat(slide, x, y, w, big, label, color=RUST, fill=TINT, h=1.45):
    box(slide, x, y, w, h, fill)
    text(slide, x + 0.1, y + 0.08, w - 0.2, 0.75, [[(big, {"bold": True, "color": color})]], size=32, align=PP_ALIGN.CENTER)
    text(slide, x + 0.15, y + 0.8, w - 0.3, h - 0.85, [label], size=13, color=MUTED, align=PP_ALIGN.CENTER, space=0)


def picture(slide, path, x, y, w, h):
    from PIL import Image
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    return slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def table(slide, x, y, w, rows, widths, size=14, row_h=0.42, head_fill=ORANGE, bold_rows=()):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows))).table
    for j, cw in enumerate(widths):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]; p.text = ""
            r = p.add_run(); r.text = str(val)
            _font(r, size, WHITE if i == 0 else INK, bold=(i == 0 or i in bold_rows))
            cell.fill.solid()
            cell.fill.fore_color.rgb = head_fill if i == 0 else (TINT3 if i in bold_rows else (TINT if i % 2 else WHITE))
    return t


def chart_bar(slide, x, y, w, h, cats, series, colors, title=None, vmin=None, vmax=None, fmt="0.00", legend=False,
              horizontal=False, labels=True):
    cd = CategoryChartData(); cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    ch = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.font.name, ch.font.size = FONT, Pt(13)
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        _font(ch.chart_title.text_frame.paragraphs[0].runs[0], 15, MUTED, True)
    va = ch.value_axis
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE3, 0xE3)
    va.tick_labels.font.color.rgb = MUTED
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = fmt, False
    va.format.line.fill.background()
    ch.category_axis.tick_labels.font.color.rgb = INK
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(13)
    plot = ch.plots[0]
    plot.gap_width = 60
    plot.has_data_labels = labels
    if labels:
        dl = plot.data_labels
        dl.number_format, dl.number_format_is_linked = fmt, False
        dl.font.size, dl.font.color.rgb = Pt(12), INK
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
    for s, c in zip(plot.series, colors):
        s.format.fill.solid(); s.format.fill.fore_color.rgb = c
    return ch


def new(title, size=34):
    """A content slide in the template's style: header, title placeholder, PES logo, team names in the footer."""
    s = prs.slides.add_slide(OBJ)
    for ph in list(s.placeholders):
        if ph.placeholder_format.type != 1 and ph.placeholder_format.idx != 0:   # keep only the title
            ph._element.getparent().remove(ph._element)
    t = s.shapes.title
    t.text = title
    from pptx.enum.dml import MSO_THEME_COLOR
    for r in t.text_frame.paragraphs[0].runs:   # the template's title style: bold, theme accent 2 (orange)
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.color.theme_color = MSO_THEME_COLOR.ACCENT_2
    t.left, t.top, t.width, t.height = Inches(0.55), Inches(0.42), Inches(11.2), Inches(1.15)
    t.text_frame.word_wrap = True
    s.shapes._spTree.append(copy.deepcopy(HEADER_EL))
    s.shapes._spTree.append(copy.deepcopy(FOOTER_EL))
    s.shapes.add_picture(str(LOGO), Inches(11.92), Inches(0.0), Inches(1.42), Inches(1.12))
    for sh in s.shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith("Title of the Project"):
            sh.text_frame.paragraphs[0].runs[0].text = SHORT
        elif sh.is_placeholder and "name1" in sh.text_frame.text:
            sh.text_frame.paragraphs[0].runs[0].text = FOOT
            sh.left, sh.width = Inches(3.17), Inches(7.0)
    return s


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


# ------------------------------------------------------------------ numbers
v = R.val
b1x, c1x, g2x, f1x = (v(m, "Cross-dataset") for m in ("B1", "C1", "G2", "F1"))
rob = lambda m, c: v(m, c, "3. Robust")  # noqa: E731
pg = {r[0]: float(r[4]) for r in R.table("5. Explanations")[1:]}
eff = R.eff.set_index("model")
s3_ms = eff.loc["s3_kd_full", "cpu_onnx_latency_ms_bs1"]
x1c, f1c = R.seed_mean("x1_ffpp_dfd", "celebdf_test_video_auc")[0], R.seed_mean("f1_grace_dct", "celebdf_test_video_auc")[0]
FULL = [("b1_swin_full", "Swin-B (B1)"), ("c1_clip_lora_full", "CLIP + LoRA (C1)"), ("c2_clip_sbi_full", "C1 + self-blends (C2)"),
        ("f1_grace_dct_full", "GRACE (F1)"), ("f1h_grace_dct_h264_full", "GRACE + H.264 (F1h)")]
bands = pd.read_csv(RES / "fullff" / "app_bands_eval.csv")
bb = bands[(bands.model == "f1h_grace_dct_h264_full") & (bands.split == "celebdf_test")].set_index("rule")
bsum = pd.read_csv(RES / "fullff" / "browser_summary.csv").set_index("item").value

# ------------------------------------------------------------------ slide 1: title (template slide, filled)
s1 = SL[0]
for sh in s1.shapes:
    if not sh.has_text_frame:
        continue
    if "Project Title" in sh.text_frame.text:
        tf = sh.text_frame
        vals = [TITLE, "PW26_RJ_02", "Dr. Jyothi R, Associate Professor",
                "Charan L, Deepak S N, Samrudh N Shindhe, Samarth Gowda G M"]
        labels = ["Project Title", "Project ID", "Project Guide", "Project Team"]
        style = tf.paragraphs[0].runs[0].font
        for p, lab, val in zip(tf.paragraphs, labels, vals):
            for r in list(p.runs):
                r._r.getparent().remove(r._r)
            pPr = p._p.get_or_add_pPr()
            tabs = pPr.find(qn("a:tabLst"))
            if tabs is None:
                tabs = etree.SubElement(pPr, qn("a:tabLst"))
            tab = etree.SubElement(tabs, qn("a:tab")); tab.set("pos", str(int(Inches(2.2)))); tab.set("algn", "l")
            r = p.add_run(); r.text = lab; _font(r, 16, BLUE, name="Trebuchet MS")
            r = p.add_run(); r.text = "\t:  " + val; _font(r, 16, INK, name="Trebuchet MS")
        sh.left, sh.top, sh.width, sh.height = Inches(1.3), Inches(4.75), Inches(11.4), Inches(2.0)
text(s1, 1.5, 3.95, 10.3, 0.7, [[("GRACE: a deepfake detector that works on new videos, survives compression and "
                                 "explains its answer", {"color": RUST, "italic": True})]], size=20, align=PP_ALIGN.CENTER)

# ------------------------------------------------------------------ slide 2: outline (template list kept, footer filled)
for sh in SL[1].shapes:
    if sh.has_text_frame and sh.text_frame.text.startswith("Title of the Project"):
        sh.text_frame.paragraphs[0].runs[0].text = SHORT
    elif sh.is_placeholder and "name1" in sh.text_frame.text:
        sh.text_frame.paragraphs[0].runs[0].text = FOOT
        sh.left, sh.width = Inches(3.17), Inches(7.0)

# ------------------------------------------------------------------ Abstract
s = new("Abstract")
text(s, 0.6, 1.75, 7.6, 5.0, [
    [("Problem. ", {"bold": True, "color": RUST}), ("Fake face videos are easy to make. Most detectors only work on the "
      "kind of videos they were trained on, fail on compressed uploads and give no reason for their answer.", {})],
    [("Objective. ", {"bold": True, "color": RUST}), ("A detector that generalises to unseen datasets, stays accurate on "
      "compressed video, explains each verdict, and runs on an ordinary computer.", {})],
    [("Approach. ", {"bold": True, "color": RUST}), ("GRACE scores 10 named clues of face editing with a CLIP ViT-L/14 "
      "backbone (LoRA) and a DCT branch; the verdict is a weighted sum of the clues, whose labels come free from the "
      "recipe that makes our training fakes. A 4.7 M-parameter student copies it for CPUs and browsers.", {})],
    [("Context. ", {"bold": True, "color": RUST}), ("Our Phase-2 accuracy of 98.98% came from leaked test videos, so "
      "Phase 3 rebuilt the evaluation: splits by source video, choices on validation data only, three unseen test sets.",
      {})],
], size=17, space=12)
stat(s, 8.6, 1.8, 4.1, f"{f1x:.3f}", f"AUC on unseen datasets\n(Swin-B baseline {b1x:.3f})")
stat(s, 8.6, 3.4, 4.1, f"{_fauc('f1h_grace_dct_h264_full', 'dfo_test'):.3f}", "AUC on DeeperForensics\n(full FF++ training)",
     color=BLUE, fill=TINT2)
stat(s, 8.6, 5.0, 4.1, f"{s3_ms:.1f} ms", "per face for the student\non a CPU")
notes(s, "AUC: 1.0 = perfect, 0.5 = guessing. Unseen = mean of DFD and Celeb-DF, three seeds.")

# ------------------------------------------------------------------ Modules and Implementation Details
s = new("Modules and Implementation Details")
table(s, 0.6, 1.75, 12.1, [
    ["Module", "Technology", "What it does (main files)"],
    ["Data and splits", "Python, pandas, OpenCV", "Leak-free splits by source video, face crops, overlap tests (data/make_splits.py)"],
    ["Self-blend engine", "face-alignment (68 landmarks)", "Makes training fakes and records the recipe as 10 clue labels (data/sbi.py)"],
    ["Teacher (GRACE)", "PyTorch, OpenCLIP, PEFT (LoRA)", "CLIP + DCT branch + gated fusion + concept head + decision (models/grace.py)"],
    ["Student", "timm EfficientNet-B0, ONNX", "4.7 M-parameter copy trained on compressed frames (distill.py)"],
    ["Evaluation", "scikit-learn, matplotlib", "3 unseen test sets × 10 degradations, bootstrap tests (scripts/eval_all.py)"],
    ["Explanations", "PyTorch", "Clue maps, exact switch-off test, Grad-CAM and rollout for baselines (explain/)"],
    ["Web app (lab)", "FastAPI, uvicorn, HTML/CSS/JS", "Upload, job queue per check type, verdict, clues, report (app/server.py)"],
    ["Web app (public)", "ONNX Runtime Web, MediaPipe", "Quick check inside the browser; file never uploaded (app/browser/)"],
], [2.4, 3.3, 6.4], size=14, row_h=0.53)
notes(s, "260 automated tests (pytest) cover splits, the fake maker, models, data, degradations and the web server.")

s = new("Modules: System Architecture")
picture(s, FIG / "arch_flow.png", 0.5, 1.7, 7.4, 5.15)
for i, (h, b) in enumerate([
        ("See the face", "CLIP ViT-L/14, frozen, tuned with 1.6 M LoRA weights."),
        ("Read compression traces", "DCT branch on the 8 × 8 blocks JPEG and H.264 use."),
        ("Score 10 clues", "Each clue has a score and a map of where it appears."),
        ("Decide from the clues", "Score = weighted sum of clues + small residual, so the clues are the reason.")]):
    card(s, 8.15, 1.75 + i * 1.27, 4.6, 1.15, h, b, size=14, num=i + 1)

s = new("Modules: Algorithms and Pseudocode")
code = ["# 1. Training fake with free clue labels",
        "region <- pick {full face, mouth, eyes, nose}",
        "copy   <- face + colour / blur / sharpen / resize",
        "fake   <- face*(1 - a*mask) + copy*(a*mask)",
        "clues  <- recipe -> 10 numbers",
        "",
        "# 2. Teacher decision",
        "c      <- concept_head(CLIP patch tokens)   # 10",
        "z      <- gated_fusion(CLIP feature, DCT)",
        "logit  <- sum_k w_k*sigmoid(c_k) + b + r(z)",
        "loss   <- BCE + clue BCE + map loss + 1e-2*r(z)^2",
        "",
        "# 3. Video verdict",
        "p      <- mean sigmoid(logit/T) over frontal faces",
        "verdict<- real | can't tell | fake (limits set on DFD)"]
box(s, 0.6, 1.75, 7.4, 5.05, RGBColor(0xF6, 0xF7, 0xF9), line=RGBColor(0xD0, 0xD3, 0xD9))
tb = text(s, 0.75, 1.82, 7.15, 4.95, code, size=14, space=1)
for p in tb.text_frame.paragraphs:
    for r in p.runs:
        r.font.name = "Consolas"
        if r.text.startswith("#"):
            r.font.color.rgb = RUST
card(s, 8.3, 1.75, 4.45, 5.05, "Why it is built this way", [
    "Nobody labels clues by hand: the fake maker writes them.",
    "The score is a sum of clues, so switching a clue off changes it by exactly that clue's share.",
    "The residual is penalised, so most of each decision goes through named clues (share about 0.8).",
    "Faces turned too far are left out of the verdict."], fill=TINT2, head_color=BLUE, size=15)

# ------------------------------------------------------------------ Project Demonstration
s = new("Project Demonstration")
picture(s, FIG / "app_result.png", 0.5, 1.7, 7.2, 5.15)
card(s, 7.95, 1.75, 4.8, 3.2, "One check, end to end", [
    "Upload a photo or short video", "Faces found in 32 frames, levelled and cropped",
    "Model scores the 10 clues per face", "Answer in words: Likely fake / Can't tell / Looks real",
    "Three clues glow on the face; report with file hash"], size=14)
box(s, 7.95, 5.1, 4.8, 1.7, TINT3)
picture(s, FIG / "qr_public.png", 8.05, 5.2, 1.5, 1.5)
text(s, 9.65, 5.18, 3.05, 1.55, [[("Live demo", {"bold": True, "color": GREEN})],
                                  "Scan to open the public page. The check runs in your browser; nothing is uploaded."],
     size=13, space=3)
notes(s, "Lab version (both checks): powershell -ExecutionPolicy Bypass -File scripts\\start_server.ps1 -Local, then "
         "http://127.0.0.1:8000. Public version: https://grace-cap-grace-deepfake-check.static.hf.space/")

s = new("Demonstration: Data Set Creation")
cnt = {r[0]: r for r in R.counts[list(R.counts)[0]][1:] if "all" in r[1]}
rows = [["Data set", "Use", "Videos"]]
for key, name, use in [("ffpp_train", "FF++ c23, reduced copy", "Training (main study)"),
                       ("dfd_test", "DFD (Google)", "Unseen test"), ("celebdf_test", "Celeb-DF v2, official list", "Unseen test")]:
    rows.append([name, use, f"{int(cnt[key][3].strip('*')):,}"])
rows += [["FF++ c23, full release (5 methods)", "Training (retrain)", "4,320"],
         ["DeeperForensics-1.0", "Unseen test", "280"]]
table(s, 0.6, 1.75, 6.6, rows, [3.0, 2.3, 1.3], size=14, row_h=0.5)
text(s, 0.6, 4.95, 6.6, 1.9, [
    "Splits follow the official FF++ split by source video; tests stop training if any video appears twice.",
    "Every video gives 32 aligned 224 × 224 face crops.",
    "40,000 self-blended fakes are made from real training faces, each with its 10 clue labels."],
     size=14, bullets=True, space=4)
picture(s, FIG / "sbi_examples.png", 7.45, 1.75, 5.3, 4.6)
text(s, 7.45, 6.4, 5.3, 0.4, ["Self-blended fakes: the recipe of each one becomes its clue labels."], size=12, color=MUTED)

# ------------------------------------------------------------------ Results and Discussion
s = new("Results: Accuracy on Unseen Videos")
models = [("Swin-B (B1)", b1x), ("CLIP + LoRA (C1)", c1x), ("+ clues + DCT (G2)", g2x), ("GRACE (F1)", f1x)]
ch = chart_bar(s, 0.5, 1.7, 7.4, 5.1, [m for m, _ in models], [("Unseen AUC", [x for _, x in models])], [ORANGE],
               title="Mean AUC on DFD and Celeb-DF (reduced FF++, 3 seeds)", vmin=0.80, vmax=0.95, fmt="0.000")
pts = ch.plots[0].series[0].points
pts[0].format.fill.solid(); pts[0].format.fill.fore_color.rgb = GREY
pts[3].format.fill.solid(); pts[3].format.fill.fore_color.rgb = RUST
card(s, 8.15, 1.75, 4.6, 5.05, "Interpretation", [
    f"Swin-B → CLIP + LoRA gave the largest step ({b1x:.3f} → {c1x:.3f}).",
    f"Clues and the DCT branch added a little more ({g2x:.3f}).",
    f"F1 keeps {f1x:.3f} with about 80% of each decision going through named clues.",
    "On FF++ test every model is near 1.0, so unseen data is the real test."], size=15)

s = new("Results: Retraining on the Full FF++ Release")
rows = [["Model (3 seeds)", "DFD", "Celeb-DF", "DFO", "Unseen mean"]]
for cfg, name in FULL:
    rows.append([name, f"{_fauc(cfg, 'dfd_test'):.3f}", f"{_fauc(cfg, 'celebdf_test'):.3f}", f"{_fauc(cfg, 'dfo_test'):.3f}",
                 f"{_fcross(cfg):.3f}"])
table(s, 0.6, 1.75, 7.6, rows, [2.9, 1.1, 1.2, 1.4, 1.0], size=14, row_h=0.56, bold_rows=(5,))
text(s, 0.6, 5.3, 7.6, 1.5, ["All five methods, 720 training videos each. DFO = DeeperForensics-1.0: 140 fakes on FF++ test "
                             "videos and the 140 originals, a third unseen test set."], size=13, color=MUTED)
card(s, 8.45, 1.75, 4.3, 5.05, "Comparative analysis", [
    f"More data helped every model, mostly on Celeb-DF (F1: {f1c:.3f} → {_fauc('f1_grace_dct_full', 'celebdf_test'):.3f}).",
    f"On clean video C1 is now level with GRACE: F1 − C1 = {_pair('F1-full - C1-full')}.",
    "GRACE + H.264 is the best on DeeperForensics.",
    "Swin-B stays far behind on every unseen set."], size=14)

s = new("Results: Robustness to Compression")
conds = [("clean", "Clean"), ("jpeg:30", "JPEG q30"), ("h264:34", "H.264 CRF 34"), ("h264:40", "H.264 CRF 40")]
chart_bar(s, 0.5, 1.7, 8.2, 5.1, [n for _, n in conds],
          [(name, [_fcross(cfg, c) for c, _ in conds]) for cfg, name in FULL if cfg != "c2_clip_sbi_full"],
          [GREY, RGBColor(0x5B, 0xC0, 0xDE), ORANGE, RUST], title="Unseen AUC as test videos are compressed (full FF++)",
          vmin=0.5, vmax=1.0, fmt="0.00", legend=True, labels=False)
card(s, 8.95, 1.75, 3.8, 5.05, "Interpretation", [
    f"JPEG q30: GRACE {_fcross('f1_grace_dct_full', 'jpeg:30'):.3f} vs CLIP + LoRA {_fcross('c1_clip_lora_full', 'jpeg:30'):.3f}.",
    f"H.264 CRF 34: GRACE + H.264 {_fcross('f1h_grace_dct_h264_full', 'h264:34'):.3f} vs "
    f"{_fcross('c1_clip_lora_full', 'h264:34'):.3f}.",
    "GRACE + H.264 is the best model at every H.264 level.",
    "Most shared video is H.264, so the app uses F1h."], size=14)

s = new("Results: Explanations, Efficiency and Limitations")
items = [("Random map", pg["random"]), ("CLIP rollout", pg["C1 rollout"]), ("Swin-B Grad-CAM", pg["B1 Grad-CAM"]),
         ("Student clue map", pg["S3 c1"]), ("GRACE clue map", pg["F1 region"])]
ch = chart_bar(s, 0.5, 1.7, 5.6, 3.6, [n for n, _ in items], [("Pointing game", [x for _, x in items])], [ORANGE],
               title="Map points inside the edited region", vmin=0, vmax=1.1, fmt="0%", horizontal=True)
pts = ch.plots[0].series[0].points
for k in range(3):
    pts[k].format.fill.solid(); pts[k].format.fill.fore_color.rgb = GREY
stat(s, 0.6, 5.4, 2.6, "4.7 M", "student parameters (teacher 307 M)", h=1.4)
stat(s, 3.4, 5.4, 2.6, f"{s3_ms:.1f} ms", "per face on a CPU (ONNX)", color=BLUE, fill=TINT2, h=1.4)
card(s, 6.4, 1.75, 6.35, 2.3, "Verdict limits for the app", [
    f"Fixed limits called {bb.loc['fixed', 'real_called_fake']:.0%} of real Celeb-DF videos fake.",
    f"Limits chosen on DFD: {bb.loc['dfd_cuts', 'real_called_fake']:.0%} false alarms; "
    f"{bb.loc['dfd_cuts', 'fake_called_fake']:.0%} of fakes still caught."], fill=TINT3, head_color=GREEN, size=14)
card(s, 6.4, 4.2, 6.35, 2.6, "Limitations", [
    "Strong H.264 (CRF 40) is still hard for every model.",
    "The student stays well below the teacher on unseen data.",
    f"Browser crops track the server's (r = {bsum['browser_page_corr']:.3f}) but cost some AUC.",
    "Face swaps only; diffusion faces and audio not tested."], fill=RGBColor(0xFB, 0xE9, 0xE4), head_color=RUST, size=14)

# ------------------------------------------------------------------ Depth of Understanding
s = new("Depth of Understanding: Ablation Study")
abl = R.table("2. Ablation")
rows = [["Step (each changes one part of its parent)", "Unseen AUC", "Change"]]
for r in abl[1:]:
    rows.append([r[0], r[2], r[3] or "–"])
table(s, 0.6, 1.75, 7.9, rows, [4.6, 1.9, 1.4], size=13, row_h=0.5)
card(s, 8.75, 1.75, 4.0, 5.05, "What the study shows", [
    "Clues help: removing them (A3) costs 0.016.",
    "DCT beats FFT as the frequency branch.",
    "Domain-adversarial training (G3, F2) never helped.",
    "The residual penalty trades 0.009 AUC for decisions explained by clues.",
    f"More data beats any change: adding DFD lifts Celeb-DF {f1c:.3f} → {x1c:.3f}."], size=14)

s = new("Depth of Understanding: Critical Analysis")
for i, (h, b, f, c) in enumerate([
        ("Why CLIP with LoRA", "A large pretrained model already separates many image types; LoRA tunes 1.6 M weights, "
                               "so it adapts without forgetting.", TINT, RUST),
        ("Why a DCT branch", "JPEG and H.264 work on 8 × 8 DCT blocks, so editing traces and compression meet there.",
         TINT, RUST),
        ("Why clues as the decision", "A post-hoc heatmap can disagree with the model. Here the clues compute the score, "
                                      "and switching one off is an exact test.", TINT2, BLUE),
        ("What we checked critically", "Our Phase-2 leak; every comparison over 3 seeds with bootstrap intervals; "
                                       "negative results kept in the report.", TINT2, BLUE),
        ("Where the explanation is weak", "Deleting the marked pixels does not lower the score faster than random; "
                                          "one clue (uneven edge) is never learned.", RGBColor(0xFB, 0xE9, 0xE4), RUST),
        ("What full FF++ changed", "With all five methods, plain CLIP + LoRA matches GRACE on clean video; GRACE keeps its "
                                   "lead under compression.", RGBColor(0xFB, 0xE9, 0xE4), RUST)]):
    card(s, 0.6 + (i % 3) * 4.1, 1.75 + (i // 3) * 2.6, 3.95, 2.45, h, b, fill=f, head_color=c, size=14)

# ------------------------------------------------------------------ Applicability
s = new("Applicability of Proposed Methodology in Other Domains", size=30)
for i, (h, b) in enumerate([
        ("1. Potential domains", "AI-generated images, voice deepfakes, document and ID fraud, medical image tampering."),
        ("2. Common problem", "Edits leave local traces; detectors must name them and work on unseen sources."),
        ("3. Components that map", "Self-made fakes with recipe labels, named-concept decision, frequency branch, student."),
        ("4. Changes needed", "A new clue list and fake maker per domain; spectrogram input for audio."),
        ("5. Data sources", "GenImage and DF40 (images), ASVspoof (voice), forged-document sets (IDs)."),
        ("6. Expected benefits", "Explanations a reviewer can check; free labels; a small model for screening."),
        ("7. Feasibility and limits", "Needs a realistic way to make fakes; unseen editing tools remain a risk."),
        ("8. Versus existing work", "Most detectors give a score with a post-hoc map; ours computes from the clues."),
        ("9. Future scope", "Audio-visual clues (lip sync) in the same decision layer.")]):
    card(s, 0.6 + (i % 3) * 4.1, 1.7 + (i // 3) * 1.72, 3.95, 1.6, h, b, size=13,
         fill=TINT if i % 2 == 0 else TINT2, head_color=RUST if i % 2 == 0 else BLUE)

# ------------------------------------------------------------------ Research Frontiers
s = new("Research Frontiers")
card(s, 0.6, 1.75, 3.95, 5.05, "Conclusion", [
    "Leak-free evaluation corrected the Phase-2 numbers.",
    f"GRACE: {f1x:.3f} unseen AUC vs {b1x:.3f} for Swin-B; level with CLIP + LoRA on full FF++.",
    "Most robust under compression; best on DeeperForensics.",
    "Every verdict explained by named clues."], size=14)
card(s, 4.7, 1.75, 3.95, 5.05, "Future work", [
    "Audio and lip-sync clues (multimodal)", "Learning from frame sequences", "Diffusion-generated faces (DF40)",
    "Strong H.264 (CRF 40)", "User study of the app"], fill=TINT2, head_color=BLUE, size=14)
card(s, 8.8, 1.75, 3.95, 5.05, "Next steps to a product", [
    "Careful check on a paid GPU host or a server API", "Close the browser-vs-server gap (frame decoding)",
    "Verdict limits fitted on a larger pool of real videos", "Browser extension for social-media videos",
    "Security review and abuse testing"], fill=TINT3, head_color=GREEN, size=14)

# ------------------------------------------------------------------ Documentation
s = new("Documentation")
table(s, 0.6, 1.75, 8.0, [
    ["Item", "Status"],
    ["Project report (guide review)", "Complete: 77 pages, all guideline chapters, final results"],
    ["IEEE-format paper", "Complete draft: 14 pages, ready for submission"],
    ["Target venues", "IEEE WIFS, IEEE ICIP, CVPR workshop on media forensics, IEEE Access; not yet submitted"],
    ["Video (2-3 minutes)", "To be played during the review"],
    ["A3 poster", "Complete (shown on the right)"],
    ["Code and models", "GitHub repository; models on Hugging Face (grace-cap/grace-deepfake-models)"],
], [2.6, 5.4], size=14, row_h=0.66)
picture(s, FIG / "poster_thumb.png", 8.85, 1.75, 3.9, 2.9)
text(s, 8.85, 4.7, 3.9, 0.4, ["A3 poster"], size=12, color=MUTED, align=PP_ALIGN.CENTER)
notes(s, "Update the status of the guide's sign-off, the video and any submission before the review.")

# ------------------------------------------------------------------ References
s = new("References")
refs = ["[1] A. Rössler et al., “FaceForensics++: Learning to detect manipulated facial images,” in Proc. ICCV, 2019.",
        "[2] Y. Li et al., “Celeb-DF: A large-scale challenging dataset for DeepFake forensics,” in Proc. CVPR, 2020.",
        "[3] L. Jiang et al., “DeeperForensics-1.0: A large-scale dataset for real-world face forgery detection,” in Proc. CVPR, 2020.",
        "[4] K. Shiohara and T. Yamasaki, “Detecting deepfakes with self-blended images,” in Proc. CVPR, 2022.",
        "[5] A. Radford et al., “Learning transferable visual models from natural language supervision,” in Proc. ICML, 2021.",
        "[6] E. J. Hu et al., “LoRA: Low-rank adaptation of large language models,” in Proc. ICLR, 2022.",
        "[7] P. W. Koh et al., “Concept bottleneck models,” in Proc. ICML, 2020.",
        "[8] U. Ojha, Y. Li, and Y. J. Lee, “Towards universal fake image detectors that generalize across generative models,” in Proc. CVPR, 2023.",
        "[9] X. Cui et al., “Forensics Adapter: Adapting CLIP for generalizable face forgery detection,” in Proc. CVPR, 2025.",
        "[10] Z. Yan et al., “DeepfakeBench: A comprehensive benchmark of deepfake detection,” in Proc. NeurIPS, 2023.",
        "[11] G. Hinton, O. Vinyals, and J. Dean, “Distilling the knowledge in a neural network,” arXiv:1503.02531, 2015.",
        "[12] K. Tsigos et al., “Towards quantitative evaluation of explainable AI methods for deepfake detection,” in Proc. MAD, 2024."]
text(s, 0.6, 1.75, 12.1, 5.05, refs, size=13, space=5)
notes(s, "The full list of references in IEEE style is in the project report.")

# ------------------------------------------------------------------ remove guidance slides, Thank You last
sldIdLst = prs.slides._sldIdLst
thank = SL[11]
for sl in SL[2:11]:
    for sid in list(sldIdLst):
        if prs.part.related_part(sid.get(qn("r:id"))) is sl.part:
            prs.part.drop_rel(sid.get(qn("r:id")))
            sldIdLst.remove(sid)
for sid in list(sldIdLst):
    if prs.part.related_part(sid.get(qn("r:id"))) is thank.part:
        sldIdLst.remove(sid); sldIdLst.append(sid)
cp = prs.core_properties
cp.author = cp.last_modified_by = "Deepak S N"
cp.title = "PW26_RJ_02 ESA Phase 3: " + TITLE
OUT.parent.mkdir(exist_ok=True)
prs.save(OUT)
print("slides:", len(prs.slides), "->", OUT)
