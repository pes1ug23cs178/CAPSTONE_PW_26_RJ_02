"""A3 landscape project poster (department template: header band, three columns of coloured section bars).

python "ESA Report/poster/build_poster.py"
Every number is read from the results files. Charts are drawn with matplotlib (SVG), the page is HTML, and Microsoft
Edge (Playwright) prints it to ESA Report/output/PW26_RJ_02_Poster_A3.pdf. Team photographs come from ESA Report/poster/photos/ (kept out of git).
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ESA = HERE.parent
REPO = ESA.parent
RES = REPO / "results"
sys.path.insert(0, str(ESA / "build"))
from ch10_11 import _fauc, _fcross, _pair  # noqa: E402
from data import R  # noqa: E402

OUT_PDF = ESA / "output" / "PW26_RJ_02_Poster_A3.pdf"
DEMO = "https://grace-cap-grace-deepfake-check.static.hf.space/"
NAVY, BLUE, GREEN, PURPLE = "#1F2A5E", "#5BC0DE", "#7AB800", "#B39DDB"


def b64(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


# ---------------------------------------------------------------- numbers
FULL = [("b1_swin_full", "Swin-B"), ("c1_clip_lora_full", "CLIP + LoRA"), ("f1_grace_dct_full", "GRACE (F1)"),
        ("f1h_grace_dct_h264_full", "GRACE + H.264 (F1h)")]
N = {}
for cfg, name in FULL:
    N[cfg] = {k: _fcross(cfg, c) for k, c in (("clean", "clean"), ("jpeg", "jpeg:30"), ("h34", "h264:34"), ("h40", "h264:40"))}
    N[cfg]["dfd"], N[cfg]["cdf"], N[cfg]["dfo"] = (_fauc(cfg, s) for s in ("dfd_test", "celebdf_test", "dfo_test"))
red_f1 = (R.seed_mean("f1_grace_dct", "dfd_test_video_auc")[0] + R.seed_mean("f1_grace_dct", "celebdf_test_video_auc")[0]) / 2
red_b1 = (R.seed_mean("b1_swin", "dfd_test_video_auc")[0] + R.seed_mean("b1_swin", "celebdf_test_video_auc")[0]) / 2
expl = {r[0]: float(r[4]) for r in R.table("5. Explanations")[1:]}  # pointing game
eff = R.eff.set_index("model")
s3_ms = eff.loc["s3_kd_full", "cpu_onnx_latency_ms_bs1"]
bands = pd.read_csv(RES / "fullff" / "app_bands_eval.csv")
bb = bands[(bands.model == "f1h_grace_dct_h264_full") & (bands.split == "celebdf_test")].set_index("rule")
real_fixed, real_dfd, fake_dfd = bb.loc["fixed", "real_called_fake"], bb.loc["dfd_cuts", "real_called_fake"], bb.loc["dfd_cuts", "fake_called_fake"]
s3fh = _fcross("s3fh_kd_f1hfull_h264")


# ---------------------------------------------------------------- charts
def chart_robust(path: Path):
    plt.rcParams.update({"font.family": "Arial", "font.size": 11})
    fig, ax = plt.subplots(figsize=(6.8, 2.0))
    conds = [("clean", "Clean"), ("jpeg", "JPEG q30"), ("h34", "H.264 CRF 34"), ("h40", "H.264 CRF 40")]
    cols = ["#9AA0A6", "#5BC0DE", "#E8741A", "#B4410E"]
    w = 0.2
    for i, ((cfg, name), c) in enumerate(zip(FULL, cols)):
        xs = [k + (i - 1.5) * w for k in range(len(conds))]
        ax.bar(xs, [N[cfg][k] for k, _ in conds], w, color=c, label=name)
    ax.set_xticks(range(len(conds)), [n for _, n in conds])
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Video AUC (DFD + Celeb-DF)")
    ax.grid(axis="y", color="#E5E5E5"); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=9, ncol=2, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


def chart_pointing(path: Path):
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    items = [("Random map", expl["random"]), ("CLIP attention rollout", expl["C1 rollout"]),
             ("Swin-B Grad-CAM", expl["B1 Grad-CAM"]), ("GRACE concept map", expl["F1 region"])]
    ax.barh([n for n, _ in items], [v for _, v in items], color=["#C9CBC4", "#C9CBC4", "#C9CBC4", "#7AB800"])
    for i, (_, v) in enumerate(items):
        ax.text(v + 0.02, i, f"{v:.0%}", va="center", fontsize=10)
    ax.set_xlim(0, 1.12); ax.set_xticks([])
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_title("Map points inside the edited region", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, format="svg")
    plt.close(fig)


# ---------------------------------------------------------------- page
def html() -> str:
    chart_robust(HERE / "chart_robust.svg")
    chart_pointing(HERE / "chart_pointing.svg")
    logo = b64(ESA / "ppt_build" / "logo.png", "image/png")
    shot = b64(ESA / "build" / "figs" / "app_result.png", "image/png")
    rob = b64(HERE / "chart_robust.svg", "image/svg+xml")
    pnt = b64(HERE / "chart_pointing.svg", "image/svg+xml")
    f1, f1h, c1, b1 = (N[c] for c in ("f1_grace_dct_full", "f1h_grace_dct_h264_full", "c1_clip_lora_full", "b1_swin_full"))
    rows = "".join(f"<tr><td>{name}</td><td>{N[c]['dfd']:.3f}</td><td>{N[c]['cdf']:.3f}</td><td>{N[c]['dfo']:.3f}</td>"
                   f"<td>{N[c]['h34']:.3f}</td></tr>" for c, name in FULL)
    team = [("Charan L", "PES1UG23CS159", "charan"), ("Deepak S N", "PES1UG23CS178", "deepak"),
            ("Samrudh N Shindhe", "PES1UG23CS508", "samrudh"), ("Samarth Gowda G M", "PES1UG23CS502", "samarth"),
            ("Dr. Jyothi R", "Guide, Associate Professor", "guide")]

    def face(key: str) -> str:
        f = HERE / "photos" / f"{key}.jpg"   # 480 x 600 crops, eyes level, same face size (not in git)
        return f'<img src="{b64(f, "image/jpeg")}" alt="">' if f.exists() else ""
    photos = "".join(f'<div class="ph"><div class="frame">{face(k)}</div><b>{n}</b><span>{s}</span></div>'
                     for n, s, k in team)
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>PW26_RJ_02 Poster</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/qrcodejs/1.0.0/qrcode.min.js"></script>
<style>
@page {{ size: 420mm 297mm; margin: 0; }}
* {{ box-sizing: border-box; }}
html, body {{ overflow: hidden; }}
body {{ margin: 0; width: 420mm; height: 296mm; font-family: Arial, Helvetica, sans-serif; color: #1A1A1A; background: #fff; }}
.head {{ display: flex; height: 41mm; margin: 7mm 9mm 0; }}
.logo {{ width: 40mm; border: 0.5mm solid #1A1A1A; display: flex; align-items: center; justify-content: center; background: #fff; }}
.logo img {{ height: 33mm; }}
.band {{ flex: 1; background: {NAVY}; color: #fff; text-align: center; display: flex; flex-direction: column; justify-content: center; padding: 0 8mm; }}
.band h1 {{ margin: 0 0 1.4mm; font-size: 7.6mm; letter-spacing: 0.15mm; line-height: 1.15; }}
.band .sub {{ font-size: 4.4mm; font-weight: bold; color: #FFC58A; margin-bottom: 1.6mm; }}
.band p {{ margin: 0; font-size: 3.9mm; font-weight: bold; letter-spacing: 0.35mm; line-height: 1.35; }}
.cols {{ display: grid; grid-template-columns: 1fr 1fr 1fr; margin: 4mm 9mm 0; height: 234mm; }}
.col {{ padding: 0 4.5mm; display: flex; flex-direction: column; gap: 2.4mm; overflow: hidden; }}
.col > * {{ flex-shrink: 0; }}
.col + .col {{ border-left: 0.9mm solid #7F7F7F; }}
.bar {{ border-radius: 9mm; color: #fff; font-weight: bold; text-align: center; font-size: 5.2mm; padding: 3.1mm 0; letter-spacing: 0.2mm; }}
.blue {{ background: {BLUE}; }} .green {{ background: {GREEN}; }} .purple {{ background: {PURPLE}; }}
ul {{ margin: 0; padding-left: 5.2mm; font-size: 3.7mm; line-height: 1.33; }}
li {{ margin-bottom: 0.9mm; }}
b.k {{ color: {NAVY}; }}
table {{ border-collapse: collapse; width: 100%; font-size: 3.45mm; }}
th, td {{ border: 0.25mm solid #C9CBC4; padding: 1mm 1.6mm; text-align: center; }}
th {{ background: #EEF0F4; }} td:first-child, th:first-child {{ text-align: left; }}
tr.ours td {{ background: #F1F8E4; font-weight: bold; }}
img.fig {{ width: 100%; display: block; }}
.cap {{ font-size: 3.1mm; color: #555; margin-top: -1.4mm; }}
.stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 2.2mm; }}
.stat {{ background: #F4F1FA; border-radius: 3mm; padding: 1.4mm 1.6mm; text-align: center; }}
.stat b {{ display: block; font-size: 5.4mm; color: #5E35B1; }} .stat span {{ font-size: 2.9mm; line-height: 1.2; display: block; }}
.archsvg {{ width: 100%; display: block; }}
.arch {{ display: flex; flex-direction: column; gap: 0.8mm; font-size: 3.2mm; line-height: 1.25; }}
.arow {{ display: flex; gap: 1.6mm; }}
.box {{ flex: 1; border: 0.35mm solid #9575CD; border-radius: 2.2mm; padding: 1.1mm 2mm; background: #FAF8FE; }}
.box b {{ display: block; font-size: 3.6mm; color: #4527A0; }}
.box.hl {{ background: #EDE7F6; border-width: 0.6mm; }}
.arrow {{ text-align: center; color: #7E57C2; font-size: 3mm; line-height: 1; }}
.steps {{ counter-reset: s; list-style: none; padding-left: 0; }}
.steps li {{ counter-increment: s; position: relative; padding-left: 8mm; }}
.steps li::before {{ content: counter(s); position: absolute; left: 0; top: 0.3mm; width: 5.6mm; height: 5.6mm; border-radius: 50%;
  background: {GREEN}; color: #fff; font-weight: bold; font-size: 3.3mm; text-align: center; line-height: 5.6mm; }}
.demo {{ display: flex; gap: 3mm; align-items: center; background: #F1F8E4; border-radius: 3mm; padding: 2mm 3mm; font-size: 3.5mm; }}
#qr {{ width: 25mm; height: 25mm; flex: none; }} #qr img, #qr canvas {{ width: 25mm !important; height: 25mm !important; }}
.authors h3 {{ margin: 0 0 1.5mm; font-size: 4.2mm; }}
.photos {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 2mm; text-align: center; font-size: 2.9mm; }}
.ph .frame {{ width: 100%; aspect-ratio: 4 / 5; margin: 0 0 1mm; border: 0.4mm solid #9AA0A6; border-radius: 2mm; overflow: hidden; background: #FAFAFA; }}
.ph .frame img {{ width: 100%; height: 100%; object-fit: cover; display: block; }}
.ph b {{ display: block; font-size: 3mm; }} .ph span {{ color: #555; }}
.foot {{ text-align: center; font-size: 3.1mm; color: #555; margin-top: 1mm; }}
</style></head><body>
<div class="head">
  <div class="logo"><img src="{logo}" alt="PES University"></div>
  <div class="band">
    <h1>GENERALIZED DEEPFAKE DETECTION FRAMEWORK WITH SCALABLE MULTIMODAL INTEGRATION</h1>
    <div class="sub">GRACE: a deepfake detector that explains its verdict &nbsp;·&nbsp; Project ID PW26_RJ_02</div>
    <p>Department of Computer Science and Engineering</p>
    <p>PES University, RR Campus, Bengaluru - 560085.</p>
  </div>
</div>
<div class="cols">
<div class="col">
  <div class="bar blue">PROBLEM STATEMENT</div>
  <ul>
    <li>Deepfake detectors trained on one dataset score close to perfect on it, then fail on videos from <b class="k">new sources</b> and on <b class="k">compressed uploads</b>.</li>
    <li>Most give only a score. Their heatmaps are computed afterwards and rarely checked, so a user cannot see <b class="k">why</b> a video was flagged.</li>
    <li>Our own Phase-2 model reported 98.98% validation accuracy, but the same videos were in its training and test data.</li>
    <li><b>Scope:</b> visual detection of face swaps and reenactments in photos and videos. Audio is future work.</li>
  </ul>
  <div class="bar blue">KEY FEATURES</div>
  <ul>
    <li><b class="k">Leak-free testing:</b> splits by source video with automated overlap tests, choices made on validation data only, 3 seeds and bootstrap confidence intervals.</li>
    <li><b class="k">Ten named clues</b> (blend, colour, blur, mouth, eyes, whole face...) compute the score; their labels come free from the recipe that makes the training fakes.</li>
    <li><b class="k">Compression-aware:</b> CLIP ViT-L/14 with LoRA plus a DCT branch that reads the same blocks JPEG and H.264 use.</li>
    <li><b class="k">Small student model:</b> 4.7 M parameters, {s3_ms:.1f} ms per face on a CPU.</li>
    <li><b class="k">Plain-language app:</b> the public page runs in the browser, so the file never leaves the device.</li>
  </ul>
  <div class="bar blue">RESULTS AND DISCUSSION</div>
  <table>
    <tr><th>Trained on full FF++ (3 seeds)</th><th>DFD</th><th>Celeb-DF</th><th>DeeperForensics</th><th>H.264 CRF 34*</th></tr>
    {rows.replace('<tr><td>GRACE + H.264', '<tr class="ours"><td>GRACE + H.264')}
  </table>
  <div class="cap">Video AUC on datasets never used in training. *Mean of DFD and Celeb-DF after H.264 re-encoding.</div>
  <ul>
    <li>Clean video: GRACE ({f1['clean']:.3f}) is level with CLIP + LoRA ({c1['clean']:.3f}); both far above Swin-B ({b1['clean']:.3f}).</li>
    <li>Compressed video: GRACE + H.264 is the best at every H.264 level and on DeeperForensics ({f1h['dfo']:.3f}).</li>
    <li>Verdict limits set on DFD: real Celeb-DF videos wrongly called fake fall from {real_fixed:.0%} to {real_dfd:.0%}; {fake_dfd:.0%} of fakes are still caught.</li>
  </ul>
</div>
<div class="col">
  <div class="bar green">OBJECTIVES</div>
  <ul>
    <li>Measure accuracy fairly: no shared videos between training and testing.</li>
    <li>Detect fakes from datasets the model never saw (DFD, Celeb-DF, DeeperForensics).</li>
    <li>Stay accurate on JPEG- and H.264-compressed video.</li>
    <li>Explain every verdict with named clues and the face region behind each.</li>
    <li>Run on an ordinary computer, in an app anyone can read.</li>
  </ul>
  <div class="bar green">PROPOSED METHODOLOGY</div>
  <ol class="steps" style="font-size:3.7mm;line-height:1.33;margin:0">
    <li><b>Data:</b> FaceForensics++ c23 (5 methods), 32 aligned 224×224 face crops per video, splits by source ID.</li>
    <li><b>Self-blended fakes:</b> a face is blended with an altered copy of itself; the recipe gives 10 clue labels.</li>
    <li><b>Teacher:</b> CLIP + LoRA and DCT branch, gated fusion, concept head; score = weighted sum of clues + small penalised residual.</li>
    <li><b>H.264 training</b> on single frames (F1h) for codec robustness.</li>
    <li><b>Distillation</b> into an EfficientNet-B0 student, exported to ONNX.</li>
    <li><b>Evaluation:</b> 3 unseen test sets × 10 degradations, paired bootstrap tests.</li>
    <li><b>App:</b> FastAPI server with a job queue (lab); browser page with ONNX Runtime Web and MediaPipe (public).</li>
  </ol>
  <div class="cap" style="margin-top:0">Tools: Python, PyTorch, timm, PEFT, OpenCV, face-alignment, ONNX Runtime, FastAPI, pytest (260 tests), Playwright.</div>
  <div class="demo"><div id="qr"></div><div><b>Try it:</b> scan the code or open<br>{DEMO.replace('https://', '')}<br>The check runs in your browser; nothing is uploaded.</div></div>
  <div class="authors">
    <h3>Authors:</h3>
    <div class="photos">{photos}</div>
  </div>
</div>
<div class="col">
  <div class="bar purple">SYSTEM ARCHITECTURE</div>
  <svg class="archsvg" viewBox="0 0 600 452" xmlns="http://www.w3.org/2000/svg" font-family="Arial, Helvetica, sans-serif">
    <defs>
      <marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#5E35B1"/></marker>
      <marker id="ag" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#8A8F98"/></marker>
    </defs>
    <style>
      .bx {{ fill:#FAF8FE; stroke:#9575CD; stroke-width:1.6; }}
      .hl {{ fill:#EDE7F6; stroke:#5E35B1; stroke-width:2.6; }}
      .st {{ fill:#F3F4F6; stroke:#8A8F98; stroke-width:1.6; stroke-dasharray:6 4; }}
      .t {{ font-size:16px; font-weight:bold; fill:#311B92; }}
      .d {{ font-size:13px; fill:#333; }}
      .l {{ font-size:12.5px; fill:#5E35B1; font-style:italic; }}
      .a {{ stroke:#5E35B1; stroke-width:2; fill:none; marker-end:url(#ar); }}
      .ad {{ stroke:#8A8F98; stroke-width:2; fill:none; stroke-dasharray:6 4; marker-end:url(#ag); }}
      .n {{ font-size:13px; font-weight:bold; fill:#fff; }}
    </style>
    <!-- 1 input -->
    <rect class="bx" x="4" y="2" width="592" height="52" rx="10"/>
    <circle cx="26" cy="28" r="12" fill="#7E57C2"/><text class="n" x="26" y="33" text-anchor="middle">1</text>
    <text class="t" x="46" y="24">Input face</text>
    <text class="d" x="46" y="43">photo or video → 32 frames → face found, eyes levelled, cropped to 224 × 224</text>
    <path class="a" d="M150,54 L150,82"/><path class="a" d="M450,54 L450,82"/>
    <!-- 2 encoders -->
    <rect class="bx" x="4" y="84" width="288" height="62" rx="10"/>
    <circle cx="26" cy="106" r="12" fill="#7E57C2"/><text class="n" x="26" y="111" text-anchor="middle">2</text>
    <text class="t" x="46" y="108">CLIP ViT-L/14 + LoRA</text>
    <text class="d" x="46" y="128">frozen backbone, 1.6 M trained weights</text>
    <rect class="bx" x="308" y="84" width="288" height="62" rx="10"/>
    <circle cx="330" cy="106" r="12" fill="#7E57C2"/><text class="n" x="330" y="111" text-anchor="middle">3</text>
    <text class="t" x="350" y="108">DCT frequency branch</text>
    <text class="d" x="350" y="128">8 × 8 blocks, as in JPEG and H.264</text>
    <!-- arrows to row 3 -->
    <path class="a" d="M110,146 L110,184"/><text class="l" x="118" y="171">patch tokens</text>
    <path class="a" d="M240,146 C240,166 380,160 380,184"/><text class="l" x="388" y="176">image feature</text>
    <path class="a" d="M520,146 L520,184"/><text class="l" x="528" y="171">frequency</text>
    <!-- 3 concept head / fusion -->
    <rect class="hl" x="4" y="186" width="288" height="62" rx="10"/>
    <circle cx="26" cy="208" r="12" fill="#5E35B1"/><text class="n" x="26" y="213" text-anchor="middle">4</text>
    <text class="t" x="46" y="210">Concept head: 10 clues</text>
    <text class="d" x="46" y="230">a score and a face map for each clue</text>
    <rect class="bx" x="308" y="186" width="288" height="62" rx="10"/>
    <circle cx="330" cy="208" r="12" fill="#7E57C2"/><text class="n" x="330" y="213" text-anchor="middle">5</text>
    <text class="t" x="350" y="210">Gated fusion</text>
    <text class="d" x="350" y="230">mixes the two feature streams</text>
    <!-- arrows to decision -->
    <path class="a" d="M148,248 L148,284"/><text class="l" x="156" y="272">10 clue scores</text>
    <path class="a" d="M452,248 L452,284"/><text class="l" x="460" y="272">small residual</text>
    <!-- 6 decision -->
    <rect class="hl" x="4" y="286" width="592" height="56" rx="10"/>
    <circle cx="26" cy="314" r="12" fill="#5E35B1"/><text class="n" x="26" y="319" text-anchor="middle">6</text>
    <text class="t" x="46" y="308">Decision: fake score = Σ (weight × clue) + small residual</text>
    <text class="d" x="46" y="330">switching a clue off changes the score by exactly its share</text>
    <!-- outputs -->
    <path class="a" d="M148,342 L148,380"/>
    <path class="ad" d="M452,342 L452,380"/><text class="l" x="460" y="366" fill="#8A8F98">distillation</text>
    <rect class="hl" x="4" y="382" width="288" height="66" rx="10"/>
    <circle cx="26" cy="404" r="12" fill="#5E35B1"/><text class="n" x="26" y="409" text-anchor="middle">7</text>
    <text class="t" x="46" y="406">Verdict + explanation</text>
    <text class="d" x="46" y="425">mean over front-facing faces;</text>
    <text class="d" x="46" y="441">top clues glowing on the face</text>
    <rect class="st" x="308" y="382" width="288" height="66" rx="10"/>
    <text class="t" x="324" y="406" fill="#3A3F47">Student (EfficientNet-B0)</text>
    <text class="d" x="324" y="425">copies score, clues and maps;</text>
    <text class="d" x="324" y="441">runs on a CPU or in a browser</text>
  </svg>
  <div class="cap">Purple boxes: the verdict is computed from the 10 clues, so the clues are the explanation.</div>
  <img class="fig" src="{rob}" alt="Robustness chart" style="margin-top:1mm">
  <div class="cap">Accuracy on unseen datasets as test videos are compressed harder.</div>
  <div class="bar purple">CONCLUSION AND FUTURE WORK</div>
  <div class="stats">
    <div class="stat"><b>{red_f1:.3f}</b><span>unseen-data AUC of GRACE vs {red_b1:.3f} for Swin-B (reduced FF++)</span></div>
    <div class="stat"><b>{expl['F1 region']:.0%}</b><span>of GRACE maps point inside the edited region (Grad-CAM: {expl['B1 Grad-CAM']:.0%})</span></div>
    <div class="stat"><b>{s3_ms:.1f} ms</b><span>per face for the 4.7 M-parameter student on a CPU</span></div>
  </div>
  <ul>
    <li>GRACE matches the strongest baseline on clean video, is the most robust under compression and explains each verdict; more varied data helped more than any model change.</li>
    <li><b>Future work:</b> audio and lip-sync clues (multimodal), frame sequences, diffusion-made faces, a user study.</li>
    <li><b>Applications:</b> newsroom verification, digital forensics, content moderation.</li>
  </ul>
</div>
</div>
<script>new QRCode(document.getElementById("qr"), {{ text: "{DEMO}", width: 300, height: 300, correctLevel: QRCode.CorrectLevel.M }});</script>
</body></html>"""


def main():
    page = HERE / "poster.html"
    page.write_text(html(), encoding="utf-8")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        pg = b.new_page()
        pg.emulate_media(media="print")
        pg.set_viewport_size({"width": 1588, "height": 1123})
        pg.goto(page.as_uri(), wait_until="networkidle")
        pg.wait_for_timeout(800)
        over = pg.evaluate("[...document.querySelectorAll('.col')].map(c => c.scrollHeight - c.clientHeight)")
        pg.pdf(path=str(OUT_PDF), width="420mm", height="297mm", print_background=True, prefer_css_page_size=True)
        pg.screenshot(path=str(HERE / "poster_preview.png"), full_page=False)
        b.close()
    from pypdf import PdfReader
    pages = len(PdfReader(str(OUT_PDF)).pages)
    print("written", OUT_PDF, "| pages:", pages, "| column overflow (px, should be <= 0):", over)
    if pages != 1 or max(over) > 0:
        sys.exit("poster does not fit on one page")


if __name__ == "__main__":
    main()
