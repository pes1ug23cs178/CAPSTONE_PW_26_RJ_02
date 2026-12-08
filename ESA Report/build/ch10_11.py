"""Chapter 10 (Experimentation Results and Discussion) and Chapter 11 (Conclusion and Future Work)."""
from pathlib import Path

import pandas as pd

from data import R, REPO, RES, cdf_note

FIG = Path(__file__).resolve().parent / "figs"


def _clean(rows):
    return [[c.replace("nan", "–") if c.strip() == "nan" else c for c in r] for r in rows]


def _x1_robustness():
    extra = RES / "robustness_extra.csv"  # official Celeb-DF list (written by eval_extras_official)
    x1 = pd.read_csv(extra) if extra.exists() else pd.read_csv(RES / "robustness_x1.csv")
    x1 = x1[x1["model"].str.startswith("x1_ffpp_dfd")]
    rob = pd.read_csv(RES / "robustness.csv")
    f1 = rob[rob["model"].str.startswith("f1_grace_dct")]
    rows = []
    for d, name in [("clean", "Clean"), ("jpeg:30", "JPEG quality 30"), ("down:0.25", "Downscale 0.25"),
                    ("h264:28", "H.264 CRF 28"), ("h264:34", "H.264 CRF 34"), ("h264:40", "H.264 CRF 40")]:
        a = x1[(x1.split == "celebdf_test") & (x1.degrade == d)].video_auc.mean()
        b = f1[(f1.split == "celebdf_test") & (f1.degrade == d)].video_auc.mean()
        rows.append([name, f"{b:.3f}", f"{a:.3f}", f"{a - b:+.3f}"])
    return rows


def _extra_rows():
    spec = [("f1_grace_dct", "F1 teacher (FF++)", False), ("x1_ffpp_dfd", "X1 teacher (FF++ + DFD)", True),
            ("d2_unsup_adapt", "D2 = F1 + unlabelled Celeb-DF adaptation", False),
            ("s0_student", "S0 student, no teacher (FF++ data)", False), ("s3_kd_full", "S3 student, F1 teacher", False),
            ("s3x_kd_from_x1", "S3x student, X1 teacher (FF++ data)", False),
            ("s0x_student_dfd", "S0x student, no teacher, FF++ + DFD data", True),
            ("s3xx_kd_x1_dfd", "S3xx student, X1 teacher, FF++ + DFD data", True)]
    rows = []
    for cfg, name, dfd_in_train in spec:
        n = R.nseeds(cfg)
        if not n:
            continue
        rows.append([name, R.fmt(cfg, "ffpp_test_video_auc"),
                     "in training" if dfd_in_train else R.fmt(cfg, "dfd_test_video_auc"),
                     R.fmt(cfg, "celebdf_test_video_auc"), str(n)])
    return rows


def _concept_auc_rows():
    tab = R.table("5. Explanations (2)")
    d = {}
    for m, metric, v in tab[1:]:
        if metric.startswith("concept_auc_"):
            d.setdefault(m, {})[metric.split("_")[-1]] = v
    names = ["Blend strength", "Colour mismatch", "Blur in a region", "Over-sharpened region", "Resampling traces",
             "Mouth region edited", "Eye region edited", "Whole face swapped", "Misaligned geometry", "Irregular boundary"]
    return [[f"c{k}", names[k - 1]] + [d.get(m, {}).get(f"c{k}", "–") for m in ("F1", "S0", "S3")] for k in range(1, 11)]


def _metric(model, metric):
    for m, met, v in R.table("5. Explanations (2)")[1:]:
        if m == model and met == metric:
            return float(v)
    return float("nan")


FULL = [("b1_swin_full", "B1-full", "b1_swin"), ("c1_clip_lora_full", "C1-full", "c1_clip_lora"),
        ("c2_clip_sbi_full", "C2-full", "c2_clip_sbi"), ("f1_grace_dct_full", "F1-full", "f1_grace_dct"),
        ("f1h_grace_dct_h264_full", "F1h-full", "f1h_grace_dct_h264"),
        ("s3f_kd_f1full", "S3f (student of F1-full)", "s3_kd_full"),
        ("s3fh_kd_f1hfull_h264", "S3fh (student of F1h-full)", "s3hh_kd_f1h_h264")]


def _rob_full():
    a = pd.concat([pd.read_csv(RES / "fullff" / f) for f in
                   ("robustness_full.csv", "robustness_full_student.csv", "robustness_full_student_h264.csv")])
    return a.drop_duplicates(["run", "split", "degrade"])


def _fauc(model, split, degrade="clean"):
    """Seed-mean video AUC of a full-FF++ model (or a reduced student evaluated in robustness_full_student*)."""
    a = _rob_full()
    x = a[(a.model == model) & (a.split == split) & (a.degrade == degrade)].video_auc
    return float(x.mean()) if len(x) else float("nan")


def _fcross(model, degrade="clean"):
    return (_fauc(model, "dfd_test", degrade) + _fauc(model, "celebdf_test", degrade)) / 2


def _fullff_test(model):
    import json
    vals = [json.loads(f.read_text())["video_auc"] for f in REPO.glob(f"runs/{model}_s[0-9]*_*/metrics_fullff_test.json")]
    return sum(vals) / len(vals) if vals else float("nan")


def _reduced_cross(cfg):
    a, b = R.seed_mean(cfg, "dfd_test_video_auc")[0], R.seed_mean(cfg, "celebdf_test_video_auc")[0]
    return (a + b) / 2


def _pair(comp, split="cross", cond="clean"):
    t = pd.read_csv(RES / "fullff" / "paper_stats_fullff_pairs.csv")
    r = t[(t.comparison == comp) & (t.split == split) & (t.condition == cond)].iloc[0]
    return f"{r['diff']:+.3f} (95% CI {r.ci_low:+.3f} to {r.ci_high:+.3f})"


def _full_rows():
    rows = []
    for cfg, name, parent in FULL:
        rows.append([name, f"{_fullff_test(cfg):.3f}", f"{_fauc(cfg, 'dfd_test'):.3f}", f"{_fauc(cfg, 'celebdf_test'):.3f}",
                     f"{_fauc(cfg, 'dfo_test'):.3f}", f"{_fcross(cfg):.3f}", f"{_reduced_cross(parent):.3f}"])
    return rows


def _full_rob_rows():
    conds = ["clean", "jpeg:30", "down:0.25", "h264:28", "h264:34", "h264:40"]
    return [[name] + [f"{_fcross(cfg, c):.3f}" for c in conds] for cfg, name, _ in FULL]


def _app_rows():
    c = pd.read_csv(RES / "fullff" / "app_crop_summary.csv")
    rows = []
    for m in ("F1h-full", "F1-full", "S3fh", "F1 (v1)", "S3 (v1)"):
        o, n = c[(c.model == m) & (c.crop == "old")].iloc[0], c[(c.model == m) & (c.crop == "new")].iloc[0]
        rows.append([m, f"{o.auc:.3f}", f"{n.auc:.3f}", f"{o.real_flagged:.0%}", f"{n.real_flagged:.0%}",
                     f"{n.fake_flagged:.0%}"])
    return rows


def _band_rows():
    e = pd.read_csv(RES / "fullff" / "app_bands_eval.csv")
    e = e[e.model == "f1h_grace_dct_h264_full"]
    names = {"fullff_test": "FF++ test", "dfd_test": "DFD (chose the cuts)", "celebdf_test": "Celeb-DF", "dfo_test": "DFO"}
    rows = []
    for split in ("fullff_test", "dfd_test", "celebdf_test", "dfo_test"):
        f, d = e[(e.split == split) & (e.rule == "fixed")].iloc[0], e[(e.split == split) & (e.rule == "dfd_cuts")].iloc[0]
        rows.append([names[split], f"{f.real_called_fake:.0%}", f"{d.real_called_fake:.0%}", f"{f.fake_called_fake:.0%}",
                     f"{d.fake_called_fake:.0%}"])
    return rows


def ch10():
    v = R.val
    b1x, c1x, c2x, g1x, g2x, gfx = (v(m, "Cross-dataset") for m in ("B1", "C1", "C2", "G1", "G2", "G2-fft"))
    g3x, a3x, f1x, f2x = (v(m, "Cross-dataset") for m in ("G3", "A3", "F1", "F2"))
    s0x, s2x, s3x = (v(m, "Cross-dataset") for m in ("S0", "S2", "S3"))
    rob = lambda m, c: v(m, c, "3. Robust")  # noqa: E731
    expl = {r[0]: r[1:] for r in R.table("5. Explanations")[1:]}
    pg = {k: float(e[3]) for k, e in expl.items()}
    eff = R.eff.set_index("model")
    x1c, f1c = R.seed_mean("x1_ffpp_dfd", "celebdf_test_video_auc")[0], R.seed_mean("f1_grace_dct", "celebdf_test_video_auc")[0]
    d2c = R.seed_mean("d2_unsup_adapt", "celebdf_test_video_auc")[0]
    s0c, s3c = R.seed_mean("s0_student", "celebdf_test_video_auc")[0], R.seed_mean("s3_kd_full", "celebdf_test_video_auc")[0]
    s3xc = R.seed_mean("s3x_kd_from_x1", "celebdf_test_video_auc")[0]
    s0xc = R.seed_mean("s0x_student_dfd", "celebdf_test_video_auc")[0]
    main = _clean(R.table("1. Main"))
    frame = _clean(R.table("Frame AUC"))
    abl = R.table("2. Ablation")
    robt = _clean(R.table("3. Robust"))
    stud = _clean(R.table("4. Students"))
    leak = R.table("6. Leakage")
    app = R.app[list(R.app)[0]]
    return [
        ("chapter", "Experimentation Results and Discussion"),
        ("h2", "Experimental Setup"),
        ("p", "All models were trained on FF++ (c23) under the protocol of Section 8.2 and evaluated on the FF++ test "
              "split (in-domain) and on DFD and Celeb-DF v2 (cross-dataset). The headline metric is video-level AUC; "
              "'cross-dataset' is the mean of the DFD and Celeb-DF AUCs. Where a model was trained with three seeds, "
              "tables show the mean ± standard deviation over seeds. " + cdf_note()),
        ("h2", "Main Results"),
        ("p", "Table {tab:main} gives the video AUC of every model. All models are close to perfect in-domain (FF++ "
              "test), so we mostly look at the cross-dataset columns. Per-frame AUCs, kept in results/tables.md, are lower "
              "across the board; one frame is a noisy witness compared with an average over 32."),
        ("tab", "main", "Video AUC of all models (mean ± std over seeds where available).", main[0], main[1:],
         [6.8, 2.5, 2.5, 2.6, 2.6]),
        ("p", f"The biggest jump came from the backbone. Swapping the fully fine-tuned Swin-B (B1, cross-dataset "
              f"{b1x:.3f}) for frozen CLIP with LoRA (C1) took us to {c1x:.3f}. The concept head added a little more "
              f"(G1, {g1x:.3f}) and so did the DCT branch with the gate (G2, {g2x:.3f}); on this one number G2 is our "
              f"best model. F1 scores {f1x:.3f}. It gives some of that back because its residual is held down hard, so "
              f"that the concepts carry about 80% of the score (Section 10.3), and it is still far above B1. F2 is the "
              f"clear failure at {f2x:.3f}. Its patch-level domain loss wiped out the patch detail the concepts read, "
              f"and the concept share dropped to zero."),
        ("fig", "roc", RES / "fig_roc_celebdf_test.png", "Video-level ROC curves on Celeb-DF v2 (seed 42 runs).", 10.5),
        ("h2", "Ablation: Effect of Each Component"),
        ("p", "Table {tab:ablation} isolates each design step; every row changes one component of the row above (G2-fft "
              "is compared with G1, A3 with G3, F1 with G2 and F2 with F1)."),
        ("tab", "ablation", "Ablation of the teacher (cross-dataset video AUC).", abl[0], abl[1:], [7.6, 2.8, 3.0, 3.6]),
        ("bul", [
            f"**Self-blended images** (C1 → C2) lowered the cross-dataset AUC slightly ({c1x:.3f} → {c2x:.3f}). DFD "
            f"went up and Celeb-DF went down. With this backbone, self-blends add nothing by themselves; we keep them "
            f"because without them there are no concept labels.",
            f"**The concept bottleneck** (C2 → G1) raised it ({c2x:.3f} → {g1x:.3f}). So the concepts did not cost "
            f"us accuracy here. If anything, telling the model what to look for seems to have helped.",
            f"**The DCT branch** (G1 → G2) helped ({g1x:.3f} → {g2x:.3f}), while the global **FFT branch** hurt "
            f"({g1x:.3f} → {gfx:.3f}). Using the same 8 × 8 DCT as the codec is what made the difference (H3).",
            f"**DANN on z** (G2/G2-fft → G3) did not help ({g3x:.3f}), and removing the concepts from G3 (A3, "
            f"{a3x:.3f}) lowered the AUC, again showing that the bottleneck is not a cost.",
            f"**Residual penalty 10⁻²** (G2 → F1): G1 and G2 explained only about a quarter of their decisions through "
            f"concepts (concept share 0.25–0.29), because the residual path carried most of the evidence. Increasing "
            f"the penalty raised the share to about 0.8 for a cross-dataset AUC of {f1x:.3f}.",
        ]),
        ("h2", "Robustness to Compression and Resizing"),
        ("p", "Table {tab:robust} and Figure {fig:robfig} show cross-dataset AUC under degradations."),
        ("tab", "robust", "Cross-dataset video AUC under degradations.", robt[0], robt[1:], [6.6, 2.6, 2.6, 2.6, 2.6]),
        ("fig", "robfig", RES / "fig_robustness_celebdf_test.png", "Celeb-DF video AUC against JPEG quality, downscaling factor and H.264 CRF.", 16.5),
        ("p", f"JPEG is where F1 pulls away. At quality 30 it still has {rob('F1', 'jpeg:30'):.3f}, while B1 falls to "
              f"{rob('B1', 'jpeg:30'):.3f} and C1, which has no DCT branch, to {rob('C1', 'jpeg:30'):.3f}. Shrinking "
              f"the frame to a quarter gives the same ordering. H.264 at CRF 40 is another story: F1 gets "
              f"{rob('F1', 'h264:40'):.3f} and B1 {rob('B1', 'h264:40'):.3f}. At that setting the codec throws away "
              f"most of the fine detail and paints its own block edges over the face, and none of our models copes "
              f"well. We count this as the weakest point of the work."),
        ("h2", "Final Model Selection and Seed Variability"),
        ("p", f"We picked F1 over F2 with the rule of Section 8.8, using validation data only (0.961 against 0.817). "
              f"Over three seeds, F1 reached {R.auc('F1', 'FF++ test')} on FF++, {R.auc('F1', 'DFD')} on DFD and "
              f"{R.auc('F1', 'Celeb-DF')} on Celeb-DF. B1, also with three seeds, reached {R.auc('B1', 'DFD')} and "
              f"{R.auc('B1', 'Celeb-DF')}. On DFD the gap is large. On Celeb-DF it is about one standard deviation, and "
              f"with a single seed we could easily have drawn the wrong conclusion either way."),
        ("h2", "Students and Efficiency"),
        ("tab", "students", "Efficiency and cross-dataset accuracy of the teacher, the baseline and the students.", stud[0],
         stud[1:], [3.4, 1.4, 1.4, 1.6, 1.6, 2.0, 2.0, 1.8, 1.8]),
        ("p", f"The student has 65 times fewer parameters and 200 times fewer operations than the teacher. It processes "
              f"{eff.loc['s3_kd_full', 'gpu_fps_bs64']:.0f} faces per second on the GPU and takes "
              f"{eff.loc['s3_kd_full', 'cpu_onnx_latency_ms_bs1']:.1f} ms per face on the CPU, which meets requirement NFR-1."),
        ("p", f"The hypothesis that distillation improves accuracy (H4) was **not confirmed** for clean inputs. With "
              f"three seeds each, the student trained without a teacher (S0, {s0x:.3f}) is slightly ahead of the "
              f"logit-distilled (S2, {s2x:.3f}) and fully distilled (S3, {s3x:.3f}) students, within seed variation. An "
              f"earlier single-seed comparison had suggested the opposite and was corrected. Under JPEG quality 30 the "
              f"distilled students are slightly better than S0 ({rob('S3', 'jpeg:30'):.3f} and "
              f"{rob('S2', 'jpeg:30'):.3f} against {rob('S0', 'jpeg:30'):.3f}). Distillation also reduced the variation "
              f"between seeds. What distillation clearly transfers is the explanation. S3's concept scores correlate "
              f"more strongly with the teacher's than S0's (Spearman 0.77 against 0.68), its concepts carry about half "
              f"of its decision, and its maps point at the manipulated region more often than the teacher's own c1 map "
              f"(Section 10.7)."),
        ("h2", "Explanation Quality"),
        ("tab", "explain", "Explanation metrics on 2,000 held-out self-blended faces (pointing game and mask IoU: higher is better; deletion: lower is better).",
         ["Method", "Deletion AUC", "Insertion AUC", "Mask IoU", "Pointing game"],
         [[k] + ["–" if x == "nan" else x for x in e] for k, e in expl.items()], [4.4, 3.0, 3.0, 3.0, 3.6]),
        ("p", f"The concept maps of the GRACE teacher localise the manipulated region far better than post-hoc methods. "
              f"Its region-concept map points inside the region {pg['F1 region']:.0%} of the time, and its blend-strength "
              f"map {pg['F1 c1']:.0%}. Grad-CAM on Swin-B scores {pg['B1 Grad-CAM']:.0%}, attention rollout on CLIP "
              f"{pg['C1 rollout']:.0%}, and a random map {pg['random']:.0%}. The student's c1 map ({pg['S3 c1']:.0%}) "
              f"also beats the post-hoc methods. Switching off the top concept lowers the teacher's fake probability by "
              f"{_metric('F1', 'intervention_drop_top'):.3f} on average, against "
              f"{_metric('F1', 'intervention_drop_random'):.3f} for a random concept, so the named concepts do drive "
              f"the decision. The deletion test is a weakness: removing the marked pixels does not lower the score "
              f"more than removing random pixels. This suggests that the teacher also uses evidence spread over the "
              f"whole face, and it is reported as a limitation."),
        ("tab", "conceptauc", "Concept AUC against the recipe labels on held-out self-blended faces.",
         ["ID", "Concept", "F1 (teacher)", "S0", "S3"], _concept_auc_rows(), [1.4, 5.6, 3.4, 3.2, 3.4]),
        ("p", "Region concepts (mouth, eyes, whole face) and blend strength are recognised almost perfectly (AUC above "
              "0.95). Colour, blur, sharpening, resampling and geometry are recognised well (0.76–0.88). The irregular-"
              "boundary concept stays at chance level (about 0.51) for every model, so the elastic warp of the mask "
              "leaves no learnable trace at this resolution. This concept should be removed or redesigned."),
        ("fig", "explfig", FIG / "fig_explanations_top.png", "Explanation examples. Columns: input, final-teacher top-concept map, concept scores, Swin-B Grad-CAM, CLIP attention rollout, student map on a JPEG-30 input.", 16.5),
        ("h2", "Feature-Space Visualisation"),
        ("p", "Figure {fig:tsne} shows t-SNE [@tsne] projections of the features of test faces from the three datasets "
              "for four models. In the Swin-B baseline the datasets occupy largely separate regions: its features "
              "encode which dataset a face comes from, a shortcut that does not transfer. In the CLIP-based models (G2 "
              "and F1) faces from the three datasets are much more intermixed, consistent with their better "
              "cross-dataset accuracy. The features of G3, trained with domain-adversarial alignment, break up into "
              "many thin strands, a visible side effect of the adversarial loss that matches its lack of benefit in "
              "Table {tab:ablation}."),
        ("fig", "tsne", RES / "fig_tsne.png", "t-SNE of test-face features for B1, G2, G3 and F1 (colour: dataset; dot: real, cross: fake).", 16.5),
        ("h2", "Extra Experiments: Data, Adaptation or Teacher?"),
        ("p", "With GPU time left after the planned experiments, three further questions were tested (Table {tab:extra}). "
              "Could unlabelled target-domain data help (D2)? Could a second labelled source help (X1)? And does a "
              "better teacher or more data help the student (S3x, S0x, S3xx)?"),
        ("tab", "extra", "Extra experiments (video AUC; mean ± std over seeds).",
         ["Model", "FF++ test", "DFD", "Celeb-DF", "Seeds"], _extra_rows(), [7.0, 2.6, 2.6, 2.8, 2.0]),
        ("bul", [
            f"**More kinds of labelled data beat every model change.** Same F1 recipe, but trained on FF++ plus DFD "
            f"(X1): Celeb-DF went from {f1c:.3f} to {x1c:.3f}. Nothing else we tried moved it that far, and Table "
            f"{{tab:x1rob}} shows the gain survives every degradation.",
            f"**Unsupervised adaptation to the target did not help.** D2 adapted to unlabelled Celeb-DF videos that "
            f"were not in the test set and reached {d2c:.3f} on Celeb-DF, below F1.",
            f"**The student needs the data, not just the teacher.** Learning from X1 while seeing only FF++ faces "
            f"(S3x, {s3xc:.3f}) gave nothing over learning from F1 (S3, {s3c:.3f}). Showing the student the DFD "
            f"faces themselves did help: S0x reached {s0xc:.3f} against {s0c:.3f} for S0.",
        ]),
        ("tab", "x1rob", "Celeb-DF video AUC of F1 and X1 under degradations (three seeds each).",
         ["Condition", "F1 (FF++)", "X1 (FF++ + DFD)", "Difference"], _x1_robustness(), [5.0, 4.0, 4.0, 4.0]),
        ("h2", "Effect of the Leakage Fix"),
        ("p", "Table {tab:leak} re-evaluates a Phase-2 checkpoint on the new splits. That checkpoint had been trained "
              "on a random video split of all FF++ folders, including the DFD videos, so its FF++ and DFD columns are "
              "still contaminated; only its Celeb-DF column is a fair comparison. The leaky validation figures of Phase "
              "2 (97–99%) cannot be compared with any leak-free number, and the Phase-2 claim of 98.98% accuracy should "
              "be read in this light."),
        ("tab", "leak", "A Phase-2 checkpoint: its reported (leaky) validation accuracy and its scores on the leak-free splits.",
         leak[0], leak[1:], [2.0, 3.0, 3.0, 2.8, 2.6, 3.6]),
        ("h2", "Training on the Full FF++ Release"),
        ("p", "Late in the project we got hold of the complete FF++ c23 release. It has 720 training videos for real "
              "faces and for each of five forgery methods, two of which, NeuralTextures [@neuraltextures] and "
              "FaceShifter [@faceshifter], were missing from our earlier copy. After X1 (Section 10.9) we already "
              "suspected data mattered most, so we retrained B1, C1, C2, F1 and F1h on it, three seeds each, with "
              "the code and settings left exactly as they were. Each batch keeps the earlier "
              "proportions of real faces, self-blends and forgeries, and the forgery part is shared equally among the "
              "five methods. A third unseen test set was added at the same time: DeeperForensics-1.0 (DFO) [@dfo]. "
              "Its fakes place new faces on FF++ videos, so only the 140 fakes made on FF++ test videos are used, "
              "with those 140 original videos as the real class. The two students were also distilled again from the "
              "new teachers on the new data (S3f from F1-full, S3fh from F1h-full with H.264 inputs)."),
        ("tab", "fullff", "Models trained on the full FF++ release: video AUC, mean of three seeds. The last column is the "
                          "cross-dataset AUC of the same recipe trained on the earlier, reduced FF++ copy.",
         ["Model", "FF++ test (5 methods)", "DFD", "Celeb-DF", "DFO", "Cross-dataset", "Reduced FF++"],
         _full_rows(), [4.4, 2.2, 1.8, 1.9, 1.8, 2.4, 2.5]),
        ("bul", [
            f"**More data helped every model, mostly on Celeb-DF.** F1 moved from "
            f"{R.seed_mean('f1_grace_dct', 'celebdf_test_video_auc')[0]:.3f} to {_fauc('f1_grace_dct_full', 'celebdf_test'):.3f} "
            f"on Celeb-DF and C1 from {R.seed_mean('c1_clip_lora', 'celebdf_test_video_auc')[0]:.3f} to "
            f"{_fauc('c1_clip_lora_full', 'celebdf_test'):.3f}. On DFD the picture differs: C1 gained while F1 lost a "
            f"little ({_pair('F1-full - F1', 'dfd')}).",
            f"**On clean video the order of the two best models changed.** C1-full now has the highest cross-dataset "
            f"AUC ({_fcross('c1_clip_lora_full'):.3f}). F1-full minus C1-full is {_pair('F1-full - C1-full')}, an interval "
            f"that includes zero; F1h-full minus C1-full is {_pair('F1h-full - C1-full')}. Both gaps come from DFD.",
            f"**DeeperForensics is easy for every CLIP-based model** (all at 0.983 or above). F1h-full is the best at "
            f"{_fauc('f1h_grace_dct_h264_full', 'dfo_test'):.3f}, ahead of C1-full by {_pair('F1h-full - C1-full', 'dfo')}. "
            f"The Swin-B baseline stays far behind ({_fauc('b1_swin_full', 'dfo_test'):.3f}).",
        ]),
        ("tab", "fullrob", "Cross-dataset video AUC (DFD and Celeb-DF) of the full-FF++ models under degradations, mean of "
                           "three seeds.",
         ["Model", "Clean", "JPEG 30", "Down 0.25", "H.264 28", "H.264 34", "H.264 40"], _full_rob_rows(),
         [4.6, 2.0, 2.0, 2.1, 2.1, 2.1, 2.1]),
        ("p", f"The robustness result of the reduced study carries over (Table {{tab:fullrob}}). Under JPEG quality 30, "
              f"F1-full keeps {_fcross('f1_grace_dct_full', 'jpeg:30'):.3f} against "
              f"{_fcross('c1_clip_lora_full', 'jpeg:30'):.3f} for C1-full, a gain of {_pair('F1-full - C1-full', 'cross', 'jpeg30')}. "
              f"Under H.264 the model trained with H.264 frames is the best at every level: F1h-full reaches "
              f"{_fcross('f1h_grace_dct_h264_full', 'h264:28'):.3f}, {_fcross('f1h_grace_dct_h264_full', 'h264:34'):.3f} and "
              f"{_fcross('f1h_grace_dct_h264_full', 'h264:40'):.3f} at CRF 28, 34 and 40, against "
              f"{_fcross('c1_clip_lora_full', 'h264:28'):.3f}, {_fcross('c1_clip_lora_full', 'h264:34'):.3f} and "
              f"{_fcross('c1_clip_lora_full', 'h264:40'):.3f} for C1-full. Its own H.264 training adds "
              f"{_pair('F1h-full - F1-full', 'cross', 'h26434')} over F1-full at CRF 34. Most videos shared online are "
              f"H.264 files, so F1h-full was chosen for the application even though it gives up about 0.01 on clean "
              f"video."),
        ("p", f"The retrained students are better on clean video. S3fh beats S3 by {_pair('S3fh - S3')} cross-dataset "
              f"AUC and by {_pair('S3fh - S3', 'dfo')} on DFO. The gap to the teacher is still wide "
              f"({_fcross('s3fh_kd_f1hfull_h264'):.3f} against {_fcross('f1h_grace_dct_h264_full'):.3f}). S3f, "
              f"oddly, handles H.264 and downscaling worse than the old S3, so the app ships S3fh. The full-data runs "
              f"tell the same story as X1. Data moved the numbers more than architecture did, and on clean video the "
              f"concept head earns its place through its explanations and its robustness, not through a higher AUC."),
        ("h2", "Application Evaluation"),
        ("p", "We tested the app in three ways. On the server side, 18 automated tests run a full "
              "check, wrong and oversized files, a full queue, one running check per visitor, the rate limit, cancelling, "
              "the time limit and the expiry of results. A browser test drives the page in Microsoft Edge and passes all "
              "21 of its checks, from the progress card to the phone layout. A load test with eight visitors at once "
              "(five Careful and three Quick checks) finished every check within 43 seconds on the lab GPU while "
              "training was running."),
        ("p", "Two problems were found by running real test videos through the application code, not just through the "
              "evaluation scripts. The first concerned the face crop. The first version of the application cropped the "
              "face at 1.02 times the detector box and jumped straight to frame positions, which is inexact in H.264 "
              "files. The training crops use 0.93 times the box and frames read in order. Table {tab:appcrop} compares "
              "the two settings on 110 test videos (40 real and 70 fake from FF++ and DFO). With the training crop, the "
              "Quick check wrongly calls fewer real videos fake, and the Careful models are unchanged."),
        ("tab", "appcrop", "Application code on 110 test videos: video AUC and the share of videos scored 0.65 or more, with the first crop (1.02, seeking) and the training crop (0.93, in order).",
         ["Model", "AUC, first crop", "AUC, training crop", "Real called fake, first", "Real called fake, training", "Fake called fake, training"],
         _app_rows(), [3.0, 2.3, 2.5, 3.0, 3.1, 3.1]),
        ("p", "The second problem concerned the verdict bands. The page turns the video score into one of three verdicts. "
              "With fixed limits at 0.35 and 0.65, F1h-full called more than half of the real Celeb-DF videos likely "
              "fake, even though it ranks Celeb-DF videos well (AUC 0.949). Real videos from a source the model has not "
              "seen simply receive higher scores than real FF++ videos. The limits are therefore set separately for "
              "each model on DFD, which is never used for training: 'likely fake' starts where only 5% of DFD real "
              "videos lie above, and 'likely real' ends where 90% of DFD fakes lie above. The page rescales the score so "
              "that these limits appear at 0.35 and 0.65. Table {tab:appbands} shows the effect on the other test sets."),
        ("tab", "appbands", "F1h-full verdicts with fixed limits and with limits chosen on DFD (share of videos called 'likely fake').",
         ["Test set", "Real, fixed", "Real, DFD limits", "Fake, fixed", "Fake, DFD limits"], _band_rows(),
         [4.6, 2.9, 3.2, 2.9, 3.4]),
        ("p", "On Celeb-DF the share of real videos called fake falls from 57% to 16%, while 92% of the fakes are still "
              "called fake; on DFO no real video is called fake. The price is a wider 'can't tell' band, which is the "
              "honest answer for a video the model is unsure about. Figure {fig:apptech} shows the technical panel of "
              "the final application."),
        ("p", "The free Hugging Face plan no longer runs application servers, so the public version became a static "
              "page that runs the Quick check (S3fh) in the visitor's browser with ONNX Runtime Web [@onnxruntime]. "
              "The Careful check (a teacher of about 300 M parameters) would not fit, so it is lab-only. In the browser we "
              "cannot run the SFD face detector we trained with, so the page uses MediaPipe's face landmarker "
              "[@mediapipe]. Its box is a different shape, and we fitted a linear map from it to the SFD box on 365 "
              "frames from 61 test videos. The fitted "
              "crop side is within 2.9% of the training crop for the median frame, and the eye-levelling angle is "
              "within half a degree. When MediaPipe finds no face in the whole frame, which happens with small faces "
              "in wide shots, the page searches overlapping tiles of the frame. The same steps, repeated in Python on "
              "the 110 test videos, give video scores that correlate with the server's at 0.997 (AUC 0.929 against "
              "0.931). Running the real page in Edge on all 110 videos, agreement with the server is a bit lower, 0.985, with "
              "AUC 0.908 against 0.931 and a mean score gap of 0.031. The first visit downloads 25 MB of model files; "
              "after that a 10-second clip takes about 2.5 seconds on a desktop."),
        ("fig", "apptech", FIG / "app_tech.png", "Technical-details panel: score of each face, concept contributions, suspicious faces with a chosen concept map, and the switch-off test.", 14.5),
        ("h2", "Discussion"),
        ("tab", "hyp", "Outcome of the hypotheses of Section 2.3.",
         ["Hypothesis", "Evidence", "Outcome"],
         [["H1: CLIP + LoRA narrows the gap", f"Cross-dataset B1 {b1x:.3f} → C1 {c1x:.3f}", "Confirmed"],
          ["H2: Concepts cost little", f"C2 {c2x:.3f} → G1 {g1x:.3f}; F1 concept share ≈ 0.8", "Confirmed"],
          ["H3: DCT better than FFT", f"G2 {g2x:.3f} vs G2-fft {gfx:.3f}; F1 robust at JPEG 30", "Confirmed"],
          ["H4: Distillation helps the student", f"Clean: S0 {s0x:.3f}, S3 {s3x:.3f}; explanation agreement S3 > S0", "Partly: explanations yes, accuracy no"]],
         [5.2, 7.8, 4.0]),
        ("p", "Looking back, the protocol fix changed our numbers more than any model did. Phase 2 looked excellent "
              "only because of leakage, and none of the comparisons in this chapter would mean much without the strict "
              "split. Transfer to new data came from two places, the CLIP backbone and more varied training data (X1, "
              "then full FF++). Adversarial domain alignment never helped; we tried it five ways and it was flat or "
              "worse every time. The concept bottleneck turned out to be compatible with good accuracy, but only "
              "after we penalised the residual hard; before that, the model quietly routed most of its decision "
              "around the concepts. And several of our early wins (distillation improving accuracy, patch-level DANN, "
              "unsupervised adaptation) vanished once we reran them with more seeds, which is the main reason we "
              "kept paying for three seeds."),
        ("h2", "Comparison with Published Methods"),
        ("p", "Published results use different training data and preprocessing (for example the full FF++ with all "
              "manipulation methods), so their numbers are not directly comparable with ours. Table {tab:published} "
              "compares the methods by design."),
        ("tab", "published", "Design comparison with published detectors.",
         ["Method", "Backbone", "Main idea", "Explanation", "Frequency", "Light student"],
         [["Xception [@ffpp]", "Xception", "Spatial CNN", "–", "–", "–"],
          ["Face X-ray [@facexray]", "HRNet", "Blending-boundary map", "Map", "–", "–"],
          ["SBI [@sbi]", "EfficientNet-B4", "Self-blended data", "–", "–", "–"],
          ["UnivFD [@univfd]", "CLIP ViT-L/14", "Frozen CLIP + probe", "–", "–", "–"],
          ["Forensics Adapter [@fa]", "CLIP ViT-B/16", "Adapter on CLIP", "–", "–", "–"],
          ["Effort [@effort]", "CLIP ViT-L/14", "Orthogonal-subspace tuning", "–", "–", "–"],
          ["LNCLIP-DF / GenD [@lnclip]", "CLIP ViT-L/14", "LayerNorm-only tuning", "–", "–", "–"],
          ["Why Fake? [@whyfake]", "Xception", "Post-hoc concept discovery", "Concepts", "–", "–"],
          ["**GRACE (ours)**", "CLIP ViT-L/14", "Recipe-supervised concepts", "Concepts + maps", "DCT", "Yes"]],
         [3.6, 2.8, 4.0, 2.6, 1.8, 2.2]),
    ]


def ch11():
    f1x, b1x = R.val("F1", "Cross-dataset"), R.val("B1", "Cross-dataset")
    x1c = R.seed_mean("x1_ffpp_dfd", "celebdf_test_video_auc")[0]
    return [
        ("chapter", "Conclusion and Future Work"),
        ("h2", "Summary of the Work"),
        ("p", "This phase turned a single-dataset prototype into a generalisable, robust and explainable deepfake "
              "detection system with a verified evaluation. The work began with an audit, which showed that the earlier "
              "high accuracy came from train/validation leakage, and with a strict protocol that enforces separation by "
              "automated tests. On this foundation GRACE was built. It combines a frozen CLIP ViT-L/14 adapted with "
              "LoRA, a JPEG-aligned DCT branch with gated fusion, and a concept bottleneck whose ten concepts are labelled "
              "automatically by the recipe of self-blended training forgeries. Its score is a weighted sum of named "
              "concepts, which means the explanation shown to the user is the same arithmetic that made the decision."),
        ("p", f"Trained only on FF++, the final teacher reached a cross-dataset video AUC of {f1x:.3f} against {b1x:.3f} "
              f"for the Swin-B baseline, kept its accuracy under strong JPEG compression and downscaling, and localised "
              f"manipulated regions far better than Grad-CAM or attention rollout. A 4.7 M-parameter student runs in "
              f"about 4 ms per face on a CPU and inherits the teacher's explanations. Adding DFD as a second training "
              f"source pushed Celeb-DF to {x1c:.3f}, more than any change to the network, and the full FF++ release "
              f"lifted Celeb-DF for all five models we retrained. On full data and clean video, plain CLIP with LoRA "
              f"is as good as the concept model. Under compression the H.264-trained concept model (F1h-full) holds up "
              f"best, and it also leads on DeeperForensics-1.0. The lab server offers both checks, "
              f"and a free Hugging Face Space runs the Quick check in the visitor's own browser, so the file is never "
              f"uploaded anywhere. The code is covered by 260 automated tests."),
        ("h2", "Utility of the Work"),
        ("bul", [
            "**Newsrooms:** a fact-checker gets a first read on a viral clip in seconds, with reasons, and a saved "
            "report tied to that exact file by its hash.",
            "**Forensic work:** an analyst can open the concept maps, switch clues off and look at the nearest "
            "training faces instead of trusting a single number.",
            "**Teaching:** the clue cards are a quick way to show students what a face swap gets wrong.",
            "**Research:** another team can drop a new detector into our splits, queue and scripts and get "
            "comparable numbers without rebuilding the setup.",
        ]),
        ("h2", "Limitations"),
        ("bul", [
            "Most experiments ran on our partial FF++ copy; only the five main recipes and the students were redone "
            "on the full release. All three unseen test sets are older than diffusion-based face generation, so "
            "we do not know how GRACE does on those fakes.",
            "Strong H.264 re-encoding (CRF 40) still lowers cross-dataset AUC to about 0.72 even for the best model.",
            "The verdict limits of the application are chosen on DFD; real videos from new sources still receive "
            "higher scores than real FF++ videos, so some real videos are reported as 'likely fake'.",
            "The public page offers only the Quick check, which makes clearly more mistakes than the Careful "
            "check; the Careful check needs the lab server.",
            "Concept labels come from a synthetic recipe. One concept (irregular boundary) is not learnable, and "
            "deletion tests show that the teacher also uses evidence outside the marked region.",
            "The system is visual and frame-based. Audio and temporal modelling, part of the original multimodal "
            "vision, were not implemented in this phase.",
            "Detection is limited to near-frontal faces; extreme head poses are excluded from the verdict.",
            "Deepfake datasets are demographically skewed, and error rates across groups were not measured.",
        ]),
        ("h2", "Future Work"),
        ("bul", [
            "**Multimodal integration:** add an audio-visual branch, for example lip-speech synchronisation, whose "
            "evidence enters the concept bottleneck as additional named concepts (Section 5.7).",
            "**Temporal modelling:** learn from sequences of frames to capture flicker and identity drift directly.",
            "**Broader and newer data:** FF++ c40, DFDC [@dfdc] and DF40 [@df40], including diffusion-based "
            "forgeries; train students with diverse labelled data, which the extra experiments showed to be the "
            "most effective lever.",
            "**Better robustness to video codecs:** train with H.264 re-encoding and codec-aware frequency features.",
            "**Explanations and calibration:** drop or redefine the concept the model could not learn, add concepts "
            "for diffusion artefacts, set the verdict limits on a wider mix of real videos, and put the interface "
            "in front of real users.",
            "**Fairness and security:** break the error rates down by age, gender and skin tone, and see how easily "
            "small adversarial changes flip the verdict.",
        ]),
    ]
