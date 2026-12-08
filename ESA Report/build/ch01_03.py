"""Abstract, Chapter 1 (Introduction), Chapter 2 (Problem Definition), Chapter 3 (Literature Review)."""
from data import R


def _full_cdf():
    from ch10_11 import _fauc
    return _fauc("f1_grace_dct_full", "celebdf_test")


def abstract():
    f1c, f1d = R.val("F1", "Celeb-DF"), R.val("F1", "DFD")
    b1x, f1x = R.val("B1", "Cross-dataset"), R.val("F1", "Cross-dataset")
    return [
        "Deepfake detectors often score almost perfectly on the dataset they were trained on, yet fail on videos from new "
        "sources, lose accuracy on compressed uploads, and rarely explain their decisions. This project presents GRACE, a "
        "face-forgery detector built for generalisation, robustness and built-in explanation. A CLIP ViT-L/14 backbone "
        "adapted with LoRA is fused with a JPEG-aligned DCT frequency branch, and every decision passes through ten named "
        "forensic concepts that are learned from self-blended training images whose synthesis recipe supplies the labels.",
        f"A 4.7-million-parameter distilled student runs on a CPU in about 4 ms per "
        f"face. Trained on FaceForensics++ and tested on unseen DFD and Celeb-DF v2 under a leak-free protocol, the final "
        f"model reaches video AUCs of {f1d:.3f} and {f1c:.3f} (cross-dataset mean {f1x:.3f} against {b1x:.3f} for a Swin-B "
        f"baseline). Retrained on the full FaceForensics++ release, it reaches {_full_cdf():.3f} on Celeb-DF. A public "
        f"plain-language web application explains each verdict.",
    ]


def ch1():
    return [
        ("chapter", "Introduction"),
        ("h2", "Background"),
        ("p", "A deepfake is an image or video in which a person's face has been replaced, re-animated or otherwise edited "
              "by a generative model so that the result looks authentic. Open-source face-swapping tools and modern "
              "generators have made such manipulations cheap to produce and hard to spot by eye. They are now used for "
              "misinformation, impersonation fraud, harassment and the manipulation of public opinion, which makes "
              "automatic detection an important part of media verification and digital forensics."),
        ("p", "Research on detection has progressed quickly on curated benchmarks such as FaceForensics++ [@ffpp] and "
              "Celeb-DF [@celebdf]. Convolutional and transformer classifiers routinely report accuracies close to 100% "
              "when they are trained and tested on the same benchmark. Benchmark studies such as DeepfakeBench "
              "[@deepfakebench] show, however, that the same models lose much of their accuracy when they are tested on "
              "manipulations or datasets they did not see during training. They also tend to rely on fine high-frequency "
              "traces that disappear when a video is re-compressed by a social-media platform."),
        ("h2", "Motivation"),
        ("p", "We started from three problems we kept running into. A detector that scores well on its own test set is "
              "of little use if it breaks on clips from somewhere else, and in practice the clip almost always comes from "
              "somewhere else (**generalisation**). Videos that reach people have usually been shrunk and re-saved by a "
              "phone or a social-media site, often more than once, which wipes out much of the fine detail detectors "
              "depend on (**robustness**). And a bare number such as 0.87 tells a journalist nothing about what to look "
              "at or whether to believe it (**explanation**). Heatmaps produced after training show where a model looked, but not what it found, and they are "
              "not guaranteed to reflect the computation that produced the score [@tsigos; @gradcam]."),
        ("p", "A fourth, methodological motivation emerged during this phase. When the project's earlier pipeline was "
              "audited, its very high validation accuracy turned out to be inflated by overlap between training and "
              "validation data. A detection study is only as good as its evaluation protocol, so building a leak-free, "
              "reproducible protocol became a goal in its own right."),
        ("h2", "Scope of the Work"),
        ("p", "The work covers visual (frame-based) detection of face manipulations in images and short videos. It includes "
              "the data protocol, the detection models, their training and evaluation, the explanation methods, a "
              "compressed model for CPU deployment and a web application. Audio and audio-visual (lip-sync) analysis are "
              "outside the experimental scope of this phase. The design keeps a clear place for an additional modality "
              "(Chapters 5 and 11), which is how the *scalable multimodal integration* in the project title is addressed."),
        ("p", "The models are trained only on FaceForensics++ (FF++) [@ffpp] and evaluated on its test split (in-domain) and "
              "on two datasets never used for training: Google's DeepFakeDetection (DFD) [@dfd] and Celeb-DF v2 "
              "[@celebdf]."),
        ("h2", "Relation to Previous Phases and Present Development"),
        ("p", "In Phase 2 the team trained a Swin Transformer [@swin] classifier with Grad-CAM explanations and reported a "
              "peak validation accuracy of 98.98% on Celeb-DF v2. In this phase the pipeline was audited end to end. The "
              "audit found that frames of the same videos had been placed in both the training and the validation sets, "
              "so the earlier figure measured memorisation rather than detection (Section 8.3). Phase 3 therefore "
              "rebuilt the evaluation protocol from scratch and redesigned the detector. The result is GRACE "
              "(Generalisable, Robust And Concept-Explainable detection), which draws on recent work on foundation-model "
              "features [@univfd; @fa], self-blended training data [@sbi; @facexray], concept bottleneck models "
              "[@cbm] and knowledge distillation [@hinton]."),
        ("h2", "Contributions"),
        ("bul", [
            "**An evaluation protocol we can defend.** We use the official FF++ and Celeb-DF splits, a test script that "
            "fails if any source video appears on both sides, model choice on FF++ validation only, and one script "
            "for all video-level numbers. Each run is logged with its commit and seed.",
            "**Concepts labelled for free.** When we blend a fake face ourselves we know exactly what we did to it "
            "(which region, how much blur, what colour shift). Those notes become labels for ten forensic concepts, "
            "and the real/fake logit is a weighted sum of the concept scores. No one had to annotate anything by hand.",
            "**A generalisable teacher**: a frozen CLIP ViT-L/14 [@clip] adapted with LoRA [@lora], fused through a learned "
            "gate with a JPEG-aligned DCT frequency branch.",
            "**Explanation-preserving, compression-robust distillation** into a 4.7 M-parameter EfficientNet-B0 [@efficientnet] "
            "student that sees only degraded frames and runs on a CPU.",
            "**17 trained configurations**, most run with three seeds, each compared with the model it was derived "
            "from on unseen data, compression, speed and explanation quality. Ideas that did not work are in the "
            "report too.",
            "**A web app for non-experts.** It answers in plain words, lists the clues and suggests next steps; the "
            "scores and maps are one click away for anyone who wants them.",
        ]),
    ]


def ch2():
    return [
        ("chapter", "Problem Definition"),
        ("h2", "Problem Statement"),
        ("p", "Someone hands us a photo or a short clip with a face in it and asks: has this face been tampered with? "
              "The clip may come from a camera, an actor or a forgery tool we never trained on, and it has probably been "
              "compressed. Our answer has to say why, in words an ordinary user can follow and with evidence an analyst "
              "can check, and it should run on a normal computer."),
        ("p", "In symbols: a video is a sequence of aligned face crops x_{1}, …, x_{T}. We learn a function that returns "
              "p ∈ [0, 1], the calibrated probability that the video is fake, and an explanation E. Training uses FF++ "
              "only; testing uses DFD and Celeb-DF, which have other actors, other cameras and other forgery methods. E "
              "is a set of named concept scores with their face maps, and p is computed from them, so E is not an "
              "estimate made after the fact."),
        ("h2", "Objectives"),
        ("num", [
            "Fix the data split so no source video is shared between training and testing, check it automatically, "
            "and find out how far the Phase-2 numbers were off.",
            "Beat a Swin-B baseline, trained the same way, on cross-dataset video AUC (mean of DFD and Celeb-DF) by a "
            "clear margin.",
            "Route every verdict through named concepts labelled by our own forgery recipe, and report what fraction "
            "of the score they account for.",
            "Test the models under JPEG, downscaling and H.264, and build in features that survive compression.",
            "Ship a student model under 10 ms per face on a CPU while losing as little accuracy and explanation "
            "quality as we can.",
            "Score the explanations against the true manipulation masks and compare them with Grad-CAM and similar "
            "after-the-fact methods.",
            "Deliver a web application that presents results in plain language, with technical detail on demand.",
        ]),
        ("h2", "Research Questions and Hypotheses"),
        ("bul", [
            "**H1 (backbone).** A frozen CLIP backbone adapted with LoRA narrows the generalisation gap relative to a fully "
            "fine-tuned Swin-B.",
            "**H2 (concepts).** Forcing the score through ten named concepts loses little or no cross-dataset accuracy, "
            "and the concepts then account for most of the score.",
            "**H3 (frequency).** A block-DCT branch aligned with JPEG/H.264 helps more than a global FFT branch.",
            "**H4 (distillation).** A student distilled from the teacher on degraded inputs keeps more accuracy under "
            "compression, and agrees more closely with the teacher's explanations, than a student trained without a "
            "teacher.",
        ]),
        ("h2", "Scope, Assumptions and Constraints"),
        ("bul", [
            "Visual frames only; one face per frame (the largest detected face).",
            "The main study trains on the c23 (light compression) copy of FF++ first available on the project machine, "
            "which contains Deepfakes, Face2Face and FaceSwap manipulations only. The full c23 release with all five "
            "manipulation types was obtained later and used to retrain the main models (Section 10.11).",
            "All selection decisions (checkpoints, thresholds, the choice of final model) use FF++ validation data only. "
            "Test sets are used once, for reporting.",
            "Compute: one workstation GPU (NVIDIA RTX 4500 Ada, 24 GB) in the department lab.",
            "Licensed datasets are used only as provided to the team and are never redistributed.",
        ]),
        ("h2", "Success Criteria"),
        ("p", "The project is successful if (i) the leak-free protocol is enforced by automated tests, (ii) the final "
              "teacher's cross-dataset video AUC exceeds the Swin-B baseline's, (iii) concepts account for most of the "
              "teacher's decision variance, (iv) a CPU model with latency under 10 ms per face is delivered, and (v) the "
              "application gives correct verdicts on held-out test videos and handles invalid input gracefully."),
    ]


LIT = [
    ("ffpp", "FaceForensics++: Learning to Detect Manipulated Facial Images",
     "Rössler et al. [@ffpp] released FaceForensics++, the most widely used benchmark for face-manipulation detection. "
     "It contains 1,000 YouTube videos, each manipulated with several methods, including the graphics-based Face2Face "
     "and FaceSwap and the learning-based Deepfakes and NeuralTextures. Each video is provided at three compression "
     "levels (raw, c23 and c40).",
     "The authors defined a fixed split by source video and compared hand-crafted and learned detectors on face crops. "
     "An ImageNet-pretrained XceptionNet [@xception], fine-tuned on face crops, was the strongest model and became the "
     "standard baseline.",
     "Scores are high on raw and c23 video but fall at c40, so heavy re-encoding already hurt detectors in 2019.",
     "All our training data and the in-domain test set come from FF++, with its official split. The paper tests "
     "only on FF++ itself, which is exactly the gap our cross-dataset tests look at."),
    ("celebdf", "Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics",
     "Li et al. [@celebdf] noticed that the fakes in older datasets were easy to spot by eye. Celeb-DF v2 has 590 real "
     "celebrity interviews, 300 extra real YouTube clips and 5,639 fakes made with a cleaner face-swap pipeline.",
     "Colour mismatch, flicker and blurry blend edges are much reduced. 518 videos form the official test list.",
     "Models that looked strong on older data dropped sharply here, which is why most papers now report it.",
     "We never train on Celeb-DF; it is one of our two unseen test sets. Because all fakes come from one synthesis "
     "method, it tests transfer to one new method rather than to many."),
    ("facexray", "Face X-ray for More General Face Forgery Detection",
     "Li et al. [@facexray] pointed out that, whatever tool makes the new face, it still has to be pasted into the "
     "original frame at the end. Look for the seam of that paste, they reasoned, and the detector stops caring which "
     "tool was used.",
     "They make their own training fakes by pasting one real face onto another, so no forgery tool is needed at all. "
     "Besides the label, the network draws the seam as a grey-scale picture, which they call the X-ray.",
     "Trained only on self-generated blends, the model generalised to unseen manipulations far better than classifiers "
     "trained on the forgeries themselves.",
     "We adopt the idea of synthesising training forgeries and of supervising a boundary map. Face X-ray's limitation "
     "is that it explains only one kind of evidence, the boundary, and compression can erase that boundary."),
    ("sbi", "Detecting Deepfakes with Self-Blended Images",
     "Shiohara and Yamasaki [@sbi] proposed self-blended images (SBI): pseudo-fakes created by blending a face with a "
     "slightly transformed copy of itself. Source and target then share identity, so the only cue left is the blending "
     "artefact.",
     "The source copy is altered by colour, frequency and geometric transforms, and blended through a randomly shaped, "
     "softened landmark mask. An EfficientNet-B4 is trained on real faces and their self-blended versions only.",
     "SBI reported strong cross-dataset results on Celeb-DF and other benchmarks without seeing any real deepfake during "
     "training.",
     "SBI is the basis of our data engine. Our extension is to **record the recipe** of every blend (region, blend "
     "strength, colour shift, blur, resampling, geometry, mask shape) and use it as concept labels. The original SBI "
     "model outputs only a binary score."),
    ("univfd", "Towards Universal Fake Image Detectors that Generalise Across Generative Models",
     "Ojha et al. [@univfd] showed that detectors trained on one generator over-fit to its traces, and that the feature "
     "space of a large pretrained vision-language model, CLIP ViT-L/14 [@clip], separates real and fake images across "
     "many generators.",
     "The CLIP image encoder is kept frozen, and a linear probe or nearest-neighbour classifier is trained on its "
     "features.",
     "Frozen CLIP features generalised to unseen GANs and diffusion models far better than fully trained CNNs.",
     "This motivates our frozen CLIP backbone. UnivFD works on whole images, without adaptation or explanation; we add "
     "low-rank adaptation [@lora], a frequency branch and a concept bottleneck for face forgeries."),
    ("fa", "Forensics Adapter: Adapting CLIP for Generalisable Face Forgery Detection",
     "Cui et al. [@fa] leave CLIP's weights alone and bolt a small trainable module onto it for face-forgery work.",
     "The module exchanges features with the CLIP layers and is taught, with mask supervision, where a forged face "
     "was stitched in. Only the module's few parameters are trained.",
     "The method reported strong cross-dataset results with few trainable parameters.",
     "We follow the same principle of parameter-efficient adaptation, using LoRA on CLIP's attention projections. Like "
     "most CLIP-based detectors, Forensics Adapter outputs a score with no named evidence."),
    ("ganin", "Domain-Adversarial Training of Neural Networks",
     "Ganin et al. [@ganin] introduced domain-adversarial training (DANN) for unsupervised domain adaptation. The aim is "
     "features that are useful for the task but uninformative about the domain.",
     "A second head tries to guess the domain from the features. Between it and the feature extractor sits a layer "
     "that flips the sign of the gradient, so the extractor learns the task while making that guess as hard as possible.",
     "DANN improved accuracy on target domains in several adaptation benchmarks.",
     "Our Phase-2 design used DANN, and Phase 3 tests it carefully under the leak-free protocol: with real faces as a "
     "domain, at feature level, at patch level and for unsupervised adaptation to Celeb-DF (Chapter 10). We combine it "
     "with a maximum mean discrepancy term [@mmd]."),
    ("cbm", "Concept Bottleneck Models",
     "Koh et al. [@cbm] split a classifier into two steps. The network must say which concepts a person would "
     "recognise (in their X-ray example, things like bone spurs) before it is allowed to give a label.",
     "Concept labels are needed for training, and the final layer sees nothing but the concept outputs. At test time "
     "a doctor, say, can read the concepts, fix a wrong one by hand and watch the label change.",
     "Concept bottlenecks reached accuracy close to standard models while allowing explanation and intervention.",
     "We use a concept bottleneck for deepfake detection. Concept annotations are normally expensive, but in our design "
     "they come for free from the self-blending recipe. We add a small, penalised residual path so that accuracy is not "
     "lost, and we measure the share of the decision that flows through the concepts."),
    ("tsigos", "Towards Quantitative Evaluation of Explainable AI Methods for Deepfake Detection",
     "Tsigos et al. [@tsigos] noted that explanations for deepfake detectors are usually judged by eye. They proposed a "
     "quantitative way to compare explanation methods.",
     "The regions that an explanation method marks as important are perturbed, and the effect on the detector's "
     "decision is measured. A faithful explanation should mark the regions whose change most affects the decision.",
     "Common post-hoc methods differed considerably in how faithfully they reflected the detector.",
     "This informs our explanation evaluation, which combines localisation (pointing game, mask IoU), faithfulness "
     "(deletion/insertion [@rise]) and intervention tests, with ground-truth masks from held-out self-blended faces."),
    ("dfp2e", "From Prediction to Explanation: An Explainable, Interactive Deepfake Detection Framework for Non-Expert Users",
     "Tariq et al. [@dfp2e] (ACM Multimedia 2025), reviewed in Phase 2, target non-expert users who need to "
     "understand why an image is classified as fake.",
     "A three-stage pipeline combines a deepfake classifier, a visual explanation module based on heatmaps, and a "
     "captioning and language-model module that turns the evidence into a short textual explanation. It is evaluated on "
     "the DF40 benchmark [@df40].",
     "The authors report that layered, plain-language explanations help non-experts. Related work on simplified "
     "explanations [@laylens] reports a similar preference.",
     "We share the goal of plain-language results, which shaped our application (Section 7.6). Unlike this framework, "
     "our explanations come from concepts inside the model rather than from post-hoc heatmaps and a separate language "
     "model, and they run without a large model."),
    ("hinton", "Distilling the Knowledge in a Neural Network",
     "In knowledge distillation, Hinton et al. [@hinton] let a big model teach a small one. The small model copies the "
     "big one's full set of class probabilities, not only its top answer.",
     "Dividing the teacher's logits by a temperature T flattens those probabilities so that the near-misses carry "
     "information. The student's loss mixes the ordinary label loss with how far it is from the flattened targets.",
     "Students trained this way recover much of the teacher's accuracy at a fraction of the cost.",
     "We extend distillation in two ways: the student sees degraded frames while the teacher sees clean ones, and the "
     "student also matches the teacher's features, concept scores and concept maps, so that explanations are "
     "transferred as well as decisions."),
    ("deepfakebench", "DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection",
     "Yan et al. [@deepfakebench] observed that detectors were compared under inconsistent preprocessing, data and "
     "metrics, which made many claims of generalisation hard to verify.",
     "The benchmark re-implements many detectors with a common pipeline and evaluates them with the same training data "
     "and cross-dataset protocol.",
     "Under the common protocol, the advantage of many specialised detectors over simple baselines shrank, and "
     "cross-dataset performance remained far below in-domain performance.",
     "This supports two of our design choices: comparing every model against its parent under one protocol, and "
     "reporting video-level AUC on FF++, DFD and Celeb-DF with the same script."),
]


def ch3():
    out = [("chapter", "Literature Review"),
           ("p", "This chapter reviews the work that shaped the design of GRACE. For each paper, the first paragraph "
                 "says what it proposes and how it works; the second says what it showed and how it relates to this "
                 "project, including the gaps it leaves. Section 3.13 notes other related work, Section 3.14 summarises "
                 "the reviewed work, and Section 3.15 states the gaps this project addresses.")]
    for key, title, intro, method, evalu, rel in LIT:
        out += [("h2", title), ("p", f"{intro} {method}"),
                ("p", f"**Findings.** {evalu} **Relevance to GRACE.** {rel}")]
    out += [
        ("h2", "Other Related Work"),
        ("p", "Several other works reviewed in earlier phases inform specific parts of the design. Temporal methods model "
              "inconsistencies between frames [@ciamarra], and prototype-based multimodal detectors combine audio and "
              "visual evidence [@pudd]; both are relevant to future multimodal extensions. Segmentation-based methods "
              "localise diffusion-based inpainting [@diffseg]. For transfer to new data, Lu et al. learn self-consistency "
              "[@lu_ssc] and Arjovsky et al. propose invariant risk minimisation [@irm]. Two surveys, one on deep "
              "detectors [@rama] and one on explainable ones [@mansoor], both list real-world transfer and trustworthy "
              "explanations as open problems. DeepSight [@deepsight] pairs CNN features with gradient boosting and "
              "is a reminder that a carefully tuned classical pipeline is hard to beat on in-domain data."),
        ("h2", "Summary of the Literature"),
        ("tab", "lit", "Summary of the reviewed work and what this project takes from it.",
         ["Work", "Main idea", "Limitation for our goals", "Used in GRACE"],
         [["FF++ [@ffpp]", "Benchmark; Xception baseline", "In-domain only", "Training data, official split"],
          ["Celeb-DF [@celebdf]", "Harder, cleaner deepfakes", "One synthesis method", "Unseen test set"],
          ["Face X-ray [@facexray]", "Blending boundary from synthetic blends", "Only boundary evidence", "Boundary map loss"],
          ["SBI [@sbi]", "Self-blended pseudo-fakes", "Binary output only", "Data engine + recipe labels"],
          ["UnivFD [@univfd]", "Frozen CLIP features", "No adaptation, no explanation", "Frozen CLIP backbone"],
          ["Forensics Adapter [@fa]", "Light adapter on CLIP", "No named evidence", "LoRA adaptation"],
          ["DANN [@ganin]", "Domain-invariant features", "Can remove useful signal", "Tested as ablation"],
          ["CBM [@cbm]", "Concept bottleneck", "Needs concept labels", "Concepts labelled by recipe"],
          ["Tsigos et al. [@tsigos]", "Quantitative XAI evaluation", "Post-hoc methods only", "Explanation metrics"],
          ["DF-P2E [@dfp2e]", "Plain-language explanations", "Post-hoc, large models", "Plain-language app"],
          ["Distillation [@hinton]", "Teacher-student transfer", "Decision only", "Explanation-preserving KD"],
          ["DeepfakeBench [@deepfakebench]", "Common protocol", "Benchmark, not a method", "Single protocol, parents"]],
         [3.4, 4.6, 4.4, 4.6]),
        ("h2", "Research Gaps Addressed"),
        ("bul", [
            "**Checked splits.** Our own Phase-2 result leaked test videos into training, and we are not the only ones. "
            "A test now fails the build if a source video crosses the split, and we pick models on FF++ validation only.",
            "**Explanations the score depends on.** A heatmap drawn afterwards may not match what the model did, and "
            "concept models usually need hand labels. Our labels come from the blending recipe.",
            "**Small and robust.** Big detectors are slow and break under compression. The student learns the score "
            "and the concept maps from the teacher, using only degraded frames.",
            "**Fair comparison.** Every change is measured against the model it came from, with three seeds where "
            "the gap is small, and failed ideas are reported.",
        ]),
    ]
    return out
