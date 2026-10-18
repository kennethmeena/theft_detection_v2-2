# A Neuro-Symbolic Approach to Real-Time Theft Detection: System Design and a Tiered Evaluation Protocol Against Training-Free Video Anomaly Detection

**[Author names withheld — fill in before submission]**
**[Affiliation — fill in before submission]**

---

## Abstract

General-purpose video anomaly detection (VAD) systems, including recent training-free approaches built on large multimodal language models (MLLMs), aim to recognize a broad taxonomy of abnormal events — violence, accidents, explosions, theft — from a single unified scoring mechanism. This generality comes at a cost: heavy compute requirements, limited interpretability of the anomaly score, and no explicit mechanism for encoding domain-specific reasoning about *why* an event constitutes theft. We present a neuro-symbolic alternative purpose-built for theft and object-relocation detection, combining a lightweight object detector (YOLO11m) with an explicit, human-readable rule base (Prolog) that reasons over spatial proximity, motion state, object disappearance, and object teleportation to flag theft-relevant anomalies. Because the system's logic is declarative rather than learned, its decisions are fully traceable to a specific fired rule, and it runs in real time on consumer hardware with no GPU requirement beyond the detector itself.

This paper describes the system architecture and proposes a two-tier evaluation protocol for comparing it against general-purpose training-free VAD baselines, most directly EventVAD, on the UCF-Crime benchmark. Tier 1 restricts evaluation to theft-relevant categories (Burglary, Robbery, Shoplifting, Stealing, and Normal) to test whether a specialized, lightweight symbolic system can match or exceed a much larger MLLM-based pipeline within its intended domain. Tier 2 evaluates across the full 13-category UCF-Crime taxonomy to characterize the specialization/generality trade-off explicitly, rather than leaving it implicit. **This paper presents system design and evaluation methodology only; experimental results are reported in a subsequent revision once the described protocol has been executed.**

**Keywords:** neuro-symbolic reasoning, video anomaly detection, theft detection, Prolog, explainable AI, surveillance, UCF-Crime

---

## 1. Introduction

Video anomaly detection has converged, over the last several years, on two dominant paradigms: (1) weakly- or fully-supervised deep models trained end-to-end to regress an anomaly score from video features, and (2) more recently, training-free pipelines that repurpose large pretrained vision-language or multimodal models to reason about anomalies via prompting, without any task-specific fine-tuning. Both paradigms are typically evaluated on broad, multi-category benchmarks such as UCF-Crime [Sultani et al., 2018] and XD-Violence, which pool together conceptually unrelated anomaly types — fighting, arson, road accidents, shoplifting — under a single frame-level AUC-ROC metric.

This framing implicitly assumes that a single model, given enough capacity or the right prompting strategy, should generalize across all of these categories simultaneously. For many real-world deployments, however, this assumption is unnecessary and costly. A home or retail surveillance system does not need to recognize explosions or road traffic accidents; it needs to reliably and cheaply recognize a narrow, well-defined class of events — a person picking up, concealing, or removing a valuable object. For this narrower but practically important task, we argue that an explicit, rule-based symbolic reasoning layer over object-level detections is a competitive and substantially more efficient and interpretable alternative to a general-purpose MLLM-driven pipeline.

We present a neuro-symbolic theft detection system that:

1. Detects people and valuable objects (backpacks, handbags, laptops, TVs, cell phones, cars) using a standard pretrained object detector, requiring no task-specific training.
2. Applies spatio-temporal pruning to suppress spurious "ghost" detections and maintain stable object identities across frames.
3. Converts tracked objects into a symbolic scene representation — logical facts describing existence, spatial proximity, motion state, disappearance, and abnormal position jumps.
4. Reasons over these facts using an explicit, declarative Prolog rule base (with a behaviorally-equivalent Python fallback when a Prolog runtime is unavailable), producing theft alerts that are directly traceable to the rule and facts that fired.

Because this system makes no claim to general-purpose anomaly recognition, we do not evaluate it as a drop-in replacement for systems like EventVAD [Shao et al., 2025] across the full UCF-Crime taxonomy without qualification. Instead, we propose a **two-tier evaluation protocol**:

- **Tier 1** restricts the comparison to the subset of UCF-Crime categories our system is designed to address (theft, burglary, robbery, shoplifting, stealing, plus normal footage), testing the central claim that a lightweight symbolic system can be competitive with a much heavier general-purpose MLLM pipeline *within its intended domain*.
- **Tier 2** evaluates across the full UCF-Crime taxonomy, explicitly measuring the generalization gap that results from domain specialization, and quantifying the efficiency/generality trade-off rather than leaving it as an unstated limitation.

This paper's contribution is the system design and this evaluation methodology. We defer quantitative results to a subsequent revision, once the protocol described in Section 4 has been executed against the official UCF-Crime test split.

---

## 2. Related Work

### 2.1 Video Anomaly Detection

Video anomaly detection has been studied extensively under weakly-supervised (video-level label only), one-class, and, more recently, training-free settings. UCF-Crime [Sultani et al., 2018] established the standard weakly-supervised benchmark and the frame-level AUC-ROC evaluation protocol adopted by nearly all subsequent work, including this paper. Multiple-instance-learning (MIL) approaches and their successors improved on this baseline substantially, but require training on labeled video-level anomaly data and produce anomaly scores with limited interpretability — a learned scalar per frame, with no explicit account of *what* about the frame is abnormal.

### 2.2 Training-Free and MLLM-Based Anomaly Detection

Recent work has explored using large pretrained multimodal models to perform anomaly scoring without any task-specific fine-tuning, exploiting the broad world knowledge encoded in these models via prompting. EventVAD [Shao et al., 2025] is a representative and strong example: it builds a dynamic spatiotemporal graph over CLIP and optical-flow features to segment video into coherent "events," then scores each event's anomaly level using a multimodal LLM under hierarchical prompting, reporting state-of-the-art results among training-free methods on UCF-Crime and XD-Violence. This class of methods trades the cost of training-data collection for substantial inference-time compute (a multi-billion-parameter MLLM per video) and produces anomaly scores whose provenance is embedded in an LLM's internal computation rather than an explicit, auditable rule.

### 2.3 Domain-Specific Theft and Shoplifting Detection

A separate line of work targets theft-adjacent behavior specifically rather than the full VAD taxonomy. Pose-sequence approaches such as Shopformer and the associated PoseLift benchmark, and edge-deployment-oriented systems such as RetailS, focus on human pose dynamics as a privacy-preserving and computationally efficient signal for shoplifting recognition. Rule-mining approaches such as RuleVM [2024] combine object-level detection (via YOLO-World) with learned or mined interpretable rules for weakly-supervised anomaly detection, sharing our motivation of interpretability but differing in that rules are mined statistically from data rather than authored as an explicit declarative logic program.

Our system differs from both groups in that its reasoning layer is a hand-authored, symbolic Prolog rule base operating over explicit object-relationship facts (proximity, motion, disappearance, teleportation), rather than a learned scoring function or a mined rule set. This is a deliberate design choice trading some accuracy ceiling for maximal interpretability and zero training-data requirement beyond the pretrained object detector.

---

## 3. Proposed System

### 3.1 Overview

The system follows a four-stage pipeline: **perception → spatio-temporal pruning → symbolic fact extraction → logical reasoning**, followed by visualization/alerting. Figure 1 [to be inserted] illustrates the architecture; a summary of each stage follows.

### 3.2 Perception Layer

Object detection is performed with a pretrained YOLO11m model (no fine-tuning), filtered to seven COCO classes relevant to home/retail surveillance: person, car, backpack, handbag, TV, laptop, and cell phone. The detector runs at a configurable confidence threshold and supports MPS (Apple Silicon), CUDA, and CPU backends.

### 3.3 Spatio-Temporal Pruning

Raw per-frame detections are associated across frames by one-to-one greedy matching on centre distance under a same-class constraint (candidate pairs are sorted globally by distance, so each track and each detection is used at most once per frame), forming persistent tracks. All pixel thresholds are specified at a 1280×720 reference resolution and multiplied by s = diag(frame) / diag(1280×720), so the same configuration applies to 320×240 CCTV footage (s ≈ 0.27) and to higher-resolution video. Two filtering mechanisms are applied:

- **Temporal pruning**: a track must persist for a minimum number of frames (default 5) before being considered valid, suppressing single-frame "ghost" detections.
- **Spatial pruning**: an optional region-of-interest polygon restricts detection to a defined surveillance area.

Tracks additionally maintain a short position history. An object is *moving* when its net displacement over the last five positions exceeds 2·s pixels per frame (net rather than path-length displacement, so detector jitter does not register as motion), and it acquires the persistent property *was_static* once it has been stationary for ten consecutive frames. Tracks tolerate up to ten consecutive missed detections (coasting on their last velocity) before being discarded, improving continuity under brief occlusion.

### 3.4 Symbolic Fact Extraction

At each frame, tracked objects are converted into a set of Prolog-style logical facts:

- `exists(Class, ID, Frame)` — an object of a given class and identity is present.
- `near(ID1, ID2, Gap)` — the gap between the two bounding boxes is at most 100·s pixels; `contact(ID1, ID2)` — the gap is at most 10·s pixels (touching or overlapping).
- `moving(ID)` / `stationary(ID)` — the object's current motion state; `was_static(ID)` — the object has been at rest at some point, which distinguishes an object *picked up* from one that was carried into the scene.
- `moved_from_origin(ID, D)` and `was_near_recently(PersonID, ID)` — displacement from the position where the object rested, and person–object proximity within the last 20 frames.
- `disappeared(Class, ID, Frame)` — emitted once, when a valuable object's track is lost anywhere other than at the frame border (objects leaving the field of view are not disappearances).
- `teleported(ID, Frame)` — a resting valuable vanished and an object of the same class appeared more than 200·s pixels away within 30 frames, suggesting an untracked relocation.
- `was_near_before_disappearance(PersonID, ObjectID)` — a person was in recent proximity to an object prior to its disappearance, linking a candidate actor to a vanished item.

This representation deliberately exposes an intermediate, human-readable layer between raw perception and the final anomaly decision — a property general end-to-end learned VAD systems, including MLLM-prompted ones, do not provide in the same explicit form.

### 3.5 Logic-Based Reasoning

The extracted facts are asserted into a Prolog knowledge base and queried against a declarative rule set (`surveillance_rules.pl`) encoding theft-relevant patterns, including:

- **Core theft** (`theft`, `contact_theft`): a person near (or touching) a portable valuable that had been at rest and is now moving.
- **Theft by movement**: a resting object has been displaced from its origin after a person was near it.
- **Theft by disappearance**: a resting valuable vanishes inside the frame after a person was recently in proximity.
- **Theft by teleportation**: a resting valuable vanishes and re-appears far away.
- **Multiple objects**: a person near two or more resting valuables that are moving.
- **Vehicle-specific rules**: car theft (a previously parked car starts moving with a person near it) and break-in (a person in contact with a parked car).
- **Suspicious proximity**: a weak, graded signal for a person near a portable valuable.

Every rule is queried at every frame. Where a Prolog runtime (SWI-Prolog via PySwip) is unavailable, the system uses a Python engine that mirrors each rule; the two produce identical solutions on 400 randomly generated scenes covering every rule, and on the test set the number of disagreeing frames is reported (ablation A1). We treat the choice of reasoning backend as an explicit ablation axis (Section 4.6), since the two backends give identical decisions but differ in latency and in how directly rule provenance can be inspected.

### 3.6 Alerting and Confidence Scoring

Each rule carries a prior anomaly score fixed before any test data was examined (e.g. 0.90 for contact theft, 0.85 for theft, 0.80 for theft by disappearance, 0.20 for suspicious proximity); both reasoning backends use the same table. Pickpocket-style events (an object lost immediately after close proximity to a person) are scored by a multi-factor function: 0.30 for at least three recent proximity frames, 0.25 (or 0.15) if the last proximity was within 5 (or 10) frames of the object's last detection, 0.30 if the person is near a bag, and 0.15 if the person is moving, capped at 0.99. A data-calibrated alternative, fitted on training videos only, is evaluated as ablation A2.

---

## 4. Proposed Evaluation Protocol

### 4.1 Dataset and Ground Truth

We propose evaluating on the official UCF-Crime test split (290 videos: 140 abnormal, 150 normal; Tier 1 contains 44 abnormal theft-category videos — Burglary 13, Shoplifting 21, Robbery 5, Stealing 5 — and the 150 normal videos), using the dataset's official temporal annotation file, which provides per-video category labels and frame-index intervals for anomalous segments. This is the same test split and annotation source used by EventVAD and the great majority of prior VAD work, making cross-paper comparison of AUC-ROC values meaningful. We do not require the UCF-Crime training split, since neither our system nor EventVAD performs task-specific training on it.

### 4.2 Frame-Level Scoring

Per the standard protocol, each system must produce a continuous anomaly score for every frame of every test video, including frames with no fired detection. Our rule-based system produces discrete, momentary alerts; to make these compatible with frame-level AUC-ROC (which is computed against ground-truth *intervals*, often spanning several seconds), we propagate each fired alert's score C forward over a decay window, S(t) = C·max(0, 1 − (t − t₀)/W), taking the pointwise maximum where propagated alerts overlap; frames with no alert score 0. W = 30 frames (one second at 30 fps) was fixed before evaluation, and we report sensitivity to W, to a constant (non-decaying) window, and to an additional backward window as ablation A3.

### 4.3 Tier 1: Theft-Relevant Subset

Tier 1 restricts the test set to the categories **Burglary, Robbery, Shoplifting, Stealing**, and **Normal**. This is the primary evaluation for our central claim: that a specialized, lightweight, fully interpretable symbolic system can achieve AUC-ROC competitive with — or exceeding — a general-purpose training-free MLLM pipeline, within the domain the symbolic system was explicitly designed for, at a small fraction of the inference-time compute cost.

### 4.4 Tier 2: Full-Category Generalization Test

Tier 2 evaluates across all 13 UCF-Crime anomaly categories plus Normal, without filtering. We expect our system's recall to degrade substantially outside theft-relevant categories, since its rule base encodes no representation of, for example, physical violence or explosions. We present this not as a shortcoming to obscure but as the second half of the paper's core empirical claim: that domain specialization and interpretability can be obtained in exchange for an explicit, quantified loss of generality, and that this trade-off is favorable for deployments where the narrower domain is sufficient.

### 4.5 Metrics

- **Primary metric**: frame-level AUC-ROC, computed by concatenating scores and binary labels across all videos in the relevant tier, matching the protocol used by EventVAD and prior UCF-Crime work.
- **Secondary metric**: per-category AUC-ROC within each tier, to localize where performance is gained or lost rather than reporting only an aggregate figure.
- **Efficiency metrics**: parameter count, peak memory usage, and wall-clock processing time per video, for both systems, to substantiate the compute-cost contrast that motivates this work.

### 4.6 Baselines and Ablations

- **Primary baseline**: EventVAD. Its public implementation omits the graph-propagation module and the scoring prompts and does not load its optical-flow weights; we re-implemented the missing components from the paper's description (Appendix [X]) and run this re-implementation on the same 290-video test split under both tiers, reporting the published overall UCF-Crime AUC (82.03%) alongside.
- **Secondary baselines** (where feasible): additional theft-specific published methods with available code (e.g., pose-based shoplifting detectors), to situate our system relative to both the general-purpose VAD literature and the narrower theft-detection literature.
- **Internal ablations**: (i) Prolog reasoning vs. the Python rule engine on identical facts (AUC, disagreeing frames, latency); (ii) hand-set rule weights vs. weights fitted on a development subset of UCF-Crime training videos using video-level labels only; (iii) sensitivity to the decay window W, decay shape and backward window; (iv) YOLO confidence threshold (0.25 / 0.35 / 0.45); (v) per-rule analysis — AUC with each rule alone and with each rule removed.
- **Statistical reporting**: 95% confidence intervals from 1,000 video-level bootstrap resamples (anomalous and normal videos resampled separately), and paired bootstrap intervals for the AUC difference between systems.

---

## 5. Expected Contributions

1. A neuro-symbolic architecture for theft detection combining pretrained object detection with an explicit, declarative Prolog rule base, requiring no task-specific training data.
2. A frame-level scoring mechanism that renders discrete, rule-triggered symbolic alerts compatible with the standard interval-based AUC-ROC evaluation protocol used across the VAD literature.
3. A two-tier evaluation methodology that makes the specialization/generality trade-off between domain-specific symbolic systems and general-purpose training-free MLLM pipelines an explicit, measured quantity rather than an implicit limitation.
4. An efficiency comparison quantifying the computational cost gap between a lightweight object-detector-plus-rules pipeline and a multi-billion-parameter MLLM-based pipeline, relevant to real-world deployment on constrained hardware.

---

## 6. Limitations and Threats to Validity (to be resolved prior to final submission)

- Rule scores and the pickpocket function use fixed, hand-selected weights; a data-calibrated variant is reported as an ablation.
- Ownership is approximated by the *was_static* condition: a person retrieving their own bag after setting it down is indistinguishable from theft.
- The EventVAD comparison relies on a re-implementation of components missing from the public code; differences from the published figure are reported and discussed.
- Robbery and Stealing contain only five test videos each, so their per-category AUCs carry wide confidence intervals.
- The score-decay mechanism used to convert discrete alerts into frame-level scores (Section 4.2) is a necessary but non-standard adaptation not present in the original system design; its parameterization must be selected on a development split, not tuned against the test set, to avoid inflating reported AUC-ROC.
- Object detection was originally tuned informally against clean, close-range test footage; performance on UCF-Crime's often low-resolution, wide-angle CCTV footage has not yet been characterized and may require threshold re-tuning or a different detector variant.
- The Tier 1 category set (Burglary, Robbery, Shoplifting, Stealing) is drawn from UCF-Crime's existing taxonomy as the closest available proxy for "theft-relevant"; some videos within these categories may not center on the specific proximity/motion/disappearance patterns our rules target, which should be discussed qualitatively alongside the quantitative results.
- Reproduction of EventVAD's reported numbers depends on matching their exact test protocol, model checkpoint, and preprocessing; any deviation should be reported explicitly rather than presented as a like-for-like comparison.

---

## 7. Conclusion and Future Work

We have presented the design of a neuro-symbolic theft detection system built on pretrained object detection and explicit Prolog-based logical reasoning, and a two-tier evaluation protocol positioned against training-free general-purpose video anomaly detection, using EventVAD as the primary comparison point on the UCF-Crime benchmark. The protocol is designed to test a specific, falsifiable claim — that domain-specialized symbolic reasoning can match general-purpose MLLM-based anomaly detection within its target domain at substantially lower computational cost — while explicitly quantifying, rather than hiding, the generalization gap outside that domain. Future work, following execution of the protocol described here, includes reporting the resulting Tier 1 and Tier 2 AUC-ROC results, the internal ablations listed in Section 4.6, and a discussion of whether data-driven calibration of the confidence-scoring layer narrows or widens the gap to learned baselines.

---

## References

*[The following are working citations gathered during related-work research. Verify exact venue, year, page numbers, and author lists against the primary sources before submission — some bibliographic details below are approximate and must be confirmed, not copied as-is into a camera-ready version.]*

1. Sultani, W., Chen, C., & Shah, M. (2018). Real-world Anomaly Detection in Surveillance Videos. *CVPR*.
2. Shao et al. (2025). EventVAD: Training-Free Event-Aware Video Anomaly Detection. *ACM Multimedia*. Code: https://github.com/YihuaJerry/EventVAD
3. [RuleVM authors] (2024). A Lightweight Dual-Branch System for Weakly-Supervised Video Anomaly Detection on Consumer Edge Devices. *arXiv:2410.21991*.
4. [Shopformer authors], TeCSAR-UNCC. Shopformer: pose-sequence transformer for shoplifting detection; PoseLift benchmark. Code: https://github.com/TeCSAR-UNCC/Shopformer
5. [RetailS authors], TeCSAR-UNCC. RetailS: pose-based shoplifting detection for edge/IoT deployment. *IEEE Internet of Things Journal*. Code: https://github.com/TeCSAR-UNCC/RetailS
6. [Additional VAD survey and MIL-based baseline citations to be added.]

---

**Note on paper status**: This draft intentionally omits an Experiments/Results section. Section 4 specifies the evaluation methodology to be executed; once run, replace this note and Section 6's bracketed caveats with (a) a Results section reporting Tier 1 and Tier 2 AUC-ROC tables, (b) the ablation results outlined in Section 4.6, and (c) a Discussion section interpreting the specialization/generality trade-off in light of the actual numbers.
