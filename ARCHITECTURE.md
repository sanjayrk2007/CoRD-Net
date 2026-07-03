# CoRD-Net
**Compartment-aware Relational Discrimination Network for 5-Class Kellgren–Lawrence Grading**

> This README exclusively documents the **model architecture** of CoRD-Net — a compartment-aware, ordinal-supervised deep network for 5-class (KL0–KL4) knee osteoarthritis grading from plain AP radiographs. It does not cover training, data, or evaluation protocols.

---

## 1. Architecture at a Glance

CoRD-Net processes a knee radiograph through **seven sequential stages**: automatic localization → dual-intensity feature stem → shared backbone → parallel global/compartment encoders → the novel **DRP relational block** → seven task-specific output heads → Grad-CAM explainability.

```mermaid
graph TD
    A[Input: Full AP Radiograph 512x512] --> B[Stage 1: Auto-Localization via Differentiable STN]
    B --> C[Global Crop + Medial Crop + Lateral Crop + 4 Osteophyte ROIs]
    C --> D[Stage 2: Dual-Intensity Stem - Intensity Branch + Edge Branch Fusion]
    D --> E[Stage 3: Shared Backbone - ConvNeXt-Tiny with Instance Normalization]
    E --> F[Stage 4A: Edge-Gated Global Encoder on Whole-Knee Crop]
    E --> G[Stage 4B: Compartment Branches - Shared-Weight EGRB on Medial and Lateral Patches]
    H{Lateral radiograph or age/sex/BMI metadata provided?}
    F --> H
    H -- Yes --> I[Optional Cross-Attention Fusion of Lateral View and Metadata]
    H -- No --> J[Stage 5: DRP Block]
    I --> J
    G --> J
    J --> K[Stage 6: Seven Multi-Task Output Heads - KL Grade, CORAL Ordinal, Embedding, Medial/Lateral JSN, Osteophyte ROI, Uncertainty]
    F --> L[Stage 7: Grad-CAM Explainability on Global and Compartment Branches]
    G --> L
    K --> M[Final Output: KL Grade 0-4 with Confidence, Uncertainty Flag, JSN Findings, Spatial Heatmap]
    L --> M

    classDef default fill:#fcfcfc,stroke:#555555,stroke-width:1px,color:#111111;
    classDef highlight fill:#f0f7ff,stroke:#0066cc,stroke-width:1.5px,color:#002266;
    class J highlight;
```

*The DRP block (Stage 5, highlighted) is CoRD-Net's novel contribution — see Section 3 for its internal steps.*

### 1.1 Block-Level Breakdowns

The four sub-diagrams below unpack what happens **inside** the blocks that carry the most internal structure. All other stages (Backbone, Explainability) are single-mechanism blocks already fully described by their one-line label in the main flowchart above.

**Stage 1 — Auto-Localization**

```mermaid
graph TD
    R[Full AP Radiograph 512x512] --> C1[4-Layer CNN Feature Extractor]
    C1 --> S[Spatial Transformer Network - STN, fully differentiable, no manual crop]
    S --> O1[Global Whole-Knee Crop]
    S --> O2[Medial Compartment Crop]
    S --> O3[Lateral Compartment Crop]
    S --> O4[4x Osteophyte Corner ROI Patches]

    classDef default fill:#fcfcfc,stroke:#555555,stroke-width:1px,color:#111111;
```

**Stage 2 — Dual-Intensity Stem**

```mermaid
graph TD
    IMG[Localized Crop from Stage 1] --> BS[Branch S: Raw / CLAHE Intensity - subchondral bone, joint space]
    IMG --> BE[Branch E: Sobel + Laplacian Edges - osteophyte margins, plateau]
    BS --> FUS[Fusion: Stack into 2-Channel Input]
    BE --> FUS
    FUS --> STEM[7x7 Stem Convolution feeding Stage 3 Backbone]

    classDef default fill:#fcfcfc,stroke:#555555,stroke-width:1px,color:#111111;
```

**Stage 5 — DRP Block (Novel Core)**

```mermaid
graph TD
    F1[Global + Compartment Features from Stage 4A/4B] --> N1[Step 1: Soft ROI Mask - learned sigmoid gate M = sigmoid conv F, no bounding box]
    N1 --> N2[Step 2: PGR - Prototype-Guided Routing, one learned prototype per KL grade, token to prototype attention]
    N2 --> N3[Step 3: RTC - Relational Token Comparison, medial vs lateral and femur vs tibia tokens, produces relation vector R]
    N3 --> N4[Step 4: Coupled DRP - combined similarity score alpha routes tokens into final pooled representation z]
    N4 --> OUT1[Pooled Representation z, feeds Stage 6 Output Heads]

    classDef default fill:#fcfcfc,stroke:#555555,stroke-width:1px,color:#111111;
    classDef highlight fill:#f0f7ff,stroke:#0066cc,stroke-width:1.5px,color:#002266;
    class N1,N2,N3,N4 highlight;
```

**Stage 6 — Multi-Output Heads**

```mermaid
graph TD
    Z[Pooled DRP Representation z] --> H1[H1: Primary 5-Class KL Softmax]
    Z --> H2[H2: CORAL Ordinal Head]
    Z --> H3[H3: Metric Embedding - contrastive]
    Z --> H4[H4: Medial JSN Auxiliary Output]
    Z --> H5[H5: Lateral JSN Auxiliary Output]
    Z --> H6[H6: Osteophyte ROI Output x4]
    Z --> H7[H7: Uncertainty Score]

    classDef default fill:#fcfcfc,stroke:#555555,stroke-width:1px,color:#111111;
```

---

## 2. Stage-by-Stage Reference

| Stage | Name | Function | Key Detail |
|---|---|---|---|
| 1 | Auto-Localization | Removes manual cropping | Differentiable STN + 4-layer CNN → global, medial, lateral crops + 4 osteophyte corner ROIs |
| 2 | Dual-Intensity Stem | Splits texture vs. edge information before encoding | Branch S (raw/CLAHE intensity) + Branch E (Sobel/Laplacian edges) fused into a 2-channel 7×7 stem convolution |
| 3 | Shared Backbone | Common feature extraction for all crops | ConvNeXt-Tiny (ImageNet pretrained) with Instance Normalization; emits C3 (H/8) and C4 (H/16) feature maps |
| 4A | Edge-Gated Global Encoder (EGRB) | Refines whole-knee features with edge-aware gating | Depthwise 3×3 + GELU main path, gated by a 4-orientation Sobel filter (0°/90°/45°/135°) |
| 4A (optional) | Lateral-view / Metadata branches | Multiview and minimal clinical-metadata fusion | Cross-attention fusion, MLP-gated when metadata is available |
| 4B | Compartment Branches | Separate medial/lateral disease modeling | Shared-weight EGRB applied independently to medial and lateral compartment patches |
| 5 | **DRP Block (novel)** | Compartment-relational grading — CoRD-Net's core contribution | Soft ROI Mask → Prototype-Guided Routing (PGR) → Relational Token Comparison (RTC) → Coupled DRP fusion |
| 6 | Multi-Output Heads | Simultaneous clinical predictions | 7 heads: primary KL (H1), CORAL ordinal (H2), metric embedding (H3), medial JSN (H4), lateral JSN (H5), osteophyte ROI ×4 (H6), uncertainty (H7) |
| 7 | Explainability | Spatial justification of predictions | Grad-CAM on global and compartment branches + osteophyte ROI activation maps |

---

## 3. The DRP Block — Novel Contribution

The **Differential Relational Prototype (DRP)** block is CoRD-Net's core novel component (not derived from any single reviewed paper). It has four steps:

1. **Soft ROI Mask** — a learned sigmoid mask `M = sigmoid(W₁ₓ₁ * F)` gates the feature map (`F' = F ⊗ M`) without requiring a hand-specified bounding box; the mask emerges purely from grade-level supervision.
2. **PGR (Prototype-Guided Routing)** — a set of learned prototypes `{p_g}`, one per KL grade, attend over image tokens and pool them into grade-conditioned descriptors `z_g`.
3. **RTC (Relational Token Comparison)** — medial-vs-lateral and femur-vs-tibia token comparisons are combined into a relation vector `R`, explicitly capturing compartment asymmetry.
4. **Coupled DRP** — a difference map masks tokens before a combined routing score `α_ic = sim(f_i, p_c) + β·sim(R, r_c)` produces the final pooled representation `z = Σ α_i,y · f_i`, fed to the output heads.

---

## 4. Provenance of Each Block

Per the accompanying architecture-evidence documentation, every block is classified by design origin:

| Status | Meaning | Example Blocks |
|---|---|---|
| **Paper-derived concept** | Directly grounded in a specific published KOA architecture | Shared backbone, multiview branch, primary KL head, osteophyte heads |
| **Gap-motivated synthesis** | Introduced to close a documented gap in the surveyed literature | Auto-localization, dual-intensity stem, instance normalization, edge-gated encoder, ordinal head, uncertainty output, restricted metadata branch |
| **Novel contribution** | Not previously described in any reviewed KOA paper | **DRP block** (prototype-guided routing + relational token comparison) |

---

## 5. Output Summary

CoRD-Net produces, per radiograph:
- **Primary KL grade** (0–4) with ordinal confidence
- **Uncertainty flag** for borderline cases
- **Medial and lateral JSN findings** (compartment-specific)
- **Osteophyte ROI findings** (4 regions)
- **Spatial heatmap** (Grad-CAM, global + compartment branches)

---

*Diagram and stage definitions reproduced from the CoRD-Net architecture specification. Reference list and per-block literature evidence are maintained separately in the project's architecture-evidence documentation and are intentionally omitted here to keep this README focused solely on the architecture.*
