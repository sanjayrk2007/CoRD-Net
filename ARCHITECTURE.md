# CoRD-Net
**Compartment-aware Relational Discrimination Network for 5-Class Kellgren–Lawrence Grading**

> This README exclusively documents the **model architecture** of CoRD-Net — a compartment-aware, ordinal-supervised deep network for 5-class (KL0–KL4) knee osteoarthritis grading from plain AP radiographs. It does not cover training, data, or evaluation protocols.

---

<style>
  /* Flowchart Viewer Styles */
  .mermaid-viewer {
    width: 100%;
    margin: 1.5rem 0;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    overflow: hidden;
    background-color: #ffffff;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.05);
    transition: box-shadow 0.2s ease, border-color 0.2s ease;
  }
  .mermaid-viewer:hover {
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08), 0 4px 6px -4px rgba(0, 0, 0, 0.08);
    border-color: #cbd5e1;
  }
  .mermaid-toolbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.75rem 1rem;
    background-color: #f8fafc;
    border-bottom: 1px solid #e2e8f0;
    user-select: none;
    -webkit-user-select: none;
  }
  .toolbar-title {
    font-size: 0.875rem;
    font-weight: 600;
    color: #334155;
  }
  .toolbar-buttons {
    display: flex;
    gap: 0.375rem;
  }
  .toolbar-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 2rem;
    height: 2rem;
    border-radius: 6px;
    border: 1px solid #e2e8f0;
    background-color: #ffffff;
    color: #64748b;
    cursor: pointer;
    transition: all 0.15s ease;
    padding: 0;
  }
  .toolbar-btn:hover {
    background-color: #f1f5f9;
    color: #0f172a;
    border-color: #cbd5e1;
  }
  .toolbar-btn:active {
    background-color: #e2e8f0;
  }
  .mermaid-viewport {
    height: 380px;
    overflow: hidden;
    cursor: grab;
    background-color: #fafafa;
    background-image: radial-gradient(#cbd5e1 1px, transparent 1px);
    background-size: 16px 16px;
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    user-select: none;
    -webkit-user-select: none;
  }
  .mermaid-viewport:active {
    cursor: grabbing;
  }
  .mermaid-canvas {
    transform-origin: center center;
    transition: transform 0.1s ease-out;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .mermaid-canvas svg {
    pointer-events: none !important;
  }
  
  /* Fullscreen Mode */
  .mermaid-viewer.fullscreen-mode {
    position: fixed;
    top: 0;
    left: 0;
    width: 100vw;
    height: 100vh;
    z-index: 99999;
    margin: 0;
    border-radius: 0;
    border: none;
    box-shadow: none;
  }
  .mermaid-viewer.fullscreen-mode .mermaid-viewport {
    height: calc(100vh - 53px);
  }
  
  /* Toggle Icons in Fullscreen */
  .mermaid-viewer.fullscreen-mode .icon-enter {
    display: none !important;
  }
  .mermaid-viewer.fullscreen-mode .icon-exit {
    display: inline-block !important;
  }
</style>

## 1. Architecture at a Glance

CoRD-Net processes a knee radiograph through **seven sequential stages**: automatic localization → dual-intensity feature stem → shared backbone → parallel global/compartment encoders → the novel **DRP relational block** → seven task-specific output heads → Grad-CAM explainability.

<div class="mermaid-viewer" id="viewer-1">
  <div class="mermaid-toolbar">
    <div class="toolbar-title">CoRD-Net Architecture Flowchart</div>
    <div class="toolbar-buttons">
      <button class="toolbar-btn btn-zoom-in" title="Zoom In" onclick="zoomMermaid('viewer-1', 0.15)">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="11" y1="8" x2="11" y2="14"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
      </button>
      <button class="toolbar-btn btn-zoom-out" title="Zoom Out" onclick="zoomMermaid('viewer-1', -0.15)">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
      </button>
      <button class="toolbar-btn btn-reset" title="Reset View" onclick="resetMermaid('viewer-1')">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"></path><path d="M21 3v5h-5"></path><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"></path><path d="M3 21v-5h5"></path></svg>
      </button>
      <button class="toolbar-btn btn-fullscreen" title="Toggle Fullscreen" onclick="toggleFullscreen('viewer-1')">
        <svg class="icon-enter" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"></path></svg>
        <svg class="icon-exit" style="display:none;" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 14h6v6m10-6h-6v6M4 10h6V4m10 6h-6V4"></path></svg>
      </button>
    </div>
  </div>
  <div class="mermaid-viewport">
    <div class="mermaid-canvas">

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'fontFamily': 'system-ui, -apple-system, sans-serif', 'fontSize': '13px', 'lineColor': '#64748b' }}}%%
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

    classDef input fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#14532d;
    classDef standard fill:#f8fafc,stroke:#cbd5e1,stroke-width:1.5px,color:#0f172a;
    classDef novel fill:#fff7ed,stroke:#ea580c,stroke-width:1.5px,color:#7c2d12;
    classDef output fill:#faf5ff,stroke:#9333ea,stroke-width:1.5px,color:#581c87;
    classDef decision fill:#fff1f2,stroke:#f43f5e,stroke-width:1.5px,color:#881337;
    classDef optional fill:#f0f9ff,stroke:#0284c7,stroke-width:1.5px,color:#0c4a6e;

    class A input;
    class B,C,D,E,F,G,L standard;
    class H decision;
    class I optional;
    class J novel;
    class K,M output;
```

</div>
  </div>
</div>

*The DRP block (Stage 5, highlighted) is CoRD-Net's novel contribution — see Section 3 for its internal steps.*

### 1.1 Block-Level Breakdowns

The four sub-diagrams below unpack what happens **inside** the blocks that carry the most internal structure. All other stages (Backbone, Explainability) are single-mechanism blocks already fully described by their one-line label in the main flowchart above.

**Stage 1 — Auto-Localization**

<div class="mermaid-viewer" id="viewer-2">
  <div class="mermaid-toolbar">
    <div class="toolbar-title">Stage 1 — Auto-Localization</div>
    <div class="toolbar-buttons">
      <button class="toolbar-btn btn-zoom-in" title="Zoom In" onclick="zoomMermaid('viewer-2', 0.15)">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="11" y1="8" x2="11" y2="14"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
      </button>
      <button class="toolbar-btn btn-zoom-out" title="Zoom Out" onclick="zoomMermaid('viewer-2', -0.15)">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
      </button>
      <button class="toolbar-btn btn-reset" title="Reset View" onclick="resetMermaid('viewer-2')">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"></path><path d="M21 3v5h-5"></path><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"></path><path d="M3 21v-5h5"></path></svg>
      </button>
      <button class="toolbar-btn btn-fullscreen" title="Toggle Fullscreen" onclick="toggleFullscreen('viewer-2')">
        <svg class="icon-enter" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"></path></svg>
        <svg class="icon-exit" style="display:none;" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 14h6v6m10-6h-6v6M4 10h6V4m10 6h-6V4"></path></svg>
      </button>
    </div>
  </div>
  <div class="mermaid-viewport">
    <div class="mermaid-canvas">

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'fontFamily': 'system-ui, -apple-system, sans-serif', 'fontSize': '13px', 'lineColor': '#64748b' }}}%%
graph TD
    R[Full AP Radiograph 512x512] --> C1[4-Layer CNN Feature Extractor]
    C1 --> S[Spatial Transformer Network - STN, fully differentiable, no manual crop]
    S --> O1[Global Whole-Knee Crop]
    S --> O2[Medial Compartment Crop]
    S --> O3[Lateral Compartment Crop]
    S --> O4[4x Osteophyte Corner ROI Patches]

    classDef input fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#14532d;
    classDef standard fill:#f8fafc,stroke:#cbd5e1,stroke-width:1.5px,color:#0f172a;
    classDef crop fill:#f0f9ff,stroke:#0284c7,stroke-width:1.5px,color:#0c4a6e;

    class R input;
    class C1,S standard;
    class O1,O2,O3,O4 crop;
```

</div>
  </div>
</div>

**Stage 2 — Dual-Intensity Stem**

<div class="mermaid-viewer" id="viewer-3">
  <div class="mermaid-toolbar">
    <div class="toolbar-title">Stage 2 — Dual-Intensity Stem</div>
    <div class="toolbar-buttons">
      <button class="toolbar-btn btn-zoom-in" title="Zoom In" onclick="zoomMermaid('viewer-3', 0.15)">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="11" y1="8" x2="11" y2="14"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
      </button>
      <button class="toolbar-btn btn-zoom-out" title="Zoom Out" onclick="zoomMermaid('viewer-3', -0.15)">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
      </button>
      <button class="toolbar-btn btn-reset" title="Reset View" onclick="resetMermaid('viewer-3')">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"></path><path d="M21 3v5h-5"></path><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"></path><path d="M3 21v-5h5"></path></svg>
      </button>
      <button class="toolbar-btn btn-fullscreen" title="Toggle Fullscreen" onclick="toggleFullscreen('viewer-3')">
        <svg class="icon-enter" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"></path></svg>
        <svg class="icon-exit" style="display:none;" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 14h6v6m10-6h-6v6M4 10h6V4m10 6h-6V4"></path></svg>
      </button>
    </div>
  </div>
  <div class="mermaid-viewport">
    <div class="mermaid-canvas">

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'fontFamily': 'system-ui, -apple-system, sans-serif', 'fontSize': '13px', 'lineColor': '#64748b' }}}%%
graph TD
    IMG[Localized Crop from Stage 1] --> BS[Branch S: Raw / CLAHE Intensity - subchondral bone, joint space]
    IMG --> BE[Branch E: Sobel + Laplacian Edges - osteophyte margins, plateau]
    BS --> FUS[Fusion: Stack into 2-Channel Input]
    BE --> FUS
    FUS --> STEM[7x7 Stem Convolution feeding Stage 3 Backbone]

    classDef input fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#14532d;
    classDef branch fill:#f0f9ff,stroke:#0284c7,stroke-width:1.5px,color:#0c4a6e;
    classDef standard fill:#f8fafc,stroke:#cbd5e1,stroke-width:1.5px,color:#0f172a;

    class IMG input;
    class BS,BE branch;
    class FUS,STEM standard;
```

</div>
  </div>
</div>

**Stage 5 — DRP Block (Novel Core)**

<div class="mermaid-viewer" id="viewer-4">
  <div class="mermaid-toolbar">
    <div class="toolbar-title">Stage 5 — DRP Block (Novel Core)</div>
    <div class="toolbar-buttons">
      <button class="toolbar-btn btn-zoom-in" title="Zoom In" onclick="zoomMermaid('viewer-4', 0.15)">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="11" y1="8" x2="11" y2="14"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
      </button>
      <button class="toolbar-btn btn-zoom-out" title="Zoom Out" onclick="zoomMermaid('viewer-4', -0.15)">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
      </button>
      <button class="toolbar-btn btn-reset" title="Reset View" onclick="resetMermaid('viewer-4')">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"></path><path d="M21 3v5h-5"></path><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"></path><path d="M3 21v-5h5"></path></svg>
      </button>
      <button class="toolbar-btn btn-fullscreen" title="Toggle Fullscreen" onclick="toggleFullscreen('viewer-4')">
        <svg class="icon-enter" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"></path></svg>
        <svg class="icon-exit" style="display:none;" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 14h6v6m10-6h-6v6M4 10h6V4m10 6h-6V4"></path></svg>
      </button>
    </div>
  </div>
  <div class="mermaid-viewport">
    <div class="mermaid-canvas">

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'fontFamily': 'system-ui, -apple-system, sans-serif', 'fontSize': '13px', 'lineColor': '#64748b' }}}%%
graph TD
    F1[Global + Compartment Features from Stage 4A/4B] --> N1[Step 1: Soft ROI Mask - learned sigmoid gate M = sigmoid conv F, no bounding box]
    N1 --> N2[Step 2: PGR - Prototype-Guided Routing, one learned prototype per KL grade, token to prototype attention]
    N2 --> N3[Step 3: RTC - Relational Token Comparison, medial vs lateral and femur vs tibia tokens, produces relation vector R]
    N3 --> N4[Step 4: Coupled DRP - combined similarity score alpha routes tokens into final pooled representation z]
    N4 --> OUT1[Pooled Representation z, feeds Stage 6 Output Heads]

    classDef input fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#14532d;
    classDef novel fill:#fff7ed,stroke:#ea580c,stroke-width:1.5px,color:#7c2d12;
    classDef output fill:#faf5ff,stroke:#9333ea,stroke-width:1.5px,color:#581c87;

    class F1 input;
    class N1,N2,N3,N4 novel;
    class OUT1 output;
```

</div>
  </div>
</div>

**Stage 6 — Multi-Output Heads**

<div class="mermaid-viewer" id="viewer-5">
  <div class="mermaid-toolbar">
    <div class="toolbar-title">Stage 6 — Multi-Output Heads</div>
    <div class="toolbar-buttons">
      <button class="toolbar-btn btn-zoom-in" title="Zoom In" onclick="zoomMermaid('viewer-5', 0.15)">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="11" y1="8" x2="11" y2="14"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
      </button>
      <button class="toolbar-btn btn-zoom-out" title="Zoom Out" onclick="zoomMermaid('viewer-5', -0.15)">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
      </button>
      <button class="toolbar-btn btn-reset" title="Reset View" onclick="resetMermaid('viewer-5')">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"></path><path d="M21 3v5h-5"></path><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"></path><path d="M3 21v-5h5"></path></svg>
      </button>
      <button class="toolbar-btn btn-fullscreen" title="Toggle Fullscreen" onclick="toggleFullscreen('viewer-5')">
        <svg class="icon-enter" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"></path></svg>
        <svg class="icon-exit" style="display:none;" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 14h6v6m10-6h-6v6M4 10h6V4m10 6h-6V4"></path></svg>
      </button>
    </div>
  </div>
  <div class="mermaid-viewport">
    <div class="mermaid-canvas">

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'fontFamily': 'system-ui, -apple-system, sans-serif', 'fontSize': '13px', 'lineColor': '#64748b' }}}%%
graph TD
    Z[Pooled DRP Representation z] --> H1[H1: Primary 5-Class KL Softmax]
    Z --> H2[H2: CORAL Ordinal Head]
    Z --> H3[H3: Metric Embedding - contrastive]
    Z --> H4[H4: Medial JSN Auxiliary Output]
    Z --> H5[H5: Lateral JSN Auxiliary Output]
    Z --> H6[H6: Osteophyte ROI Output x4]
    Z --> H7[H7: Uncertainty Score]

    classDef input fill:#f0fdf4,stroke:#16a34a,stroke-width:1.5px,color:#14532d;
    classDef output fill:#faf5ff,stroke:#9333ea,stroke-width:1.5px,color:#581c87;

    class Z input;
    class H1,H2,H3,H4,H5,H6,H7 output;
```

</div>
  </div>
</div>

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

<script>
  // State for each flowchart viewer
  const viewerStates = {};

  function getViewerState(id) {
    if (!viewerStates[id]) {
      viewerStates[id] = {
        zoom: 1.0,
        panX: 0,
        panY: 0,
        isDragging: false,
        startX: 0,
        startY: 0
      };
    }
    return viewerStates[id];
  }

  function updateTransform(id) {
    const viewer = document.getElementById(id);
    if (!viewer) return;
    const canvas = viewer.querySelector('.mermaid-canvas');
    if (!canvas) return;
    const state = getViewerState(id);
    canvas.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
  }

  function zoomMermaid(id, amount) {
    const state = getViewerState(id);
    state.zoom = Math.max(0.2, Math.min(4.0, state.zoom + amount));
    updateTransform(id);
  }

  function resetMermaid(id) {
    const state = getViewerState(id);
    state.zoom = 1.0;
    state.panX = 0;
    state.panY = 0;
    updateTransform(id);
  }

  function toggleFullscreen(id) {
    const viewer = document.getElementById(id);
    if (!viewer) return;
    viewer.classList.toggle('fullscreen-mode');
    
    // Reset view on toggle to prevent awkward alignment issues
    resetMermaid(id);
  }

  function initAllViewers() {
    document.querySelectorAll('.mermaid-viewer').forEach(viewer => {
      const id = viewer.id;
      if (viewer.dataset.initialized) return;
      viewer.dataset.initialized = 'true';
      
      const viewport = viewer.querySelector('.mermaid-viewport');
      const canvas = viewer.querySelector('.mermaid-canvas');
      const state = getViewerState(id);

      // Drag to pan handling
      viewport.addEventListener('mousedown', (e) => {
        if (e.target.closest('.toolbar-btn')) return;
        state.isDragging = true;
        viewport.style.cursor = 'grabbing';
        state.startX = e.clientX - state.panX;
        state.startY = e.clientY - state.panY;
        e.preventDefault();
      });

      document.addEventListener('mousemove', (e) => {
        if (!state.isDragging) return;
        state.panX = e.clientX - state.startX;
        state.panY = e.clientY - state.startY;
        updateTransform(id);
      });

      const stopDragging = () => {
        if (state.isDragging) {
          state.isDragging = false;
          viewport.style.cursor = 'grab';
        }
      };

      document.addEventListener('mouseup', stopDragging);
      viewport.addEventListener('mouseleave', stopDragging);

      // Mousewheel zoom centered on cursor
      viewport.addEventListener('wheel', (e) => {
        e.preventDefault();
        const zoomFactor = 0.05;
        const direction = e.deltaY < 0 ? 1 : -1;
        
        const rect = canvas.getBoundingClientRect();
        const mouseX = e.clientX - rect.left;
        const mouseY = e.clientY - rect.top;
        
        const oldZoom = state.zoom;
        state.zoom = Math.max(0.2, Math.min(4.0, state.zoom + direction * zoomFactor));
        
        const scaleChange = state.zoom - oldZoom;
        state.panX -= (mouseX / oldZoom) * scaleChange;
        state.panY -= (mouseY / oldZoom) * scaleChange;
        
        updateTransform(id);
      }, { passive: false });
    });
  }

  // Initialize on load or dynamic render
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initAllViewers);
  } else {
    initAllViewers();
  }

  // Escape key to close fullscreen
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      const activeFullscreen = document.querySelector('.mermaid-viewer.fullscreen-mode');
      if (activeFullscreen) {
        toggleFullscreen(activeFullscreen.id);
      }
    }
  });
</script>
