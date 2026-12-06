"""Generate both VISTA PowerPoint presentations (.pptx) locally using python-pptx.

Outputs:
1. presentations/VISTA_Academic_Evaluation_PPT.pptx
   Covers: Problem Identification & Objectives, Literature Review, Research Gaps,
   Methodology / Proposed Approach, Implementation & Results, Conclusion & Future Work.
2. presentations/VISTA_Technical_DeepDive_PPT.pptx
   Complete beginner-to-senior technical guide covering every model, web integration,
   Apple Silicon MPS engineering, and every file in backend/ and frontend/.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "presentations"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


class Theme:
    def __init__(
        self,
        bg: RGBColor,
        header_bg: RGBColor,
        card_bg: RGBColor,
        card_border: RGBColor,
        title_fg: RGBColor,
        body_fg: RGBColor,
        muted_fg: RGBColor,
        accent: RGBColor,
        accent2: RGBColor,
        table_alt: RGBColor,
    ) -> None:
        self.bg = bg
        self.header_bg = header_bg
        self.card_bg = card_bg
        self.card_border = card_border
        self.title_fg = title_fg
        self.body_fg = body_fg
        self.muted_fg = muted_fg
        self.accent = accent
        self.accent2 = accent2
        self.table_alt = table_alt


ACADEMIC_THEME = Theme(
    bg=RGBColor(248, 250, 252),
    header_bg=RGBColor(15, 23, 42),
    card_bg=RGBColor(255, 255, 255),
    card_border=RGBColor(203, 213, 225),
    title_fg=RGBColor(255, 255, 255),
    body_fg=RGBColor(30, 41, 59),
    muted_fg=RGBColor(100, 116, 139),
    accent=RGBColor(2, 132, 199),
    accent2=RGBColor(5, 150, 105),
    table_alt=RGBColor(241, 245, 249),
)

DARK_TECH_THEME = Theme(
    bg=RGBColor(11, 15, 25),
    header_bg=RGBColor(17, 24, 39),
    card_bg=RGBColor(20, 27, 42),
    card_border=RGBColor(44, 56, 78),
    title_fg=RGBColor(241, 245, 249),
    body_fg=RGBColor(226, 232, 240),
    muted_fg=RGBColor(148, 163, 184),
    accent=RGBColor(56, 189, 248),
    accent2=RGBColor(52, 211, 153),
    table_alt=RGBColor(25, 34, 52),
)


def _new_prs() -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def _set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_notes(slide, text: str) -> None:
    notes = slide.notes_slide.notes_text_frame
    notes.text = text


def _add_title_slide(
    prs: Presentation,
    theme: Theme,
    kicker: str,
    title: str,
    subtitle: str,
    footer: str,
    notes: str,
) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, theme.header_bg)

    # Top accent stripe
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(0.14))
    bar.fill.solid()
    bar.fill.fore_color.rgb = theme.accent
    bar.line.fill.background()

    # Kicker pill
    k_box = slide.shapes.add_textbox(Inches(0.9), Inches(1.55), Inches(11.5), Inches(0.45))
    tf_k = k_box.text_frame
    tf_k.word_wrap = True
    p_k = tf_k.paragraphs[0]
    p_k.text = kicker.upper()
    p_k.font.size = Pt(13)
    p_k.font.bold = True
    p_k.font.color.rgb = theme.accent

    # Main Title
    t_box = slide.shapes.add_textbox(Inches(0.9), Inches(2.1), Inches(11.5), Inches(1.8))
    tf_t = t_box.text_frame
    tf_t.word_wrap = True
    p_t = tf_t.paragraphs[0]
    p_t.text = title
    p_t.font.size = Pt(36)
    p_t.font.bold = True
    p_t.font.color.rgb = RGBColor(255, 255, 255)

    # Subtitle
    s_box = slide.shapes.add_textbox(Inches(0.9), Inches(4.05), Inches(11.2), Inches(1.4))
    tf_s = s_box.text_frame
    tf_s.word_wrap = True
    p_s = tf_s.paragraphs[0]
    p_s.text = subtitle
    p_s.font.size = Pt(17)
    p_s.font.color.rgb = RGBColor(203, 213, 225)

    # Bottom metadata band
    f_box = slide.shapes.add_textbox(Inches(0.9), Inches(6.25), Inches(11.5), Inches(0.6))
    tf_f = f_box.text_frame
    tf_f.word_wrap = True
    p_f = tf_f.paragraphs[0]
    p_f.text = footer
    p_f.font.size = Pt(12)
    p_f.font.color.rgb = RGBColor(148, 163, 184)

    _add_notes(slide, notes)


def _add_content_slide(
    prs: Presentation,
    theme: Theme,
    section_tag: str,
    title: str,
    slide_num: int,
    notes: str,
):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, theme.bg)

    # Header bar
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_W, Inches(1.05))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = theme.header_bg
    hdr.line.fill.background()

    # Accent underline
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.05), SLIDE_W, Inches(0.05))
    line.fill.solid()
    line.fill.fore_color.rgb = theme.accent
    line.line.fill.background()

    # Section tag
    tag_box = slide.shapes.add_textbox(Inches(0.6), Inches(0.14), Inches(9.5), Inches(0.3))
    p_tag = tag_box.text_frame.paragraphs[0]
    p_tag.text = section_tag.upper()
    p_tag.font.size = Pt(10)
    p_tag.font.bold = True
    p_tag.font.color.rgb = theme.accent

    # Slide title
    title_box = slide.shapes.add_textbox(Inches(0.6), Inches(0.4), Inches(11.6), Inches(0.55))
    p_title = title_box.text_frame.paragraphs[0]
    p_title.text = title
    p_title.font.size = Pt(22)
    p_title.font.bold = True
    p_title.font.color.rgb = RGBColor(255, 255, 255)

    # Footer
    foot_box = slide.shapes.add_textbox(Inches(0.6), Inches(7.12), Inches(12.1), Inches(0.3))
    p_foot = foot_box.text_frame.paragraphs[0]
    p_foot.text = f"VISTA — Video Intelligence, Segmentation & Tracking Application   |   Slide {slide_num}"
    p_foot.font.size = Pt(9.5)
    p_foot.font.color.rgb = theme.muted_fg
    p_foot.alignment = PP_ALIGN.RIGHT

    _add_notes(slide, notes)
    return slide


def _add_card(
    slide,
    theme: Theme,
    left: float,
    top: float,
    width: float,
    height: float,
    heading: str,
    bullets: list[str],
    accent_color: RGBColor | None = None,
    font_pt: float = 11.5,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = theme.card_bg
    card.line.color.rgb = theme.card_border
    card.line.width = Pt(1)

    # Left accent bar
    stripe = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(left),
        Inches(top + 0.12),
        Inches(0.07),
        Inches(height - 0.24),
    )
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent_color or theme.accent
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(
        Inches(left + 0.2),
        Inches(top + 0.14),
        Inches(width - 0.34),
        Inches(height - 0.24),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP

    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.size = Pt(font_pt + 2)
    p0.font.bold = True
    p0.font.color.rgb = accent_color or theme.accent
    p0.space_after = Pt(5)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.size = Pt(font_pt)
        p.font.color.rgb = theme.body_fg
        p.space_after = Pt(4)


def _add_table(
    slide,
    theme: Theme,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    font_pt: float = 10.5,
) -> None:
    n_rows = len(rows) + 1
    n_cols = len(headers)
    table_shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = table_shape.table

    if col_widths:
        for idx, cw in enumerate(col_widths):
            table.columns[idx].width = Inches(cw)

    # Header row
    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = theme.header_bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h_text
        p.font.size = Pt(font_pt)
        p.font.bold = True
        p.font.color.rgb = RGBColor(255, 255, 255)

    # Data rows
    for r_idx, row in enumerate(rows, start=1):
        bg = theme.card_bg if r_idx % 2 == 1 else theme.table_alt
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size = Pt(font_pt - 0.5)
            p.font.color.rgb = theme.body_fg
            if c_idx == 0:
                p.font.bold = True


# ==============================================================================
# PPT 1: ACADEMIC EVALUATION PRESENTATION
# ==============================================================================
def build_academic_ppt(out_path: Path) -> None:
    prs = _new_prs()
    t = ACADEMIC_THEME

    # Slide 1: Title
    _add_title_slide(
        prs,
        t,
        kicker="Project Presentation  |  Computer Vision & Video Intelligence",
        title="VISTA: Video Intelligence, Segmentation & Tracking Application",
        subtitle=(
            "Combining Promptable Video Segmentation (SAM 2) with Text-Guided Detection, "
            "Memory-Augmented Re-Identification, and Relative 3D Trajectory Estimation on Apple Silicon"
        ),
        footer="Local-First Inference Platform  |  Next.js · FastAPI · PyTorch MPS · SAM 2 · Grounding DINO · ByteTrack · DINOv2 · Depth Anything V2",
        notes=(
            "Introduce VISTA: a local-first browser workspace transforming a Colab tracking prototype "
            "into an end-to-end interactive segmentation, re-identification, and relative 3D tracking system."
        ),
    )

    # Slide 2: Problem Identification
    s2 = _add_content_slide(
        prs,
        t,
        "1. Problem Identification & Objectives",
        "Problem Identification: Challenges in Multi-Object Video Tracking",
        2,
        notes="Explain the core challenges observed in multi-object video tracking and why naive trackers fail.",
    )
    _add_card(
        s2,
        t,
        0.6,
        1.35,
        5.95,
        2.6,
        "Identity Fragmentation & Occlusion Loss",
        [
            "Short-term motion trackers (e.g., IoU/Kalman) drop or swap IDs when objects cross paths or become occluded.",
            "Reused local tracker IDs silently corrupt persistent global trajectories if not appearance-verified.",
            "Visually similar targets (e.g., players, sheep) trigger false identity merges without multi-frame confirmation.",
        ],
    )
    _add_card(
        s2,
        t,
        6.78,
        1.35,
        5.95,
        2.6,
        "Box-Only Tracking vs. Pixel Boundaries",
        [
            "Zero-shot detectors produce coarse rectangular bounding boxes containing background pixels.",
            "Sampling monocular depth inside rectangular corners skews 3D position estimates toward background walls.",
            "Users lack an interactive way to click, refine, or correct masks across frames.",
        ],
        accent_color=t.accent2,
    )
    _add_card(
        s2,
        t,
        0.6,
        4.18,
        12.13,
        2.65,
        "Deployment & Hardware Barriers on Consumer Edge Hardware",
        [
            "Existing research prototypes rely on cloud GPUs (Google Colab + CUDA) with non-persistent /content/ storage.",
            "Running multiple large foundation models concurrently exceeds 8 GB Apple Silicon Unified Memory.",
            "PyTorch MPS exhibits silent stride, dtype, and memory-pool differences vs. CUDA that break off-the-shelf video predictors.",
        ],
    )

    # Slide 3: Objectives
    s3 = _add_content_slide(
        prs,
        t,
        "1. Problem Identification & Objectives",
        "Project Objectives",
        3,
        notes="Walk through the 6 concrete objectives designed to solve the identified problems.",
    )
    _add_card(
        s3,
        t,
        0.6,
        1.35,
        5.95,
        2.65,
        "Objective 1–3: Interactive & Automated Perception",
        [
            "Obj 1 — Interactive Pixel Segmentation: Integrate SAM 2 for point (+/-), box, and mask prompts with bidirectional propagation.",
            "Obj 2 — Text-Prompted Discovery: Combine Grounding DINO candidate selection with SAM 2 segmentation.",
            "Obj 3 — Decoupled Identity Registry: Explicitly separate global_id, sam2_obj_id, and bytetrack_id.",
        ],
    )
    _add_card(
        s3,
        t,
        6.78,
        1.35,
        5.95,
        2.65,
        "Objective 4–6: Re-ID, 3D Depth & Local Product",
        [
            "Obj 4 — Occlusion Recovery: Combine DINOv2 appearance embeddings with spatial/motion gating and confirmation.",
            "Obj 5 — Efficient 3D Estimation: Run Depth Anything V2 Small strictly once per frame inside SAM 2 masks.",
            "Obj 6 — Local-First Web App: Build an Apple M1 MPS workspace with SQLite persistence and multi-format export.",
        ],
        accent_color=t.accent2,
    )
    _add_card(
        s3,
        t,
        0.6,
        4.22,
        12.13,
        2.55,
        "Strict Engineering Constraints",
        [
            "Inference-Only Execution: Zero training, zero fine-tuning, zero LoRA/backpropagation (100% pretrained models in eval/inference mode).",
            "Cost & Privacy: 100% free open-source stack running locally without cloud APIs, Redis, or Docker.",
            "Truthful 3D Labeling: Explicitly mark uncalibrated monocular depth coordinates as relative estimates (is_calibrated_metric = false).",
        ],
    )

    # Slide 4: Literature Review
    s4 = _add_content_slide(
        prs,
        t,
        "2. Literature Review",
        "Literature Review: Foundational Vision & Tracking Models",
        4,
        notes="Compare the 5 foundational papers/models integrated into VISTA and explain each model's role.",
    )
    _add_table(
        s4,
        t,
        0.6,
        1.35,
        12.13,
        5.4,
        ["Model / Method", "Core Mechanism", "Strength", "Limitation Addressed in VISTA"],
        [
            [
                "Grounding DINO\n(Liu et al., 2023)",
                "Dual-encoder text-image fusion with cross-modality decoder for open-set detection.",
                "Finds arbitrary objects from natural-language prompts without class retraining.",
                "Outputs boxes only, not pixel masks; ~0.12 FPS on M1 so best paired with propagation.",
            ],
            [
                "ByteTrack\n(Zhang et al., 2022)",
                "Kalman motion prediction + two-stage association using high & low confidence boxes.",
                "Fast frame-to-frame linking; handles brief detection drops.",
                "Lacks appearance features; drops/reuses local IDs across longer occlusions.",
            ],
            [
                "DINOv2\n(Oquab et al., 2023)",
                "Self-supervised ViT producing discriminative 384-d CLS visual embeddings.",
                "Strong instance-level appearance matching across viewpoint/lighting shifts.",
                "Cannot localize objects alone; needs spatial/motion gating to separate look-alikes.",
            ],
            [
                "SAM 2\n(Ravi et al., 2024)",
                "Streaming memory-attention transformer propagating prompts across video frames.",
                "Sharp pixel masks and interactive +/- point refinement.",
                "Does not understand free-form text prompts; exhibits PyTorch MPS bugs out-of-the-box.",
            ],
            [
                "Depth Anything V2\n(Yang et al., 2024)",
                "DINOv2-backbone monocular depth trained on synthetic + pseudo-labeled data.",
                "Clean relative depth boundaries at interactive speeds (1.60 FPS on M1 MPS).",
                "Outputs uncalibrated inverse depth; naive pipelines re-run it N times per object.",
            ],
        ],
        col_widths=[2.2, 3.4, 3.1, 3.43],
        font_pt=10.5,
    )

    # Slide 5: Research Gaps
    s5 = _add_content_slide(
        prs,
        t,
        "3. Research Gaps",
        "Research Gaps: Literature & Baseline Prototype Audit",
        5,
        notes="Detail the concrete gaps found both across literature and directly in 3D_Tracker_Advanced.py.",
    )
    _add_table(
        s5,
        t,
        0.6,
        1.35,
        12.13,
        5.4,
        ["Gap / Audit Finding", "Observed Failure in Baseline Code", "VISTA Architectural Resolution"],
        [
            [
                "Gap 1: Redundant Per-Object Depth",
                "estimate_relative_3d() ran depth_estimator(image) inside the per-object loop (Nx redundant work).",
                "Compute Depth Anything V2 strictly ONCE per frame and reuse across all objects.",
            ],
            [
                "Gap 2: Uncalibrated uint8 Depth Drift",
                "Read HF pipeline uint8 [0..255] depth image stretched per frame + raw bbox corner bleed.",
                "Use raw float predicted_depth tensor & sample median depth inside SAM 2 object masks.",
            ],
            [
                "Gap 3: Fragile ID & Class Mappings",
                "Hardcoded class_map mapped 'sheep' to 'object'; local_to_global was never invalidated on gaps.",
                "DynamicClassMapper + ObjectRegistry decoupling global_id, sam2_obj_id, & bytetrack_id.",
            ],
            [
                "Gap 4: Unconfirmed / Short Memory",
                "REID_CONFIRM_FRAMES was unused dead code; tracks deleted permanently after 90 frames.",
                "Multi-factor re-ID (appearance + motion + margin + hits) + ACTIVE -> LOST -> DORMANT pool.",
            ],
            [
                "Gap 5: No Interactive Masking / MPS",
                "Notebook lacked SAM 2 masks, web UI, persistence, and failed silently on Apple Silicon MPS.",
                "Full Next.js + FastAPI workspace + 4 PyTorch MPS patches + staged 8 GB model manager.",
            ],
        ],
        col_widths=[2.7, 4.7, 4.73],
        font_pt=10.5,
    )

    # Slide 6: Methodology - System Architecture
    s6 = _add_content_slide(
        prs,
        t,
        "4. Methodology / Proposed Approach",
        "Proposed Approach: Staged Local-First Architecture",
        6,
        notes="Explain how the frontend, FastAPI backend, ObjectRegistry, and 3-stage pipeline fit within 8 GB unified memory.",
    )
    _add_card(
        s6,
        t,
        0.6,
        1.35,
        5.95,
        2.6,
        "1. Client-Server Web Layer",
        [
            "Frontend (Next.js 15 + TypeScript + HTML5 Canvas): Invertible canvasToFrame() maps browser clicks accurately past letterboxing, zoom, and pan.",
            "Backend (FastAPI + SSE): Asynchronous inference_guard() prevents concurrent OOM; JobManager streams live progress & supports cooperative cancellation.",
        ],
    )
    _add_card(
        s6,
        t,
        6.78,
        1.35,
        5.95,
        2.6,
        "2. Persistence & Identity Layer",
        [
            "SQLite WAL (vista.db): Stores projects, objects, prompt history, per-frame observations, and jobs.",
            "Filesystem Cache: Stores JPEG frames (%06d.jpg), lossless PNG masks, .npy embeddings, and H.264 exports.",
            "ObjectRegistry: Guarantees 1-to-1 frame exclusion so one global_id never binds two objects.",
        ],
        accent_color=t.accent2,
    )
    _add_card(
        s6,
        t,
        0.6,
        4.18,
        12.13,
        2.6,
        "3. Memory-Safe Staged Pipeline (Designed for 8 GB Apple Silicon M1)",
        [
            "Stage 1 — Detection & Memory Tracking: Load Grounding DINO + DINOv2 -> ByteTrack + TrackMemoryBank -> Save .npy embeddings -> Unload Stage 1.",
            "Stage 2 — Mask Refinement: Load SAM 2 -> Seed confirmed global boxes on first observed frame -> Propagate forward & backward -> Unload SAM 2.",
            "Stage 3 — 3D Spatial Depth: Load Depth Anything V2 Small -> Compute 1 depth map per frame -> Sample mask interior median -> Store (rel_x, rel_y, rel_z).",
        ],
    )

    # Slide 7: Methodology - Re-ID & 3D Math
    s7 = _add_content_slide(
        prs,
        t,
        "4. Methodology / Proposed Approach",
        "Re-Identification Scoring & Relative 3D Projection",
        7,
        notes="Explain the mathematical formulation for TrackMemoryBank re-ID and pinhole 3D estimation.",
    )
    _add_card(
        s7,
        t,
        0.6,
        1.35,
        5.95,
        5.4,
        "Two-Pass Association & Multi-Factor Re-ID",
        [
            "Pass 1 (Active Retention): Verify ByteTrack local_id gap <= 5 frames and class consistency; reserve active global_ids first to prevent collisions.",
            "Pass 2 (Re-Identification): Score LOST/DORMANT tracks of the same class within spatial gate & scale ratio [0.25, 4.0]:",
            "Score = 0.72 * CosSim(DINOv2) + 0.20 * SpatialMotion + 0.08 * AgeDecay",
            "Margin Guard: Reject ambiguous matches if (best_score - second_score) < 0.05.",
            "Confirmation: Borderline matches require confirm_frames = 2 consecutive hits; high-confidence matches (>= 0.90) recover immediately.",
            "Non-Destructive Memory: Unseen tracks move ACTIVE -> LOST -> DORMANT instead of deleting at 90 frames.",
        ],
    )
    _add_card(
        s7,
        t,
        6.78,
        1.35,
        5.95,
        5.4,
        "Once-Per-Frame Mask-Interior 3D Estimation",
        [
            "Single Forward Pass: Run Depth Anything V2 Small once per frame on RGB image; resize predicted_depth to (H, W).",
            "Consistent Depth Conversion: Map relative disparity d to positive relative distance z_rel = 10.0 / max(d, 0.1).",
            "Mask-Interior Median: Sample median(z_rel) strictly over SAM 2 foreground pixels (fallback to bbox if no mask), eliminating background wall bleed.",
            "Camera-Space Projection (Placeholder Intrinsics fx = fy = W, cx = W/2, cy = H/2):",
            "X_rel = (u - cx) * z_rel / fx,   Y_rel = (v - cy) * z_rel / fy,   Z_rel = z_rel",
            "Explicitly flagged is_calibrated_metric = false across API, UI, and exports.",
        ],
        accent_color=t.accent2,
    )

    # Slide 8: Implementation Overview
    s8 = _add_content_slide(
        prs,
        t,
        "5. Implementation and Results",
        "Implementation: Stack & Apple Silicon MPS Engineering",
        8,
        notes="Highlight the concrete engineering implementation and the 4 PyTorch MPS bugs solved.",
    )
    _add_card(
        s8,
        t,
        0.6,
        1.35,
        5.95,
        2.6,
        "Full-Stack Workspace Modules",
        [
            "Backend: FastAPI 0.115, PyTorch 2.7.1, SAM 2 1.1.0, Transformers 4.57.6, Trackers 2.4.0, OpenCV 4.11, SQLite WAL.",
            "Frontend: Next.js 15, React 19, TypeScript, Tailwind CSS, Lucide Icons (Dashboard, 4-panel Workspace, Export Modal).",
        ],
    )
    _add_card(
        s8,
        t,
        6.78,
        1.35,
        5.95,
        2.6,
        "Interactive & Export Capabilities",
        [
            "Click (+/-), drag box, text candidate picker, forward/backward propagation, mid-video corrections, inline renaming.",
            "6-artifact export: H.264 annotated.mp4 (ffmpeg), masks.zip, trajectories.csv, objects_metadata.json, trajectories_3d.json, project_metadata.json.",
        ],
        accent_color=t.accent2,
    )
    _add_card(
        s8,
        t,
        0.6,
        4.18,
        12.13,
        2.6,
        "Four PyTorch MPS Runtime Bugs Discovered & Patched in SAM2Engine",
        [
            "1. Hiera Stride Bug: torch.unbind(qkv, 2) passed non-contiguous views to MaxPool2d on MPS (IoU 0.032) -> patched .contiguous() in do_pool (IoU -> 0.980).",
            "2. State Offload Race: offload_state_to_cpu=True caused non-blocking MPS-to-CPU reads before kernel completion -> kept state on MPS with frame offload.",
            "3. Mixed-Dtype Attention: sam2 stored bfloat16 maskmem_features alongside float32 queries -> aligned k/v dtypes before SDPA.",
            "4. Attention Memory OOM: Chunked 4096-token MPS SDPA queries into 1024-token slices (4x lower attention memory, 3.8x faster suite).",
        ],
    )

    # Slide 9: Results & Benchmarks
    s9 = _add_content_slide(
        prs,
        t,
        "5. Implementation and Results",
        "Results: Verified Tests & Apple Silicon M1 Benchmarks",
        9,
        notes="Present only directly observed test and benchmark results from Apple M1 MPS.",
    )
    _add_table(
        s9,
        t,
        0.6,
        1.35,
        12.13,
        3.55,
        ["Benchmark / Pipeline Stage (480x320, 20 Frames, Apple M1 8 GB MPS)", "Load Time", "Run Time", "Throughput", "Peak RSS / MPS"],
        [
            ["Frame Extraction (OpenCV JPEG Cache)", "—", "0.029 s", "689.7 FPS", "—"],
            ["Grounding DINO Base (IDEA-Research)", "7.054 s", "172.041 s", "0.12 FPS", "512.8 MB / 3.54 GB"],
            ["ByteTrack + DINOv2 Small + TrackMemoryBank", "1.013 s", "2.241 s", "8.92 FPS", "512.8 MB / 3.54 GB"],
            ["SAM 2.1 Hiera Tiny Propagation (Fwd + Bwd)", "0.621 s", "186.789 s", "0.11 FPS", "1058.3 MB / 7.70 GB"],
            ["Depth Anything V2 Small (1 map / frame)", "2.377 s", "12.535 s", "1.60 FPS", "1058.3 MB / 7.33 GB"],
            ["Full 6-Artifact Export (incl. H.264 ffmpeg)", "—", "1.943 s", "—", "—"],
        ],
        col_widths=[4.93, 1.4, 1.5, 1.6, 2.7],
        font_pt=10.0,
    )
    _add_card(
        s9,
        t,
        0.6,
        5.1,
        12.13,
        1.7,
        "Automated Verification & Segmentation Accuracy (Measured)",
        [
            "SAM 2 Standalone MPS Accuracy: Point prompt Circle IoU = 0.980 | Box prompt Rect IoU = 0.964 (with zero warnings).",
            "Full Automated Test Suites: 10 / 10 backend pytest tests PASSED in 89.22s on M1 MPS; 2 / 2 frontend coordinate tests PASSED; next build clean.",
            "Occlusion Test Clip (20 frames, 2 objects): 40/40 expected observations captured (100% coverage) with 6 export artifacts verified.",
        ],
        accent_color=t.accent2,
        font_pt=10.5,
    )

    # Slide 10: Conclusion & Future Work
    s10 = _add_content_slide(
        prs,
        t,
        "6. Conclusion and Future Work",
        "Conclusion & Future Work",
        10,
        notes="Summarize achievements, honest limitations, and concrete future research directions.",
    )
    _add_card(
        s10,
        t,
        0.6,
        1.35,
        5.95,
        5.4,
        "Conclusion",
        [
            "Successfully unified SAM 2 pixel segmentation with Grounding DINO, ByteTrack, DINOv2, TrackMemoryBank, and Depth Anything V2 Small.",
            "Eliminated critical research prototype flaws: redundant per-object depth, hardcoded class drops, ID collisions, and stale local-to-global mappings.",
            "Delivered a local-first, zero-cost, persistent browser studio running natively on an 8 GB Apple Silicon M1 via MPS.",
            "Resolved 4 genuine PyTorch MPS compatibility & OOM issues in SAM 2, making multi-object video segmentation reliable on consumer Mac hardware.",
        ],
    )
    _add_card(
        s10,
        t,
        6.78,
        1.35,
        5.95,
        5.4,
        "Future Work",
        [
            "Metric 3D Calibration: Integrate camera intrinsic/extrinsic calibration or known-object scale anchors to upgrade relative Z~ to metric meters.",
            "Real-Time Zero-Shot Detection: Evaluate lighter open-set detectors (e.g., YOLO-World / NanoOWL / CoreML export) to raise detection throughput beyond 0.12 FPS.",
            "Standard Benchmark Evaluation: Compute MOTA, IDF1, and HOTA metrics against ground-truth annotated datasets (e.g., basketball & sheep clips).",
            "Multi-Camera Memory Bank: Share DINOv2 + spatial embeddings across synchronized camera views.",
        ],
        accent_color=t.accent2,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))


# ==============================================================================
# PPT 2: COMPLETE ZERO-TO-HERO TECHNICAL DEEP-DIVE
# ==============================================================================
def build_technical_deepdive_ppt(out_path: Path) -> None:
    prs = _new_prs()
    t = DARK_TECH_THEME

    # Slide 1: Title
    _add_title_slide(
        prs,
        t,
        kicker="Complete Technical Architecture & Code Walkthrough",
        title="Inside VISTA: How Every Model, API, Canvas & File Works",
        subtitle=(
            "A zero-prerequisite engineering guide explaining the complete system end-to-end: "
            "from browser mouse clicks and Apple M1 GPU memory to every backend and frontend file."
        ),
        footer="Tech Stack: Next.js 15 · React 19 · TypeScript · FastAPI · SQLite WAL · PyTorch MPS · SAM 2 · Grounding DINO · ByteTrack · DINOv2 · Depth Anything V2",
        notes="Opening slide: sets the promise that anyone reading this deck understands the entire codebase.",
    )

    # Slide 2: Big Picture Mental Model
    s2 = _add_content_slide(
        prs,
        t,
        "Part 1 — The Big Picture",
        "What VISTA Does & The Two-Process Architecture",
        2,
        notes="Explain the 2 processes (Next.js on 3000, FastAPI on 8000) and why they are separated.",
    )
    _add_card(
        s2,
        t,
        0.6,
        1.35,
        5.95,
        2.6,
        "Process 1: Frontend UI (Next.js on Port 3000)",
        [
            "Runs in your web browser (Chrome / Safari).",
            "Displays the Dashboard, video frames, colored segmentation masks, object sidebar, trajectory charts, and timeline.",
            "Never runs AI models itself—it converts user clicks into exact video pixel coordinates and sends JSON requests to Python.",
        ],
    )
    _add_card(
        s2,
        t,
        6.78,
        1.35,
        5.95,
        2.6,
        "Process 2: Backend API & AI Engine (FastAPI on Port 8000)",
        [
            "Runs Python 3.11 + PyTorch on your Apple M1 GPU (MPS).",
            "Decodes uploaded videos into cached JPEG frames, executes the 5 vision models, and saves results to SQLite + disk.",
            "Streams live frame-by-frame progress back to the browser using Server-Sent Events (SSE).",
        ],
        accent_color=t.accent2,
    )
    _add_card(
        s2,
        t,
        0.6,
        4.18,
        12.13,
        2.6,
        "Core Design Rule: Local-First, Persistence-Backed, Inference-Only",
        [
            "No Cloud / Zero Cost: All weights live in checkpoints/ and ~/.cache/huggingface; all projects live in data/vista.db + data/projects/<id>/.",
            "No Heavy Video in RAM: Videos are decoded to frames/%06d.jpg on disk and masks are compressed binary PNGs—never holding whole videos in memory.",
            "No Model Training: Every neural network runs strictly with model.eval() and torch.inference_mode().",
        ],
    )

    # Slide 3: Models 1 & 2 (Grounding DINO + SAM 2)
    s3 = _add_content_slide(
        prs,
        t,
        "Part 2 — The 5 AI Models Explained",
        "Perception Duo: Grounding DINO (Text -> Boxes) & SAM 2 (Prompts -> Pixel Masks)",
        3,
        notes="Explain why SAM 2 cannot read text and how Grounding DINO pairs with SAM 2.",
    )
    _add_card(
        s3,
        t,
        0.6,
        1.35,
        5.95,
        5.4,
        "Grounding DINO (grounding_dino.py)",
        [
            "Checkpoint: IDEA-Research/grounding-dino-base (933 MB).",
            "Why we need it: SAM 2 understands clicks and boxes, NOT English words. Grounding DINO bridges text -> boxes.",
            "Input: One RGB frame + normalized prompt (e.g. 'the sheep on the left. basketball.').",
            "Output: Ranked candidate boxes [x1, y1, x2, y2], cleaned dynamic class labels, and confidence scores.",
            "MPS Handling: Runs on MPS; if an op fails on MPS, catches NotImplementedError/RuntimeError and falls back cleanly to CPU.",
            "Bug Fixed: Removed the notebook's hardcoded class_map that silently turned 'sheep' into 'object'.",
        ],
    )
    _add_card(
        s3,
        t,
        6.78,
        1.35,
        5.95,
        5.4,
        "SAM 2 Video Predictor (sam2_engine.py)",
        [
            "Checkpoint: checkpoints/sam2.1_hiera_tiny.pt (148 MB) with configs/sam2.1/sam2.1_hiera_t.yaml.",
            "Why we need it: Turns coarse clicks/boxes into exact pixel-accurate object masks and tracks them across video frames.",
            "Key API Flow: create_session(frames_dir) -> add_points_or_box() or add_mask() -> propagate(reverse=False/True).",
            "Outputs Per Frame: Boolean (H, W) mask, tight bounding box from mask pixels, pixel area, and mean sigmoid probability.",
            "Multi-Object Safety: Supports adding new objects mid-video, mid-frame corrective clicks, and remove_object().",
        ],
        accent_color=t.accent2,
    )

    # Slide 4: Models 3 & 4 (ByteTrack + DINOv2 + MemoryBank)
    s4 = _add_content_slide(
        prs,
        t,
        "Part 2 — The 5 AI Models Explained",
        "Identity Trio: ByteTrack + DINOv2 + TrackMemoryBank + ObjectRegistry",
        4,
        notes="Walk step-by-step through how VISTA maintains persistent global IDs across occlusions.",
    )
    _add_card(
        s4,
        t,
        0.6,
        1.35,
        5.95,
        2.6,
        "ByteTrack + DynamicClassMapper (tracker.py)",
        [
            "Short-term motion tracker (trackers.ByteTrackTracker) initialized with the video's true FPS.",
            "Links consecutive frame boxes via Kalman motion + IoU, assigning short-lived local tracker_ids.",
            "Never trusted blindly after gaps > 5 frames (local_id_max_gap).",
        ],
    )
    _add_card(
        s4,
        t,
        6.78,
        1.35,
        5.95,
        2.6,
        "DINOv2 Embedder (tracker.py)",
        [
            "Checkpoint: facebook/dinov2-small (88 MB).",
            "Crops each detected object (guarding against < 4px degenerate boxes) and extracts a 384-d L2-normalized CLS vector.",
            "Stores a bounded history (12 vectors/object) on disk as embeddings/{gid}.npy.",
        ],
        accent_color=t.accent2,
    )
    _add_card(
        s4,
        t,
        0.6,
        4.18,
        12.13,
        2.6,
        "ObjectRegistry (object_registry.py) & TrackMemoryBank (tracker.py)",
        [
            "Explicit 3-ID Mapping: ObjectRegistry maps global_id <-> sam2_obj_id <-> bytetrack_id; IDs are NEVER assumed equal.",
            "Two-Pass Frame Association: Pass 1 locks active valid local_ids into used_global_ids (preventing two detections from claiming the same ID).",
            "Pass 2 Re-Identification: Scores LOST/DORMANT tracks using 0.72*CosSim + 0.20*SpatialMotion + 0.08*AgeDecay, margin >= 0.05, and confirm_frames=2.",
            "Long-Term Memory: Tracks transition ACTIVE -> LOST -> DORMANT instead of being deleted after 90 frames.",
        ],
    )

    # Slide 5: Model 5 (Depth Anything V2 Small)
    s5 = _add_content_slide(
        prs,
        t,
        "Part 2 — The 5 AI Models Explained",
        "Spatial Depth: Depth Anything V2 Small & Approximate 3D Trajectories",
        5,
        notes="Explain how relative 3D coordinates are computed and why they are explicitly uncalibrated.",
    )
    _add_card(
        s5,
        t,
        0.6,
        1.35,
        5.95,
        5.4,
        "How DepthEngine Works (depth_engine.py)",
        [
            "Checkpoint: depth-anything/Depth-Anything-V2-Small-hf (99 MB).",
            "Once Per Frame Rule: Runs estimate_depth_map(image) strictly 1 time per frame and reuses that map across every object in the frame.",
            "No uint8 Distortion: Reads raw float predicted_depth tensor directly instead of HF pipeline's per-frame 0..255 rescaled image.",
            "Disparity Conversion: Converts relative inverse depth d to positive relative distance z_rel = 10.0 / max(d, 0.1).",
        ],
    )
    _add_card(
        s5,
        t,
        6.78,
        1.35,
        5.95,
        5.4,
        "Mask-Interior Sampling & Pinhole 3D Projection",
        [
            "Mask Priority: When a SAM 2 PNG mask exists, extract_object_3d() takes median(z_rel) only over foreground mask pixels (avoiding background box corners!).",
            "Fallback: Uses median inside bounding box if no mask is present.",
            "Projection Math (fx = fy = frame_width, cx = w/2, cy = h/2):",
            "rel_x = (u - cx) * z_rel / fx,   rel_y = (v - cy) * z_rel / fy",
            "Honesty Guarantee: API and Right Inspector always display 'Relative / Uncalibrated' (is_calibrated_metric = false).",
        ],
        accent_color=t.accent2,
    )

    # Slide 6: Apple Silicon M1 MPS Systems Engineering
    s6 = _add_content_slide(
        prs,
        t,
        "Part 3 — Apple Silicon M1 Systems Engineering",
        "Fitting 4 Vision Models into 8 GB Unified Memory + MPS Fixes",
        6,
        notes="Explain DeviceManager, ModelManager staging, and the 4 MPS bugs discovered during testing.",
    )
    _add_card(
        s6,
        t,
        0.6,
        1.35,
        5.95,
        2.6,
        "DeviceManager & ModelManager (core/)",
        [
            "DeviceManager verifies real MPS matrix execution on startup and exposes synchronize(), empty_cache(), and RSS/MPS diagnostics.",
            "ModelManager loads engines lazily on demand, enforces a single async inference_guard() lock, and unloads idle models via unload_except().",
        ],
    )
    _add_card(
        s6,
        t,
        6.78,
        1.35,
        5.95,
        2.6,
        "3-Stage Tracking Execution (tracking_service.py)",
        [
            "Stage 1: Grounding DINO + DINOv2 + ByteTrack -> Unload.",
            "Stage 2: SAM 2 box-seeded mask propagation -> Unload.",
            "Stage 3: Depth Anything V2 Small (1 map/frame).",
            "Result: Keeps peak RSS ~1.0 GB instead of crashing 8 GB RAM.",
        ],
        accent_color=t.accent2,
    )
    _add_card(
        s6,
        t,
        0.6,
        4.18,
        12.13,
        2.6,
        "4 Real PyTorch 2.7.1 MPS Bugs Discovered & Fixed in sam2_engine.py",
        [
            "1. Non-contiguous MaxPool2d: Hiera do_pool received strided torch.unbind views -> patched .contiguous() (Circle IoU 0.032 -> 0.980).",
            "2. State Offload Race: offload_state_to_cpu=True caused non_blocking CPU reads before GPU write completed -> kept state on MPS, frames on CPU.",
            "3. Mixed float32/bfloat16 SDPA: Patched Attention & RoPEAttention forward() to cast k, v to q.dtype before attention.",
            "4. Attention OOM: Chunked MPS SDPA queries into 1024-token slices (4x less attention RAM; full test suite sped up 3.8x).",
        ],
    )

    # Slide 7: Web Integration - Backend APIs, SSE & Storage
    s7 = _add_content_slide(
        prs,
        t,
        "Part 4 — Web Integration (Backend)",
        "FastAPI Endpoints, Server-Sent Events (SSE) & SQLite/Disk Persistence",
        7,
        notes="Show how HTTP endpoints, SSE progress, and SQLite/disk persistence work together.",
    )
    _add_table(
        s7,
        t,
        0.6,
        1.35,
        12.13,
        3.55,
        ["Router File", "Endpoints", "What Happens Under the Hood"],
        [
            ["routes_projects.py", "/api/health, /system/unload, /projects*, /jobs/{id}/events, /cancel", "Project CRUD, MPS diagnostics, manual RAM unload, and real-time SSE job streams."],
            ["routes_video.py", "/upload, /video, /thumbnail, /frames/{idx}, /annotations, /masks/{f}/{g}.png", "Streams upload to disk, extracts JPEG frames, serves tinted RGBA PNG masks with contours."],
            ["routes_segmentation.py", "/segmentation/session, /points, /box, /mask, /propagate, /objects/{id}", "Initializes SAM 2 (replaying saved prompts on resume), saves PNG masks & SQLite rows."],
            ["routes_detection.py", "/detection/text-prompt", "Runs Grounding DINO on selected frame and returns ranked candidate boxes."],
            ["routes_tracking.py", "/tracking/start, /status, /objects, /timeline, /trajectories", "Launches 3-stage pipeline or 3D enrichment; returns timeline lanes & 2D/3D paths."],
            ["routes_export.py", "/export, /exports, /exports/{id}/{file}", "Builds H.264 MP4 + ZIP + CSV + JSON bundle sequentially in O(1) RAM."],
        ],
        col_widths=[2.3, 4.5, 5.33],
        font_pt=10.0,
    )
    _add_card(
        s7,
        t,
        0.6,
        5.1,
        12.13,
        1.7,
        "Local Storage Split: SQLite WAL (data/vista.db) + Filesystem (data/projects/<id>/)",
        [
            "SQLite Tables: projects | objects | prompts (replayed on SAM 2 session resume!) | observations (bbox, conf, mask_area, rel_x/y/z) | jobs.",
            "Project Folder: source/ (raw video) | frames/%06d.jpg | masks/{f}_{gid}.png | embeddings/{gid}.npy | exports/{export_id}/.",
        ],
        accent_color=t.accent2,
        font_pt=10.5,
    )

    # Slide 8: Web Integration - Frontend Canvas & Coordinate Math
    s8 = _add_content_slide(
        prs,
        t,
        "Part 4 — Web Integration (Frontend)",
        "Next.js Workspace, Canvas Rendering & Coordinate Transformations",
        8,
        notes="Explain how browser mouse coordinates map accurately into video pixels and how panels coordinate.",
    )
    _add_card(
        s8,
        t,
        0.6,
        1.35,
        5.95,
        2.6,
        "Exact Coordinate Math (lib/coordinates.ts)",
        [
            "Browser <canvas> dimensions rarely match raw video resolution due to aspect ratio letterboxing, zoom, and pan.",
            "computeZoomedDrawRect() calculates exact video rectangle on canvas.",
            "canvasToFrame() inverts zoom, pan, and letterbox offsets so SAM 2 always receives true original video pixel coordinates.",
        ],
    )
    _add_card(
        s8,
        t,
        6.78,
        1.35,
        5.95,
        2.6,
        "Canvas Compositing (InteractiveCanvas.tsx)",
        [
            "Caches up to 90 frame JPEGs and 120 tinted mask PNGs in browser memory for smooth scrubbing.",
            "Layers drawn per frame: 1) Video JPEG -> 2) Colored RGBA masks -> 3) BBoxes & #ID pills -> 4) Candidate dashed boxes -> 5) +/- prompt dots -> 6) Drag box.",
        ],
        accent_color=t.accent2,
    )
    _add_card(
        s8,
        t,
        0.6,
        4.18,
        12.13,
        2.6,
        "Workspace Panel Coordination (app/projects/[id]/page.tsx)",
        [
            "Top DetectionBar: Point +/-, Box, Pan, Propagate Forward/Both, Grounding DINO search + candidate strip, and Auto-Track + 3D.",
            "Left ObjectSidebar: Object list, 'New' mode vs refine selected object, visibility eye toggle, inline label rename, and delete.",
            "Right Inspector: Global / SAM 2 / ByteTrack IDs, confidence, DINOv2 samples, mask area, relative (X, Y, Z~), SVG 2D & Z~ plots, Compute 3D button.",
            "Bottom TimelineBar: Play/Pause (Space), frame step (Arrows), slider scrubber, per-object frame coverage lanes, live SSE progress + Cancel.",
        ],
    )

    # Slide 9: Complete Backend File Map
    s9 = _add_content_slide(
        prs,
        t,
        "Part 5 — Complete Codebase Map",
        "Every Backend File Explained (backend/app/, tests/, scripts/)",
        9,
        notes="Walk through every single Python file so a reader knows where every line of logic lives.",
    )
    _add_table(
        s9,
        t,
        0.6,
        1.3,
        12.13,
        5.55,
        ["Backend Path", "Role in System"],
        [
            ["app/main.py  ·  app/config.py  ·  app/dependencies.py", "FastAPI app creation + CORS, typed local paths/settings, singleton AppContainer wiring all services."],
            ["app/core/device_manager.py  ·  model_manager.py  ·  object_registry.py", "MPS/CPU verification & memory stats; lazy model loading & async lock; explicit 3-ID ObjectRegistry."],
            ["app/db/database.py  ·  models.py  ·  repository.py", "SQLite WAL schema, Pydantic request/response validation, and all SQL queries."],
            ["app/engines/sam2_engine.py  ·  grounding_dino.py", "SAM 2 predictor + 4 MPS fixes; Grounding DINO text->box detector with CPU fallback."],
            ["app/engines/tracker.py  ·  depth_engine.py", "DINOv2 + ByteTrack + TrackMemoryBank re-ID; once-per-frame Depth Anything V2 Small + 3D projection."],
            ["app/services/video_service.py  ·  mask_service.py  ·  job_manager.py", "Upload validation & JPEG frame extraction; binary PNG + tinted RGBA masks; SSE job pub/sub & cancel."],
            ["app/services/session_service.py  ·  tracking_service.py  ·  export_service.py", "Registry hydration & prompt replay; 3-stage Auto-Track & 3D enrichment; O(1)-RAM 6-file exporter."],
            ["app/api/routes_{projects,video,segmentation,detection,tracking,export}.py", "6 clean FastAPI router modules exposing the complete REST + SSE contract."],
            ["tests/ (4 files)  ·  scripts/ (3 files)", "10 MPS unit/integration tests + standalone MPS verification & benchmark_vista.py runners."],
        ],
        col_widths=[5.2, 6.93],
        font_pt=9.8,
    )

    # Slide 10: Complete Frontend File Map
    s10 = _add_content_slide(
        prs,
        t,
        "Part 5 — Complete Codebase Map",
        "Every Frontend File & Documentation Artifact Explained",
        10,
        notes="Cover every TypeScript/React file in frontend/src/ and every doc in docs/.",
    )
    _add_table(
        s10,
        t,
        0.6,
        1.3,
        12.13,
        5.55,
        ["Frontend / Docs Path", "Role in System"],
        [
            ["frontend/src/lib/types.ts  ·  api.ts", "TypeScript interfaces matching FastAPI schemas; typed REST fetch client + SSE EventSource helper."],
            ["frontend/src/lib/coordinates.ts  ·  coordinates.test.ts", "Invertible canvasToFrame / frameToCanvas math for letterboxing, zoom, & pan + Node unit tests."],
            ["frontend/src/app/layout.tsx  ·  globals.css  ·  primitives.tsx", "Dark-mode root layout, Tailwind v4 styling, and reusable Button, Badge, and Input UI primitives."],
            ["frontend/src/app/page.tsx", "Dashboard page: live MPS health badge, create project + upload video, project cards, delete."],
            ["frontend/src/app/projects/[id]/page.tsx", "Main workspace coordinator managing frame state, playback, keyboard shortcuts, SSE jobs, & modals."],
            ["components/workspace/DetectionBar.tsx  ·  ObjectSidebar.tsx", "Top prompt/tool strip + candidate picker; Left object list, visibility, inline rename, delete."],
            ["components/workspace/InteractiveCanvas.tsx  ·  RightInspector.tsx", "HiDPI canvas renderer + zoom/pan mouse handlers; Inspector metadata + 2D/Depth SVG plots."],
            ["components/workspace/TimelineBar.tsx  ·  ExportModal.tsx", "Frame scrubber, object lanes, SSE progress/cancel; Export overlay checkboxes & 6-file downloader."],
            ["README.md  ·  docs/{PROJECT_AUDIT,ARCHITECTURE,IMPLEMENTATION_PLAN,BENCHMARKS}.md", "Complete installation guide, notebook audit, system design, roadmap, and measured M1 benchmarks."],
        ],
        col_widths=[5.2, 6.93],
        font_pt=9.8,
    )

    # Slide 11: Export Suite & Testing
    s11 = _add_content_slide(
        prs,
        t,
        "Part 6 — Exports, Testing & Running Live",
        "Export Bundle, Automated Verification & Launch Commands",
        11,
        notes="Show the 6 export outputs, test results, and exact commands to run VISTA.",
    )
    _add_card(
        s11,
        t,
        0.6,
        1.35,
        5.95,
        2.9,
        "6 Exported Artifacts (ExportModal + export_service.py)",
        [
            "1. annotated.mp4 — H.264 video with toggleable masks, boxes, IDs, labels, trails, depth.",
            "2. masks.zip — All binary PNG masks + masks_index.json.",
            "3. trajectories.csv — Frame-by-frame boxes, centers, area, relative 3D.",
            "4. objects_metadata.json — Coverage ratios & track gap summary.",
            "5. trajectories_3d.json — Relative 3D time series (uncalibrated).",
            "6. project_metadata.json — Full project specs & prompt history.",
        ],
        font_pt=10.8,
    )
    _add_card(
        s11,
        t,
        6.78,
        1.35,
        5.95,
        2.9,
        "Verified Test & Build Status",
        [
            "Backend pytest (MPS): 10 passed in 89.22s (CRUD, upload, SAM 2 prompts/prop, persistence across restart, full export, re-ID, depth).",
            "Frontend Tests: coordinates.test.ts 2 passed (letterbox + zoom/pan inverse).",
            "Frontend Build: next build compiled & type-checked cleanly (4/4 routes).",
            "Benchmark Script: Verified on 20-frame occlusion clip on M1 MPS.",
        ],
        accent_color=t.accent2,
        font_pt=10.8,
    )
    _add_card(
        s11,
        t,
        0.6,
        4.48,
        12.13,
        2.35,
        "Exact Commands to Launch & Demo VISTA Locally",
        [
            "Terminal 1 (Backend API):  cd /Users/vedantsagwal/Vista && PYTHONPATH=backend backend/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000",
            "Terminal 2 (Frontend UI):  cd /Users/vedantsagwal/Vista/frontend && npm run dev",
            "Open Browser:  http://localhost:3000   (Click Create -> Upload Video -> Point/Box or Find on Frame -> Propagate / Auto-Track -> Export)",
        ],
        font_pt=11.0,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))


if __name__ == "__main__":
    p1 = OUT_DIR / "VISTA_Academic_Evaluation_PPT.pptx"
    p2 = OUT_DIR / "VISTA_Technical_DeepDive_PPT.pptx"
    build_academic_ppt(p1)
    build_technical_deepdive_ppt(p2)
    print(f"Generated: {p1} ({p1.stat().st_size} bytes)")
    print(f"Generated: {p2} ({p2.stat().st_size} bytes)")
