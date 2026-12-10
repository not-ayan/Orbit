import os
import pptx
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

def create_orbit_presentation(pptx_path):
    prs = Presentation()
    # 16:9 Widescreen dimensions
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6] # blank layout

    # Color Palette
    C_NAVY = RGBColor(15, 45, 89)      # #0F2D59 Main Brand
    C_SLATE_BLUE = RGBColor(30, 58, 138) # #1E3A8A Secondary Accent
    C_CYAN = RGBColor(2, 132, 199)      # #0284C7 Accent / Highlights
    C_DARK = RGBColor(30, 41, 59)       # #1E293B Body Text
    C_MUTED = RGBColor(100, 116, 139)   # #64748B Secondary Text
    C_BG_CARD = RGBColor(248, 250, 252) # #F8FAFC Card Background
    C_BORDER = RGBColor(203, 213, 225)  # #CBD5E1 Border Line
    C_WHITE = RGBColor(255, 255, 255)
    C_AMBER = RGBColor(217, 119, 6)     # #D97706 Warning/Alert

    def add_header(slide, title_text, category_text="ORBIT RESEARCH PROGRESS REPORT"):
        # Category Tracker
        tb_cat = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(0.3))
        tf_cat = tb_cat.text_frame
        tf_cat.word_wrap = True
        p_cat = tf_cat.paragraphs[0]
        p_cat.text = category_text.upper()
        p_cat.font.name = 'Calibri'
        p_cat.font.size = Pt(9)
        p_cat.font.bold = True
        p_cat.font.color.rgb = C_CYAN

        # Slide Title
        tb_title = slide.shapes.add_textbox(Inches(0.8), Inches(0.65), Inches(11.7), Inches(0.6))
        tf_title = tb_title.text_frame
        tf_title.word_wrap = True
        p_title = tf_title.paragraphs[0]
        p_title.text = title_text
        p_title.font.name = 'Georgia'
        p_title.font.size = Pt(20)
        p_title.font.bold = True
        p_title.font.color.rgb = C_NAVY

        # Subtle divider line
        line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.35), Inches(11.733), Inches(0.02))
        line.fill.solid()
        line.fill.fore_color.rgb = C_BORDER
        line.line.color.rgb = C_BORDER

    def add_card(slide, left, top, width, height, bg_color=C_BG_CARD, border_color=C_BORDER):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
        card.fill.solid()
        card.fill.fore_color.rgb = bg_color
        card.line.color.rgb = border_color
        card.line.width = Pt(1)
        return card

    # =========================================================================
    # SLIDE 1: TITLE SLIDE (Dark Navy Theme)
    # =========================================================================
    slide1 = prs.slides.add_slide(blank_layout)
    bg1 = slide1.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = C_NAVY
    bg1.line.fill.background()

    # Title Box
    tb_main = slide1.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.333), Inches(2.2))
    tf_main = tb_main.text_frame
    tf_main.word_wrap = True

    p_tag = tf_main.paragraphs[0]
    p_tag.text = "RESEARCH PROGRESS & TECHNICAL ARCHITECTURE"
    p_tag.font.name = 'Calibri'
    p_tag.font.size = Pt(12)
    p_tag.font.bold = True
    p_tag.font.color.rgb = C_CYAN

    p_t1 = tf_main.add_paragraph()
    p_t1.text = "ORBIT: Self-Supervised Temporal Pretraining"
    p_t1.font.name = 'Georgia'
    p_t1.font.size = Pt(32)
    p_t1.font.bold = True
    p_t1.font.color.rgb = C_WHITE

    p_t2 = tf_main.add_paragraph()
    p_t2.text = "and Few-Shot Adaptation for Multivariate Industrial Anomaly Detection"
    p_t2.font.name = 'Georgia'
    p_t2.font.size = Pt(22)
    p_t2.font.italic = True
    p_t2.font.color.rgb = RGBColor(226, 232, 240)

    # Authors & Metadata Box
    tb_auth = slide1.shapes.add_textbox(Inches(1.0), Inches(4.5), Inches(11.333), Inches(2.0))
    tf_auth = tb_auth.text_frame

    p_auth_label = tf_auth.paragraphs[0]
    p_auth_label.text = "INVESTIGATORS / AUTHORS:"
    p_auth_label.font.name = 'Calibri'
    p_auth_label.font.size = Pt(10)
    p_auth_label.font.bold = True
    p_auth_label.font.color.rgb = C_CYAN

    p_a1 = tf_auth.add_paragraph()
    p_a1.text = "Ayan Biswas (CSM25032)    •    Mihir Kumar (CSM25008)"
    p_a1.font.name = 'Calibri'
    p_a1.font.size = Pt(16)
    p_a1.font.bold = True
    p_a1.font.color.rgb = C_WHITE

    p_meta = tf_auth.add_paragraph()
    p_meta.text = "Status: Ongoing Academic Research Project  |  Setting: WADI-to-SWaT Physical Telemetry Transfer  |  Date: November 2026"
    p_meta.font.name = 'Calibri'
    p_meta.font.size = Pt(11)
    p_meta.font.color.rgb = RGBColor(148, 163, 184)

    # =========================================================================
    # SLIDE 2: THE INDUSTRIAL PROBLEM & MOTIVATION
    # =========================================================================
    slide2 = prs.slides.add_slide(blank_layout)
    add_header(slide2, "The Industrial Challenge: Why Anomaly Detection Fails in CPS", "Problem Context")

    # Card 1: Critical Physical Processes
    add_card(slide2, 0.8, 1.6, 3.6, 5.2)
    tb = slide2.shapes.add_textbox(Inches(0.95), Inches(1.75), Inches(3.3), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "1. Critical Physical Processes"
    p.font.name = 'Georgia'
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    bullets = [
        "Water treatment plants and fluid distribution facilities operate under closed-loop SCADA and PLC controls.",
        "Physical sensor spoofing or valve manipulation can damage equipment or degrade water safety.",
        "Monitoring physical historian telemetry is essential for safe plant operation."
    ]
    for b in bullets:
        p2 = tf.add_paragraph()
        p2.text = "• " + b
        p2.font.name = 'Calibri'
        p2.font.size = Pt(11)
        p2.font.color.rgb = C_DARK

    # Card 2: The Data Scarcity Bottleneck
    add_card(slide2, 4.8, 1.6, 3.6, 5.2)
    tb = slide2.shapes.add_textbox(Inches(4.95), Inches(1.75), Inches(3.3), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "2. Zero Supervised Labels"
    p.font.name = 'Georgia'
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    bullets = [
        "Operational plants are engineered for reliability; physical failures are virtually nonexistent in logs.",
        "Operators cannot ethically or safely inject physical attacks on live municipal facilities.",
        "Supervised machine learning is fundamentally inapplicable in production CPS."
    ]
    for b in bullets:
        p2 = tf.add_paragraph()
        p2.text = "• " + b
        p2.font.name = 'Calibri'
        p2.font.size = Pt(11)
        p2.font.color.rgb = C_DARK

    # Card 3: The Cold-Start & Transfer Dilemma
    add_card(slide2, 8.8, 1.6, 3.7, 5.2)
    tb = slide2.shapes.add_textbox(Inches(8.95), Inches(1.75), Inches(3.4), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "3. Cold-Start Vulnerability"
    p.font.name = 'Georgia'
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    bullets = [
        "When a new facility is commissioned, weeks of normal telemetry are needed to train traditional autoencoders.",
        "Sensor Schema Mismatch: Source WADI uses 92 active sensors; target SWaT uses 52 active sensors.",
        "ORBIT Core Idea: Pretrain temporal dynamics on historical telemetry; adapt to target plants with 1% data."
    ]
    for b in bullets:
        p2 = tf.add_paragraph()
        p2.text = "• " + b
        p2.font.name = 'Calibri'
        p2.font.size = Pt(11)
        p2.font.color.rgb = C_DARK

    # =========================================================================
    # SLIDE 3: RESEARCH OBJECTIVE & SCIENTIFIC HYPOTHESES
    # =========================================================================
    slide3 = prs.slides.add_slide(blank_layout)
    add_header(slide3, "Core Research Question & Formal Hypotheses", "Scientific Framing")

    # Research Question Banner
    add_card(slide3, 0.8, 1.6, 11.733, 1.5, bg_color=RGBColor(241, 245, 249), border_color=C_SLATE_BLUE)
    tb = slide3.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(11.3), Inches(1.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "CENTRAL RESEARCH QUESTION"
    p.font.name = 'Calibri'
    p.font.size = Pt(10)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p2 = tf.add_paragraph()
    p2.text = '"Can self-supervised temporal pretraining improve multivariate time-series anomaly detection when a model adapts to a previously unseen industrial system using only a small amount of target-domain normal telemetry?"'
    p2.font.name = 'Georgia'
    p2.font.size = Pt(15)
    p2.font.bold = True
    p2.font.color.rgb = C_NAVY

    # Hypothesis 1 Card
    add_card(slide3, 0.8, 3.4, 5.7, 3.4)
    tb = slide3.shapes.add_textbox(Inches(1.0), Inches(3.55), Inches(5.3), Inches(3.1))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Hypothesis 1: Few-Shot Transfer Superiority"
    p.font.name = 'Georgia'
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    h1_points = [
        "Premise: Pretraining on source historian telemetry (WADI) imparts inductive bias on hydraulic conservation laws.",
        "Prediction: Across small target budgets (1%, 5%, 10%), the Adapted Pretrained Transformer will achieve higher event F1 than an identical Transformer trained from scratch.",
        "Significance: Reduces cold-start commissioning delays for newly deployed physical process plants."
    ]
    for pt in h1_points:
        p2 = tf.add_paragraph()
        p2.text = "• " + pt
        p2.font.name = 'Calibri'
        p2.font.size = Pt(10.5)
        p2.font.color.rgb = C_DARK

    # Hypothesis 2 Card
    add_card(slide3, 6.8, 3.4, 5.733, 3.4)
    tb = slide3.shapes.add_textbox(Inches(7.0), Inches(3.55), Inches(5.3), Inches(3.1))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Hypothesis 2: Adapter Regularization in Scarcity"
    p.font.name = 'Georgia'
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    h2_points = [
        "Premise: Updating 100% of parameters on tiny few-shot slices (680 rows at 1%) risks overfitting.",
        "Prediction: Freezing the backbone and tuning lightweight bottleneck adapters (8.35% trainable parameters) will regularize optimization and outperform full fine-tuning.",
        "Significance: Enables parameter-efficient adaptation on scarce target commissioning data."
    ]
    for pt in h2_points:
        p2 = tf.add_paragraph()
        p2.text = "• " + pt
        p2.font.name = 'Calibri'
        p2.font.size = Pt(10.5)
        p2.font.color.rgb = C_DARK

    # =========================================================================
    # SLIDE 4: THE DATASET & EXPERIMENTAL SETTING
    # =========================================================================
    slide4 = prs.slides.add_slide(blank_layout)
    add_header(slide4, "Cross-Facility Physical Telemetry Setting: WADI A2 to SWaT A8", "Experimental Testbeds")

    # WADI Box (Source)
    add_card(slide4, 0.8, 1.6, 5.6, 5.2)
    tb = slide4.shapes.add_textbox(Inches(1.0), Inches(1.75), Inches(5.2), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "SOURCE FACILITY: WADI A2 (Water Distribution)"
    p.font.name = 'Georgia'
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    wadi_specs = [
        "Physical Scope: Scale-down municipal water distribution testbed (intake reservoirs, consumer tanks, booster pumps).",
        "Telemetry Type: Physical SCADA/PLC historian CSV telemetry across continuous operational sensors and actuators.",
        "Sensor Topology: 92 active continuous sensors and actuators after dropping 4 all-null and 31 constant columns.",
        "Role in ORBIT: Used exclusively for Self-Supervised Hybrid Masked Pretraining (no target data accessed)."
    ]
    for sp in wadi_specs:
        p2 = tf.add_paragraph()
        p2.text = "• " + sp
        p2.font.name = 'Calibri'
        p2.font.size = Pt(11)
        p2.font.color.rgb = C_DARK

    # SWaT Box (Target)
    add_card(slide4, 6.8, 1.6, 5.733, 5.2)
    tb = slide4.shapes.add_textbox(Inches(7.0), Inches(1.75), Inches(5.3), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "TARGET FACILITY: SWaT A8 (Water Treatment)"
    p.font.name = 'Georgia'
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    swat_specs = [
        "Physical Scope: Operational 6-stage water purification facility (Raw Water, Dosing, UF, UV, RO, Backwash).",
        "Sensor Topology: 52 active sensors/actuators after dropping 19 constant columns across 36 historian CSV files.",
        "Normal Telemetry Pool: 68,000 normal training timestamps sampled at 1 Hz (plus 17,001 full-baseline validation rows).",
        "Attack Test Telemetry: 31,992 test timestamps containing annotated physical cyber-attacks (5.82% anomaly ratio).",
        "Role in ORBIT: Few-shot adaptation training, isolated calibration, and unseen test evaluation."
    ]
    for sp in swat_specs:
        p2 = tf.add_paragraph()
        p2.text = "• " + sp
        p2.font.name = 'Calibri'
        p2.font.size = Pt(11)
        p2.font.color.rgb = C_DARK

    # =========================================================================
    # SLIDE 5: THE 10-STAGE ORBIT METHODOLOGY
    # =========================================================================
    slide5 = prs.slides.add_slide(blank_layout)
    add_header(slide5, "The 10-Stage Leakage-Free ORBIT Pipeline", "System Methodology")

    stages = [
        ("1. Raw Timeline Split", "Slices raw normal pool by budget %; inserts >= 128-row embargo gaps."),
        ("2. Constant Filtering", "Detects and drops near-zero-variance sensors on Train slice only."),
        ("3. Median Imputation", "Imputes missing SCADA dropouts using Train-only median values."),
        ("4. Train-Only Scaling", "Fits IndustrialScaler strictly on Train (standard z-score / robust)."),
        ("5. Sliding Windows", "Extracts 3D window sequences [B, L=128, D] with temporal stride S=32."),
        ("6. Hybrid Masked SSL", "Pretrains on WADI (92 dims) using 20% hybrid temporal block masking."),
        ("7. Bottleneck Adapter", "Freezes backbone; trains target projections and residual adapters (8.35%)."),
        ("8. Cal Thresholding", "Selects threshold on Cal split timestamps via Percentile (p99) / Mean-Std."),
        ("9. Timestamp Scoring", "Projects window errors back onto 1D physical time via mean/max coverage."),
        ("10. Event Matching", "Evaluates timestamp F1/AUROC and optimal Kuhn-Munkres bipartite Event F1.")
    ]

    for idx, (title, desc) in enumerate(stages):
        row = idx // 2
        col = idx % 2
        c_left = 0.8 + col * 5.95
        c_top = 1.6 + row * 1.05
        add_card(slide5, c_left, c_top, 5.75, 0.95)
        tb = slide5.shapes.add_textbox(Inches(c_left + 0.15), Inches(c_top + 0.08), Inches(5.45), Inches(0.8))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.font.name = 'Georgia'
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = C_NAVY
        p2 = tf.add_paragraph()
        p2.text = desc
        p2.font.name = 'Calibri'
        p2.font.size = Pt(9.5)
        p2.font.color.rgb = C_DARK

    # =========================================================================
    # SLIDE 6: MODEL ARCHITECTURE & BOTTLENECK ADAPTERS
    # =========================================================================
    slide6 = prs.slides.add_slide(blank_layout)
    add_header(slide6, "Decoupled Architecture: Frozen Backbone + Bottleneck Adapters", "Model Design")

    # Left: Structural Diagram text box
    add_card(slide6, 0.8, 1.6, 6.2, 5.2)
    tb = slide6.shapes.add_textbox(Inches(1.0), Inches(1.75), Inches(5.8), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "TENSOR FLOW SPECIFICATION"
    p.font.name = 'Georgia'
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    flow_text = [
        "Input Telemetry: [Batch B, Window L=128, Target D=52]",
        "  ↓",
        "DomainInputProjection: Linear(52→64)+LN (Trainable)",
        "  ↓",
        "Sinusoidal PositionalEncoding: [B, 128, 64] (Fixed)",
        "  ↓",
        "3x Transformer Encoder Blocks (FROZEN 91.65%):",
        "  • Pre-LN Multi-Head Attention (4 heads, d_model=64)",
        "  • Pre-LN Feed-Forward Block (d_ff=256, GELU)",
        "  • Injected TemporalAdapterLayer (TRAINABLE):",
        "      - LayerNorm + Linear(64 → 16) + GELU",
        "      - Linear(16 → 64) + Zero-Init Residual",
        "  ↓ (Final Encoder LayerNorm: 128 params, Frozen)",
        "DomainReconstructionHead: Linear(64 → 52) (Trainable)"
    ]
    for line in flow_text:
        p2 = tf.add_paragraph()
        p2.text = line
        p2.font.name = 'Consolas'
        p2.font.size = Pt(9.5)
        p2.font.color.rgb = C_NAVY if "Trainable" in line or "TRAINABLE" in line else C_DARK

    # Right: Parameter Economy Table
    add_card(slide6, 7.3, 1.6, 5.233, 5.2)
    tb = slide6.shapes.add_textbox(Inches(7.5), Inches(1.75), Inches(4.8), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "VERIFIED PARAMETER ECONOMY (D_tgt = 52)"
    p.font.name = 'Georgia'
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    p_stats = [
        ("Total Architecture Parameters:", "163,748"),
        ("Frozen Backbone Weights:", "150,080  (91.65%)"),
        ("Trainable Adaptation Weights:", "13,668  (8.35%)"),
        (" - Target Projection (52 → 64 + LN):", "3,520"),
        (" - Target Recon Head (64 → 52):", "3,380"),
        (" - 3x TemporalAdapterLayers:", "6,768  (2,256 each)")
    ]
    for k, v in p_stats:
        p2 = tf.add_paragraph()
        p2.text = f"{k} {v}"
        p2.font.name = 'Calibri'
        p2.font.size = Pt(11)
        p2.font.bold = "Total" in k or "Frozen" in k or "Trainable" in k
        p2.font.color.rgb = C_CYAN if "Trainable" in k else C_DARK

    p_why = tf.add_paragraph()
    p_why.text = "\nWhy Parameter Efficiency Matters in CPS:"
    p_why.font.bold = True
    p_why.font.size = Pt(11)
    p_why.font.color.rgb = C_NAVY

    p_exp = tf.add_paragraph()
    p_exp.text = "• Preserves temporal representations learned from WADI while re-mapping sensor dimensions.\n• Constrains degrees of freedom on tiny 1% budgets (9 training windows).\n• Near-zero up_proj initialization provides a stable identity starting point."
    p_exp.font.size = Pt(10)
    p_exp.font.color.rgb = C_DARK

    # =========================================================================
    # SLIDE 7: AUDIT FINDINGS: LEAKAGE & REMEDIATION
    # =========================================================================
    slide7 = prs.slides.add_slide(blank_layout)
    add_header(slide7, "Technical Audit: Resolving Critical Preprocessing Leakage", "Codebase Audit & Repair")

    # Flaw Card
    add_card(slide7, 0.8, 1.6, 5.6, 5.2, bg_color=RGBColor(254, 242, 242), border_color=RGBColor(239, 68, 68))
    tb = slide7.shapes.add_textbox(Inches(1.0), Inches(1.75), Inches(5.2), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "THE HISTORICAL FLAW (PRE-AUDIT)"
    p.font.name = 'Georgia'
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = RGBColor(185, 28, 28)

    flaw_points = [
        "Global Normalization Leakage: TelemetryPipeline fit medians, IndustrialScaler, and constant masks across all 68,000 rows before slicing budgets.",
        "Boundary Window Overlap: Slicing consecutive sliding windows allowed up to 96 overlapping timestamps across train, val, and cal boundaries.",
        "Scale Mismatch: Window-averaged calibration thresholds were applied to continuous step scores.",
        "Event Inflation: Greedy matching allowed fragmented alarms to inflate event precision.",
        "Verdict: Pre-audit transfer outputs were quarantined into legacy_unverified/."
    ]
    for pt in flaw_points:
        p2 = tf.add_paragraph()
        p2.text = "• " + pt
        p2.font.name = 'Calibri'
        p2.font.size = Pt(10.5)
        p2.font.color.rgb = C_DARK

    # Fix Card
    add_card(slide7, 6.8, 1.6, 5.733, 5.2, bg_color=RGBColor(240, 253, 244), border_color=RGBColor(34, 197, 94))
    tb = slide7.shapes.add_textbox(Inches(7.0), Inches(1.75), Inches(5.3), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "THE VERIFIED FIX (PIPELINE HARDENING)"
    p.font.name = 'Georgia'
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = RGBColor(21, 128, 61)

    fix_points = [
        "Raw Timeline Partitioning: allocate_raw_target_budget() partitions raw arrays BEFORE preprocessing.",
        "Strict Train-Only Fitting: Imputation, scaling, and constant filtering fit strictly on the Train slice.",
        "Physical Embargo Gaps: Enforces >= 128-timestamp buffers separating train, val, and cal slices.",
        "Optimal Bipartite Matching: Kuhn-Munkres linear_sum_assignment enforces one-to-one event matching.",
        "Timestamp Scale Alignment: Calibrates thresholds on reconstructed continuous timestamp scores."
    ]
    for pt in fix_points:
        p2 = tf.add_paragraph()
        p2.text = "• " + pt
        p2.font.name = 'Calibri'
        p2.font.size = Pt(10.5)
        p2.font.color.rgb = C_DARK

    # =========================================================================
    # SLIDE 8: TESTING & TECHNICAL VERIFICATION STATUS
    # =========================================================================
    slide8 = prs.slides.add_slide(blank_layout)
    add_header(slide8, "Independent Technical Verification: 60 Passing Automated Tests", "Quality Assurance")

    # Big Metric Banner
    add_card(slide8, 0.8, 1.6, 11.733, 1.2, bg_color=C_NAVY, border_color=C_NAVY)
    tb = slide8.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(11.3), Inches(1.0))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = "EXECUTION RESULT: 60 PASSED, 0 FAILED (pytest -ra, 38.98s)"
    p.font.name = 'Georgia'
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = C_WHITE
    p2 = tf.add_paragraph()
    p2.text = "Environment: Python 3.14.0b1 | PyTorch 2.15.0+cpu | pytest 9.2.0 | Host Workspace: F:\\ORBIT_Dataset"
    p2.font.name = 'Calibri'
    p2.font.size = Pt(11)
    p2.font.color.rgb = RGBColor(148, 163, 184)

    # Subsystem Grid
    modules = [
        ("test_adaptation.py (12 Tests)", "Verifies TemporalAdapterLayer, backbone freezing, tensor boolean safety, checkpoint roundtrips, zero-shot guards."),
        ("test_transfer_runner.py & test_smoke_transfer.py (9 Tests)", "Verifies CLI/YAML precedence, 1% 2-way SWaT split (386/166), calibration isolation, shared zero-shot."),
        ("test_data_budgets.py & test_data_pipeline.py (12 Tests)", "Verifies strict-inclusive ceilings, embargo separation, median imputation, zero-leakage IndustrialScaler fitting."),
        ("test_evaluation_timestamps.py (8 Tests)", "Verifies continuous timestamp score reconstruction, threshold scale alignment, Kuhn-Munkres matching."),
        ("test_config.py (7 Tests)", "Verifies dataset path resolution, YAML loading, and transfer checkpoint compatibility checks."),
        ("test_lstm/transformer_baseline & test_masked_pretraining (12)", "Verifies MaskGenerator strategies, masked-only MSE loss, LSTM/Transformer shapes and trainers.")
    ]
    for idx, (m_title, m_desc) in enumerate(modules):
        r = idx // 2
        c = idx % 2
        m_left = 0.8 + c * 5.95
        m_top = 3.0 + r * 1.35
        add_card(slide8, m_left, m_top, 5.75, 1.2)
        tb = slide8.shapes.add_textbox(Inches(m_left + 0.15), Inches(m_top + 0.1), Inches(5.45), Inches(1.0))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = "PASS  " + m_title
        p.font.name = 'Georgia'
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = RGBColor(21, 128, 61)
        p2 = tf.add_paragraph()
        p2.text = m_desc
        p2.font.name = 'Calibri'
        p2.font.size = Pt(9.5)
        p2.font.color.rgb = C_DARK

    # =========================================================================
    # SLIDE 9: OPEN ISSUES & SCIENTIFIC UNCERTAINTIES
    # =========================================================================
    slide9 = prs.slides.add_slide(blank_layout)
    add_header(slide9, "Open Technical Challenges (Issues A, B, C & H)", "Audit Observations")

    open_issues = [
        ("Issue A: Zero-Shot Checkpoint Completeness", "High", "pretrained_backbone.pt stores encoder and positional weights without source projections or thresholds. Heterogeneous 92 → 52 zero-shot requires explicit sensor correspondence mapping."),
        ("Issue B: 1% Calibration Sample Variance", "Medium", "At 1% SWaT (680 rows), after 386 train rows and 128-row embargo, calibration receives 166 rows = 2 sliding windows. Sensitivity curves across thresholds are needed."),
        ("Issue C: No-Validation Checkpointing", "High", "When val_loader is None (e.g., 1% budget), ModelTrainer.fit() sets target_eval_loss = train_loss, saving best_model.pt on training loss rather than terminal fixed-epoch weights."),
        ("Issue H: Multi-Seed Benchmark Pending Execution", "Critical", "Host environment is CPU-only. Full multi-seed runs of experiments/run_transfer_experiments.py across real SWaT telemetry remain pending compute execution.")
    ]

    for idx, (title, sev, desc) in enumerate(open_issues):
        top_pos = 1.6 + idx * 1.3
        add_card(slide9, 0.8, top_pos, 11.733, 1.15)
        tb = slide9.shapes.add_textbox(Inches(1.0), Inches(top_pos + 0.1), Inches(11.3), Inches(0.95))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = f"{title}  [{sev.upper()} PRIORITY]"
        p.font.name = 'Georgia'
        p.font.size = Pt(12)
        p.font.bold = True
        p.font.color.rgb = RGBColor(185, 28, 28) if sev in ("High", "Critical") else C_AMBER
        p2 = tf.add_paragraph()
        p2.text = desc
        p2.font.name = 'Calibri'
        p2.font.size = Pt(10.5)
        p2.font.color.rgb = C_DARK

    # =========================================================================
    # SLIDE 10: PLANNED BENCHMARK MATRIX
    # =========================================================================
    slide10 = prs.slides.add_slide(blank_layout)
    add_header(slide10, "Experimental Design: Target Budgets & Model Comparisons", "Experimental Design")

    # Left: Factors Card
    add_card(slide10, 0.8, 1.6, 5.6, 5.2)
    tb = slide10.shapes.add_textbox(Inches(1.0), Inches(1.75), Inches(5.2), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "EXPERIMENTAL CONTROL FACTORS"
    p.font.name = 'Georgia'
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    factors = [
        "Target Data Budgets: 0% (Zero-Shot), 1% (Few-Shot), 5%, 10%, 100% (Full Normal Pool).",
        "Evaluated Models (17 Conditions / Seed):\n  1. LSTM Autoencoder (Recurrent Scratch)\n  2. Scratch Transformer (Attention Scratch)\n  3. Pretrained Transformer + Adapter (ORBIT)\n  4. Pretrained Transformer + Full Fine-Tuning",
        "Multi-Seed Replication: 3 seeds in transfer_config.yaml [42, 43, 44]; 5 protocol seeds [42, 123, 456, 789, 1011].",
        "Runner Entry Point: experiments/run_transfer_experiments.py (validated via unit tests; unexecuted on full SWaT)."
    ]
    for fc in factors:
        p2 = tf.add_paragraph()
        p2.text = "• " + fc
        p2.font.name = 'Calibri'
        p2.font.size = Pt(10.5)
        p2.font.color.rgb = C_DARK

    # Right: Data Budget Table
    add_card(slide10, 6.8, 1.6, 5.733, 5.2)
    tb = slide10.shapes.add_textbox(Inches(7.0), Inches(1.75), Inches(5.3), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "VERIFIED BUDGET SPLITS (SWaT 68,000 ROWS)"
    p.font.name = 'Georgia'
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    b_lines = [
        "0% Budget (Strict Zero-Shot):",
        "  - 0 rows. Unmapped 92 → 52 recorded transparently as UNAVAILABLE.",
        "1% Budget (2-Way Split, 128-row Embargo):",
        "  - 680 total rows (386 Train / 0 Val / 166 Cal).",
        "  - Yields 9 Train windows, 0 Val windows, 2 Cal windows.",
        "5% Budget (3-Way Split, 256 Embargo):",
        "  - 3,400 rows (2,200 Train / 471 Val / 473 Cal) → 65 / 11 / 11 windows.",
        "10% Budget (3-Way Split, 256 Embargo):",
        "  - 6,800 rows (4,580 Train / 981 Val / 983 Cal) → 140 / 27 / 27 windows.",
        "100% Budget (Full Target Normal Pool):",
        "  - 68,000 rows (47,420 Train / 10,161 Val / 10,163 Cal) → 1,478 / 314 / 314."
    ]
    for bl in b_lines:
        p2 = tf.add_paragraph()
        p2.text = bl
        p2.font.name = 'Calibri'
        p2.font.size = Pt(10)
        p2.font.bold = "Budget" in bl
        p2.font.color.rgb = C_CYAN if "Budget" in bl else C_DARK

    # =========================================================================
    # SLIDE 11: FUTURE RESEARCH ROADMAP
    # =========================================================================
    slide11 = prs.slides.add_slide(blank_layout)
    add_header(slide11, "Six-Phase Research and Engineering Roadmap", "Project Timeline")

    phases = [
        ("Phase 1: Protocol Stabilization (Current)", "Resolve Issue C (terminal checkpoint policy), bundle source metadata in export_backbone() (Issue A), align seeds."),
        ("Phase 2: Multi-Seed Benchmark Execution (Q4 2026)", "Run experiments/run_transfer_experiments.py across all 5 seeds and all budgets on SWaT A8."),
        ("Phase 3: Statistical Analysis (Q4 2026)", "Compute mean, standard deviation, bootstrap confidence intervals, and paired Wilcoxon tests for Hypotheses 1 and 2."),
        ("Phase 4: Architectural Extensions (Q1 2027)", "Implement modality-grouped sensor adapters (Flow, Level, Pressure, Chemical) and physics-informed constraints."),
        ("Phase 5: Bidirectional Physical Validation (Q2 2027)", "Evaluate reverse cross-facility transfer (SWaT → WADI) across physical historian sensor telemetry."),
        ("Phase 6: Final Reporting & Reproducibility (Q2 2027)", "Compile verified empirical tables, complete reproducibility artifacts, and prepare final submission.")
    ]

    for idx, (p_title, p_desc) in enumerate(phases):
        p_top = 1.6 + idx * 0.88
        add_card(slide11, 0.8, p_top, 11.733, 0.78)
        tb = slide11.shapes.add_textbox(Inches(1.0), Inches(p_top + 0.06), Inches(11.3), Inches(0.68))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = p_title
        p.font.name = 'Georgia'
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = C_NAVY
        p2 = tf.add_paragraph()
        p2.text = p_desc
        p2.font.name = 'Calibri'
        p2.font.size = Pt(9.5)
        p2.font.color.rgb = C_DARK

    # =========================================================================
    # SLIDE 12: CONCLUSION & SUMMARY OF FINDINGS
    # =========================================================================
    slide12 = prs.slides.add_slide(blank_layout)
    add_header(slide12, "Summary: Current Research Status & Scientific Posture", "Conclusion")

    add_card(slide12, 0.8, 1.6, 11.733, 5.2, bg_color=RGBColor(248, 250, 252), border_color=C_SLATE_BLUE)
    tb = slide12.shapes.add_textbox(Inches(1.2), Inches(1.85), Inches(10.9), Inches(4.7))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = "EXECUTIVE SCIENTIFIC VERDICT"
    p.font.name = 'Georgia'
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    conclusions = [
        ("Foundations Verified:", "Core data pipeline, hybrid masked SSL pretraining (WADI val MSE 0.1894), bottleneck adapters (8.35% trainable), timestamp scoring, and Kuhn-Munkres matching pass all 60 automated tests."),
        ("Data Leakage Eliminated:", "Pre-audit normalization leakage and window boundary overlap have been replaced by raw-timeline partitioning and physical >= 128-row embargo gaps."),
        ("Domain Focus Clarified:", "All experiments strictly target physical SCADA/PLC historian telemetry (WADI A2 and SWaT A8); unused pcap network capture files and unrelated external benchmarks have been excluded."),
        ("Legacy Outputs Quarantined:", "Unreproduced historical results are isolated under legacy_unverified/; no empirical claims are overstated prior to post-hardening benchmark execution."),
        ("Immediate Next Action:", "Resolve Issue C terminal checkpointing, execute multi-seed runs on real SWaT telemetry, and complete Q4 2026 statistical evaluation.")
    ]
    for c_title, c_text in conclusions:
        p2 = tf.add_paragraph()
        p2.text = "• " + c_title + " "
        p2.font.name = 'Calibri'
        p2.font.size = Pt(11)
        p2.font.bold = True
        p2.font.color.rgb = C_NAVY
        r = p2.add_run()
        r.text = c_text
        r.font.bold = False
        r.font.color.rgb = C_DARK

    prs.save(pptx_path)
    print(f"Successfully generated PowerPoint presentation: {pptx_path}")

if __name__ == '__main__':
    out_pptx = r"F:\ORBIT_Dataset\ORBIT_RESEARCH_PROGRESS_REPORT\ORBIT_Research_Progress_Presentation.pptx"
    create_orbit_presentation(out_pptx)
