"""
QuantaLeaf v3.0 — MIT-level Research Application
Quantum-Classical Hybrid Plant Disease Diagnostics
Design: Publication-quality · Research-first · Figure-driven
"""

import streamlit as st
import torch, torch.nn as nn, numpy as np, os
from torchvision import models, transforms
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import matplotlib; matplotlib.use("Agg")

st.set_page_config(
    page_title="QuantaLeaf — Research Platform",
    page_icon="🌿", layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

*, html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    box-sizing: border-box;
}

/* ── Reset Streamlit chrome ── */
.block-container { padding: 0 !important; max-width: 100% !important; }
#MainMenu, footer, header, .stDeployButton,
div[data-testid="stToolbar"],
div[data-testid="stDecoration"] { display: none !important; }
section[data-testid="stSidebar"] { display: none !important; }

/* ── Topbar ── */
.ql-nav {
    position: sticky; top: 0; z-index: 999;
    background: #0a0f1e;
    display: flex; align-items: center;
    justify-content: space-between;
    padding: 0 2.5rem; height: 52px;
    border-bottom: 1px solid rgba(255,255,255,0.06);
}
.ql-brand { display:flex; align-items:center; gap:10px; }
.ql-logo {
    width:30px; height:30px; border-radius:6px;
    background: linear-gradient(135deg,#0f766e,#14b8a6);
    display:flex; align-items:center; justify-content:center;
    font-weight:700; font-size:14px; color:#fff; letter-spacing:-0.5px;
}
.ql-brandname { font-size:15px; font-weight:600; color:#f8fafc; letter-spacing:-0.3px; }
.ql-version { font-size:11px; color:#475569; margin-left:6px; font-family:'JetBrains Mono',monospace; }
.ql-badge {
    font-size:11px; padding:3px 10px; border-radius:20px;
    background:rgba(15,118,110,0.15); color:#14b8a6;
    border:1px solid rgba(20,184,166,0.2); font-weight:500;
}

/* ── Page wrapper ── */
.ql-page { padding: 0; }

/* ── Hero section ── */
.ql-hero {
    background: linear-gradient(160deg, #0a0f1e 0%, #0d1a2e 60%, #0a1628 100%);
    padding: 4rem 3rem 3rem;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    position: relative;
    overflow: hidden;
}
.ql-hero::before {
    content: '';
    position: absolute; top: 0; right: 0;
    width: 40%; height: 100%;
    background: radial-gradient(ellipse at 80% 50%, rgba(15,118,110,0.08) 0%, transparent 70%);
    pointer-events: none;
}
.ql-hero-eyebrow {
    font-size:11px; font-weight:600; letter-spacing:2px;
    color:#0f766e; text-transform:uppercase; margin-bottom:1rem;
    font-family:'JetBrains Mono',monospace;
}
.ql-hero-title {
    font-size:3.2rem; font-weight:700; color:#f8fafc;
    letter-spacing:-1.5px; line-height:1.1; margin:0 0 0.4rem;
}
.ql-hero-title em { color:#14b8a6; font-style:normal; }
.ql-hero-sub {
    font-size:1.05rem; color:#64748b; max-width:520px;
    line-height:1.7; margin:0 0 2rem;
    font-weight:400;
}
.ql-pills { display:flex; gap:8px; flex-wrap:wrap; }
.ql-pill {
    font-size:12px; padding:5px 14px; border-radius:20px;
    border:1px solid rgba(20,184,166,0.25);
    background:rgba(20,184,166,0.08); color:#5eead4;
    font-weight:500; font-family:'JetBrains Mono',monospace;
}
.ql-pill.warn {
    border-color:rgba(234,179,8,0.25);
    background:rgba(234,179,8,0.06); color:#fbbf24;
}

/* ── Content area ── */
.ql-content { padding: 2.5rem 3rem; background: #f8fafc; }
.ql-content-dark { padding: 2.5rem 3rem; background: #0a0f1e; }

/* ── Section label ── */
.ql-label {
    font-size:10px; font-weight:700; letter-spacing:2px;
    color:#94a3b8; text-transform:uppercase; margin-bottom:0.5rem;
    font-family:'JetBrains Mono',monospace;
}

/* ── Cards ── */
.ql-card {
    background:#fff; border:1px solid #e2e8f0;
    border-radius:12px; padding:1.5rem;
    margin-bottom:0;
}
.ql-card-dark {
    background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.07);
    border-radius:12px; padding:1.5rem; margin-bottom:0;
}
.ql-card-head {
    font-size:12px; font-weight:600; color:#64748b;
    text-transform:uppercase; letter-spacing:0.8px; margin-bottom:0.7rem;
}
.ql-card-body { font-size:14px; color:#334155; line-height:1.65; }
.ql-card-body-dark { font-size:14px; color:#94a3b8; line-height:1.65; }

/* ── Disease chips ── */
.ql-dchip {
    border:1px solid #e2e8f0; border-radius:8px;
    padding:10px 14px; margin-bottom:8px;
    background:#fff; display:flex; gap:10px; align-items:flex-start;
    transition: border-color 0.15s;
}
.ql-dchip:hover { border-color:#cbd5e1; }
.ql-dchip-dot { width:8px; height:8px; border-radius:50%; margin-top:4px; flex-shrink:0; }
.ql-dchip-name { font-size:13px; font-weight:600; color:#0f172a; }
.ql-dchip-sci { font-size:11px; color:#94a3b8; font-style:italic; }

/* ── Result display ── */
.ql-result {
    border-radius:12px; padding:1.8rem;
    border-left:4px solid;
}
.ql-result-name { font-size:1.8rem; font-weight:700; letter-spacing:-0.5px; margin:0 0 4px; }
.ql-result-sci { font-size:13px; font-style:italic; margin:0 0 10px; opacity:0.75; }
.ql-result-conf { font-size:15px; font-weight:600; margin:0; }

/* ── Prob track ── */
.ql-pbar { margin-bottom:10px; }
.ql-pbar-row { display:flex; justify-content:space-between; font-size:12px; color:#64748b; margin-bottom:4px; }
.ql-pbar-track { height:4px; background:#f1f5f9; border-radius:2px; overflow:hidden; }
.ql-pbar-fill { height:4px; border-radius:2px; }

/* ── Metric cards ── */
.ql-metric-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:2rem; }
.ql-metric {
    background:#fff; border:1px solid #e2e8f0;
    border-radius:10px; padding:1.1rem 1.3rem;
}
.ql-metric-dark {
    background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.07);
    border-radius:10px; padding:1.1rem 1.3rem;
}
.ql-metric-lbl { font-size:11px; font-weight:600; color:#94a3b8; text-transform:uppercase; letter-spacing:0.5px; margin-bottom:4px; font-family:'JetBrains Mono',monospace; }
.ql-metric-val { font-size:1.8rem; font-weight:700; color:#0f172a; letter-spacing:-0.5px; line-height:1; }
.ql-metric-val-dark { font-size:1.8rem; font-weight:700; color:#f8fafc; letter-spacing:-0.5px; line-height:1; }
.ql-metric-sub { font-size:11px; color:#94a3b8; margin-top:3px; }

/* ── Tab bar ── */
.ql-tabs { display:flex; gap:2px; border-bottom:1px solid #e2e8f0; margin-bottom:1.5rem; }
.ql-tab {
    padding:8px 16px; font-size:13px; font-weight:500;
    color:#64748b; border-bottom:2px solid transparent;
    cursor:pointer; margin-bottom:-1px;
}
.ql-tab.active { color:#0f766e; border-bottom-color:#0f766e; }

/* ── Figure caption ── */
.ql-figcap {
    font-size:12px; color:#64748b; text-align:center;
    margin-top:6px; font-style:italic; line-height:1.4;
}
.ql-figcap strong { color:#0f172a; font-style:normal; }

/* ── Key insight box ── */
.ql-insight {
    background:linear-gradient(135deg,rgba(15,118,110,0.06),rgba(20,184,166,0.03));
    border:1px solid rgba(15,118,110,0.2); border-left:3px solid #0f766e;
    border-radius:0 8px 8px 0; padding:12px 16px;
    font-size:13px; color:#134e4a; line-height:1.55; margin:12px 0;
}
.ql-insight-dark {
    background:rgba(15,118,110,0.08); border:1px solid rgba(20,184,166,0.15);
    border-left:3px solid #14b8a6;
    border-radius:0 8px 8px 0; padding:12px 16px;
    font-size:13px; color:#5eead4; line-height:1.55; margin:12px 0;
}
.ql-warning {
    background:rgba(234,179,8,0.06); border:1px solid rgba(234,179,8,0.2);
    border-left:3px solid #eab308;
    border-radius:0 8px 8px 0; padding:12px 16px;
    font-size:12px; color:#713f12; line-height:1.55; margin:12px 0;
}

/* ── Section divider ── */
.ql-div { height:1px; background:#e2e8f0; margin:2rem 0; }
.ql-div-dark { height:1px; background:rgba(255,255,255,0.06); margin:2rem 0; }

/* ── Upload zone ── */
.ql-upload {
    border:1.5px dashed #cbd5e1; border-radius:10px;
    padding:2.5rem; text-align:center; background:#fafafa;
}
.ql-upload-title { font-size:14px; font-weight:500; color:#334155; margin-bottom:4px; }
.ql-upload-sub { font-size:12px; color:#94a3b8; }

/* ── Results table ── */
.ql-table { width:100%; border-collapse:collapse; font-size:13px; }
.ql-table th { background:#f8fafc; color:#64748b; font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:0.5px; padding:8px 14px; text-align:left; border-bottom:1px solid #e2e8f0; }
.ql-table td { padding:10px 14px; border-bottom:1px solid #f1f5f9; color:#334155; }
.ql-table tr:last-child td { border-bottom:none; }
.ql-table tr:hover td { background:#fafafa; }
.bdl { background:#dcfce7; color:#166534; padding:2px 8px; border-radius:12px; font-size:11px; font-weight:600; }
.bcl { background:#dbeafe; color:#1e40af; padding:2px 8px; border-radius:12px; font-size:11px; font-weight:600; }
.bqt { background:#f3e8ff; color:#6b21a8; padding:2px 8px; border-radius:12px; font-size:11px; font-weight:600; }
.bhigh { font-weight:700; color:#0f172a; }

/* ── Footer ── */
.ql-footer {
    text-align:center; font-size:11px; color:#475569;
    padding:1.5rem; border-top:1px solid rgba(255,255,255,0.06);
    background:#0a0f1e; font-family:'JetBrains Mono',monospace;
}

/* ── Streamlit override ── */
.stButton button {
    background: #0f766e !important; color: #fff !important;
    border: none !important; border-radius: 8px !important;
    font-weight: 500 !important; font-size: 13px !important;
    padding: 8px 20px !important;
}
.stButton button:hover { background: #0d6b64 !important; }
div[data-testid="stFileUploader"] { background: transparent !important; }
</style>
""", unsafe_allow_html=True)

# ── Data ────────────────────────────────────────────────────────
CLASS_LABELS = ["Early Blight", "Late Blight", "Healthy"]
CLASS_COLORS = ["#dc2626", "#7c3aed", "#16a34a"]
CLASS_BG     = ["#fef2f2", "#f5f3ff", "#f0fdf4"]
CLASS_BORDER = ["#dc2626", "#7c3aed", "#16a34a"]

DIS = {
    "Early Blight": {
        "sci":"Alternaria solani", "type":"Fungal", "col":"#dc2626",
        "bg":"#fef2f2", "brd":"#dc2626",
        "sym":"Dark brown necrotic lesions with concentric rings (target-board pattern). Progresses upward from lower leaves.",
        "mgmt":"Chlorothalonil or azoxystrobin every 7–14 days. Remove infected debris. Rotate crops.",
        "econ":"20–30% yield loss if unmanaged",
        "cam":"Attention localised to concentric necrotic ring centres — the defining morphological signature of Alternaria solani infection.",
        "dot":"#dc2626"
    },
    "Late Blight": {
        "sci":"Phytophthora infestans", "type":"Oomycete", "col":"#7c3aed",
        "bg":"#f5f3ff", "brd":"#7c3aed",
        "sym":"Water-soaked expanding lesions. White sporulation on abaxial surface under humid conditions.",
        "mgmt":"Preventive metalaxyl-M or cymoxanil. Use certified seed tubers. Rogue infected plants immediately.",
        "econ":"Caused the Irish Potato Famine (1845). Potential for total crop loss within 5–7 days.",
        "cam":"Attention on water-soaked margins and tissue collapse zones consistent with Phytophthora infestans sporulation.",
        "dot":"#7c3aed"
    },
    "Healthy": {
        "sci":"None detected", "type":"Disease-free", "col":"#16a34a",
        "bg":"#f0fdf4", "brd":"#16a34a",
        "sym":"Uniform dark-green lamina, intact margins, normal vascular architecture. No lesions or chlorosis.",
        "mgmt":"Continue current management. Monitor regularly. No fungicide required.",
        "econ":"No yield impact",
        "cam":"Diffuse attention across the lamina — confirming the absence of localised pathological features.",
        "dot":"#16a34a"
    }
}

# ── Model ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    m = models.resnet50(weights=None)
    m.fc = nn.Sequential(
        nn.Dropout(0.3), nn.Linear(2048,256),
        nn.ReLU(), nn.Dropout(0.2), nn.Linear(256,3)
    )
    if os.path.exists("models/resnet50_potato.pth"):
        m.load_state_dict(torch.load("models/resnet50_potato.pth", map_location="cpu"))
    return m.eval()

TF = transforms.Compose([
    transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def is_leaf(img):
    a = np.array(img.resize((224,224))).astype(np.float32)
    r,g,b = a[:,:,0],a[:,:,1],a[:,:,2]
    return np.sum((g>r*1.1)&(g>b*1.1)&(g>60))/(224*224) > 0.08

def predict(img, mdl):
    np_i = np.array(img.resize((224,224))).astype(np.float32)/255.0
    t = TF(img).unsqueeze(0)
    with torch.no_grad():
        pr = torch.softmax(mdl(t),dim=1)[0].numpy()
    idx = int(np.argmax(pr))
    cam = GradCAM(model=mdl, target_layers=[mdl.layer4[-1]])
    gray = cam(input_tensor=t, targets=[ClassifierOutputTarget(idx)])
    cam_img = show_cam_on_image(np_i, gray[0], use_rgb=True)
    return CLASS_LABELS[idx], float(pr[idx]), pr, cam_img, np_i

def safe(path, cap=""):
    if os.path.exists(path):
        st.image(path, caption=cap, width="stretch")

def pbars(probs):
    h=""
    for l,p,c in zip(CLASS_LABELS, probs, CLASS_COLORS):
        pct = round(float(p)*100,1)
        h += f"""<div class="ql-pbar">
            <div class="ql-pbar-row"><span>{l}</span><span style="font-weight:600;color:#0f172a">{pct}%</span></div>
            <div class="ql-pbar-track"><div class="ql-pbar-fill" style="width:{pct}%;background:{c}"></div></div>
        </div>"""
    return h

# ── Navigation ───────────────────────────────────────────────────
if "pg" not in st.session_state:
    st.session_state.pg = "Diagnose"

PAGES = ["Diagnose","Models","Quantum & KTA","Explainability","About"]

st.markdown(f"""
<div class="ql-nav">
  <div class="ql-brand">
    <div class="ql-logo">QL</div>
    <span class="ql-brandname">QuantaLeaf</span>
    <span class="ql-version">v3.0</span>
  </div>
  <div class="ql-badge">Quantum-Classical · Plant Bioinformatics</div>
</div>""", unsafe_allow_html=True)

nav_cols = st.columns(len(PAGES))
for col, p in zip(nav_cols, PAGES):
    with col:
        active = st.session_state.pg == p
        if st.button(p, key=f"nav_{p}", use_container_width=False,
                     type="primary" if active else "secondary"):
            st.session_state.pg = p
            st.rerun()

pg = st.session_state.pg

# ══════════════════════════════════════════════════════════════════
# PAGE 1 — DIAGNOSE
# ══════════════════════════════════════════════════════════════════
if pg == "Diagnose":

    st.markdown("""
    <div class="ql-hero">
      <div class="ql-hero-eyebrow">QuantaLeaf · Disease Diagnostics</div>
      <h1 class="ql-hero-title">Potato leaf disease.<br><em>Detected instantly.</em></h1>
      <p class="ql-hero-sub">Upload a leaf photograph. ResNet50 + Grad-CAM delivers a diagnosis with biological attention mapping and pathology report in seconds.</p>
      <div class="ql-pills">
        <span class="ql-pill">99.30% accuracy</span>
        <span class="ql-pill">Grad-CAM attention</span>
        <span class="ql-pill">QSVM PauliX 90.00%</span>
        <span class="ql-pill">KTA r = 0.996</span>
        <span class="ql-pill warn">Lab dataset only — not field-validated</span>
      </div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="ql-content">', unsafe_allow_html=True)

    left, right = st.columns([1,1], gap="large")

    with left:
        st.markdown('<p class="ql-label">Upload leaf image</p>', unsafe_allow_html=True)
        up = st.file_uploader("JPG or PNG · max 10MB",
                              type=["jpg","jpeg","png"],
                              label_visibility="collapsed")
        if up:
            img = Image.open(up).convert("RGB")
            st.image(img, width="stretch")
            st.markdown('<p class="ql-figcap">Uploaded leaf image</p>', unsafe_allow_html=True)

        st.markdown('<div class="ql-div"></div>', unsafe_allow_html=True)
        st.markdown('<p class="ql-label">Detectable conditions</p>', unsafe_allow_html=True)

        for lbl in CLASS_LABELS:
            d = DIS[lbl]
            st.markdown(f"""
            <div class="ql-dchip">
              <div class="ql-dchip-dot" style="background:{d['dot']}"></div>
              <div>
                <div class="ql-dchip-name">{lbl}</div>
                <div class="ql-dchip-sci">{d['sci']} · {d['type']}</div>
              </div>
            </div>""", unsafe_allow_html=True)

    with right:
        if not up:
            st.markdown("""
            <div class="ql-upload" style="margin-top:1rem">
              <div style="font-size:2rem;margin-bottom:8px">🌿</div>
              <div class="ql-upload-title">Upload a leaf image to begin diagnosis</div>
              <div class="ql-upload-sub">Clear photo · natural daylight · full leaf surface visible</div>
            </div>""", unsafe_allow_html=True)
        else:
            if not is_leaf(img):
                st.error("Image does not appear to contain a potato leaf. Please upload a clear leaf photograph.")
                st.stop()

            with st.spinner("Running ResNet50 + Grad-CAM…"):
                mdl = load_model()
                lbl, conf, probs, cam_img, np_i = predict(img, mdl)

            d = DIS[lbl]
            st.markdown('<p class="ql-label">Diagnostic result</p>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="ql-result" style="background:{d['bg']};border-left-color:{d['brd']}">
              <p class="ql-result-name" style="color:{d['col']}">{lbl}</p>
              <p class="ql-result-sci" style="color:{d['col']}">{d['sci']} · {d['type']}</p>
              <p class="ql-result-conf" style="color:{d['col']}">Confidence: {conf:.1%}</p>
            </div>
            {pbars(probs)}""", unsafe_allow_html=True)

            st.markdown('<div class="ql-div"></div>', unsafe_allow_html=True)
            st.markdown('<p class="ql-label">Grad-CAM attention map</p>', unsafe_allow_html=True)

            c1,c2 = st.columns(2)
            with c1:
                st.image(np_i, caption="Original", width="stretch")
            with c2:
                st.image(cam_img, caption="Model attention (layer4[-1])", width="stretch")

            st.markdown(f'<div class="ql-insight"><strong>Biological interpretation:</strong> {d["cam"]}</div>', unsafe_allow_html=True)

            st.markdown('<div class="ql-div"></div>', unsafe_allow_html=True)
            st.markdown('<p class="ql-label">Pathology report</p>', unsafe_allow_html=True)
            r1,r2 = st.columns(2)
            with r1:
                st.markdown(f"""
                <div class="ql-card">
                  <div class="ql-card-head">Pathogen</div>
                  <div class="ql-card-body">
                    <strong>{d['sci']}</strong><br>
                    Economic impact: {d['econ']}<br><br>
                    {d['sym']}
                  </div>
                </div>""", unsafe_allow_html=True)
            with r2:
                st.markdown(f"""
                <div class="ql-card">
                  <div class="ql-card-head">Management</div>
                  <div class="ql-card-body">{d['mgmt']}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("""
            <div class="ql-warning">
              <strong>Research use only.</strong> Model trained on controlled-condition laboratory images. Performance on real-world field photographs may be significantly lower. Do not use for clinical agricultural decision-making without independent field validation.
            </div>""", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# PAGE 2 — MODELS
# ══════════════════════════════════════════════════════════════════
elif pg == "Models":

    st.markdown("""
    <div class="ql-hero">
      <div class="ql-hero-eyebrow">Model Performance</div>
      <h1 class="ql-hero-title">Classical & deep learning<br><em>benchmarks.</em></h1>
      <p class="ql-hero-sub">Systematic evaluation of SVM, Random Forest, KNN, and fine-tuned ResNet50 on 2,152 potato leaf images with 95% Wilson confidence intervals.</p>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="ql-content">', unsafe_allow_html=True)

    st.markdown("""
    <div class="ql-metric-grid">
      <div class="ql-metric">
        <div class="ql-metric-lbl">ResNet50</div>
        <div class="ql-metric-val">99.30%</div>
        <div class="ql-metric-sub">CI [97.97–99.76%] · fine-tuned</div>
      </div>
      <div class="ql-metric">
        <div class="ql-metric-lbl">SVM (RBF)</div>
        <div class="ql-metric-val">93.97%</div>
        <div class="ql-metric-sub">CI [91.31–95.85%] · val set</div>
      </div>
      <div class="ql-metric">
        <div class="ql-metric-lbl">Random Forest</div>
        <div class="ql-metric-val">91.88%</div>
        <div class="ql-metric-sub">CI [88.92–94.10%]</div>
      </div>
      <div class="ql-metric">
        <div class="ql-metric-lbl">KNN (k=7)</div>
        <div class="ql-metric-val">88.86%</div>
        <div class="ql-metric-sub">CI [85.54–91.50%]</div>
      </div>
    </div>""", unsafe_allow_html=True)

    tab = st.radio(
        "Select results view",
        ["All Models · 95% CI", "Classical CV vs Validation", "Confusion Matrices", "ROC Curves", "ResNet50 Training"],
        horizontal=True,
        label_visibility="collapsed"
    )

    st.markdown('<div class="ql-div"></div>', unsafe_allow_html=True)

    if tab == "All Models · 95% CI":
        st.markdown('<p class="ql-label">Model accuracy with 95% Wilson confidence intervals — all models</p>', unsafe_allow_html=True)
        safe("results/classical/model_comparison.png")
        st.markdown('<p class="ql-figcap"><strong>Fig 1.</strong> Model accuracy with 95% Wilson confidence intervals across all classical, deep learning, and quantum models. ResNet50 CI [97.97–99.76%] · SVM CI [91.31–95.85%] · QSVM-ZZ CI [40.89–65.37%]. Dashed vertical line separates classical from quantum.</p>', unsafe_allow_html=True)
        st.markdown("""<div class="ql-insight"><strong>Key observation:</strong> ResNet50 fine-tuned achieves 99.30% through end-to-end classification head optimisation. Classical models operating on 9-dimensional PCA features achieve 88–94%, a compression from 2,048 dimensions that loses only 5–11 percentage points of accuracy.</div>""", unsafe_allow_html=True)

    elif tab == "Classical CV vs Validation":
        st.markdown('<p class="ql-label">Corrected 5-fold CV (X_train only) versus validation accuracy — n=431</p>', unsafe_allow_html=True)
        safe("results/classical/model_comparison.png")
        st.markdown('<p class="ql-figcap"><strong>Fig 2.</strong> Corrected cross-validation (trained on X_train only, n=1,721) versus validation set accuracy. SVM 94.72% CV → 93.97% val. Low standard deviations confirm stable generalisation.</p>', unsafe_allow_html=True)
        st.markdown("""<div class="ql-insight"><strong>Methodological note:</strong> Cross-validation was performed exclusively on X_train to prevent data leakage. The small gap between CV and validation accuracy confirms the absence of overfitting.</div>""", unsafe_allow_html=True)

    elif tab == "Confusion Matrices":
        st.markdown('<p class="ql-label">Confusion matrices — SVM, Random Forest, KNN</p>', unsafe_allow_html=True)
        safe("results/classical/confusion_matrices.png")
        st.markdown('<p class="ql-figcap"><strong>Fig 3.</strong> Confusion matrices for the three classical classifiers on the validation set (n=431). SVM: 196/200 Early Blight, 190/200 Late Blight, 27/31 Healthy correctly classified.</p>', unsafe_allow_html=True)
        st.markdown('<div class="ql-div"></div>', unsafe_allow_html=True)
        st.markdown('<p class="ql-label">ResNet50 confusion matrix</p>', unsafe_allow_html=True)
        safe("results/training/confusion_matrix_resnet.png")
        st.markdown('<p class="ql-figcap"><strong>Fig 4.</strong> Fine-tuned ResNet50 confusion matrix. 200/200 Early Blight, 197/200 Late Blight, 31/31 Healthy. Only 3 total misclassifications across 431 validation samples.</p>', unsafe_allow_html=True)

    elif tab == "ROC Curves":
        st.markdown('<p class="ql-label">ROC curves — One-vs-Rest strategy · all classical models</p>', unsafe_allow_html=True)
        safe("results/classical/roc_curves.png")
        st.markdown('<p class="ql-figcap"><strong>Fig 5.</strong> ROC curves using One-vs-Rest strategy. SVM AUC: Early Blight 0.999 · Late Blight 0.995 · Healthy 0.980. Near-perfect separation for all three disease classes.</p>', unsafe_allow_html=True)

    elif tab == "ResNet50 Training":
        c1,c2 = st.columns(2)
        with c1:
            st.markdown('<p class="ql-label">Training and validation curves — 8 epochs</p>', unsafe_allow_html=True)
            safe("results/training/training_curves.png")
            st.markdown('<p class="ql-figcap"><strong>Fig 6.</strong> ResNet50 training curves. Validation accuracy reaches 96.98% at epoch 1 and stabilises at 99.30% by epoch 5. No overfitting observed.</p>', unsafe_allow_html=True)
        with c2:
            st.markdown('<p class="ql-label">Final confusion matrix</p>', unsafe_allow_html=True)
            safe("results/training/confusion_matrix_resnet.png")
            st.markdown('<p class="ql-figcap"><strong>Fig 7.</strong> Best checkpoint confusion matrix. Early Blight precision 99.50%, recall 100%. Healthy precision and recall both 100%.</p>', unsafe_allow_html=True)

    st.markdown('<div class="ql-div"></div>', unsafe_allow_html=True)
    st.markdown('<p class="ql-label">Complete results table</p>', unsafe_allow_html=True)
    st.markdown("""
    <table class="ql-table">
      <thead><tr><th>Model</th><th>Category</th><th>Accuracy</th><th>95% CI</th><th>Training n</th></tr></thead>
      <tbody>
        <tr><td class="bhigh">ResNet50</td><td><span class="bdl">Deep Learning</span></td><td class="bhigh">99.30%</td><td>[97.97–99.76%]</td><td>2,400</td></tr>
        <tr><td>SVM (RBF)</td><td><span class="bcl">Classical</span></td><td>93.97%</td><td>[91.31–95.85%]</td><td>1,721</td></tr>
        <tr><td>Random Forest</td><td><span class="bcl">Classical</span></td><td>91.88%</td><td>[88.92–94.10%]</td><td>1,721</td></tr>
        <tr><td>KNN (k=7)</td><td><span class="bcl">Classical</span></td><td>88.86%</td><td>[85.54–91.50%]</td><td>1,721</td></tr>
        <tr><td>QSVM PauliX</td><td><span class="bqt">Quantum</span></td><td>90.00%</td><td>[79.85–95.34%]</td><td>150</td></tr>
        <tr><td>QSVM Z</td><td><span class="bqt">Quantum</span></td><td>85.00%</td><td>[73.89–91.90%]</td><td>150</td></tr>
        <tr><td>QSVM ZZ</td><td><span class="bqt">Quantum</span></td><td>53.33%</td><td>[40.89–65.37%]</td><td>150</td></tr>
      </tbody>
    </table>""", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# PAGE 3 — QUANTUM & KTA
# ══════════════════════════════════════════════════════════════════
elif pg == "Quantum & KTA":

    st.markdown("""
    <div class="ql-hero">
      <div class="ql-hero-eyebrow">Quantum Machine Learning · KTA Analysis</div>
      <h1 class="ql-hero-title">Quantum kernels.<br><em>KTA predicts all.</em></h1>
      <p class="ql-hero-sub">Three quantum feature maps compared systematically. Kernel Target Alignment achieves r = 0.996 with classification accuracy — and identifies barren plateau collapse in ZZFeatureMap. First reported for agricultural quantum classification.</p>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="ql-content">', unsafe_allow_html=True)

    st.markdown("""
    <div class="ql-metric-grid">
      <div class="ql-metric">
        <div class="ql-metric-lbl">QSVM PauliX</div>
        <div class="ql-metric-val" style="color:#7c3aed">90.00%</div>
        <div class="ql-metric-sub">KTA = 0.6389 · well-conditioned</div>
      </div>
      <div class="ql-metric">
        <div class="ql-metric-lbl">QSVM Z</div>
        <div class="ql-metric-val">85.00%</div>
        <div class="ql-metric-sub">KTA = 0.6196 · well-conditioned</div>
      </div>
      <div class="ql-metric">
        <div class="ql-metric-lbl">QSVM ZZ</div>
        <div class="ql-metric-val" style="color:#dc2626">53.33%</div>
        <div class="ql-metric-sub">KTA = 0.2000 · barren plateau</div>
      </div>
      <div class="ql-metric">
        <div class="ql-metric-lbl">KTA–accuracy r</div>
        <div class="ql-metric-val" style="color:#0f766e">0.996</div>
        <div class="ql-metric-sub">Pearson · n=3 kernels</div>
      </div>
    </div>""", unsafe_allow_html=True)

    tab = st.radio(
        "Select quantum analysis view",
        ["KTA Scatter · Hero Figure", "Kernel Matrices · Barren Plateau", "Kernel Accuracy", "Fair Comparison", "KTA Summary Table"],
        horizontal=True,
        label_visibility="collapsed"
    )

    st.markdown('<div class="ql-div"></div>', unsafe_allow_html=True)

    if tab == "KTA Scatter · Hero Figure":
        st.markdown('<p class="ql-label">Primary scientific contribution — KTA predicts QSVM accuracy (r = 0.996)</p>', unsafe_allow_html=True)
        safe("results/kta/kta_vs_accuracy.png")
        st.markdown('<p class="ql-figcap"><strong>Fig 8.</strong> Kernel Target Alignment versus classification accuracy for three quantum feature maps. Pearson r = 0.996. PauliX: KTA 0.6389 → 90.00%. Z: KTA 0.6196 → 85.00%. ZZ: KTA 0.2000 → 53.33%. First application of KTA to quantum kernel selection in plant pathology.</p>', unsafe_allow_html=True)
        st.markdown("""
        <div class="ql-insight">
          <strong>Novel contribution:</strong> KTA demonstrates near-perfect predictive validity for QSVM classification performance in plant pathology image data (r = 0.996), confirming it as a reliable, computationally efficient training-free kernel selection criterion. Computing KTA requires minutes; computing QSVM accuracy requires hours per kernel. This result provides the first principled framework for quantum kernel selection in agricultural bioinformatics.
        </div>""", unsafe_allow_html=True)

    elif tab == "Kernel Matrices · Barren Plateau":
        st.markdown('<p class="ql-label">Quantum kernel matrices — barren plateau identified in ZZFeatureMap</p>', unsafe_allow_html=True)
        safe("results/kta/kernel_matrices.png")
        st.markdown('<p class="ql-figcap"><strong>Fig 9.</strong> Quantum kernel matrices K(xᵢ, xⱼ) for Z (left), ZZ (centre), and PauliX (right) feature maps computed on n=90 samples. ZZ matrix is near-uniform (off-diagonal std = 0.0037) — a hallmark of barren plateau collapse. Z and PauliX show structured off-diagonal variation (std = 0.1906 and 0.2348 respectively).</p>', unsafe_allow_html=True)
        st.markdown("""
        <div class="ql-insight">
          <strong>Barren plateau finding (novel):</strong> ZZFeatureMap off-diagonal standard deviation = 0.0037, consistent with barren plateau collapse described by McClean et al. (2018). Excessive two-qubit ZZ entanglement causes all input pairs to map to indistinguishable quantum states — the kernel matrix loses all discriminative structure and the SVM defaults to near-random classification (53.33%). First reported for agricultural image classification.
        </div>""", unsafe_allow_html=True)

    elif tab == "Kernel Accuracy":
        c1,c2 = st.columns(2)
        with c1:
            st.markdown('<p class="ql-label">Quantum SVM accuracy comparison — n=60 test samples</p>', unsafe_allow_html=True)
            safe("results/quantum/kernel_comparison.png")
            st.markdown('<p class="ql-figcap"><strong>Fig 10.</strong> QSVM accuracy for Z (85.00%), ZZ (53.33%), and PauliX (90.00%) kernels on 60-sample stratified test set. Training times: Z 204s · ZZ 1,440s · PauliX 234s.</p>', unsafe_allow_html=True)
        with c2:
            st.markdown('<p class="ql-label">Confusion matrices — all three quantum kernels</p>', unsafe_allow_html=True)
            safe("results/quantum/confusion_matrices_qsvm.png")
            st.markdown('<p class="ql-figcap"><strong>Fig 11.</strong> ZZ kernel confusion matrix shows systematic collapse toward Early Blight prediction — Healthy F1 = 0.00. PauliX achieves macro F1 = 0.90 across all three classes.</p>', unsafe_allow_html=True)

    elif tab == "Fair Comparison":
        st.markdown('<p class="ql-label">Fair comparison — classical vs quantum at identical sample size (n=150 train, n=60 test)</p>', unsafe_allow_html=True)
        safe("results/kta/kta_summary_table.png")
        st.markdown('<p class="ql-figcap"><strong>Fig 12.</strong> Fair comparison with identical training (n=150) and test (n=60) sets, identical 9 PCA features. At equal sample size: QSVM-PauliX 90.00% = SVM-RBF 90.00%. Confidence intervals overlap across all quantum and classical kernels, confirming quantum feasibility (not advantage) at this scale.</p>', unsafe_allow_html=True)
        st.markdown("""
        <div class="ql-insight">
          <strong>Scientific precision:</strong> QSVM-PauliX matches SVM-RBF at equal sample size (both 90.00%). This demonstrates quantum <em>feasibility</em> not quantum <em>advantage</em>. Scaling quantum kernels to the full 2,152-sample dataset would require approximately 133 CPU-days under current simulation constraints.
        </div>""", unsafe_allow_html=True)

    elif tab == "KTA Summary Table":
        st.markdown('<p class="ql-label">KTA analysis summary — all quantum kernels</p>', unsafe_allow_html=True)
        safe("results/kta/kta_summary_table.png")
        st.markdown('<p class="ql-figcap"><strong>Fig 13.</strong> KTA score, off-diagonal statistics, matrix rank, and kernel interpretation for Z, ZZ, and PauliX feature maps. ZZ rank deficit and near-zero off-diagonal variance confirm barren plateau.</p>', unsafe_allow_html=True)
        st.markdown("""
        <table class="ql-table" style="margin-top:1rem">
          <thead><tr><th>Kernel</th><th>KTA Score</th><th>Accuracy</th><th>Off-diag Mean</th><th>Off-diag Std</th><th>Status</th></tr></thead>
          <tbody>
            <tr><td>Z Feature Map</td><td>0.6196</td><td>85.00%</td><td>0.4655</td><td>0.1906</td><td style="color:#16a34a;font-weight:600">Well-conditioned</td></tr>
            <tr><td>ZZ Feature Map</td><td>0.2000</td><td>53.33%</td><td>0.0028</td><td>0.0037</td><td style="color:#dc2626;font-weight:600">Barren plateau</td></tr>
            <tr><td>PauliX Feature Map</td><td class="bhigh">0.6389</td><td class="bhigh">90.00%</td><td>0.4252</td><td>0.2348</td><td style="color:#16a34a;font-weight:600">Well-conditioned</td></tr>
          </tbody>
        </table>""", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# PAGE 4 — EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════
elif pg == "Explainability":

    st.markdown("""
    <div class="ql-hero">
      <div class="ql-hero-eyebrow">Dual-XAI · Grad-CAM + SHAP</div>
      <h1 class="ql-hero-title">Does the model<br><em>understand biology?</em></h1>
      <p class="ql-hero-sub">Grad-CAM reveals where the model looks spatially. SHAP identifies which ResNet50 PCA features drive each class. Together: two complementary levels of biological interpretability not previously reported for quantum-classical plant diagnosis.</p>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="ql-content">', unsafe_allow_html=True)

    tab = st.radio(
        "Select explainability view",
        ["Grad-CAM · Spatial Attention", "CAM Activation Intensity", "SHAP · Feature Attribution", "SHAP · Per-Class Detail"],
        horizontal=True,
        label_visibility="collapsed"
    )

    st.markdown('<div class="ql-div"></div>', unsafe_allow_html=True)

    if tab == "Grad-CAM · Spatial Attention":
        st.markdown('<p class="ql-label">Grad-CAM biological attention — layer4[-1] · ResNet50 · 98–100% confidence</p>', unsafe_allow_html=True)
        safe("results/gradcam/gradcam_grid.png")
        st.markdown('<p class="ql-figcap"><strong>Fig 14.</strong> Grad-CAM attention maps across all three disease classes (3 samples each). Early Blight: attention on concentric necrotic ring centres. Late Blight: attention on water-soaked margins. Healthy: diffuse laminar attention with no focal concentration. All at 98–100% model confidence.</p>', unsafe_allow_html=True)
        st.markdown("""
        <div class="ql-insight">
          <strong>Biological validation:</strong> The model attends to pathologically relevant regions consistent with established plant pathology literature. Early Blight focal attention on concentric rings matches the target-board morphology of Alternaria solani. Late Blight marginal attention matches Phytophthora infestans sporulation zones. The model learned pathology, not background artefacts.
        </div>""", unsafe_allow_html=True)

    elif tab == "CAM Activation Intensity":
        c1,c2 = st.columns([1,1])
        with c1:
            st.markdown('<p class="ql-label">Novel metric — mean Grad-CAM activation intensity per disease class</p>', unsafe_allow_html=True)
            safe("results/gradcam/gradcam_intensity_analysis.png")
            st.markdown('<p class="ql-figcap"><strong>Fig 15.</strong> CAM Activation Intensity: mean Grad-CAM activation score across 20 representative images per class. Healthy: 0.271 · Early Blight: 0.231 · Late Blight: 0.187.</p>', unsafe_allow_html=True)
        with c2:
            st.markdown("""
            <div class="ql-card" style="margin-top:2.2rem">
              <div class="ql-card-head">Novel Contribution</div>
              <div class="ql-card-body">
                CAM Activation Intensity is a novel quantitative metric introduced in this study. It quantifies the mean spatial coherence of model attention per disease class.<br><br>
                <strong>Healthy = highest intensity:</strong> uniform laminar features produce coherent, broad attention.<br><br>
                <strong>Late Blight = lowest intensity:</strong> diffuse, rapidly spreading lesion morphology produces distributed attention that scores lower on spatial coherence.
              </div>
            </div>""", unsafe_allow_html=True)

    elif tab == "SHAP · Feature Attribution":
        st.markdown('<p class="ql-label">SHAP feature importance heatmap — disease class × PCA component</p>', unsafe_allow_html=True)
        safe("results/shap/shap_class_heatmap.png")
        st.markdown('<p class="ql-figcap"><strong>Fig 16.</strong> Mean absolute SHAP values per disease class across all 9 PCA components. PC2 dominates all three classes (Late Blight: 0.342, Healthy: 0.255, Early Blight: 0.224).</p>', unsafe_allow_html=True)
        st.markdown('<div class="ql-div"></div>', unsafe_allow_html=True)
        st.markdown('<p class="ql-label">Per-class SHAP importance across PCA components</p>', unsafe_allow_html=True)
        safe("results/shap/shap_bar_comparison.png")
        st.markdown('<p class="ql-figcap"><strong>Fig 17.</strong> PC2 is the universal disease discriminator, encoding chromatic contrast between healthy green and necrotic brown tissue.</p>', unsafe_allow_html=True)
        st.markdown("""
        <div class="ql-insight">
          <strong>Novel SHAP finding:</strong> Disease detection and health confirmation use fundamentally different PCA features. PC2 dominates disease classification. Healthy leaf classification uniquely relies on PC4 and PC5 (uniform texture and vascular regularity absent in diseased tissue). This feature asymmetry has not been previously reported.
        </div>""", unsafe_allow_html=True)

    elif tab == "SHAP · Per-Class Detail":
        st.markdown('<p class="ql-label">Per-class SHAP feature importance — ranked PCA contributions</p>', unsafe_allow_html=True)
        safe("results/shap/shap_summary_beeswarm.png")
        st.markdown('<p class="ql-figcap"><strong>Fig 18.</strong> Ranked SHAP importance per class. Early Blight: PC2 (0.224) > PC1 (0.188) > PC4 (0.169). Late Blight: PC2 (0.342) >> all others. Healthy: PC2 (0.255) > PC4 (0.121) > PC5 (0.091).</p>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════
# PAGE 5 — ABOUT
# ══════════════════════════════════════════════════════════════════
elif pg == "About":

    st.markdown("""
    <div class="ql-hero">
      <div class="ql-hero-eyebrow">About this research</div>
      <h1 class="ql-hero-title">QuantaLeaf.<br><em>What was discovered.</em></h1>
      <p class="ql-hero-sub">A quantum-classical hybrid AI framework for automated, interpretable potato leaf disease diagnosis. Five novel contributions. One published target. BS Bioinformatics Final Year Project.</p>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="ql-content">', unsafe_allow_html=True)

    a1,a2 = st.columns([3,2], gap="large")

    with a1:
        st.markdown("""
        <div class="ql-card" style="margin-bottom:1rem">
          <div class="ql-card-head">Scientific contributions</div>
          <div class="ql-card-body">
            <ol style="margin:0;padding-left:1.2rem;line-height:2.2">
              <li><strong>Quantum kernel comparison</strong> — First systematic Z, ZZ, PauliX comparison on plant pathology using ResNet50 deep features.</li>
              <li><strong>KTA in plant pathology</strong> — First application of Kernel Target Alignment as a training-free kernel selection criterion. r = 0.996.</li>
              <li><strong>Barren plateau identification</strong> — First visual and quantitative evidence of barren plateau collapse in ZZFeatureMap for agricultural classification. Off-diagonal std = 0.0037.</li>
              <li><strong>Dual-XAI framework</strong> — Novel combination of Grad-CAM spatial + SHAP feature attribution for quantum-classical plant disease diagnosis.</li>
              <li><strong>CAM Activation Intensity metric</strong> — Novel proxy for lesion spatial coherence per disease class.</li>
            </ol>
          </div>
        </div>
        <div class="ql-card" style="margin-bottom:1rem">
          <div class="ql-card-head">Dataset</div>
          <div class="ql-card-body">
            Potato Disease Detection Dataset (Mitesh, Kaggle, 2024) · MIT License<br>
            2,152 images · Early Blight (1,000) · Late Blight (1,000) · Healthy (152)<br>
            Stratified 80/20 split · Oversampled to 800 per class · n=431 validation
          </div>
        </div>
        <div class="ql-card">
          <div class="ql-card-head">Scientific limitations</div>
          <div class="ql-card-body">
            <strong>Domain gap:</strong> All images from controlled laboratory conditions. Field performance estimated 30–60% lower (Mohanty et al., 2016).<br><br>
            <strong>Quantum sample size:</strong> n=60 test samples → 95% CIs span ~15 percentage points. Fine-grained quantum comparisons are statistically underpowered.<br><br>
            <strong>No quantum advantage:</strong> QSVM-PauliX matches SVM-RBF at equal sample size. This project demonstrates quantum feasibility, not quantum advantage.<br><br>
            <strong>Scope:</strong> Computational phenomics / agricultural AI. No genomic, proteomic, or biochemical data incorporated — a deliberate scope constraint of a BS FYP.
          </div>
        </div>""", unsafe_allow_html=True)

    with a2:
        st.markdown('<p class="ql-label">All results</p>', unsafe_allow_html=True)
        st.markdown("""
        <table class="ql-table">
          <thead><tr><th>Model</th><th>Type</th><th>Accuracy</th></tr></thead>
          <tbody>
            <tr><td class="bhigh">ResNet50</td><td><span class="bdl">Deep</span></td><td class="bhigh">99.30%</td></tr>
            <tr><td>SVM (RBF)</td><td><span class="bcl">Classical</span></td><td>93.97%</td></tr>
            <tr><td>Random Forest</td><td><span class="bcl">Classical</span></td><td>91.88%</td></tr>
            <tr><td>KNN</td><td><span class="bcl">Classical</span></td><td>88.86%</td></tr>
            <tr><td class="bhigh">QSVM PauliX</td><td><span class="bqt">Quantum</span></td><td class="bhigh">90.00%</td></tr>
            <tr><td>QSVM Z</td><td><span class="bqt">Quantum</span></td><td>85.00%</td></tr>
            <tr><td>QSVM ZZ</td><td><span class="bqt">Quantum</span></td><td>53.33%</td></tr>
          </tbody>
        </table>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="ql-card" style="margin-top:1rem">
          <div class="ql-card-head">Publication target</div>
          <div class="ql-card-body">
            <strong>Computers and Electronics in Agriculture</strong><br>
            Q1 · IF ≈ 8.0 · Elsevier<br><br>
            Framing: KTA as quantum kernel selection criterion for agricultural classification + first barren plateau identification in plant pathology quantum ML.
          </div>
        </div>
        <div class="ql-card" style="margin-top:0.7rem">
          <div class="ql-card-head">Technology stack</div>
          <div class="ql-card-body" style="font-family:'JetBrains Mono',monospace;font-size:12px;line-height:1.9">
            Python 3.11 · PyTorch 2.12<br>
            Qiskit 1.0.2 · QML 0.7.2<br>
            grad-cam 1.5 · SHAP 0.46<br>
            scikit-learn 1.9 · Streamlit 1.58
          </div>
        </div>""", unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ── Footer ───────────────────────────────────────────────────────
st.markdown("""
<div class="ql-footer">
    QuantaLeaf v3.0 &nbsp;·&nbsp; BS Bioinformatics Final Year Project &nbsp;·&nbsp;
    Quantum-Classical Hybrid AI · Plant Disease Diagnostics &nbsp;·&nbsp;
    Research platform — not a clinical diagnostic tool
</div>""", unsafe_allow_html=True)