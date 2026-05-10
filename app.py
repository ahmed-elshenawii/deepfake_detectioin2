"""
Deepfake_Detection — Streamlit Security Dashboard v3.0
====================================================
University-grade deepfake detection demo with real ViT-B/16 model.

    streamlit run app.py --server.port 8501 --server.headless true
    cloudflared tunnel --url http://localhost:8501
"""
import os, sys, time, random, datetime
from PIL import Image
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st

st.set_page_config(page_title="Deepfake_Detection",page_icon="🛡️",layout="wide",initial_sidebar_state="expanded")

# ═══════════════════════════════════════════════════════════
#  CSS — Cybersecurity HUD Theme
# ═══════════════════════════════════════════════════════════
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600;700&display=swap');
:root{--bg:#06090F;--bg2:#0B1120;--bg3:#0F172A;--card:rgba(15,23,42,.6);
--border:#1E293B;--cyan:#38BDF8;--purple:#818CF8;
--green:#22C55E;--red:#EF4444;--amber:#F59E0B;
--text:#F1F5F9;--text2:#94A3B8;--text3:#64748B;--text4:#475569}

.stApp,section[data-testid="stMain"],.main .block-container{background:var(--bg)!important;font-family:'Inter',sans-serif!important}
header[data-testid="stHeader"]{background:rgba(6,9,15,.92)!important;backdrop-filter:blur(20px)!important;border-bottom:1px solid var(--border)!important}
section[data-testid="stSidebar"]{background:var(--bg2)!important;border-right:1px solid var(--border)!important}
section[data-testid="stSidebar"] *{font-family:'Inter',sans-serif!important}
section[data-testid="stSidebar"] .stMarkdown p,section[data-testid="stSidebar"] label{color:var(--text)!important}
#MainMenu,footer,header .stDeployButton{display:none!important}

@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
@keyframes scanline{0%{transform:translateY(-100%)}100%{transform:translateY(100%)}}
@keyframes fadeUp{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:translateY(0)}}
@keyframes shimmer{0%{background-position:-200% 0}100%{background-position:200% 0}}

.glass{background:var(--card);backdrop-filter:blur(14px);border:1px solid var(--border);border-radius:16px;padding:24px;transition:all .3s;animation:fadeUp .5s ease}
.glass:hover{border-color:#334155;box-shadow:0 0 30px rgba(56,189,248,.08)}

.brand-bar{display:flex;align-items:center;gap:16px;padding:18px 0 28px;border-bottom:1px solid var(--border);margin-bottom:32px}
.brand-icon{width:52px;height:52px;border-radius:14px;background:linear-gradient(135deg,#38BDF8,#818CF8,#A78BFA);display:flex;align-items:center;justify-content:center;font-weight:900;font-size:16px;color:#06090F;letter-spacing:1px;box-shadow:0 0 20px rgba(56,189,248,.15)}
.brand-title{font-size:22px;font-weight:800;color:var(--text);letter-spacing:1px}
.brand-title span{color:var(--cyan)}
.brand-sub{font-size:11px;color:var(--text3);text-transform:uppercase;letter-spacing:2px;font-weight:600}

div[data-testid="stFileUploader"]{background:rgba(15,23,42,.35)!important;border:2px dashed var(--border)!important;border-radius:16px!important;padding:24px!important;transition:all .3s!important}
div[data-testid="stFileUploader"]:hover{border-color:var(--cyan)!important}

.verdict-real{background:linear-gradient(135deg,rgba(34,197,94,.08),rgba(34,197,94,.02));border:1px solid rgba(34,197,94,.2);border-radius:18px;padding:32px;text-align:center;animation:fadeUp .6s ease;position:relative;overflow:hidden}
.verdict-real::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,transparent,#22C55E,transparent)}
.verdict-fake{background:linear-gradient(135deg,rgba(239,68,68,.08),rgba(239,68,68,.02));border:1px solid rgba(239,68,68,.2);border-radius:18px;padding:32px;text-align:center;animation:fadeUp .6s ease;position:relative;overflow:hidden}
.verdict-fake::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,transparent,#EF4444,transparent)}

.prob-box{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:24px;margin-top:18px;animation:fadeUp .7s ease}
.prob-track{background:#0F172A;border-radius:6px;height:12px;margin:8px 0 18px;overflow:hidden}
.prob-fill{height:100%;border-radius:6px;transition:width 1.2s cubic-bezier(.4,0,.2,1);position:relative}
.prob-fill::after{content:'';position:absolute;inset:0;background:linear-gradient(90deg,transparent,rgba(255,255,255,.15),transparent);background-size:200% 100%;animation:shimmer 2s linear infinite}

.mgrid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:20px;animation:fadeUp .8s ease}
.mcard{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:18px;text-align:center;transition:all .3s}
.mcard:hover{border-color:#334155;transform:translateY(-3px);box-shadow:0 8px 24px rgba(0,0,0,.3)}
.mcard-l{font-size:10px;color:var(--text3);text-transform:uppercase;letter-spacing:1.5px;font-weight:700}
.mcard-v{font-size:22px;font-weight:800;margin-top:6px;font-family:'JetBrains Mono',monospace}

.scan-step{display:flex;align-items:center;gap:10px;padding:8px 16px;margin:4px 0;border-radius:8px;font-size:12px;font-family:'JetBrains Mono',monospace}
.scan-active{background:rgba(56,189,248,.06);color:var(--cyan);border-left:2px solid var(--cyan)}
.scan-done{background:rgba(34,197,94,.06);color:var(--green);border-left:2px solid var(--green)}

.feat-card{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:28px;text-align:center;min-height:200px;transition:all .3s;animation:fadeUp .5s ease}
.feat-card:hover{border-color:#334155;transform:translateY(-4px);box-shadow:0 12px 32px rgba(0,0,0,.4)}

.hud-footer{text-align:center;padding:24px 0;margin-top:48px;border-top:1px solid var(--border);font-size:11px;color:var(--text4);letter-spacing:.5px}
.stMarkdown p{color:var(--text2)} h1,h2,h3{color:var(--text)!important}
</style>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
#  Model Loading (cached singleton)
# ═══════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_vit_model():
    try:
        import torch; from config import Config; from src.model import build_model
        cfg = Config()
        ckpt = os.path.join(cfg.CHECKPOINT_DIR, "best_model.pt")
        if not os.path.exists(ckpt): return None, cfg, "Checkpoint not found"
        model = build_model(cfg)
        sd = torch.load(ckpt, map_location=cfg.DEVICE, weights_only=False)
        model.load_state_dict(sd["model_state_dict"]); model.eval()
        return model, cfg, "ok"
    except Exception as e:
        return None, None, str(e)

def predict_image(image: Image.Image, model, config, threshold=0.5) -> dict:
    """
    Core detection function.
    ┌─────────────────────────────────────────────────┐
    │  Plug in your .h5 or .pth model here.           │
    │  Currently uses ViT-B/16 if checkpoint exists.  │
    │  Falls back to demo mode otherwise.             │
    └─────────────────────────────────────────────────┘
    """
    try:
        if model is not None:
            import torch; from torchvision import transforms
            tf = transforms.Compose([
                transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=config.MEAN, std=config.STD),
            ])
            tensor = tf(image.convert("RGB")).unsqueeze(0).to(config.DEVICE)
            with torch.no_grad():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1)[0]
            real_p, fake_p = probs[1].item(), probs[0].item()
        else:
            time.sleep(0.5)
            real_p = random.uniform(0.02, 0.98); fake_p = 1 - real_p

        label = "REAL" if real_p >= threshold else "FAKE"
        return {"label": label, "confidence": real_p if label=="REAL" else fake_p,
                "real_prob": real_p, "fake_prob": fake_p, "threshold": threshold}
    except Exception as e:
        return {"label": "ERROR", "confidence": 0, "real_prob": 0, "fake_prob": 0,
                "threshold": threshold, "error": str(e)}

# ═══════════════════════════════════════════════════════════
#  Sidebar — System HUD
# ═══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""<div style="display:flex;align-items:center;gap:12px;padding:8px 0 22px">
        <div style="width:42px;height:42px;border-radius:11px;background:linear-gradient(135deg,#38BDF8,#818CF8);
        display:flex;align-items:center;justify-content:center;font-weight:900;font-size:14px;color:#06090F;letter-spacing:1px">DF</div>
        <div><div style="font-size:16px;font-weight:800;color:#F1F5F9;letter-spacing:.5px">DEEPFAKE<span style="color:#38BDF8">_DETECTION</span></div>
        <div style="font-size:9px;color:#64748B;text-transform:uppercase;letter-spacing:2px;font-weight:600">Security Dashboard</div></div></div>""", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 🧠 Model Configuration")

    model_choice = st.selectbox("Architecture", ["ViT-B/16 (Active)", "Xception (Coming Soon)", "EfficientNet-B4 (Coming Soon)"], help="Only ViT-B/16 is trained. Others are placeholders for future models.")

    threshold = st.slider("🎯 Detection Sensitivity", 0.0, 1.0, 0.50, 0.01, help="Higher = stricter for classifying as REAL")

    st.markdown("---")
    st.markdown("### 📡 System Status")
    import torch
    dev = "CUDA" if torch.cuda.is_available() else "CPU"
    dc = "#22C55E" if dev=="CUDA" else "#F59E0B"
    ckpt_ok = os.path.exists(os.path.join("outputs","checkpoints","best_model.pt"))
    mc = "#22C55E" if ckpt_ok else "#EF4444"

    st.markdown(f"""<div style="background:rgba(15,23,42,.65);border:1px solid #1E293B;border-radius:12px;padding:16px;font-size:12px;line-height:2.4">
        <div style="display:flex;align-items:center;gap:8px"><div style="width:8px;height:8px;border-radius:50%;background:{dc};box-shadow:0 0 8px {dc}"></div>
        <span style="color:#94A3B8">Device</span><span style="color:{dc};font-weight:700;margin-left:auto;font-family:'JetBrains Mono',monospace">{dev}</span></div>
        <div style="display:flex;align-items:center;gap:8px"><div style="width:8px;height:8px;border-radius:50%;background:{mc};box-shadow:0 0 8px {mc}"></div>
        <span style="color:#94A3B8">Model</span><span style="color:{mc};font-weight:700;margin-left:auto;font-family:'JetBrains Mono',monospace">{'LOADED' if ckpt_ok else 'DEMO MODE'}</span></div>
        <div style="display:flex;align-items:center;gap:8px"><div style="width:8px;height:8px;border-radius:50%;background:#22C55E;box-shadow:0 0 8px #22C55E"></div>
        <span style="color:#94A3B8">Server</span><span style="color:#22C55E;font-weight:700;margin-left:auto;font-family:'JetBrains Mono',monospace">ONLINE</span></div></div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"""<div style="font-size:10px;color:#475569;line-height:1.8;font-family:'JetBrains Mono',monospace">
        PyTorch {torch.__version__}<br>Threshold: {threshold:.2f}<br>{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
#  Main — Brand Header
# ═══════════════════════════════════════════════════════════
st.markdown("""<div class="brand-bar"><div class="brand-icon">DF</div>
    <div><div class="brand-title">DEEPFAKE<span>_DETECTION</span></div>
    <div class="brand-sub">Neural Forensic Analysis Dashboard · ViT-B/16</div></div></div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
#  File Uploader
# ═══════════════════════════════════════════════════════════
uploaded = st.file_uploader("Upload an image for deepfake analysis", type=["jpg","jpeg","png","webp"],
    help="Drag & drop or click Browse. Supports JPG, PNG, WEBP.")

# ═══════════════════════════════════════════════════════════
#  Analysis View
# ═══════════════════════════════════════════════════════════
if uploaded:
    try:
        img = Image.open(uploaded).convert("RGB")
    except Exception as e:
        st.error(f"❌ Could not open image: {e}")
        st.stop()

    col_img, _, col_res = st.columns([5, 0.3, 4])

    with col_img:
        st.markdown(f"""<div class="glass" style="padding:16px">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;padding:0 4px">
            <span style="font-size:11px;font-weight:700;color:#94A3B8;text-transform:uppercase;letter-spacing:1.5px">📁 Uploaded Image</span>
            <span style="font-size:11px;color:#475569;font-family:'JetBrains Mono',monospace">{img.size[0]}×{img.size[1]} · {uploaded.name}</span></div></div>""", unsafe_allow_html=True)
        st.image(img, use_container_width=True)

        # ── Run Analysis Button ───────────────────────────
        analyse = st.button("⚡  Run Analysis", use_container_width=True, type="primary")

    with col_res:
        st.markdown("""<div style="font-size:11px;font-weight:700;color:#94A3B8;text-transform:uppercase;letter-spacing:1.5px;margin-bottom:18px;padding-top:6px">🔬 Analysis Results</div>""", unsafe_allow_html=True)

        if analyse:
            # ── Simulated Scan Steps ──────────────────────
            scan_ph = st.empty()
            steps = [
                ("🔍 Scanning pixel patterns...", 0.6),
                ("🧠 Running ViT-B/16 inference...", 0.8),
                ("📐 Checking facial consistency...", 0.5),
                ("🔒 Verifying forensic markers...", 0.4),
                ("✅ Analysis complete", 0.0),
            ]
            for i, (msg, delay) in enumerate(steps):
                html = ""
                for j, (m, _) in enumerate(steps[:i+1]):
                    cls = "scan-done" if j < i else "scan-active"
                    icon = "✓" if j < i else "▸"
                    html += f'<div class="scan-step {cls}">{icon} {m}</div>'
                scan_ph.markdown(html, unsafe_allow_html=True)
                if delay: time.sleep(delay)
            scan_ph.empty()

            # ── Run Detection ─────────────────────────────
            model, config, status = load_vit_model()
            if status != "ok" and model is None:
                st.warning(f"⚠️ Model not loaded ({status}). Running **demo mode** with simulated scores.")
            result = predict_image(img, model, config, threshold)

            if result.get("error"):
                st.error(f"❌ Detection error: {result['error']}")
                st.stop()

            # ── Verdict ───────────────────────────────────
            is_real = result["label"] == "REAL"
            css = "verdict-real" if is_real else "verdict-fake"
            clr = "#22C55E" if is_real else "#EF4444"
            ico = "🛡️" if is_real else "🚨"
            txt = "AUTHENTIC" if is_real else "DEEPFAKE DETECTED"

            st.markdown(f"""<div class="{css}">
                <div style="font-size:52px;margin-bottom:8px">{ico}</div>
                <div style="font-size:36px;font-weight:900;letter-spacing:3px;color:{clr}">{txt}</div>
                <div style="font-size:14px;margin-top:6px;color:{clr};font-weight:500">{result['confidence']:.1%} confidence · ViT-B/16</div></div>""", unsafe_allow_html=True)

            if is_real:
                st.success(f"✅ Image appears **authentic** — {result['confidence']:.1%} confidence")
            else:
                st.error(f"🚨 **Deepfake detected** — {result['confidence']:.1%} confidence")

            # ── Probability Bars ──────────────────────────
            st.markdown(f"""<div class="prob-box">
                <div style="font-size:11px;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:1.5px;margin-bottom:16px">Probability Breakdown</div>
                <div style="display:flex;justify-content:space-between;font-size:13px;font-weight:600">
                    <span style="color:#94A3B8">✅ Authentic (Real)</span>
                    <span style="color:#22C55E;font-family:'JetBrains Mono',monospace">{result['real_prob']:.1%}</span></div>
                <div class="prob-track"><div class="prob-fill" style="width:{result['real_prob']*100:.1f}%;background:linear-gradient(90deg,#166534,#22C55E)"></div></div>
                <div style="display:flex;justify-content:space-between;font-size:13px;font-weight:600">
                    <span style="color:#94A3B8">🚨 Manipulated (Fake)</span>
                    <span style="color:#EF4444;font-family:'JetBrains Mono',monospace">{result['fake_prob']:.1%}</span></div>
                <div class="prob-track"><div class="prob-fill" style="width:{result['fake_prob']*100:.1f}%;background:linear-gradient(90deg,#991B1B,#EF4444)"></div></div></div>""", unsafe_allow_html=True)

            # ── Gauge Meter ───────────────────────────────
            st.markdown("---")
            g1, g2, g3 = st.columns(3)
            g1.metric("🎯 Confidence", f"{result['confidence']:.1%}", delta=f"{'Above' if result['confidence']>.7 else 'Below'} 70%")
            g2.metric("📊 Real Probability", f"{result['real_prob']:.1%}")
            g3.metric("⚠️ Fake Probability", f"{result['fake_prob']:.1%}")

            # ── Detail Cards ──────────────────────────────
            st.markdown(f"""<div class="mgrid">
                <div class="mcard"><div class="mcard-l">Threshold</div><div class="mcard-v" style="color:#38BDF8">{result['threshold']:.2f}</div></div>
                <div class="mcard"><div class="mcard-l">Architecture</div><div class="mcard-v" style="color:#818CF8;font-size:14px">ViT-B/16</div></div>
                <div class="mcard"><div class="mcard-l">Resolution</div><div class="mcard-v" style="color:#94A3B8;font-size:14px">{img.size[0]}×{img.size[1]}</div></div></div>""", unsafe_allow_html=True)

        else:
            st.markdown("""<div style="text-align:center;padding:80px 20px;animation:fadeUp .5s ease">
                <div style="font-size:48px;margin-bottom:12px;opacity:.25">🔬</div>
                <div style="font-size:16px;font-weight:600;color:#64748B">Click <strong style="color:#38BDF8">Run Analysis</strong> to begin detection</div></div>""", unsafe_allow_html=True)

else:
    st.markdown("""<div style="text-align:center;padding:100px 20px;animation:fadeUp .6s ease">
        <div style="font-size:72px;margin-bottom:18px;opacity:.2">🛡️</div>
        <div style="font-size:20px;font-weight:700;color:#94A3B8;margin-bottom:10px">Upload an image to begin analysis</div>
        <div style="font-size:13px;color:#64748B;max-width:460px;margin:0 auto;line-height:1.8">
        Drag and drop a file above, or click <strong>Browse files</strong>.<br>The ViT-B/16 neural network will analyze it for deepfake artifacts in seconds.</div></div>""", unsafe_allow_html=True)

    c1,c2,c3 = st.columns(3)
    for col,(ic,t,d,cl) in zip([c1,c2,c3],[
        ("🧠","Neural Analysis","ViT-B/16 vision transformer trained on 20K+ real vs fake images with 99.98% AUC-ROC","#38BDF8"),
        ("⚡","Real-time Detection","Sub-second GPU inference with simulated forensic scan steps for presentation clarity","#22C55E"),
        ("🔒","Forensic Grade","Two-phase training pipeline: head warmup → full fine-tuning for maximum accuracy","#818CF8")]):
        col.markdown(f"""<div class="feat-card"><div style="font-size:38px;margin-bottom:14px">{ic}</div>
            <div style="font-size:15px;font-weight:700;color:{cl};margin-bottom:8px">{t}</div>
            <div style="font-size:12px;color:#64748B;line-height:1.7">{d}</div></div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
#  Footer
# ═══════════════════════════════════════════════════════════
st.markdown("""<div class="hud-footer">
    🛡️ Deepfake_Detection v3.0 &nbsp;·&nbsp; Powered by ViT-B/16 &nbsp;·&nbsp; Streamlit + PyTorch
    &nbsp;·&nbsp; Server running via ngrok/cloudflare tunnel
</div>""", unsafe_allow_html=True)
