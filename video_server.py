"""
Deepfake_Detection  --  Image Analysis Dashboard
==================================================
Professional web dashboard for deepfake detection.
Upload an image via drag-and-drop or file picker, get instant AI analysis.

Usage
-----
    python video_server.py                 # localhost:5000
    python video_server.py --public        # + ngrok public link
    python video_server.py --port 8080     # custom port

Requirements
------------
    pip install flask pyngrok torch torchvision transformers Pillow
"""

import argparse, os, sys, io, uuid, base64, time, json
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

UPLOAD_DIR = os.path.join(PROJECT_ROOT, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


# =================================================================
#  Model loader  (cached)
# =================================================================
_model_cache = {"model": None, "config": None, "loaded": False}

def get_model():
    """Load ViT model once, return (model, config, status_msg)."""
    if _model_cache["loaded"]:
        return _model_cache["model"], _model_cache["config"], "ok"
    try:
        import torch
        from config    import Config
        from src.model import build_model
        cfg = Config()
        ckpt = os.path.join(cfg.CHECKPOINT_DIR, "best_model.pt")
        if not os.path.exists(ckpt):
            return None, cfg, "Checkpoint not found"
        m = build_model(cfg)
        sd = torch.load(ckpt, map_location=cfg.DEVICE, weights_only=False)
        m.load_state_dict(sd["model_state_dict"])
        m.eval()
        _model_cache.update(model=m, config=cfg, loaded=True)
        return m, cfg, "ok"
    except Exception as e:
        return None, None, str(e)


def run_prediction(image_path, threshold=0.5):
    """Run deepfake prediction.  Returns result dict."""
    import torch
    from PIL import Image
    from torchvision import transforms

    model, cfg, status = get_model()
    if model is None:
        return {"error": status}

    img  = Image.open(image_path).convert("RGB")
    w, h = img.size
    tf   = transforms.Compose([
        transforms.Resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=cfg.MEAN, std=cfg.STD),
    ])
    tensor = tf(img).unsqueeze(0).to(cfg.DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0]

    real_p = probs[1].item()
    fake_p = probs[0].item()
    label  = "REAL" if real_p >= threshold else "FAKE"

    return {
        "label":      label,
        "confidence": real_p if label == "REAL" else fake_p,
        "real_prob":  real_p,
        "fake_prob":  fake_p,
        "dimensions": f"{w} x {h}",
        "threshold":  threshold,
    }


# =================================================================
#  HTML Dashboard
# =================================================================
HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Deepfake_Detection System</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{
  --bg:#0B1120;--bg2:#0F172A;--card:#1E293B;--card-hover:#253449;
  --border:#334155;--border-accent:rgba(56,189,248,.25);
  --cyan:#38BDF8;--cyan-dim:#0C4A6E;--cyan-glow:rgba(56,189,248,.12);
  --green:#22C55E;--green-bg:rgba(34,197,94,.08);--green-border:rgba(34,197,94,.2);
  --red:#EF4444;--red-bg:rgba(239,68,68,.08);--red-border:rgba(239,68,68,.2);
  --amber:#F59E0B;
  --text:#F1F5F9;--text2:#94A3B8;--text3:#64748B;--text4:#475569;
  --glass:rgba(30,41,59,.55);
  --font:'Inter',system-ui,-apple-system,sans-serif;
  --mono:'JetBrains Mono',monospace;
  --radius:14px;--radius-sm:10px;--radius-xs:8px;
  --shadow:0 4px 24px rgba(0,0,0,.25);
  --glow:0 0 30px rgba(56,189,248,.08);
}
html,body{height:100%;background:var(--bg);color:var(--text);font-family:var(--font)}
body{display:flex;flex-direction:column;
  background:radial-gradient(ellipse 60% 40% at 50% 0%,rgba(56,189,248,.05),transparent),var(--bg)}

/* ── Header ─────────────────────────────────────────── */
.hdr{
  display:flex;align-items:center;justify-content:space-between;
  padding:14px 28px;border-bottom:1px solid var(--border);
  background:rgba(15,23,42,.75);backdrop-filter:blur(20px);
  position:sticky;top:0;z-index:100;
}
.brand{display:flex;align-items:center;gap:11px}
.brand-icon{
  width:34px;height:34px;border-radius:9px;
  background:linear-gradient(135deg,var(--cyan),#818CF8);
  display:flex;align-items:center;justify-content:center;
  font-weight:800;font-size:14px;color:var(--bg);
}
.brand h1{font-size:14px;font-weight:700;letter-spacing:.6px}
.brand h1 span{color:var(--cyan)}
.brand-sub{font-size:10px;color:var(--text3);text-transform:uppercase;letter-spacing:1.5px;font-weight:500}
.hdr-pills{display:flex;gap:10px}
.pill{
  display:flex;align-items:center;gap:6px;padding:5px 14px;
  border-radius:20px;font-size:11px;font-weight:600;letter-spacing:.3px;
}
.pill-online{background:var(--green-bg);border:1px solid var(--green-border);color:var(--green)}
.pill-dot{width:6px;height:6px;border-radius:50%;background:currentColor;box-shadow:0 0 6px currentColor}

/* ── Main ───────────────────────────────────────────── */
.main{flex:1;display:flex;gap:20px;padding:24px 28px;max-width:1400px;width:100%;margin:0 auto}
@media(max-width:900px){.main{flex-direction:column}}

/* ── Left column ────────────────────────────────────── */
.col-left{flex:1;display:flex;flex-direction:column;gap:16px;min-width:0}

/* Drop zone */
.drop{
  position:relative;border:2px dashed var(--border);border-radius:var(--radius);
  background:var(--glass);backdrop-filter:blur(12px);
  display:flex;align-items:center;justify-content:center;
  flex-direction:column;gap:14px;padding:48px 24px;cursor:pointer;
  transition:border-color .3s,background .3s,box-shadow .3s;
  min-height:340px;
}
.drop:hover,.drop.drag-over{
  border-color:var(--cyan);background:var(--cyan-glow);box-shadow:var(--glow);
}
.drop.has-image{border-style:solid;border-color:var(--border);padding:12px;cursor:default}
.drop-icon{font-size:44px;opacity:.35;transition:opacity .3s}
.drop:hover .drop-icon{opacity:.55}
.drop-title{font-size:16px;font-weight:600;color:var(--text2)}
.drop-sub{font-size:12px;color:var(--text3)}
.drop input[type=file]{display:none}
.btn-browse{
  padding:9px 24px;border-radius:var(--radius-xs);border:none;
  background:var(--cyan);color:var(--bg);font-family:var(--font);
  font-size:13px;font-weight:600;cursor:pointer;
  transition:background .2s,transform .15s;
}
.btn-browse:hover{background:#5DCBF7;transform:translateY(-1px)}

/* Image preview inside drop zone */
.preview-img{
  max-width:100%;max-height:480px;border-radius:var(--radius-sm);
  object-fit:contain;display:block;margin:0 auto;
}

/* File info bar */
.file-info{
  display:flex;align-items:center;justify-content:space-between;
  padding:10px 16px;border-radius:var(--radius-xs);
  background:var(--card);font-size:12px;color:var(--text2);
}
.btn-sm{
  padding:5px 14px;border-radius:6px;border:1px solid var(--border);
  background:transparent;color:var(--text2);font-family:var(--font);
  font-size:11px;font-weight:500;cursor:pointer;
  transition:all .2s;
}
.btn-sm:hover{border-color:var(--red);color:var(--red);background:var(--red-bg)}

/* ── Right column (sidebar) ─────────────────────────── */
.col-right{width:340px;display:flex;flex-direction:column;gap:16px;flex-shrink:0}
@media(max-width:900px){.col-right{width:100%}}

.card{
  background:var(--glass);backdrop-filter:blur(14px);
  border:1px solid var(--border);border-radius:var(--radius);
  padding:22px;transition:border-color .25s,box-shadow .25s;
}
.card:hover{border-color:var(--border-accent);box-shadow:var(--glow)}
.card-title{
  display:flex;align-items:center;gap:7px;
  font-size:10px;font-weight:600;color:var(--text3);
  letter-spacing:1.4px;text-transform:uppercase;margin-bottom:18px;
}
.card-dot{width:5px;height:5px;border-radius:50%;background:var(--cyan)}

/* Result verdict */
.verdict-wrap{text-align:center;padding:20px 0}
.verdict-icon{font-size:40px;margin-bottom:6px}
.verdict-label{font-size:28px;font-weight:800;letter-spacing:1px;margin-bottom:2px}
.verdict-conf{font-size:13px;font-weight:500}

/* Probability rows */
.prob{margin-top:14px}
.prob-row{display:flex;justify-content:space-between;font-size:12px;margin-bottom:4px}
.prob-bar{height:6px;border-radius:3px;background:var(--card);overflow:hidden;margin-bottom:14px}
.prob-fill{height:100%;border-radius:3px;transition:width .9s ease}

/* Action buttons */
.actions{display:flex;flex-direction:column;gap:10px}
.btn{
  display:flex;align-items:center;justify-content:center;gap:8px;
  padding:12px;border-radius:var(--radius-xs);border:none;
  font-family:var(--font);font-size:13px;font-weight:600;
  cursor:pointer;transition:all .2s;width:100%;
}
.btn-primary{background:var(--cyan);color:var(--bg)}
.btn-primary:hover{background:#5DCBF7;transform:translateY(-1px);box-shadow:0 6px 20px rgba(56,189,248,.2)}
.btn-primary:disabled{opacity:.4;cursor:not-allowed;transform:none;box-shadow:none}
.btn-outline{background:transparent;border:1px solid var(--border);color:var(--text2)}
.btn-outline:hover{border-color:var(--text3);color:var(--text);background:rgba(255,255,255,.03)}
.btn-danger{background:transparent;border:1px solid var(--border);color:var(--text3)}
.btn-danger:hover{border-color:var(--red);color:var(--red);background:var(--red-bg)}

/* Threshold slider */
.slider-wrap{margin-top:4px}
.slider-header{display:flex;justify-content:space-between;font-size:12px;color:var(--text2);margin-bottom:8px}
.slider-val{font-family:var(--mono);font-weight:600;color:var(--cyan)}
input[type=range]{
  -webkit-appearance:none;width:100%;height:4px;border-radius:2px;
  background:var(--card);outline:none;
}
input[type=range]::-webkit-slider-thumb{
  -webkit-appearance:none;width:16px;height:16px;border-radius:50%;
  background:var(--cyan);cursor:pointer;border:2px solid var(--bg2);
  box-shadow:0 0 8px rgba(56,189,248,.3);
}

/* Loading overlay */
.loading{
  position:absolute;inset:0;background:rgba(11,17,32,.85);
  display:none;align-items:center;justify-content:center;
  flex-direction:column;gap:14px;border-radius:var(--radius);z-index:10;
  backdrop-filter:blur(4px);
}
.loading.active{display:flex}
.spinner{
  width:36px;height:36px;border:3px solid var(--border);
  border-top-color:var(--cyan);border-radius:50%;
  animation:spin .8s linear infinite;
}
@keyframes spin{to{transform:rotate(360deg)}}
.loading-text{font-size:13px;color:var(--text2);font-weight:500}

/* Toast */
.toast{
  position:fixed;bottom:24px;right:24px;
  padding:12px 22px;border-radius:var(--radius-xs);
  font-size:13px;font-weight:500;z-index:200;
  transform:translateY(80px);opacity:0;transition:all .35s ease;
  backdrop-filter:blur(12px);
}
.toast.show{transform:translateY(0);opacity:1}
.toast-success{background:rgba(34,197,94,.15);border:1px solid var(--green-border);color:var(--green)}
.toast-error{background:var(--red-bg);border:1px solid var(--red-border);color:var(--red)}

/* Footer */
.ftr{text-align:center;padding:14px;font-size:11px;color:var(--text4);border-top:1px solid var(--border)}
</style>
</head>
<body>

<!-- ═══ Header ═══ -->
<div class="hdr">
  <div class="brand">
    <div class="brand-icon">DF</div>
    <div>
      <h1>DEEPFAKE<span>_DETECTION</span></h1>
      <div class="brand-sub">Neural Analysis System</div>
    </div>
  </div>
  <div class="hdr-pills">
    <div class="pill pill-online"><div class="pill-dot"></div>System Online</div>
  </div>
</div>

<!-- ═══ Main ═══ -->
<div class="main">

  <!-- Left: Drop zone / Image preview -->
  <div class="col-left">
    <div class="drop" id="dropZone" onclick="document.getElementById('fileInput').click()">
      <div class="loading" id="loader">
        <div class="spinner"></div>
        <div class="loading-text">Analyzing with ViT Neural Network...</div>
      </div>
      <div id="emptyState">
        <div style="text-align:center">
          <div class="drop-icon">&#8682;</div>
          <div class="drop-title">Drop image here</div>
          <div class="drop-sub" style="margin:6px 0 18px">or click to browse &middot; JPG, PNG, WEBP</div>
          <button class="btn-browse" onclick="event.stopPropagation();document.getElementById('fileInput').click()">Browse Files</button>
        </div>
      </div>
      <div id="previewState" style="display:none;width:100%">
        <img id="previewImg" class="preview-img" alt="Preview">
      </div>
      <input type="file" id="fileInput" accept="image/*">
    </div>

    <div class="file-info" id="fileInfo" style="display:none">
      <span id="fileName">—</span>
      <div style="display:flex;gap:8px">
        <span id="fileDims" style="color:var(--text3)"></span>
        <button class="btn-sm" onclick="resetAll()">Remove</button>
      </div>
    </div>
  </div>

  <!-- Right: Controls + Results -->
  <div class="col-right">

    <!-- Threshold -->
    <div class="card">
      <div class="card-title"><div class="card-dot"></div>Detection Settings</div>
      <div class="slider-wrap">
        <div class="slider-header">
          <span>Decision Threshold</span>
          <span class="slider-val" id="threshVal">0.50</span>
        </div>
        <input type="range" id="threshold" min="0" max="100" value="50"
               oninput="document.getElementById('threshVal').textContent=(this.value/100).toFixed(2)">
      </div>
    </div>

    <!-- Actions -->
    <div class="card">
      <div class="card-title"><div class="card-dot"></div>Actions</div>
      <div class="actions">
        <button class="btn btn-primary" id="btnAnalyze" disabled onclick="analyze()">
          <span>&#9889;</span> Analyze Image
        </button>
        <button class="btn btn-outline" id="btnSave" disabled onclick="saveResult()">
          <span>&#128190;</span> Save Result
        </button>
        <button class="btn btn-danger" onclick="resetAll()">
          <span>&#10005;</span> Reset
        </button>
      </div>
    </div>

    <!-- Results -->
    <div class="card" id="resultCard" style="display:none">
      <div class="card-title"><div class="card-dot"></div>Analysis Result</div>

      <div class="verdict-wrap" id="verdictWrap"></div>

      <div class="prob">
        <div class="prob-row">
          <span style="color:var(--text2)">Real</span>
          <span id="realPct" style="color:var(--green);font-family:var(--mono);font-weight:600">—</span>
        </div>
        <div class="prob-bar"><div class="prob-fill" id="realBar" style="width:0;background:var(--green)"></div></div>

        <div class="prob-row">
          <span style="color:var(--text2)">Fake</span>
          <span id="fakePct" style="color:var(--red);font-family:var(--mono);font-weight:600">—</span>
        </div>
        <div class="prob-bar"><div class="prob-fill" id="fakeBar" style="width:0;background:var(--red)"></div></div>
      </div>
    </div>
  </div>
</div>

<div class="ftr">Deepfake_Detection System v1.0 &mdash; Powered by Vision Transformer (ViT-B/16)</div>

<!-- Toast container -->
<div class="toast" id="toast"></div>

<script>
const dropZone   = document.getElementById('dropZone'),
      fileInput  = document.getElementById('fileInput'),
      emptyState = document.getElementById('emptyState'),
      prevState  = document.getElementById('previewState'),
      prevImg    = document.getElementById('previewImg'),
      fileInfo   = document.getElementById('fileInfo'),
      fileName   = document.getElementById('fileName'),
      fileDims   = document.getElementById('fileDims'),
      loader     = document.getElementById('loader'),
      btnAnalyze = document.getElementById('btnAnalyze'),
      btnSave    = document.getElementById('btnSave'),
      resultCard = document.getElementById('resultCard');

let currentFile = null, lastResult = null;

/* ── Drag & Drop ────────────────────────────────────── */
dropZone.addEventListener('dragover', e=>{e.preventDefault();dropZone.classList.add('drag-over')});
dropZone.addEventListener('dragleave',()=>dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e=>{
  e.preventDefault();dropZone.classList.remove('drag-over');
  if(e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', e=>{if(e.target.files.length) handleFile(e.target.files[0])});

function handleFile(file){
  if(!file.type.startsWith('image/')){showToast('Please select an image file','error');return}
  currentFile = file;
  const reader = new FileReader();
  reader.onload = e=>{
    prevImg.src = e.target.result;
    prevImg.onload = ()=>{
      emptyState.style.display='none';
      prevState.style.display='block';
      dropZone.classList.add('has-image');
      dropZone.onclick=null;
      fileInfo.style.display='flex';
      fileName.textContent=file.name;
      fileDims.textContent=prevImg.naturalWidth+' x '+prevImg.naturalHeight;
      btnAnalyze.disabled=false;
      resultCard.style.display='none';
      lastResult=null;
      btnSave.disabled=true;
      showToast('Image loaded successfully','success');
    };
  };
  reader.readAsDataURL(file);
}

/* ── Analysis ───────────────────────────────────────── */
async function analyze(){
  if(!currentFile) return;
  loader.classList.add('active');
  btnAnalyze.disabled=true;

  const form = new FormData();
  form.append('image', currentFile);
  form.append('threshold', (document.getElementById('threshold').value/100).toFixed(2));

  try{
    const res  = await fetch('/api/predict', {method:'POST', body:form});
    const data = await res.json();
    loader.classList.remove('active');

    if(data.error){showToast(data.error,'error');btnAnalyze.disabled=false;return}

    lastResult = data;
    showResult(data);
    btnAnalyze.disabled=false;
    btnSave.disabled=false;
    showToast(data.label+' \u2014 '+Math.round(data.confidence*100)+'% confidence','success');
  }catch(err){
    loader.classList.remove('active');
    btnAnalyze.disabled=false;
    showToast('Network error','error');
  }
}

function showResult(r){
  resultCard.style.display='block';
  const isReal = r.label==='REAL';
  const color  = isReal?'var(--green)':'var(--red)';
  const icon   = isReal?'&#10003;':'&#10007;';
  const bg     = isReal?'var(--green-bg)':'var(--red-bg)';
  const bdr    = isReal?'var(--green-border)':'var(--red-border)';

  document.getElementById('verdictWrap').innerHTML=
    '<div style="display:inline-flex;align-items:center;justify-content:center;'+
    'width:64px;height:64px;border-radius:50%;background:'+bg+';border:1px solid '+bdr+';'+
    'font-size:28px;color:'+color+';margin-bottom:10px">'+icon+'</div>'+
    '<div class="verdict-label" style="color:'+color+'">'+r.label+'</div>'+
    '<div class="verdict-conf" style="color:var(--text2)">'+(r.confidence*100).toFixed(1)+'% confidence</div>';

  document.getElementById('realPct').textContent=(r.real_prob*100).toFixed(1)+'%';
  document.getElementById('fakePct').textContent=(r.fake_prob*100).toFixed(1)+'%';

  setTimeout(()=>{
    document.getElementById('realBar').style.width=(r.real_prob*100)+'%';
    document.getElementById('fakeBar').style.width=(r.fake_prob*100)+'%';
  },50);
}

/* ── Reset ──────────────────────────────────────────── */
function resetAll(){
  currentFile=null;lastResult=null;
  emptyState.style.display='block';prevState.style.display='none';
  dropZone.classList.remove('has-image');
  dropZone.onclick=()=>fileInput.click();
  fileInfo.style.display='none';
  btnAnalyze.disabled=true;btnSave.disabled=true;
  resultCard.style.display='none';
  fileInput.value='';
  document.getElementById('realBar').style.width='0';
  document.getElementById('fakeBar').style.width='0';
}

/* ── Save ───────────────────────────────────────────── */
function saveResult(){
  if(!lastResult) return;
  const blob = new Blob([JSON.stringify(lastResult,null,2)],{type:'application/json'});
  const a = document.createElement('a');
  a.href=URL.createObjectURL(blob);
  a.download='deepfake_result_'+Date.now()+'.json';
  a.click();
  showToast('Result saved','success');
}

/* ── Toast ──────────────────────────────────────────── */
function showToast(msg,type){
  const t=document.getElementById('toast');
  t.textContent=msg;
  t.className='toast toast-'+type+' show';
  setTimeout(()=>t.classList.remove('show'),3000);
}
</script>
</body>
</html>
"""


# =================================================================
#  Flask App Factory
# =================================================================

def create_app(public_url=None, port=5000):
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32 MB

    @app.route("/")
    def index():
        return render_template_string(HTML)

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        if "image" not in request.files:
            return jsonify(error="No image uploaded"), 400

        file = request.files["image"]
        threshold = float(request.form.get("threshold", 0.5))

        # Save temporarily
        ext = os.path.splitext(file.filename)[1] or ".jpg"
        tmp = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")
        file.save(tmp)

        try:
            result = run_prediction(tmp, threshold)
            return jsonify(result)
        except Exception as e:
            return jsonify(error=str(e)), 500
        finally:
            try: os.remove(tmp)
            except: pass

    @app.route("/health")
    def health():
        return jsonify(status="ok", public_url=public_url or "none")

    return app


# =================================================================
#  Ngrok
# =================================================================

def start_ngrok(port):
    try:
        from pyngrok import ngrok
        ngrok.kill()
        t = ngrok.connect(port, "http")
        print(f"\n{'='*60}")
        print(f"  PUBLIC URL:  {t.public_url}")
        print(f"{'='*60}\n")
        return t.public_url
    except ImportError:
        print("[WARN] pip install pyngrok")
        return None
    except Exception as e:
        print(f"[ERROR] ngrok: {e}")
        return None


# =================================================================
#  CLI
# =================================================================

def main():
    ap = argparse.ArgumentParser(description="Deepfake_Detection Dashboard")
    ap.add_argument("--port",   type=int, default=5000)
    ap.add_argument("--public", action="store_true")
    args = ap.parse_args()

    pub = start_ngrok(args.port) if args.public else None
    app = create_app(pub, args.port)

    print(f"\n{'='*60}")
    print("  Deepfake_Detection  //  Image Analysis Dashboard")
    print(f"{'='*60}")
    print(f"  Local  : http://localhost:{args.port}")
    if pub:
        print(f"  Public : {pub}")
    print(f"{'='*60}\n")

    try:
        app.run(host="0.0.0.0", port=args.port, threaded=True, debug=False)
    except KeyboardInterrupt:
        print("\n[STOP] Server shut down.")

if __name__ == "__main__":
    main()
