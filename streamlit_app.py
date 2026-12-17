import base64
import mimetypes
import os
import tempfile
import time
import uuid

import streamlit as st
from models_ml import SiParuPredictor

st.set_page_config(
    page_title="SiParu — Sistem Skrining Kavitas Paru Berbasis AI",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Load model sekali saja (cache agar cepat saat klik prediksi berulang)
@st.cache_resource
def load_predictor():
    return SiParuPredictor()

predictor = load_predictor()

TEMP_DIR = tempfile.gettempdir()
UPLOAD_FOLDER = os.path.join(TEMP_DIR, "siparu_uploads")
RESULT_FOLDER = os.path.join(TEMP_DIR, "siparu_results")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

def file_to_data_url(filepath, fallback_mime="image/png"):
    mime_type, _ = mimetypes.guess_type(filepath)
    if not mime_type:
        mime_type = fallback_mime
    with open(filepath, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"

# ==========================================================
# CSS ASLI HTML KAMU (PLEK KETIPLEK) + PENYESUAIAN STREAMLIT
# ==========================================================
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />

<style>
  :root {
    --bg-page: #edf5f8;
    --bg-surface: #ffffff;
    --bg-soft: #f4fafc;
    --teal-primary: #569daa;
    --teal-dark: #3b7d8a;
    --teal-light: #d9edf2;
    --teal-glow: rgba(86, 157, 170, 0.22);
    --text-main: #13222b;
    --text-muted: #5a707c;
    --border-soft: #dcebf0;
    --danger-bg: #fff1f1;
    --danger-border: #fecaca;
    --danger-text: #c81e1e;
    --safe-bg: #ecfdf5;
    --safe-border: #a7f3d0;
    --safe-text: #047857;
    --radius-xl: 24px;
    --radius-lg: 18px;
    --radius-md: 14px;
    --shadow-card: 0 12px 32px rgba(24, 58, 72, 0.06);
    --shadow-float: 0 18px 40px rgba(42, 92, 107, 0.12);
  }

  /* Sembunyikan chrome bawaan Streamlit */
  #MainMenu, header, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
    display: none !important;
    visibility: hidden !important;
  }

  .stApp {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    background: linear-gradient(180deg, #e5f1f6 0%, #f4f9fb 45%, #eaf4f8 100%) !important;
    color: var(--text-main) !important;
  }

  .block-container {
    max-width: 1160px !important;
    padding: 0 24px 60px !important;
    margin: 0 auto !important;
  }

  /* Navbar */
  .navbar {
    max-width: 1160px;
    margin: 0 auto;
    padding: 20px 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
    text-decoration: none;
    color: var(--text-main);
  }

  .brand-icon {
    width: 42px;
    height: 42px;
    border-radius: 13px;
    background: linear-gradient(135deg, var(--teal-primary), var(--teal-dark));
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffffff;
    box-shadow: 0 6px 16px var(--teal-glow);
  }

  .brand-title {
    font-weight: 800;
    font-size: 1.15rem;
    letter-spacing: -0.02em;
    line-height: 1.1;
  }

  .brand-sub {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--teal-dark);
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }

  .nav-links {
    display: flex;
    align-items: center;
    gap: 28px;
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--text-muted);
  }

  .nav-links a {
    text-decoration: none;
    color: inherit;
    transition: color 0.2s;
  }

  .nav-links a.active,
  .nav-links a:hover {
    color: var(--teal-dark);
  }

  .nav-pill {
    background: var(--teal-primary);
    color: #ffffff !important;
    padding: 10px 22px;
    border-radius: 999px;
    font-size: 0.86rem;
    font-weight: 700;
    text-decoration: none;
    box-shadow: 0 6px 16px var(--teal-glow);
  }

  /* Hero Card */
  .hero-card {
    background: linear-gradient(125deg, #d7ebf2 0%, #e9f4f8 52%, #cbe3ec 100%);
    border-radius: 28px;
    padding: 44px 44px 36px;
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.85);
    box-shadow: var(--shadow-card);
    margin-bottom: 18px;
  }

  .hero-card::after {
    content: '';
    position: absolute;
    right: -60px;
    top: -60px;
    width: 340px;
    height: 340px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(86, 157, 170, 0.22) 0%, transparent 70%);
    pointer-events: none;
  }

  .hero-grid {
    display: grid;
    grid-template-columns: 1.35fr 0.85fr;
    gap: 28px;
    align-items: center;
  }

  .hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255, 255, 255, 0.78);
    backdrop-filter: blur(8px);
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--teal-dark);
    margin-bottom: 14px;
    border: 1px solid rgba(255, 255, 255, 0.9);
  }

  .hero-title {
    font-size: 2.45rem;
    font-weight: 800;
    line-height: 1.15;
    letter-spacing: -0.03em;
    color: var(--text-main);
    margin-bottom: 12px;
  }

  .hero-desc {
    font-size: 1rem;
    color: var(--text-muted);
    max-width: 540px;
    font-weight: 500;
  }

  .hero-visual {
    background: rgba(255, 255, 255, 0.62);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.9);
    border-radius: 22px;
    padding: 20px;
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    box-shadow: 0 10px 25px rgba(45, 92, 108, 0.07);
  }

  .hero-visual svg {
    width: 68px;
    height: 68px;
    color: var(--teal-primary);
    margin-bottom: 10px;
  }

  .hero-visual-title {
    font-weight: 700;
    font-size: 0.95rem;
    color: var(--text-main);
  }

  .hero-visual-sub {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-top: 2px;
  }

  /* Glassmorphism control bar untuk widget Streamlit */
   /* Glassmorphism control bar untuk widget Streamlit */
  div[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.85) !important;
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.95) !important;
    border-radius: 22px !important;
    padding: 20px 24px !important;
    box-shadow: 0 12px 30px rgba(34, 78, 92, 0.08) !important;
    margin-bottom: 28px !important;
  }

  /* Paksa 3 kolom di dalam form rata bawah (sejajar semua) */
  div[data-testid="stForm"] [data-testid="stHorizontalBlock"] {
    align-items: flex-end !important;
    gap: 16px !important;
  }

  div[data-testid="stForm"] label p {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.82rem !important;
    font-weight: 700 !important;
    color: var(--text-main) !important;
    margin-bottom: 6px !important;
  }

  /* Samakan tinggi kotak Upload File */
  div[data-testid="stFileUploader"] section {
    height: 48px !important;
    min-height: 48px !important;
    padding: 0 12px !important;
    display: flex !important;
    align-items: center !important;
    border-radius: 14px !important;
    border: 1.5px solid var(--border-soft) !important;
    background: #ffffff !important;
  }

  /* Samakan tinggi kotak Dropdown */
  div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    height: 48px !important;
    min-height: 48px !important;
    display: flex !important;
    align-items: center !important;
    border-radius: 14px !important;
    border: 1.5px solid var(--border-soft) !important;
    background: #ffffff !important;
  }

  /* Samakan tinggi & posisi Tombol Analisis */
  div[data-testid="stFormSubmitButton"] {
    margin: 0 !important;
  }

  div[data-testid="stFormSubmitButton"] > button {
    width: 100% !important;
    height: 48px !important;
    margin-top: 0 !important;
    border: none !important;
    border-radius: 999px !important;
    background: linear-gradient(135deg, var(--teal-primary), var(--teal-dark)) !important;
    color: #ffffff !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.92rem !important;
    font-weight: 700 !important;
    box-shadow: 0 8px 20px var(--teal-glow) !important;
    transition: all 0.2s ease !important;
  }

  div[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 12px 24px rgba(59, 125, 138, 0.32) !important;
  }


  /* Section Header & Pipeline Cards */
  .section-header {
    text-align: center;
    margin: 26px 0 22px;
  }

  .section-header h2 {
    font-size: 1.45rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--text-main);
    margin: 0;
  }

  .section-header p {
    font-size: 0.88rem;
    color: var(--text-muted);
    margin-top: 4px;
  }

  .pipeline-cards {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 20px;
    margin-bottom: 34px;
  }

  .dept-card {
    background: var(--bg-surface);
    border-radius: var(--radius-xl);
    padding: 26px 22px;
    text-align: center;
    border: 1px solid rgba(255, 255, 255, 0.9);
    box-shadow: var(--shadow-card);
  }

  .dept-card.active-model {
    border: 2px solid var(--teal-primary);
    background: linear-gradient(180deg, #ffffff 0%, #f1f9fb 100%);
  }

  .dept-icon-box {
    width: 60px;
    height: 60px;
    margin: 0 auto 14px;
    border-radius: 18px;
    background: linear-gradient(135deg, #dff0f5, #c4e3ec);
    color: var(--teal-dark);
    display: flex;
    align-items: center;
    justify-content: center;
  }

  .dept-card h3 {
    font-size: 1rem;
    font-weight: 800;
    color: var(--text-main);
    margin-bottom: 5px;
  }

  .dept-card p {
    font-size: 0.8rem;
    color: var(--text-muted);
    margin: 0;
  }

  /* Result Section */
  .result-section {
    background: var(--bg-surface);
    border-radius: 28px;
    padding: 30px;
    box-shadow: var(--shadow-float);
    border: 1px solid var(--border-soft);
    margin-bottom: 32px;
  }

  .diagnosis-banner {
    border-radius: var(--radius-lg);
    padding: 20px 26px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 22px;
    border: 1.5px solid;
  }

  .diagnosis-banner.cavity {
    background: var(--danger-bg);
    border-color: var(--danger-border);
    color: var(--danger-text);
  }

  .diagnosis-banner.normal {
    background: var(--safe-bg);
    border-color: var(--safe-border);
    color: var(--safe-text);
  }

  .diag-sub {
    font-size: 0.75rem;
    font-weight: 800;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    opacity: 0.85;
  }

  .diag-title {
    font-size: 1.5rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin-top: 2px;
  }

  .diag-score-box { text-align: right; }
  .diag-score { font-size: 1.85rem; font-weight: 800; line-height: 1.1; }

  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 24px;
  }

  .metric-card {
    background: var(--bg-soft);
    border: 1px solid var(--border-soft);
    border-radius: var(--radius-md);
    padding: 16px 18px;
  }

  .metric-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-muted);
    margin-bottom: 4px;
  }

  .metric-value {
    font-size: 1.1rem;
    font-weight: 800;
    color: var(--text-main);
  }

  .images-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 20px;
    margin-bottom: 20px;
  }

  .img-panel {
    background: #0b1319;
    border-radius: 20px;
    overflow: hidden;
    border: 1px solid #1e313d;
    display: flex;
    flex-direction: column;
  }

  .img-panel img {
    width: 100%;
    aspect-ratio: 1 / 1;
    object-fit: contain;
    display: block;
    background: #070d12;
  }

  .img-caption {
    padding: 12px 16px;
    text-align: center;
    font-size: 0.84rem;
    font-weight: 700;
    color: #e6f2f5;
    background: #101e27;
    border-top: 1px solid #1e313d;
  }

  .clinical-note {
    background: var(--bg-soft);
    border-left: 4px solid var(--teal-primary);
    border-radius: 12px;
    padding: 14px 18px;
    font-size: 0.84rem;
    color: var(--text-muted);
  }

  .clinical-note strong { color: var(--text-main); }

  .error-alert {
    background: var(--danger-bg);
    border: 1px solid var(--danger-border);
    color: var(--danger-text);
    padding: 14px 18px;
    border-radius: var(--radius-md);
    font-weight: 600;
    font-size: 0.9rem;
    margin-bottom: 22px;
  }

  @media (max-width: 900px) {
    .hero-grid, .pipeline-cards, .metrics-grid, .images-grid {
      grid-template-columns: 1fr;
    }
    .nav-links { display: none; }
    .hero-card { padding: 28px 22px; }
    .hero-title { font-size: 1.9rem; }
  }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# 1. NAVBAR
# ==========================================================
st.markdown("""
<header class="navbar">
  <a href="#screening" class="brand">
    <div class="brand-icon">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M12 3v9" />
        <path d="M12 12c-2-2-5-2-7 1-2 3-2 7 1 8 2 .6 4-.4 5-2V12z" />
        <path d="M12 12c2-2 5-2 7 1 2 3 2 7-1 8-2 .6-4-.4-5-2V12z" />
      </svg>
    </div>
    <div>
      <div class="brand-title">SiParu AI</div>
      <div class="brand-sub">Pulmonary Diagnostics</div>
    </div>
  </a>

  <nav class="nav-links">
    <a href="#screening" class="active">Skrining CXR</a>
    <a href="#arsitektur">Arsitektur Model</a>
    <a href="#hasil">Hasil Analisis</a>
  </nav>

  <a href="#screening" class="nav-pill">Mulai Skrining</a>
</header>
""", unsafe_allow_html=True)

# ==========================================================
# 2. HERO CARD
# ==========================================================
st.markdown(
    """<section class="hero-card" id="screening">
<div class="hero-grid">
<div>
<div class="hero-badge">
<span>●</span> Sistem Pendukung Keputusan Klinis • Chest X-Ray
</div>
<h1 class="hero-title">Kesehatan Paru Anda,<br>Prioritas Utama Kami</h1>
<p class="hero-desc">
Skrining otomatis berbasis <strong>U-Net ResNet34</strong> dan klasifikasi radiomik untuk mendeteksi serta memvisualisasikan lokasi kandidat kavitas paru secara cepat dan presisi.
</p>
</div>
<div class="hero-visual">
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
<path d="M12 2v10" />
<path d="M12 12c-2.2-2-5.2-2-7.2 1-2 3-2 7 1.2 8 2 .6 4-.4 5-2V12z" />
<path d="M12 12c2.2-2 5.2-2 7.2 1 2 3 2 7-1.2 8-2 .6-4-.4-5-2V12z" />
</svg>
<div class="hero-visual-title">Hybrid Deep Learning &amp; Radiomics</div>
<div class="hero-visual-sub">Segmentasi U-Net + Ekstraksi Tekstur GLCM</div>
</div>
</div>
</section>""",
    unsafe_allow_html=True,
)


# ==========================================================
# 3. GLASSMORPHISM FORM (UPLOAD & PILIHAN MODEL)
# ==========================================================
MODEL_OPTIONS = {
    "svm_scratch": "SVM RBF From Scratch (Dual Opt • 37 Fitur)",
    "rf_scratch": "Random Forest Scratch (40 Trees • 20 Fitur)",
    "svm_lib": "SVM RBF Library (Scikit-Learn • 35 Fitur)",
}

with st.form("analyze_form"):
    col1, col2, col3 = st.columns([1.25, 1.25, 0.85])
    with col1:
        uploaded_file = st.file_uploader(
            "Citra Chest X-Ray (PNG / JPG)",
            type=["png", "jpg", "jpeg"],
            key="cxr_file",
        )
    with col2:
        selected_model = st.selectbox(
            "Algoritma Klasifikasi",
            options=list(MODEL_OPTIONS.keys()),
            format_func=lambda k: MODEL_OPTIONS[k],
            index=0,
        )
    with col3:
        submitted = st.form_submit_button("🔍 Analisis Sekarang")

# ==========================================================
# 4. PROSES PREDIKSI & TAMPILKAN HASIL
# ==========================================================
if submitted:
    if uploaded_file is None:
        st.markdown(
            '<div class="error-alert">⚠️ Silakan pilih file citra Chest X-Ray (PNG/JPG) terlebih dahulu.</div>',
            unsafe_allow_html=True,
        )
    else:
        in_path, out_path = None, None
        try:
            with st.spinner("Menganalisis citra radiografi paru (CLAHE → U-Net → Radiomics → Klasifikasi)..."):
                t0 = time.perf_counter()
                uid = uuid.uuid4().hex[:8]
                clean_name = "".join(c for c in uploaded_file.name if c.isalnum() or c in "._-") or "input_cxr.png"
                fname = f"{uid}_{clean_name}"
                in_path = os.path.join(UPLOAD_FOLDER, fname)
                out_path = os.path.join(RESULT_FOLDER, f"overlay_{fname}")

                with open(in_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                res = predictor.predict(
                    in_path,
                    model_choice=selected_model,
                    save_vis_path=out_path,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

                orig_url = file_to_data_url(in_path, uploaded_file.type or "image/png")
                overlay_url = file_to_data_url(out_path, "image/png") if os.path.exists(out_path) else orig_url

            banner_cls = "cavity" if res["label"] == "CAVITY" else "normal"
            diag_text = "TERDETEKSI KAVITAS PARU" if res["label"] == "CAVITY" else "TIDAK TERDETEKSI KAVITAS (NON-CAVITY)"

            st.markdown(f"""
            <section class="result-section" id="hasil">
              <div class="diagnosis-banner {banner_cls}">
                <div>
                  <div class="diag-sub">Hasil Klasifikasi Akhir • {uploaded_file.name}</div>
                  <div class="diag-title">{diag_text}</div>
                </div>
                <div class="diag-score-box">
                  <div class="diag-sub">Confidence Score</div>
                  <div class="diag-score">{res['confidence']}%</div>
                </div>
              </div>

              <div class="metrics-grid">
                <div class="metric-card">
                  <div class="metric-label">Model Aktif</div>
                  <div class="metric-value">{res['model_name']}</div>
                </div>
                <div class="metric-card">
                  <div class="metric-label">Rasio Area Lesi</div>
                  <div class="metric-value">{res['area_pct']}%</div>
                </div>
                <div class="metric-card">
                  <div class="metric-label">Puncak Prob. U-Net</div>
                  <div class="metric-value">{res['max_unet_prob']}%</div>
                </div>
                <div class="metric-card">
                  <div class="metric-label">Waktu Inferensi</div>
                  <div class="metric-value">{elapsed_ms} ms</div>
                </div>
              </div>

              <div class="images-grid">
                <div class="img-panel">
                  <img src="{orig_url}" alt="Input CXR" />
                  <div class="img-caption">Input CXR Asli ({uploaded_file.name})</div>
                </div>
                <div class="img-panel">
                  <img src="{overlay_url}" alt="Lokalisasi Kavitas" />
                  <div class="img-caption">Lokalisasi Kandidat Kavitas (U-Net ResNet34)</div>
                </div>
              </div>

              <div class="clinical-note">
                <strong>Catatan Klinis:</strong> SiParu merupakan sistem pendukung keputusan (<em>Clinical Decision Support System</em>) untuk skrining awal dan wajib diverifikasi oleh dokter spesialis radiologi atau dokter paru.
              </div>
            </section>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.markdown(
                f'<div class="error-alert">⚠️ Gagal memproses citra: {str(e)}</div>',
                unsafe_allow_html=True,
            )
        finally:
            for p in (in_path, out_path):
                if p and os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

# ==========================================================
# 5. 3 KARTU PIPELINE MODEL
# ==========================================================
rf_cls = "active-model" if selected_model == "rf_scratch" else ""
svm_s_cls = "active-model" if selected_model == "svm_scratch" else ""
svm_l_cls = "active-model" if selected_model == "svm_lib" else ""

st.markdown(f"""<section id="arsitektur">
<div class="section-header">
<h2>Pipeline Klasifikasi SiParu</h2>
<p>Pilih algoritma klasifikasi pada bilah skrining di atas untuk membandingkan hasil prediksi</p>
</div>
<div class="pipeline-cards">
<div class="dept-card {rf_cls}">
<div class="dept-icon-box">
<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
<path d="M12 3v18M5 8l7-5 7 5M5 16l7-5 7 5" />
</svg>
</div>
<h3>Random Forest Scratch</h3>
<p>40 Decision Trees dengan 20 fitur morfologi tepi kavitas &amp; tekstur GLCM</p>
</div>
<div class="dept-card {svm_s_cls}">
<div class="dept-icon-box">
<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
<circle cx="12" cy="12" r="9" />
<path d="M8 15c2-6 6-6 8 0" />
</svg>
</div>
<h3>SVM RBF From Scratch</h3>
<p>Optimasi Dual Kernel RBF dengan 37 fitur radiomik v4 &amp; seleksi fitur</p>
</div>
<div class="dept-card {svm_l_cls}">
<div class="dept-icon-box">
<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
<path d="M3 12h4l3-9 4 18 3-9h4" />
</svg>
</div>
<h3>SVM RBF Library</h3>
<p>Implementasi Scikit-Learn terkalibrasi probabilitas pada 35 fitur ROI</p>
</div>
</div>
</section>""", unsafe_allow_html=True)
