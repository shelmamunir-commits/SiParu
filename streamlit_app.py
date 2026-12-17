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
    margin-bottom: 30px;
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
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    cursor: pointer;
  }

  .dept-card:hover {
    transform: translateY(-3px);
    box-shadow: var(--shadow-float);
  }

  .dept-card-link {
    display: block;
    text-decoration: none;
    color: inherit;
  }

  .dept-card-link:hover {
    text-decoration: none;
    color: inherit;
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
    animation: fadeUp 0.4s ease;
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

  /* Kartu hero gabungan (hero + form) agar sama dengan versi Flask */
  .st-key-hero_card {
    background: linear-gradient(125deg, #d7ebf2 0%, #e9f4f8 52%, #cbe3ec 100%);
    border-radius: 28px;
    padding: 44px 44px 36px;
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.85);
    box-shadow: var(--shadow-card);
    margin-bottom: 34px;
  }

  .st-key-hero_card::after {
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

  .st-key-hero_card > div {
    position: relative;
    z-index: 1;
  }

  .st-key-hero_card .hero-card {
    background: transparent;
    border: none;
    border-radius: 0;
    box-shadow: none;
    padding: 0;
    margin-bottom: 0;
    overflow: visible;
  }

  .st-key-hero_card .hero-card::after {
    display: none;
  }

  .st-key-hero_card div[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.72) !important;
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.95) !important;
    padding: 18px 22px !important;
    margin-bottom: 0 !important;
    box-shadow: 0 12px 30px rgba(34, 78, 92, 0.08) !important;
  }

  /* Loading overlay dengan animasi pemindaian paru & quotes */
  .loading-overlay {
    position: fixed;
    inset: 0;
    background: rgba(232, 244, 248, 0.86);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    z-index: 9999;
    display: none;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }

  .loading-overlay.active {
    display: flex;
    animation: fadeIn 0.25s ease;
  }

  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
  }

  @keyframes fadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
  }

  .loading-modal {
    background: #ffffff;
    border-radius: 28px;
    max-width: 520px;
    width: 100%;
    padding: 36px 32px;
    text-align: center;
    box-shadow: 0 24px 60px rgba(27, 73, 88, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.95);
  }

  .lung-scanner-wrap {
    width: 96px;
    height: 96px;
    margin: 0 auto 20px;
    border-radius: 26px;
    background: linear-gradient(135deg, #dff0f5, #c8e5ee);
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    box-shadow: 0 10px 25px var(--teal-glow);
  }

  .lung-scanner-wrap svg {
    width: 52px;
    height: 52px;
    color: var(--teal-dark);
    animation: breathe 2.2s ease-in-out infinite;
  }

  .scan-beam {
    position: absolute;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, transparent, #0ea5e9, #38bdf8, transparent);
    box-shadow: 0 0 12px #0ea5e9;
    animation: scanMove 2s ease-in-out infinite;
  }

  @keyframes breathe {
    0%, 100% { transform: scale(0.95); opacity: 0.85; }
    50% { transform: scale(1.06); opacity: 1; }
  }

  @keyframes scanMove {
    0% { top: 10%; }
    50% { top: 88%; }
    100% { top: 10%; }
  }

  .loading-title {
    font-size: 1.25rem;
    font-weight: 800;
    color: var(--text-main);
    margin-bottom: 6px;
  }

  .loading-step {
    position: relative;
    height: 22px;
    margin-bottom: 16px;
  }

  .step-item {
    position: absolute;
    inset: 0;
    font-size: 0.84rem;
    font-weight: 700;
    color: var(--teal-dark);
    opacity: 0;
    animation: stepFade 0.85s ease forwards;
  }

  .step-item:nth-child(1) { animation-delay: 0s; }
  .step-item:nth-child(2) { animation-delay: 0.85s; }
  .step-item:nth-child(3) { animation-delay: 1.7s; }
  .step-item:nth-child(4) {
    animation: stepHold 0.2s ease 2.55s forwards;
  }

  @keyframes stepFade {
    0% { opacity: 0; }
    12% { opacity: 1; }
    82% { opacity: 1; }
    100% { opacity: 0; }
  }

  @keyframes stepHold {
    from { opacity: 0; }
    to { opacity: 1; }
  }

  .progress-track {
    width: 100%;
    height: 8px;
    background: #e4f1f5;
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 24px;
  }

  .progress-fill {
    height: 100%;
    width: 15%;
    background: linear-gradient(90deg, var(--teal-primary), #38bdf8);
    border-radius: 999px;
    animation: progressAdvance 4.5s ease-in-out forwards;
  }

  @keyframes progressAdvance {
    0% { width: 15%; }
    30% { width: 55%; }
    60% { width: 80%; }
    100% { width: 95%; }
  }

  .quote-box {
    background: var(--bg-soft);
    border: 1px solid var(--border-soft);
    border-radius: 18px;
    padding: 18px 20px;
    text-align: left;
    position: relative;
    min-height: 165px;
    box-sizing: border-box;
  }

  .quote-tag {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--teal-dark);
    background: #dcf0f5;
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 8px;
  }

  .quote-stage {
    position: relative;
    min-height: 104px;
  }

  .quote-slide {
    position: absolute;
    inset: 0;
    opacity: 0;
    animation: quoteCycle 13s linear infinite;
  }

  .quote-slide:nth-child(1) { animation-delay: 0s; }
  .quote-slide:nth-child(2) { animation-delay: 2.6s; }
  .quote-slide:nth-child(3) { animation-delay: 5.2s; }
  .quote-slide:nth-child(4) { animation-delay: 7.8s; }
  .quote-slide:nth-child(5) { animation-delay: 10.4s; }

  @keyframes quoteCycle {
    0% { opacity: 1; }
    16% { opacity: 1; }
    20% { opacity: 0; }
    100% { opacity: 0; }
  }

  .quote-text {
    font-size: 0.88rem;
    font-weight: 600;
    color: var(--text-main);
    font-style: italic;
    line-height: 1.5;
  }

  .quote-author {
    font-size: 0.76rem;
    font-weight: 700;
    color: var(--text-muted);
    margin-top: 6px;
  }

  @media (max-width: 900px) {
    .hero-grid, .pipeline-cards, .metrics-grid, .images-grid {
      grid-template-columns: 1fr;
    }
    .nav-links { display: none; }
    .hero-card { padding: 28px 22px; }
    .st-key-hero_card { padding: 28px 22px; }
    .hero-title { font-size: 1.9rem; }
  }
</style>
""", unsafe_allow_html=True)

LOADING_OVERLAY_HTML = """
<div class="loading-overlay active" id="loadingOverlay">
  <div class="loading-modal">
    <div class="lung-scanner-wrap">
      <div class="scan-beam"></div>
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
        <path d="M12 3v9" />
        <path d="M12 12c-2-2-5-2-7 1-2 3-2 7 1 8 2 .6 4-.4 5-2V12z" />
        <path d="M12 12c2-2 5-2 7 1 2 3 2 7-1 8-2 .6-4-.4-5-2V12z" />
      </svg>
    </div>
    <div class="loading-title">Menganalisis Citra Radiografi Paru...</div>
    <div class="loading-step">
      <div class="step-item">Tahap 1/4: Peningkatan kontras jaringan paru (CLAHE 512×512)...</div>
      <div class="step-item">Tahap 2/4: Segmentasi area kandidat kavitas (U-Net ResNet34)...</div>
      <div class="step-item">Tahap 3/4: Ekstraksi fitur morfologi rim &amp; tekstur GLCM...</div>
      <div class="step-item">Tahap 4/4: Klasifikasi akhir &amp; pembuatan peta visualisasi...</div>
    </div>
    <div class="progress-track">
      <div class="progress-fill"></div>
    </div>
    <div class="quote-box">
      <span class="quote-tag">Tahukah Kamu? • Edukasi Kesehatan Paru</span>
      <div class="quote-stage">
        <div class="quote-slide">
          <div class="quote-text">“Setiap hari, paru-paru manusia memproses lebih dari 11.000 liter udara untuk menjaga setiap sel tubuh tetap hidup dan bertenaga.”</div>
          <div class="quote-author">— Fakta Fisiologi Respirasi</div>
        </div>
        <div class="quote-slide">
          <div class="quote-text">“Kavitas paru sering muncul pada lobus atas akibat nekrosis jaringan. Deteksi dini melalui radiografi dada mempercepat penanganan klinis yang tepat.”</div>
          <div class="quote-author">— Panduan Radiologi Toraks</div>
        </div>
        <div class="quote-slide">
          <div class="quote-text">“Merawat paru-paru hari ini adalah investasi untuk setiap tawa, langkah, dan napas lega di hari tua.”</div>
          <div class="quote-author">— Edukasi Kesehatan Paru SiParu</div>
        </div>
        <div class="quote-slide">
          <div class="quote-text">“Jika dibentangkan, luas permukaan seluruh alveolus di dalam sepasang paru-paru manusia setara dengan setengah lapangan tenis.”</div>
          <div class="quote-author">— Anatomi Sistem Pernapasan</div>
        </div>
        <div class="quote-slide">
          <div class="quote-text">“Teknologi AI membantu memetakan area mencurigakan pada citra X-Ray secara objektif sebagai pendamping keputusan dokter.”</div>
          <div class="quote-author">— SiParu Clinical Decision Support</div>
        </div>
      </div>
    </div>
  </div>
</div>
"""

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
# 2. HERO CARD + FORM
# ==========================================================
MODEL_OPTIONS = {
    "svm_scratch": "SVM RBF From Scratch (Dual Opt • 37 Fitur)",
    "rf_scratch": "Random Forest Scratch (40 Trees • 20 Fitur)",
    "svm_lib": "SVM RBF Library (Scikit-Learn • 35 Fitur)",
}

if "model_choice" not in st.session_state:
    qp_model = st.query_params.get("model", "svm_scratch")
    if isinstance(qp_model, list):
        qp_model = qp_model[0]
    st.session_state["model_choice"] = qp_model if qp_model in MODEL_OPTIONS else "svm_scratch"

with st.container(key="hero_card"):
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
                key="model_choice",
            )
        with col3:
            submitted = st.form_submit_button("🔍 Analisis Sekarang")

# ==========================================================
# 4. PROSES PREDIKSI & TAMPILKAN HASIL
# ==========================================================
overlay_slot = st.empty()

if submitted:
    if uploaded_file is None:
        st.markdown(
            '<div class="error-alert">⚠️ Silakan pilih file citra Chest X-Ray (PNG/JPG) terlebih dahulu.</div>',
            unsafe_allow_html=True,
        )
    else:
        in_path, out_path = None, None
        try:
            overlay_slot.markdown(LOADING_OVERLAY_HTML, unsafe_allow_html=True)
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
            overlay_slot.empty()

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
            overlay_slot.empty()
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
<p>Klik salah satu kartu model di bawah untuk langsung memilihnya pada bilah skrining di atas</p>
</div>
<div class="pipeline-cards">
<a class="dept-card-link" href="?model=rf_scratch#arsitektur" target="_self">
<div class="dept-card {rf_cls}">
<div class="dept-icon-box">
<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
<path d="M12 3v18M5 8l7-5 7 5M5 16l7-5 7 5" />
</svg>
</div>
<h3>Random Forest Scratch</h3>
<p>40 Decision Trees dengan 20 fitur morfologi tepi kavitas &amp; tekstur GLCM</p>
</div>
</a>
<a class="dept-card-link" href="?model=svm_scratch#arsitektur" target="_self">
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
</a>
<a class="dept-card-link" href="?model=svm_lib#arsitektur" target="_self">
<div class="dept-card {svm_l_cls}">
<div class="dept-icon-box">
<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
<path d="M3 12h4l3-9 4 18 3-9h4" />
</svg>
</div>
<h3>SVM RBF Library</h3>
<p>Implementasi Scikit-Learn terkalibrasi probabilitas pada 35 fitur ROI</p>
</div>
</a>
</div>
</section>""", unsafe_allow_html=True)
