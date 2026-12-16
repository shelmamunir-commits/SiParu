import os
import time
import tempfile
import random
import base64
import streamlit as st
from models_ml import SiParuPredictor

st.set_page_config(
    page_title="SiParu AI — Pulmonary Cavity Diagnostics",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS ala CarePlus Medical (Menyembunyikan header bawaan Streamlit & membentuk UI modern)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }

    /* Sembunyikan elemen bawaan Streamlit yang mengganggu */
    #MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"] {
        display: none !important;
    }

    .stApp {
        background: linear-gradient(180deg, #e5f1f6 0%, #f4f9fb 45%, #eaf4f8 100%) !important;
        color: #13222b !important;
    }

    .block-container {
        max-width: 1140px !important;
        padding-top: 1.5rem !important;
        padding-bottom: 3.5rem !important;
    }

    /* Navbar ala CarePlus Medical */
    .cp-navbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 8px 4px 22px;
    }
    .cp-brand {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .cp-logo {
        width: 44px;
        height: 44px;
        border-radius: 14px;
        background: linear-gradient(135deg, #569daa, #3b7d8a);
        display: flex;
        align-items: center;
        justify-content: center;
        color: #ffffff;
        box-shadow: 0 8px 20px rgba(86, 157, 170, 0.28);
    }
    .cp-brand-title {
        font-weight: 800;
        font-size: 1.2rem;
        color: #13222b;
        line-height: 1.1;
    }
    .cp-brand-sub {
        font-size: 0.72rem;
        font-weight: 700;
        color: #3b7d8a;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .cp-nav-links {
        display: flex;
        gap: 26px;
        font-size: 0.9rem;
        font-weight: 600;
        color: #5a707c;
    }
    .cp-nav-pill {
        background: linear-gradient(135deg, #569daa, #3b7d8a);
        color: #ffffff !important;
        padding: 10px 22px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 700;
        box-shadow: 0 6px 16px rgba(86, 157, 170, 0.25);
    }

    /* Hero Banner */
    .cp-hero {
        background: linear-gradient(125deg, #d5eaf2 0%, #eaf5f9 52%, #cae3ec 100%);
        border-radius: 28px;
        padding: 38px 40px;
        border: 1px solid rgba(255, 255, 255, 0.92);
        box-shadow: 0 14px 36px rgba(24, 58, 72, 0.07);
        display: grid;
        grid-template-columns: 1.4fr 0.8fr;
        gap: 24px;
        align-items: center;
        margin-bottom: 22px;
    }
    .cp-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(255, 255, 255, 0.82);
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        color: #3b7d8a;
        margin-bottom: 14px;
        border: 1px solid #ffffff;
    }
    .cp-hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        line-height: 1.15;
        letter-spacing: -0.03em;
        color: #13222b;
        margin: 0 0 10px 0;
    }
    .cp-hero-desc {
        font-size: 0.98rem;
        color: #526875;
        margin: 0;
        line-height: 1.55;
    }
    .cp-hero-card-right {
        background: rgba(255, 255, 255, 0.72);
        backdrop-filter: blur(12px);
        border: 1px solid #ffffff;
        border-radius: 22px;
        padding: 22px 18px;
        text-align: center;
        box-shadow: 0 10px 24px rgba(45, 92, 108, 0.06);
    }

    /* Styling Kontrol Input Streamlit agar menyatu dengan tema Glassmorphism */
    [data-testid="stFileUploader"] {
        background: #ffffff;
        padding: 14px 18px;
        border-radius: 18px;
        border: 1.5px solid #dcebf0;
        box-shadow: 0 8px 24px rgba(24, 58, 72, 0.04);
    }
    [data-testid="stFileUploader"] section {
        background: #f4fafc !important;
        border: 1.5px dashed #8bc0cc !important;
        border-radius: 14px !important;
        padding: 12px !important;
    }
    div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        border-radius: 16px !important;
        border: 1.5px solid #dcebf0 !important;
        min-height: 52px !important;
        font-weight: 600 !important;
        color: #13222b !important;
        box-shadow: 0 8px 24px rgba(24, 58, 72, 0.04);
    }

    /* Tombol Analisis Pill Gradient */
    .stButton > button {
        width: 100% !important;
        height: 54px !important;
        border-radius: 999px !important;
        background: linear-gradient(135deg, #569daa, #3b7d8a) !important;
        color: #ffffff !important;
        border: none !important;
        font-weight: 700 !important;
        font-size: 0.96rem !important;
        box-shadow: 0 10px 24px rgba(59, 125, 138, 0.28) !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 14px 28px rgba(59, 125, 138, 0.36) !important;
    }

    /* 3 Kartu Pipeline ala "Our Departments" */
    .cp-section-title {
        text-align: center;
        margin: 28px 0 18px;
    }
    .cp-section-title h2 {
        font-size: 1.4rem;
        font-weight: 800;
        color: #13222b;
        margin: 0;
    }
    .cp-section-title p {
        font-size: 0.88rem;
        color: #5a707c;
        margin: 4px 0 0 0;
    }
    .cp-dept-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 18px;
        margin-bottom: 28px;
    }
    .cp-dept-card {
        background: #ffffff;
        border-radius: 22px;
        padding: 24px 20px;
        text-align: center;
        border: 1.5px solid #ffffff;
        box-shadow: 0 10px 28px rgba(24, 58, 72, 0.05);
    }
    .cp-dept-card.active {
        border-color: #569daa;
        background: linear-gradient(180deg, #ffffff 0%, #f1f9fb 100%);
    }
    .cp-dept-icon {
        width: 56px;
        height: 56px;
        margin: 0 auto 12px;
        border-radius: 16px;
        background: linear-gradient(135deg, #dff0f5, #c4e3ec);
        color: #3b7d8a;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.5rem;
    }
    .cp-dept-card h3 {
        font-size: 1rem;
        font-weight: 800;
        color: #13222b;
        margin: 0 0 5px 0;
    }
    .cp-dept-card p {
        font-size: 0.8rem;
        color: #5a707c;
        margin: 0;
    }

    /* Loading Scanner Card */
    .cp-loader-box {
        background: #ffffff;
        border-radius: 26px;
        padding: 32px 28px;
        text-align: center;
        box-shadow: 0 18px 45px rgba(27, 73, 88, 0.14);
        border: 1px solid #dcebf0;
        margin: 18px 0;
    }
    .lung-pulse {
        width: 78px;
        height: 78px;
        margin: 0 auto 14px;
        border-radius: 22px;
        background: linear-gradient(135deg, #dff0f5, #c8e5ee);
        display: flex;
        align-items: center;
        justify-content: center;
        color: #3b7d8a;
        animation: pulseBreathe 1.8s ease-in-out infinite;
    }
    @keyframes pulseBreathe {
        0%, 100% { transform: scale(0.95); }
        50% { transform: scale(1.07); }
    }
    .cp-quote-box {
        background: #f4fafc;
        border: 1px solid #dcebf0;
        border-radius: 16px;
        padding: 16px 20px;
        margin-top: 16px;
        text-align: left;
    }
    .cp-quote-tag {
        display: inline-block;
        background: #dcf0f5;
        color: #3b7d8a;
        font-size: 0.7rem;
        font-weight: 800;
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 6px;
        text-transform: uppercase;
    }

    /* Result Container */
    .cp-result-wrap {
        background: #ffffff;
        border-radius: 28px;
        padding: 28px;
        box-shadow: 0 18px 42px rgba(42, 92, 107, 0.1);
        border: 1px solid #dcebf0;
        margin-top: 14px;
    }
    .cp-diag-banner {
        border-radius: 18px;
        padding: 20px 26px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 20px;
        border: 1.5px solid;
    }
    .cp-diag-banner.cavity {
        background: #fff1f1;
        border-color: #fecaca;
        color: #c81e1e;
    }
    .cp-diag-banner.normal {
        background: #ecfdf5;
        border-color: #a7f3d0;
        color: #047857;
    }
    .cp-metrics-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
        margin-bottom: 22px;
    }
    .cp-metric-item {
        background: #f4fafc;
        border: 1px solid #dcebf0;
        border-radius: 16px;
        padding: 15px 18px;
    }
    .cp-metric-lbl {
        font-size: 0.78rem;
        font-weight: 600;
        color: #5a707c;
        margin-bottom: 4px;
    }
    .cp-metric-val {
        font-size: 1.12rem;
        font-weight: 800;
        color: #13222b;
    }
    .cp-img-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 20px;
        margin-bottom: 18px;
    }
    .cp-img-card {
        background: #0b1319;
        border-radius: 20px;
        overflow: hidden;
        border: 1px solid #1e313d;
    }
    .cp-img-card img {
        width: 100%;
        aspect-ratio: 1 / 1;
        object-fit: contain;
        display: block;
        background: #070d12;
    }
    .cp-img-cap {
        padding: 11px 16px;
        text-align: center;
        font-size: 0.84rem;
        font-weight: 700;
        color: #e6f2f5;
        background: #101e27;
    }
    .cp-note {
        background: #f4fafc;
        border-left: 4px solid #569daa;
        border-radius: 12px;
        padding: 13px 18px;
        font-size: 0.84rem;
        color: #5a707c;
    }

    @media (max-width: 860px) {
        .cp-hero, .cp-dept-grid, .cp-metrics-grid, .cp-img-grid {
            grid-template-columns: 1fr;
        }
        .cp-nav-links { display: none; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

LUNG_QUOTES = [
    ("“Setiap hari, paru-paru manusia memproses lebih dari 11.000 liter udara untuk menjaga setiap sel tubuh tetap hidup dan bertenaga.”", "— Fisiologi Sistem Respirasi"),
    ("“Kavitas paru sering muncul pada lobus atas akibat nekrosis jaringan. Deteksi dini melalui radiografi dada mempercepat penanganan klinis.”", "— Panduan Radiologi Toraks"),
    ("“Jika dibentangkan, luas permukaan seluruh alveolus di dalam sepasang paru-paru manusia setara dengan setengah lapangan tenis.”", "— Anatomi Pernapasan Manusia"),
    ("“Teknologi AI membantu memetakan area mencurigakan pada citra X-Ray secara objektif sebagai pendamping keputusan dokter.”", "— SiParu Clinical Decision Support"),
]

LUNG_SVG = """
<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
  <path d="M12 3v9" />
  <path d="M12 12c-2-2-5-2-7 1-2 3-2 7 1 8 2 .6 4-.4 5-2V12z" />
  <path d="M12 12c2-2 5-2 7 1 2 3 2 7-1 8-2 .6-4-.4-5-2V12z" />
</svg>
"""


def to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


@st.cache_resource
def load_predictor():
    return SiParuPredictor()


predictor = load_predictor()

# 1. Navbar CarePlus Medical
st.markdown(
    f"""
    <div class="cp-navbar">
        <div class="cp-brand">
            <div class="cp-logo">{LUNG_SVG}</div>
            <div>
                <div class="cp-brand-title">SiParu AI</div>
                <div class="cp-brand-sub">Pulmonary Diagnostics</div>
            </div>
        </div>
        <div class="cp-nav-links">
            <span style="color:#3b7d8a;">Skrining CXR</span>
            <span>Arsitektur Model</span>
            <span>Hasil Analisis</span>
        </div>
        <div class="cp-nav-pill">Clinical AI Screening</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2. Hero Card
st.markdown(
    """
    <div class="cp-hero">
        <div>
            <div class="cp-badge">● Sistem Pendukung Keputusan Klinis • Chest X-Ray</div>
            <h1 class="cp-hero-title">Kesehatan Paru Anda,<br>Prioritas Utama Kami</h1>
            <p class="cp-hero-desc">
                Skrining otomatis berbasis <b>U-Net ResNet34</b> dan klasifikasi radiomik untuk mendeteksi serta memvisualisasikan lokasi kandidat kavitas paru secara cepat dan presisi.
            </p>
        </div>
        <div class="cp-hero-card-right">
            <svg width="62" height="62" viewBox="0 0 24 24" fill="none" stroke="#569daa" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" style="margin-bottom:8px;">
              <path d="M12 2v10" />
              <path d="M12 12c-2.2-2-5.2-2-7.2 1-2 3-2 7 1.2 8 2 .6 4-.4 5-2V12z" />
              <path d="M12 12c2.2-2 5.2-2 7.2 1 2 3 2 7-1.2 8-2 .6-4-.4-5-2V12z" />
            </svg>
            <div style="font-weight:800; font-size:0.95rem; color:#13222b;">Hybrid Deep Learning & Radiomics</div>
            <div style="font-size:0.78rem; color:#5a707c; margin-top:3px;">Segmentasi U-Net + Ekstraksi Tekstur GLCM</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 3. Control Bar (Upload + Pilihan Algoritma + Tombol)
col_up, col_mod, col_btn = st.columns([1.35, 1.35, 0.75], vertical_alignment="center")

with col_up:
    uploaded_file = st.file_uploader("Unggah Citra Chest X-Ray (PNG / JPG)", type=["png", "jpg", "jpeg"])

with col_mod:
    model_options = {
        "Random Forest Scratch (40 Trees • 20 Fitur)": "rf_scratch",
        "SVM RBF From Scratch (Dual Opt • 37 Fitur)": "svm_scratch",
        "SVM RBF Library (Scikit-Learn • 35 Fitur)": "svm_lib",
    }
    chosen_label = st.selectbox("Pilih Algoritma Klasifikasi", list(model_options.keys()))
    selected_model = model_options[chosen_label]

with col_btn:
    st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
    run_btn = st.button("🔍 Analisis Sekarang")

# 4. Area Loading & Hasil Analisis
loader_placeholder = st.empty()

if run_btn:
    if uploaded_file is None:
        st.warning("⚠️ Silakan unggah file citra Chest X-Ray (PNG/JPG) terlebih dahulu.")
    else:
        q_text, q_auth = random.choice(LUNG_QUOTES)
        loader_placeholder.markdown(
            f"""
            <div class="cp-loader-box">
                <div class="lung-pulse">
                    <svg width="42" height="42" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                      <path d="M12 3v9" />
                      <path d="M12 12c-2-2-5-2-7 1-2 3-2 7 1 8 2 .6 4-.4 5-2V12z" />
                      <path d="M12 12c2-2 5-2 7 1 2 3 2 7-1 8-2 .6-4-.4-5-2V12z" />
                    </svg>
                </div>
                <div style="font-size:1.2rem; font-weight:800; color:#13222b;">Menganalisis Citra Radiografi Paru...</div>
                <div style="font-size:0.85rem; font-weight:700; color:#3b7d8a; margin-top:4px;">
                    Menjalankan CLAHE 512×512 → Segmentasi U-Net ResNet34 → Ekstraksi Fitur GLCM...
                </div>
                <div class="cp-quote-box">
                    <div class="cp-quote-tag">Tahukah Kamu? • Edukasi Kesehatan Paru</div>
                    <div style="font-size:0.88rem; font-weight:600; color:#13222b; font-style:italic;">{q_text}</div>
                    <div style="font-size:0.76rem; font-weight:700; color:#5a707c; margin-top:5px;">{q_auth}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tmp_dir = tempfile.gettempdir()
        in_path = os.path.join(tmp_dir, f"st_in_{uploaded_file.name}")
        out_path = os.path.join(tmp_dir, f"st_out_{uploaded_file.name}.png")

        with open(in_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        t0 = time.perf_counter()
        res = predictor.predict(in_path, model_choice=selected_model, save_vis_path=out_path)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        orig_b64 = to_base64(in_path)
        over_b64 = to_base64(out_path)

        # Hapus kartu loading begitu selesai
        loader_placeholder.empty()

        is_cavity = res["label"] == "CAVITY"
        banner_cls = "cavity" if is_cavity else "normal"
        banner_title = "TERDETEKSI KAVITAS PARU" if is_cavity else "TIDAK TERDETEKSI KAVITAS (NON-CAVITY)"

        st.markdown(
            f"""
            <div class="cp-result-wrap">
                <div class="cp-diag-banner {banner_cls}">
                    <div>
                        <div style="font-size:0.75rem; font-weight:800; letter-spacing:0.06em; text-transform:uppercase; opacity:0.85;">
                            Hasil Klasifikasi Akhir • {uploaded_file.name}
                        </div>
                        <div style="font-size:1.45rem; font-weight:800; margin-top:2px;">{banner_title}</div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:0.75rem; font-weight:800; letter-spacing:0.06em; text-transform:uppercase; opacity:0.85;">
                            Confidence Score
                        </div>
                        <div style="font-size:1.85rem; font-weight:800; line-height:1.1;">{res['confidence']}%</div>
                    </div>
                </div>

                <div class="cp-metrics-grid">
                    <div class="cp-metric-item">
                        <div class="cp-metric-lbl">Model Aktif</div>
                        <div class="cp-metric-val">{res['model_name'].split('(')[0].strip()}</div>
                    </div>
                    <div class="cp-metric-item">
                        <div class="cp-metric-lbl">Rasio Area Lesi</div>
                        <div class="cp-metric-val">{res['area_pct']}%</div>
                    </div>
                    <div class="cp-metric-item">
                        <div class="cp-metric-lbl">Puncak Prob. U-Net</div>
                        <div class="cp-metric-val">{res['max_unet_prob']}%</div>
                    </div>
                    <div class="cp-metric-item">
                        <div class="cp-metric-lbl">Waktu Inferensi</div>
                        <div class="cp-metric-val">{elapsed_ms} ms</div>
                    </div>
                </div>

                <div class="cp-img-grid">
                    <div class="cp-img-card">
                        <img src="data:image/png;base64,{orig_b64}" alt="Input CXR" />
                        <div class="cp-img-cap">Input CXR Asli ({uploaded_file.name})</div>
                    </div>
                    <div class="cp-img-card">
                        <img src="data:image/png;base64,{over_b64}" alt="Lokalisasi Kavitas" />
                        <div class="cp-img-cap">Lokalisasi Kandidat Kavitas (U-Net ResNet34)</div>
                    </div>
                </div>

                <div class="cp-note">
                    <b>Catatan Klinis:</b> SiParu merupakan sistem pendukung keputusan (<i>Clinical Decision Support System</i>) untuk skrining awal dan wajib diverifikasi oleh dokter spesialis radiologi atau dokter paru.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# 5. 3 Kartu Pipeline Model ala "Our Departments"
rf_act = "active" if selected_model == "rf_scratch" else ""
svms_act = "active" if selected_model == "svm_scratch" else ""
svml_act = "active" if selected_model == "svm_lib" else ""

st.markdown(
    f"""
    <div class="cp-section-title">
        <h2>Pipeline Klasifikasi SiParu</h2>
        <p>Arsitektur model klasifikasi radiomik yang terintegrasi dengan segmentasi U-Net ResNet34</p>
    </div>
    <div class="cp-dept-grid">
        <div class="cp-dept-card {rf_act}">
            <div class="cp-dept-icon">🌲</div>
            <h3>Random Forest Scratch</h3>
            <p>40 Decision Trees dengan 20 fitur morfologi tepi kavitas & tekstur GLCM</p>
        </div>
        <div class="cp-dept-card {svms_act}">
            <div class="cp-dept-icon">🎯</div>
            <h3>SVM RBF From Scratch</h3>
            <p>Optimasi Dual Kernel RBF dengan 37 fitur radiomik v4 & seleksi fitur</p>
        </div>
        <div class="cp-dept-card {svml_act}">
            <div class="cp-dept-icon">📈</div>
            <h3>SVM RBF Library</h3>
            <p>Implementasi Scikit-Learn terkalibrasi probabilitas pada 35 fitur ROI</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
