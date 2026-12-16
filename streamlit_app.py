import os
import time
import tempfile
import random
import streamlit as st
from models_ml import SiParuPredictor

st.set_page_config(
    page_title="SiParu AI — Skrining Kavitas Paru",
    page_icon="🫁",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #e5f1f6 0%, #f4f9fb 50%, #eaf4f8 100%);
        color: #13222b;
    }
    .hero-box {
        background: linear-gradient(125deg, #d7ebf2 0%, #e9f4f8 55%, #cbe3ec 100%);
        border-radius: 24px;
        padding: 32px 36px;
        border: 1px solid rgba(255, 255, 255, 0.9);
        box-shadow: 0 12px 32px rgba(24, 58, 72, 0.06);
        margin-bottom: 24px;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.85);
        color: #3b7d8a;
        font-weight: 700;
        font-size: 0.8rem;
        padding: 5px 14px;
        border-radius: 999px;
        margin-bottom: 10px;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #13222b;
        margin: 0 0 8px 0;
        line-height: 1.15;
    }
    .hero-sub {
        color: #5a707c;
        font-size: 0.98rem;
        margin: 0;
    }
    .diag-cavity {
        background: #fff1f1;
        border: 1.5px solid #fecaca;
        color: #c81e1e;
        padding: 18px 24px;
        border-radius: 18px;
        font-weight: 800;
        font-size: 1.25rem;
        margin-bottom: 16px;
    }
    .diag-normal {
        background: #ecfdf5;
        border: 1.5px solid #a7f3d0;
        color: #047857;
        padding: 18px 24px;
        border-radius: 18px;
        font-weight: 800;
        font-size: 1.25rem;
        margin-bottom: 16px;
    }
    .quote-card {
        background: #f4fafc;
        border-left: 4px solid #569daa;
        padding: 14px 18px;
        border-radius: 12px;
        color: #13222b;
        font-style: italic;
        margin-top: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

LUNG_QUOTES = [
    "“Setiap hari, paru-paru manusia memproses lebih dari 11.000 liter udara untuk menjaga setiap sel tubuh tetap hidup dan bertenaga.” — Fisiologi Respirasi",
    "“Kavitas paru sering muncul pada lobus atas akibat nekrosis jaringan. Deteksi dini melalui radiografi dada mempercepat penanganan klinis.” — Panduan Radiologi Toraks",
    "“Jika dibentangkan, luas permukaan seluruh alveolus di dalam sepasang paru-paru manusia setara dengan setengah lapangan tenis.” — Anatomi Respirasi",
    "“Teknologi AI membantu memetakan area mencurigakan pada citra X-Ray secara objektif sebagai pendamping keputusan dokter.” — SiParu Clinical Support",
]


@st.cache_resource
def load_predictor():
    return SiParuPredictor()


predictor = load_predictor()

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-badge">● Sistem Pendukung Keputusan Klinis • Chest X-Ray</div>
        <h1 class="hero-title">SiParu AI — Kesehatan Paru Anda, Prioritas Utama Kami</h1>
        <p class="hero-sub">Skrining otomatis berbasis <b>U-Net ResNet34</b> dan ekstraksi fitur radiomik (morfologi rim & tekstur GLCM) untuk mendeteksi serta memvisualisasikan kandidat kavitas paru.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col_up, col_mod, col_btn = st.columns([1.4, 1.4, 0.8], vertical_alignment="bottom")

with col_up:
    uploaded_file = st.file_uploader("Citra Chest X-Ray (PNG / JPG)", type=["png", "jpg", "jpeg"])

with col_mod:
    model_label = st.selectbox(
        "Algoritma Klasifikasi",
        [
            "Random Forest Scratch (40 Trees • 20 Fitur)",
            "SVM RBF From Scratch (Dual Opt • 37 Fitur)",
            "SVM RBF Library (Scikit-Learn • 35 Fitur)",
        ],
    )

model_map = {
    "Random Forest Scratch (40 Trees • 20 Fitur)": "rf_scratch",
    "SVM RBF From Scratch (Dual Opt • 37 Fitur)": "svm_scratch",
    "SVM RBF Library (Scikit-Learn • 35 Fitur)": "svm_lib",
}
selected_model = model_map[model_label]

with col_btn:
    run_btn = st.button("🔍 Analisis Sekarang", type="primary", use_container_width=True)

if run_btn:
    if uploaded_file is None:
        st.warning("Silakan unggah file citra Chest X-Ray (PNG/JPG) terlebih dahulu.")
    else:
        quote_chosen = random.choice(LUNG_QUOTES)
        with st.status("🫁 Menganalisis Citra Radiografi Paru...", expanded=True) as status:
            st.markdown(f'<div class="quote-card">💡 <b>Tahukah Kamu?</b><br>{quote_chosen}</div>', unsafe_allow_html=True)
            st.write("Tahap 1/3: Peningkatan kontras jaringan paru (CLAHE 512×512)...")

            tmp_dir = tempfile.gettempdir()
            in_path = os.path.join(tmp_dir, f"st_in_{uploaded_file.name}")
            out_path = os.path.join(tmp_dir, f"st_out_{uploaded_file.name}.png")

            with open(in_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            st.write("Tahap 2/3: Segmentasi area kandidat kavitas (U-Net ResNet34) & ekstraksi GLCM...")
            t0 = time.perf_counter()
            res = predictor.predict(in_path, model_choice=selected_model, save_vis_path=out_path)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

            st.write("Tahap 3/3: Menyusun visualisasi lokalisasi...")
            status.update(label="Analisis Selesai!", state="complete", expanded=False)

        if res["label"] == "CAVITY":
            st.markdown(
                f'<div class="diag-cavity">⚠️ TERDETEKSI KAVITAS PARU — Confidence Score: {res["confidence"]}%</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="diag-normal">✅ TIDAK TERDETEKSI KAVITAS (NON-CAVITY) — Confidence Score: {res["confidence"]}%</div>',
                unsafe_allow_html=True,
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model Aktif", res["model_name"].split("(")[0].strip())
        m2.metric("Rasio Area Lesi", f"{res['area_pct']}%")
        m3.metric("Puncak Prob. U-Net", f"{res['max_unet_prob']}%")
        m4.metric("Waktu Inferensi", f"{elapsed_ms} ms")

        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(in_path, caption=f"Input CXR Asli ({uploaded_file.name})", use_container_width=True)
        with img_col2:
            st.image(out_path, caption="Lokalisasi Kandidat Kavitas (U-Net ResNet34)", use_container_width=True)

        st.info(
            "**Catatan Klinis:** SiParu merupakan sistem pendukung keputusan (*Clinical Decision Support System*) untuk skrining awal dan wajib diverifikasi oleh dokter spesialis radiologi atau dokter paru."
        )
