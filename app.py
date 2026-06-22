import streamlit as st
import cv2
import numpy as np
import joblib
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from pillow_heif import register_heif_opener

register_heif_opener()

# =====================================================================
# MAPPING NAMA ILMIAH → NAMA INDONESIA (50 KELAS)
# =====================================================================
NAMA_INDONESIA = {
    "Aglaonema sp."             : "Sri Rejeki",
    "Allamanda cathartica"      : "Alamanda / Bunga Terompet Kuning",
    "Aloe barbadensis"          : "Lidah Buaya",
    "Anthurium"                 : "Anthurium / Kuping Gajah",
    "Azadiracta Indical"        : "Mimba / Intaran",
    "Begonia rex-cultorum"      : "Begonia Rex",
    "Begonia sericoneura"       : "Begonia Sericoneura",
    "Bougainvillea"             : "Bougenville / Kertas",
    "Caladium"                  : "Keladi / Talas Hias",
    "Calathea sp."              : "Kalatea / Tanaman Doa",
    "Cananga odorata"           : "Kenanga",
    "Catharanthus roseus"       : "Tapak Dara",
    "Chrysanthemum"             : "Krisan / Seruni",
    "Clitoria Ternea"           : "Bunga Telang",
    "Codiaeum variegatum"       : "Puring",
    "Coleus scutellarioides"    : "Iler / Miana",
    "Combretum indicum"         : "Rangoon Creeper / Quisqualis",
    "Cordyline fruticosa"       : "Hanjuang / Andong",
    "Dieffenbachia"             : "Dieffenbachia / Sri Rejeki Putih",
    "Dracaena reflexa"          : "Drasena / Song of India",
    "Dracaena surculosa"        : "Drasena Bintik / Gold Dust Dracaena",
    "Euphorbia milii"           : "Mahkota Duri",
    "Euphorbia"                 : "Euphorbia",
    "Excoecaria"                : "Sambang Darah",
    "Ficus elastica"            : "Karet Kebo / Pohon Karet Hias",
    "Genus ulmus"               : "Ulmus / Elm",
    "Geranium sp."              : "Geranium / Pelargonium",
    "Graptophyllum"             : "Graptofillum / Daun Ungu",
    "Hibiscus rosa sinensis"    : "Kembang Sepatu",
    "Hoya kerrii variegata"     : "Hoya / Tanaman Hati",
    "Hydrocotyle vulgaris"      : "Pegagan Air / Koin Payung",
    "Ixora acuminata"           : "Soka / Asoka",
    "Jatropha integerrima"      : "Jarak Merah / Batavia",
    "Kalanchoe pinnata"         : "Cocor Bebek",
    "Mediopicta Alba"           : "Drasena Alba",
    "Mentha"                    : "Mint / Daun Peppermint",
    "Mikania micrantha"         : "Sembung Rambat",
    "Murraya koenigii"          : "Daun Salam Koja / Curry Leaf",
    "Orchideae"                 : "Anggrek",
    "Piper betle L."            : "Sirih",
    "Plumeria alba"             : "Kamboja Putih",
    "Polyscias scutellaria"     : "Mangkokan",
    "Polyscias scutellaria..."  : "Mangkokan",
    "Pseuderanthemum"           : "Pseuderanthemum / Daun Ungu Variegata",
    "Rosa damascena"            : "Mawar Damask",
    "Schefflera arboricola"     : "Walisongo / Schefflera",
    "Syzygium myrtifolium"      : "Pucuk Merah",
    "Tagetes erecta"            : "Bunga Tahi Ayam / Kenikir",
    "Terminalia arjuna"         : "Arjuna / Pohon Ketapang Kencana",
    "Thuja orientalis"          : "Cemara Kipas / Pohon Cemara Cina",
}

def get_nama_indonesia(nama_ilmiah: str) -> str:
    """Cari nama Indonesia dari mapping, fallback ke pencarian partial."""
    # Cari exact match dulu
    if nama_ilmiah in NAMA_INDONESIA:
        return NAMA_INDONESIA[nama_ilmiah]
    # Cari partial match (untuk nama yang terpotong di folder)
    for key, val in NAMA_INDONESIA.items():
        if nama_ilmiah.lower().startswith(key.lower()[:10]):
            return val
    return "-"

st.set_page_config(
    page_title="Herbarium — Klasifikasi Tanaman Hias",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =====================================================================
# CUSTOM CSS
# =====================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,ital,wght@9..144,0,400;9..144,0,600;9..144,1,400;9..144,1,600&family=DM+Sans:wght@400;500;600&family=Space+Mono:wght@400;700&display=swap');

:root {
    --paper:      #F0EBE0;
    --paper-deep: #E4DECE;
    --ink:        #1E2118;
    --sage:       #3D5030;
    --sage-light: #5E7A4A;
    --terra:      #C05E3E;
    --terra-deep: #9A4730;
    --gold:       #B8943A;
    --line:       #C5BAA2;
    --white:      #FDFAF5;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--paper) !important;
}

/* ---- NAVBAR ---- */
.navbar {
    background: var(--ink);
    padding: 0 40px;
    height: 58px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: -1rem -1rem 0 -1rem;
    position: sticky;
    top: 0;
    z-index: 999;
}
.navbar-brand {
    display: flex;
    align-items: center;
    gap: 12px;
}
.navbar-logo {
    width: 32px;
    height: 32px;
    background: var(--sage-light);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    line-height: 1;
}
.navbar-name {
    font-family: 'Fraunces', serif;
    font-size: 18px;
    font-style: italic;
    color: var(--paper);
    letter-spacing: 0.01em;
}
.navbar-name span {
    color: var(--sage-light);
    font-style: normal;
    font-weight: 600;
}
.navbar-tag {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    color: var(--line);
    letter-spacing: 0.12em;
    text-transform: uppercase;
}

/* ---- HERO STRIP ---- */
.hero-strip {
    background: var(--sage);
    padding: 28px 40px 24px;
    margin: 0 -1rem 28px -1rem;
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 24px;
}
.hero-title {
    font-family: 'Fraunces', serif;
    font-size: 36px;
    font-weight: 600;
    color: var(--white);
    line-height: 1.1;
    margin: 0;
}
.hero-title em {
    font-style: italic;
    font-weight: 400;
    color: #A8C87A;
}
.hero-desc {
    font-family: 'DM Sans', sans-serif;
    font-size: 13.5px;
    color: rgba(253,250,245,0.72);
    max-width: 480px;
    line-height: 1.65;
    margin: 8px 0 0;
}
.hero-badge {
    background: rgba(253,250,245,0.1);
    border: 1px solid rgba(253,250,245,0.2);
    padding: 8px 14px;
    border-radius: 4px;
    text-align: right;
    flex-shrink: 0;
}
.hero-badge-top {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    color: #A8C87A;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
.hero-badge-model {
    font-family: 'Fraunces', serif;
    font-size: 22px;
    font-weight: 600;
    color: var(--white);
}
.hero-badge-sub {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    color: rgba(253,250,245,0.5);
    margin-top: 2px;
}

/* ---- PANEL ---- */
.panel {
    background: var(--white);
    border: 1px solid var(--line);
    border-radius: 6px;
    overflow: hidden;
    height: 100%;
}
.panel-header {
    background: var(--paper-deep);
    border-bottom: 1px solid var(--line);
    padding: 11px 18px;
    display: flex;
    align-items: center;
    gap: 10px;
}
.panel-header-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: var(--sage-light);
}
.panel-header-label {
    font-family: 'Space Mono', monospace;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--sage);
}
.panel-body {
    padding: 20px 18px;
}

/* ---- EMPTY STATE ---- */
.empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 60px 24px;
    text-align: center;
    min-height: 320px;
}
.empty-icon {
    font-size: 40px;
    margin-bottom: 14px;
    opacity: 0.5;
}
.empty-text {
    font-size: 13px;
    color: var(--ink);
    opacity: 0.45;
    line-height: 1.7;
    max-width: 260px;
}

/* ---- RESULT CARD ---- */
.result-card {
    background: var(--ink);
    border-radius: 6px;
    padding: 24px 22px 20px;
    position: relative;
    margin-bottom: 16px;
}
.result-stamp {
    position: absolute;
    top: 14px; right: 16px;
    font-family: 'Space Mono', monospace;
    font-size: 9px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: rgba(253,250,245,0.3);
}
.result-eyebrow {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #A8C87A;
    margin-bottom: 6px;
}
.result-name {
    font-family: 'Fraunces', serif;
    font-style: italic;
    font-size: 32px;
    font-weight: 400;
    color: #FDFAF5;
    line-height: 1.1;
    margin-bottom: 18px;
    word-break: break-word;
}
.conf-label {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    color: rgba(253,250,245,0.45);
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.conf-row {
    display: flex;
    align-items: center;
    gap: 12px;
}
.conf-track {
    flex: 1;
    height: 7px;
    background: rgba(253,250,245,0.12);
    border-radius: 4px;
    overflow: hidden;
}
.conf-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--sage-light), #A8C87A);
    border-radius: 4px;
    transition: width 0.6s ease;
}
.conf-value {
    font-family: 'Space Mono', monospace;
    font-size: 15px;
    font-weight: 700;
    color: #A8C87A;
    min-width: 52px;
    text-align: right;
}

/* ---- FEATURE GRID ---- */
.feat-title {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--sage);
    margin: 20px 0 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--line);
}
.feat-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1px;
    background: var(--line);
    border: 1px solid var(--line);
    border-radius: 4px;
    overflow: hidden;
}
.feat-cell {
    background: var(--white);
    padding: 9px 12px;
}
.feat-cell-name {
    font-family: 'Space Mono', monospace;
    font-size: 9px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink);
    opacity: 0.45;
    margin-bottom: 3px;
}
.feat-cell-val {
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    font-weight: 700;
    color: var(--sage);
}

/* ---- IMAGE FRAME ---- */
.img-frame {
    border: 1px solid var(--line);
    background: var(--paper-deep);
    padding: 8px;
    border-radius: 4px;
    box-shadow: 3px 3px 0 var(--line);
}

/* ---- FILE UPLOADER ---- */
[data-testid="stFileUploaderDropzone"] {
    background: var(--paper-deep) !important;
    border: 1.5px dashed var(--sage-light) !important;
    border-radius: 4px !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--terra) !important;
    background: var(--paper) !important;
}
section[data-testid="stFileUploader"] button {
    background: var(--sage) !important;
    color: var(--white) !important;
    border-radius: 4px !important;
    border: none !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
}

/* ---- MISC ---- */
#MainMenu, header, footer { visibility: hidden; }
.stSpinner > div { border-top-color: var(--sage-light) !important; }
div.block-container { padding: 0 1.2rem 2rem !important; max-width: 100% !important; }
[data-testid="column"] { padding: 0 10px !important; }

/* ---- INFO PANEL ---- */
.info-panel {
    margin-top: 16px;
    border: 1px solid var(--line);
    border-radius: 6px;
    overflow: hidden;
    background: var(--white);
}
.info-panel-header {
    background: var(--sage);
    padding: 10px 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.info-panel-title {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #A8C87A;
}
.info-panel-subtitle {
    font-family: 'Fraunces', serif;
    font-style: italic;
    font-size: 13px;
    color: rgba(253,250,245,0.6);
}
.info-nama-indonesia {
    padding: 14px 18px 10px;
    border-bottom: 1px solid var(--line);
    display: flex;
    align-items: baseline;
    gap: 10px;
    flex-wrap: wrap;
}
.info-nama-label {
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--ink);
    opacity: 0.45;
    flex-shrink: 0;
}
.info-nama-value {
    font-family: 'Fraunces', serif;
    font-size: 22px;
    font-weight: 600;
    color: var(--sage);
}
.info-tags {
    display: flex;
    gap: 8px;
    padding: 10px 18px;
    border-bottom: 1px solid var(--line);
    flex-wrap: wrap;
}
.info-tag {
    background: var(--paper-deep);
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 4px 12px;
    font-family: 'Space Mono', monospace;
    font-size: 10px;
    color: var(--ink);
    opacity: 0.75;
}
.info-tag strong {
    color: var(--sage);
    opacity: 1;
}
.info-desc {
    padding: 14px 18px;
    font-size: 13.5px;
    color: var(--ink);
    line-height: 1.7;
    border-bottom: 1px solid var(--line);
}
.info-rows {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1px;
    background: var(--line);
}
.info-row-cell {
    background: var(--white);
    padding: 11px 16px;
}
.info-row-label {
    font-family: 'Space Mono', monospace;
    font-size: 9.5px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--terra);
    margin-bottom: 4px;
}
.info-row-value {
    font-size: 13px;
    color: var(--ink);
    line-height: 1.5;
}
</style>
""", unsafe_allow_html=True)

# =====================================================================
# LOAD MODEL
# =====================================================================
@st.cache_resource
def load_model():
    model = joblib.load("model_knn_tanaman_hias_v2.pkl")
    le = joblib.load("label_encoder_tanaman_hias_v2.pkl")
    return model, le

best_model, label_encoder = load_model()

feature_names = [
    'R_mean','R_std','R_skew','G_mean','G_std','G_skew','B_mean','B_std','B_skew',
    'contrast','correlation','energy','homogeneity','asm',
    'area','perimeter','aspect_ratio','circularity'
]

# =====================================================================
# FUNGSI EKSTRAKSI FITUR
# =====================================================================
def extract_features_v2(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if np.mean(thresh) > 127:
        thresh = cv2.bitwise_not(thresh)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = perimeter = circularity = 0.0
    aspect_ratio = 1.0
    if contours:
        c = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(c))
        perimeter = float(cv2.arcLength(c, True))
        _, _, w, h = cv2.boundingRect(c)
        if h > 0: aspect_ratio = float(w) / h
        if perimeter > 0: circularity = float((4 * np.pi * area) / (perimeter ** 2))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    color_features = []
    for i in range(3):
        ch = img_rgb[:, :, i]
        m, s = float(np.mean(ch)), float(np.std(ch))
        sk = float(np.mean((ch - m) ** 3) / (s ** 3)) if s > 0 else 0.0
        color_features += [m, s, sk]
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    glcm_features = [
        float(graycoprops(glcm, 'contrast')[0, 0]),
        float(graycoprops(glcm, 'correlation')[0, 0]),
        float(graycoprops(glcm, 'energy')[0, 0]),
        float(graycoprops(glcm, 'homogeneity')[0, 0]),
        float(graycoprops(glcm, 'ASM')[0, 0]),
    ]
    return color_features + glcm_features + [area, perimeter, aspect_ratio, circularity]

def load_image(uploaded_file):
    pil_img = Image.open(uploaded_file).convert("RGB")
    img_rgb = np.array(pil_img)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    return img_bgr, pil_img

# =====================================================================
# NAVBAR
# =====================================================================
st.markdown("""
<div class="navbar">
    <div class="navbar-brand">
        <div class="navbar-logo">🌿</div>
        <div>
            <div class="navbar-name"><span>Herbarium</span> Digital</div>
        </div>
    </div>
    <div class="navbar-tag">Klasifikasi Tanaman Hias · KNN · RGB + GLCM + Shape</div>
</div>
""", unsafe_allow_html=True)

# =====================================================================
# HERO STRIP
# =====================================================================
st.markdown("""
<div class="hero-strip">
    <div>
        <h1 class="hero-title">Identifikasi <em>Jenis Tanaman</em><br>dari Foto Daun</h1>
        <p class="hero-desc">
            Unggah satu foto daun — sistem akan mengekstraksi 18 fitur warna, tekstur,
            dan bentuk, lalu mengidentifikasi jenis tanaman hias secara otomatis.
        </p>
    </div>
    <div class="hero-badge">
        <div class="hero-badge-top">Model</div>
        <div class="hero-badge-model">K-NN</div>
        <div class="hero-badge-sub">18 Fitur · RGB · GLCM · Shape</div>
    </div>
</div>
""", unsafe_allow_html=True)

# =====================================================================
# LAYOUT 2 KOLOM
# =====================================================================
col_left, col_right = st.columns([1, 1], gap="medium")

with col_left:
    st.markdown("""
    <div class="panel">
        <div class="panel-header">
            <div class="panel-header-dot"></div>
            <div class="panel-header-label">Unggah Spesimen Daun</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Pilih gambar daun",
        type=["jpg", "jpeg", "png", "heic"],
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        img_bgr, img_display = load_image(uploaded_file)
        st.markdown('<div class="img-frame">', unsafe_allow_html=True)
        st.image(img_display, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # info file
        size_kb = len(uploaded_file.getvalue()) / 1024
        w, h = img_display.size
        st.markdown(f"""
        <div style="margin-top:10px; padding:10px 14px; background:var(--paper-deep);
                    border:1px solid var(--line); border-radius:4px; font-family:'Space Mono',monospace;
                    font-size:11px; color:var(--ink); opacity:0.7; display:flex; gap:24px;">
            <span>📄 {uploaded_file.name}</span>
            <span>{size_kb:.1f} KB</span>
            <span>{w} × {h} px</span>
        </div>
        """, unsafe_allow_html=True)

with col_right:
    st.markdown("""
    <div class="panel">
        <div class="panel-header">
            <div class="panel-header-dot" style="background:var(--terra);"></div>
            <div class="panel-header-label">Hasil Identifikasi</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if uploaded_file is None:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">🔍</div>
            <p class="empty-text">
                Hasil identifikasi akan muncul di sini setelah kamu mengunggah foto daun di sebelah kiri.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        with st.spinner("Mengekstraksi fitur dan mengidentifikasi…"):
            features = extract_features_v2(img_bgr)

        if features is None:
            st.error("Gambar tidak dapat diproses. Coba foto lain dengan pencahayaan lebih jelas.")
        else:
            features_array = np.array(features).reshape(1, -1)
            pred_encoded = best_model.predict(features_array)
            pred_label = label_encoder.inverse_transform(pred_encoded)[0]

            confidence = None
            if hasattr(best_model, "predict_proba"):
                proba = best_model.predict_proba(features_array)[0]
                confidence = float(np.max(proba)) * 100

            # Result card — pakai st.metric + markdown terpisah untuk hindari HTML raw issue
            st.markdown(f"""
            <div class="result-card">
                <div class="result-stamp">SPECIMEN IDENTIFIED</div>
                <div class="result-eyebrow">Jenis tanaman teridentifikasi</div>
                <div class="result-name">{pred_label}</div>
                <div class="conf-label">Tingkat keyakinan model</div>
                <div class="conf-row">
                    <div class="conf-track">
                        <div class="conf-fill" style="width:{confidence:.1f}%;"></div>
                    </div>
                    <div class="conf-value">{confidence:.1f}%</div>
                </div>
            </div>
            """ if confidence else f"""
            <div class="result-card">
                <div class="result-stamp">SPECIMEN IDENTIFIED</div>
                <div class="result-eyebrow">Jenis tanaman teridentifikasi</div>
                <div class="result-name">{pred_label}</div>
            </div>
            """, unsafe_allow_html=True)

            # Feature grid
            st.markdown('<div class="feat-title">Rincian 18 Fitur yang Diekstraksi</div>', unsafe_allow_html=True)

            cells_html = ""
            for fname, fval in zip(feature_names, features):
                cells_html += f"""
                <div class="feat-cell">
                    <div class="feat-cell-name">{fname}</div>
                    <div class="feat-cell-val">{fval:.3f}</div>
                </div>"""
            st.markdown(f'<div class="feat-grid">{cells_html}</div>', unsafe_allow_html=True)

            # ---- NAMA INDONESIA ----
            nama_indo = get_nama_indonesia(pred_label)
            st.markdown(f"""
            <div class="info-panel">
                <div class="info-panel-header">
                    <div class="info-panel-title">🌺 Nama Lokal</div>
                    <div class="info-panel-subtitle">{pred_label}</div>
                </div>
                <div class="info-nama-indonesia">
                    <span class="info-nama-label">Nama Indonesia</span>
                    <span class="info-nama-value">{nama_indo}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)