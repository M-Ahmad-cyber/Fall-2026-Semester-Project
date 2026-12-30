"""FR-7: streamlit run app.py"""
import streamlit as st
from model import load_model, open_image, predict

st.set_page_config(
    page_title="Microclimate Detector",
    page_icon="🌤️",
    layout="wide",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: "DM Sans", "Segoe UI", sans-serif;
    }
    .stApp {
        background:
            radial-gradient(circle at 90% 5%, rgba(93, 190, 255, .22), transparent 28%),
            radial-gradient(circle at 8% 88%, rgba(255, 190, 92, .18), transparent 24%),
            linear-gradient(135deg, #eef8ff 0%, #f9fbff 48%, #fff8e8 100%);
    }
    .block-container {
        max-width: 1180px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }
    .hero {
        position: relative;
        overflow: hidden;
        padding: 2.3rem 2.5rem;
        border-radius: 28px;
        color: white;
        background: linear-gradient(125deg, #123c69 0%, #1979b5 58%, #46b9df 100%);
        box-shadow: 0 24px 55px rgba(20, 86, 126, .20);
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 320px;
        height: 320px;
        right: -90px;
        top: -170px;
        border-radius: 50%;
        background: rgba(255, 255, 255, .10);
    }
    .hero-badge {
        display: inline-block;
        padding: .38rem .72rem;
        margin-bottom: .9rem;
        border: 1px solid rgba(255,255,255,.28);
        border-radius: 999px;
        background: rgba(255,255,255,.13);
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .08em;
        text-transform: uppercase;
    }
    .hero h1 {
        margin: 0;
        color: white;
        font-size: clamp(2.2rem, 5vw, 4.2rem);
        line-height: 1.02;
        letter-spacing: -.045em;
    }
    .hero p {
        max-width: 720px;
        margin: .9rem 0 0;
        color: rgba(255,255,255,.88);
        font-size: 1.07rem;
        line-height: 1.65;
    }
    .section-title {
        margin: 2.2rem 0 .2rem;
        color: #16324a;
        font-size: 1.28rem;
        font-weight: 700;
    }
    .section-copy {
        margin: 0 0 1rem;
        color: #667985;
    }
    [data-testid="stFileUploader"] {
        padding: 1.15rem;
        border: 1px dashed #8cc4dd;
        border-radius: 22px;
        background: rgba(255,255,255,.72);
        box-shadow: 0 12px 35px rgba(28, 87, 119, .07);
    }
    [data-testid="stFileUploader"] section {
        background: transparent;
    }
    [data-testid="stFileUploaderDropzone"] {
        border: 0;
        background: transparent;
    }
    .photo-frame {
        overflow: hidden;
        border-radius: 24px;
        background: white;
        box-shadow: 0 18px 45px rgba(30, 77, 102, .15);
    }
    .photo-frame img {
        width: 100%;
        max-height: 480px;
        object-fit: cover;
        border-radius: 24px;
    }
    .result-title {
        margin: .25rem 0 .15rem;
        color: #16324a;
        font-size: 1.65rem;
        font-weight: 700;
    }
    .result-subtitle {
        margin: 0 0 1.2rem;
        color: #6a7982;
    }
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 1rem;
    }
    .metric-card {
        min-height: 128px;
        padding: 1.15rem 1.25rem;
        border: 1px solid rgba(116, 156, 177, .18);
        border-radius: 20px;
        background: rgba(255,255,255,.88);
        box-shadow: 0 12px 32px rgba(29, 75, 99, .08);
    }
    .metric-icon {
        font-size: 1.35rem;
    }
    .metric-label {
        margin-top: .45rem;
        color: #6b7d88;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .07em;
        text-transform: uppercase;
    }
    .metric-value {
        margin-top: .22rem;
        color: #123c69;
        font-size: 1.75rem;
        font-weight: 700;
        line-height: 1.15;
    }
    .notice {
        margin-top: 1.25rem;
        padding: .9rem 1rem;
        border-radius: 14px;
        color: #73561d;
        background: #fff5d6;
        border: 1px solid #f1d993;
        font-size: .88rem;
    }
    .tip-row {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: .85rem;
        margin-top: 1rem;
    }
    .tip {
        padding: 1rem;
        border-radius: 16px;
        color: #536a77;
        background: rgba(255,255,255,.65);
        border: 1px solid rgba(116,156,177,.14);
        font-size: .88rem;
    }
    .tip strong {
        display: block;
        margin-bottom: .25rem;
        color: #183e59;
    }
    @media (max-width: 760px) {
        .hero { padding: 1.7rem; border-radius: 22px; }
        .hero h1 { font-size: 2.25rem; }
        .metric-grid { grid-template-columns: 1fr; }
        .tip-row { grid-template-columns: 1fr; }
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="hero-badge">AI weather insight</div>
  <h1>Microclimate<br>Detector</h1>
  <p>Upload an outdoor sky photo and estimate temperature, humidity,
     wind speed range, and sunlight level in seconds.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource          # PER-2: load the model once
def get_model():
    return load_model()


try:
    model = get_model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

st.markdown('<div class="section-title">Choose your photo</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-copy">For the best estimate, use a clear outdoor photo with a visible sky.</div>',
    unsafe_allow_html=True,
)
file = st.file_uploader(
    "Upload an outdoor photo",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

st.markdown("""
<div class="tip-row">
  <div class="tip"><strong>☀️ Include the sky</strong>Visible clouds or open sky help the model understand conditions.</div>
  <div class="tip"><strong>📷 Use a clear photo</strong>Sharp, well-lit images produce more reliable estimates.</div>
  <div class="tip"><strong>🌤️ Outdoor only</strong>Indoor or heavily cropped images may reduce accuracy.</div>
</div>
""", unsafe_allow_html=True)

if file:
    try:
        with st.spinner("Analyzing the sky and estimating conditions..."):
            preview = open_image(file)
            file.seek(0)
            r = predict(file, model)
    except ValueError as e:
        st.error(str(e))
    except Exception:       # REL-1: never stop the app
        st.error("The photo could not be processed. Please try another one.")
    else:
        st.markdown('<div class="section-title">Your microclimate estimate</div>', unsafe_allow_html=True)
        left, right = st.columns([1.05, 1], gap="large")
        with left:
            st.markdown('<div class="photo-frame">', unsafe_allow_html=True)
            st.image(preview, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with right:
            st.markdown(
                '<div class="result-title">Conditions detected</div>'
                '<div class="result-subtitle">AI estimates from the uploaded photo</div>',
                unsafe_allow_html=True,
            )
            st.markdown(f"""
            <div class="metric-grid">
              <div class="metric-card"><div class="metric-icon">🌡️</div><div class="metric-label">Temperature</div><div class="metric-value">{r['temp']:.1f} °C</div></div>
              <div class="metric-card"><div class="metric-icon">💧</div><div class="metric-label">Humidity</div><div class="metric-value">{r['hum']:.0f} %</div></div>
              <div class="metric-card"><div class="metric-icon">💨</div><div class="metric-label">Wind speed</div><div class="metric-value">{r['wind_low']:.0f}–{r['wind_high']:.0f} km/h</div></div>
              <div class="metric-card"><div class="metric-icon">☀️</div><div class="metric-label">Sunlight level</div><div class="metric-value">{r["sun"]}</div></div>
            </div>
            <div class="notice">⚠️ These values are estimates, not measurements. Do not use them for safety-critical decisions.</div>
            """, unsafe_allow_html=True)
