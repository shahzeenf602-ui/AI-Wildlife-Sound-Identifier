
import streamlit as st
import torch
import librosa
import json
import io
import numpy as np
import pandas as pd

from transformers import ASTFeatureExtractor, ASTForAudioClassification
from huggingface_hub import hf_hub_download

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Wildlife AI | Sound Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_ID = st.secrets["HF_MODEL_ID"]

# =====================================================
# PREMIUM CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Outfit:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #07110e;
    --panel: rgba(18, 39, 31, 0.78);
    --green: #69e69a;
    --mint: #b6ffd0;
    --muted: #91a99a;
    --border: rgba(105,230,154,0.17);
}

.stApp {
    background:
        radial-gradient(ellipse at 15% 10%, rgba(25,100,65,0.22), transparent 35%),
        radial-gradient(ellipse at 85% 35%, rgba(22,85,65,0.18), transparent 38%),
        linear-gradient(145deg,#06100d,#0a1913 50%,#07120f);
    color: #eef8f0;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Hide default footer */
footer {
    visibility: hidden;
}

/* Hero */
.hero {
    position: relative;
    overflow: hidden;
    padding: 65px 45px;
    border-radius: 28px;
    border: 1px solid rgba(105,230,154,.22);
    background:
        linear-gradient(110deg,rgba(5,22,15,.96),rgba(13,54,36,.82)),
        radial-gradient(circle at 80% 40%,#24784b,transparent 45%);
    box-shadow: 0 20px 70px rgba(0,0,0,.25);
    margin-bottom: 30px;
}

.hero:after {
    content: "";
    position: absolute;
    width: 320px;
    height: 320px;
    right: -90px;
    top: -100px;
    border-radius: 50%;
    background: rgba(91,240,150,.12);
    filter: blur(70px);
    animation: glow 5s ease-in-out infinite alternate;
}

@keyframes glow {
    from { transform: scale(.8); opacity:.4; }
    to { transform: scale(1.3); opacity:1; }
}

.eyebrow {
    color: #80edaa;
    letter-spacing: 3px;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
}

.hero h1 {
    font-family: 'Outfit', sans-serif;
    font-size: clamp(38px,5vw,65px);
    line-height: 1.08;
    font-weight: 800;
    color: #f1fff4;
    margin: 18px 0;
    letter-spacing: -2px;
}

.gradient-text {
    background: linear-gradient(90deg,#75f0a3,#c4ffda);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: #b3cdbb;
    font-size: 17px;
    line-height: 1.8;
    max-width: 650px;
}

.hero-tag {
    display: inline-block;
    padding: 9px 15px;
    border: 1px solid rgba(120,240,160,.25);
    border-radius: 30px;
    background: rgba(70,180,110,.10);
    color: #b7f9cd;
    font-size: 12px;
    margin-top: 12px;
}

/* Section headings */
.section-title {
    font-family: 'Outfit',sans-serif;
    font-size: 27px;
    font-weight: 700;
    color: #eaffef;
    margin: 12px 0 6px;
}

.section-sub {
    color: #92ad9b;
    font-size: 14px;
    margin-bottom: 20px;
}

/* Glass cards */
.glass {
    background: linear-gradient(145deg,rgba(26,57,43,.72),rgba(12,32,24,.82));
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 24px;
    box-shadow: 0 12px 35px rgba(0,0,0,.14);
    backdrop-filter: blur(15px);
    transition: .25s ease;
    margin-bottom: 15px;
}

.glass:hover {
    border-color: rgba(105,230,154,.4);
    transform: translateY(-2px);
}

.metric-number {
    font-family: 'Outfit',sans-serif;
    font-size: 29px;
    font-weight: 800;
    color: #9df7b8;
}

.metric-label {
    color: #a4bdac;
    font-size: 13px;
    margin-top: 4px;
}

/* Upload */
.upload-heading {
    color: #eaffef;
    font-family: 'Outfit',sans-serif;
    font-size: 22px;
    font-weight: 700;
}

div[data-testid="stFileUploader"] {
    background: rgba(17,43,31,.55);
    border: 1px dashed rgba(115,235,155,.45);
    border-radius: 18px;
    padding: 16px;
}

div[data-testid="stFileUploader"] section {
    background: transparent;
}

/* Buttons */
div.stButton > button {
    width: 100%;
    border: 1px solid #80efaa;
    background: linear-gradient(110deg,#54c981,#9af5b6);
    color: #07180e;
    border-radius: 13px;
    min-height: 52px;
    font-weight: 800;
    font-size: 16px;
    transition: .25s;
    box-shadow: 0 7px 24px rgba(77,207,123,.18);
}

div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 30px rgba(77,207,123,.32);
    border-color: #c2ffd4;
    color: #041109;
}

/* Result */
.result-card {
    background: linear-gradient(130deg,rgba(29,91,56,.75),rgba(12,42,29,.92));
    border: 1px solid rgba(111,242,159,.5);
    padding: 30px;
    border-radius: 23px;
    margin: 20px 0;
    box-shadow: 0 15px 45px rgba(37,180,95,.10);
}

.result-label {
    font-size: 12px;
    color: #a4edba;
    letter-spacing: 2px;
    font-weight: 700;
}

.result-name {
    font-family: 'Outfit',sans-serif;
    font-size: clamp(30px,4vw,46px);
    font-weight: 800;
    color: #f1fff4;
    margin: 10px 0;
}

.result-score {
    font-size: 15px;
    color: #bce8c8;
}

/* Prediction rows */
.prediction-row {
    display: flex;
    justify-content: space-between;
    color: #e4f8e9;
    font-size: 14px;
    margin: 15px 0 6px;
}

/* Divider */
hr {
    border-color: rgba(120,220,150,.15);
}

/* Footer */
.footer {
    text-align: center;
    padding: 35px 15px 15px;
    color: #89a494;
    border-top: 1px solid rgba(105,230,154,.12);
    margin-top: 45px;
}

.footer-title {
    font-family: 'Outfit',sans-serif;
    font-size: 22px;
    color: #b9f9cc;
    font-weight: 700;
}

[data-testid="stMetric"] {
    background: rgba(17,43,31,.65);
    border: 1px solid rgba(105,230,154,.16);
    padding: 18px;
    border-radius: 16px;
}

[data-testid="stMetricLabel"] {
    color: #a4bdac;
}

[data-testid="stMetricValue"] {
    color: #a4f5bd;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# MODEL LOADING
# =====================================================

@st.cache_resource
def load_model():

    processor = ASTFeatureExtractor.from_pretrained(MODEL_ID)

    model = ASTForAudioClassification.from_pretrained(MODEL_ID)

    model.eval()
    model.to("cpu")

    labels_path = hf_hub_download(
        repo_id=MODEL_ID,
        filename="labels.json"
    )

    with open(labels_path, "r") as f:
        labels = json.load(f)

    if len(labels) != model.config.num_labels:
        raise ValueError("Label count does not match model output.")

    return processor, model, labels


# =====================================================
# HERO SECTION
# =====================================================

st.markdown("""
<div class="hero">

    <div class="eyebrow">✦ Artificial Intelligence · Audio Intelligence</div>

    <h1>
        Discover the <span class="gradient-text">Language</span><br>
        of the Wild.
    </h1>

    <p>
        Every sound tells a story. From birds singing in the forest
        to the sounds of nature around us, explore the world through
        artificial intelligence.
    </p>

    <div class="hero-tag">✦ Powered by Audio Spectrogram Transformer</div>
    <div class="hero-tag">🌿 ESC-50 Environmental Audio Dataset</div>

</div>
""", unsafe_allow_html=True)


# =====================================================
# MODEL INITIALIZATION
# =====================================================

try:

    with st.spinner("✦ Awakening the sound intelligence..."):

        processor, model, labels = load_model()

    st.success("✦ AI Sound Intelligence is online.")

except Exception as e:

    st.error("Unable to initialize the AI model.")
    st.exception(e)
    st.stop()


# =====================================================
# METRIC CARDS
# =====================================================

st.markdown('<div class="section-title">Your AI Sound Laboratory</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="section-sub">Explore the technology behind every prediction.</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

metrics = [
    ("50", "Sound Categories", "🌿"),
    ("92.0%", "Test Accuracy", "🎯"),
    ("0.916", "Macro F1-Score", "📊"),
    ("AST", "Deep Learning Model", "🧠")
]

for col, (number, label, emoji) in zip([c1,c2,c3,c4], metrics):

    with col:

        st.markdown(
            f"""
            <div class="glass">
                <div style="font-size:23px">{emoji}</div>
                <div class="metric-number">{number}</div>
                <div class="metric-label">{label}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# =====================================================
# UPLOAD AREA
# =====================================================

st.markdown("---")

st.markdown(
    '<div class="section-title">🎧 Explore a Sound</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-sub">Upload an audio recording and let AI uncover its sound category.</div>',
    unsafe_allow_html=True
)

left, right = st.columns([1.25, .75], gap="large")

with left:

    st.markdown('<div class="upload-heading">Your Audio Recording</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Drop your audio here or browse files",
        type=["wav","mp3","flac","ogg"],
        help="Supported formats: WAV, MP3, FLAC, OGG"
    )

    if uploaded_file is not None:

        st.audio(uploaded_file)

        st.markdown(
            f"""
            <div class="glass">
                <div class="metric-label">SELECTED AUDIO</div>
                <b style="color:#c9f6d5">{uploaded_file.name}</b>
                <br><br>
                <span class="metric-label">
                File size: {uploaded_file.size / 1024:.1f} KB
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )

    analyze = st.button(
        "✦  ANALYZE SOUND",
        disabled=uploaded_file is None,
        use_container_width=True
    )


with right:

    st.markdown("""
    <div class="glass">
        <div style="font-size:27px">🌌</div>
        <h3 style="color:#c9f6d5">How it works</h3>
        <p style="color:#9bb7a4">01 · Upload your recording</p>
        <p style="color:#9bb7a4">02 · AST analyzes audio patterns</p>
        <p style="color:#9bb7a4">03 · AI identifies sound categories</p>
        <hr>
        <p style="color:#9bb7a4;font-size:13px">
        Your recording is processed for sound classification.
        </p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# PREDICTION ENGINE
# =====================================================

if analyze and uploaded_file is not None:

    try:

        with st.spinner("✦ Listening to the world... analyzing audio patterns"):

            audio, sr = librosa.load(
                io.BytesIO(uploaded_file.getvalue()),
                sr=16000,
                mono=True
            )

            if len(audio) == 0:
                st.error("The uploaded audio file is empty.")
                st.stop()

            inputs = processor(
                audio,
                sampling_rate=16000,
                return_tensors="pt"
            )

            with torch.no_grad():

                outputs = model(**inputs)

                probabilities = torch.softmax(
                    outputs.logits,
                    dim=-1
                )[0]

            top_values, top_indices = torch.topk(
                probabilities,
                k=5
            )

            predicted_index = top_indices[0].item()

            predicted_label = labels[predicted_index]

            confidence = top_values[0].item() * 100

        # ---------------- RESULT ----------------

        st.markdown("---")

        st.markdown(
            '<div class="section-title">✦ Your Sound Discovery</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">AI IDENTIFIED SOUND</div>
                <div class="result-name">
                    🌿 {predicted_label.replace("_"," ").title()}
                </div>
                <div class="result-score">
                    Model score: {confidence:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        r1, r2, r3 = st.columns(3)

        with r1:
            st.metric("Top Category", predicted_label.replace("_"," ").title())

        with r2:
            st.metric("Model Score", f"{confidence:.2f}%")

        with r3:
            st.metric("Audio Duration", f"{len(audio)/16000:.2f} sec")

        # ---------------- TOP 5 ----------------

        st.markdown("---")

        st.markdown(
            '<div class="section-title">📊 Prediction Breakdown</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-sub">The five categories with the highest model scores.</div>',
            unsafe_allow_html=True
        )

        prediction_data = []

        for score, index in zip(
            top_values.tolist(),
            top_indices.tolist()
        ):

            prediction_data.append({
                "Sound Category": labels[index].replace("_"," ").title(),
                "Model Score (%)": round(score * 100, 2)
            })

        df = pd.DataFrame(prediction_data)

        for _, row in df.iterrows():

            st.markdown(
                f"""
                <div class="prediction-row">
                    <span>{row['Sound Category']}</span>
                    <b>{row['Model Score (%)']:.2f}%</b>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.progress(float(row["Model Score (%)"]) / 100)

        # ---------------- WAVEFORM ----------------

        st.markdown("---")

        st.markdown(
            '<div class="section-title">〰️ Audio Waveform</div>',
            unsafe_allow_html=True
        )

        waveform = audio[::max(1, len(audio)//1000)]

        st.line_chart(waveform)

        st.caption(
            "Note: Model scores are not calibrated probabilities "
            "and do not guarantee that a prediction is correct."
        )

        st.success("✦ Sound analysis completed successfully!")

    except Exception as e:

        st.error("Audio analysis failed.")
        st.exception(e)


# =====================================================
# FOOTER
# =====================================================

st.markdown("""
<div class="footer">

    <div class="footer-title">🌿 Wildlife Sound Intelligence</div>

    <p>
        Listening to nature through Artificial Intelligence.
    </p>

    <p style="font-size:12px;color:#718e7c">
        Deep Learning · Audio Classification · AST · ESC-50
    </p>

    <p style="font-size:12px;color:#718e7c">
        Built with Python, PyTorch, Hugging Face & Streamlit
    </p>

</div>
""", unsafe_allow_html=True)
