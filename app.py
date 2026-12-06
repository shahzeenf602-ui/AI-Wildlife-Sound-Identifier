
import streamlit as st
import torch
import librosa
import json
import io
import numpy as np
import pandas as pd

from transformers import ASTFeatureExtractor, ASTForAudioClassification
from huggingface_hub import hf_hub_download

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Wildlife Sound AI",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_ID = st.secrets["HF_MODEL_ID"]

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: #0b1513;
    color: #edf5ef;
}
[data-testid="stHeader"] {
    background: transparent;
}
.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}
.hero {
    background: linear-gradient(120deg, #173b2e, #10251f);
    border: 1px solid #315c46;
    padding: 38px;
    border-radius: 22px;
    margin-bottom: 25px;
}
.hero h1 {
    color: #e5f5e9;
    font-size: 42px;
    margin-bottom: 8px;
}
.hero p {
    color: #b9d4c1;
    font-size: 17px;
}
.panel {
    background: #14231e;
    border: 1px solid #294438;
    border-radius: 17px;
    padding: 23px;
    margin-bottom: 18px;
}
.result {
    background: linear-gradient(120deg, #173d2d, #1b3027);
    border: 1px solid #4c9569;
    border-radius: 18px;
    padding: 25px;
    margin-top: 18px;
}
.result h2 {
    color: #d9f9df;
    font-size: 30px;
}
.small-muted {
    color: #a9c2b2;
    font-size: 14px;
}
div.stButton > button {
    background: #65b77b;
    color: #07140d;
    border: none;
    border-radius: 10px;
    min-height: 48px;
    width: 100%;
    font-weight: 700;
    font-size: 17px;
}
div.stButton > button:hover {
    background: #83d596;
    color: #07140d;
}
[data-testid="stMetric"] {
    background: #14231e;
    border: 1px solid #294438;
    padding: 16px;
    border-radius: 14px;
}
h2, h3 {
    color: #dcefe2;
}
</style>
""", unsafe_allow_html=True)

# ---------------- MODEL LOADING ----------------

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


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 🐾 Wildlife Sound AI")
    st.markdown("---")
    st.markdown("### About this project")
    st.write(
        "An AI-powered environmental sound "
        "classification system using a fine-tuned "
        "Audio Spectrogram Transformer (AST)."
    )

    st.markdown("---")
    st.markdown("### Project information")
    st.write("**Dataset:** ESC-50")
    st.write("**Sound classes:** 50")
    st.write("**Audio sampling:** 16 kHz input")
    st.write("**Model:** AST")
    st.markdown("---")
    st.caption("BS Artificial Intelligence / Machine Learning Project")


# ---------------- HERO SECTION ----------------

st.markdown("""
<div class="hero">
    <h1>🐾 AI Wildlife Sound Identifier</h1>
    <p>
        Discover the sounds around you.
        Upload an audio recording and let Artificial Intelligence
        identify its environmental sound category.
    </p>
    <p>Powered by Audio Spectrogram Transformer (AST)</p>
</div>
""", unsafe_allow_html=True)

# ---------------- MODEL STATUS ----------------

try:
    with st.spinner("Loading AI model..."):
        processor, model, labels = load_model()

    st.success("AI model is ready. Upload an audio recording to begin.")

except Exception as e:
    st.error("Unable to load the AI model.")
    st.exception(e)
    st.stop()


# ---------------- PROJECT METRICS ----------------

m1, m2, m3 = st.columns(3)

with m1:
    st.metric("Sound Categories", "50")

with m2:
    st.metric("Test Accuracy", "92.0%")

with m3:
    st.metric("Macro F1-Score", "0.916")


st.markdown("---")

# ---------------- UPLOAD SECTION ----------------

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.markdown("## 🎧 Upload Your Audio")
    st.write("Choose an audio recording for AI analysis.")

    uploaded_file = st.file_uploader(
        "Drag and drop your audio file here",
        type=["wav", "mp3", "flac", "ogg"],
        help="Supported formats: WAV, MP3, FLAC and OGG"
    )

    if uploaded_file:
        st.audio(uploaded_file)

        st.markdown(
            f"<div class='panel'>"
            f"<b>File:</b> {uploaded_file.name}<br>"
            f"<b>Size:</b> {uploaded_file.size / 1024:.1f} KB"
            f"</div>",
            unsafe_allow_html=True
        )

with right:
    st.markdown("## 🌿 How It Works")

    st.markdown("""
    <div class="panel">
        <h3>01 — Upload</h3>
        <p class="small-muted">Choose an environmental audio recording.</p>
        <h3>02 — Analyze</h3>
        <p class="small-muted">AST processes the audio features.</p>
        <h3>03 — Identify</h3>
        <p class="small-muted">The model predicts the most likely sound category.</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- PREDICTION ----------------

if uploaded_file is not None:

    if st.button("🔍 ANALYZE SOUND", use_container_width=True):

        try:
            with st.spinner("Analyzing audio with AST..."):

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
                        outputs.logits, dim=-1
                    )[0]

                top_values, top_indices = torch.topk(
                    probabilities, k=5
                )

                predicted_index = top_indices[0].item()
                predicted_label = labels[predicted_index]
                confidence = top_values[0].item() * 100

            st.markdown("---")
            st.markdown("## 🧠 AI Analysis Results")

            st.markdown(
                f"""
                <div class="result">
                    <p class="small-muted">MOST LIKELY SOUND CATEGORY</p>
                    <h2>🔊 {predicted_label.replace("_", " ").title()}</h2>
                    <p>Model score: <b>{confidence:.2f}%</b></p>
                </div>
                """,
                unsafe_allow_html=True
            )

            c1, c2, c3 = st.columns(3)

            with c1:
                st.metric("Top Prediction", predicted_label.replace("_", " ").title())

            with c2:
                st.metric("Model Score", f"{confidence:.2f}%")

            with c3:
                st.metric("Audio Duration", f"{len(audio)/16000:.2f} sec")

            st.markdown("### 📊 Top 5 Sound Predictions")

            chart_data = pd.DataFrame({
                "Sound Category": [
                    labels[i].replace("_", " ").title()
                    for i in top_indices.tolist()
                ],
                "Model Score (%)": [
                    float(v) * 100 for v in top_values.tolist()
                ]
            }).set_index("Sound Category")

            st.bar_chart(chart_data)

            for score, index in zip(
                top_values.tolist(),
                top_indices.tolist()
            ):
                st.write(
                    f"**{labels[index].replace('_', ' ').title()}**"
                    f" — {score * 100:.2f}%"
                )
                st.progress(float(score))

            st.caption(
                "Note: Model scores are not calibrated probabilities "
                "and do not guarantee that a prediction is correct."
            )

            # Audio waveform
            st.markdown("### 〰️ Audio Waveform")

            waveform = audio[::max(1, len(audio)//1000)]
            st.line_chart(waveform)

            st.success("Audio analysis completed!")

        except Exception as e:
            st.error("Something went wrong during audio analysis.")
            st.exception(e)


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:20px; color:#9db5a4;">
    <h3>🐾 AI Wildlife Sound Identifier</h3>
    <p>Deep Learning • Audio Classification • AST</p>
    <p>Built using Python, PyTorch, Hugging Face and Streamlit</p>
</div>
""", unsafe_allow_html=True)
