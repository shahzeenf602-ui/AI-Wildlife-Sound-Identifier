import io
import json
import os

import librosa
import numpy as np
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from transformers import ASTFeatureExtractor, ASTForAudioClassification


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EchoSense AI | Environmental Sound Intelligence",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="collapsed",
)

try:
    MODEL_ID = st.secrets["HF_MODEL_ID"]
except Exception:
    # Fallback to the previously used public Hugging Face model repository.
    MODEL_ID = os.getenv(
        "HF_MODEL_ID",
        "Shahzeenfatima-2006/esc50-wildlife-ast",
    )

SAMPLE_RATE = 16000
CHUNK_SECONDS = 5
CHUNK_SIZE = SAMPLE_RATE * CHUNK_SECONDS
MIN_FINAL_CHUNK_SECONDS = 1.0

HERO_IMAGE = (
    "https://images.unsplash.com/photo-1444464666168-49d633b86797"
    "?auto=format&fit=crop&w=1500&q=85"
)
ANIMAL_IMAGE = (
    "https://images.unsplash.com/photo-1551717743-49959800b1f6"
    "?auto=format&fit=crop&w=900&q=85"
)
NATURE_IMAGE = (
    "https://images.unsplash.com/photo-1448375240586-882707db888b"
    "?auto=format&fit=crop&w=900&q=85"
)
CITY_IMAGE = (
    "https://images.unsplash.com/photo-1449824913935-59a10b8d2000"
    "?auto=format&fit=crop&w=900&q=85"
)
AUDIO_IMAGE = (
    "https://images.unsplash.com/photo-1590602847861-f357a9332bbc"
    "?auto=format&fit=crop&w=1200&q=85"
)


# ============================================================
# 2. PREMIUM DARK-EMERALD UI
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=DM+Sans:wght@400;500;600;700&display=swap');

    .stApp {
        background:
            radial-gradient(circle at 10% 10%, rgba(27,95,61,.22), transparent 30%),
            linear-gradient(135deg, #07120e, #0b1c14, #07110d);
        color: #f1fff4;
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container {
        max-width: 1320px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3 { font-family: 'Outfit', sans-serif; color: #effff2; }
    p, label { color: #b7cbbd; }
    hr { border-color: rgba(132,230,162,.16); }

    .brand {
        font-family: 'Outfit', sans-serif;
        font-size: 25px;
        font-weight: 800;
        color: #8cf0a9;
    }
    .brand-sub {
        color: #8ca996;
        font-size: 10px;
        letter-spacing: 3px;
    }
    .hero-tag {
        color: #8af1a8;
        letter-spacing: 3px;
        font-size: 11px;
        font-weight: 700;
    }
    .hero-title {
        font-family: 'Outfit', sans-serif;
        font-size: clamp(42px, 5vw, 68px);
        font-weight: 800;
        line-height: 1.08;
        margin-top: 20px;
        color: #f2fff5;
    }
    .hero-title span { color: #73e99b; }
    .hero-text {
        font-size: 16px;
        line-height: 1.9;
        color: #a8c3b0;
        max-width: 580px;
    }
    .glass {
        background: linear-gradient(140deg, rgba(26,64,43,.72), rgba(10,27,19,.88));
        border: 1px solid rgba(119,231,155,.20);
        border-radius: 22px;
        padding: 23px;
        margin-bottom: 15px;
        box-shadow: 0 15px 45px rgba(0,0,0,.15);
    }
    .metric-value {
        font-family: 'Outfit', sans-serif;
        font-size: 34px;
        font-weight: 800;
        color: #80efa4;
    }
    .metric-label { color: #a8c4b0; font-size: 13px; }
    .section-heading {
        font-family: 'Outfit', sans-serif;
        font-size: 30px;
        font-weight: 700;
        color: #edfff1;
    }
    .section-subtitle { color: #8eaa98; margin-bottom: 25px; }
    div[data-testid="stFileUploader"] {
        background: rgba(15,45,29,.65);
        border: 1px dashed #6fe99b;
        border-radius: 18px;
        padding: 18px;
    }
    div.stButton > button {
        width: 100%;
        min-height: 52px;
        border-radius: 13px;
        border: none;
        background: linear-gradient(100deg, #48c77d, #9af4b5);
        color: #07150d;
        font-weight: 800;
        font-size: 15px;
    }
    div.stButton > button:hover {
        background: #b5ffca;
        color: #07150d;
    }
    .result-panel {
        background: linear-gradient(120deg, rgba(29,93,56,.88), rgba(12,38,25,.95));
        border: 1px solid #65df91;
        border-radius: 23px;
        padding: 28px;
        margin-top: 20px;
        margin-bottom: 18px;
    }
    .result-category {
        font-size: 12px;
        letter-spacing: 2px;
        color: #9bf3b5;
        text-transform: uppercase;
        font-weight: 700;
    }
    .result-name {
        font-family: 'Outfit', sans-serif;
        font-size: clamp(32px, 5vw, 46px);
        font-weight: 800;
        color: #ffffff;
        margin-top: 10px;
    }
    .result-score {
        color: #b4eac4;
        font-size: 17px;
        margin-top: 8px;
    }
    .footer {
        text-align: center;
        padding: 30px 15px;
        border: 1px solid rgba(117,225,151,.2);
        border-radius: 20px;
        background: rgba(13,39,25,.8);
    }
    [data-testid="stImage"] img { border-radius: 18px; }
    [data-testid="stProgressBar"] > div > div { background-color: #72e99a; }
    [data-testid="stMetric"] {
        background: rgba(19,52,34,.8);
        border: 1px solid rgba(116,225,150,.18);
        border-radius: 15px;
        padding: 15px;
    }
    [data-testid="stMetricValue"] { color: #86efaa; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. LOAD MODEL, PROCESSOR, AND VERIFIED LABELS
# ============================================================

@st.cache_resource(show_spinner=False)
def load_model(model_id: str):
    processor = ASTFeatureExtractor.from_pretrained(model_id)
    model = ASTForAudioClassification.from_pretrained(model_id)
    model.to("cpu")
    model.eval()

    labels_path = hf_hub_download(
        repo_id=model_id,
        filename="labels.json",
    )
    with open(labels_path, "r", encoding="utf-8") as file:
        saved_labels = json.load(file)

    if isinstance(saved_labels, dict):
        if "labels" in saved_labels:
            saved_labels = saved_labels["labels"]
        else:
            saved_labels = [
                saved_labels[str(i)]
                for i in range(len(saved_labels))
            ]

    saved_labels = [str(label) for label in saved_labels]

    config_labels = [
        model.config.id2label.get(
            i,
            model.config.id2label.get(str(i), f"class_{i}"),
        )
        for i in range(model.config.num_labels)
    ]

    if len(saved_labels) != model.config.num_labels:
        raise ValueError(
            f"labels.json contains {len(saved_labels)} labels, "
            f"but the model outputs {model.config.num_labels} classes."
        )

    # Avoid silently displaying a class name against the wrong output index.
    normalized_saved = [x.strip().lower() for x in saved_labels]
    normalized_config = [x.strip().lower() for x in config_labels]
    if normalized_saved != normalized_config:
        raise ValueError(
            "The order in labels.json does not match model.config.id2label. "
            "Please upload the matching labels.json and model checkpoint."
        )

    if model.config.num_labels != 50:
        raise ValueError(
            f"Expected an ESC-50 model with 50 outputs, "
            f"but found {model.config.num_labels}."
        )

    return processor, model, saved_labels


try:
    with st.spinner("Loading EchoSense AI model from Hugging Face..."):
        processor, model, labels = load_model(MODEL_ID)
except Exception as exc:
    st.error("EchoSense AI could not load its model.")
    st.info(
        "Check that the Hugging Face model repository is public, "
        "contains the model and processor files, and that the Streamlit "
        "secret HF_MODEL_ID points to the correct repository."
    )
    st.exception(exc)
    st.stop()


# ============================================================
# 4. AUDIO PREPROCESSING AND PREDICTION
# ============================================================

def load_uploaded_audio(uploaded_file):
    """Decode an uploaded audio file as mono 16 kHz float32 audio."""
    audio, _ = librosa.load(
        io.BytesIO(uploaded_file.getvalue()),
        sr=SAMPLE_RATE,
        mono=True,
    )
    audio = np.asarray(audio, dtype=np.float32)

    if audio.size == 0:
        raise ValueError("The uploaded audio file is empty or could not be decoded.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("The audio contains invalid numeric values.")

    return audio


def split_audio_into_chunks(audio: np.ndarray):
    """Split audio into 5-second chunks and pad a usable final fragment."""
    chunks = []

    for start in range(0, len(audio), CHUNK_SIZE):
        chunk = audio[start:start + CHUNK_SIZE]

        # Ignore only a very short trailing fragment (< 1 second).
        if len(chunk) < int(SAMPLE_RATE * MIN_FINAL_CHUNK_SECONDS):
            continue

        if len(chunk) < CHUNK_SIZE:
            chunk = np.pad(
                chunk,
                (0, CHUNK_SIZE - len(chunk)),
                mode="constant",
            )

        chunks.append(chunk.astype(np.float32))

    return chunks


def predict_audio(audio, audio_processor, audio_model):
    chunks = split_audio_into_chunks(audio)

    if not chunks:
        raise ValueError(
            "Audio is too short. Please upload at least one second of audio."
        )

    segment_probabilities = []

    for chunk in chunks:
        inputs = audio_processor(
            chunk,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        )

        with torch.inference_mode():
            outputs = audio_model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=-1)[0]

        segment_probabilities.append(probabilities.cpu())

    # Average per-segment model scores for one overall recording-level result.
    average_probabilities = torch.stack(segment_probabilities).mean(dim=0)

    return average_probabilities, segment_probabilities, chunks


# ============================================================
# 5. HEADER
# ============================================================

header_left, header_right = st.columns([2, 1])

with header_left:
    st.markdown(
        '<div class="brand">✦ EchoSense AI</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="brand-sub">ENVIRONMENTAL SOUND INTELLIGENCE</div>',
        unsafe_allow_html=True,
    )

with header_right:
    st.markdown(
        """
        <div style="text-align:right;padding-top:12px;color:#83efa5;font-size:13px">
            ● AI MODEL ONLINE
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")


# ============================================================
# 6. HERO SECTION
# ============================================================

hero_left, hero_right = st.columns([1.1, 1], gap="large")

with hero_left:
    st.markdown(
        '<div class="hero-tag">ARTIFICIAL INTELLIGENCE · AUDIO ANALYSIS</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="hero-title">
            Every Sound<br>
            Has a <span>Story.</span>
        </div>
        <div class="hero-text">
            Explore the world through sound. EchoSense AI uses deep learning
            to recognize environmental audio patterns and classify them into
            50 sound categories.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        """
        <span style="color:#8cf0a9">✦ AST Deep Learning</span>
        &nbsp;&nbsp;
        <span style="color:#8cf0a9">✦ ESC-50 Dataset</span>
        """,
        unsafe_allow_html=True,
    )

with hero_right:
    st.image(HERO_IMAGE, use_container_width=True)


# ============================================================
# 7. MODEL STATISTICS
# ============================================================

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    '<div class="section-heading">Inside the AI Engine</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="section-subtitle">The technology behind environmental sound recognition.</div>',
    unsafe_allow_html=True,
)

stat_columns = st.columns(4)
stats = [
    ("50", "Sound Categories"),
    ("2,000", "Audio Recordings"),
    ("92.0%", "Official Test Accuracy"),
    ("AST", "Deep Learning Model"),
]

for column, (value, label) in zip(stat_columns, stats):
    with column:
        st.markdown(
            f"""
            <div class="glass">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# 8. SOUND CATEGORY EXPLORER
# ============================================================

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    '<div class="section-heading">Explore Sound Categories</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="section-subtitle">ESC-50 includes animals, nature, human activities, household and mechanical sounds.</div>',
    unsafe_allow_html=True,
)

gallery = st.columns(3)
category_cards = [
    (
        ANIMAL_IMAGE,
        "Animals",
        "Birds, dogs, cats, frogs and other animal sounds.",
    ),
    (
        NATURE_IMAGE,
        "Nature",
        "Rain, wind, thunder, waves and natural environments.",
    ),
    (
        CITY_IMAGE,
        "Human & Urban",
        "Human non-speech, household and transportation sounds.",
    ),
]

for column, (image_url, title, description) in zip(gallery, category_cards):
    with column:
        st.image(image_url, use_container_width=True)
        st.markdown(f"### {title}")
        st.caption(description)


# ============================================================
# 9. AUDIO UPLOAD
# ============================================================

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    '<div class="section-heading">Try EchoSense AI</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="section-subtitle">Upload an environmental recording and let the AI analyze it.</div>',
    unsafe_allow_html=True,
)

upload_left, upload_right = st.columns([1.1, 0.9], gap="large")

with upload_left:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown("### 🎧 Upload Audio")

    uploaded_file = st.file_uploader(
        "Choose an audio recording",
        type=["wav", "mp3", "flac", "ogg"],
        help="Supported formats: WAV, MP3, FLAC and OGG.",
        key="audio_upload",
    )

    if uploaded_file is not None:
        st.audio(uploaded_file)
        st.caption(f"File: {uploaded_file.name}")
        st.caption(f"Size: {uploaded_file.size / 1024:.1f} KB")

    analyze = st.button(
        "✦ ANALYZE SOUND",
        disabled=uploaded_file is None,
        key="analyze_sound",
    )
    st.markdown("</div>", unsafe_allow_html=True)

with upload_right:
    st.image(AUDIO_IMAGE, use_container_width=True)
    st.markdown(
        """
        <div class="glass">
            <h3>How it works</h3>
            <p>01 — Upload your audio recording</p>
            <p>02 — Audio is converted to 16 kHz mono</p>
            <p>03 — AST analyzes audio features</p>
            <p>04 — Sound category scores are displayed</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 10. RUN ANALYSIS AND DISPLAY RESULTS
# ============================================================

if analyze and uploaded_file is not None:
    try:
        with st.spinner("Analyzing your audio with EchoSense AI..."):
            audio = load_uploaded_audio(uploaded_file)
            average_probabilities, segment_probabilities, chunks = predict_audio(
                audio,
                processor,
                model,
            )

        top_values, top_indices = torch.topk(
            average_probabilities,
            k=min(5, len(labels)),
        )

        best_index = int(top_indices[0].item())
        predicted_label = labels[best_index]
        confidence = float(top_values[0].item()) * 100.0
        num_segments = len(chunks)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="section-heading">Your Sound Analysis</div>',
            unsafe_allow_html=True,
        )

        display_label = predicted_label.replace("_", " ").title()

        st.markdown(
            f"""
            <div class="result-panel">
                <div class="result-category">Best match from 50 ESC-50 classes</div>
                <div class="result-name">{display_label}</div>
                <div class="result-score">Model score: {confidence:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        metric_one, metric_two, metric_three = st.columns(3)
        with metric_one:
            st.metric("Best Matching Class", display_label)
        with metric_two:
            st.metric("Model Score", f"{confidence:.2f}%")
        with metric_three:
            st.metric("Audio Segments", num_segments)

        # Top-five overall recording-level scores.
        st.markdown("### Top 5 Sound Predictions")
        for score, index in zip(top_values.tolist(), top_indices.tolist()):
            label = labels[index].replace("_", " ").title()
            st.write(f"**{label} — {score * 100:.2f}%**")
            st.progress(float(score))

        # Show the predicted class for each 5-second segment.
        st.markdown("### Segment-wise Analysis")
        segment_rows = []
        for segment_number, probabilities in enumerate(segment_probabilities, start=1):
            segment_index = int(torch.argmax(probabilities).item())
            segment_score = float(probabilities[segment_index].item()) * 100.0
            segment_rows.append(
                {
                    "Segment": f"Segment {segment_number}",
                    "Best match": labels[segment_index].replace("_", " ").title(),
                    "Model score": f"{segment_score:.2f}%",
                }
            )
        st.dataframe(segment_rows, use_container_width=True, hide_index=True)

        # Waveform preview.
        st.markdown("### Audio Waveform")
        waveform_step = max(1, len(audio) // 2000)
        waveform = audio[::waveform_step]
        st.line_chart(waveform)

        st.caption(
            "The displayed score is the model's softmax score, not a calibrated "
            "probability or guarantee of correctness. The model chooses among "
            "the 50 ESC-50 classes; sounds outside these classes may receive an "
            "incorrect closest-match label."
        )
        st.success("Audio analysis completed.")

    except Exception as exc:
        st.error("Audio analysis failed. Please check the file format and try another recording.")
        st.exception(exc)


# ============================================================
# 11. FOOTER
# ============================================================

st.markdown("<br><hr>", unsafe_allow_html=True)
st.image(NATURE_IMAGE, use_container_width=True)
st.markdown("<br>", unsafe_allow_html=True)

footer_left, footer_middle, footer_right = st.columns([1, 2, 1])

with footer_left:
    st.markdown("### ✦ EchoSense AI")
    st.caption("Environmental Sound Intelligence")

with footer_middle:
    st.markdown("### Understanding the World Through Sound")
    st.caption("An AI-powered environmental audio classification project.")
    st.caption("Built using Python · PyTorch · Hugging Face · Streamlit")

with footer_right:
    st.markdown("### 🎧 50 Classes")
    st.caption("AST Deep Learning")

st.markdown("---")
st.caption("Academic Deep Learning Project | ESC-50 Dataset")
