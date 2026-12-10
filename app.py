import io
import json
import os
import html
from datetime import datetime

import librosa
import numpy as np
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from transformers import ASTFeatureExtractor, ASTForAudioClassification


# ============================================================
# 1. PAGE CONFIGURATION + APP SETTINGS
# ============================================================

st.set_page_config(
    page_title="EchoSense AI | Wildlife Sound Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    MODEL_ID = st.secrets["HF_MODEL_ID"]
except Exception:
    MODEL_ID = os.getenv(
        "HF_MODEL_ID",
        "Shahzeenfatima-2006/esc50-wildlife-ast",
    )

SAMPLE_RATE = 16000
CHUNK_SECONDS = 5
CHUNK_SIZE = SAMPLE_RATE * CHUNK_SECONDS
MIN_FINAL_CHUNK_SECONDS = 1.0

# Visual assets. Replace these URLs with your own hosted images if desired.
HERO_IMAGE = (
    "https://images.unsplash.com/photo-1444464666168-49d633b86797"
    "?auto=format&fit=crop&w=1800&q=90"
)
ANIMAL_IMAGE = (
    "https://images.unsplash.com/photo-1551717743-49959800b1f6"
    "?auto=format&fit=crop&w=900&q=85"
)
FOREST_IMAGE = (
    "https://images.unsplash.com/photo-1448375240586-882707db888b"
    "?auto=format&fit=crop&w=900&q=85"
)
BIRD_IMAGE = (
    "https://images.unsplash.com/photo-1444464666168-49d633b86797"
    "?auto=format&fit=crop&w=900&q=85"
)

# Theme based on the supplied reference:
# Emerald #0F5C45, White #FFFFFF, Tangerine #F28C28
EMERALD = "#0F5C45"
DARK_EMERALD = "#073D30"
TANGERINE = "#F28C28"


# ============================================================
# 2. GLOBAL STYLING
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --emerald: #0F5C45;
        --emerald-dark: #073D30;
        --emerald-soft: #E8F2ED;
        --tangerine: #F28C28;
        --ink: #18352B;
        --muted: #718078;
        --line: #E4EBE6;
        --surface: #FFFFFF;
        --page: #F6F8F6;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: var(--page);
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(246, 248, 246, 0.92);
    }

    [data-testid="stToolbar"] { right: 1rem; }

    .block-container {
        max-width: 1450px;
        padding-top: 1.35rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4 {
        font-family: 'Manrope', sans-serif !important;
        color: var(--ink);
        letter-spacing: -0.6px;
    }

    p, li, label, .stCaption {
        color: #617168;
    }

    a { color: var(--emerald) !important; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--line);
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 1.5rem;
    }

    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #718078;
    }

    section[data-testid="stSidebar"] .stRadio > div {
        gap: 0.35rem;
    }

    section[data-testid="stSidebar"] .stRadio label {
        padding: 0.55rem 0.7rem;
        border-radius: 10px;
        color: #365348;
        font-weight: 600;
    }

    section[data-testid="stSidebar"] .stRadio label:hover {
        background: var(--emerald-soft);
    }

    /* Buttons */
    div.stButton > button,
    div[data-testid="stDownloadButton"] > button {
        border: 0;
        border-radius: 999px;
        min-height: 2.8rem;
        padding: 0.55rem 1.35rem;
        background: var(--tangerine);
        color: #FFFFFF;
        font-weight: 700;
        transition: all 0.2s ease;
    }

    div.stButton > button:hover,
    div[data-testid="stDownloadButton"] > button:hover {
        background: #DE7414;
        color: #FFFFFF;
        border: 0;
        transform: translateY(-1px);
    }

    div.stButton > button:disabled {
        background: #D8E1DB;
        color: #829087;
    }

    /* Inputs */
    div[data-testid="stFileUploader"] {
        background: #FFFFFF;
        border: 1.5px dashed #9AB9A9;
        border-radius: 18px;
        padding: 1rem;
    }

    div[data-testid="stFileUploader"] section {
        background: #F8FBF9;
        border-radius: 12px;
    }

    .stTextInput input, .stSelectbox div[data-baseweb="select"] {
        border-radius: 11px;
    }

    /* Cards and dashboard elements */
    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 10px;
        color: var(--emerald);
        font-family: 'Manrope', sans-serif;
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: -0.7px;
    }

    .brand-mark {
        display: inline-flex;
        width: 38px;
        height: 38px;
        align-items: center;
        justify-content: center;
        border-radius: 12px;
        color: white;
        background: var(--emerald);
        font-size: 20px;
    }

    .eyebrow {
        color: var(--tangerine);
        font-size: 0.72rem;
        letter-spacing: 2.2px;
        font-weight: 800;
        text-transform: uppercase;
    }

    .muted { color: var(--muted); }

    .hero {
        position: relative;
        overflow: hidden;
        min-height: 390px;
        border-radius: 25px;
        padding: clamp(28px, 5vw, 58px);
        color: white;
        background:
            linear-gradient(90deg, rgba(4, 48, 36, .96) 0%,
            rgba(7, 61, 48, .88) 48%, rgba(7, 61, 48, .18) 100%),
            url("https://images.unsplash.com/photo-1444464666168-49d633b86797?auto=format&fit=crop&w=1800&q=90")
            center/cover;
        box-shadow: 0 18px 45px rgba(13, 67, 49, .12);
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .hero h1 {
        color: #FFFFFF !important;
        font-size: clamp(2.4rem, 5vw, 4.25rem);
        line-height: 1.04;
        max-width: 650px;
        margin: 15px 0 14px 0;
        letter-spacing: -2.2px;
    }

    .hero p {
        color: rgba(255,255,255,.82);
        max-width: 560px;
        font-size: 1.02rem;
        line-height: 1.75;
    }

    .hero .hero-kicker {
        color: #FFC17D;
        font-size: .72rem;
        letter-spacing: 2.5px;
        font-weight: 800;
    }

    .hero .hero-pill {
        display: inline-block;
        width: fit-content;
        margin-top: 14px;
        padding: 8px 13px;
        border: 1px solid rgba(255,255,255,.35);
        border-radius: 999px;
        color: #FFFFFF;
        font-size: .78rem;
        background: rgba(255,255,255,.10);
    }

    .section-title {
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: -0.8px;
        margin: 1.1rem 0 .2rem 0;
    }

    .section-note {
        color: var(--muted);
        margin-bottom: 1.2rem;
        font-size: .94rem;
    }

    .metric-card {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 20px 21px;
        min-height: 125px;
        box-shadow: 0 5px 20px rgba(24, 53, 43, .035);
    }

    .metric-top {
        color: #718078;
        font-size: .82rem;
        font-weight: 600;
    }

    .metric-number {
        color: var(--emerald);
        font-family: 'Manrope', sans-serif;
        font-size: 2rem;
        font-weight: 800;
        margin-top: 9px;
        line-height: 1.1;
    }

    .metric-foot {
        color: #8B9991;
        font-size: .75rem;
        margin-top: 7px;
    }

    .white-card {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 20px;
        padding: 22px;
        box-shadow: 0 6px 22px rgba(24, 53, 43, .035);
        margin-bottom: 14px;
    }

    .category-card {
        overflow: hidden;
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 18px;
        box-shadow: 0 6px 22px rgba(24, 53, 43, .04);
    }

    .category-card img {
        width: 100%;
        height: 155px;
        object-fit: cover;
        display: block;
    }

    .category-card .category-copy {
        padding: 15px 17px 18px 17px;
    }

    .category-card h4 {
        margin: 0 0 5px 0;
        font-size: 1.05rem;
    }

    .category-card p {
        margin: 0;
        font-size: .84rem;
        line-height: 1.5;
    }

    .result-hero {
        background: linear-gradient(120deg, #0F5C45, #073D30);
        border-radius: 22px;
        padding: 27px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 12px 30px rgba(15, 92, 69, .14);
    }

    .result-hero .result-label {
        color: #BFE2D0;
        text-transform: uppercase;
        letter-spacing: 2px;
        font-size: .7rem;
        font-weight: 800;
    }

    .result-hero .result-name {
        color: white;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(2rem, 4vw, 3rem);
        font-weight: 800;
        margin: 7px 0;
    }

    .result-hero .result-score {
        color: #FFE0BE;
        font-size: 1rem;
    }

    .orange-line {
        width: 52px;
        height: 4px;
        border-radius: 99px;
        background: var(--tangerine);
        margin: 10px 0 18px 0;
    }

    .footer {
        background: var(--emerald-dark);
        color: white;
        padding: 28px;
        border-radius: 20px;
        margin-top: 3rem;
    }

    .footer p { color: rgba(255,255,255,.72); }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 15px;
        padding: 14px;
    }

    [data-testid="stMetricLabel"] { color: #718078; }
    [data-testid="stMetricValue"] { color: var(--emerald); }

    [data-testid="stProgressBar"] > div > div {
        background: var(--tangerine);
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 13px;
        overflow: hidden;
    }

    hr { border-color: var(--line); }

    @media (max-width: 700px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        .hero { min-height: 340px; }
        .metric-card { min-height: 110px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. MODEL LOADING + LABEL VALIDATION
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
                saved_labels[str(i)] for i in range(len(saved_labels))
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
            f"labels.json contains {len(saved_labels)} labels, but the "
            f"model outputs {model.config.num_labels} classes."
        )

    if [x.strip().lower() for x in saved_labels] != [
        x.strip().lower() for x in config_labels
    ]:
        raise ValueError(
            "The order in labels.json does not match model.config.id2label. "
            "Please check that the labels file belongs to this checkpoint."
        )

    if model.config.num_labels != 50:
        raise ValueError(
            f"Expected an ESC-50 model with 50 outputs, but found "
            f"{model.config.num_labels}."
        )

    return processor, model, saved_labels


@st.cache_data(show_spinner=False)
def get_model_load_message():
    return MODEL_ID


# ============================================================
# 4. AUDIO PREPROCESSING + PREDICTION
# ============================================================

def load_uploaded_audio(uploaded_file):
    """Decode uploaded audio as mono 16 kHz float32 audio."""
    audio, _ = librosa.load(
        io.BytesIO(uploaded_file.getvalue()),
        sr=SAMPLE_RATE,
        mono=True,
    )
    audio = np.asarray(audio, dtype=np.float32)

    if audio.size == 0:
        raise ValueError("The uploaded audio is empty or could not be decoded.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("The audio contains invalid numeric values.")

    return audio


def split_audio_into_chunks(audio: np.ndarray):
    """Split audio into 5-second chunks and pad a usable final fragment."""
    chunks = []

    for start in range(0, len(audio), CHUNK_SIZE):
        chunk = audio[start:start + CHUNK_SIZE]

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

    average_probabilities = torch.stack(segment_probabilities).mean(dim=0)
    return average_probabilities, segment_probabilities, chunks


def pretty_label(label):
    return str(label).replace("_", " ").replace("-", " ").title()


# ============================================================
# 5. SESSION STATE
# ============================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <span class="brand-mark">✦</span>
            <span>EchoSense AI</span>
        </div>
        <p style="font-size:.72rem;letter-spacing:1.7px;margin:5px 0 25px 49px;">
            WILDLIFE SOUND INTELLIGENCE
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("##### WORKSPACE")
    if "nav_page" not in st.session_state:
        st.session_state.nav_page = "Dashboard"

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Identify Sound",
            "Prediction History",
            "Dataset Explorer",
            "Model Information",
        ],
        key="nav_page",
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        """
        <div style="background:#E8F2ED;border-radius:14px;padding:14px;">
            <div style="color:#0F5C45;font-weight:800;font-size:.85rem;">
                ◉ AST MODEL
            </div>
            <div style="color:#718078;font-size:.75rem;margin-top:5px;">
                ESC-50 · 50 sound classes
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Academic Deep Learning Project")
    st.caption("Built with Streamlit · PyTorch · Hugging Face")


# ============================================================
# 7. LOAD MODEL
# ============================================================

try:
    with st.spinner("Connecting to the EchoSense AI model..."):
        processor, model, labels = load_model(MODEL_ID)
    model_ready = True
except Exception as exc:
    model_ready = False
    processor = model = labels = None
    st.error("EchoSense AI could not load its model.")
    st.info(
        "Check that the Hugging Face model repository is accessible and "
        "contains the AST checkpoint, processor files, and matching labels.json. "
        "Also verify the HF_MODEL_ID Streamlit secret."
    )
    with st.expander("Technical details"):
        st.exception(exc)


# ============================================================
# 8. REUSABLE PAGE HEADER
# ============================================================

def page_heading(kicker, title, subtitle):
    st.markdown(f'<div class="eyebrow">{html.escape(kicker)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-note">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def metric_card(value, label, foot):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-top">{html.escape(label)}</div>
            <div class="metric-number">{html.escape(str(value))}</div>
            <div class="metric-foot">{html.escape(foot)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 9. DASHBOARD PAGE
# ============================================================

if page == "Dashboard":
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">LISTEN CLOSER · DISCOVER MORE</div>
            <h1>Nature has a voice.<br>Let AI help you hear it.</h1>
            <p>
                Identify wildlife and environmental sounds with a deep-learning
                audio model. Upload a recording, explore its predictions, and
                discover the sounds around you.
            </p>
            <div class="hero-pill">✦ AST Deep Learning &nbsp; · &nbsp; ESC-50 Dataset</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    page_heading(
        "YOUR WORKSPACE",
        "Sound intelligence at a glance",
        "Explore the model and start a new audio analysis.",
    )

    total_predictions = len(st.session_state.prediction_history)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("50", "Sound categories", "ESC-50 label classes")
    with c2:
        metric_card("2,000", "Audio recordings", "ESC-50 dataset samples")
    with c3:
        metric_card("AST", "AI architecture", "Audio Spectrogram Transformer")
    with c4:
        metric_card(total_predictions, "Your analyses", "Predictions in this session")

    st.markdown("<br>", unsafe_allow_html=True)
    page_heading(
        "EXPLORE THE SOUND WORLD",
        "One model. Different sound environments.",
        "The ESC-50 dataset contains five broad groups of environmental audio.",
    )

    category_cols = st.columns(3, gap="large")
    cards = [
        (ANIMAL_IMAGE, "Wildlife & animals", "Animal vocalizations such as dogs, cats, birds, frogs and insects."),
        (FOREST_IMAGE, "Nature & weather", "Natural environments including rain, wind, thunder and water."),
        (BIRD_IMAGE, "Everyday environments", "Human, household, urban and mechanical sound categories."),
    ]

    for col, (img, title, desc) in zip(category_cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="category-card">
                    <img src="{img}" alt="{html.escape(title)}">
                    <div class="category-copy">
                        <h4>{html.escape(title)}</h4>
                        <p>{html.escape(desc)}</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.25, 0.75], gap="large")
    with left:
        st.markdown(
            """
            <div class="white-card">
                <div class="eyebrow">GET STARTED</div>
                <h3 style="margin:7px 0;">Turn a recording into insight.</h3>
                <div class="orange-line"></div>
                <p>Upload a WAV, MP3, FLAC or OGG recording and let EchoSense
                analyze the sound in five-second segments.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("✦ Identify a sound", key="dashboard_identify"):
            st.session_state.page_from_dashboard = True
            st.rerun()
    with right:
        st.image(HERO_IMAGE, use_container_width=True)

    if st.session_state.get("page_from_dashboard"):
        st.info("Choose **Identify Sound** from the sidebar to open the audio analyzer.")
        st.session_state.page_from_dashboard = False


# ============================================================
# 10. IDENTIFY SOUND PAGE
# ============================================================

elif page == "Identify Sound":
    page_heading(
        "AI AUDIO ANALYZER",
        "What are you hearing?",
        "Upload an environmental recording. EchoSense will compare it with 50 ESC-50 sound categories.",
    )

    upload_col, guide_col = st.columns([1.25, 0.75], gap="large")

    with upload_col:
        st.markdown('<div class="white-card">', unsafe_allow_html=True)
        st.markdown("### 🎧 Upload your audio")
        st.write("Choose an audio file from your device to begin.")

        uploaded_file = st.file_uploader(
            "Drop your audio file here or browse",
            type=["wav", "mp3", "flac", "ogg"],
            help="Supported formats: WAV, MP3, FLAC and OGG.",
            key="audio_upload",
        )

        if uploaded_file is not None:
            st.audio(uploaded_file)
            st.caption(
                f"**File:** {uploaded_file.name}  ·  "
                f"**Size:** {uploaded_file.size / 1024:.1f} KB"
            )

        analyze = st.button(
            "✦ Analyze sound",
            disabled=(uploaded_file is None or not model_ready),
            use_container_width=True,
            key="analyze_sound",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with guide_col:
        st.markdown(
            """
            <div class="white-card">
                <div class="eyebrow">HOW IT WORKS</div>
                <h3 style="margin:7px 0;">From audio to prediction</h3>
                <div class="orange-line"></div>
                <p><b>01 · Upload</b><br>Choose a supported audio recording.</p>
                <p><b>02 · Prepare</b><br>Audio is converted to mono, 16 kHz.</p>
                <p><b>03 · Analyze</b><br>The AST model processes five-second chunks.</p>
                <p><b>04 · Discover</b><br>View the best matching classes and scores.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.image(ANIMAL_IMAGE, use_container_width=True)

    if not model_ready:
        st.warning("The model is unavailable, so audio analysis is currently disabled.")

    if analyze and uploaded_file is not None and model_ready:
        try:
            with st.spinner("Listening to your recording and analyzing its sound patterns..."):
                audio = load_uploaded_audio(uploaded_file)
                average_probabilities, segment_probabilities, chunks = predict_audio(
                    audio, processor, model
                )

            top_values, top_indices = torch.topk(
                average_probabilities,
                k=min(5, len(labels)),
            )

            best_index = int(top_indices[0].item())
            predicted_label = labels[best_index]
            display_label = pretty_label(predicted_label)
            confidence = float(top_values[0].item()) * 100.0
            duration_seconds = len(audio) / SAMPLE_RATE

            result = {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "file": uploaded_file.name,
                "prediction": display_label,
                "score": confidence,
                "duration": duration_seconds,
            }
            st.session_state.latest_result = result
            st.session_state.prediction_history.insert(0, result)

            st.markdown("<br>", unsafe_allow_html=True)
            page_heading(
                "ANALYSIS COMPLETE",
                "Your sound analysis",
                "The result below is the model's highest-scoring class for this recording.",
            )

            st.markdown(
                f"""
                <div class="result-hero">
                    <div class="result-label">Best match · ESC-50 class</div>
                    <div class="result-name">{html.escape(display_label)}</div>
                    <div class="result-score">Model score: {confidence:.2f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Recording duration", f"{duration_seconds:.1f} sec")
            with m2:
                st.metric("Audio segments", len(chunks))
            with m3:
                st.metric("Top class score", f"{confidence:.2f}%")

            results_left, results_right = st.columns([1.1, 0.9], gap="large")

            with results_left:
                st.markdown("### Top 5 sound predictions")
                prediction_rows = []
                for score, index in zip(top_values.tolist(), top_indices.tolist()):
                    label = pretty_label(labels[index])
                    percentage = float(score) * 100.0
                    prediction_rows.append(
                        {"Sound category": label, "Model score": f"{percentage:.2f}%"}
                    )
                st.dataframe(
                    prediction_rows,
                    use_container_width=True,
                    hide_index=True,
                )

            with results_right:
                st.markdown("### Confidence distribution")
                chart_data = {
                    "Sound category": [
                        pretty_label(labels[index])
                        for index in top_indices.tolist()
                    ],
                    "Model score (%)": [
                        float(score) * 100.0 for score in top_values.tolist()
                    ],
                }
                st.bar_chart(
                    chart_data,
                    x="Sound category",
                    y="Model score (%)",
                    horizontal=True,
                )

            st.markdown("### Segment-wise analysis")
            segment_rows = []
            for segment_number, probabilities in enumerate(
                segment_probabilities, start=1
            ):
                segment_index = int(torch.argmax(probabilities).item())
                segment_score = float(probabilities[segment_index].item()) * 100.0
                segment_rows.append(
                    {
                        "Segment": f"Segment {segment_number}",
                        "Best match": pretty_label(labels[segment_index]),
                        "Model score": f"{segment_score:.2f}%",
                    }
                )
            st.dataframe(segment_rows, use_container_width=True, hide_index=True)

            with st.expander("View audio waveform"):
                waveform_step = max(1, len(audio) // 2000)
                st.line_chart(audio[::waveform_step])

            st.caption(
                "Important: the displayed score is a softmax model score, not a "
                "calibrated probability or a guarantee of correctness. The model "
                "selects among the 50 ESC-50 classes; an unfamiliar sound may be "
                "assigned the closest available class."
            )
            st.success("Your audio analysis is complete.")

        except Exception as exc:
            st.error(
                "Audio analysis failed. Please check the file and try another recording."
            )
            with st.expander("Technical details"):
                st.exception(exc)

    elif st.session_state.latest_result is not None:
        latest = st.session_state.latest_result
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### Latest result")
        st.info(
            f"**{latest['prediction']}** · {latest['score']:.2f}% model score · "
            f"{latest['file']}"
        )


# ============================================================
# 11. PREDICTION HISTORY PAGE
# ============================================================

elif page == "Prediction History":
    page_heading(
        "YOUR ACTIVITY",
        "Prediction history",
        "Review analyses completed during this active app session.",
    )

    history = st.session_state.prediction_history
    if history:
        st.metric("Total analyses this session", len(history))
        st.dataframe(history, use_container_width=True, hide_index=True)

        csv_data = (
            "Date and time,File,Prediction,Model score,Duration seconds\n"
            + "\n".join(
                f'"{row["time"]}","{row["file"]}","{row["prediction"]}",'
                f'{row["score"]:.2f},{row["duration"]:.2f}'
                for row in history
            )
        )
        st.download_button(
            "Download history as CSV",
            data=csv_data,
            file_name="echosense_prediction_history.csv",
            mime="text/csv",
        )

        if st.button("Clear session history"):
            st.session_state.prediction_history = []
            st.session_state.latest_result = None
            st.rerun()
    else:
        st.markdown(
            """
            <div class="white-card">
                <h3>No predictions yet</h3>
                <p>Your completed audio analyses will appear here during this session.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# 12. DATASET EXPLORER PAGE
# ============================================================

elif page == "Dataset Explorer":
    page_heading(
        "DATA OVERVIEW",
        "Explore the ESC-50 dataset",
        "A quick overview of the environmental audio dataset used by this project.",
    )

    a, b, c = st.columns(3)
    with a:
        metric_card("2,000", "Audio clips", "40 recordings per category")
    with b:
        metric_card("50", "Classes", "Environmental sound labels")
    with c:
        metric_card("5 sec", "Clip duration", "Original ESC-50 recordings")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="white-card">
            <h3>About ESC-50</h3>
            <p>
                ESC-50 is a labeled collection of environmental audio recordings.
                It contains 50 classes grouped into five broad sound families.
                Each class contains 40 audio clips, with each clip approximately
                five seconds long.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    group_data = {
        "Sound family": [
            "Animals",
            "Natural soundscapes & water",
            "Human, non-speech",
            "Interior/domestic",
            "Exterior/urban",
        ],
        "Description": [
            "Animal vocalizations and insect sounds",
            "Weather, water and outdoor natural sounds",
            "Human sounds that are not spoken language",
            "Household and indoor environmental sounds",
            "Urban, transport and mechanical sounds",
        ],
    }
    st.markdown("### Dataset sound families")
    st.dataframe(group_data, use_container_width=True, hide_index=True)

    st.info(
        "The model predicts among the 50 ESC-50 labels. It is not limited to "
        "wildlife: the dataset also contains nature, human, domestic and urban sounds."
    )


# ============================================================
# 13. MODEL INFORMATION PAGE
# ============================================================

elif page == "Model Information":
    page_heading(
        "UNDER THE HOOD",
        "The intelligence behind EchoSense",
        "Technical details about the deep-learning model and inference pipeline.",
    )

    st.markdown(
        """
        <div class="white-card">
            <div class="eyebrow">DEEP LEARNING ARCHITECTURE</div>
            <h2 style="margin:7px 0;">Audio Spectrogram Transformer (AST)</h2>
            <div class="orange-line"></div>
            <p>
                AST is a transformer-based architecture for audio classification.
                It analyzes audio represented as spectrogram patches and produces
                class scores for the sound categories it was trained to recognize.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    info_left, info_right = st.columns(2, gap="large")
    with info_left:
        st.markdown("### Model configuration")
        st.write(f"**Hugging Face repository:** `{MODEL_ID}`")
        st.write("**Architecture:** Audio Spectrogram Transformer")
        st.write("**Framework:** PyTorch + Transformers")
        st.write("**Output classes:** 50")
        st.write("**Inference device:** CPU")
    with info_right:
        st.markdown("### Audio preprocessing")
        st.write("**Input sample rate:** 16,000 Hz")
        st.write("**Channels:** Mono")
        st.write("**Chunk length:** 5 seconds")
        st.write("**Short final chunk:** Zero-padded when at least 1 second")
        st.write("**Recording-level score:** Average of segment softmax scores")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="white-card">
            <h3>Understanding the model score</h3>
            <p>
                The interface displays the softmax score produced by the model.
                This score indicates the model's relative output for a class;
                it should not be interpreted as a calibrated probability,
                measured real-world accuracy, or a guarantee that the prediction
                is correct.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 14. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        <div style="font-family:Manrope,sans-serif;font-size:1.25rem;font-weight:800;">
            ✦ EchoSense AI
        </div>
        <p style="margin:7px 0 15px 0;">
            Understanding the natural world, one sound at a time.
        </p>
        <div style="height:1px;background:rgba(255,255,255,.18);"></div>
        <p style="font-size:.78rem;margin:14px 0 0 0;">
            Academic Deep Learning Project · ESC-50 Dataset ·
            Python · PyTorch · Hugging Face · Streamlit
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
