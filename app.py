
import streamlit as st
import torch
import librosa
import numpy as np
import json
import io
import os

from transformers import ASTFeatureExtractor, ASTForAudioClassification
from huggingface_hub import hf_hub_download


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="EchoSense AI | Environmental Sound Intelligence",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_ID = st.secrets["HF_MODEL_ID"]

SAMPLE_RATE = 16000
CHUNK_SECONDS = 5
CHUNK_SIZE = SAMPLE_RATE * CHUNK_SECONDS


# =====================================================
# 2. IMAGE ASSETS
# =====================================================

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


# =====================================================
# 3. PREMIUM UI DESIGN
# =====================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=DM+Sans:wght@400;500;600;700&display=swap'
);

.stApp {
    background:
        radial-gradient(
            circle at 10% 10%,
            rgba(27,95,61,.22),
            transparent 30%
        ),
        linear-gradient(
            135deg,
            #07120e,
            #0b1c14,
            #07110d
        );

    color: #f1fff4;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1320px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Outfit', sans-serif;
    color: #effff2;
}

p {
    color: #b7cbbd;
}

hr {
    border-color: rgba(132,230,162,.16);
}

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
    font-size: clamp(42px,5vw,68px);
    font-weight: 800;
    line-height: 1.08;
    margin-top: 20px;
    color: #f2fff5;
}

.hero-title span {
    color: #73e99b;
}

.hero-text {
    font-size: 16px;
    line-height: 1.9;
    color: #a8c3b0;
    max-width: 580px;
}

.glass {
    background: linear-gradient(
        140deg,
        rgba(26,64,43,.72),
        rgba(10,27,19,.88)
    );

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

.metric-label {
    color: #a8c4b0;
    font-size: 13px;
}

.section-heading {
    font-family: 'Outfit', sans-serif;
    font-size: 30px;
    font-weight: 700;
    color: #edfff1;
}

.section-subtitle {
    color: #8eaa98;
    margin-bottom: 25px;
}

div[data-testid="stFileUploader"] {
    background: rgba(15,45,29,.65);
    border: 1px dashed #6fe99b;
    border-radius: 18px;
    padding: 18px;
}

div.stButton > button {
    width: 100%;
    height: 52px;
    border-radius: 13px;
    border: none;

    background: linear-gradient(
        100deg,
        #48c77d,
        #9af4b5
    );

    color: #07150d;
    font-weight: 800;
    font-size: 15px;
}

div.stButton > button:hover {
    background: #b5ffca;
    color: #07150d;
}

.result-panel {
    background: linear-gradient(
        120deg,
        rgba(29,93,56,.88),
        rgba(12,38,25,.95)
    );

    border: 1px solid #65df91;
    border-radius: 23px;
    padding: 28px;
    margin-top: 20px;
}

.result-category {
    font-size: 12px;
    letter-spacing: 2px;
    color: #9bf3b5;
}

.result-name {
    font-family: 'Outfit', sans-serif;
    font-size: 38px;
    font-weight: 800;
    color: #ffffff;
}

.footer {
    text-align: center;
    padding: 30px 15px;
    border: 1px solid rgba(117,225,151,.2);
    border-radius: 20px;
    background: rgba(13,39,25,.8);
}

[data-testid="stImage"] img {
    border-radius: 18px;
}

[data-testid="stProgressBar"] > div > div {
    background-color: #72e99a;
}

[data-testid="stMetric"] {
    background: rgba(19,52,34,.8);
    border: 1px solid rgba(116,225,150,.18);
    border-radius: 15px;
    padding: 15px;
}

[data-testid="stMetricValue"] {
    color: #86efaa;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. MODEL + LABEL LOADING
# =====================================================

@st.cache_resource
def load_model():

    processor = ASTFeatureExtractor.from_pretrained(
        MODEL_ID
    )

    model = ASTForAudioClassification.from_pretrained(
        MODEL_ID
    )

    model.to("cpu")
    model.eval()

    labels_path = hf_hub_download(
        repo_id=MODEL_ID,
        filename="labels.json"
    )

    with open(labels_path, "r", encoding="utf-8") as file:
        raw_labels = json.load(file)

    # Support list or dictionary label formats
    if isinstance(raw_labels, list):

        labels = raw_labels

    elif isinstance(raw_labels, dict):

        if "labels" in raw_labels:
            labels = raw_labels["labels"]

        else:
            labels = [
                raw_labels[str(i)]
                for i in range(len(raw_labels))
            ]

    else:
        raise ValueError("Unsupported labels.json format.")

    labels = [str(label) for label in labels]

    if len(labels) != model.config.num_labels:
        raise ValueError(
            f"Model has {model.config.num_labels} outputs "
            f"but labels.json has {len(labels)} labels."
        )

    return processor, model, labels


try:

    with st.spinner("Initializing EchoSense AI..."):

        processor, model, labels = load_model()

except Exception as error:

    st.error("Unable to load the AI model.")
    st.exception(error)
    st.stop()


# =====================================================
# 5. HEADER
# =====================================================

header_left, header_right = st.columns([2, 1])

with header_left:

    st.markdown(
        '<div class="brand">✦ EchoSense AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-sub">ENVIRONMENTAL SOUND INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

with header_right:

    st.markdown(
        "<div style='text-align:right;padding-top:12px;"
        "color:#83efa5;font-size:13px'>"
        "● AI MODEL ONLINE"
        "</div>",
        unsafe_allow_html=True
    )

st.markdown("---")


# =====================================================
# 6. HERO SECTION
# =====================================================

hero_left, hero_right = st.columns(
    [1.1, 1],
    gap="large"
)

with hero_left:

    st.markdown(
        '<div class="hero-tag">ARTIFICIAL INTELLIGENCE · AUDIO ANALYSIS</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="hero-title">
        Every Sound<br>
        Has a <span>Story.</span>
        </div>

        <div class="hero-text">
        Explore the world through sound. EchoSense AI uses
        deep learning to recognize environmental audio
        patterns and classify them into 50 sound categories.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        "<span style='color:#8cf0a9'>✦ AST Deep Learning</span>"
        " &nbsp;&nbsp; "
        "<span style='color:#8cf0a9'>✦ ESC-50 Dataset</span>",
        unsafe_allow_html=True
    )

with hero_right:

    st.image(
        HERO_IMAGE,
        use_container_width=True
    )


# =====================================================
# 7. MODEL STATISTICS
# =====================================================

st.markdown("<br>", unsafe_allow_html=True)

st.markdown(
    '<div class="section-heading">Inside the AI Engine</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">'
    'The technology behind environmental sound recognition.'
    '</div>',
    unsafe_allow_html=True
)

stat_columns = st.columns(4)

stats = [
    ("50", "Sound Categories"),
    ("2,000", "Audio Recordings"),
    ("92.0%", "Official Test Accuracy"),
    ("AST", "Deep Learning Model")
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
            unsafe_allow_html=True
        )


# =====================================================
# 8. SOUND CATEGORY EXPLORER
# =====================================================

st.markdown("<br>", unsafe_allow_html=True)

st.markdown(
    '<div class="section-heading">Explore Sound Categories</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">'
    'ESC-50 includes five groups of environmental sounds.'
    '</div>',
    unsafe_allow_html=True
)

gallery = st.columns(3)

category_cards = [
    (
        ANIMAL_IMAGE,
        "Animals",
        "Birds, dogs, cats, frogs and other animal sounds."
    ),
    (
        NATURE_IMAGE,
        "Nature",
        "Rain, wind, thunder, waves and natural environments."
    ),
    (
        CITY_IMAGE,
        "Human & Urban",
        "Human non-speech, household and transportation sounds."
    )
]

for column, (image_url, title, description) in zip(
    gallery,
    category_cards
):

    with column:

        st.image(
            image_url,
            use_container_width=True
        )

        st.markdown(f"### {title}")
        st.caption(description)


# =====================================================
# 9. AUDIO UPLOAD SECTION
# =====================================================

st.markdown("<br>", unsafe_allow_html=True)

st.markdown(
    '<div class="section-heading">Try EchoSense AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">'
    'Upload an environmental recording and let the AI analyze it.'
    '</div>',
    unsafe_allow_html=True
)

upload_left, upload_right = st.columns(
    [1.1, .9],
    gap="large"
)

with upload_left:

    st.markdown('<div class="glass">', unsafe_allow_html=True)

    st.markdown("### 🎧 Upload Audio")

    uploaded_file = st.file_uploader(
        "Choose an audio recording",
        type=["wav", "mp3", "flac", "ogg"]
    )

    if uploaded_file:

        st.audio(uploaded_file)

        st.caption(
            f"File: {uploaded_file.name}"
        )

        st.caption(
            f"Size: {uploaded_file.size / 1024:.1f} KB"
        )

    analyze = st.button(
        "✦ ANALYZE SOUND",
        disabled=uploaded_file is None
    )

    st.markdown('</div>', unsafe_allow_html=True)


with upload_right:

    st.image(
        AUDIO_IMAGE,
        use_container_width=True
    )

    st.markdown(
        """
        <div class="glass">
        <h3>How it works</h3>
        <p>01 — Upload your audio recording</p>
        <p>02 — Audio is converted to 16 kHz mono</p>
        <p>03 — AST analyzes audio features</p>
        <p>04 — Top sound categories are displayed</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# 10. AUDIO PREPROCESSING
# =====================================================

def prepare_audio(audio):

    chunks = []

    for start in range(0, len(audio), CHUNK_SIZE):

        chunk = audio[start:start + CHUNK_SIZE]

        # Skip very short final fragments
        if len(chunk) < SAMPLE_RATE:
            continue

        # Pad last chunk to 5 seconds
        if len(chunk) < CHUNK_SIZE:

            chunk = np.pad(
                chunk,
                (0, CHUNK_SIZE - len(chunk)),
                mode="constant"
            )

        chunks.append(chunk)

    return chunks


# =====================================================
# 11. PREDICTION FUNCTION
# =====================================================

def predict_audio(audio, processor, model):

    chunks = prepare_audio(audio)

    if not chunks:
        raise ValueError(
            "Recording is too short for reliable analysis."
        )

    probabilities_list = []

    for chunk in chunks:

        inputs = processor(
            chunk,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt"
        )

        with torch.inference_mode():

            outputs = model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )[0]

        probabilities_list.append(probabilities)

    # Average scores across audio segments
    average_probabilities = torch.stack(
        probabilities_list
    ).mean(dim=0)

    return average_probabilities, len(chunks)


# =====================================================
# 12. PREDICTION RESULTS
# =====================================================

if analyze and uploaded_file is not None:

    try:

        with st.spinner(
            "Listening to your audio and analyzing sound patterns..."
        ):

            audio, sr = librosa.load(
                io.BytesIO(uploaded_file.getvalue()),
                sr=SAMPLE_RATE,
                mono=True
            )

            if len(audio) == 0:
                raise ValueError("Audio file is empty.")

            probabilities, segment_count = predict_audio(
                audio,
                processor,
                model
            )

            top_values, top_indices = torch.topk(
                probabilities,
                k=5
            )

            best_index = top_indices[0].item()

            best_label = labels[best_index]

            best_score = top_values[0].item() * 100

        st.markdown("---")

        st.markdown(
            '<div class="section-heading">Your Sound Analysis</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-panel">
                <div class="result-category">
                    BEST MATCH FROM 50 ESC-50 CLASSES
                </div>

                <div class="result-name">
                    {best_label.replace("_", " ").title()}
                </div>

                <div style="color:#b4eac4">
                    Model score: {best_score:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        result_columns = st.columns(3)

        result_columns[0].metric(
            "Best Matching Class",
            best_label.replace("_", " ").title()
        )

        result_columns[1].metric(
            "Model Score",
            f"{best_score:.2f}%"
        )

        result_columns[2].metric(
            "Audio Segments",
            str(segment_count)
        )

        # Top 5 predictions
        st.markdown("### Top 5 Sound Predictions")

        for score, index in zip(
            top_values.tolist(),
            top_indices.tolist()
        ):

            label = labels[index].replace("_", " ").title()

            st.write(
                f"**{label} — {score * 100:.2f}%**"
            )

            st.progress(float(score))

        # Waveform
        st.markdown("### Audio Waveform")

        waveform = audio[
            ::max(1, len(audio) // 1500)
        ]

        st.line_chart(waveform)

        st.caption(
            "Scores are model outputs, not calibrated probabilities. "
            "The model always selects among its 50 trained classes. "
            "Sounds outside ESC-50 may receive an incorrect best match."
        )

        st.success("Audio analysis completed.")

    except Exception as error:

        st.error("Audio analysis failed.")
        st.exception(error)


# =====================================================
# 13. FOOTER
# =====================================================

st.markdown("<br><hr>", unsafe_allow_html=True)

st.image(
    NATURE_IMAGE,
    use_container_width=True
)

st.markdown("<br>", unsafe_allow_html=True)

footer_left, footer_middle, footer_right = st.columns(
    [1, 2, 1]
)

with footer_left:

    st.markdown("### ✦ EchoSense AI")

    st.caption("Environmental Sound Intelligence")

with footer_middle:

    st.markdown(
        "### Understanding the World Through Sound"
    )

    st.caption(
        "An AI-powered environmental audio classification project."
    )

    st.caption(
        "Built using Python · PyTorch · Hugging Face · Streamlit"
    )

with footer_right:

    st.markdown("### 🎧 50 Classes")

    st.caption("AST Deep Learning")

st.markdown("---")

st.caption(
    "Academic Deep Learning Project | ESC-50 Dataset"
)
