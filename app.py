import io
import json
import librosa
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from transformers import ASTFeatureExtractor, ASTForAudioClassification

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Wildlife AI | Sound Intelligence",
    page_icon="🌿",
    layout="wide",
)

if "HF_MODEL_ID" not in st.secrets or not st.secrets["HF_MODEL_ID"]:
    st.error("Missing `HF_MODEL_ID` in `.streamlit/secrets.toml` or Streamlit Cloud Secrets.")
    st.stop()

MODEL_ID = st.secrets["HF_MODEL_ID"]

# ==================================================
# IMAGE URLS
# ==================================================

BIRD_IMAGE = "https://images.unsplash.com/photo-1444464666168-49d633b86797?w=1400"
FOREST_IMAGE = "https://images.unsplash.com/photo-1448375240586-882707db888b?w=1400"
DEER_IMAGE = "https://images.unsplash.com/photo-1484406566174-9da000fda645?w=900"
NATURE_IMAGE = "https://images.unsplash.com/photo-1472396961693-142e6e269027?w=900"

# ==================================================
# PREMIUM CSS
# ==================================================

st.markdown(
    """
<style>

@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=DM+Sans:wght@400;500;600;700&display=swap');

.stApp {
    background:
        radial-gradient(circle at 10% 10%, #123d2b 0%, transparent 30%),
        linear-gradient(145deg,#06100d,#0b1c14,#07110e);
    color: #effff2;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1300px;
    padding-top: 2rem;
}

h1,h2,h3 {
    font-family: 'Outfit', sans-serif;
    color: #edfff1;
}

hr {
    border-color: rgba(115,230,155,.18);
}

.hero-tag {
    color: #9df4b6;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
}

.hero-title {
    font-family: 'Outfit', sans-serif;
    font-size: clamp(38px,5vw,66px);
    line-height: 1.08;
    font-weight: 800;
    color: #f3fff5;
    margin: 15px 0;
}

.hero-title span {
    color: #6ee99b;
}

.hero-description {
    color: #b3cbb9;
    font-size: 17px;
    line-height: 1.8;
}

.glass {
    background: linear-gradient(140deg,rgba(27,64,44,.8),rgba(10,30,21,.85));
    border: 1px solid rgba(111,232,154,.22);
    border-radius: 20px;
    padding: 24px;
    margin-bottom: 16px;
    box-shadow: 0 12px 35px rgba(0,0,0,.18);
}

.metric-number {
    font-family: 'Outfit',sans-serif;
    color: #83f3a7;
    font-size: 32px;
    font-weight: 800;
}

.metric-label {
    color: #a9c2af;
    font-size: 13px;
}

.section-title {
    font-family: 'Outfit',sans-serif;
    font-size: 30px;
    font-weight: 700;
    margin-bottom: 5px;
}

.section-description {
    color: #91ad99;
    margin-bottom: 22px;
}

div[data-testid="stFileUploader"] {
    background: rgba(18,47,32,.65);
    border: 1px dashed #6ee99b;
    border-radius: 18px;
    padding: 18px;
}

div.stButton > button {
    background: linear-gradient(100deg,#42bd79,#9bf5b5);
    color: #06140c;
    border: none;
    border-radius: 12px;
    height: 52px;
    font-weight: 800;
    font-size: 16px;
    width: 100%;
}

div.stButton > button:hover {
    background: #b2ffca;
    color: #06140c;
    transform: translateY(-2px);
}

[data-testid="stMetric"] {
    background: rgba(20,51,35,.8);
    border: 1px solid rgba(110,230,150,.2);
    border-radius: 16px;
    padding: 17px;
}

[data-testid="stMetricValue"] {
    color: #8cf2a9;
}

.result-card {
    background: linear-gradient(120deg,#164e32,#10291e);
    border: 1px solid #6ee99b;
    border-radius: 22px;
    padding: 30px;
    margin: 20px 0;
    box-shadow: 0 10px 35px rgba(61,218,120,.12);
}

.result-label {
    color: #a6f6bd;
    font-size: 12px;
    letter-spacing: 2px;
}

.result-name {
    font-family: 'Outfit',sans-serif;
    font-size: 42px;
    font-weight: 800;
    color: white;
}

.footer {
    background: linear-gradient(120deg,#102e20,#07150f);
    border: 1px solid rgba(110,230,150,.2);
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    color: #a8c5b0;
}

[data-testid="stImage"] img {
    border-radius: 18px;
}

</style>
""",
    unsafe_allow_html=True,
)


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def normalize_labels(raw_labels, num_labels: int) -> list[str]:
    if isinstance(raw_labels, list):
        parsed = [str(x) for x in raw_labels]
    elif isinstance(raw_labels, dict):
        # Supports {"0": "dog", "1": "rain"} or {"dog": 0, "rain": 1}
        if all(str(k).isdigit() for k in raw_labels.keys()):
            ordered = sorted(((int(k), str(v)) for k, v in raw_labels.items()), key=lambda item: item[0])
            parsed = [v for _, v in ordered]
        elif all(isinstance(v, int) or (isinstance(v, str) and v.isdigit()) for v in raw_labels.values()):
            ordered = sorted(((int(v), str(k)) for k, v in raw_labels.items()), key=lambda item: item[0])
            parsed = [k for _, k in ordered]
        else:
            parsed = [str(v) for v in raw_labels.values()]
    else:
        raise ValueError("Unsupported labels.json format.")

    if len(parsed) != num_labels:
        raise ValueError(f"Label count ({len(parsed)}) does not match model output ({num_labels}).")

    return parsed


def format_label(label: str) -> str:
    return label.replace("_", " ").replace("-", " ").strip().title()


# ==================================================
# MODEL LOADING
# ==================================================

@st.cache_resource
def load_model(model_id: str):
    processor = ASTFeatureExtractor.from_pretrained(model_id)
    model = ASTForAudioClassification.from_pretrained(model_id)
    model.eval()
    model.to("cpu")

    labels_path = hf_hub_download(repo_id=model_id, filename="labels.json")
    with open(labels_path, "r", encoding="utf-8") as f:
        raw_labels = json.load(f)

    labels = normalize_labels(raw_labels, model.config.num_labels)
    return processor, model, labels


try:
    with st.spinner("Loading Wildlife AI..."):
        processor, model, labels = load_model(MODEL_ID)
except Exception as e:
    st.error("Model loading failed.")
    st.exception(e)
    st.stop()


# ==================================================
# NAVIGATION HEADER
# ==================================================

nav1, nav2 = st.columns([2, 1])

with nav1:
    st.markdown("### 🌿 WILDLIFE AI")
    st.caption("SOUND INTELLIGENCE PLATFORM")

with nav2:
    st.markdown(
        "<div style='text-align:right;color:#8ff5ae;padding-top:15px'>"
        "✦ POWERED BY AST"
        "</div>",
        unsafe_allow_html=True,
    )

st.markdown("<hr>", unsafe_allow_html=True)


# ==================================================
# HERO SECTION
# ==================================================

hero_left, hero_right = st.columns([1.1, 1], gap="large")

with hero_left:
    st.markdown(
        """
    <div style="padding-top:35px">

    <div class="hero-tag">✦ ARTIFICIAL INTELLIGENCE · AUDIO INTELLIGENCE</div>

    <div class="hero-title">
    Discover the<br>
    <span>Language</span><br>
    of the Wild.
    </div>

    <div class="hero-description">
    Every sound tells a story. From birds singing in the forest
    to the sounds of nature around us, discover the world
    through Artificial Intelligence.
    </div>

    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "<span style='color:#80efaa'>🌿 ESC-50 Dataset</span> "
        "&nbsp;&nbsp; "
        "<span style='color:#80efaa'>🧠 AST Deep Learning</span>",
        unsafe_allow_html=True,
    )

with hero_right:
    st.image(
        BIRD_IMAGE,
        caption="Discover the sounds of nature",
        use_container_width=True,
    )


# ==================================================
# STATISTICS
# ==================================================

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-title">Inside the AI Laboratory</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-description">The technology powering your sound discoveries.</div>',
    unsafe_allow_html=True,
)

cols = st.columns(4)
stats = [
    ("50", "Sound Categories", "🌿"),
    ("92.0%", "Test Accuracy", "🎯"),
    ("0.916", "Macro F1-Score", "📊"),
    ("AST", "Deep Learning", "🧠"),
]

for col, (value, label, icon) in zip(cols, stats):
    with col:
        st.markdown(
            f"""
        <div class="glass">
            <div style="font-size:25px">{icon}</div>
            <div class="metric-number">{value}</div>
            <div class="metric-label">{label}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )


# ==================================================
# AUDIO UPLOAD
# ==================================================

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-title">🎧 Explore a Sound</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-description">Upload your audio and let Artificial Intelligence identify it.</div>',
    unsafe_allow_html=True,
)

upload_col, info_col = st.columns([1.15, 0.85], gap="large")

with upload_col:
    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.markdown("### ✨ Upload Your Recording")

    uploaded_file = st.file_uploader(
        "Drag and drop or browse your audio",
        type=["wav", "mp3", "flac", "ogg"],
    )

    if uploaded_file is not None:
        audio_bytes = uploaded_file.getvalue()
        st.audio(audio_bytes)
        st.caption(
            f"Selected: {uploaded_file.name} · "
            f"{len(audio_bytes) / 1024:.1f} KB"
        )
    else:
        audio_bytes = None

    analyze = st.button(
        "✦ ANALYZE SOUND",
        disabled=audio_bytes is None,
        use_container_width=True,
    )

    st.markdown("</div>", unsafe_allow_html=True)

with info_col:
    st.image(
        DEER_IMAGE,
        caption="Nature is full of sounds waiting to be discovered.",
        use_container_width=True,
    )

    st.markdown(
        """
    <div class="glass">
        <h3>How it works</h3>
        <p>① Upload your audio recording</p>
        <p>② AST analyzes audio patterns</p>
        <p>③ AI predicts the sound category</p>
    </div>
    """,
        unsafe_allow_html=True,
    )



# ==========================================
# AUDIO PREDICTION - 5 SECOND CHUNKS
# ==========================================

if analyze and uploaded_file is not None:

    try:
        with st.spinner("Analyzing your audio..."):

            # Load audio at the model sampling rate
            audio, sr = librosa.load(
                io.BytesIO(uploaded_file.getvalue()),
                sr=16000,
                mono=True
            )

            if len(audio) == 0:
                st.error("Audio file is empty.")
                st.stop()

            # Model was trained on 5-second ESC-50 recordings
            chunk_duration = 5
            chunk_samples = chunk_duration * 16000

            # Split long recording into 5-second chunks
            chunks = []

            for start in range(0, len(audio), chunk_samples):

                chunk = audio[start:start + chunk_samples]

                # Ignore very short final fragments
                if len(chunk) < 16000:
                    continue

                # Pad final chunk to 5 seconds
                if len(chunk) < chunk_samples:
                    chunk = librosa.util.fix_length(
                        chunk,
                        size=chunk_samples
                    )

                chunks.append(chunk)

            if not chunks:
                st.error("Recording is too short to analyze.")
                st.stop()

            st.info(
                f"Audio divided into {len(chunks)} "
                "five-second segments."
            )

            # Predict each chunk
            all_probabilities = []

            for chunk in chunks:

                inputs = processor(
                    chunk,
                    sampling_rate=16000,
                    return_tensors="pt"
                )

                with torch.no_grad():
                    outputs = model(**inputs)

                    probabilities = torch.softmax(
                        outputs.logits,
                        dim=-1
                    )[0]

                all_probabilities.append(probabilities)

            # Average predictions across chunks
            average_probabilities = torch.stack(
                all_probabilities
            ).mean(dim=0)

            top_values, top_indices = torch.topk(
                average_probabilities,
                k=5
            )

            predicted_index = top_indices[0].item()
            predicted_label = labels[predicted_index]
            confidence = top_values[0].item() * 100

        # Display results
        st.markdown("---")
        st.subheader("Sound Analysis Results")

        st.success(
            f"Predicted sound: {predicted_label.replace('_', ' ').title()}"
        )

        st.metric(
            "Model Score",
            f"{confidence:.2f}%"
        )

        st.subheader("Top 5 Predictions")

        for score, index in zip(
            top_values.tolist(),
            top_indices.tolist()
        ):

            name = labels[index].replace("_", " ").title()

            st.write(f"**{name} — {score * 100:.2f}%**")
            st.progress(float(score))

        st.subheader("Audio Waveform")
        st.line_chart(audio[::max(1, len(audio)//1000)])

        st.caption(
            "Scores are model outputs, not guaranteed probabilities. "
            "Predictions may be unreliable for sounds outside ESC-50."
        )

    except Exception as e:
        st.error("Audio prediction failed.")
        st.exception(e)


# ==================================================
# WILDLIFE GALLERY
# ==================================================

st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown('<div class="section-title">🌎 Explore the Natural World</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-description">A glimpse into the world of wildlife and environmental sounds.</div>',
    unsafe_allow_html=True,
)

g1, g2, g3 = st.columns(3)

with g1:
    st.image(BIRD_IMAGE, use_container_width=True)
    st.markdown("### 🐦 Birds")
    st.caption("Explore the world of bird sounds and calls.")

with g2:
    st.image(FOREST_IMAGE, use_container_width=True)
    st.markdown("### 🌲 Forest")
    st.caption("Discover the atmosphere of natural environments.")

with g3:
    st.image(NATURE_IMAGE, use_container_width=True)
    st.markdown("### 🦌 Wildlife")
    st.caption("Listen to the diversity of environmental sounds.")


# ==================================================
# FOOTER
# ==================================================

st.markdown("<br>", unsafe_allow_html=True)
st.image(FOREST_IMAGE, use_container_width=True)


# ==============================
# CLEAN FOOTER
# ==============================

st.markdown("---")

st.image(
    FOREST_IMAGE,
    use_container_width=True
)

st.markdown(" ")

footer1, footer2, footer3 = st.columns([1, 2, 1])

with footer1:
    st.markdown("### 🌿 Environmental AI")

with footer2:
    st.markdown(
        "### Environmental Sound Intelligence"
    )
    st.caption(
        "Understanding our world through sound and Artificial Intelligence."
    )
    st.caption(
        "Powered by AST Deep Learning · ESC-50 Dataset · PyTorch"
    )

with footer3:
    st.markdown("### 🎧 50 Classes")
    st.caption("Audio Classification")

st.markdown("---")

st.caption(
    "Academic Deep Learning Project | Built with Python and Streamlit"
)

