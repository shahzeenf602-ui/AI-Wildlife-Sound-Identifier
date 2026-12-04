
import os
import json
import time
import tempfile

import streamlit as st
import librosa
import numpy as np
import torch

from transformers import ASTFeatureExtractor, ASTForAudioClassification


# -----------------------------
# APP CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="AI Wildlife Sound Identifier",
    page_icon="🐾",
    layout="centered"
)

st.title("🐾 AI Wildlife Sound Identifier")

st.write(
    "Upload an audio recording to identify "
    "the animal or environmental sound using AI."
)

# Hugging Face model repository
MODEL_ID = st.secrets["HF_MODEL_ID"]


# -----------------------------
# LOAD MODEL
# -----------------------------

@st.cache_resource
def load_ast_model():

    processor = ASTFeatureExtractor.from_pretrained(
        MODEL_ID
    )

    ast_model = ASTForAudioClassification.from_pretrained(
        MODEL_ID
    )

    ast_model.eval()

    with open(
        "labels.json",
        "w"
    ) as f:
        json.dump([], f)

    from huggingface_hub import hf_hub_download

    labels_path = hf_hub_download(
        repo_id=MODEL_ID,
        filename="labels.json"
    )

    with open(labels_path, "r") as f:
        labels = json.load(f)

    return processor, ast_model, labels


# -----------------------------
# PREDICTION
# -----------------------------

def predict_audio(audio_path, processor, ast_model, labels):

    audio, sr = librosa.load(
        audio_path,
        sr=16000,
        mono=True
    )

    inputs = processor(
        audio,
        sampling_rate=16000,
        return_tensors="pt"
    )

    with torch.no_grad():

        outputs = ast_model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

    predicted_index = int(
        torch.argmax(probabilities).item()
    )

    confidence = float(
        probabilities[predicted_index].item()
    )

    predicted_label = labels[predicted_index]

    top_indices = torch.topk(
        probabilities,
        k=5
    ).indices.tolist()

    top_predictions = []

    for index in top_indices:

        top_predictions.append({
            "Sound": labels[index],
            "Confidence": round(
                float(probabilities[index]) * 100,
                2
            )
        })

    return predicted_label, confidence, top_predictions


# -----------------------------
# FILE UPLOAD
# -----------------------------

uploaded_file = st.file_uploader(
    "Upload your audio file",
    type=["wav"]
)

if uploaded_file is not None:

    st.audio(
        uploaded_file,
        format="audio/wav"
    )

    if st.button("Identify Sound"):

        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp_audio:

            temp_audio.write(
                uploaded_file.getvalue()
            )

            audio_path = temp_audio.name

        try:

            with st.spinner("Analyzing audio..."):

                start_time = time.time()

                processor, ast_model, labels = load_ast_model()

                prediction, confidence, top_predictions = (
                    predict_audio(
                        audio_path,
                        processor,
                        ast_model,
                        labels
                    )
                )

                latency = time.time() - start_time

            st.success("Sound analysis completed!")

            st.subheader("Predicted Sound")

            st.header(f"🔊 {prediction}")

            st.metric(
                "Model Confidence",
                f"{confidence * 100:.2f}%"
            )

            if confidence < 0.50:
                st.warning(
                    "Low-confidence prediction. "
                    "Please treat this result as uncertain."
                )

            st.subheader("Top 5 Predictions")

            st.dataframe(
                top_predictions,
                use_container_width=True
            )

            st.caption(
                f"Inference time: {latency:.2f} seconds"
            )

        except Exception as e:

            st.error(
                f"Prediction failed: {str(e)}"
            )

        finally:

            if os.path.exists(audio_path):
                os.remove(audio_path)


st.divider()

st.caption(
    "Model: Fine-tuned Audio Spectrogram Transformer (AST) | "
    "Dataset: ESC-50 | 50 sound classes"
)
