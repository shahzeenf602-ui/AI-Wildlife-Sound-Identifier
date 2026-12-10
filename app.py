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
