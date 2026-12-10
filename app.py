import base64
import csv
import html
import io
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from transformers import ASTFeatureExtractor, ASTForAudioClassification


# ============================================================
# 1. PAGE CONFIGURATION & MODEL SETTINGS
# ============================================================

st.set_page_config(
    page_title="EchoSense AI | Wildlife & Environmental Sound Identifier",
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

PRIMARY_EMERALD = "#0F5C45"
DARK_EMERALD = "#073D30"
LIGHT_EMERALD = "#EAF2ED"
OFF_WHITE_BG = "#F7F8F5"
PURE_WHITE = "#FFFFFF"
TANGERINE = "#F28C28"
SOFT_GREY = "#E8EDE9"
DARK_TEXT = "#18372C"
SECONDARY_TEXT = "#718078"

ASSETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "images")

IMAGE_SOURCES = {
    "hero": (
        os.path.join(ASSETS_DIR, "hero_misty_forest.jpg"),
        "https://images.unsplash.com/photo-1448375240586-882707db888b?auto=format&fit=crop&w=1600&q=85",
    ),
    "wildlife": (
        os.path.join(ASSETS_DIR, "cat_wildlife_animals.jpg"),
        "https://images.unsplash.com/photo-1551717743-49959800b1f6?auto=format&fit=crop&w=1000&q=85",
    ),
    "birds": (
        os.path.join(ASSETS_DIR, "cat_birds_insects.jpg"),
        "https://images.unsplash.com/photo-1444464666168-49d633b86797?auto=format&fit=crop&w=1000&q=85",
    ),
    "nature": (
        os.path.join(ASSETS_DIR, "cat_nature_weather.jpg"),
        "https://images.unsplash.com/photo-1441974231531-c6227db76b6e?auto=format&fit=crop&w=1000&q=85",
    ),
    "human": (
        os.path.join(ASSETS_DIR, "cat_domestic_human.jpg"),
        "https://images.unsplash.com/photo-1513694203232-719a280e022f?auto=format&fit=crop&w=1000&q=85",
    ),
    "domestic": (
        os.path.join(ASSETS_DIR, "cat_domestic_human.jpg"),
        "https://images.unsplash.com/photo-1513694203232-719a280e022f?auto=format&fit=crop&w=1000&q=85",
    ),
    "urban": (
        os.path.join(ASSETS_DIR, "cat_urban_acoustic.jpg"),
        "https://images.unsplash.com/photo-1449824913935-59a10b8d2000?auto=format&fit=crop&w=1000&q=85",
    ),
}


# ============================================================
# 2. AUTHENTIC ESC-50 TAXONOMY (50 OFFICIAL CLASSES)
# ============================================================

ESC50_GROUPS: List[Dict[str, object]] = [
    {
        "group": "Animals",
        "image_key": "wildlife",
        "summary": "Terrestrial mammals, amphibians, farm animals, birds, and insects from wildlife and rural habitats.",
        "classes": {
            "dog": "Distinctive barking, growling, and vocalizations of domestic or outdoor dogs.",
            "rooster": "High-energy dawn crowing and sharp harmonic calls.",
            "pig": "Low-frequency grunts, snorts, and squeals in farm environments.",
            "cow": "Deep resonant mooing and lowing across open pastures.",
            "frog": "Rhythmic croaking and pond calls typical of wetland ecosystems.",
            "cat": "Meowing, purring, and feline vocal harmonics.",
            "hen": "Clucking and rapid poultry chatter.",
            "insects": "High-frequency wing buzzing and stridulation patterns.",
            "sheep": "Bleating vocalizations in open grazing landscapes.",
            "crow": "Sharp, raspy cawing calls common in woodland and urban canopies.",
        },
    },
    {
        "group": "Natural Soundscapes & Water",
        "image_key": "nature",
        "summary": "Atmospheric weather events, forest acoustics, water dynamics, and natural outdoor textures.",
        "classes": {
            "rain": "Broadband steady rainfall pattering on foliage and natural surfaces.",
            "sea_waves": "Low-frequency rolling surf swells and rhythmic coastal wash.",
            "crackling_fire": "Sharp transient pops and warm broadband combustion noise.",
            "crickets": "Pulsed high-frequency nocturnal stridulation choruses.",
            "chirping_birds": "Melodic multi-pitch songbird calls in woodland habitats.",
            "water_drops": "Discrete resonant droplets striking water or stone surfaces.",
            "wind": "Turbulent rushing airflow sweeping across open terrain and leaves.",
            "pouring_water": "Continuous turbulent liquid stream and rising pitch resonance.",
            "toilet_flush": "Rushing water vortex and rapid drainage acoustic signature.",
            "thunderstorm": "Deep sub-bass thunder rumbles paired with heavy atmospheric rain.",
        },
    },
    {
        "group": "Human Non-Speech",
        "image_key": "human",
        "summary": "Expressive non-verbal human acoustic events, movement footsteps, and breathing patterns.",
        "classes": {
            "crying_baby": "Harmonic infant wailing with rhythmic intensity modulation.",
            "sneezing": "Sudden explosive broadband burst followed by brief decay.",
            "clapping": "Impulsive percussive hand strikes with crisp transient peaks.",
            "breathing": "Soft cyclic airflow modulation during inhalation and exhalation.",
            "coughing": "Short resonant bursts of expelled air and vocal tract vibration.",
            "footsteps": "Periodic impact transients on solid or outdoor ground surfaces.",
            "laughing": "Rhythmic voiced bursts with rising and falling harmonic contours.",
            "brushing_teeth": "High-frequency rhythmic friction and oral brushing texture.",
            "snoring": "Low-frequency oscillatory inhalation vibration during sleep.",
            "drinking_sipping": "Brief suction and liquid swallowing acoustic transients.",
        },
    },
    {
        "group": "Interior & Domestic",
        "image_key": "domestic",
        "summary": "Everyday household appliances, wooden structures, mechanical clocks, and indoor workspace sounds.",
        "classes": {
            "door_wood_knock": "Low-mid resonant wooden impact transients in rhythmic sets.",
            "mouse_click": "Ultra-short crisp mechanical switch actuation clicks.",
            "keyboard_typing": "Rapid irregular sequences of tactile keystroke impacts.",
            "door_wood_creaks": "Pitch-sweeping stick-slip wooden hinge friction.",
            "can_opening": "Metallic tab snap followed by brief pressurized fizz.",
            "washing_machine": "Steady low-frequency drum rotation and water agitation hum.",
            "vacuum_cleaner": "Continuous high-amplitude turbine whine and airflow suction.",
            "clock_alarm": "Periodic high-salience electronic or bell alert tones.",
            "clock_tick": "Steady, evenly spaced one-second mechanical escapement impulses.",
            "glass_breaking": "Sharp high-frequency shatter burst and cascading crystalline tinkles.",
        },
    },
    {
        "group": "Exterior & Urban",
        "image_key": "urban",
        "summary": "Transportation engines, emergency alerts, construction tools, and civic acoustic landmarks.",
        "classes": {
            "helicopter": "Periodic low-frequency rotor blade thumping and turbine whine.",
            "chainsaw": "Aggressive harmonic sawtooth roar from two-stroke timber cutting.",
            "siren": "Sweeping emergency modulation across mid-to-high frequency bands.",
            "car_horn": "Sustained dual-tone automotive warning blasts.",
            "engine": "Continuous combustion motor rumble with harmonic RPM shifts.",
            "train": "Rhythmic rail-joint clatter paired with heavy locomotive rumble.",
            "church_bells": "Rich inharmonic metallic bell strikes with long resonant decay.",
            "airplane": "Broadband jet propulsion roar sweeping smoothly across the spectrum.",
            "fireworks": "Sharp distant launches followed by booming percussive bursts.",
            "hand_saw": "Rhythmic back-and-forth serrated blade friction through timber.",
        },
    },
]

ESC50_DESCRIPTIONS: Dict[str, Tuple[str, str]] = {
    class_name: (group_data["group"], desc)  # type: ignore[misc]
    for group_data in ESC50_GROUPS
    for class_name, desc in group_data["classes"].items()  # type: ignore[union-attr]
}

DASHBOARD_EXPLORE_CATEGORIES = [
    {
        "title": "Wildlife & Animals",
        "image_key": "wildlife",
        "description": "Wild and domestic animal calls including frog, crow, dog, cat, cow, pig, and sheep.",
        "filter_group": "Animals",
    },
    {
        "title": "Birds & Insects",
        "image_key": "birds",
        "description": "Avian songs and insect acoustic textures such as chirping_birds, rooster, hen, crickets, and insects.",
        "filter_group": "Animals",
    },
    {
        "title": "Nature & Weather",
        "image_key": "nature",
        "description": "Rain, wind, thunderstorm, sea_waves, crackling_fire, water_drops, and pouring_water.",
        "filter_group": "Natural Soundscapes & Water",
    },
    {
        "title": "Human Sounds",
        "image_key": "human",
        "description": "Non-speech human acoustics including footsteps, clapping, laughing, breathing, and coughing.",
        "filter_group": "Human Non-Speech",
    },
    {
        "title": "Domestic Sounds",
        "image_key": "domestic",
        "description": "Indoor recordings such as keyboard_typing, clock_tick, vacuum_cleaner, and door_wood_knock.",
        "filter_group": "Interior & Domestic",
    },
    {
        "title": "Urban & Mechanical Sounds",
        "image_key": "urban",
        "description": "Exterior acoustic events including helicopter, train, siren, chainsaw, airplane, and church_bells.",
        "filter_group": "Exterior & Urban",
    },
]

NAVIGATION_PAGES = [
    ("Dashboard", "🌿"),
    ("Identify Sound", "🎙️"),
    ("Prediction History", "🗂️"),
    ("Sound Library", "🎧"),
    ("Model & Dataset", "🧠"),
    ("About Project", "📘"),
]


# ============================================================
# 3. IMAGE & FORMATTING HELPERS
# ============================================================

def resolve_image_source(image_key: str) -> str:
    local_path, fallback_url = IMAGE_SOURCES[image_key]
    if os.path.exists(local_path):
        return local_path
    return fallback_url


def get_image_data_uri(image_key: str) -> str:
    """Return a base64 data URI for local images or fallback URL for CSS hero banners."""
    local_path, fallback_url = IMAGE_SOURCES[image_key]
    if os.path.exists(local_path):
        with open(local_path, "rb") as img_file:
            encoded = base64.b64encode(img_file.read()).decode("utf-8")
        return f"data:image/jpeg;base64,{encoded}"
    return fallback_url


def format_label(raw_label: str) -> str:
    return raw_label.replace("_", " ").title()


def format_file_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    return f"{num_bytes / 1024:.1f} KB"


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f} s"
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins}m {secs:.1f}s"


# ============================================================
# 4. DESIGN SYSTEM & CUSTOM CSS
# ============================================================

def inject_custom_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@500;600;700;800&family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&display=swap');

        :root {{
            --emerald: {PRIMARY_EMERALD};
            --dark-emerald: {DARK_EMERALD};
            --light-emerald: {LIGHT_EMERALD};
            --off-white: {OFF_WHITE_BG};
            --pure-white: {PURE_WHITE};
            --tangerine: {TANGERINE};
            --soft-grey: {SOFT_GREY};
            --dark-text: {DARK_TEXT};
            --secondary-text: {SECONDARY_TEXT};
        }}

        html, body, .stApp {{
            background-color: {OFF_WHITE_BG};
            color: {DARK_TEXT};
            font-family: 'DM Sans', sans-serif;
        }}

        h1, h2, h3, h4 {{
            font-family: 'Outfit', sans-serif;
            color: {DARK_TEXT};
            letter-spacing: -0.02em;
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        .block-container {{
            max-width: 1280px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }}

        /* ---------------- SIDEBAR (DARK EMERALD) ---------------- */
        [data-testid="stSidebar"] {{
            background-color: {DARK_EMERALD};
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }}

        [data-testid="stSidebar"] * {{
            color: {PURE_WHITE};
        }}

        [data-testid="stSidebar"] .stButton > button {{
            width: 100%;
            text-align: left;
            justify-content: flex-start;
            background: transparent;
            color: rgba(255, 255, 255, 0.84);
            border: 1px solid transparent;
            border-radius: 10px;
            padding: 0.65rem 0.9rem;
            font-family: 'DM Sans', sans-serif;
            font-weight: 500;
            font-size: 0.94rem;
            transition: background-color 0.18s ease, color 0.18s ease;
            margin-bottom: 0.2rem;
        }}

        [data-testid="stSidebar"] .stButton > button:hover {{
            background-color: rgba(255, 255, 255, 0.10);
            color: {PURE_WHITE};
            border-color: rgba(255, 255, 255, 0.12);
        }}

        [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background-color: {PRIMARY_EMERALD};
            color: {PURE_WHITE};
            border: 1px solid rgba(242, 140, 40, 0.55);
            box-shadow: inset 4px 0 0 {TANGERINE};
            font-weight: 700;
        }}

        .sidebar-brand-box {{
            padding: 0.5rem 0.25rem 1.25rem 0.25rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.12);
            margin-bottom: 1.15rem;
        }}

        .sidebar-brand-title {{
            font-family: 'Outfit', sans-serif;
            font-size: 1.4rem;
            font-weight: 800;
            color: {PURE_WHITE};
            line-height: 1.15;
            margin: 0;
        }}

        .sidebar-brand-sub {{
            font-size: 0.68rem;
            letter-spacing: 0.16em;
            color: {TANGERINE};
            font-weight: 700;
            text-transform: uppercase;
            margin-top: 0.3rem;
        }}

        .sidebar-section-label {{
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.14em;
            color: rgba(234, 242, 237, 0.62);
            font-weight: 700;
            margin: 0.75rem 0 0.5rem 0.25rem;
        }}

        .sidebar-model-box {{
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 12px;
            padding: 0.9rem;
            margin-top: 1.5rem;
        }}

        .sidebar-model-title {{
            font-size: 0.72rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: {TANGERINE};
            font-weight: 700;
            margin-bottom: 0.45rem;
        }}

        .sidebar-model-row {{
            font-size: 0.8rem;
            color: rgba(255, 255, 255, 0.86);
            line-height: 1.5;
            word-break: break-word;
        }}

        /* ---------------- MAIN TOP HEADER ---------------- */
        .top-workspace-bar {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            padding: 0.25rem 0 1.1rem 0;
            border-bottom: 1px solid {SOFT_GREY};
            margin-bottom: 1.5rem;
        }}

        .top-brand-name {{
            font-family: 'Outfit', sans-serif;
            font-size: 1.35rem;
            font-weight: 800;
            color: {PRIMARY_EMERALD};
            line-height: 1.1;
        }}

        .top-brand-sub {{
            font-size: 0.78rem;
            color: {SECONDARY_TEXT};
            letter-spacing: 0.08em;
            text-transform: uppercase;
            font-weight: 600;
            margin-top: 0.15rem;
        }}

        .workspace-status-chip {{
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            background: {PURE_WHITE};
            border: 1px solid {SOFT_GREY};
            border-radius: 999px;
            padding: 0.42rem 0.95rem;
            font-size: 0.82rem;
            font-weight: 600;
            color: {PRIMARY_EMERALD};
        }}

        .status-dot-orange {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: {TANGERINE};
            display: inline-block;
        }}

        /* ---------------- HERO BANNER ---------------- */
        .hero-banner {{
            position: relative;
            border-radius: 20px;
            overflow: hidden;
            background-color: {DARK_EMERALD};
            background-size: cover;
            background-position: center;
            min-height: 360px;
            padding: 3rem 2.75rem;
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-shadow: 0 14px 36px rgba(7, 61, 48, 0.14);
            margin-bottom: 1.5rem;
        }}

        .hero-overlay {{
            position: absolute;
            inset: 0;
            background: linear-gradient(
                105deg,
                rgba(7, 61, 48, 0.94) 0%,
                rgba(15, 92, 69, 0.84) 55%,
                rgba(7, 61, 48, 0.58) 100%
            );
            z-index: 1;
        }}

        .hero-content {{
            position: relative;
            z-index: 2;
            max-width: 680px;
        }}

        .hero-badges-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
            margin-bottom: 1.15rem;
        }}

        .hero-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.24);
            color: {PURE_WHITE};
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            padding: 0.35rem 0.85rem;
            border-radius: 8px;
        }}

        .hero-badge-accent {{
            color: {TANGERINE};
            font-weight: 800;
        }}

        .hero-heading {{
            font-family: 'Outfit', sans-serif;
            font-size: clamp(2.1rem, 4vw, 3.25rem);
            font-weight: 800;
            line-height: 1.08;
            color: {PURE_WHITE};
            margin: 0 0 1rem 0;
        }}

        .hero-heading span {{
            color: {TANGERINE};
        }}

        .hero-description {{
            font-size: 1.05rem;
            line-height: 1.65;
            color: rgba(255, 255, 255, 0.9);
            margin: 0;
            max-width: 590px;
        }}

        /* ---------------- PRIMARY & SECONDARY BUTTONS ---------------- */
        .block-container div.stButton > button[kind="primary"] {{
            background-color: {TANGERINE};
            color: {PURE_WHITE};
            border: none;
            border-radius: 10px;
            padding: 0.68rem 1.4rem;
            font-weight: 700;
            font-size: 0.96rem;
            min-height: 46px;
            box-shadow: 0 4px 12px rgba(242, 140, 40, 0.26);
            transition: background-color 0.18s ease, transform 0.18s ease;
        }}

        .block-container div.stButton > button[kind="primary"]:hover {{
            background-color: #DC7B1B;
            color: {PURE_WHITE};
            transform: translateY(-1px);
        }}

        .block-container div.stButton > button[kind="secondary"] {{
            background-color: {PURE_WHITE};
            color: {PRIMARY_EMERALD};
            border: 1px solid {SOFT_GREY};
            border-radius: 10px;
            padding: 0.62rem 1.15rem;
            font-weight: 600;
            font-size: 0.92rem;
            min-height: 44px;
            transition: border-color 0.18s ease, background-color 0.18s ease;
        }}

        .block-container div.stButton > button[kind="secondary"]:hover {{
            background-color: {LIGHT_EMERALD};
            border-color: {PRIMARY_EMERALD};
            color: {DARK_EMERALD};
        }}

        /* ---------------- CARDS & STAT GRIDS ---------------- */
        .stat-card {{
            background: {PURE_WHITE};
            border: 1px solid {SOFT_GREY};
            border-radius: 16px;
            padding: 1.25rem 1.35rem;
            height: 100%;
            box-shadow: 0 2px 10px rgba(24, 55, 44, 0.03);
        }}

        .stat-card-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.7rem;
        }}

        .stat-icon-box {{
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: {LIGHT_EMERALD};
            color: {PRIMARY_EMERALD};
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 1.05rem;
        }}

        .stat-accent-bar {{
            width: 24px;
            height: 4px;
            border-radius: 4px;
            background: {TANGERINE};
        }}

        .stat-number {{
            font-family: 'Outfit', sans-serif;
            font-size: 1.85rem;
            font-weight: 800;
            color: {PRIMARY_EMERALD};
            line-height: 1.1;
            font-variant-numeric: tabular-nums;
        }}

        .stat-label {{
            font-size: 0.86rem;
            color: {SECONDARY_TEXT};
            font-weight: 600;
            margin-top: 0.3rem;
        }}

        .section-header {{
            margin-top: 2rem;
            margin-bottom: 1rem;
        }}

        .section-title {{
            font-family: 'Outfit', sans-serif;
            font-size: 1.55rem;
            font-weight: 700;
            color: {DARK_TEXT};
            margin: 0;
        }}

        .section-subtitle {{
            font-size: 0.95rem;
            color: {SECONDARY_TEXT};
            margin-top: 0.25rem;
        }}

        .white-card {{
            background: {PURE_WHITE};
            border: 1px solid {SOFT_GREY};
            border-radius: 16px;
            padding: 1.4rem;
            box-shadow: 0 2px 10px rgba(24, 55, 44, 0.03);
            margin-bottom: 1rem;
        }}

        .light-emerald-card {{
            background: {LIGHT_EMERALD};
            border: 1px solid #D5E5DC;
            border-radius: 16px;
            padding: 1.35rem;
            margin-bottom: 1rem;
        }}

        .category-card {{
            background: {PURE_WHITE};
            border: 1px solid {SOFT_GREY};
            border-radius: 16px;
            overflow: hidden;
            height: 100%;
            box-shadow: 0 2px 10px rgba(24, 55, 44, 0.03);
            margin-bottom: 0.75rem;
        }}

        .category-card-body {{
            padding: 1.05rem 1.15rem 1.2rem 1.15rem;
        }}

        .category-card-title {{
            font-family: 'Outfit', sans-serif;
            font-size: 1.1rem;
            font-weight: 700;
            color: {PRIMARY_EMERALD};
            margin-bottom: 0.35rem;
        }}

        .category-card-desc {{
            font-size: 0.87rem;
            color: {SECONDARY_TEXT};
            line-height: 1.55;
        }}

        /* ---------------- FILE UPLOADER ---------------- */
        div[data-testid="stFileUploader"] {{
            background-color: {PURE_WHITE};
            border: 2px dashed {PRIMARY_EMERALD};
            border-radius: 16px;
            padding: 1.25rem;
        }}

        div[data-testid="stFileUploader"] section {{
            background-color: transparent;
        }}

        /* ---------------- RESULT HERO CARD ---------------- */
        .prediction-hero-card {{
            background: linear-gradient(135deg, {DARK_EMERALD} 0%, {PRIMARY_EMERALD} 100%);
            border-radius: 20px;
            padding: 2rem 2.2rem;
            color: {PURE_WHITE};
            margin: 1.25rem 0;
            box-shadow: 0 14px 34px rgba(7, 61, 48, 0.16);
        }}

        .prediction-hero-top {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1.5rem;
            margin-bottom: 1.25rem;
        }}

        .prediction-kicker {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.14em;
            color: {TANGERINE};
            font-weight: 700;
            margin-bottom: 0.4rem;
        }}

        .prediction-class-name {{
            font-family: 'Outfit', sans-serif;
            font-size: clamp(2.1rem, 4vw, 3.1rem);
            font-weight: 800;
            color: {PURE_WHITE};
            line-height: 1.08;
            margin: 0;
        }}

        .prediction-score-spotlight {{
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(242, 140, 40, 0.45);
            border-radius: 16px;
            padding: 0.85rem 1.35rem;
            text-align: right;
        }}

        .prediction-score-label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: rgba(234, 242, 237, 0.82);
            font-weight: 700;
        }}

        .prediction-score-big {{
            font-family: 'JetBrains Mono', monospace;
            font-size: clamp(1.9rem, 3vw, 2.5rem);
            font-weight: 700;
            color: {TANGERINE};
            line-height: 1.15;
            margin-top: 0.15rem;
        }}

        .prediction-meta-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
            gap: 1rem;
            padding-top: 1rem;
            border-top: 1px solid rgba(255, 255, 255, 0.16);
        }}

        .prediction-meta-label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: rgba(234, 242, 237, 0.74);
            font-weight: 600;
        }}

        .prediction-meta-value {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.98rem;
            font-weight: 600;
            color: {PURE_WHITE};
            margin-top: 0.18rem;
            word-break: break-word;
        }}

        /* ---------------- RANKING BARS (TOP 5 & ALL 50) ---------------- */
        .rank-row {{
            background: {PURE_WHITE};
            border: 1px solid {SOFT_GREY};
            border-radius: 12px;
            padding: 0.85rem 1.05rem;
            margin-bottom: 0.55rem;
        }}

        .rank-row.first {{
            border-color: {PRIMARY_EMERALD};
            background: #F4FAF7;
        }}

        .rank-row-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 0.42rem;
        }}

        .rank-name {{
            font-weight: 700;
            color: {DARK_TEXT};
            font-size: 0.96rem;
        }}

        .rank-num {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.82rem;
            font-weight: 700;
            color: {TANGERINE};
            margin-right: 0.45rem;
        }}

        .rank-row.first .rank-num {{
            color: {PRIMARY_EMERALD};
        }}

        .rank-score {{
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            color: {TANGERINE};
            font-size: 0.92rem;
            font-variant-numeric: tabular-nums;
        }}

        .rank-row.first .rank-score {{
            color: {PRIMARY_EMERALD};
        }}

        .rank-bar-track {{
            width: 100%;
            height: 8px;
            border-radius: 999px;
            background: {LIGHT_EMERALD};
            overflow: hidden;
        }}

        .rank-bar-fill {{
            height: 100%;
            border-radius: 999px;
            background: {TANGERINE};
        }}

        .rank-bar-fill.lead {{
            background: {PRIMARY_EMERALD};
        }}

        /* ---------------- PIPELINE STEPS & LIBRARY ---------------- */
        .pipeline-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            gap: 0.75rem;
            margin: 1rem 0 1.5rem 0;
        }}

        .pipeline-step {{
            background: {PURE_WHITE};
            border: 1px solid {SOFT_GREY};
            border-radius: 14px;
            padding: 1rem;
        }}

        .pipeline-step-num {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            font-weight: 600;
            color: {TANGERINE};
            margin-bottom: 0.35rem;
        }}

        .pipeline-step-title {{
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
            font-size: 0.98rem;
            color: {PRIMARY_EMERALD};
            margin-bottom: 0.25rem;
        }}

        .pipeline-step-desc {{
            font-size: 0.8rem;
            color: {SECONDARY_TEXT};
            line-height: 1.45;
        }}

        .library-item {{
            background: {PURE_WHITE};
            border: 1px solid {SOFT_GREY};
            border-radius: 14px;
            padding: 1rem 1.1rem;
            height: 100%;
            margin-bottom: 0.75rem;
        }}

        .library-item-group {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {TANGERINE};
            font-weight: 700;
            margin-bottom: 0.25rem;
        }}

        .library-item-title {{
            font-family: 'Outfit', sans-serif;
            font-size: 1.05rem;
            font-weight: 700;
            color: {PRIMARY_EMERALD};
            margin-bottom: 0.3rem;
        }}

        .library-item-desc {{
            font-size: 0.84rem;
            color: {SECONDARY_TEXT};
            line-height: 1.5;
        }}

        [data-testid="stMetric"] {{
            background-color: {PURE_WHITE};
            border: 1px solid {SOFT_GREY};
            border-radius: 14px;
            padding: 1rem 1.15rem;
        }}

        [data-testid="stMetricLabel"] {{
            color: {SECONDARY_TEXT};
            font-weight: 600;
        }}

        [data-testid="stMetricValue"] {{
            color: {PRIMARY_EMERALD};
            font-family: 'Outfit', sans-serif;
        }}

        [data-testid="stImage"] img {{
            border-radius: 14px;
        }}

        .app-footer {{
            margin-top: 3rem;
            padding: 1.4rem 1.6rem;
            background: {PURE_WHITE};
            border: 1px solid {SOFT_GREY};
            border-radius: 16px;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            font-size: 0.85rem;
            color: {SECONDARY_TEXT};
        }}

        .app-footer strong {{
            color: {PRIMARY_EMERALD};
            font-family: 'Outfit', sans-serif;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 5. SESSION STATE & VERIFIED AST MODEL PIPELINE
# ============================================================

def init_session_state() -> None:
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Dashboard"
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []
    if "latest_result" not in st.session_state:
        st.session_state.latest_result = None
    if "confirm_clear_history" not in st.session_state:
        st.session_state.confirm_clear_history = False
    if "library_group_filter" not in st.session_state:
        st.session_state.library_group_filter = "All Groups"


@st.cache_resource(show_spinner=False)
def load_model(model_id: str):
    """Load AST feature extractor, model weights, and index-verified ESC-50 labels."""
    processor = ASTFeatureExtractor.from_pretrained(model_id)
    model = ASTForAudioClassification.from_pretrained(model_id)
    model.to("cpu")
    model.eval()

    num_labels = int(model.config.num_labels)
    if num_labels != 50:
        raise ValueError(
            f"Expected an ESC-50 model with 50 outputs, but found {num_labels}."
        )

    expected_sr = int(getattr(processor, "sampling_rate", SAMPLE_RATE))
    if expected_sr != SAMPLE_RATE:
        raise ValueError(
            f"Model processor expects {expected_sr} Hz audio, expected {SAMPLE_RATE} Hz."
        )

    # Authoritative index-to-label mapping directly from model.config.id2label (never sorted).
    config_labels = [
        str(
            model.config.id2label.get(
                i,
                model.config.id2label.get(str(i), f"class_{i}"),
            )
        )
        for i in range(num_labels)
    ]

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

    if len(saved_labels) != num_labels:
        raise ValueError(
            f"labels.json contains {len(saved_labels)} labels, "
            f"but the model outputs {num_labels} classes."
        )

    normalized_saved = [x.strip().lower() for x in saved_labels]
    normalized_config = [x.strip().lower() for x in config_labels]
    if normalized_saved != normalized_config:
        raise ValueError(
            "The order in labels.json does not match model.config.id2label. "
            "Refusing to map labels with mismatched class indices."
        )

    # Preserve exact model.config.id2label order for inference indexing.
    return processor, model, config_labels


def preprocess_audio(uploaded_file) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Decode uploaded audio, extract genuine channel/sample-rate metadata,
    convert to mono 16 kHz float32, and validate waveform integrity.
    """
    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes:
        raise ValueError("The uploaded audio file is empty.")

    original_sr: Optional[int] = None
    original_channels: Optional[int] = None

    try:
        info = sf.info(io.BytesIO(raw_bytes))
        original_sr = int(info.samplerate)
        original_channels = int(info.channels)
    except Exception:
        pass

    if original_sr is None or original_channels is None:
        raw_audio, detected_sr = librosa.load(
            io.BytesIO(raw_bytes),
            sr=None,
            mono=False,
        )
        raw_arr = np.asarray(raw_audio, dtype=np.float32)
        if raw_arr.size == 0:
            raise ValueError("The uploaded audio file could not be decoded.")
        original_sr = int(detected_sr)
        original_channels = 1 if raw_arr.ndim == 1 else int(raw_arr.shape[0])
        if raw_arr.ndim > 1:
            mono_audio = librosa.to_mono(raw_arr)
        else:
            mono_audio = raw_arr
        if original_sr != SAMPLE_RATE:
            audio = librosa.resample(mono_audio, orig_sr=original_sr, target_sr=SAMPLE_RATE)
        else:
            audio = mono_audio
    else:
        audio, _ = librosa.load(
            io.BytesIO(raw_bytes),
            sr=SAMPLE_RATE,
            mono=True,
        )

    audio = np.asarray(audio, dtype=np.float32)

    if audio.size == 0:
        raise ValueError("The uploaded audio file is empty or could not be decoded.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("The decoded audio contains invalid numeric (NaN/Inf) values.")

    peak_amplitude = float(np.max(np.abs(audio)))
    rms_amplitude = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))

    if peak_amplitude == 0.0 or rms_amplitude == 0.0:
        raise ValueError(
            "The uploaded audio contains only silence (zero amplitude) and cannot be classified."
        )

    duration_sec = float(len(audio)) / float(SAMPLE_RATE)
    if duration_sec < MIN_FINAL_CHUNK_SECONDS:
        raise ValueError(
            f"Audio is too short ({duration_sec:.2f}s). Please upload at least {MIN_FINAL_CHUNK_SECONDS:.1f} second of audio."
        )

    audio_meta = {
        "original_sample_rate": int(original_sr),
        "model_sample_rate": int(SAMPLE_RATE),
        "original_channels": int(original_channels),
        "duration_sec": duration_sec,
        "peak_amplitude": peak_amplitude,
        "rms_amplitude": rms_amplitude,
    }
    return audio, audio_meta


def load_uploaded_audio(uploaded_file) -> np.ndarray:
    """Backwards-compatible helper returning only the 16 kHz mono float32 waveform."""
    audio, _ = preprocess_audio(uploaded_file)
    return audio


def split_audio_into_chunks(audio: np.ndarray) -> List[Tuple[np.ndarray, float, float]]:
    """
    Split audio into 5-second windows, returning (chunk_waveform, start_sec, end_sec).
    Trailing fragments >= 1.0s are zero-padded to 5.0s for consistent AST processing.
    """
    chunks: List[Tuple[np.ndarray, float, float]] = []

    for start in range(0, len(audio), CHUNK_SIZE):
        raw_chunk = audio[start:start + CHUNK_SIZE]
        if len(raw_chunk) < int(SAMPLE_RATE * MIN_FINAL_CHUNK_SECONDS):
            continue

        start_sec = float(start) / float(SAMPLE_RATE)
        end_sec = float(start + len(raw_chunk)) / float(SAMPLE_RATE)

        if len(raw_chunk) < CHUNK_SIZE:
            padded_chunk = np.pad(
                raw_chunk,
                (0, CHUNK_SIZE - len(raw_chunk)),
                mode="constant",
            )
        else:
            padded_chunk = raw_chunk

        chunks.append((padded_chunk.astype(np.float32), start_sec, end_sec))

    return chunks


def predict_sound(
    audio: np.ndarray,
    audio_processor,
    audio_model,
) -> Tuple[torch.Tensor, List[torch.Tensor], List[Tuple[np.ndarray, float, float]], Tuple[int, ...]]:
    """
    Run AST inference on each 5-second segment, verify tensor & logit shapes,
    compute per-segment softmax probability distributions, and aggregate
    by averaging segment probability distributions (never averaging logits/percentages).
    """
    chunk_items = split_audio_into_chunks(audio)
    if not chunk_items:
        raise ValueError(
            f"Audio is too short. Please upload at least {MIN_FINAL_CHUNK_SECONDS:.1f} second of audio."
        )

    expected_num_labels = int(audio_model.config.num_labels)
    expected_max_len = int(getattr(audio_processor, "max_length", 1024))
    expected_mel_bins = int(getattr(audio_processor, "num_mel_bins", 128))

    segment_probabilities: List[torch.Tensor] = []
    last_input_shape: Tuple[int, ...] = ()

    for chunk_wave, _, _ in chunk_items:
        inputs = audio_processor(
            chunk_wave,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        )

        input_values = inputs.get("input_values")
        if input_values is None or input_values.ndim != 3:
            raise ValueError(
                f"Unexpected AST input tensor shape: {None if input_values is None else tuple(input_values.shape)}"
            )
        if input_values.shape[1] != expected_max_len or input_values.shape[2] != expected_mel_bins:
            raise ValueError(
                f"AST feature dimensions {tuple(input_values.shape)} do not match expected "
                f"(batch, {expected_max_len}, {expected_mel_bins})."
            )
        last_input_shape = tuple(int(dim) for dim in input_values.shape)

        with torch.inference_mode():
            outputs = audio_model(**inputs)
            logits = outputs.logits

        if logits.ndim != 2 or logits.shape[1] != expected_num_labels:
            raise ValueError(
                f"Unexpected model output logit shape {tuple(logits.shape)}; expected (1, {expected_num_labels})."
            )
        if not torch.isfinite(logits).all():
            raise ValueError("Model inference produced non-finite logit values.")

        probabilities = torch.softmax(logits, dim=-1)[0].cpu()
        segment_probabilities.append(probabilities)

    # Aggregate segment-level softmax probability distributions cleanly by mean.
    average_probabilities = torch.stack(segment_probabilities, dim=0).mean(dim=0)

    return average_probabilities, segment_probabilities, chunk_items, last_input_shape


def predict_audio(audio, audio_processor, audio_model):
    """Backwards-compatible alias for predict_sound."""
    average_probabilities, segment_probabilities, chunk_items, _ = predict_sound(
        audio,
        audio_processor,
        audio_model,
    )
    chunks_only = [item[0] for item in chunk_items]
    return average_probabilities, segment_probabilities, chunks_only


# ============================================================
# 6. WAVEFORM, SPECTROGRAM & CHART BUILDERS
# ============================================================

def downsample_waveform_envelope(
    audio: np.ndarray,
    duration_sec: float,
    target_bins: int = 1200,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Preserve peaks accurately for long recordings using min/max envelope binning.
    Returns (time_axis, amplitude_values).
    """
    n_samples = len(audio)
    if n_samples <= target_bins * 2:
        time_axis = np.linspace(0.0, duration_sec, num=n_samples, dtype=np.float32)
        return time_axis, audio

    bin_size = max(1, n_samples // target_bins)
    usable = (n_samples // bin_size) * bin_size
    reshaped = audio[:usable].reshape(-1, bin_size)
    mins = reshaped.min(axis=1)
    maxs = reshaped.max(axis=1)

    interleaved = np.empty(mins.size * 2, dtype=np.float32)
    interleaved[0::2] = mins
    interleaved[1::2] = maxs
    time_axis = np.linspace(0.0, duration_sec, num=interleaved.size, dtype=np.float32)
    return time_axis, interleaved


def build_waveform_chart(
    time_axis: np.ndarray,
    waveform_vals: np.ndarray,
    duration_sec: float,
    segment_bounds: List[Tuple[float, float]],
    peak_amp: float,
) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=waveform_vals,
            mode="lines",
            name="Waveform",
            line=dict(color=PRIMARY_EMERALD, width=1.4),
            fill="tozeroy",
            fillcolor="rgba(15, 92, 69, 0.14)",
            hovertemplate="Time: %{x:.2f} s<br>Amplitude: %{y:.4f}<extra></extra>",
        )
    )

    # Subtle tangerine peak guides & 5-second segment markers
    fig.add_hline(
        y=peak_amp,
        line_dash="dot",
        line_color="rgba(242, 140, 40, 0.55)",
        line_width=1,
    )
    fig.add_hline(
        y=-peak_amp,
        line_dash="dot",
        line_color="rgba(242, 140, 40, 0.55)",
        line_width=1,
    )

    for idx, (seg_start, _) in enumerate(segment_bounds):
        if idx > 0:
            fig.add_vline(
                x=seg_start,
                line_dash="dash",
                line_color=TANGERINE,
                line_width=1.2,
                annotation_text=f"Seg {idx + 1}",
                annotation_position="top right",
                annotation_font=dict(color=TANGERINE, size=11, family="JetBrains Mono, monospace"),
            )

    y_bound = max(0.05, min(1.05, peak_amp * 1.18))
    fig.update_layout(
        paper_bgcolor=PURE_WHITE,
        plot_bgcolor=PURE_WHITE,
        margin=dict(l=20, r=20, t=26, b=34),
        height=290,
        xaxis=dict(
            title="Time (seconds)",
            range=[0.0, duration_sec],
            gridcolor=SOFT_GREY,
            zerolinecolor=SOFT_GREY,
            tickfont=dict(family="JetBrains Mono, monospace", size=11, color=SECONDARY_TEXT),
            title_font=dict(family="DM Sans, sans-serif", size=13, color=DARK_TEXT),
        ),
        yaxis=dict(
            title="Amplitude",
            range=[-y_bound, y_bound],
            gridcolor=SOFT_GREY,
            zerolinecolor="#CBD5CE",
            tickfont=dict(family="JetBrains Mono, monospace", size=11, color=SECONDARY_TEXT),
            title_font=dict(family="DM Sans, sans-serif", size=13, color=DARK_TEXT),
        ),
        showlegend=False,
    )
    return fig


def compute_mel_spectrogram_db(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a genuine log-mel spectrogram in decibels from the decoded audio."""
    mel_spec = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=1024,
        hop_length=320,
        n_mels=128,
        fmax=sample_rate // 2,
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    times = librosa.frames_to_time(np.arange(mel_db.shape[1]), sr=sample_rate, hop_length=320)
    freqs = librosa.mel_frequencies(n_mels=128, fmin=0.0, fmax=float(sample_rate // 2))
    return mel_db.astype(np.float32), times.astype(np.float32), freqs.astype(np.float32)


def build_spectrogram_chart(mel_db: np.ndarray, times: np.ndarray, freqs: np.ndarray) -> go.Figure:
    # Downsample time frames if recording is very long to keep browser rendering snappy
    if mel_db.shape[1] > 900:
        step = max(1, mel_db.shape[1] // 900)
        mel_db = mel_db[:, ::step]
        times = times[::step]

    colorscale = [
        [0.0, "#F7F8F5"],
        [0.25, "#CFE4D8"],
        [0.55, "#0F5C45"],
        [0.82, "#073D30"],
        [1.0, "#F28C28"],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=mel_db,
            x=times,
            y=freqs,
            colorscale=colorscale,
            colorbar=dict(
                title=dict(text="dB", font=dict(color=DARK_TEXT, size=12)),
                tickfont=dict(family="JetBrains Mono, monospace", size=11, color=SECONDARY_TEXT),
            ),
            hovertemplate="Time: %{x:.2f} s<br>Freq: %{y:.0f} Hz<br>Power: %{z:.1f} dB<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor=PURE_WHITE,
        plot_bgcolor=PURE_WHITE,
        margin=dict(l=20, r=20, t=20, b=32),
        height=310,
        xaxis=dict(
            title="Time (seconds)",
            tickfont=dict(family="JetBrains Mono, monospace", size=11, color=SECONDARY_TEXT),
            title_font=dict(family="DM Sans, sans-serif", size=13, color=DARK_TEXT),
        ),
        yaxis=dict(
            title="Frequency (Hz · Mel Scale)",
            tickfont=dict(family="JetBrains Mono, monospace", size=11, color=SECONDARY_TEXT),
            title_font=dict(family="DM Sans, sans-serif", size=13, color=DARK_TEXT),
        ),
    )
    return fig


def build_top5_chart(top_labels: List[str], top_scores_pct: List[float]) -> go.Figure:
    ordered_labels = list(reversed(top_labels))
    ordered_scores = list(reversed(top_scores_pct))
    # Emerald for the highest prediction (#1 at the top) and Tangerine for remaining bars (#2-#5)
    colors = [TANGERINE] * max(0, len(ordered_scores) - 1) + ([PRIMARY_EMERALD] if ordered_scores else [])

    fig = go.Figure(
        go.Bar(
            x=ordered_scores,
            y=ordered_labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{val:.2f}%" for val in ordered_scores],
            textposition="outside",
            textfont=dict(
                family="JetBrains Mono, monospace",
                size=12,
                color=DARK_TEXT,
            ),
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )

    max_score = max(ordered_scores) if ordered_scores else 100.0
    fig.update_layout(
        paper_bgcolor=PURE_WHITE,
        plot_bgcolor=PURE_WHITE,
        margin=dict(l=16, r=64, t=20, b=28),
        height=310,
        xaxis=dict(
            title="Model Softmax Score (%)",
            range=[0, min(115.0, max(20.0, max_score * 1.24))],
            gridcolor=SOFT_GREY,
            zerolinecolor=SOFT_GREY,
            tickfont=dict(family="DM Sans, sans-serif", color=SECONDARY_TEXT),
            title_font=dict(family="DM Sans, sans-serif", color=DARK_TEXT),
        ),
        yaxis=dict(
            tickfont=dict(family="Outfit, sans-serif", size=13, color=DARK_TEXT),
        ),
        font=dict(family="DM Sans, sans-serif", color=DARK_TEXT),
        showlegend=False,
    )
    return fig


def build_segment_timeline_chart(segment_rows: List[Dict[str, Any]]) -> go.Figure:
    x_labels = [f"Seg {row['Segment']}\n({row['Start (s)']}–{row['End (s)']}s)" for row in segment_rows]
    scores = [float(row["score_num"]) for row in segment_rows]
    classes = [str(row["Predicted Category"]) for row in segment_rows]

    # Color segments that match the top class in Tangerine, others in Emerald
    overall_top = classes[0] if classes else ""
    bar_colors = [TANGERINE if c == overall_top else PRIMARY_EMERALD for c in classes]

    fig = go.Figure(
        go.Bar(
            x=x_labels,
            y=scores,
            marker=dict(color=bar_colors),
            text=[f"{cls}<br>{sc:.1f}%" for cls, sc in zip(classes, scores)],
            textposition="outside",
            textfont=dict(family="DM Sans, sans-serif", size=11, color=DARK_TEXT),
            hovertemplate="<b>%{x}</b><br>Predicted: %{text}<extra></extra>",
        )
    )

    max_y = max(scores) if scores else 100.0
    fig.update_layout(
        paper_bgcolor=PURE_WHITE,
        plot_bgcolor=PURE_WHITE,
        margin=dict(l=20, r=20, t=28, b=34),
        height=300,
        xaxis=dict(
            title="5-Second Audio Segment Window",
            tickfont=dict(family="JetBrains Mono, monospace", size=11, color=DARK_TEXT),
            title_font=dict(family="DM Sans, sans-serif", size=13, color=DARK_TEXT),
        ),
        yaxis=dict(
            title="Segment Model Score (%)",
            range=[0, min(118.0, max(25.0, max_y * 1.25))],
            gridcolor=SOFT_GREY,
            zerolinecolor=SOFT_GREY,
            tickfont=dict(family="JetBrains Mono, monospace", size=11, color=SECONDARY_TEXT),
            title_font=dict(family="DM Sans, sans-serif", size=13, color=DARK_TEXT),
        ),
        showlegend=False,
    )
    return fig


# ============================================================
# 7. CSV REPORT BUILDERS (FULL & HISTORY)
# ============================================================

def build_full_prediction_report_csv(result: Dict[str, Any]) -> str:
    """
    Generate a comprehensive CSV report for a single prediction containing
    recording metadata, top prediction, Top-5, all 50 class scores, and segment predictions.
    """
    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["SECTION", "KEY / RANK", "CATEGORY", "VALUE / SCORE (%)", "DETAILS"])
    writer.writerow(["Recording", "Filename", "", result["filename"], f"Size: {result['file_size']}"])
    writer.writerow(["Recording", "Duration (s)", "", f"{float(result['duration_sec']):.3f}", f"Segments: {result['num_segments']}"])
    writer.writerow(["Recording", "Sample Rate (Hz)", "", result["model_sample_rate"], f"Original: {result['original_sample_rate']} Hz"])
    writer.writerow(["Recording", "Channels", "", result["original_channels"], "Converted to Mono 16 kHz float32"])
    writer.writerow(["Recording", "Peak Amplitude", "", f"{float(result['peak_amplitude']):.5f}", f"RMS: {float(result['rms_amplitude']):.5f}"])
    writer.writerow(["Overall Prediction", "Top Class", result["display_class"], f"{float(result['model_score']):.4f}", f"Raw key: {result['predicted_class']}"])
    writer.writerow(["Model", "Architecture", "", "ASTForAudioClassification", f"Classes: {len(result['all_50'])}"])

    writer.writerow([])
    writer.writerow(["TOP 5 PREDICTIONS", "Rank", "Category", "Model Softmax Score (%)", "ESC-50 Group"])
    for rank_idx, item in enumerate(result["top_5"], start=1):
        grp = ESC50_DESCRIPTIONS.get(item["raw_label"], ("ESC-50", ""))[0]
        writer.writerow(["Top 5", rank_idx, item["display_label"], f"{float(item['score']):.4f}", grp])

    writer.writerow([])
    writer.writerow(["SEGMENT PREDICTIONS", "Segment #", "Predicted Category", "Model Softmax Score (%)", "Window & Top 3 Matching Classes"])
    for seg in result["segments"]:
        details = f"{seg['Start (s)']:.2f}s - {seg['End (s)']:.2f}s | Top 3: {seg['Top 3 Matching Classes']}"
        writer.writerow(["Segment", seg["Segment"], seg["Predicted Category"], f"{float(seg['score_num']):.4f}", details])

    writer.writerow([])
    writer.writerow(["ALL 50 CLASS SCORES", "Rank", "Category", "Model Softmax Score (%)", "Raw Label Key"])
    for rank_idx, item in enumerate(result["all_50"], start=1):
        writer.writerow(["All 50", rank_idx, item["display_label"], f"{float(item['score']):.4f}", item["raw_label"]])

    return output.getvalue()


def history_to_csv(records: List[Dict[str, Any]]) -> str:
    output = io.StringIO()
    fieldnames = [
        "Timestamp",
        "Filename",
        "File Size",
        "Predicted Class",
        "Model Score (%)",
        "Duration (s)",
        "Sample Rate (Hz)",
        "Channels",
        "Segments",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for rec in records:
        writer.writerow(
            {
                "Timestamp": rec["timestamp"],
                "Filename": rec["filename"],
                "File Size": rec["file_size"],
                "Predicted Class": rec["display_class"],
                "Model Score (%)": f"{float(rec['model_score']):.2f}",
                "Duration (s)": f"{float(rec['duration_sec']):.2f}",
                "Sample Rate (Hz)": rec["original_sample_rate"],
                "Channels": rec["original_channels"],
                "Segments": rec["num_segments"],
            }
        )
    return output.getvalue()


# ============================================================
# 8. NAVIGATION, HEADER & FOOTER
# ============================================================

def navigate_to(page_name: str, group_filter: Optional[str] = None) -> None:
    st.session_state.active_page = page_name
    if group_filter is not None:
        st.session_state.library_group_filter = group_filter


def render_sidebar(model_id: str, num_classes: int) -> None:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand-box">
                <div class="sidebar-brand-title">EchoSense AI</div>
                <div class="sidebar-brand-sub">Wildlife Sound Intelligence</div>
            </div>
            <div class="sidebar-section-label">Workspace Navigation</div>
            """,
            unsafe_allow_html=True,
        )

        for page_name, icon in NAVIGATION_PAGES:
            is_active = st.session_state.active_page == page_name
            if st.button(
                f"{icon}  {page_name}",
                key=f"nav_{page_name.lower().replace(' ', '_').replace('&', 'and')}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.active_page = page_name
                st.rerun()

        st.markdown(
            f"""
            <div class="sidebar-model-box">
                <div class="sidebar-model-title">Model Configuration</div>
                <div class="sidebar-model-row">
                    <strong>Architecture:</strong> AST Transformer<br>
                    <strong>Dataset:</strong> ESC-50 ({num_classes} classes)<br>
                    <strong>Sample Rate:</strong> {SAMPLE_RATE:,} Hz Mono<br>
                    <strong>Repository:</strong><br>
                    <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #EAF2ED;">
                        {html.escape(model_id)}
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_top_header() -> None:
    st.markdown(
        """
        <div class="top-workspace-bar">
            <div>
                <div class="top-brand-name">EchoSense AI</div>
                <div class="top-brand-sub">Wildlife &amp; Environmental Sound Intelligence</div>
            </div>
            <div class="workspace-status-chip">
                <span class="status-dot-orange"></span>
                <span>AST Model Ready · 50 ESC-50 Classes</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        """
        <div class="app-footer">
            <div>
                <strong>EchoSense AI</strong> · Environmental Sound Intelligence Platform
            </div>
            <div>
                Audio Spectrogram Transformer (AST) · PyTorch · Hugging Face Transformers · ESC-50
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# 9. DASHBOARD PAGE
# ============================================================

def render_dashboard() -> None:
    hero_uri = get_image_data_uri("hero")

    st.markdown(
        f"""
        <div class="hero-banner" style="background-image: url('{hero_uri}');">
            <div class="hero-overlay"></div>
            <div class="hero-content">
                <div class="hero-badges-row">
                    <span class="hero-badge"><span class="hero-badge-accent">●</span> AST Deep Learning</span>
                    <span class="hero-badge"><span class="hero-badge-accent">●</span> ESC-50 Dataset</span>
                </div>
                <h1 class="hero-heading">Every Sound Tells a Story of <span>Nature.</span></h1>
                <p class="hero-description">
                    Explore the world through sound. Discover wildlife and environmental sounds
                    using the power of Artificial Intelligence and Deep Learning.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_col, _ = st.columns([1.2, 3.8])
    with cta_col:
        if st.button("Identify a Sound →", key="hero_cta_identify", type="primary", use_container_width=True):
            navigate_to("Identify Sound")
            st.rerun()

    st.markdown(
        """
        <div class="section-header">
            <h2 class="section-title">Platform &amp; Dataset Overview</h2>
            <p class="section-subtitle">Verified ESC-50 specifications and your active analysis session count.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    session_analyses = len(st.session_state.prediction_history)
    stat_items = [
        ("50", "Sound Categories", "🏷️"),
        ("2,000", "Audio Recordings", "🎵"),
        ("5 Seconds", "Original Clip Duration", "⏱️"),
        (str(session_analyses), "Your Analyses", "📊"),
    ]

    stat_cols = st.columns(4, gap="medium")
    for col, (value, label, icon) in zip(stat_cols, stat_items):
        with col:
            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="stat-card-top">
                        <span class="stat-icon-box">{icon}</span>
                        <span class="stat-accent-bar"></span>
                    </div>
                    <div class="stat-number">{html.escape(value)}</div>
                    <div class="stat-label">{html.escape(label)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="section-header">
            <h2 class="section-title">Explore Environmental Categories</h2>
            <p class="section-subtitle">Acoustic domains covered across the 50 official ESC-50 classes.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for row_start in range(0, len(DASHBOARD_EXPLORE_CATEGORIES), 3):
        row_items = DASHBOARD_EXPLORE_CATEGORIES[row_start:row_start + 3]
        cols = st.columns(3, gap="medium")
        for col, cat in zip(cols, row_items):
            with col:
                st.image(resolve_image_source(cat["image_key"]), use_container_width=True)
                st.markdown(
                    f"""
                    <div class="category-card">
                        <div class="category-card-body">
                            <div class="category-card-title">{html.escape(cat['title'])}</div>
                            <div class="category-card-desc">{html.escape(cat['description'])}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(
                    f"Browse {cat['title']}",
                    key=f"dash_cat_{cat['title'].lower().replace(' ', '_').replace('&', 'and')}",
                    type="secondary",
                    use_container_width=True,
                ):
                    navigate_to("Sound Library", group_filter=cat["filter_group"])
                    st.rerun()

    st.markdown(
        """
        <div class="section-header">
            <h2 class="section-title">Quick Actions</h2>
            <p class="section-subtitle">Jump directly to audio classification, session history, or architecture documentation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    qa_cols = st.columns(4, gap="medium")
    quick_actions = [
        ("Identify New Sound", "Upload WAV, MP3, FLAC, or OGG audio for AST classification.", "Identify Sound", "primary"),
        ("View Previous Predictions", "Inspect, search, or export results from this session.", "Prediction History", "secondary"),
        ("Explore Sound Categories", "Browse all 50 official ESC-50 environmental classes.", "Sound Library", "secondary"),
        ("Learn About AI Model", "Review the AST architecture and preprocessing pipeline.", "Model & Dataset", "secondary"),
    ]

    for col, (btn_label, desc, target_page, btn_type) in zip(qa_cols, quick_actions):
        with col:
            st.markdown(
                f"""
                <div class="white-card" style="min-height: 112px;">
                    <div style="font-family: 'Outfit', sans-serif; font-weight: 700; color: {PRIMARY_EMERALD}; margin-bottom: 0.35rem;">
                        {html.escape(btn_label)}
                    </div>
                    <div style="font-size: 0.85rem; color: {SECONDARY_TEXT}; line-height: 1.5;">
                        {html.escape(desc)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                btn_label,
                key=f"qa_{target_page.lower().replace(' ', '_').replace('&', 'and')}",
                type=btn_type,
                use_container_width=True,
            ):
                navigate_to(target_page)
                st.rerun()


# ============================================================
# 10. IDENTIFY SOUND & ADVANCED PREDICTION RESULT DASHBOARD
# ============================================================

def render_prediction_results(result: Dict[str, Any]) -> None:
    display_class = str(result["display_class"])
    raw_class = str(result["predicted_class"])
    confidence = float(result["model_score"])
    filename = str(result["filename"])
    duration_sec = float(result["duration_sec"])
    num_segments = int(result["num_segments"])
    orig_sr = int(result["original_sample_rate"])
    model_sr = int(result["model_sample_rate"])
    orig_channels = int(result["original_channels"])
    peak_amp = float(result["peak_amplitude"])
    rms_amp = float(result["rms_amplitude"])
    input_shape = result.get("input_tensor_shape", (1, 1024, 128))
    num_classes = len(result["all_50"])

    group_name, class_desc = ESC50_DESCRIPTIONS.get(
        raw_class,
        ("ESC-50 Category", "Environmental sound class from the ESC-50 taxonomy."),
    )
    channel_label = "1 (Mono)" if orig_channels == 1 else f"{orig_channels} (Converted to Mono)"

    st.markdown(
        """
        <div class="section-header">
            <h2 class="section-title">Sound Analysis Dashboard</h2>
            <p class="section-subtitle">Complete AST classification results, waveform, segment breakdown, timeline, spectrogram, and technical telemetry.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. FINAL PREDICTION RESULT CARD
    st.markdown(
        f"""
        <div class="prediction-hero-card">
            <div class="prediction-hero-top">
                <div>
                    <div class="prediction-kicker">FINAL PREDICTION · {html.escape(group_name)}</div>
                    <h2 class="prediction-class-name">{html.escape(display_class)}</h2>
                    <div style="margin-top: 0.65rem; font-size: 0.98rem; color: rgba(255,255,255,0.92); line-height: 1.55;">
                        <strong>Estimated matching class:</strong> {html.escape(display_class)}<br>
                        <strong>Model score:</strong> <span style="color: {TANGERINE}; font-family: 'JetBrains Mono', monospace; font-weight: 700;">{confidence:.2f}%</span>
                    </div>
                </div>
                <div class="prediction-score-spotlight">
                    <div class="prediction-score-label">Overall Model Score</div>
                    <div class="prediction-score-big">{confidence:.2f}%</div>
                </div>
            </div>
            <div class="prediction-meta-grid">
                <div>
                    <div class="prediction-meta-label">Uploaded Audio File</div>
                    <div class="prediction-meta-value">{html.escape(filename)}</div>
                </div>
                <div>
                    <div class="prediction-meta-label">Audio Duration</div>
                    <div class="prediction-meta-value">{format_duration(duration_sec)}</div>
                </div>
                <div>
                    <div class="prediction-meta-label">Analyzed Segments</div>
                    <div class="prediction-meta-value">{num_segments} (5s window)</div>
                </div>
                <div>
                    <div class="prediction-meta-label">Aggregation Method</div>
                    <div class="prediction-meta-value">Mean Softmax Prob.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. TOP FIVE PREDICTIONS
    st.markdown("### Top 5 Predictions")
    st.caption("Ranked highest to lowest across all 50 ESC-50 classes (Emerald = top prediction, Tangerine = runner-up predictions).")

    top5_list = result["top_5"]
    left_col, right_col = st.columns([1.05, 1.1], gap="large")

    with left_col:
        for rank_idx, item in enumerate(top5_list, start=1):
            score_val = float(item["score"])
            raw_prob = float(item.get("raw_prob", score_val / 100.0))
            bar_width = max(1.0, min(100.0, score_val))
            first_cls = "first" if rank_idx == 1 else ""
            lead_fill = "lead" if rank_idx == 1 else ""
            st.markdown(
                f"""
                <div class="rank-row {first_cls}">
                    <div class="rank-row-header">
                        <span class="rank-name">
                            <span class="rank-num">#{rank_idx}</span>{html.escape(str(item['display_label']))}
                        </span>
                        <span class="rank-score">{score_val:.2f}% <span style="font-weight: 500; font-size: 0.78rem; color: {SECONDARY_TEXT};">({raw_prob:.4f})</span></span>
                    </div>
                    <div class="rank-bar-track">
                        <div class="rank-bar-fill {lead_fill}" style="width: {bar_width:.2f}%;"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right_col:
        chart_labels = [str(item["display_label"]) for item in top5_list]
        chart_scores = [float(item["score"]) for item in top5_list]
        st.plotly_chart(
            build_top5_chart(chart_labels, chart_scores),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    # 3. AUDIO WAVEFORM AND PLAYBACK
    st.markdown("### Audio Waveform & Playback")
    play_col, dur_col = st.columns([2.4, 0.8], gap="medium")
    with play_col:
        if result.get("audio_bytes"):
            st.audio(result["audio_bytes"])
    with dur_col:
        st.metric("Recording Duration", format_duration(duration_sec))

    st.plotly_chart(
        build_waveform_chart(
            result["waveform_time"],
            result["waveform_amp"],
            duration_sec,
            result["segment_bounds"],
            peak_amp,
        ),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    # 4. SEGMENT-WISE ANALYSIS
    st.markdown("### Segment-Wise Audio Analysis")
    st.caption(
        "Recordings are processed in consecutive 5-second windows (trailing fragments >= 1.0s are zero-padded). Individual segment predictions are preserved separately from the overall recording average."
    )
    segment_table_rows = [
        {
            "Segment": f"Segment {row['Segment']}",
            "Start Time (s)": f"{row['Start (s)']:.2f}",
            "End Time (s)": f"{row['End (s)']:.2f}",
            "Predicted Category": row["Predicted Category"],
            "Model Score": f"{float(row['score_num']):.2f}%",
            "Top 3 Matching Classes": row["Top 3 Matching Classes"],
        }
        for row in result["segments"]
    ]
    st.dataframe(segment_table_rows, use_container_width=True, hide_index=True)

    with st.expander(f"Inspect Detailed Segment Breakdown ({num_segments} segment{'s' if num_segments != 1 else ''})", expanded=False):
        for row in result["segments"]:
            st.markdown(
                f"**Segment {row['Segment']}** ({row['Start (s)']:.2f}s – {row['End (s)']:.2f}s) · "
                f"Predicted: **{row['Predicted Category']}** ({float(row['score_num']):.2f}%)"
            )
            for seg_rank, seg_match in enumerate(row["top_3_list"], start=1):
                m_score = float(seg_match["score"])
                lead_cls = "lead" if seg_rank == 1 else ""
                first_cls = "first" if seg_rank == 1 else ""
                st.markdown(
                    f"""
                    <div class="rank-row {first_cls}" style="padding: 0.5rem 0.85rem; margin-bottom: 0.35rem;">
                        <div class="rank-row-header" style="margin-bottom: 0.28rem;">
                            <span class="rank-name" style="font-size: 0.86rem;">
                                <span class="rank-num">#{seg_rank}</span>{html.escape(str(seg_match['display_label']))}
                            </span>
                            <span class="rank-score" style="font-size: 0.84rem;">{m_score:.2f}%</span>
                        </div>
                        <div class="rank-bar-track" style="height: 5px;">
                            <div class="rank-bar-fill {lead_cls}" style="width: {max(1.0, min(100.0, m_score)):.2f}%;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)

    # 5. PREDICTION TIMELINE
    st.markdown("### Prediction Timeline Across Recording")
    st.plotly_chart(
        build_segment_timeline_chart(result["segments"]),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    # 6. ALL 50 CLASS PREDICTIONS
    with st.expander("Explore All 50 Predictions", expanded=False):
        search_50 = st.text_input(
            "Search all 50 ESC-50 classes",
            placeholder="Filter classes (e.g., Dog, Rain, Siren, Chirping Birds)...",
            key="search_all_50_classes",
        ).strip().lower()

        all_50_items = result["all_50"]
        filtered_50 = [
            (rank_idx, item)
            for rank_idx, item in enumerate(all_50_items, start=1)
            if not search_50
            or search_50 in str(item["display_label"]).lower()
            or search_50 in str(item["raw_label"]).lower()
        ]

        if not filtered_50:
            st.info("No ESC-50 classes match your search query.")
        else:
            st.caption(f"Showing {len(filtered_50)} of {len(all_50_items)} ESC-50 categories sorted by model softmax score.")
            for rank_idx, item in filtered_50:
                score_val = float(item["score"])
                raw_prob = float(item.get("raw_prob", score_val / 100.0))
                bar_width = max(0.5, min(100.0, score_val))
                first_cls = "first" if rank_idx == 1 else ""
                lead_fill = "lead" if rank_idx == 1 else ""
                grp = ESC50_DESCRIPTIONS.get(item["raw_label"], ("ESC-50", ""))[0]
                st.markdown(
                    f"""
                    <div class="rank-row {first_cls}" style="padding: 0.65rem 0.9rem; margin-bottom: 0.42rem;">
                        <div class="rank-row-header">
                            <span class="rank-name" style="font-size: 0.9rem;">
                                <span class="rank-num">#{rank_idx}</span>{html.escape(str(item['display_label']))}
                                <span style="font-weight: 500; font-size: 0.78rem; color: {SECONDARY_TEXT}; margin-left: 0.45rem;">· {html.escape(grp)}</span>
                            </span>
                            <span class="rank-score" style="font-size: 0.86rem;">{score_val:.2f}% ({raw_prob:.4f})</span>
                        </div>
                        <div class="rank-bar-track" style="height: 6px;">
                            <div class="rank-bar-fill {lead_fill}" style="width: {bar_width:.2f}%;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # 7. AUDIO SPECTROGRAM
    with st.expander("Audio Spectrogram (Log-Mel dB)", expanded=False):
        st.caption("Log-scaled Mel Spectrogram computed directly from the 16 kHz mono recording using Librosa.")
        st.plotly_chart(
            build_spectrogram_chart(
                result["mel_db"],
                result["mel_times"],
                result["mel_freqs"],
            ),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    # 8. AUDIO TECHNICAL INFORMATION & REPORT EXPORT
    st.markdown("### Audio Technical Information")
    analytics_row_1 = st.columns(4, gap="medium")
    analytics_cards = [
        ("Recording Duration", format_duration(duration_sec), "⏱️"),
        ("Model / Orig Sample Rate", f"{model_sr:,} / {orig_sr:,} Hz", "🎚️"),
        ("Audio Segments", f"{num_segments}", "🧩"),
        ("Channel Configuration", channel_label, "🔊"),
    ]
    for col, (lbl, val, icon) in zip(analytics_row_1, analytics_cards):
        with col:
            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="stat-card-top">
                        <span class="stat-icon-box">{icon}</span>
                        <span class="stat-accent-bar"></span>
                    </div>
                    <div class="stat-number" style="font-size: 1.45rem;">{html.escape(val)}</div>
                    <div class="stat-label">{html.escape(lbl)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    analytics_row_2 = st.columns(4, gap="medium")
    analytics_cards_2 = [
        ("Peak Amplitude", f"{peak_amp:.4f}", "📈"),
        ("RMS Amplitude", f"{rms_amp:.4f}", "〰️"),
        ("AST Tensor Shape", f"{input_shape}", "📐"),
        ("ESC-50 Classes", f"{num_classes}", "🏷️"),
    ]
    for col, (lbl, val, icon) in zip(analytics_row_2, analytics_cards_2):
        with col:
            st.markdown(
                f"""
                <div class="stat-card">
                    <div class="stat-card-top">
                        <span class="stat-icon-box">{icon}</span>
                        <span class="stat-accent-bar"></span>
                    </div>
                    <div class="stat-number" style="font-size: 1.45rem;">{html.escape(val)}</div>
                    <div class="stat-label">{html.escape(lbl)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)
    report_csv = build_full_prediction_report_csv(result)
    base_name = os.path.splitext(filename)[0]
    st.download_button(
        label="Download Full Prediction Report (CSV)",
        data=report_csv.encode("utf-8"),
        file_name=f"echosense_report_{base_name}.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
        key="download_full_prediction_report",
    )

    st.markdown(
        f"""
        <div class="light-emerald-card" style="margin-top: 1rem;">
            <div style="font-family: 'Outfit', sans-serif; font-weight: 700; color: {PRIMARY_EMERALD}; font-size: 1.05rem; margin-bottom: 0.4rem;">
                Acoustic Interpretation: {html.escape(display_class)} ({html.escape(group_name)})
            </div>
            <p style="margin: 0 0 0.65rem 0; color: {DARK_TEXT}; font-size: 0.94rem; line-height: 1.6;">
                {html.escape(class_desc)}
            </p>
            <p style="margin: 0; color: {SECONDARY_TEXT}; font-size: 0.85rem; line-height: 1.55;">
                <strong>Model Note:</strong> The displayed score ({confidence:.2f}%) is the averaged softmax score
                across {num_segments} five-second segment(s)—not a calibrated probability or guarantee of accuracy.
                The AST model classifies strictly across the 50 ESC-50 categories.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_audio_upload(processor, model, labels: List[str]) -> None:
    st.markdown(
        """
        <div style="margin-bottom: 1.25rem;">
            <h1 style="font-size: clamp(1.8rem, 3vw, 2.4rem); margin: 0;">Discover the Sound Around You</h1>
            <p style="color: #718078; font-size: 1rem; margin-top: 0.35rem;">
                Upload an audio recording and let EchoSense AI identify its closest environmental sound category.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    upload_col, guide_col = st.columns([1.35, 0.95], gap="large")

    with upload_col:
        uploaded_file = st.file_uploader(
            "Drag and drop an audio recording or click Browse files",
            type=["wav", "mp3", "flac", "ogg"],
            help="Supported formats: WAV, MP3, FLAC, and OGG. Audio is decoded to 16 kHz mono float32.",
            key="audio_upload_widget",
        )

        current_signature: Optional[str] = None
        if uploaded_file is not None:
            current_signature = f"{uploaded_file.name}:{uploaded_file.size}"
            st.markdown(
                f"""
                <div class="white-card" style="margin-top: 0.9rem;">
                    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;">
                        <div>
                            <div style="font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.08em; color: {SECONDARY_TEXT}; font-weight: 700;">Selected Recording</div>
                            <div style="font-family: 'Outfit', sans-serif; font-weight: 700; color: {PRIMARY_EMERALD}; font-size: 1.05rem;">{html.escape(uploaded_file.name)}</div>
                        </div>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.88rem; color: {DARK_TEXT}; background: {LIGHT_EMERALD}; padding: 0.35rem 0.75rem; border-radius: 8px;">
                            {format_file_size(uploaded_file.size)}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.audio(uploaded_file)
        else:
            st.markdown(
                f"""
                <div class="white-card" style="margin-top: 0.9rem;">
                    <div style="font-weight: 600; color: {PRIMARY_EMERALD}; margin-bottom: 0.25rem;">Ready for Audio Input</div>
                    <div style="font-size: 0.88rem; color: {SECONDARY_TEXT};">
                        Supported formats: <strong>WAV, MP3, FLAC, OGG</strong>. Clips shorter than 5 seconds (minimum 1.0s) are zero-padded; longer clips are analyzed in 5-second windows.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        analyze_clicked = st.button(
            "Analyze Audio",
            key="analyze_audio_btn",
            type="primary",
            disabled=uploaded_file is None,
            use_container_width=True,
        )

    with guide_col:
        st.image(resolve_image_source("wildlife"), use_container_width=True)
        st.markdown(
            f"""
            <div class="white-card" style="margin-top: 0.85rem;">
                <div style="font-family: 'Outfit', sans-serif; font-weight: 700; color: {PRIMARY_EMERALD}; font-size: 1.05rem; margin-bottom: 0.6rem;">
                    Verified AST Pipeline
                </div>
                <div style="font-size: 0.88rem; color: {DARK_TEXT}; line-height: 1.7;">
                    <strong>1. Decode &amp; Resample:</strong> Converted to 16,000 Hz mono float32.<br>
                    <strong>2. Windowing:</strong> Split into 5s chunks (trailing &ge; 1.0s padded).<br>
                    <strong>3. Feature Tensor:</strong> <code>ASTFeatureExtractor</code> (1024 × 128 mel patches).<br>
                    <strong>4. Aggregation:</strong> Segment softmax probabilities averaged across all 50 ESC-50 labels.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if analyze_clicked and uploaded_file is not None:
        try:
            with st.spinner("Decoding audio, extracting mel features, and running AST inference..."):
                audio, audio_meta = preprocess_audio(uploaded_file)
                average_probabilities, segment_probabilities, chunk_items, input_shape = predict_sound(
                    audio,
                    processor,
                    model,
                )

                sorted_scores, sorted_indices = torch.sort(
                    average_probabilities,
                    descending=True,
                )

                all_50_items: List[Dict[str, Any]] = []
                for score, index in zip(sorted_scores.tolist(), sorted_indices.tolist()):
                    raw_lbl = labels[index]
                    prob_val = float(score)
                    all_50_items.append(
                        {
                            "index": int(index),
                            "raw_label": raw_lbl,
                            "display_label": format_label(raw_lbl),
                            "raw_prob": prob_val,
                            "score": prob_val * 100.0,
                        }
                    )

                top_5_items = all_50_items[:5]
                best_item = all_50_items[0]

                segment_rows: List[Dict[str, Any]] = []
                segment_bounds: List[Tuple[float, float]] = []
                for seg_num, (probs, (_, seg_start, seg_end)) in enumerate(
                    zip(segment_probabilities, chunk_items), start=1
                ):
                    seg_sorted_scores, seg_sorted_idx = torch.sort(probs, descending=True)
                    top_idx = int(seg_sorted_idx[0].item())
                    top_score = float(seg_sorted_scores[0].item()) * 100.0

                    # Top 3 matching classes for this segment (#1, #2, #3)
                    top_3_list = []
                    top_3_parts = []
                    for match_pos in range(min(3, len(labels))):
                        m_idx = int(seg_sorted_idx[match_pos].item())
                        m_score = float(seg_sorted_scores[match_pos].item()) * 100.0
                        m_display = format_label(labels[m_idx])
                        top_3_list.append(
                            {
                                "display_label": m_display,
                                "raw_label": labels[m_idx],
                                "score": m_score,
                            }
                        )
                        top_3_parts.append(f"#{match_pos + 1} {m_display} ({m_score:.1f}%)")

                    segment_bounds.append((seg_start, seg_end))
                    segment_rows.append(
                        {
                            "Segment": seg_num,
                            "Start (s)": seg_start,
                            "End (s)": seg_end,
                            "Predicted Category": format_label(labels[top_idx]),
                            "score_num": top_score,
                            "top_3_list": top_3_list,
                            "Top 3 Matching Classes": " · ".join(top_3_parts),
                        }
                    )

                duration_sec = float(audio_meta["duration_sec"])
                wf_time, wf_amp = downsample_waveform_envelope(audio, duration_sec)
                mel_db, mel_times, mel_freqs = compute_mel_spectrogram_db(audio, SAMPLE_RATE)

                result_record: Dict[str, Any] = {
                    "signature": current_signature,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "filename": uploaded_file.name,
                    "file_size": format_file_size(uploaded_file.size),
                    "audio_bytes": uploaded_file.getvalue(),
                    "duration_sec": duration_sec,
                    "original_sample_rate": audio_meta["original_sample_rate"],
                    "model_sample_rate": audio_meta["model_sample_rate"],
                    "original_channels": audio_meta["original_channels"],
                    "peak_amplitude": audio_meta["peak_amplitude"],
                    "rms_amplitude": audio_meta["rms_amplitude"],
                    "input_tensor_shape": input_shape,
                    "num_segments": len(chunk_items),
                    "predicted_class": best_item["raw_label"],
                    "display_class": best_item["display_label"],
                    "model_score": best_item["score"],
                    "top_5": top_5_items,
                    "all_50": all_50_items,
                    "segments": segment_rows,
                    "segment_bounds": segment_bounds,
                    "waveform_time": wf_time,
                    "waveform_amp": wf_amp,
                    "mel_db": mel_db,
                    "mel_times": mel_times,
                    "mel_freqs": mel_freqs,
                }

                st.session_state.latest_result = result_record
                history_entry = {
                    k: v
                    for k, v in result_record.items()
                    if k not in ("audio_bytes", "waveform_time", "waveform_amp", "mel_db", "mel_times", "mel_freqs")
                }
                st.session_state.prediction_history.insert(0, history_entry)
                st.success("Audio analysis completed.")

        except Exception as exc:
            st.error("Audio analysis could not be completed. Please inspect the error details below.")
            st.exception(exc)

    latest = st.session_state.latest_result
    if uploaded_file is not None and latest is not None:
        if latest.get("signature") == current_signature:
            render_prediction_results(latest)
        else:
            st.info(
                f"Selected new recording **{uploaded_file.name}**. Click **Analyze Audio** above to compute fresh AST predictions for this file."
            )
    elif uploaded_file is None and latest is not None:
        st.caption("Upload an audio recording above to run a new analysis, or open Prediction History to review past session results.")


# ============================================================
# 11. PREDICTION HISTORY PAGE
# ============================================================

def render_history() -> None:
    st.markdown(
        """
        <div style="margin-bottom: 1.25rem;">
            <h1 style="font-size: clamp(1.8rem, 3vw, 2.4rem); margin: 0;">Prediction History</h1>
            <p style="color: #718078; font-size: 1rem; margin-top: 0.35rem;">
                Review, filter, and export classifications analyzed during your active browser session.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "History is maintained in temporary session state (`st.session_state`) for your active session and is not permanently stored in a database. Download the CSV export to save your results."
    )

    history = st.session_state.prediction_history

    if not history:
        st.markdown(
            f"""
            <div class="white-card" style="text-align: center; padding: 2.5rem 1.5rem;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">🎧</div>
                <h3 style="margin-bottom: 0.4rem;">No Audio Analyses Recorded Yet</h3>
                <p style="color: {SECONDARY_TEXT}; max-width: 480px; margin: 0 auto 1rem auto;">
                    Upload and analyze an environmental recording on the Identify Sound page to populate your session history.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Go to Identify Sound", key="history_empty_cta", type="primary"):
            navigate_to("Identify Sound")
            st.rerun()
        return

    filter_col, export_col, clear_col = st.columns([2.2, 1.0, 1.0], gap="medium")

    with filter_col:
        search_query = st.text_input(
            "Search history by filename or predicted category",
            placeholder="e.g., rain, chirping, forest.wav...",
            key="history_search_input",
        ).strip().lower()

    filtered_records = [
        rec
        for rec in history
        if not search_query
        or search_query in str(rec["filename"]).lower()
        or search_query in str(rec["display_class"]).lower()
    ]

    with export_col:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        csv_data = history_to_csv(filtered_records)
        st.download_button(
            label="Download CSV",
            data=csv_data.encode("utf-8"),
            file_name=f"echosense_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
            key="history_csv_download",
        )

    with clear_col:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("Clear History", key="history_clear_trigger", type="secondary", use_container_width=True):
            st.session_state.confirm_clear_history = True

    if st.session_state.confirm_clear_history:
        st.warning("Are you sure you want to clear all session prediction history? This cannot be undone.")
        c1, c2, _ = st.columns([1, 1, 3])
        with c1:
            if st.button("Confirm Clear", key="history_confirm_clear", type="primary", use_container_width=True):
                st.session_state.prediction_history = []
                st.session_state.latest_result = None
                st.session_state.confirm_clear_history = False
                st.rerun()
        with c2:
            if st.button("Cancel", key="history_cancel_clear", type="secondary", use_container_width=True):
                st.session_state.confirm_clear_history = False
                st.rerun()

    if not filtered_records:
        st.warning("No session records match your search query.")
        return

    table_rows = [
        {
            "Date & Time": rec["timestamp"],
            "Filename": rec["filename"],
            "Predicted Category": rec["display_class"],
            "Model Score": f"{float(rec['model_score']):.2f}%",
            "Duration": format_duration(float(rec["duration_sec"])),
            "Segments": rec["num_segments"],
        }
        for rec in filtered_records
    ]

    st.dataframe(table_rows, use_container_width=True, hide_index=True)


# ============================================================
# 12. SOUND LIBRARY PAGE
# ============================================================

def render_sound_library() -> None:
    st.markdown(
        """
        <div style="margin-bottom: 1.25rem;">
            <h1 style="font-size: clamp(1.8rem, 3vw, 2.4rem); margin: 0;">ESC-50 Sound Library</h1>
            <p style="color: #718078; font-size: 1rem; margin-top: 0.35rem;">
                Explore all 50 official environmental sound categories recognized by the EchoSense AI model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    group_names = ["All Groups"] + [str(g["group"]) for g in ESC50_GROUPS]
    default_index = (
        group_names.index(st.session_state.library_group_filter)
        if st.session_state.library_group_filter in group_names
        else 0
    )

    c1, c2 = st.columns([1.3, 1.7], gap="medium")
    with c1:
        selected_group = st.selectbox(
            "Filter by ESC-50 Category Group",
            options=group_names,
            index=default_index,
            key="library_group_select",
        )
        st.session_state.library_group_filter = selected_group
    with c2:
        search_term = st.text_input(
            "Search sound categories",
            placeholder="Search e.g. Frog, Rain, Siren, Helicopter...",
            key="library_search_input",
        ).strip().lower()

    visible_groups = [
        g for g in ESC50_GROUPS
        if selected_group == "All Groups" or g["group"] == selected_group
    ]

    total_shown = 0
    for group_data in visible_groups:
        classes_dict: Dict[str, str] = group_data["classes"]  # type: ignore[assignment]
        matching_classes = [
            (cls_key, cls_desc)
            for cls_key, cls_desc in classes_dict.items()
            if not search_term
            or search_term in cls_key.lower()
            or search_term in format_label(cls_key).lower()
            or search_term in cls_desc.lower()
        ]

        if not matching_classes:
            continue

        total_shown += len(matching_classes)

        header_img_col, header_txt_col = st.columns([1, 2.6], gap="large")
        with header_img_col:
            st.image(resolve_image_source(str(group_data["image_key"])), use_container_width=True)
        with header_txt_col:
            st.markdown(
                f"""
                <div class="white-card" style="height: 100%; display: flex; flex-direction: column; justify-content: center;">
                    <div style="font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.1em; color: {TANGERINE}; font-weight: 700;">
                        ESC-50 Category Group · {len(matching_classes)} Classes
                    </div>
                    <h2 style="margin: 0.25rem 0 0.45rem 0; color: {PRIMARY_EMERALD};">{html.escape(str(group_data['group']))}</h2>
                    <p style="margin: 0; color: {SECONDARY_TEXT}; font-size: 0.95rem; line-height: 1.6;">
                        {html.escape(str(group_data['summary']))}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        for i in range(0, len(matching_classes), 3):
            row_classes = matching_classes[i:i + 3]
            cols = st.columns(3, gap="medium")
            for col, (cls_key, cls_desc) in zip(cols, row_classes):
                with col:
                    st.markdown(
                        f"""
                        <div class="library-item">
                            <div class="library-item-group">{html.escape(str(group_data['group']))}</div>
                            <div class="library-item-title">{html.escape(format_label(cls_key))}</div>
                            <div class="library-item-desc">{html.escape(cls_desc)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    if total_shown == 0:
        st.info("No ESC-50 sound categories match your current filter.")


# ============================================================
# 13. MODEL & DATASET PAGE
# ============================================================

def render_model_information(model_id: str, labels: List[str]) -> None:
    st.markdown(
        """
        <div style="margin-bottom: 1.25rem;">
            <h1 style="font-size: clamp(1.8rem, 3vw, 2.4rem); margin: 0;">Model &amp; Dataset Architecture</h1>
            <p style="color: #718078; font-size: 1rem; margin-top: 0.35rem;">
                Technical breakdown of the Audio Spectrogram Transformer (AST) inference pipeline and the ESC-50 dataset.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### End-to-End Inference Pipeline")
    st.markdown(
        """
        <div class="pipeline-grid">
            <div class="pipeline-step">
                <div class="pipeline-step-num">01</div>
                <div class="pipeline-step-title">Audio Upload</div>
                <div class="pipeline-step-desc">Accepts WAV, MP3, FLAC, and OGG user recordings.</div>
            </div>
            <div class="pipeline-step">
                <div class="pipeline-step-num">02</div>
                <div class="pipeline-step-title">Preprocessing</div>
                <div class="pipeline-step-desc">Resampled to 16 kHz mono float32 and split into 5s chunks.</div>
            </div>
            <div class="pipeline-step">
                <div class="pipeline-step-num">03</div>
                <div class="pipeline-step-title">Spectrogram Features</div>
                <div class="pipeline-step-desc">ASTFeatureExtractor builds (1024 × 128) normalized mel features.</div>
            </div>
            <div class="pipeline-step">
                <div class="pipeline-step-num">04</div>
                <div class="pipeline-step-title">AST Model</div>
                <div class="pipeline-step-desc">12-layer Transformer self-attention inspects spectrogram patches.</div>
            </div>
            <div class="pipeline-step">
                <div class="pipeline-step-num">05</div>
                <div class="pipeline-step-title">Classification</div>
                <div class="pipeline-step-desc">Softmax probabilities computed across 50 ESC-50 outputs.</div>
            </div>
            <div class="pipeline-step">
                <div class="pipeline-step-num">06</div>
                <div class="pipeline-step-title">Prediction Results</div>
                <div class="pipeline-step-desc">Segment probabilities averaged into Top-5, All-50, and CSV report.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_model, col_dataset = st.columns(2, gap="large")

    with col_model:
        st.markdown(
            f"""
            <div class="white-card">
                <h3 style="color: {PRIMARY_EMERALD}; margin-top: 0;">Model Architecture</h3>
                <ul style="color: {DARK_TEXT}; line-height: 1.75; padding-left: 1.2rem;">
                    <li><strong>Architecture:</strong> Audio Spectrogram Transformer (<code>ASTForAudioClassification</code>)</li>
                    <li><strong>Framework:</strong> PyTorch + Hugging Face <code>transformers</code></li>
                    <li><strong>Repository:</strong> <code>{html.escape(model_id)}</code></li>
                    <li><strong>Feature Extractor:</strong> <code>ASTFeatureExtractor</code> ({SAMPLE_RATE:,} Hz mono, 128 mel bins, max length 1024)</li>
                    <li><strong>Windowing Strategy:</strong> {CHUNK_SECONDS}-second segments; final fragments &ge; {MIN_FINAL_CHUNK_SECONDS:.1f}s are zero-padded</li>
                    <li><strong>Label Verification:</strong> <code>model.config.id2label</code> validated strictly against <code>labels.json</code> ({len(labels)} classes)</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_dataset:
        st.markdown(
            f"""
            <div class="white-card">
                <h3 style="color: {PRIMARY_EMERALD}; margin-top: 0;">ESC-50 Benchmark Dataset</h3>
                <ul style="color: {DARK_TEXT}; line-height: 1.75; padding-left: 1.2rem;">
                    <li><strong>Dataset:</strong> Environmental Sound Classification (ESC-50)</li>
                    <li><strong>Total Clips:</strong> 2,000 labeled environmental audio recordings</li>
                    <li><strong>Total Categories:</strong> 50 distinct sound classes</li>
                    <li><strong>Class Balance:</strong> 40 recordings per category</li>
                    <li><strong>Original Clip Duration:</strong> 5 seconds per recording</li>
                    <li><strong>Major Groupings:</strong> Animals, Natural Soundscapes, Human Non-Speech, Interior/Domestic, Exterior/Urban</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("Inspect Verified Output Label Order (50 Classes)", expanded=False):
        label_rows = [
            {
                "Index": idx,
                "Raw Class Key": lbl,
                "Display Name": format_label(lbl),
                "ESC-50 Group": ESC50_DESCRIPTIONS.get(lbl, ("ESC-50", ""))[0],
            }
            for idx, lbl in enumerate(labels)
        ]
        st.dataframe(label_rows, use_container_width=True, hide_index=True)


# ============================================================
# 14. ABOUT PROJECT PAGE
# ============================================================

def render_about() -> None:
    st.markdown(
        """
        <div style="margin-bottom: 1.25rem;">
            <h1 style="font-size: clamp(1.8rem, 3vw, 2.4rem); margin: 0;">About EchoSense AI</h1>
            <p style="color: #718078; font-size: 1rem; margin-top: 0.35rem;">
                Wildlife &amp; Environmental Sound Identification powered by Audio Spectrogram Transformers.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.25, 0.95], gap="large")

    with left_col:
        st.markdown(
            f"""
            <div class="white-card">
                <h3 style="color: {PRIMARY_EMERALD}; margin-top: 0;">Project Overview &amp; Objectives</h3>
                <p style="color: {DARK_TEXT}; line-height: 1.7;">
                    <strong>EchoSense AI</strong> is an academic and applied Deep Learning platform built to classify
                    wildlife and everyday environmental sounds from raw audio recordings. Rather than relying on
                    hand-crafted acoustic heuristics, the system applies an Audio Spectrogram Transformer (AST)
                    to learn global time-frequency attention across spectrograms.
                </p>
                <p style="color: {DARK_TEXT}; line-height: 1.7; margin-bottom: 0;">
                    Its primary goal is to make environmental acoustic intelligence accessible, transparent,
                    and verifiable—providing recording-level Top-5 and 50-class rankings, segment-by-segment breakdowns,
                    actual audio waveforms and spectrograms, and downloadable CSV reports.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="white-card">
                <h3 style="color: {PRIMARY_EMERALD}; margin-top: 0;">Core Technologies &amp; Capabilities</h3>
                <ul style="color: {DARK_TEXT}; line-height: 1.75; padding-left: 1.2rem; margin-bottom: 0;">
                    <li><strong>Deep Learning Architecture:</strong> Fine-tuned Audio Spectrogram Transformer (AST) via PyTorch and Hugging Face Transformers.</li>
                    <li><strong>Audio Signal Processing:</strong> Librosa &amp; SoundFile 16 kHz mono decoding, peak/RMS telemetry, and 5-second chunked inference.</li>
                    <li><strong>Visual Analytics:</strong> Interactive Plotly waveforms, log-mel spectrograms, segment timelines, and softmax distributions.</li>
                    <li><strong>Reporting &amp; Session History:</strong> Complete 50-class CSV prediction reports and session history export.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        st.image(resolve_image_source("birds"), use_container_width=True)
        st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)
        st.image(resolve_image_source("nature"), use_container_width=True)


# ============================================================
# 15. MAIN APPLICATION ENTRYPOINT
# ============================================================

def main() -> None:
    init_session_state()
    inject_custom_css()

    try:
        with st.spinner("Loading EchoSense AI model from Hugging Face..."):
            processor, model, labels = load_model(MODEL_ID)
    except Exception as exc:
        st.error("EchoSense AI could not load its model.")
        st.info(
            "Check that the Hugging Face model repository is public, "
            "contains the model, processor, and labels.json files, and that the "
            "Streamlit secret HF_MODEL_ID points to the correct repository."
        )
        st.exception(exc)
        st.stop()

    render_sidebar(MODEL_ID, len(labels))
    render_top_header()

    page = st.session_state.active_page

    if page == "Dashboard":
        render_dashboard()
    elif page == "Identify Sound":
        render_audio_upload(processor, model, labels)
    elif page == "Prediction History":
        render_history()
    elif page == "Sound Library":
        render_sound_library()
    elif page == "Model & Dataset":
        render_model_information(MODEL_ID, labels)
    elif page == "About Project":
        render_about()
    else:
        render_dashboard()

    render_footer()


if __name__ == "__main__":
    main()
