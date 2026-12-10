# Deploying EchoSense AI to Streamlit Community Cloud

## 1. Repository Structure
Ensure your GitHub repository includes:
- `app.py` — Redesigned EchoSense AI Streamlit application
- `requirements.txt` — Python dependencies (`streamlit`, `torch`, `transformers`, `huggingface_hub`, `librosa`, `soundfile`, `numpy`, `plotly`)
- `.streamlit/config.toml` — Light emerald/tangerine theme configuration
- `assets/images/` — Local nature and wildlife photography bundled with the project:
  - `assets/images/hero_misty_forest.jpg`
  - `assets/images/cat_wildlife_animals.jpg`
  - `assets/images/cat_birds_insects.jpg`
  - `assets/images/cat_nature_weather.jpg`
  - `assets/images/cat_domestic_human.jpg`
  - `assets/images/cat_urban_acoustic.jpg`

*(If `assets/images/` is omitted, `app.py` automatically falls back to remote URLs, though bundling `assets/images/` is recommended for reliable offline/cloud rendering.)*

## 2. Optional System Packages (`packages.txt`)
`librosa` and `soundfile` handle WAV, FLAC, and OGG natively via `libsndfile`. If MP3 decoding requires FFmpeg on Linux containers, add a `packages.txt` file at the repository root containing:
```text
ffmpeg
libsndfile1
```

## 3. Secrets Configuration (Optional)
EchoSense AI defaults to the public Hugging Face model `Shahzeenfatima-2006/esc50-wildlife-ast`. To point to another compatible 50-class ESC-50 AST checkpoint, add the following in **Streamlit Community Cloud → App Settings → Secrets**:
```toml
HF_MODEL_ID = "Shahzeenfatima-2006/esc50-wildlife-ast"
```

## 4. Deploy Steps
1. Push `app.py`, `requirements.txt`, `.streamlit/config.toml`, and `assets/` to a GitHub repository.
2. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py`.
4. Click **Deploy** and wait for the initial Hugging Face model download and `torch` wheel installation to complete.
