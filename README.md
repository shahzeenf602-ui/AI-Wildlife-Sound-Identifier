# AI Wildlife, Nature and Daily Life Sound Identifier

An environmental sound classification application powered by a fine-tuned Audio Spectrogram Transformer (AST).

## Project Overview

This project identifies environmental sounds from uploaded audio recordings using deep learning.

## Dataset

- Dataset: ESC-50
- Source: Hugging Face
- 2,000 audio recordings
- 50 sound categories
- 5 seconds per recording

## Model

Fine-tuned Audio Spectrogram Transformer (AST).

## Results

| Metric | Test Result |
|---|---:|
| Accuracy | 92.0% |
| Macro F1-score | 0.916 |
| Test recordings | 400 |

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Librosa
- Streamlit

## Deployment Architecture

- GitHub: Application source code
- Hugging Face: Fine-tuned model files
- Streamlit Community Cloud: Web application hosting

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure your Streamlit secret:

```toml
HF_MODEL_ID = "YOUR_USERNAME/esc50-wildlife-ast"
```

Run:

```bash
streamlit run app.py
```

## Limitations

Predictions are limited to the 50 categories represented in ESC-50. Performance on real-world recordings may differ from benchmark test results.

## Author

BS Artificial Intelligence and Machine Learning Student: Shahzeen Fatima.
