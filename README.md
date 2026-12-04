
# AI Wildlife Sound Identifier

An AI-powered environmental sound classification application.

## Project Overview

This project identifies animal and environmental sounds
using a fine-tuned Audio Spectrogram Transformer (AST).

## Dataset

ESC-50 Environmental Sound Classification Dataset.

- 2,000 audio recordings
- 50 sound categories
- 5 seconds per recording
- 44.1 kHz original sample rate

## Model

Fine-tuned Audio Spectrogram Transformer (AST).

## Results

- Validation Accuracy: 95.75%
- Test Accuracy: 92.75%
- Test Macro F1-score: 0.9261

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Librosa
- Streamlit

## Deployment

The application is deployed using
Streamlit Community Cloud.

## Limitations

Predictions are limited to the 50 classes
represented in ESC-50.
