# EchoSense AI — Project Overview

## 1. Problem Statement
Environmental sounds can be difficult to identify automatically. This project explores deep learning for classifying environmental audio recordings.

## 2. Objective
Develop an AI-based application that accepts audio recordings and predicts their environmental sound categories.

## 3. Dataset
ESC-50 contains 2,000 environmental sound recordings divided into 50 classes. Each recording is 5 seconds long.

## 4. Data Processing
Audio is processed using the preprocessing configuration associated with the AST model. The model expects audio sampled at 16 kHz.

## 5. Model Architecture
The project uses a fine-tuned Audio Spectrogram Transformer (AST), a transformer-based architecture designed for audio classification.

## 6. Evaluation
Test accuracy: 92.0%  
Correct predictions: 368 out of 400 test recordings.

## 7. Deployment
The application is built with Streamlit. The trained model and its processor files are hosted on Hugging Face Model Hub.

## 8. Limitations
The model is trained for the 50 ESC-50 categories. It may produce incorrect predictions for sounds outside these categories or for recordings with different real-world conditions.
