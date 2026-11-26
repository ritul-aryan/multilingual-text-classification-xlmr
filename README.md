# Multilingual Text Classification (English, Hindi & Hinglish)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![HuggingFace](https://img.shields.io/badge/Transformers-XLM--RoBERTa-yellow)
![Gradio](https://img.shields.io/badge/Demo-Gradio-brightgreen)

A comparative Natural Language Processing (NLP) pipeline evaluating classical statistical machine learning (**TF-IDF + Logistic Regression**) against a fine-tuned multilingual transformer (**XLM-RoBERTa**) for unified 3-class sentiment classification (`Positive`, `Neutral`, `Negative`) across **English**, **Hindi (Devanagari)**, and **Hinglish (Code-Mixed)** text.

---

## Project Overview

Building separate sentiment classifiers for every language scales poorly and fails completely on code-mixed text commonly used across India (e.g., *"Camera quality mast hai, par battery thodi weak hai"*). This project implements a single unified cross-lingual classifier capable of understanding multiple scripts and mixed languages simultaneously:

- **Script-Preserving Preprocessing:** Regular-expression cleaning removes noisy URLs and `@mentions` while preserving both Latin (`A–Z`) and Devanagari (`अ–ह`) Unicode blocks.
- **Classical Baseline Benchmark:** Trains a 10,000-feature TF-IDF + Logistic Regression classifier to quantify the limitations of bag-of-words models across mixed scripts.
- **Cross-Lingual Deep Learning:** Fine-tunes `xlm-roberta-base` (278M parameters, 250k SentencePiece subword vocabulary) on an NVIDIA Tesla T4 GPU using `fp16` mixed precision.
- **Interactive Inference UI:** Deploys a real-time **Gradio** web interface displaying Softmax probability distributions across all three sentiment classes.

---

## Dataset Summary

Constructed from the `tyqiangz/multilingual-sentiments` benchmark (English & Hindi subsets) combined with curated Indian code-mixed Hinglish examples:

| Split | English | Hindi | Hinglish | Total Samples | Classes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | 1,500 | 1,500 | 165 | **3,165** | Positive, Neutral, Negative |
| **Test** | 300 | 300 | 11 | **611** | Positive, Neutral, Negative |

---

## Experimental Results

### 1. Baseline vs. XLM-RoBERTa Comparison

| Model | Overall Accuracy | Macro F1-Score | English Acc | Hindi Acc | Hinglish Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression (Baseline)** | 47.95% | 47.32% | 47.67% | 48.00% | 54.55% |
| **XLM-RoBERTa (`xlm-roberta-base`)** | **59.57%** | **59.33%** | **67.00%** | **51.00%** | **90.91%** |
| **Net Improvement** | **+11.62%** | **+12.01%** | **+19.33%** | **+3.00%** | **+36.36%** |

### 2. XLM-RoBERTa Class-Wise Performance (Test Set)

| Sentiment Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Positive** | 0.76 | 0.54 | 0.63 | 192 |
| **Neutral** | 0.55 | 0.47 | 0.51 | 211 |
| **Negative** | 0.55 | 0.77 | 0.64 | 208 |
| **Macro Average** | **0.62** | **0.59** | **0.59** | **611** |

---

## Repository Structure

```text
multilingual-text-classification-xlmr/
├── Project_11_Multilingual_Text_Classification.ipynb   # Complete Colab notebook with inline outputs & charts
├── Project_11_Multilingual_Text_Classification.pptx    # 10-slide project presentation deck
├── requirements.txt                                    # Python dependencies
└── README.md                                           # Project documentation
```

---

## Quickstart & Usage

### Option 1: Run in Google Colab (Recommended)
1. Open `Project_11_Multilingual_Text_Classification.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run all cells sequentially to reproduce the EDA plots, model training, evaluation dashboard, and interactive Gradio demo.

### Option 2: Local Setup
```bash
git clone [https://github.com/](https://github.com/)<your-username>/multilingual-text-classification-xlmr.git
cd multilingual-text-classification-xlmr
pip install -r requirements.txt
jupyter notebook Project_11_Multilingual_Text_Classification.ipynb
```

---

## Future Improvements

- Extend regional Indian language coverage (Bengali, Tamil, Telugu, Marathi) using **IndicBERT** or **MuRIL**.
- Apply **INT8 dynamic quantization / ONNX export** for low-latency CPU inference without GPU requirements.
- Incorporate larger code-mixed corpora (such as **L3Cube-HingCorpus**) to further improve sarcastic and neutral boundary detection.

---

## Contributors (Group 2 — Project 11)

- **Ritul Aryan** (`2401201130`) — End-to-End Development (Data Pipeline, Baseline & XLM-RoBERTa Fine-Tuning, Evaluation & Gradio UI)
- **Shivam Showkeen** (`2401201129`) — Project Presentation
