# Seq2Seq Transformer for Multilingual Translation


This project implements a **Sequence-to-Sequence Transformer model** from scratch using **PyTorch** for multilingual machine translation. The goal is to deeply understand the internal mechanics of Transformers by building the complete encoder–decoder pipeline without relying on high-level abstractions.

---

## 🚀 Project Overview

The model follows the original **Transformer architecture** and is trained to translate between multiple language pairs. The system handles variable-length sequences, supports multilingual datasets, and uses efficient batching strategies to scale training.

Key focus areas include:
- Attention mechanisms
- Positional encoding
- Masking and padding
- Multilingual data alignment

---

## 🧠 Architecture

- **Encoder–Decoder Transformer**
- **Multi-Head Self-Attention**
- **Feed-Forward Networks**
- **Positional Encoding**
- **Residual Connections & Layer Normalization**

The model is trained end-to-end using teacher forcing and attention masking to prevent information leakage during decoding.

---

## 🔧 Core Components Implemented

- Transformer Encoder and Decoder layers
- Multi-head self-attention from first principles
- Scaled dot-product attention
- Positional encoding for sequence order awareness
- Padding masks and causal masks for sequence control

---

## 📊 Dataset & Preprocessing

- Multilingual translation datasets sourced from **Hugging Face Datasets**
- Custom data pipeline built for:
  - Tokenization
  - Vocabulary construction
  - Language-pair alignment
  - Dynamic padding and batching
- Efficient handling of variable-length sequences

---

## 🏋️ Training Details

- End-to-end training using PyTorch
- Attention masking to handle padded tokens
- Sequence padding for batch-level efficiency
- Optimized data loaders for multilingual training

---

## 🛠️ Tech Stack

- **Python**
- **PyTorch**
- **Hugging Face Datasets**
- **NumPy**

---

## 📈 Future Work

- Add BLEU score evaluation
- Support more language pairs
- Experiment with larger model depths and heads
- Integrate beam search decoding
- Compare performance with pretrained models

---

## 📌 Status

🚧 **Ongoing** — Actively improving model performance and extending multilingual coverage.

---

## 📜 License

This project is for educational and research purposes.

---

## ✨ Author

**Varad Padhye**

