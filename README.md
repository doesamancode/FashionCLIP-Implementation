# FashionCLIP Implementation

This project implements the research paper:
*"Contrastive Language and Vision Learning of General Fashion Concepts"*

## 📌 Overview
The model learns a shared embedding space between images and text using contrastive learning.

## 🧠 Features
- Image-text embedding alignment
- Zero-shot classification
- Image retrieval
- t-SNE visualization

## 📊 Dataset
- Fashion-MNIST (70,000 images)
- Converted to RGB for CLIP compatibility

## ⚙️ Tech Stack
- Python
- PyTorch
- Transformers (CLIP)
- Matplotlib

## 🚀 Results
- Accuracy: ~93%
- Strong embedding clustering
- Successful retrieval

## 📂 Project Structure
01_dataset.ipynb <br>
02_model.ipynb <br>
03_training.ipynb <br>
04_evaluation.ipynb <br>
results/


## 📸 Outputs
- Training curves
- Retrieval demo
- t-SNE plot

## 🎯 Key Concept
Contrastive learning aligns matching image-text pairs and separates non-matching pairs.

## 📄 Reference
https://www.nature.com/articles/s41598-022-23052-9
