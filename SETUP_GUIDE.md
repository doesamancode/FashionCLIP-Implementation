# FashionCLIP Practical — Complete Setup Guide

## Your hardware
- CPU: Intel i5-13400F  
- GPU: RTX 3060 12GB VRAM ← main workhorse  
- RAM: 32GB DDR5  
- Storage needed: ~5GB total (dataset + model weights + checkpoints)

---

## STEP 0 — Install prerequisites (do this ONCE)

### 0a. Install Miniconda (if you don't have conda)
Download from: https://docs.conda.io/en/latest/miniconda.html  
Install with all defaults. Restart terminal after.

### 0b. Install CUDA toolkit
Check your driver version first:
```
nvidia-smi
```
Then install CUDA 12.1 from: https://developer.nvidia.com/cuda-12-1-0-download-archive

---

## STEP 1 — Create the project environment

Open Anaconda Prompt (or terminal) and run these commands ONE BY ONE:

```bash
# Create a clean Python 3.10 environment
conda create -n fashionclip python=3.10 -y

# Activate it
conda activate fashionclip

# Install PyTorch with CUDA 12.1 support (for RTX 3060)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Verify GPU is detected
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0)); print('VRAM:', round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), 'GB')"
```

Expected output:
```
GPU: NVIDIA GeForce RTX 3060
VRAM: 12.0 GB
```

---

## STEP 2 — Clone the official repo and install dependencies

```bash
# Clone the official FashionCLIP GitHub repo
git clone https://github.com/patrickjohncyh/fashion-clip.git
cd fashion-clip

# Install the fashion-clip library itself
pip install -e .

# Go back to project root
cd ..

# Install all other requirements
pip install transformers datasets scikit-learn matplotlib seaborn tqdm pillow jupyter ipywidgets

# Install Jupyter kernel for this environment
python -m ipykernel install --user --name fashionclip --display-name "FashionCLIP"
```

---

## STEP 3 — Set up your project folder

```
fashionclip_practical/
├── notebooks/
│   ├── 01_setup_and_data.ipynb      ← Dataset loading & visualization
│   ├── 02_model_architecture.ipynb  ← Model & loss explanation
│   ├── 03_training.ipynb            ← Full training loop
│   └── 04_evaluation.ipynb          ← Metrics & comparison
├── src/
│   └── (optional: extract shared code here)
├── data/
│   └── (Fashion-MNIST downloads here automatically)
├── checkpoints/
│   └── best_model.pt                ← Saved after training
├── results/
│   ├── dataset_samples.png
│   ├── similarity_matrix.png
│   ├── training_curves.png
│   ├── per_class_f1.png
│   ├── tsne_comparison.png
│   └── retrieval_demo.png
└── requirements.txt
```

---

## STEP 4 — What downloads from where

| Item | Source | Size | When |
|------|--------|------|------|
| Fashion-MNIST dataset | Auto via torchvision | ~120MB | Notebook 1 |
| CLIP tokenizer | HuggingFace: openai/clip-vit-base-patch32 | ~1MB | Notebook 1 |
| CLIP model weights | HuggingFace: openai/clip-vit-base-patch32 | ~600MB | Notebook 2 |
| Your fine-tuned model | Saved locally | ~600MB | After Notebook 3 |

Total: ~1.4GB downloaded, ~2GB on disk with checkpoints.

Everything is cached in `~/.cache/huggingface/` after first download.

---

## STEP 5 — Launch Jupyter

```bash
conda activate fashionclip
cd fashionclip_practical
jupyter notebook
```

Then open notebooks in order: 01 → 02 → 03 → 04

---

## STEP 6 — Expected training time on your RTX 3060

| Epochs | Batch size | Approx. time |
|--------|-----------|---------------|
| 5      | 64        | ~45 minutes   |
| 10     | 64        | ~90 minutes   |
| 15     | 64        | ~2.5 hours    |
| 20     | 64        | ~3.5 hours    |

Recommended: 15 epochs for good convergence.

---

## STEP 7 — If you run into issues

### Out of Memory (CUDA OOM)
```python
BATCH_SIZE = 32   # reduce from 64 to 32
```

### Slow data loading
```python
NUM_WORKERS = 2   # reduce from 4 if on Windows
```

### Training too slow
Enable mixed precision (already included in Notebook 3 via torch.cuda.amp.autocast)

### HuggingFace download fails
```bash
pip install huggingface_hub
huggingface-cli login
```
Or set: `export HF_ENDPOINT=https://huggingface.co`

---

## What the paper reported (your target)

From Table 2 of the paper (F-MNIST dataset):
- FashionCLIP F1: **0.71**
- Baseline CLIP F1: **0.66**

Your fine-tuned model should get close to or exceed 0.71.

---

## Key concepts to explain in your practical viva

1. **Contrastive learning**: Pull matching (image, text) pairs together, push non-matching apart
2. **InfoNCE loss**: Symmetric cross-entropy on a batch similarity matrix
3. **Shared embedding space**: Both image and text map to same 512-dim normalized space
4. **Zero-shot classification**: No task-specific labels needed at test time
5. **Fine-tuning vs from-scratch**: You start from CLIP's pretrained weights and adapt them to fashion
6. **Why Fashion-MNIST**: Small, balanced, publicly available — same dataset the paper evaluated on
