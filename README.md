A production-grade computer vision system that fine-tunes a ResNet50 CNN on AWS SageMaker to predict continuous shoulder alignment quality scores from cropped portrait photos. The pipeline spans annotated data ingestion, cloud-based GPU training, real-time endpoint deployment, and a full threshold sweep to characterize the precision/recall trade-off for downstream decision systems.

---

## Results at a Glance

### Regression (200-sample holdout)

| Metric | Value |
|--------|-------|
| RMSE | **0.1442** |
| MAE | **0.1151** |
| R² | **0.760** |
| MSE | 0.0208 |

### Binary Classification (good vs. bad alignment)

| Metric | Value |
|--------|-------|
| AUC-ROC | **0.950** |
| F1 @ threshold 0.50 | **0.870** |
| Precision @ 0.50 | 0.935 |
| Recall @ 0.50 | 0.813 |

> A full threshold sweep (0.01 → 1.00, step 0.01) is available in `data/threshold-sweep-metrics.csv`, enabling operators to tune the operating point to match application-specific FRR/FAR requirements.

---

## Prerequisites

- AWS credentials configured with SageMaker + S3 access
- Python: `sagemaker`, `boto3`, `torch`, `torchvision`, `scikit-learn`, `pandas`, `numpy`, `Pillow`

---

## Problem Framing

In automated photo ID processing, providing real-time feedback to users is critical for improving submission quality and preventing downstream friction. While a high-accuracy general classifier was already deployed to handle the final automated pass/fail review decision, users often lacked specific, actionable insight into why a photo was rejected. This project addresses a key component of that feedback loop: identifying and informing users of poor shoulder alignment.

Automating this specific educational gate introduces a unique challenge: "acceptable" alignment is inherently subjective, causing significant label noise across different customers and datasets. To resolve this ambiguity, this project reframes a traditionally binary classification task into a continuous regression problem. Instead of forcing a rigid threshold during training, the model outputs a continuous alignment score bounded between $0$ and $1$, smoothing out label noise and allowing for dynamic, customer-specific thresholds.

Because the final automated gate was safeguarded by the general classifier, this user-facing model’s primary constraint was minimizing false rejections to protect the onboarding experience from unnecessary friction. Consequently, while both precision and recall were critical, threshold optimization was intentionally tuned to favor a low FAR.

---

## Architecture

The model is a **ResNet50** (pretrained on ImageNet) with the final fully-connected layer replaced by a single linear neuron for scalar regression output.

```
Input Image (224×224 RGB)
        │
  ImageNet Normalization
        │
  ResNet50 Backbone
  (conv layers frozen from ImageNet init,
   fine-tuned end-to-end)
        │
  Global Average Pool  →  2048-dim vector
        │
  Linear(2048 → 1)
        │
  Scalar score ∈ [0, 1]
```

**Loss function:** Mean Squared Error (MSE)  
**Optimizer:** Adam (lr = 1×10⁻⁴)  
**Input normalization:** ImageNet statistics `μ = [0.485, 0.456, 0.406]`, `σ = [0.229, 0.224, 0.225]`

---

## Dataset

| Split | Size | Source |
|-------|------|--------|
| Training (80%) | ~4,242 images | `labeler5k-shoulder-alignment-annotations-2026-03-09_train-excluding-testset-200.csv` |
| Validation (20%) | ~1,060 images | Same annotation file, random split |
| Holdout evaluation | **200 images** | `data/ground-truth/ground-truth-200-images.csv` (permanently withheld from training) |

Labels are **continuous scores aggregated across multiple human labelers** (`avg_shoulder_alignment_score`), bucketed into 6 quality tiers (`b0`–`b5`) for stratified analysis. The 200-image holdout set was excluded from training before any model development began, ensuring unbiased final evaluation.

---

## End-to-End Pipeline

```
Raw annotations + images
        │
  1. Data Preparation
     └─ 80/20 train/val split
     └─ Copy to sagemaker_data/{train,test}/
        │
  2. S3 Upload
     └─ s3://<bucket>/shoulder-alignment/resnet50-regression/
        │
  3. SageMaker Training Job  (ml.g4dn.xlarge · PyTorch 2.2 · Python 3.10)
     └─ train.py fine-tunes ResNet50
     └─ Per-epoch JSON logs: train_mse, val_mse, val_mae
     └─ Artifacts saved to S3
        │
  4. Endpoint Deployment  (ml.m5.xlarge · real-time)
     └─ inference.py handles application/x-image → JSON
        │
  5. Evaluation on 200-image holdout
     └─ Regression metrics: RMSE, MAE, R², MSE
     └─ Classification metrics at median threshold
        │
  6. Threshold Sweep (0.01 → 1.00, step 0.01)
     └─ Precision, Recall, F1, FRR, FAR, confusion matrix
     └─ Results: data/threshold-sweep-metrics.csv
```

### Notebooks

| Notebook | Purpose |
|----------|---------|
| `shoulder-alignment-resnet50.ipynb` | Full pipeline: data prep → training → deployment → evaluation |
| `threshold-sweep-resnet50.ipynb` | Standalone threshold analysis and operating point selection |

---

## Training Script (`sagemaker_training/train.py`)

The training script is a self-contained PyTorch module designed for SageMaker's managed training environment:

- Reads `SM_CHANNEL_TRAIN` / `SM_CHANNEL_TEST` environment variables to locate data
- Uses a custom `ShoulderAlignmentDataset` that pairs a `labels.csv` manifest with an `images/` directory
- Fine-tunes ResNet50 end-to-end with MSE loss and Adam
- Emits per-epoch structured JSON logs (`{"epoch": N, "train_mse": ..., "val_mse": ..., "val_mae": ...}`) for SageMaker metric extraction
- Saves final weights to `SM_MODEL_DIR/model.pth`

---

## Inference Handler (`sagemaker_inference/inference.py`)

Implements the four SageMaker serving hooks:

| Hook | Responsibility |
|------|----------------|
| `model_fn` | Loads `model.pth` from `model_dir`, reconstructs ResNet50 head, sets `eval()` mode |
| `input_fn` | Accepts `application/x-image` bytes, decodes and applies the same 224×224 + ImageNet normalization transform used during training |
| `predict_fn` | Runs a `torch.no_grad()` forward pass, returns a Python list |
| `output_fn` | Serializes predictions to `{"predictions": [...]}` JSON |

---

## Threshold Sweep

Because the regression score is used in a binary pass/fail gate, the choice of threshold directly controls the FRR/FAR operating point. The sweep notebook iterates every threshold from 0.01 to 1.00, recording the full confusion matrix and derived metrics at each step.

**Sample operating points:**

| Threshold | Precision | Recall | F1 | FRR | FAR |
|-----------|-----------|--------|----|-----|-----|
| 0.30 | 0.830 | 0.943 | 0.883 | 5.7% | 45.0% |
| 0.40 | 0.863 | 0.892 | 0.877 | 10.8% | 21.3% |
| **0.50** | **0.935** | **0.813** | **0.870** | **18.7%** | **6.5%** |
| 0.54 | 0.930 | 0.800 | 0.860 | 20.0% | 6.0% |
| 0.60 | 0.884 | 0.763 | 0.819 | 23.8% | 6.7% |

A threshold of **0.50** provides a strong balance: 93.5% precision with a FAR below 7%, making it suitable for automated pre-screening where false acceptances are costly.

---

## Infrastructure

| Component | Value |
|-----------|-------|
| Cloud platform | AWS SageMaker |
| Training instance | `ml.g4dn.xlarge` (NVIDIA T4 GPU) |
| Inference instance | `ml.m5.xlarge` |
| Framework | PyTorch 2.2 / Python 3.10 |
| Data storage | S3 (default SageMaker bucket) |

---

## Directory Structure

```
CNNs/
├── shoulder-alignment-resnet50.ipynb        # Main pipeline notebook
├── threshold-sweep-resnet50.ipynb           # Threshold analysis notebook
├── data/
│   ├── labeler5k-shoulder-alignment-annotations-2026-03-09_train-excluding-testset-200.csv
│   ├── images/                              # Source images (referenced by img_id)
│   ├── ground-truth/
│   │   ├── ground-truth-200-images.csv      # Holdout labels + buckets
│   │   └── ground-truth-images/             # 200 withheld evaluation images
│   ├── eval_metrics/
│   │   └── predictions-shoulder-alignment-resnet50-2026-03-30-14-45-20.csv
│   └── threshold-sweep-metrics.csv          # Full sweep output (901 rows)
├── sagemaker_data/
│   ├── train/                               # Local train split (images + labels.csv)
│   └── test/                               # Local val split  (images + labels.csv)
├── sagemaker_training/
│   └── train.py                             # SageMaker PyTorch training entrypoint
└── sagemaker_inference/
    └── inference.py                         # SageMaker serving handlers
```

---

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| Epochs | 5 |
| Batch size | 32 |
| Learning rate | 1×10⁻⁴ |
| Optimizer | Adam |
| Loss | MSE |
| Input size | 224×224 |
| DataLoader workers | 2 |

---
