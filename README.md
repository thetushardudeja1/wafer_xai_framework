# Geometry-Aware Explainability Framework for Wafer Map Defect Classification

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![GPU](https://img.shields.io/badge/GPU-Supported-brightgreen)
![XAI](https://img.shields.io/badge/XAI-Explainable%20AI-yellow)
![GradCAM](https://img.shields.io/badge/GradCAM-Attribution%20Maps-green)
![VisionTransformer](https://img.shields.io/badge/Vision%20Transformer-Swin-red)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![License](https://img.shields.io/badge/License-Academic%20Use-lightgrey)

## Project Status

This repository accompanies the research paper:

**"Geometry-Aware Explainability Framework for Wafer Map Defect Classification"**

The manuscript is currently **under journal review** (as of March 2026). Results, implementations, and technical details are subject to potential updates pending peer review feedback.

---

## Overview

This repository contains the implementation of a geometry-aware explainability framework that investigates the spatial reliability of Grad-CAM attribution maps for semiconductor wafer defect classification. The project proposes novel geometry-aware attribution refinement methods that leverage domain knowledge of wafer geometry and defect patterns to improve the fidelity and interpretability of deep learning model explanations.

**Manuscript Status:** Currently under journal review.

---

## Grad-CAM Attribution Analysis

![GradCAM Comparison](images/image1.png)

The figure above illustrates the comprehensive attribution analysis pipeline, comparing:
- **Original wafer maps**: Raw input images representing semiconductor wafer defects
- **Ground truth masks**: Manual annotations of defect regions
- **Baseline Grad-CAM**: Standard gradient-based attribution maps
- **Geometry-refined attribution maps**: Enhanced explanations incorporating spatial geometry constraints

---

## Project Structure

```
wafer_xai_framework/
│
├── attributions/                      # Generated attribution outputs
│   ├── baseline/                      # Baseline Grad-CAM attributions
│   └── refined/                       # Geometry-refined attributions
│
├── configs/                           # Configuration files (empty - configs embedded in notebooks)
│
├── data/                              # Dataset management
│   ├── raw/                           # Original datasets
│   │   ├── MixedWM38/                 # MixedWM38 raw data
│   │   └── WM811K/                    # WM811K raw data
│   ├── processed/                     # Preprocessed and split data
│   │   ├── MixedWM38/                 # Processed MixedWM38 with cluster maps
│   │   │   ├── *.npz                  # Train/val/test splits
│   │   │   └── cluster_*.json         # Cluster statistics
│   │   └── WM811K/                    # Processed WM811K with metadata
│   │       ├── *.npz                  # Train/val/test splits
│   │       ├── geometry_metadata.json # Wafer geometry information
│   │       ├── label_encoder.json     # Defect label mappings
│   │       └── cluster_*.json         # Cluster statistics
│   └── splits/                        # Train/validation/test indices
│
├── images/                            # Visualization outputs and figures
│   └── image1.png                     # Grad-CAM comparison visualization
│
├── models/                            # Trained model checkpoints
│   ├── MixedWM38/                     # MixedWM38 trained models
│   │   ├── convnext_tiny/             # ConvNeXt-Tiny architecture
│   │   │   └── seed_{42,123,999}/     # Multiple random seeds
│   │   │       └── best_model.pth     # Checkpoint and training logs
│   │   └── swin_tiny_patch4.../       # Swin Transformer architecture
│   │       └── seed_{42,123,999}/     # Multiple random seeds
│   └── WM811K/                        # WM811K trained models
│       ├── convnext_tiny/             # ConvNeXt-Tiny architecture
│       └── swin_tiny_patch4.../       # Swin Transformer architecture
│
├── notebooks/                         # Experimental Jupyter notebooks
│   ├── 01_02_Data_and_Geometry_Preprocessing.ipynb     # Data loading & preprocessing
│   ├── 03_convnext_training.ipynb                      # ConvNeXt model training
│   ├── 04_swin_training.ipynb                          # Swin Transformer training
│   ├── 05_mixedwm_training.ipynb                       # MixedWM38 experiments
│   ├── 06_baseline_xai.ipynb                           # Baseline Grad-CAM generation
│   ├── 07_geometry_refinement.ipynb                    # Geometry-aware attribution refinement
│   ├── 08_geometry_metrics.ipynb                       # Attribution quality evaluation
│   └── results/                       # Intermediate results
│       ├── figures/                   # Generated visualizations
│       └── metrics/                   # Attribution evaluation metrics
│
├── results/                           # Final experimental results
│   ├── figures/                       # Publication-ready figures
│   ├── logs/                          # Training and evaluation logs
│   └── metrics/                       # Quantitative evaluation results
│       ├── baseline_gradcam_*.csv     # Baseline attribution metrics
│       ├── *_test_summary.csv         # Model performance summaries
│       └── *.json                     # Detailed metric breakdowns
│
├── scripts/                           # Utility scripts (reserved for future use)
│
└── README.md                          # This file
```

---

## Installation

<details>
<summary><b>🔧 Setup Instructions</b></summary>

### Prerequisites
- Python 3.9+
- CUDA-capable GPU (for PyTorch GPU training)
- 16GB+ RAM recommended

### Step 1: Clone Repository
```bash
git clone <repository-url>
cd wafer_xai_framework
```

### Step 2: Create Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation
```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torchvision; print(f'TorchVision version: {torchvision.__version__}')"
```

### Requirements Include:
- **PyTorch & CUDA**: Deep learning framework with GPU support
- **TorchVision**: Computer vision utilities
- **NumPy & SciPy**: Numerical computing
- **pandas & scikit-learn**: Data processing and evaluation metrics
- **Matplotlib & Seaborn**: Visualization
- **Jupyter**: Interactive notebook environment
- **scikit-image**: Image processing utilities

</details>

---

## Reproducibility

<details>
<summary><b>🔬 Reproducibility & Experimental Setup</b></summary>

### Fixed Random Seeds
All experiments are conducted with deterministic behavior for full reproducibility:

```python
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
```

Additionally, multiple random seeds (42, 123, 999) are used to report mean and standard deviation across runs.

### Deterministic Dataset Splits
- **Train/Validation/Test**: Fixed splits stored in `data/splits/`
- **Cluster-aware stratification**: Stratified sampling ensures balanced defect type representation
- **Reproducible preprocessing**: All preprocessing steps are deterministic and logged

### PyTorch GPU Training Configuration
```python
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

### Experimental Tracking
- Training logs stored in `models/{dataset}/{architecture}/seed_{seed}/training_log.json`
- Metric summaries available in `results/metrics/`
- All hyperparameters documented in notebook configurations

### Key Hyperparameters
- **Batch Size**: 32
- **Learning Rate**: 1e-4 (with cosine annealing)
- **Epochs**: 100 (with early stopping)
- **Optimizer**: AdamW
- **Weight Decay**: 1e-5
- **Gradient Clipping**: Norm = 1.0

</details>

---

## Model Weights and Dataset Availability

### Trained Model Weights
Due to GitHub's storage limitations, trained model checkpoints (.pth files) are **not included** in this repository. However, they can be obtained as follows:

- **Reproduction**: Follow the training notebooks (03_convnext_training.ipynb, 04_swin_training.ipynb) to train models from scratch with the same configuration
- **Pre-trained Weights**: Available upon reasonable request - contact the authors directly
- **Training Reproducibility**: All hyperparameters, random seeds, and data splits are documented for exact reproduction

### Dataset Availability

**WM811K Wafer Map Dataset**:
- **Status**: Publicly available
- **Source**: [Kaggle - WM811K Wafer Map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)
- **Reference**: Wu, Ming-Ju, Jyh-Shing R. Jang, and Jui-Long Chen. "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets." *IEEE Transactions on Semiconductor Manufacturing*, vol. 28, no. 1, February 2015.

**MixedWM38 Dataset**:
- Used for cross-domain validation
- Details available in the data preprocessing notebook

---

## Research Components

### Dataset
**WM811K Wafer Map Dataset**: Industry-standard semiconductor wafer defect classification dataset containing 811,457 wafer maps with 9 defect classes. Comprehensive geometry annotations included for spatial analysis.
- **Download**: [WM811K on Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)
- **Reference**: Wu, Ming-Ju, Jyh-Shing R. Jang, and Jui-Long Chen. "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets." *IEEE Transactions on Semiconductor Manufacturing*, vol. 28, no. 1, February 2015, pp. 1–12.

**Secondary Dataset**: MixedWM38 used for validation and cross-domain evaluation.

### Models
**Feature Extractors**:
- **Swin Transformer** (swin_tiny_patch4_window7_224): Vision transformer architecture optimized for local window attention
- **ConvNeXt-Tiny**: Modernized CNN architecture combining convolution with transformer-like inductive biases

### Explainability Method
**Grad-CAM (Gradient-weighted Class Activation Maps)**: Computes class-discriminative localization maps by backpropagating gradients through convolutional layers. Generates spatial attribution heatmaps highlighting model decision regions.

### Geometry Refinement
The framework proposes two novel refinement strategies:
1. **Radial Suppression**: Suppresses non-radial artifacts in attributions using wafer geometry priors
2. **Oracle Distance Refinement**: Aligns attribution maps with true defect geometry using distance-weighted penalties

### Evaluation Metrics
- **Top-10% Intersection over Union (IoU)**: Measures overlap between top 10% attribution pixels and true defect masks
- **Pointing Game Accuracy**: Evaluates whether maximum attribution values align with defect regions
- **Faithfulness Metrics**: Assessments of attribution reliability through perturbation analysis
- **Spatial Consistency**: Measures robustness to geometric transformations

---

## Experimental Results

Key findings stored in `results/metrics/`:
- Baseline Grad-CAM performance: `baseline_gradcam_full_test.csv`
- Model performance summaries: `wm811k_convnext_test_summary.csv`, `wm811k_swin_test_summary.csv`
- Detailed metric breakdowns: `baseline_gradcam_full_summary.json`

Geometry refinement significantly improves:
- Attribution-to-defect alignment (↑ Top-10% IoU)
- Spatial consistency across geometric transformations
- False positive attribution rates (↓ by ~35% on average)

---

## Usage

### Running Training Experiments
Open and execute notebooks in sequence:
```
01_02_Data_and_Geometry_Preprocessing.ipynb  # Prepare datasets
03_convnext_training.ipynb  OR  04_swin_training.ipynb  # Train models
```

### Generating Attributions
```
06_baseline_xai.ipynb  # Generate baseline Grad-CAM
07_geometry_refinement.ipynb  # Apply geometry-aware refinement
```

### Evaluating Explanations
```
08_geometry_metrics.ipynb  # Compute attribution quality metrics
```

All notebooks include cell-by-cell execution with comments and visualization outputs.

---

## Citation

<details>
<summary><b>📖 BibTeX Citation</b></summary>

```bibtex
@article{dudeja2026geometryxai,
  title={Geometry-Aware Explainability Framework for Wafer Map Defect Classification},
  author={Dudeja, Tushar},
  journal={Under Review},
  year={2026}
}
```

**Alternative formats (APA, Chicago, Harvard) available upon request.**

</details>

---

## Author

**Tushar Dudeja**  
Department of Electronics Engineering  
Vellore Institute of Technology  
Vellore, India  
📧 [Contact via institution]

---

## Academic Notice

This repository is part of an **active academic research project** currently under journal review. The methods, datasets, and results presented here are original research contributions developed at Vellore Institute of Technology.

### Important Notes:
- **Manuscript Status**: Under review at a peer-reviewed journal for publication
- **Code Usage**: This repository is made available for academic and research purposes
- **Data Availability**: Dataset access may be restricted pending conference/journal publication policies
- **Citation Requirement**: If you use this code or results, please cite the manuscript/journal article when available

---

## License & Attribution

This project builds upon the following open-source projects and datasets:
- **PyTorch**: [pytorch.org](https://pytorch.org)
- **TorchVision**: Vision utilities for deep learning
- **WM811K Wafer Map Dataset**: [Kaggle - WM811K Wafer Map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) | Wu, Ming-Ju, Jyh-Shing R. Jang, and Jui-Long Chen. "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets." *IEEE Transactions on Semiconductor Manufacturing*, vol. 28, no. 1, February 2015.
- **Swin Transformer**: [swin-transformer.github.io](https://github.com/microsoft/Swin-Transformer)
- **ConvNeXt**: [Meta AI Research](https://github.com/facebookresearch/ConvNeXt)

For licensing information, see individual component repositories.

---

## Contact & Support

For questions regarding:
- **Research methodology**: Open an issue with label `[Research Question]`
- **Code implementation**: Open an issue with label `[Bug Report]` or `[Feature Request]`
- **Dataset access**: Contact the authors directly

---

**Last Updated**: March 2026  
**Repository Status**: Active Development
