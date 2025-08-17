# RSNA Intracranial Aneurysm Detection

This repository contains the solution for the RSNA 2025 Intracranial Aneurysm Detection AI Challenge.

## Competition Overview

**Goal**: Detect the presence and location of intracranial aneurysms in multimodal imaging data (CTA, MRA, T1 post-contrast, T2-weighted MRI)

**Problem Type**: Multilabel Classification (14 target labels)
- **Aneurysm Present** (weight: 13) - Primary target
- **13 location/characteristic labels** (weight: 1 each)

**Evaluation Metric**: Mean Weighted Columnwise AUCROC
- Final score = (Aneurysm Present AUC + Average of other 13 AUCs) / 2

**Timeline**: 
- Start: July 28, 2025
- Entry Deadline: October 7, 2025
- Final Submission: October 14, 2025

## Project Structure

```
├── data/                   # Data storage (not in repo)
├── models/                 # Trained model weights
├── notebooks/              # Jupyter notebooks for analysis
├── src/                    # Source code
│   ├── data/              # Data loading and preprocessing
│   ├── models/            # Model architectures
│   ├── training/          # Training scripts
│   ├── inference/         # Inference and submission
│   └── utils/             # Utility functions
├── configs/                # Configuration files
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Key Features

- **Multimodal Image Processing**: Support for CTA, MRA, T1, T2 MRI
- **Advanced Architectures**: 3D CNNs, Vision Transformers, Ensemble methods
- **Data Augmentation**: Medical image-specific augmentations
- **Cross-validation**: Robust evaluation strategies
- **Model Ensemble**: Multiple model combination for better performance

## Getting Started

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Data Setup**:
   - Download competition data from Kaggle
   - Place in `data/` directory
   - Run data preprocessing scripts

3. **Training**:
   ```bash
   python src/training/train.py --config configs/config.yaml
   ```

4. **Inference**:
   ```bash
   python src/inference/predict.py --model_path models/best_model.pth
   ```

## Model Architecture

The solution uses a combination of:
- **3D ResNet/ResNeXt** for spatial feature extraction
- **Vision Transformers** for global context understanding
- **Attention mechanisms** for aneurysm localization
- **Multi-scale processing** for different aneurysm sizes

## Data Preprocessing

- **Image normalization** to [0,1] range
- **Resampling** to consistent voxel spacing
- **Intensity normalization** using z-score or histogram matching
- **Data augmentation**: rotation, scaling, intensity variations

## Training Strategy

- **Stratified K-fold cross-validation**
- **Mixed precision training** for efficiency
- **Gradient accumulation** for larger effective batch sizes
- **Learning rate scheduling** with warmup and cosine annealing
- **Early stopping** based on validation performance

## Evaluation

- **Primary metric**: Mean Weighted Columnwise AUCROC
- **Secondary metrics**: Individual AUC for each label
- **Cross-validation**: 5-fold stratified CV
- **Test-time augmentation**: Multiple predictions per image

## Submission

- **Format**: CSV with 14 probability columns
- **Runtime limit**: 12 hours (CPU/GPU)
- **Internet access**: Disabled
- **External data**: Pre-trained models allowed

## Results

*Results will be updated as the competition progresses*

## Team

*Your team information here*

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- RSNA for organizing this important challenge
- All data contributors and annotators
- The medical AI community for inspiration and collaboration
