# Building Footprint Segmentation Using U-Net

Developed a U-Net deep learning model for automated building
footprint extraction from aerial imagery.

- Trained and evaluated a CNN with 484,849 parameters.
- Achieved 91.7% accuracy on unseen test data.
- Achieved 0.634 IoU and 0.776 Dice score.
- Compared baseline and augmented training approaches.
- Implemented an end-to-end data preprocessing, training,
  evaluation, and visualization pipeline.

**Technologies:** Python, TensorFlow, Keras, OpenCV, NumPy

[View Repository](https://github.com/nitagiri/building-footprint-segmentation)


## Project Overview

The objective of this project is to identify building pixels
from aerial images through binary semantic segmentation.
Two training approaches were evaluated: baseline training
and training with data augmentation.

## Technologies

- Python
- TensorFlow and Keras
- OpenCV
- NumPy
- Matplotlib
- U-Net
- Git and GitHub

## Dataset

The project uses the Massachusetts Buildings Dataset.

Dataset source:
https://www.cs.toronto.edu/~vmnih/data/mass_buildings/

| Dataset Split | Images |
|---|---:|
| Training | 137 |
| Validation | 4 |
| Testing | 10 |
| Total | 151 |

- Original image size: 1500 x 1500 pixels
- Training patch size: 128 x 128 pixels
- Building pixels: 13.20% of training pixels
- Background pixels: 86.80% of training pixels

![Dataset Samples](figures/dataset_samples.png)

## Model Architecture

The project implements a U-Net architecture for binary
semantic segmentation.

- Input: 128 x 128 x 3 RGB images
- Output: 128 x 128 x 1 segmentation masks
- Total parameters: 484,849
- Training epochs: 10 per experiment
- Training environment: CPU

## Project Workflow

1. Download the dataset.
2. Explore images and segmentation masks.
3. Inspect invalid white regions.
4. Preprocess images into patches.
5. Build the U-Net model.
6. Train the baseline model.
7. Train the augmented model.
8. Evaluate both models on unseen test images.
9. Compare and visualize predictions.

## Experimental Results

Both models were evaluated on 10 unseen test images,
excluding invalid white-region pixels.

| Metric | Baseline | Augmented |
|---|---:|---:|
| Accuracy | 91.70% | 91.51% |
| Precision | 77.94% | 78.69% |
| Recall | 77.26% | 74.53% |
| Specificity | 95.00% | 95.39% |
| IoU | 0.6340 | 0.6221 |
| Dice Score | 0.7760 | 0.7660 |
| Training Time | 72.14 min | 80.42 min |

The baseline model achieved better overall IoU and Dice
scores, while the augmented model achieved slightly higher
precision and specificity.

## Training Performance

![Learning Curves](figures/validation_learning_curves.png)

## Segmentation Results

![Prediction Comparison](figures/qualitative_comparison.png)

## Confusion Matrices

![Confusion Matrices](figures/test_confusion_matrices.png)

## Data Augmentation

![Augmentation Samples](figures/augmentation_samples.png)

## Installation

Clone the repository:

    git clone https://github.com/nitagiri/building-footprint-segmentation.git
    cd building-footprint-segmentation

Create a virtual environment:

    python -m venv venv

Activate on Linux or WSL:

    source venv/bin/activate

Activate on Windows PowerShell:

    .\venv\Scripts\Activate.ps1

Install dependencies:

    pip install -r requirements.txt

## Usage

Run the following scripts in order:

    python download_dataset.py
    python explore_dataset.py
    python inspect_white_regions.py
    python preprocess.py
    python train.py
    python train_augmented.py
    python evaluate.py
    python compare_models.py
    python visualize_predictions.py

The dataset, generated training data, and trained model
weights are excluded from the repository to reduce its size.

## Repository Structure

    building-footprint-segmentation/
    ├── augmentation.py
    ├── compare_models.py
    ├── data_loader.py
    ├── download_dataset.py
    ├── evaluate.py
    ├── explore_dataset.py
    ├── inspect_white_regions.py
    ├── preprocess.py
    ├── train.py
    ├── train_augmented.py
    ├── unet.py
    ├── visualize_predictions.py
    ├── figures/
    ├── results/
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Future Improvements

- Train using GPU acceleration.
- Experiment with pretrained encoder architectures.
- Explore alternative loss functions for class imbalance.
- Optimize data augmentation strategies.
- Develop an interactive segmentation application.

## Author

Nita Giri

Computer Science | Cybersecurity Minor

Saint Cloud State University

GitHub: https://github.com/nitagiri
