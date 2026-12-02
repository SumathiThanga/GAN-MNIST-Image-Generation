# GAN-MNIST-Image-Generation

A hands-on learning project to understand Generative Adversarial Networks (GANs) using PyTorch and the MNIST handwritten digit dataset.

## Project Objective

The objective of this project is to explore the fundamental concepts of GANs, understand adversarial training, generate synthetic handwritten digit images, and experiment with techniques to improve training stability.

## Key Learning Areas

- Generator and Discriminator architecture
- Random latent vector generation
- Adversarial training workflow
- Forward propagation and backpropagation
- Binary Cross-Entropy loss
- Mode collapse and training instability
- Batch Normalization and Dropout
- One-sided label smoothing
- GPU-accelerated model training

## GAN Workflow

1. Generate a random 100-dimensional latent vector.
2. Pass the latent vector to the Generator to create a synthetic image.
3. Train the Discriminator using real MNIST images and generated images.
4. Train the Generator to fool the Discriminator.
5. Repeat the adversarial training process across multiple epochs.
6. Generate sample images and visualize training losses.

## Model Architecture

### Generator

The Generator transforms a 100-dimensional random noise vector into a 28 × 28 grayscale image.

| Layer | Output Dimension | Activation / Normalization |
|---|---:|---|
| Input | 100 | Random noise |
| Hidden Layer 1 | 256 | BatchNorm + LeakyReLU |
| Hidden Layer 2 | 512 | BatchNorm + LeakyReLU |
| Hidden Layer 3 | 1024 | BatchNorm + LeakyReLU |
| Output | 784 | Sigmoid |

### Discriminator

The Discriminator learns to distinguish real MNIST images from generated images.

| Layer | Output Dimension | Activation / Regularization |
|---|---:|---|
| Input | 784 | Flattened image |
| Hidden Layer 1 | 512 | LeakyReLU + Dropout |
| Hidden Layer 2 | 256 | LeakyReLU + Dropout |
| Output | 1 | Raw logit |

## Training Stability Improvements

During the initial GAN experiment, repetitive image patterns and an imbalance between Generator and Discriminator training were observed.

The following improvements were introduced:

- Increased Generator network capacity.
- Added Batch Normalization to the Generator.
- Replaced ReLU with LeakyReLU.
- Added Dropout to the Discriminator.
- Reduced the Discriminator learning rate.
- Applied one-sided label smoothing.
- Increased the number of training epochs.

The improved implementation produced more recognizable handwritten digits with better visual diversity.

## Training Configuration

| Parameter | Value |
|---|---|
| Dataset | MNIST |
| Training images | 60,000 |
| Image dimensions | 28 × 28 |
| Latent dimension | 100 |
| Batch size | 128 |
| Epochs | 30 |
| Generator learning rate | 0.0002 |
| Discriminator learning rate | 0.00005 |
| Optimizer | Adam |
| Loss function | BCEWithLogitsLoss |
| Real image target | 0.9 |
| Fake image target | 0.0 |
| Generator target | 1.0 |

## Technologies Used

- Python 3.12
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- tqdm
- CUDA

## Development Environment

- Windows
- Visual Studio Code
- NVIDIA GeForce RTX 3050 Laptop GPU (6 GB)
- PyTorch 2.5.1
- CUDA 12.1 PyTorch runtime

## Project Structure

- `src/dataset.py` — MNIST dataset loading and preprocessing.
- `src/gan.py` — Generator and Discriminator architectures.
- `src/train_gan.py` — Adversarial training and result visualization.
- `requirements.txt` — Python dependencies.
- `.gitignore` — Excludes datasets, virtual environments and generated artifacts.
- `README.md` — Project documentation.

## Installation and Execution

### 1. Clone the repository

    git clone https://github.com/SumathiThanga/GAN-MNIST-Image-Generation.git
    cd GAN-MNIST-Image-Generation

### 2. Create a virtual environment

    py -3.12 -m venv .venv312

### 3. Activate the virtual environment (Windows)

    .\.venv312\Scripts\Activate.ps1

### 4. Install PyTorch with CUDA support (optional)

For compatible NVIDIA GPUs:

    pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

For CPU-only execution:

    pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu

### 5. Install dependencies

    pip install -r requirements.txt

### 6. Download and visualize the MNIST dataset

    python src/dataset.py

### 7. Train the GAN

    python src/train_gan.py

## Generated Outputs

The following directories and artifacts are generated during execution:

- `data/` — Downloaded MNIST dataset.
- `outputs/` — Generated handwritten digit images and training loss graphs.
- `models/` — Trained Generator and Discriminator weights.

These generated artifacts are excluded from the repository to keep it lightweight.

## Limitations

- This project uses a fully connected GAN architecture rather than a convolutional GAN.
- Generated images may contain noise and visual artifacts.
- Results are evaluated primarily through visual inspection and training loss analysis.
- Quantitative evaluation metrics such as FID are not implemented.
- Individual training stability improvements have not been evaluated separately.

## Conclusion

This project is an experimental learning prototype developed to gain practical experience with GAN architecture, adversarial training, synthetic image generation and model training optimization.

## Author

Sumathi Thangaraj

GitHub: https://github.com/SumathiThanga
