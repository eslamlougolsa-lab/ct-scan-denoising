# ct-scan-denoising
CT Scan Image Denoising using Autoencoder ** Deep Learning**
\# 🏥 CT Scan Image Denoising using Autoencoder



\## 📋 Project Overview

This project implements a convolutional autoencoder neural network for denoising and reconstructing CT scan images. The model is trained on low-dose CT images to learn efficient representations and generate high-quality reconstructions.



\## ✨ Features

\- 🧠 \*\*Autoencoder Architecture\*\*: Custom CNN-based encoder-decoder structure

\- 🖼️ \*\*Image Preprocessing\*\*: Automatic resizing and normalization

\- 🔄 \*\*Transfer Learning\*\*: Compatible with pre-trained models

\- 📊 \*\*Training Monitoring\*\*: Real-time loss tracking and model checkpointing

\- 🌐 \*\*Kaggle Integration\*\*: Automatic dataset download from Kaggle



\## 🏗️ Model Architecture



\### 🔽 Encoder

\- ⚡ 4 convolutional layers with increasing filters (32, 64, 128, 256)

\- 📉 Stride 2 for dimensionality reduction

\- 🔥 ReLU activation functions

\- 🎯 Adaptive average pooling

\- 🔗 Fully connected layer to latent space



\### 🔼 Decoder

\- ⚡ 4 transposed convolutional layers

\- 📈 Bilinear upsampling for image reconstruction

\- 🔄 Progressive filter reduction (256, 128, 64, 32, 3)

\- 🎯 Sigmoid activation for output normalization



\## 📁 Dataset

\- 🗂️ \*\*Source\*\*: Kaggle CT Low-Dose Reconstruction Dataset

\- 🖼️ \*\*Images\*\*: Medical CT scans in various formats (JPEG, PNG, TIFF)

\- 🔧 \*\*Preprocessing\*\*: Resize to 128×128, RGB conversion, tensor transformation



\## 📦 Requirements



\### 🎯 Core Dependencies

```python

torch>=1.9.0

torchvision>=0.10.0

Pillow>=8.0.0

tqdm>=4.60.0

kaggle>=1.5.12

