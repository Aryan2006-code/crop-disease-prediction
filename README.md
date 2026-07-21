# 🌾 AI-Based Crop Disease Detection System

An end-to-end Computer Vision project that classifies plant leaf diseases across **38 unique categories** using **Transfer Learning (MobileNetV2)** and **TensorFlow / Keras**.

---

## 📌 Project Overview
Crop diseases significantly impact global agricultural yield and food security. Early detection allows farmers to take preventative action before infection spreads. 

This project builds a deep learning classification pipeline that analyzes digital photos of crop leaves and predicts the specific disease condition along with a model confidence score.

---

## 🛠️ Tech Stack & Libraries
* **Language:** Python 3.x
* **Deep Learning Framework:** TensorFlow / Keras
* **Pre-trained Backbone:** MobileNetV2 (ImageNet weights)
* **Data Handling & Processing:** NumPy, Pandas, `tf.data` API
* **Visualization:** Matplotlib

---

## 📊 Dataset Information
* **Dataset Name:** [PlantVillage Dataset (Augmented)](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
* **Total Classes:** 38 disease & healthy condition categories across 14 crop species (e.g., Tomato, Potato, Corn, Apple, Grape).
* **Input Image Resolution:** $224 \times 224 \times 3$ (RGB)
* **Data Pipeline Optimization:** Utilized `tf.data.Dataset` streaming with `.cache()` and `.prefetch(buffer_size=tf.data.AUTOTUNE)` to prevent CPU/GPU bottlenecks.

---

## 🧠 Model Architecture & Methodology

Instead of training a Convolutional Neural Network (CNN) from scratch, this project leverages **Transfer Learning**:

1. **Base Backbone:** **MobileNetV2** pre-trained on the ImageNet benchmark dataset.
2. **Layer Freezing:** Base convolutional layers are frozen (`base_model.trainable = False`) to keep pre-learned low-level visual features (edges, textures) intact while drastically reducing training time.
3. **Custom Top Classification Head:**
   * `Rescaling(1./127.5, offset=-1)` — Normalizes pixel inputs to $[-1, 1]$ as expected by MobileNetV2.
   * `GlobalAveragePooling2D()` — Flattens multi-dimensional spatial feature graphs into a 1D vector.
   * `Dense(38, activation='softmax')` — Outputs class probabilities across all 38 categories.

---

## ⚙️ Hyperparameters & Training Configuration
* **Optimizer:** Adam ($\alpha = 0.0001$)
* **Loss Function:** Categorical Crossentropy (`categorical_crossentropy`)
* **Evaluation Metric:** Accuracy
* **Batch Size:** 32
* **Epochs:** 5

---

## 🚀 How to Run the Notebook

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git)
   cd YOUR_REPOSITORY_NAME
   ```

## Open in Google Colab / Jupyter:
* Upload Crop_Disease_Detection.ipynb into Google Colab or open it in your local Jupyter environment.

## Set Kaggle Credentials:
* To download the dataset automatically via the API, insert your Kaggle credentials in the designated setup cell:

## Run All Cells:
* Execute the notebook sequentially to load the dataset, build the pipeline, train MobileNetV2, evaluate metrics, and test inference.
