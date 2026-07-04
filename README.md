# AeroLeaf AI - Plant Leaf Disease Detection

AeroLeaf AI is a plant pathology web application that leverages machine learning to diagnose plant leaf diseases from digital photographs. It features a modern, responsive web dashboard built with Flask, CSS glassmorphism styling, and TensorFlow/Keras.

The project classifies diseases across **5 different crops** (Apple, Corn, Grape, Potato, Tomato) and support **15 distinct categories** (10 diseases + 5 healthy states).

---

## 🌟 Key Features

* **Beautiful Glassmorphic UI**: Interactive dashboard featuring sleek dark mode, animations, clean typography, dynamic progress meters, and tabs.
* **Smart Fallback Analyzer**: If the deep learning model is not yet trained, the app automatically falls back to an OpenCV-based color segmentation detector (HSV color spacing to detect necrotic lesions vs. healthy chlorophyll regions) to keep the app operational immediately.
* **Asynchronous AI Training Lab**: Generate synthetic dataset images (over 300+ balanced samples) and train a custom Keras Convolutional Neural Network (CNN) directly from the browser window.
* **Real-Time Classification Chart**: Displays top candidate categories along with confidence metrics.
* **Foliage Diagnostics History Archive**: Tracks previous scans during the session, allowing clearing of previous items.
* **Printable Pathology Report**: Option to download or print a beautifully structured crop pathology report.

---

## 🛠️ Technology Stack

* **Frontend**: Vanilla HTML5, Vanilla CSS3 (custom responsive grid, custom glassmorphism components), Vanilla JavaScript (main controller).
* **Backend**: Flask (Python web server), Flask-CORS.
* **Computer Vision**: OpenCV (image processing/color segmentation).
* **Machine Learning**: TensorFlow (Keras CNN architecture).
* **Visualization/Data Utilities**: Matplotlib, NumPy, Pillow, Pandas.

---

## 📁 Repository Structure

```
plant-disease-detection/
├── app.py                  # Core Flask server and API endpoints
├── model_helper.py         # Image preprocessing, CNN invocation & OpenCV fallback
├── disease_info.py         # Diagnosis database (causes, symptoms, treatments)
├── train.py                # CNN builder, trainer, and learning curve plotter
├── generate_dataset.py     # Generates textured leaf backgrounds & shapes for training
├── requirements.txt        # Project package dependencies
├── templates/
│   └── index.html          # Dashboard HTML view template
└── static/
    ├── css/
    │   └── style.css       # Custom design stylesheet
    ├── js/
    │   └── main.js         # AJAX request handling and DOM controller
    ├── img/                # Contains generated learning curves/plots
    └── uploads/            # Temporary directory for uploaded scans
```

---

## 🚀 Quick Start Guide

### 1. Prerequisite Installation
Ensure you have Python 3.9+ installed, then install all project requirements:
```bash
pip install -r requirements.txt
```

### 2. Launch the Application
Run the Flask server locally:
```bash
python app.py
```

### 3. Open the Interface
Open your web browser and navigate to:
* **[http://localhost:5000](http://localhost:5000)**

### 4. Train the Custom Model
By default, the web app starts with the **Fallback Analyzer** badge active.
1. Click **Train CNN Model Now** in the **AI Training Lab** section.
2. The server will run `generate_dataset.py` (generating 15 classes of synthetic leaf shapes) and fit the Keras CNN model over 10 epochs.
3. Once training completes, the dashboard status badge will switch to **Custom Model Active**, and predictions will use the trained neural network.

---

## 🏷️ Supported Crop Classes

* **Apple**: Healthy, Black Rot, Scab
* **Corn**: Healthy, Common Rust, Gray Leaf Spot
* **Grape**: Healthy, Black Rot, Leaf Blight
* **Potato**: Healthy, Early Blight, Late Blight
* **Tomato**: Healthy, Early Blight, Late Blight
