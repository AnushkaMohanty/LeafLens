# 🌿 LeafLens — AI-Powered Plant Disease Detection

<div align="center">

![LeafLens Banner](https://img.shields.io/badge/LeafLens-Plant%20Disease%20Detection-2ea44f?style=for-the-badge&logo=leaf&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.54-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3.13-D00000?style=for-the-badge&logo=keras&logoColor=white)

**Upload a leaf image → Click Analyze → Get instant AI-powered disease diagnosis.**

</div>

---

## 📌 Overview

**LeafLens** is a deep learning web application that detects plant diseases from leaf images. It uses a fine-tuned **EfficientNet** model trained on the [PlantVillage dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) to classify plant diseases across multiple crop types with high accuracy.

The app is built with **Streamlit** and runs entirely locally — no API keys or cloud services required.

---

## ✨ Features

- 🔍 **One-click disease detection** — Upload a leaf image and click **Analyze Leaf**
- 🧠 **EfficientNet backbone** — State-of-the-art CNN fine-tuned on plant disease data
- 🌱 **38 disease classes** across multiple plant species
- ⚠️ **Confidence scoring** — Visual progress bar with percentage confidence
- 🛡️ **Background detection** — Rejects non-leaf images automatically
- 📦 **Auto model download** — Downloads the model from Google Drive on first run

---

## 🌱 Supported Plants

| Plant | Plant | Plant |
|---|---|---|
| Apple | Blueberry | Cherry |
| Corn (Maize) | Grape | Orange |
| Peach | Pepper | Potato |
| Raspberry | Soybean | Squash |
| Strawberry | Tomato | + more |

> Use the **"See Supported Plants"** expander inside the app for the full list.

---

## 🚀 Getting Started

### Prerequisites

- Python **3.10+**
- `pip`

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/LeafLens.git
cd LeafLens
```

### 2. Create & Activate a Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501` in your browser.

> **First Launch:** The model (~203 MB) will be automatically downloaded from Google Drive on the first run. This may take a minute depending on your connection.

---

## 🖥️ How to Use

1. **Launch** the app with `streamlit run app.py`
2. **Upload** a leaf image (`.jpg`, `.jpeg`, or `.png`)
3. **Review** the preview of your uploaded image
4. **Click** the **🔍 Analyze Leaf** button
5. **View** the predicted plant name, disease, and confidence score

---

## 🏗️ Project Structure

```
LeafLens/
├── app.py                                        # Main Streamlit application
├── class_names.json                              # Class label mapping (38 classes)
├── effnet_final_plant_disease_recog_model_pwp.keras  # Trained EfficientNet model
├── requirements.txt                              # Python dependencies
├── .gitignore                                    # Git ignore rules
└── README.md                                     # Project documentation
```

---

## 🧠 Model Details

| Property | Value |
|---|---|
| Architecture | EfficientNetB0 (fine-tuned) |
| Input Size | 160 × 160 px |
| Classes | 38 (plant + disease combinations) |
| Framework | TensorFlow / Keras |
| File Format | `.keras` |
| Model Size | ~203 MB |

The model was trained on the **PlantVillage** dataset and uses `EfficientNet`-style preprocessing (`preprocess_input`).

---

## 📦 Key Dependencies

| Package | Version | Purpose |
|---|---|---|
| `streamlit` | 1.54.0 | Web UI framework |
| `tensorflow` | 2.20.0 | Deep learning backend |
| `keras` | 3.13.2 | Model architecture & loading |
| `pillow` | 12.0.0 | Image loading & processing |
| `numpy` | 2.3.5 | Numerical computation |
| `gdown` | 6.0.0 | Auto model download from Drive |
| `scikit-learn` | 1.8.0 | Utilities |

---

## ⚠️ Notes & Limitations

- For best results, upload **clear, well-lit leaf images** against a plain background.
- The model may give low-confidence predictions for **heavily diseased**, **blurry**, or **non-standard** images.
- Only plant species present in the **PlantVillage dataset** are supported.
- This tool is intended for **educational and research purposes** — not for professional agricultural diagnosis.

---

## 📄 License

This project is open-source. Feel free to use, modify, and distribute with attribution.

---

<div align="center">
Made with 🌿 using Streamlit & TensorFlow
</div>
