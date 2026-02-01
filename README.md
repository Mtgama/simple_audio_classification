---

# 🎵 Audio Classification with Librosa

A machine learning project that identifies which song an audio clip belongs to using **audio signal processing** and **MFCC features** extracted with **Librosa**.

The system takes a short audio segment and predicts the correct song from a predefined set of tracks.

---

## 🚀 Project Overview

This project builds an **audio classification pipeline**:

**Full Songs → Random Audio Clips → MFCC Features → ML Model → Song Prediction**

It is designed to simulate how music recognition systems work on a smaller, controlled dataset.

---

## 🧠 How It Works

### 1️⃣ Audio Dataset Preparation

* Audio files are loaded from a directory
* Each file represents **one class (one song)**
* Multiple random clips are sampled from every song

### 2️⃣ Feature Extraction (Librosa)

From each audio clip, we extract:

* **MFCC (Mel-Frequency Cepstral Coefficients)**
* Mean and standard deviation of each MFCC coefficient

This converts raw audio into compact numerical features suitable for machine learning.

### 3️⃣ Dataset Structure

| Variable      | Description                                |
| ------------- | ------------------------------------------ |
| `X`           | Feature matrix `(num_samples, 2 × n_mfcc)` |
| `y`           | Label array (song names)                   |
| `class_names` | List of all song classes                   |

### 4️⃣ Model Training

The feature dataset can be used with:

* SVM
* Random Forest
* KNN
* Neural Networks (MLP)

---

## 📂 Project Structure

```
audio-classification/
│
├── data/                  # Folder containing audio files
│   ├── song1.wav
│   ├── song2.mp3
│   └── ...
│
├── dataset_builder.py     # Feature extraction & dataset creation
├── train_model.py         # Model training script
├── predict.py             # Predict song from new audio clip
└── README.md
```

---

## 🔧 Installation

```bash
pip install numpy librosa scikit-learn
```

---

## ▶️ Build the Dataset

```python
from dataset_builder import build_dataset_from_directory

X, y, class_names = build_dataset_from_directory(
    data_dir="data/",
    sr=22050,
    clip_seconds=5.0,
    clips_per_song=40,
    n_mfcc=20
)
```

---

## 🎯 Training Example

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=200)
model.fit(X, y)
```

---

## 🔍 Prediction Pipeline

1. Load a new audio file
2. Sample a clip
3. Extract MFCC features
4. Feed into trained model
5. Output predicted song label

---

## ⚙️ Key Parameters

| Parameter        | Meaning                      |
| ---------------- | ---------------------------- |
| `sr`             | Sampling rate                |
| `clip_seconds`   | Length of each training clip |
| `clips_per_song` | Data augmentation level      |
| `n_mfcc`         | Number of MFCC coefficients  |

---

## 💡 Why This Approach Works

✔ Converts audio into meaningful spectral features
✔ Uses random clip sampling for data diversity
✔ Lightweight and fast
✔ Works well even with small datasets

---

## 🔮 Future Improvements

* Add noise augmentation
* Use Mel-spectrogram + CNN
* Real-time microphone input
* Robustness to background noise

---

## 📜 License

Open-source for learning and research purposes.

---

## 👨‍💻 Author

Audio ML project built using **Python + Librosa + Scikit-learn**

---
