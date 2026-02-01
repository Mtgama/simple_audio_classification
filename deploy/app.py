import os
import io
import numpy as np
import streamlit as st
import librosa
import soundfile as sf
import joblib

# -----------------------
# Settings (must match training)
# -----------------------
SR = 22050
N_MFCC = 20
MAX_UI_SECONDS = 10.0  # If the user uploads a file > 10s, they must trim it
TOP_K = 1

DATA_DIR = "../data"
MODEL_PATH = "model.joblib"
ENCODER_PATH = "label_encoder.joblib"

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".m4a", ".ogg")


# -----------------------
# Utils
# -----------------------
@st.cache_resource
def load_model_and_encoder():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        raise FileNotFoundError("model.joblib or label_encoder.joblib not found. Train the model first.")
    model = joblib.load(MODEL_PATH)
    le = joblib.load(ENCODER_PATH)
    return model, le


@st.cache_resource
def build_label_to_file_map(data_dir=DATA_DIR):
    """
    label = filename without extension
    """
    mapping = {}
    if not os.path.isdir(data_dir):
        return mapping

    for fn in os.listdir(data_dir):
        if fn.lower().endswith(AUDIO_EXTS):
            label = os.path.splitext(fn)[0]
            mapping[label] = os.path.join(data_dir, fn)
    return mapping


def audio_bytes_to_wav_bytes(audio_bytes: bytes, sr=SR):
    """
    Streamlit upload may be mp3/wav/...
    We load with librosa for playback, trimming, and feature extraction.
    Output: (y, sr, duration_sec)
    """
    bio = io.BytesIO(audio_bytes)
    # librosa.load usually works with file-like objects (via audioread)
    y, sr = librosa.load(bio, sr=sr, mono=True)
    duration = len(y) / sr
    return y, sr, duration


def slice_audio(y: np.ndarray, sr: int, start_sec: float, end_sec: float) -> np.ndarray:
    start = int(start_sec * sr)
    end = int(end_sec * sr)
    start = max(0, min(start, len(y)))
    end = max(0, min(end, len(y)))
    if end <= start:
        return np.zeros(int(sr * 0.5), dtype=np.float32)  # short fallback
    return y[start:end]


def to_wav_bytes(y: np.ndarray, sr: int) -> bytes:
    """
    For st.audio, it's better to provide waveform bytes (wav).
    """
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    return buf.getvalue()


def extract_mfcc_features(y: np.ndarray, sr: int, n_mfcc=N_MFCC) -> np.ndarray:
    """
    Feature = MFCC mean + std  => (2*n_mfcc,)
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)  # (n_mfcc, T)
    feat = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    return feat.astype(np.float32)


def predict_topk_from_audio(y_clip: np.ndarray, sr: int, k: int = TOP_K):
    model, le = load_model_and_encoder()
    x = extract_mfcc_features(y_clip, sr).reshape(1, -1)

    probs = model.predict_proba(x)[0]
    top_idx = np.argsort(probs)[::-1][:k]
    results = [(le.inverse_transform([i])[0], float(probs[i])) for i in top_idx]
    return results


# -----------------------
# UI
# -----------------------
st.set_page_config(page_title="Song Guess (MFCC)", page_icon="🎵", layout="centered")

st.title("🎵 Identify/Suggest the song name from a clip")
st.caption("Upload → if duration > 10s, trim → get Top-K prediction → play the suggested song")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top-K suggestions", min_value=1, max_value=10, value=TOP_K)
    sr_ui = st.selectbox("Sample Rate", options=[16000, 22050, 44100], index=1)

# override SR only for loading/feature extraction
SR_RUNTIME = sr_ui

label_to_file = build_label_to_file_map(DATA_DIR)

uploaded = st.file_uploader("Upload an audio file (mp3/wav/...)", type=["mp3", "wav", "flac", "m4a", "ogg"])

if uploaded is None:
    st.info("Upload a file to enable trimming and prediction.")
    st.stop()

audio_bytes = uploaded.read()

try:
    y_full, sr, duration = audio_bytes_to_wav_bytes(audio_bytes, sr=SR_RUNTIME)
except Exception as e:
    st.error(f"Failed to load audio file: {e}")
    st.stop()

st.subheader("1) Uploaded file")
st.write(f"Duration: **{duration:.2f} seconds** | Sample rate: **{sr}**")
st.audio(audio_bytes)  # play original file (original format)

st.subheader("2) Trim for prediction")

# If the file is shorter than 10 seconds, use the whole thing
if duration <= MAX_UI_SECONDS:
    st.success(f"File is ≤ {MAX_UI_SECONDS:.0f} seconds; the full audio will be used for prediction.")
    start_sec = 0.0
    end_sec = float(duration)
else:
    st.warning(
        f"File is longer than {MAX_UI_SECONDS:.0f} seconds. Select a clip with a maximum length of {MAX_UI_SECONDS:.0f} seconds."
    )
    # Slider to choose start/end
    # Constraint: end - start <= 10
    max_start = max(0.0, duration - MAX_UI_SECONDS)

    start_sec = st.slider("Trim start (seconds)", 0.0, float(max_start), 0.0, 0.1)
    # end is at most start+10 and at most duration
    max_end = min(float(duration), float(start_sec + MAX_UI_SECONDS))
    end_sec = st.slider("Trim end (seconds)", float(start_sec + 0.5), float(max_end), float(max_end), 0.1)

# Build clip
y_clip = slice_audio(y_full, sr, start_sec, end_sec)
clip_wav = to_wav_bytes(y_clip, sr)

st.write(f"Selected clip: **{start_sec:.2f}s → {end_sec:.2f}s** (length: {(end_sec-start_sec):.2f}s)")
st.audio(clip_wav, format="audio/wav")

st.subheader("3) Prediction")

col1, col2 = st.columns([1, 1])
with col1:
    do_predict = st.button("🔍 Predict", type="primary")
with col2:
    show_probs = st.checkbox("Show probabilities", value=True)

if do_predict:
    try:
        results = predict_topk_from_audio(y_clip, sr, k=top_k)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.stop()

    best_label, best_p = results[0]
    st.success(f"✅ Top suggestion: **{best_label}**" + (f" (p={best_p:.3f})" if show_probs else ""))

    # Results list
    if show_probs:
        st.markdown("**Top-K results:**")
        for name, p in results:
            st.write(f"- {name} — **{p:.3f}**")
    else:
        st.markdown("**Top-K results:**")
        for name, _p in results:
            st.write(f"- {name}")

    st.subheader("4) Play the suggested song from the data folder")
    if not label_to_file:
        st.info("The data/ folder was not found or is empty. Put your songs inside data/ to enable playback.")
    else:
        # Choose which suggestion to play
        options = [name for name, _ in results]
        chosen = st.selectbox("Which suggestion should I play?", options, index=0)

        path = label_to_file.get(chosen)
        if path and os.path.exists(path):
            with open(path, "rb") as f:
                song_bytes = f.read()
            st.audio(song_bytes)
            st.caption(f"File: {path}")
        else:
            st.warning("The song file was not found in data/. (The filename must match the label exactly.)")
