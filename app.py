import os
import tempfile
import joblib
import numpy as np
import streamlit as st

from feature_extraction import extract_segment_features
from song_recognition import recognize_song

MODEL_PATH = "models/best_model.pkl"
EXPECTED_FEATURES = 171

# 1. Page Configuration
st.set_page_config(
    page_title="AI Music Recognition",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner=False)
def load_trained_model(path: str):
    """Load model, classes, and segment timing from models/best_model.pkl."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Trained model not found. Run python train.py first."
        )

    artifact = joblib.load(path)
    if isinstance(artifact, dict):
        return (
            artifact["model"],
            np.asarray(artifact["classes"]),
            float(artifact.get("segment_duration", 4.0)),
            float(artifact.get("hop_duration", 2.0)),
        )

    return (
        artifact,
        np.asarray(getattr(artifact, "classes_", [])),
        4.0,
        2.0,
    )


def analyze_audio_file(
    file_bytes: bytes,
    filename: str,
    model,
    classes: np.ndarray,
    segment_duration: float,
    hop_duration: float,
) -> dict:
    """Run segment-level genre classification and AcoustID song recognition."""
    suffix = os.path.splitext(filename)[1] or ".wav"
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(file_bytes)
            temp_path = temp_file.name

        # Genre classification across overlapping audio segments
        segments = extract_segment_features(
            temp_path,
            segment_duration=segment_duration,
            hop_duration=hop_duration,
        )
        if not segments:
            raise ValueError("No valid audio segments could be extracted.")

        X = np.asarray(segments, dtype=np.float32)
        if X.shape[1] != EXPECTED_FEATURES:
            raise ValueError(
                f"Expected {EXPECTED_FEATURES} features per segment, "
                f"but received {X.shape[1]}."
            )

        segment_probabilities = model.predict_proba(X)
        song_probabilities = np.mean(segment_probabilities, axis=0)

        model_classes = np.asarray(getattr(model, "classes_", classes))
        best_index = int(np.argmax(song_probabilities))
        predicted_genre = str(model_classes[best_index])
        confidence = float(song_probabilities[best_index]) * 100.0

        sorted_indices = np.argsort(song_probabilities)[::-1]
        genre_probs = {
            str(model_classes[i]): float(song_probabilities[i]) * 100.0
            for i in sorted_indices
        }

        # Song recognition via AcoustID
        song_match = None
        song_error = None
        try:
            song_match = recognize_song(temp_path)
        except Exception as err:
            song_error = str(err)

        return {
            "file_name": filename,
            "predicted_genre": predicted_genre,
            "confidence": confidence,
            "num_segments": len(segments),
            "genre_probs": genre_probs,
            "song_match": song_match,
            "song_error": song_error,
        }
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


# 2. Session State
if "result" not in st.session_state:
    st.session_state.result = None
if "active_file_key" not in st.session_state:
    st.session_state.active_file_key = None

# 3. Custom Monochrome Frosted Glass CSS
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    .stApp {
        background-color: #050506;
        background-image:
            radial-gradient(ellipse 55% 42% at 62% 38%, rgba(255, 255, 255, 0.14) 0%, rgba(160, 160, 170, 0.04) 48%, rgba(5, 5, 6, 0) 78%),
            radial-gradient(ellipse 40% 35% at 24% 68%, rgba(255, 255, 255, 0.09) 0%, rgba(5, 5, 6, 0) 72%);
        color: #F4F4F5;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    #MainMenu, footer, header {visibility: hidden;}
    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }

    .top-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 2rem;
    }
    .brand-group {
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .brand-icon {
        width: 42px;
        height: 42px;
        border-radius: 12px;
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.14);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 0 24px rgba(255, 255, 255, 0.06);
    }
    .app-title {
        font-size: 1.45rem;
        font-weight: 600;
        letter-spacing: -0.025em;
        color: #FFFFFF;
        margin: 0;
        line-height: 1.2;
    }
    .app-subtitle {
        font-size: 0.85rem;
        color: #8E8E98;
        margin: 2px 0 0 0;
    }
    .status-pill {
        background: rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 12px;
        padding: 8px 16px;
        text-align: left;
    }
    .status-main {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 0.8rem;
        font-weight: 500;
        color: #E4E4E7;
    }
    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #A1A1AA;
        box-shadow: 0 0 8px rgba(255, 255, 255, 0.6);
    }
    .status-sub {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #71717A;
        padding-left: 15px;
        margin-top: 2px;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(18, 18, 21, 0.56) !important;
        backdrop-filter: blur(24px) saturate(120%);
        -webkit-backdrop-filter: blur(24px) saturate(120%);
        border: 1px solid rgba(255, 255, 255, 0.11) !important;
        border-radius: 18px !important;
        padding: 1.5rem 1.65rem !important;
        box-shadow:
            inset 0 1px 0 0 rgba(255, 255, 255, 0.09),
            0 24px 48px -18px rgba(0, 0, 0, 0.85);
    }

    .card-title {
        font-size: 1.15rem;
        font-weight: 600;
        letter-spacing: -0.015em;
        color: #FFFFFF;
        margin: 0;
    }
    .card-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        color: #8E8E98;
        margin: 3px 0 1.25rem 0;
        text-transform: uppercase;
    }

    div[data-testid="stFileUploader"] section {
        background: rgba(255, 255, 255, 0.025);
        border: 1px dashed rgba(255, 255, 255, 0.18);
        border-radius: 12px;
        padding: 1.15rem;
        transition: all 0.2s ease;
    }
    div[data-testid="stFileUploader"] section:hover {
        border-color: rgba(255, 255, 255, 0.42);
        background: rgba(255, 255, 255, 0.04);
    }
    div[data-testid="stFileUploader"] button {
        background: rgba(255, 255, 255, 0.08);
        color: #F4F4F5;
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 8px;
    }

    audio {
        width: 100%;
        height: 44px;
        border-radius: 999px;
        filter: invert(0.92) hue-rotate(180deg) contrast(0.95);
        opacity: 0.88;
        margin: 0.6rem 0 0.75rem 0;
    }

    div.stButton > button {
        width: 100%;
        background: #F4F4F6;
        color: #09090B;
        border: none;
        border-radius: 10px;
        padding: 0.72rem 1.5rem;
        font-weight: 600;
        font-size: 0.92rem;
        letter-spacing: -0.01em;
        box-shadow: 0 0 25px rgba(255, 255, 255, 0.14);
        transition: all 0.18s ease;
        margin-top: 0.35rem;
    }
    div.stButton > button:hover {
        background: #FFFFFF;
        color: #000000;
        box-shadow: 0 0 32px rgba(255, 255, 255, 0.28);
        transform: translateY(-1px);
    }

    .empty-state {
        padding: 2.2rem 0.5rem;
        color: #71717A;
        font-size: 0.88rem;
        line-height: 1.5;
    }

    .verified-badge {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-size: 0.82rem;
        font-weight: 500;
        color: #D4D4D8;
        margin-bottom: 0.55rem;
    }
    .song-title {
        font-size: 1.75rem;
        font-weight: 600;
        letter-spacing: -0.03em;
        color: #FFFFFF;
        margin: 0;
        line-height: 1.15;
    }
    .song-artist {
        font-size: 1rem;
        color: #9E9EA8;
        margin: 4px 0 1.25rem 0;
    }
    .meta-footer {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: #8E8E98;
    }
    .meta-footer span {
        color: #D4D4D8;
    }

    .sub-label {
        font-size: 0.85rem;
        font-weight: 500;
        color: #D4D4D8;
        margin-bottom: 0.65rem;
    }
    .predicted-box {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 1.5rem;
    }
    .predicted-top {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 6px;
    }
    .predicted-genre-text {
        font-size: 1.25rem;
        font-weight: 600;
        color: #FFFFFF;
    }
    .confidence-pill {
        font-size: 0.78rem;
        color: #E4E4E7;
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.14);
        padding: 3px 10px;
        border-radius: 999px;
    }
    .segments-text {
        font-size: 0.78rem;
        color: #8E8E98;
    }

    .chart-row {
        display: grid;
        grid-template-columns: 82px 1fr 64px;
        align-items: center;
        gap: 12px;
        margin-bottom: 11px;
    }
    .genre-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: #A1A1AA;
        text-align: right;
    }
    .bar-track {
        position: relative;
        height: 11px;
        display: flex;
        align-items: center;
    }
    .bar-track::after {
        content: "";
        position: absolute;
        left: 0;
        right: 0;
        height: 1px;
        background: rgba(255, 255, 255, 0.07);
        z-index: 0;
    }
    .bar-fill {
        position: relative;
        z-index: 1;
        height: 11px;
        border-radius: 4px;
        background: linear-gradient(90deg, rgba(161, 161, 170, 0.55) 0%, rgba(244, 244, 245, 0.95) 100%);
        box-shadow: 0 0 12px rgba(255, 255, 255, 0.22);
        transition: width 0.25s ease;
    }
    .bar-fill.top-bar-glow {
        background: linear-gradient(90deg, #D4D4D8 0%, #FFFFFF 100%);
        box-shadow: 0 0 18px rgba(255, 255, 255, 0.55);
    }
    .pct-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: #E4E4E7;
        text-align: right;
    }

    .app-footer {
        text-align: center;
        font-size: 0.75rem;
        color: #63636B;
        margin-top: 2rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

model_loaded = True
try:
    model, classes, segment_duration, hop_duration = load_trained_model(MODEL_PATH)
except Exception as load_err:
    model_loaded = False
    model, classes, segment_duration, hop_duration = None, np.array([]), 4.0, 2.0
    st.error(f"Could not load model: {load_err}")

# 4. Header Section
st.markdown(
    f"""
<div class="top-bar">
    <div class="brand-group">
        <div class="brand-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#E4E4E7" stroke-width="2" stroke-linecap="round">
                <line x1="4" y1="10" x2="4" y2="14"></line>
                <line x1="8" y1="6" x2="8" y2="18"></line>
                <line x1="12" y1="3" x2="12" y2="21"></line>
                <line x1="16" y1="7" x2="16" y2="17"></line>
                <line x1="20" y1="10" x2="20" y2="14"></line>
            </svg>
        </div>
        <div>
            <h1 class="app-title">AI Music Recognition</h1>
            <p class="app-subtitle">Song recognition and machine learning-based genre classification</p>
        </div>
    </div>
    <div class="status-pill">
        <div class="status-main">
            <span class="status-dot"></span>
            {"Model Ready" if model_loaded else "Model Missing"}
        </div>
        <div class="status-sub">AcoustID + best_model.pkl</div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# 5. Two-Column Layout
left_col, right_col = st.columns([1.0, 1.18], gap="large")

with left_col:
    with st.container(border=True):
        st.markdown('<p class="card-title">Audio Input</p>', unsafe_allow_html=True)
        st.markdown('<p class="card-kicker">01 // INPUT FILE</p>', unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Choose an audio file",
            type=["mp3", "wav", "flac", "ogg"],
            label_visibility="collapsed",
        )

        current_file_key = (
            f"{uploaded_file.name}:{uploaded_file.size}" if uploaded_file is not None else None
        )
        if current_file_key != st.session_state.active_file_key:
            st.session_state.active_file_key = current_file_key
            st.session_state.result = None

        file_bytes = None
        if uploaded_file is not None:
            file_bytes = uploaded_file.getbuffer().tobytes()
            st.audio(file_bytes)
        else:
            st.markdown(
                """
            <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.08);
                        border-radius: 999px; padding: 10px 18px; margin: 10px 0 12px 0;
                        display: flex; align-items: center; gap: 14px; color: #71717A; font-size: 0.8rem;">
                <span>▶</span>
                <span style="font-family: 'JetBrains Mono', monospace;">0:00 / 0:00</span>
                <div style="flex: 1; height: 3px; background: rgba(255,255,255,0.12); border-radius: 2px;"></div>
                <span>🔊</span>
            </div>
            """,
                unsafe_allow_html=True,
            )

        analyze_clicked = st.button("Analyze Song")

        if analyze_clicked:
            if not model_loaded:
                st.error("Trained model not loaded. Run `python train.py` first.")
            elif uploaded_file is not None and file_bytes:
                try:
                    with st.spinner("Analyzing audio segments and searching AcoustID..."):
                        st.session_state.result = analyze_audio_file(
                            file_bytes=file_bytes,
                            filename=uploaded_file.name,
                            model=model,
                            classes=classes,
                            segment_duration=segment_duration,
                            hop_duration=hop_duration,
                        )
                except Exception as analysis_err:
                    st.session_state.result = None
                    st.error(f"Analysis failed: {analysis_err}")
            else:
                st.session_state.result = None
                st.warning("Upload an audio file first.")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<p class="card-title">Song Recognition</p>', unsafe_allow_html=True)
        st.markdown('<p class="card-kicker">02 // RECOGNITION RESULT</p>', unsafe_allow_html=True)

        res = st.session_state.result
        if res is None:
            st.markdown(
                '<div class="empty-state">No song analyzed yet. Upload an audio track and click <strong>Analyze Song</strong>.</div>',
                unsafe_allow_html=True,
            )
        elif res["song_error"]:
            st.markdown(
                f'<div class="empty-state">Song recognition unavailable: <span>{res["song_error"]}</span></div>',
                unsafe_allow_html=True,
            )
        elif res["song_match"] is None:
            st.markdown(
                '<div class="empty-state">No matching song was found in AcoustID.</div>',
                unsafe_allow_html=True,
            )
        else:
            match = res["song_match"]
            st.markdown(
                f"""
            <div class="verified-badge">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#E4E4E7" stroke-width="2">
                    <circle cx="12" cy="12" r="10"></circle>
                    <polyline points="9 12 11 14 15 10"></polyline>
                </svg>
                Song identified!
            </div>
            <h2 class="song-title">{match["title"]}</h2>
            <p class="song-artist">{match["artist"]}</p>
            <div class="meta-footer">
                Recognition Confidence: <span>{match["confidence"]}%</span>
            </div>
            """,
                unsafe_allow_html=True,
            )

with right_col:
    with st.container(border=True):
        st.markdown('<p class="card-title">Genre Classification</p>', unsafe_allow_html=True)
        st.markdown('<p class="card-kicker">03 // GENRE CLASSIFICATION</p>', unsafe_allow_html=True)

        res = st.session_state.result
        if res is None:
            st.markdown(
                '<div class="empty-state">Genre predictions and probability distribution will appear here after analysis.</div>',
                unsafe_allow_html=True,
            )
        else:
            genre_probs = res["genre_probs"]
            st.markdown(
                f"""
            <div class="sub-label">Predicted Genre</div>
            <div class="predicted-box">
                <div class="predicted-top">
                    <span class="predicted-genre-text">{res["predicted_genre"].title()}</span>
                    <span class="confidence-pill">{res["confidence"]:.2f}% confidence</span>
                </div>
                <div class="segments-text">Analyzed {res["num_segments"]} audio segments</div>
            </div>
            <div class="sub-label" style="margin-bottom: 1rem;">Genre Probability Distribution</div>
            """,
                unsafe_allow_html=True,
            )

            max_val = max(genre_probs.values()) if genre_probs else 100.0
            bars_html = ""
            for idx, (genre, prob) in enumerate(genre_probs.items()):
                width_pct = max((prob / max_val) * 88.0, 2.0) if prob > 0 else 0.0
                glow_class = "top-bar-glow" if idx == 0 else ""
                pct_str = f"{prob:.2f}%" if idx == 0 else f"{prob:.1f}%"
                bars_html += f"""
            <div class="chart-row">
                <div class="genre-label">{genre}</div>
                <div class="bar-track">
                    <div class="bar-fill {glow_class}" style="width: {width_pct:.2f}%;"></div>
                </div>
                <div class="pct-label">{pct_str}</div>
            </div>
            """

            st.markdown(bars_html, unsafe_allow_html=True)

# 6. Footer
st.markdown(
    """
<div class="app-footer">
    AI Music Recognition &bull; Machine Learning Project
</div>
""",
    unsafe_allow_html=True,
)