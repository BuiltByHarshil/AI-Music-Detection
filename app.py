
import os
import tempfile
import joblib
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from feature_extraction import extract_segment_features
from song_recognition import recognize_song


# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="AI Music Intelligence",
    page_icon="🎵",
    layout="wide"
)

st.title("AI Music Intelligence")
st.caption("Song recognition and machine learning-based genre classification")


# -----------------------------
# Load trained model
# -----------------------------

MODEL_PATH = "models/best_model.pkl"


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Trained model not found. Run python train.py first."
        )

    artifact = joblib.load(MODEL_PATH)

    return (
        artifact["model"],
        artifact["classes"],
        artifact.get("segment_duration", 4.0),
        artifact.get("hop_duration", 2.0)
    )


try:
    model, classes, segment_duration, hop_duration = load_model()
except Exception as error:
    st.error(f"Could not load model: {error}")
    st.stop()


# -----------------------------
# Audio upload
# -----------------------------

st.subheader("Upload a song")

uploaded_file = st.file_uploader(
    "Choose an audio file",
    type=["mp3", "wav", "flac", "ogg"]
)

if uploaded_file is not None:

    st.audio(uploaded_file)

    if st.button("Analyze Song", type="primary"):

        temp_path = None

        try:
            # Save uploaded audio temporarily
            suffix = os.path.splitext(uploaded_file.name)[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:
                temp_file.write(uploaded_file.getbuffer())
                temp_path = temp_file.name

            # -----------------------------
            # Genre classification
            # -----------------------------

            st.subheader("Genre Classification")

            with st.spinner("Analyzing audio segments..."):

                segments = extract_segment_features(
                    temp_path,
                    segment_duration=segment_duration,
                    hop_duration=hop_duration
                )

                if not segments:
                    raise ValueError(
                        "No valid audio segments could be extracted."
                    )

                X = np.asarray(segments, dtype=np.float32)

                if X.shape[1] != 171:
                    raise ValueError(
                        f"Expected 171 features per segment, "
                        f"but received {X.shape[1]}."
                    )

                # Predict probabilities for every segment
                segment_probabilities = model.predict_proba(X)

                # Average probabilities across the entire song
                song_probabilities = np.mean(
                    segment_probabilities,
                    axis=0
                )

                best_index = int(np.argmax(song_probabilities))
                predicted_genre = classes[best_index]
                confidence = float(song_probabilities[best_index]) * 100

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Predicted Genre", predicted_genre.title())

            with col2:
                st.metric("Genre Confidence", f"{confidence:.2f}%")

            st.write(f"Analyzed {len(segments)} audio segments.")

            # -----------------------------
            # Genre probability chart
            # -----------------------------

            st.subheader("Genre Probability Distribution")

            sorted_indices = np.argsort(song_probabilities)

            fig, ax = plt.subplots(figsize=(9, 5))

            ax.barh(
                np.array(classes)[sorted_indices],
                song_probabilities[sorted_indices] * 100
            )

            ax.set_xlabel("Probability (%)")
            ax.set_ylabel("Genre")
            ax.set_title("Song Genre Predictions")
            ax.set_xlim(0, 100)

            st.pyplot(fig)
            plt.close(fig)

            # -----------------------------
            # Song recognition
            # -----------------------------

            st.subheader("Song Recognition")

            with st.spinner("Searching for song information..."):

                try:
                    result = recognize_song(temp_path)

                    if result:
                        st.success("Song identified!")

                        st.write(f"**Title:** {result['title']}")
                        st.write(f"**Artist:** {result['artist']}")
                        st.write(
                            f"**Recognition Confidence:** "
                            f"{result['confidence']}%"
                        )
                    else:
                        st.info(
                            "No matching song was found in AcoustID."
                        )

                except Exception as error:
                    st.warning(
                        f"Song recognition unavailable: {error}"
                    )

        except Exception as error:
            st.error(f"Analysis failed: {error}")

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)


# -----------------------------
# Footer
# -----------------------------

st.divider()

st.caption(
    "AI Music Intelligence | Machine Learning Project"
)
