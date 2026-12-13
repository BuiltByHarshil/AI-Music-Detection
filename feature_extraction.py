import librosa
import numpy as np


def _summarize_2d(matrix):
    """Return mean and std across time frames for each feature row."""
    return np.concatenate([
        np.mean(matrix, axis=1),
        np.std(matrix, axis=1)
    ])


def _compute_window_features(y_seg, sr):
    """Compute acoustic features for a single audio segment."""
    if len(y_seg) < sr:  # Skip tiny tail segments shorter than 1 second
        return None

    # Pad very short segments so STFT/spectral_contrast don't warn or fail
    min_len = 2048
    if len(y_seg) < min_len:
        y_seg = np.pad(y_seg, (0, min_len - len(y_seg)))

    features = []

    # 1. MFCCs + Delta + Delta-Delta (timbre + temporal dynamics)
    mfcc = librosa.feature.mfcc(y=y_seg, sr=sr, n_mfcc=20)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    features.extend(_summarize_2d(mfcc))
    features.extend(_summarize_2d(mfcc_delta))
    features.extend(_summarize_2d(mfcc_delta2))

    # 2. Chroma (harmonic / pitch-class distribution)
    chroma = librosa.feature.chroma_stft(y=y_seg, sr=sr)
    features.extend(_summarize_2d(chroma))

    # 3. Spectral Contrast (peak-to-valley energy across sub-bands)
    contrast = librosa.feature.spectral_contrast(y=y_seg, sr=sr)
    features.extend(_summarize_2d(contrast))

    # 4. Spectral Centroid, Bandwidth & Rolloff
    centroid = librosa.feature.spectral_centroid(y=y_seg, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y_seg, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y_seg, sr=sr)
    for spec_feat in (centroid, bandwidth, rolloff):
        features.extend([
            float(np.mean(spec_feat)),
            float(np.std(spec_feat))
        ])

    # 5. Zero Crossing Rate & RMS Energy
    zcr = librosa.feature.zero_crossing_rate(y=y_seg)
    rms = librosa.feature.rms(y=y_seg)
    features.extend([
        float(np.mean(zcr)),
        float(np.std(zcr)),
        float(np.mean(rms)),
        float(np.std(rms))
    ])

    # 6. Onset Strength & Tempo
    onset_env = librosa.onset.onset_strength(y=y_seg, sr=sr)
    features.extend([
        float(np.mean(onset_env)),
        float(np.std(onset_env))
    ])

    tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    features.append(float(np.asarray(tempo).reshape(-1)[0]))

    arr = np.array(features, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def extract_features(audio_path):
    """Extract full-track (up to 30s) feature vector."""
    y, sr = librosa.load(audio_path, duration=30, sr=22050)
    if len(y) == 0:
        raise ValueError("Audio file is empty.")

    feats = _compute_window_features(y, sr)
    if feats is None:
        raise ValueError("Audio clip too short to extract features.")
    return feats


def extract_segment_features(audio_path, segment_duration=4.0, hop_duration=2.0):
    """Extract feature vectors across overlapping windows of a track."""
    y, sr = librosa.load(audio_path, duration=30, sr=22050)
    if len(y) == 0:
        raise ValueError("Audio file is empty.")

    seg_samples = int(segment_duration * sr)
    hop_samples = int(hop_duration * sr)

    if len(y) <= seg_samples:
        single = _compute_window_features(y, sr)
        return [single] if single is not None else []

    segment_vectors = []
    for start in range(0, len(y) - seg_samples + 1, hop_samples):
        chunk = y[start:start + seg_samples]
        vec = _compute_window_features(chunk, sr)
        if vec is not None:
            segment_vectors.append(vec)

    return segment_vectors