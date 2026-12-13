import os
import numpy as np
import joblib

from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.svm import SVC
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

from feature_extraction import extract_segment_features


# Dataset and model paths
DATASET_PATH = "data/genres_original"
MODEL_PATH = "models"

# Music genres
genres = [
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
]


def load_dataset(segment_duration=4.0, hop_duration=2.0):
    """Load dataset as overlapping audio segments while tracking song-level groups."""
    features = []
    labels = []
    groups = []

    print("Loading music dataset into overlapping segments...")
    song_id = 0

    for genre in genres:
        genre_path = os.path.join(DATASET_PATH, genre)
        if not os.path.isdir(genre_path):
            print(f"Warning: directory not found: {genre_path}")
            continue

        for file in sorted(os.listdir(genre_path)):
            if file.endswith(".wav"):
                file_path = os.path.join(genre_path, file)
                try:
                    segments = extract_segment_features(
                        file_path,
                        segment_duration=segment_duration,
                        hop_duration=hop_duration,
                    )
                    if not segments:
                        print(f"Skipping {file}: no valid segments extracted")
                        continue

                    for seg_vec in segments:
                        features.append(seg_vec)
                        labels.append(genre)
                        groups.append(song_id)

                    song_id += 1
                except Exception as error:
                    print(f"Skipping {file}: {error}")

        print(f"Loaded {genre} (cumulative tracks: {song_id})")

    return (
        np.array(features, dtype=np.float32),
        np.array(labels),
        np.array(groups),
    )


def evaluate_song_level(model, X_test, y_test, groups_test, classes):
    """Aggregate segment predicted probabilities per track (soft voting) for song-level accuracy."""
    seg_probs = model.predict_proba(X_test)
    unique_songs = np.unique(groups_test)

    y_true_songs = []
    y_pred_songs = []

    for sid in unique_songs:
        mask = groups_test == sid
        avg_prob = np.mean(seg_probs[mask], axis=0)
        pred_class = classes[np.argmax(avg_prob)]
        true_class = y_test[mask][0]

        y_true_songs.append(true_class)
        y_pred_songs.append(pred_class)

    return np.array(y_true_songs), np.array(y_pred_songs)


def train_models():
    X, y, groups = load_dataset(segment_duration=4.0, hop_duration=2.0)

    if len(X) == 0:
        raise ValueError("No audio features were extracted.")

    print("\nDataset loaded successfully!")
    print("Total segments:", len(X))
    print("Total tracks:", len(np.unique(groups)))
    print("Feature count:", X.shape[1])

    # Leakage-free stratified split grouped by original song ID (80/20 split via 5 folds)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(sgkf.split(X, y, groups))

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train, groups_test = groups[train_idx], groups[test_idx]

    classes = np.unique(y)
    os.makedirs(MODEL_PATH, exist_ok=True)

    best_model = None
    best_song_accuracy = 0.0
    best_name = ""

    # 1. Baseline & Tree Ensembles
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=400,
            max_depth=None,
            random_state=42,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=42,
        ),
    }

    trained_models = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model

        seg_preds = model.predict(X_test)
        seg_acc = accuracy_score(y_test, seg_preds)

        y_true_song, y_pred_song = evaluate_song_level(
            model, X_test, y_test, groups_test, classes
        )
        song_acc = accuracy_score(y_true_song, y_pred_song)

        print(f"{name} Segment Accuracy: {seg_acc * 100:.2f}%")
        print(f"{name} Song-Level Accuracy: {song_acc * 100:.2f}%")
        print("\nSong-Level Classification Report:")
        print(classification_report(y_true_song, y_pred_song))

        if song_acc > best_song_accuracy:
            best_song_accuracy = song_acc
            best_model = model
            best_name = name

    # 2. Tuned SVM with Yeo-Johnson PowerTransformer + StandardScaler & Group-Aware CV
    print("\nTuning SVM model with group-aware cross-validation...")

    svm_pipeline = Pipeline([
        ("power", PowerTransformer(method="yeo-johnson")),
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            probability=True,
            random_state=42,
        )),
    ])

    parameters = {
        "classifier__C": [1, 10, 50, 100, 300],
        "classifier__gamma": ["scale", 0.01, 0.005, 0.001],
    }

    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        svm_pipeline,
        parameters,
        cv=inner_cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )

    grid_search.fit(X_train, y_train, groups=groups_train)

    svm_model = grid_search.best_estimator_
    trained_models["Tuned SVM"] = svm_model

    seg_preds = svm_model.predict(X_test)
    seg_acc = accuracy_score(y_test, seg_preds)

    y_true_song, y_pred_song = evaluate_song_level(
        svm_model, X_test, y_test, groups_test, classes
    )
    svm_song_acc = accuracy_score(y_true_song, y_pred_song)

    print("\nBest SVM Parameters:")
    print(grid_search.best_params_)
    print(f"Tuned SVM Segment Accuracy: {seg_acc * 100:.2f}%")
    print(f"Tuned SVM Song-Level Accuracy: {svm_song_acc * 100:.2f}%")
    print("\nTuned SVM Song-Level Classification Report:")
    print(classification_report(y_true_song, y_pred_song))

    if svm_song_acc > best_song_accuracy:
        best_song_accuracy = svm_song_acc
        best_model = svm_model
        best_name = "Tuned SVM"

    # 3. Soft Voting Ensemble combining top diverse model families
    print("\nTraining Soft Voting Ensemble...")
    ensemble = VotingClassifier(
        estimators=[
            ("svm", trained_models["Tuned SVM"]),
            ("et", trained_models["Extra Trees"]),
            ("hgb", trained_models["HistGradientBoosting"]),
        ],
        voting="soft",
        weights=[2, 1, 1],
        n_jobs=-1,
    )
    ensemble.fit(X_train, y_train)

    seg_preds = ensemble.predict(X_test)
    seg_acc = accuracy_score(y_test, seg_preds)

    y_true_song, y_pred_song = evaluate_song_level(
        ensemble, X_test, y_test, groups_test, classes
    )
    ens_song_acc = accuracy_score(y_true_song, y_pred_song)

    print(f"Soft Voting Ensemble Segment Accuracy: {seg_acc * 100:.2f}%")
    print(f"Soft Voting Ensemble Song-Level Accuracy: {ens_song_acc * 100:.2f}%")
    print("\nSoft Voting Ensemble Song-Level Classification Report:")
    print(classification_report(y_true_song, y_pred_song))

    if ens_song_acc > best_song_accuracy:
        best_song_accuracy = ens_song_acc
        best_model = ensemble
        best_name = "Soft Voting Ensemble"

    # Save best model along with metadata needed for song-level inference
    model_file = os.path.join(MODEL_PATH, "best_model.pkl")
    artifact = {
        "model": best_model,
        "classes": classes,
        "segment_duration": 4.0,
        "hop_duration": 2.0,
    }
    joblib.dump(artifact, model_file)

    print("\n" + "=" * 40)
    print("TRAINING COMPLETED")
    print("=" * 40)
    print("Best Model:", best_name)
    print(f"Best Song-Level Accuracy: {best_song_accuracy * 100:.2f}%")
    print("Model saved at:", model_file)


if __name__ == "__main__":
    train_models()