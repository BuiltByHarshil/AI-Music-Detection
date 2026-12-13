
from feature_extraction import extract_features

features = extract_features("data/test_song.mp3")

print("Feature extraction successful!")
print("Number of features:", len(features))
print("Feature shape:", features.shape)
print("Extracted values:", features)
