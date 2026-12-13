
import os
import acoustid
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("ACOUSTID_CLIENT_KEY")


def recognize_song(audio_path):

    if not API_KEY:
        raise ValueError("AcoustID API key not found in .env file.")

    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        matches = list(acoustid.match(API_KEY, audio_path))

        # Handle empty API responses
        if not matches:
            return None

        # Keep only valid matches with a recording ID
        valid_matches = [
            match for match in matches
            if match and len(match) >= 4 and match[1]
        ]

        if not valid_matches:
            return None

        best_match = max(valid_matches, key=lambda match: match[0])

        return {
            "title": best_match[2] or "Unknown title",
            "artist": best_match[3] or "Unknown artist",
            "recording_id": best_match[1],
            "confidence": round(best_match[0] * 100, 2)
        }

    except acoustid.NoBackendError:
        raise RuntimeError(
            "Chromaprint was not found. Check your fpcalc installation."
        )

    except acoustid.FingerprintGenerationError as error:
        raise RuntimeError(f"Could not process audio: {error}")

    except acoustid.WebServiceError as error:
        raise RuntimeError(f"AcoustID API error: {error}")
