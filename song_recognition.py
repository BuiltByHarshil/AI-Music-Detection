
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
        matches = acoustid.match(API_KEY, audio_path)

        if not matches:
            return None

        best_match = max(matches, key=lambda match: match[0])

        return {
            "title": best_match[2],
            "artist": best_match[3],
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
