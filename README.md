# AI Music Intelligence

An AI-powered music analysis system that combines **audio fingerprinting, machine learning, and digital signal processing** to recognize songs, classify music genres, and extract meaningful insights from audio.

The project explores multiple approaches to music understanding, from identifying tracks through audio fingerprints to analysing their underlying musical characteristics using machine learning.

## Features

- **Song Recognition** – Identify songs and artists using Chromaprint fingerprinting and the AcoustID API.
- **Genre Classification** – Predict music genres using machine learning models trained on extracted audio features.
- **Audio Feature Extraction** – Extract musical characteristics such as MFCCs, chroma, spectral contrast, tempo, and energy.
- **Audio Analysis** – Examine the acoustic properties and patterns of uploaded audio files.
- **Interactive Interface** – Upload audio files and explore analysis results through a Streamlit web application.

## Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Audio Processing | Librosa, NumPy |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Web Interface | Streamlit |
| Song Recognition | Chromaprint, AcoustID API |

## Project Structure

```text
AI-Music-Intelligence/
│
├── data/                    # Audio datasets and extracted features
├── models/                  # Trained machine learning models
├── results/                 # Evaluation results and visualizations
├── utils/                   # Helper functions and utilities
│
├── app.py                   # Streamlit application
├── train.py                 # Model training pipeline
├── feature_extraction.py    # Audio feature extraction
├── song_recognition.py      # Song identification module
├── test_recognition.py      # Song recognition tests
│
├── requirements.txt         # Project dependencies
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/BuiltByHarshil/AI-Music-Intelligence.git
cd AI-Music-Intelligence
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Configuration

Song recognition requires an AcoustID application key.

1. Obtain an API key from [AcoustID](https://acoustid.org/).
2. Create a `.env` file in the project root.
3. Add your application key:

```env
ACOUSTID_CLIENT_KEY=your_acoustid_application_key
```

**Chromaprint Setup**

Install [Chromaprint](https://github.com/acoustid/chromaprint) and ensure that `fpcalc` is accessible through your system PATH.

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser, allowing you to upload audio and explore the available music analysis features.

## Machine Learning Pipeline

The project follows a modular audio analysis pipeline:

1. **Audio Input** – Load audio files for processing.
2. **Preprocessing** – Prepare audio signals for feature extraction.
3. **Feature Extraction** – Extract MFCCs, chroma, spectral contrast, tempo, and other relevant features.
4. **Model Training** – Train machine learning models using extracted features.
5. **Prediction** – Classify uploaded audio into its predicted music genre.
6. **Song Identification** – Generate audio fingerprints and query AcoustID to identify matching tracks.

## Project Status

<ins>Active Development</ins>

The project is being developed incrementally, with a focus on improving genre classification performance, expanding song recognition capabilities, and building a unified music analysis interface.

Planned improvements include:

- Experimenting with pretrained audio embedding models.
- Improving genre classification accuracy.
- Expanding audio analysis capabilities.
- Integrating song recognition and genre classification into a unified workflow.
- Enhancing the Streamlit interface.

## Author

**BuiltByHarshil**

[GitHub](https://github.com/BuiltByHarshil)
