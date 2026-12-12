# AI Music Intelligence

An AI-powered music analysis application that combines audio fingerprinting, machine learning, and audio signal processing to identify songs and analyse their musical characteristics.

## Features

- **Song Recognition:** Identify songs and artists using Chromaprint and the AcoustID API.
- **Genre Classification:** Classify music into different genres using machine learning.
- **Audio Feature Extraction:** Analyse MFCC, chroma, spectral contrast, tempo, and energy.
- **Interactive Interface:** Upload and analyse audio through a Streamlit application.

## Technologies Used

- Python
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Streamlit
- Chromaprint
- AcoustID API
- Matplotlib
- Seaborn

## Project Structure

```text
AI-Music-Intelligence/
├── data/
├── models/
├── results/
├── utils/
├── app.py
├── train.py
├── feature_extraction.py
├── song_recognition.py
├── test_recognition.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/BuiltByHarshil/AI-Music-Intelligence.git
cd AI-Music-Intelligence
```

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate the environment:

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the project root:

```env
ACOUSTID_CLIENT_KEY=your_acoustid_application_key
```

Install Chromaprint separately and ensure `fpcalc` is accessible through PATH.

## Running the Application

```bash
streamlit run app.py
```

## Project Status

Currently implementing song recognition and audio feature extraction. Genre classification and the complete Streamlit interface are under development.

## Author

BuiltByHarshil