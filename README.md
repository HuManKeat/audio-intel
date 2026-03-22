# Audio Intel

*Sorry, boring name...*

Audio Intel is a multimodal tool that takes in any audio file and analyzes it. In my humble opinion, the summary it does is quite comprehensive, covering everything asked for in the assessment, viz "a summary, key action items, sentiment trends, or topic tagging", and goes further. Some additional quality-of-life features include segmented language recognition, clear delineation between each speaker, and offers a profile of the speaker by identifying the attitudes, dynamics, and the role of the speaker, if it is discernable.

1. Frontend and backend interaction written in FastAPI.

2. Gemini Flash Lite 3.5 for transcription and source-to-English translation, with per-utterance language recognition. Also for timestamping.

3. pyannote API for diarization and timestamp.

4. Gemma 3 for intelligence analysis

![demo](image.png)

## Quick Start

### 1. Prerequisites

- A [Google AI Studio](https://aistudio.google.com) API key (`GEMINI_API_KEY`)
- A [pyannote](https://docs.pyannote.ai/quickstart) API key (`PYANNOTE_API_KEY`) for speaker diarization

### 2. Configure

Edit .env and fill in your keys

### 3. Run

The app will be available at **http://localhost:8000**.

---
