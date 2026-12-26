<div align="center">

<img src="assets/readme-banner.webp" alt="Moodify AI — Feel it. Find it. Play it." width="100%" />

# Moodify AI

**Every feeling deserves its own soundtrack.**

Describe how you're feeling in your own words and discover music to match your mood.

[![React](https://img.shields.io/badge/React-18-61DAFB?style=flat-square&logo=react&logoColor=black)](https://react.dev/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Last.fm](https://img.shields.io/badge/Last.fm-D51007?style=flat-square&logo=lastdotfm&logoColor=white)](https://www.last.fm/api)

[**Try Moodify AI**](https://moodifyai-feel-it-find-it.vercel.app/) · [How it works](#how-it-works) · [Run locally](#running-locally)

<a href="https://moodifyai-feel-it-find-it.vercel.app/">
  <img src="assets/demo.gif" alt="Moodify AI frontend walkthrough: homepage, mood carousel and text detector" width="100%" />
</a>

<sub>Frontend walkthrough made from real screenshots of the deployed app. The recommendation backend was unavailable during capture, so no playlist result is shown.</sub>

</div>

---

## How it works

1. You type how you're feeling into the Detector.
2. The text is embedded with `all-MiniLM-L6-v2` via the Hugging Face Inference API, then classified into one of six moods by a `LogisticRegression` model trained on the GoEmotions dataset and additional calm sentences.
3. The detected mood is mapped to genre tags, which are sent to the Last.fm API to pull matching tracks.
4. The API requests up to 10 matching tracks from Last.fm and returns song names, artists and links for the playlist.

**Moods detected:** Happy, Sad, Angry, Calm, Romantic, Anxious

---

## Tech stack

**Frontend**
- React (Vite)
- Custom scroll-driven scene architecture — a shared `ScrollContext` + scroll-progress hook drives section transitions with plain JS math (no GSAP/Lenis/animation libraries)
- Vanilla CSS

**Backend**
- FastAPI
- `sentence-transformers` for training; Hugging Face Inference API for runtime text embeddings
- `scikit-learn` (LogisticRegression) for mood classification, persisted with `joblib`
- Last.fm API for track recommendations
- Configured to call a Hugging Face Spaces backend

---

## Project structure

```
moodify-ai/
├── client/
│   ├── src/
│   │   ├── App.jsx              # Scene layout + nav dots
│   │   ├── ScrollContext.jsx    # Shared scroll progress provider
│   │   ├── useScrollProgress.js # clamp / remap / lerp helpers
│   │   ├── components/
│   │   │   ├── Navbar.jsx
│   │   │   ├── Hero.jsx
│   │   │   ├── MoodsSection.jsx # Auto-playing mood carousel
│   │   │   ├── Detector.jsx     # Text input → mood + playlist
│   │   │   └── AboutFooter.jsx
│   │   ├── assets/images/       # Mood GIFs
│   │   ├── index.css
│   │   └── main.jsx
│   └── package.json
│
└── server/
    ├── main.py                  # FastAPI app (/detect-mood, /recommendations)
    ├── emotion_song_model.pkl   # Trained classifier
    ├── calm_sentences.txt       # Extra training data (class imbalance fix)
    ├── emotion_song_model.py    # Model training script
    └── requirements.txt
```

---

## Running locally

### Backend

```bash
cd server
pip install -r requirements.txt
```

Create a `.env` file:

```
LASTFM_API_KEY=your_lastfm_api_key
HF_API_KEY=your_hugging_face_token
```

Run the server:

```bash
uvicorn main:app --reload --port 7860
```

### Frontend

```bash
cd client
npm install
npm run dev
```

For local development, update the recommendation URL in `client/src/components/Detector.jsx` to `http://localhost:7860/recommendations`. The FastAPI server permits the default Vite origin (`http://localhost:5173`).

---

## API

### `POST /recommendations`

**Request**
```json
{ "text": "I can't stop smiling today" }
```

**Response**
```json
{
  "mood": "happy",
  "songs": [
    { "name": "...", "artist": "...", "url": "..." }
  ]
}
```

### `POST /detect-mood`

Returns just the predicted mood for a given text, without song recommendations.

---

## Deployment

- **Backend** — The frontend is configured to use a Hugging Face Spaces endpoint; local development uses port `7860`.
- **Frontend** — Vercel.

---

Built by [Samidha](https://github.com/Sami210105) 

I believe music should meet you where you are, not where an algorithm thinks you should be.
