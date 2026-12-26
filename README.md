<div align="center">

<img src="assets/readme-banner.webp" alt="Moodify AI — Feel it. Find it. Play it." width="100%" />

# Moodify AI

**Every feeling deserves its own soundtrack.**

Describe how you're feeling in your own words and discover music to match your mood.

<a href="https://react.dev/"><img src="assets/readme/badge-react.svg" alt="React 18" height="30" /></a>
<a href="https://fastapi.tiangolo.com/"><img src="assets/readme/badge-fastapi.svg" alt="FastAPI" height="30" /></a>
<a href="https://scikit-learn.org/"><img src="assets/readme/badge-sklearn.svg" alt="scikit-learn" height="30" /></a>
<a href="https://www.last.fm/api"><img src="assets/readme/badge-lastfm.svg" alt="Last.fm" height="30" /></a>

[**Try Moodify AI**](https://moodifyai-feel-it-find-it.vercel.app/) · [How it works](#how-it-works) · [Run locally](#running-locally)

<a href="https://moodifyai-feel-it-find-it.vercel.app/">
  <img src="assets/demo.gif" alt="Moodify AI frontend walkthrough: homepage, mood carousel and text detector" width="100%" />
</a>

<sub>Frontend walkthrough made from real screenshots of the deployed app. The recommendation backend was unavailable during capture, so no playlist result is shown.</sub>

</div>

<img src="assets/readme/ribbon.svg" alt="" width="100%" />

## How it works<img src="assets/readme/section-accent.svg" alt="" width="29" height="23" />

<img src="assets/readme/workflow.svg" alt="Text input → MiniLM embedding → logistic regression mood classifier → Last.fm recommendations. Six moods: happy, sad, angry, calm, romantic and anxious." width="100%" />

1. You type how you're feeling into the Detector.
2. The text is embedded with `all-MiniLM-L6-v2` via the Hugging Face Inference API, then classified into one of six moods by a `LogisticRegression` model trained on the GoEmotions dataset and additional calm sentences.
3. The detected mood is mapped to genre tags, which are sent to the Last.fm API to pull matching tracks.
4. The API requests up to 10 matching tracks from Last.fm and returns song names, artists and links for the playlist.

**Moods detected:** Happy, Sad, Angry, Calm, Romantic, Anxious

<img src="assets/readme/ribbon.svg" alt="" width="100%" />

## Tech stack<img src="assets/readme/section-accent.svg" alt="" width="29" height="23" />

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

<img src="assets/readme/ribbon.svg" alt="" width="100%" />

## Project structure<img src="assets/readme/section-accent.svg" alt="" width="29" height="23" />

```
moodify-ai/
├── assets/                     # README banner, demo and visual assets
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

<img src="assets/readme/ribbon.svg" alt="" width="100%" />

## Running locally<img src="assets/readme/section-accent.svg" alt="" width="29" height="23" />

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

<img src="assets/readme/ribbon.svg" alt="" width="100%" />

## API<img src="assets/readme/section-accent.svg" alt="" width="29" height="23" />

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

<img src="assets/readme/ribbon.svg" alt="" width="100%" />

## Deployment<img src="assets/readme/section-accent.svg" alt="" width="29" height="23" />

- **Backend** — The frontend is configured to use a Hugging Face Spaces endpoint; local development uses port `7860`.
- **Frontend** — Vercel.

<img src="assets/readme/ribbon.svg" alt="" width="100%" />

<div align="center">

<img src="assets/readme/section-accent.svg" alt="" width="28" height="28" />

**Built by [Samidha](https://github.com/Sami210105)**

*I believe music should meet you where you are, not where an algorithm thinks you should be.*

</div>
