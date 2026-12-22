# Kaizen (ASAPP) — AI Airline Customer Service Assistant

A full-stack AI assistant that classifies customer-service intents using a fine-tuned Transformer model, applies **confidence-gated human feedback logging**, and answers follow-up questions through a **Retrieval-Augmented Generation (RAG)** pipeline powered by Gemini.

> **Project identity**: *Kaizen* and *ASAPP* refer to the same team project (`EgoisticPotato/Kaizen`, fork of `Steve-B17/Team_Kaizen`).

---

## Key Features

- **18-Class Intent Classification (`POST /predict`)**: Predicts customer intent with confidence score across airline support categories (*Cancel Trip*, *Cancellation Policy*, *Carry On Luggage Faq*, *Change Flight*, *Check In Luggage Faq*, *Complaints*, *Damaged Bag*, *Discounts*, *Fare Check*, *Flight Status*, *Flights Info*, *Insurance*, *Medical Policy*, *Missing Bag*, *Pet Travel*, *Prohibited Items Faq*, *Seat Availability*, *Sports Music Gear*).
  - Local evaluation report (`backend/intent_model/evaluation_metrics.json`): **1.00 accuracy / macro-F1** across 216 held-out test utterances (note: synthetic/curated evaluation split—validate on real production traffic before deployment).
- **Confidence-Gated Feedback Loop (`POST /feedback`)**: Logs user confirmations/corrections for retraining. When model confidence is **≥ 85% (`CONFIDENCE_THRESHOLD = 0.85`)** and a user flags a prediction as wrong, the API preserves the model's prediction (`prediction_kept: true`) while noting the feedback; below 85%, user corrections are recorded directly.
- **Intent-Scoped RAG Q&A (`POST /rag-answer`)**: Retrieves relevant knowledge-base documents for the classified intent and generates grounded answers via Gemini.
- **Training & Ingestion Pipeline**: Includes dataset generation notebook (`notebooks/dataset_generator.ipynb`), training runner (`run_training_pipeline.py`), evaluation (`evaluate_model.py`), and knowledge ingestion script (`scripts/ingest_data.py`).
- **Deliverables**: Architecture diagram, demo video, presentation deck, and runbook in `DELIVERABLES/`.

---

## Tech Stack

- **Frontend**: React, Tailwind CSS (`frontend/`)
- **Backend**: Python, FastAPI, Pydantic, PyTorch, Hugging Face Transformers, LangChain, Gemini LLM (`backend/`)

---

## Project Structure

```
Kaizen / ASAPP/
├── backend/
│   ├── main.py                      # FastAPI routes (/health, /intents, /rag-intents, /predict, /feedback, /rag-answer)
│   ├── app/
│   │   ├── predict.py               # Intent classifier wrapper
│   │   ├── feedback.py              # Feedback logger
│   │   ├── rag_service.py           # RAG retrieval + Gemini generation
│   │   └── retrain.py               # Retraining utility
│   ├── intent_model/                # Fine-tuned model weights, tokenizer, id2label, evaluation_metrics.json
│   ├── notebooks/dataset_generator.ipynb
│   ├── scripts/ingest_data.py
│   ├── train_model.py / evaluate_model.py / run_training_pipeline.py
│   └── requirements.txt
├── frontend/                        # React + Tailwind CSS client
└── DELIVERABLES/                    # architecture_diagram.png, demo.mp4, Hackathon ps1.pptx, RUNBOOK.md
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Returns server status, `classifier_loaded`, and `rag_available` |
| `GET` | `/intents` | Lists all 18 intent labels |
| `GET` | `/rag-intents` | Maps human-readable intents to RAG knowledge-base keys |
| `POST` | `/predict` | Classifies `{"utterance": "..."}` → `predicted_intent` + `confidence` |
| `POST` | `/feedback` | Logs feedback with confidence-threshold (`0.85`) gating |
| `POST` | `/rag-answer` | Answers `{"query": "...", "intent": "..."}` via RAG + Gemini |

---

## Setup & Running Locally

### 1. Backend
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
uvicorn main:app --reload
```
Server runs at `http://127.0.0.1:8000` (configure required API keys in `backend/.env`).

Optional — run training pipeline:
```bash
python run_training_pipeline.py
```

### 2. Frontend
```bash
cd frontend
npm install
npm start
```
Open `http://localhost:3000` (CORS allows ports `3000` and `5173`).

See [`DELIVERABLES/RUNBOOK.md`](./DELIVERABLES/RUNBOOK.md) for the step-by-step operations runbook.
