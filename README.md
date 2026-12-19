# SIF Sentinel AI — separated structure

The supplied `base.py` is a Streamlit monolith. It does not contain literal HTML, CSS, or browser-side JavaScript. Streamlit generates the web UI from Python, so there is no original HTML/CSS/JS to extract without inventing code.

## Structure

- `frontend/app.py` — Streamlit presentation layer, widgets, UI event handling, session state, and client-facing rendering.
- `backend/ai_engine.py` — TF-IDF + Logistic Regression model and SIF phrase detection.
- `backend/alerts.py` — Twilio SMS integration and environment-variable handling.
- `backend/routing.py` — dangerous-location Google Maps route URL construction.
- `backend/storage.py` — JSON report persistence.
- `shared/constants.py` — training data, labels, SIF phrases, and recommended controls shared by the presentation/backend layers.
- `data/reports.json` — runtime report storage; created when reports are saved.
- `.env.example` — environment-variable names only.
- `requirements.txt` — Python dependencies.
- `ORIGINAL_base.py` — exact original source supplied by the user.

## Run

From the project root:

    pip install -r requirements.txt
    streamlit run frontend/app.py

Because imports use the project root (`backend`, `shared`), run the command from this directory.

## Important architectural note

This remains a Streamlit full-stack application: `frontend/app.py` is the UI/presentation layer but it executes in Python on the server. The supplied source has no separate REST/GraphQL API and no literal frontend JavaScript.

For a true browser frontend/backend split, progressively move the analysis operation behind a REST API (for example FastAPI), then move persistence and SMS behind backend services. A React/Vue frontend can then call the API using an environment-configured base URL. Add CORS on the API for the frontend origin and keep Twilio secrets server-side.
