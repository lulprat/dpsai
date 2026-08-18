# Textbook AI

A dark-mode school AI starter built around textbook-grounded retrieval.

## Architecture

Browser -> FastAPI backend -> textbook retrieval -> model -> grounded answer

## Why RAG instead of fine-tuning?

For a requirement like "answers must only come from our textbooks", retrieval-augmented generation is the stronger core architecture. Textbooks stay in a controlled knowledge store and are retrieved for each question. Fine-tuning can help style/behavior, but it should not be treated as the textbook database.

## Local setup

1. Create a Python virtual environment:
   python -m venv .venv

2. Activate it.

3. Install dependencies:
   pip install -r requirements.txt

4. Set environment variables:
   OPENAI_API_KEY=your_api_key
   TEXTBOOK_VECTOR_STORE_ID=your_vector_store_id

5. Run:
   uvicorn main:app --reload

6. Open:
   http://127.0.0.1:8000

## Production hardening

- Keep API keys on the server, never in browser JavaScript.
- Separate classes, subjects, boards, academic years, and editions.
- Only allow approved textbook documents into the retrieval store.
- Preserve page/chapter metadata during ingestion.
- Add a retrieval threshold / "no evidence" refusal.
- Return source citations with every answer.
- Build an evaluation set of textbook questions and non-textbook questions.
- Add authentication before allowing anyone to upload or replace curriculum files.


## Frontend redesign

The current frontend is a dark, centered, ChatGPT-style layout with:
- a narrow left curriculum sidebar,
- centered welcome screen,
- compact suggestion cards,
- floating rounded message composer,
- responsive mobile sidebar,
- dark gray surfaces instead of white browser defaults.

Open `index.html` through the FastAPI server rather than `file://` so `/api/ask` can be reached.
