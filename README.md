# Agentic Profile Matching

AI Resume Matching Agent System built with Python, LangGraph, LangChain, FAISS, and Streamlit.

## Features

- Job description parsing and requirement extraction
- Natural-language requirement handling for queries such as "Find me candidates with React and 3+ years experience"
- Candidate ranking and explainable match reports with strengths, gaps, and suggestions
- Human feedback loop and reranking
- Streamlit conversational interface with candidate comparison and reasoning trace
- PDF/DOCX/TXT resume ingestion
- Modular clean architecture with typed Pydantic state
- Unit tests with pytest

## Installation

1. Create a Python 3.11+ virtual environment.
2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

3. Run the Streamlit app:

```bash
streamlit run streamlit_app.py
```

## Project Structure

- `agentic_profile_matching/` — core package implementation
- `streamlit_app.py` — web UI for job matching and feedback
- `data/resumes/` — sample resume corpus
- `tests/` — unit tests

## Usage

- Paste a job description into the app
- View extracted requirements, ranked candidates, and explanations
- Add feedback to rerank candidates dynamically

## Notes

- `OPENAI_API_KEY` can be provided as an environment variable for optional LLM prompts
- The architecture uses LangGraph for workflow orchestration and state management
