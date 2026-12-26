# Gen AI Internship — Day 4: LLM APIs & AI Chat Application

## Overview
A full-stack AI Chat Application built with Python, Streamlit, Pydantic, and the Google Gemini API (`google-genai`).

## Features Implemented
- **API & Auth:** Secure environment variable management (`.env` locally, Streamlit Secrets in production).
- **Conversation & Parameters:** Persistent multi-turn chat history, customizable system instructions, temperature, and max output token controls.
- **Structured Output & Reliability:** Toggleable Pydantic JSON schema enforcement, `APIError` exception handling, and live token/cost tracking.
- **Interactive UI:** Clean chat interface with history reset and real-time usage metrics.

## Run Locally
```bash
pip install -r requirements.txt
cp .env.example .env
# Add your GEMINI_API_KEY inside .env
streamlit run app.py
