import os
import json
import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List
from google import genai
from google.genai import types
from google.genai.errors import APIError

# --- OBJECTIVE 1: Authentication & Environment Variables ---
load_dotenv()

def get_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "")

api_key = get_api_key()
MODEL_ID = "gemini-3.5-flash-lite"

# --- OBJECTIVE 3: Structured Output Schema ---
class StructuredReply(BaseModel):
    answer: str = Field(description="Direct, clear answer to the user")
    key_points: List[str] = Field(description="Up to 3 concise takeaways")
    confidence: str = Field(description="High, Medium, or Low")

# --- OBJECTIVE 4: Basic UI Setup ---
st.set_page_config(page_title="Day 4: AI Chat App", page_icon="🤖", layout="wide")
st.title("🤖 AI Chat Application")

# Session State for Chat History & Cost Tracking
if "messages" not in st.session_state:
    st.session_state.messages = []
if "total_input_tokens" not in st.session_state:
    st.session_state.total_input_tokens = 0
if "total_output_tokens" not in st.session_state:
    st.session_state.total_output_tokens = 0

# --- OBJECTIVE 2 & 3: Sidebar Controls (Parameters, System Prompt, Cost) ---
with st.sidebar:
    st.header("⚙️ Configuration")
    system_instruction = st.text_area(
        "Custom System Instructions",
        value="You are a helpful, concise AI assistant.",
        height=100,
    )
    temperature = st.slider("Temperature", 0.0, 2.0, 0.7, 0.1)
    max_tokens = st.slider("Max Output Tokens", 100, 2048, 512, 64)
    structured_mode = st.toggle("Structured JSON Mode", value=False)

    st.divider()
    st.subheader("💰 Token & Cost Tracker")
    # Estimated rates per 1M tokens (Flash-Lite tier)
    est_cost = (st.session_state.total_input_tokens * 0.075 / 1_000_000) + (
        st.session_state.total_output_tokens * 0.30 / 1_000_000
    )
    st.metric("Input Tokens", st.session_state.total_input_tokens)
    st.metric("Output Tokens", st.session_state.total_output_tokens)
    st.metric("Est. Cost (USD)", f"${est_cost:.6f}")

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.total_input_tokens = 0
        st.session_state.total_output_tokens = 0
        st.rerun()

# Check API Key
if not api_key:
    st.error("Missing `GEMINI_API_KEY`. Add it to `.env` locally or Streamlit Secrets in the cloud.")
    st.stop()

client = genai.Client(api_key=api_key)

# Display Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("is_json"):
            st.json(json.loads(msg["content"]))
        else:
            st.markdown(msg["content"])

# --- OBJECTIVE 2, 3 & 4: User Input, History, API Call & Error Handling ---
if prompt := st.chat_input("Ask me anything..."):
    # Append and display user message
    st.session_state.messages.append({"role": "user", "content": prompt, "is_json": False})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Convert history to Gemini Content format (assistant -> model)
    contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part.from_text(text=m["content"])],
        )
        for m in st.session_state.messages
    ]

    # Build Model Configuration
    config_params = {
        "system_instruction": system_instruction,
        "temperature": temperature,
        "max_output_tokens": max_tokens,
    }
    if structured_mode:
        config_params["response_mime_type"] = "application/json"
        config_params["response_schema"] = StructuredReply

    # Robust Error Handling
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = client.models.generate_content(
                    model=MODEL_ID,
                    contents=contents,
                    config=types.GenerateContentConfig(**config_params),
                )
                reply_text = response.text

                # Update Token Usage
                if response.usage_metadata:
                    st.session_state.total_input_tokens += response.usage_metadata.prompt_token_count or 0
                    st.session_state.total_output_tokens += response.usage_metadata.candidates_token_count or 0

                # Render Response
                if structured_mode:
                    st.json(json.loads(reply_text))
                else:
                    st.markdown(reply_text)

                st.session_state.messages.append(
                    {"role": "assistant", "content": reply_text, "is_json": structured_mode}
                )
                st.rerun()

            except APIError as e:
                st.error(f"API Error ({e.code}): {e.message}")
            except json.JSONDecodeError:
                st.error("Failed to parse structured JSON response. Try disabling JSON mode or retrying.")
            except Exception as e:
                st.error(f"Unexpected Error: {str(e)}")
