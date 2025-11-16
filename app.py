import json
import os
import time
from typing import List, Dict

import openai
import requests
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from prompts import build_system_prompt

# Load environment variables and set up OpenAI client
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Load skill graph from JSON
with open("tzumi_skill_graph.json", "r") as f:
    SKILL_GRAPH = json.load(f)["paths"]


# -----------------------------
# Model helper functions
# -----------------------------

def format_messages_for_local(messages: List[Dict]) -> str:
    """
    Convert chat style messages into a single prompt string
    that a local model (like llama3.2 via Ollama) can use.
    """
    parts = []
    for m in messages:
        role = m.get("role", "")
        content = m.get("content", "")
        parts.append(f"{role.upper()}: {content}")
    parts.append("ASSISTANT:")
    return "\n".join(parts)


def call_local_fallback(messages: List[Dict]) -> str:
    """
    Call a local LLM running under Ollama as a backup.
    Assumes Ollama is running on http://localhost:11434
    with a model named 'llama3.2'.
    """
    prompt = format_messages_for_local(messages)

    try:
        resp = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.2",
                "prompt": prompt,
                "stream": False,
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "").strip() or (
            "SCENARIO:\nThe local model responded but gave an empty reply.\n\n"
            "QUESTION:\nTry sending your last answer again or restart the session.\n\n"
            "COACH:\n(Local fallback returned no content.)"
        )
    except Exception as e:
        return (
            "SCENARIO:\nBoth the cloud AI and the local fallback model had issues.\n\n"
            "QUESTION:\nCheck that Ollama is running and that your internet connection is stable, "
            "then try restarting the training session.\n\n"
            f"COACH:\n(Local fallback error: {str(e)})"
        )


def call_openai_primary(messages: List[Dict], max_retries: int = 3) -> str:
    """
    Call the OpenAI API with retry logic.
    Raises an exception if it still fails after retries.
    """
    last_error = None

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=messages,
                temperature=0.4,
            )
            return response.choices[0].message.content

        except openai.APIConnectionError as e:
            last_error = e
            # Exponential backoff: 1s, 2s, 4s
            time.sleep(1 * (2 ** attempt))

        except Exception as e:
            last_error = e
            break

    raise RuntimeError(f"OpenAI primary call failed: {last_error}")


def call_model(messages: List[Dict]) -> str:
    """
    First try OpenAI. If it fails for any reason,
    fall back to the local Llama model.
    """
    try:
        return call_openai_primary(messages)
    except Exception:
        return call_local_fallback(messages)


# -----------------------------
# Streamlit app configuration
# -----------------------------

st.set_page_config(
    page_title="Tzumi SkillLab",
    page_icon="🤖",
    layout="wide",
)

st.title("Tzumi SkillLab")
st.caption("AI powered vocational training for smart devices")

# Sidebar: choose path and module
path_key = st.sidebar.selectbox(
    "Choose training path",
    options=list(SKILL_GRAPH.keys()),
    format_func=lambda k: SKILL_GRAPH[k]["name"],
)

modules = SKILL_GRAPH[path_key]["modules"]
module = st.sidebar.selectbox(
    "Choose module",
    options=modules,
    format_func=lambda m: f'{m["id"]} - {m["name"]}',
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = ""


def reset_conversation():
    st.session_state.messages = []
    st.session_state.system_prompt = build_system_prompt(
        path_key,
        module["name"],
        module["description"],
    )
    # Seed conversation with system context and trainer intro
    st.session_state.messages.append(
        {
            "role": "system",
            "content": st.session_state.system_prompt,
        }
    )
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": (
                "SCENARIO:\nYou are starting a new training session.\n\n"
                "QUESTION:\nBriefly introduce yourself as the trainee and say what you want to learn in this module.\n\n"
                "COACH:\nStarting scenario."
            ),
        }
    )


st.sidebar.button("Start or reset session", on_click=reset_conversation)

# Auto reset on first load
if st.session_state.system_prompt == "":
    reset_conversation()

# Show current module info
st.subheader(module["name"])
st.write(module["description"])

# Chat display
chat_container = st.container()
with chat_container:
    for msg in st.session_state.messages:
        if msg["role"] == "system":
            continue
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# User input
user_input = st.chat_input("Type your answer or next step here...")


if user_input:
    # Append user message
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    # Call model (OpenAI first, then local fallback)
    with st.chat_message("assistant"):
        with st.spinner("Trainer thinking..."):
            reply = call_model(st.session_state.messages)
            st.session_state.messages.append(
                {"role": "assistant", "content": reply}
            )
            st.markdown(reply)

# Performance feedback
if st.button("Generate quick performance feedback"):
    # Take last 10 messages for context, ignoring system
    convo_snippet = st.session_state.messages[-10:]
    convo_text = "\n".join(
        f'{m["role"]}: {m["content"]}'
        for m in convo_snippet
        if m["role"] != "system"
    )

    eval_prompt = [
        {
            "role": "system",
            "content": (
                "You are an evaluator for Tzumi SkillLab. Rate the trainee so far."
            ),
        },
        {
            "role": "user",
            "content": (
                "Conversation so far:\n\n"
                + convo_text
                + "\n\nRate the trainee from 1 to 5 on technical accuracy, "
                  "safety, communication, and decision making. "
                  "Then give three bullets of what they did well and three bullets to improve."
            ),
        },
    ]

    with st.spinner("Evaluating performance..."):
        eval_text = call_model(eval_prompt)

    st.subheader("Performance feedback")
    st.markdown(eval_text)
