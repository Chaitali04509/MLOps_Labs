"""Streamlit demo for the customer service bot. Run with: streamlit run app.py"""
import os

import streamlit as st
from dotenv import load_dotenv
from src.customer_service_bot import DEFAULT_MODEL, EXAMPLE_DATABASE, VALID_TONES, CustomerServiceBot

load_dotenv()

st.set_page_config(page_title="Customer Service Reply Generator", layout="wide")
st.title("Customer Service Reply Generator")
st.caption(
    "Few-shot prompting with the OpenAI API. Pick a category and tone, enter a customer "
    "message, and the bot writes a reply that follows the style of the example replies."
)

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("OpenAI API key", value=os.getenv("OPENAI_API_KEY", ""), type="password")
    model = st.text_input("Model", value=os.getenv("OPENAI_MODEL", DEFAULT_MODEL))
    compare = st.checkbox("Compare with zero-shot (no examples)", value=True)

message = st.text_area("Customer message", "My product arrived damaged. I want a refund.")
col1, col2 = st.columns(2)
category = col1.selectbox("Category", list(EXAMPLE_DATABASE), format_func=lambda c: c.replace("_", " ").title())
tone = col2.selectbox("Tone", list(VALID_TONES), format_func=lambda t: f"{t.title()} ({VALID_TONES[t]})")

if st.button("Generate reply", type="primary"):
    if not api_key:
        st.error("Add your OpenAI API key in the sidebar or in Lab3/.env")
        st.stop()

    bot = CustomerServiceBot(api_key=api_key, model=model)
    modes = [("Few-shot (with examples)", True)]
    if compare:
        modes.append(("Zero-shot (no examples)", False))

    for column, (label, use_examples) in zip(st.columns(len(modes)), modes):
        with column:
            st.subheader(label)
            try:
                with st.spinner("Generating..."):
                    reply = bot.generate_response(message, category, tone, use_examples=use_examples)
                st.write(reply)
                st.caption(f"{len(reply.split())} words")
            except ValueError as e:
                st.error(str(e))
                st.stop()
            except Exception as e:
                st.error(f"OpenAI API error: {e}")

    with st.expander("Prompt sent to the model (few-shot)"):
        st.code(bot._create_prompt(message, category, tone, bot.select_examples(category, tone)), language=None)
