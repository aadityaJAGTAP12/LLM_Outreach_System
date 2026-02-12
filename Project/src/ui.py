import streamlit as st
from src.ingestion import parse_profile
from src.persona import build_persona
from src.generator import generate_messages

st.title("Outreach Generator")

profile_input = st.text_area("Paste Profile Text Here")
if st.button("Generate"):
    parsed = parse_profile(profile_input)
    persona = build_persona(parsed)
    st.json(persona)
    messages = generate_messages(persona)
    st.subheader("Generated Messages")
    st.write(messages)
