# src/ui.py
import streamlit as st
from src.ingestion import parse_profile
from src.persona import build_persona
from src.generator import generate_messages
from src.memory import store_persona

st.title("Outreach Generator")

profile_input = st.text_area("Paste Profile Text Here", height=200)

if st.button("Generate"):
    if not profile_input.strip():
        st.error("Please paste profile text first.")
    else:
        parsed = parse_profile(profile_input)
        persona = build_persona(parsed)
        st.subheader("Persona")
        st.json(persona)

        messages = generate_messages(persona)
        st.subheader("Generated Messages")
        st.write("**Email**")
        st.write(messages.get("email", ""))
        st.write("**LinkedIn**")
        st.write(messages.get("linkedin", ""))
        st.write("**WhatsApp**")
        st.write(messages.get("whatsapp", ""))

        if st.button("Save to Memory"):
            store_persona(persona)
            st.success("Persona saved.")