# src/generator.py
import json
from ollama import Ollama

ollama = Ollama()

def generate_messages(persona_json, examples=[]):
    prompt = f"""
You are an outreach copywriter.
Persona: {json.dumps(persona_json)}
Examples: {json.dumps(examples)}
TASK: Generate 3 messages labeled clearly:
EMAIL:
LINKEDIN:
WHATSAPP:
Each message should match the persona tone and include a CTA.
"""
    # Call the local Ollama model (this returns text)
    response = ollama.generate(prompt)  # adapt if your SDK returns different structure
    text = response if isinstance(response, str) else response.get("text", "")

    # Very simple parser: split by labels
    def extract(label):
        parts = text.split(label)
        return parts[1].split("\n\n", 1)[0].strip() if len(parts) > 1 else ""

    return {
        "email": extract("EMAIL:"),
        "linkedin": extract("LINKEDIN:"),
        "whatsapp": extract("WHATSAPP:")
    }