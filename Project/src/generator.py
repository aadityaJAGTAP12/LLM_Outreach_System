# Example using Ollama Python SDK
from ollama import Ollama

ollama = Ollama()

def generate_messages(persona_json, examples=[]):
    prompt = f"""
    You are an outreach copywriter.
    Persona: {json.dumps(persona_json)}
    Examples: {json.dumps(examples)}
    TASK: Generate 3 messages: EMAIL, LINKEDIN, WHATSAPP matching tone.
    """
    response = ollama.generate(prompt)
    # Split into channels
    return {
        "email": response["EMAIL"],
        "linkedin": response["LINKEDIN"],
        "whatsapp": response["WHATSAPP"]
    }