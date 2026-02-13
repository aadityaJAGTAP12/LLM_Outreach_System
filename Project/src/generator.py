import json
import logging
from typing import Dict, List, Optional

import requests

from config import OLLAMA_HOST, OLLAMA_MODEL
from memory import retrieve_similar, store_persona

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OllamaConnectionError(Exception):
    """Custom exception for Ollama connection issues."""



def check_ollama_connection() -> bool:
    """Check if Ollama is running and accessible."""
    try:
        response = requests.get(f"{OLLAMA_HOST}/api/models", timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException as exc:
        logger.error("Ollama connection failed: %s", exc)
        return False



def get_available_models() -> List[str]:
    """Fetch list of available models from Ollama."""
    try:
        response = requests.get(f"{OLLAMA_HOST}/api/models", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return [model["name"].split(":")[0] for model in data.get("models", [])]
    except Exception as exc:
        logger.error("Failed to fetch models: %s", exc)
    return []



def generate_messages(
    persona: Dict,
    examples: Optional[List[Dict]] = None,
    use_memory_examples: bool = True,
    top_k: int = 3,
    save_persona: bool = True,
) -> Dict[str, str]:
    """
    Generate personalized outreach messages and use memory for consistency.

    Flow:
    1) Retrieve similar personas from memory when examples are not provided
    2) Build prompt with persona + relevant examples
    3) Generate messages via Ollama
    4) Save current persona to memory after generation
    """

    if not check_ollama_connection():
        raise OllamaConnectionError(
            f"Cannot connect to Ollama at {OLLAMA_HOST}. "
            "Please ensure Ollama is running: 'ollama serve'"
        )

    local_examples = examples
    if local_examples is None and use_memory_examples:
        query = _persona_summary(persona)
        try:
            local_examples = retrieve_similar(query, top_k=top_k)
            logger.info("Retrieved %d similar personas from memory", len(local_examples))
        except Exception as exc:
            logger.warning("Memory retrieval failed: %s", exc)
            local_examples = []

    prompt = _build_prompt(persona, local_examples or [])

    try:
        response = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "temperature": 0.7,
            },
            timeout=120,
        )

        if response.status_code != 200:
            raise OllamaConnectionError(
                f"Ollama API returned status {response.status_code}: {response.text}"
            )

        response_text = response.json().get("response", "")
        messages = _parse_messages(response_text)

        if save_persona:
            try:
                store_persona(persona)
                logger.info("Stored generated persona in memory")
            except Exception as exc:
                logger.warning("Failed to save persona to memory: %s", exc)

        logger.info("Messages generated successfully")
        return messages

    except requests.exceptions.Timeout:
        raise OllamaConnectionError(
            "Ollama request timed out. The model may be too large or system is slow."
        )
    except requests.exceptions.RequestException as exc:
        raise OllamaConnectionError(f"Request error: {exc}")
    except json.JSONDecodeError as exc:
        raise OllamaConnectionError(f"Failed to parse Ollama response: {exc}")



def _build_prompt(persona: Dict, examples: List[Dict]) -> str:
    """Build LLM prompt using persona context and memory examples."""
    summary = _persona_summary(persona)
    tone = _persona_tone(persona)
    seniority = _persona_seniority(persona)
    industry = _persona_industry(persona)
    skills = _persona_skills(persona)

    tone_guidance = _get_tone_guidance(tone)
    cta_suggestion = _get_cta_for_seniority(seniority)

    examples_text = ""
    if examples:
        examples_text = "\n## Similar Past Personas (use style cues, do not copy text):\n"
        for idx, ex in enumerate(examples[:3], 1):
            examples_text += (
                f"Example {idx}:\n"
                f"- Summary: {_persona_summary(ex)}\n"
                f"- Tone: {_persona_tone(ex)}\n"
                f"- Seniority: {_persona_seniority(ex)}\n"
                f"- Industry: {_persona_industry(ex)}\n"
                f"- Skills: {', '.join(_persona_skills(ex))}\n"
            )

    prompt = f"""You are an expert B2B outreach copywriter. Your task is to generate highly personalized,
tone-matched outreach messages for 5 channels. Keep messages natural and specific.

## Target Persona:
Summary: {summary}
Tone: {tone}
Seniority Level: {seniority}
Industry: {industry}
Skills/Interests: {', '.join(skills)}
Communication Style Guidance: {tone_guidance}
Recommended CTA Style: {cta_suggestion}

{examples_text}

## Instructions:
Generate EXACTLY 5 personalized messages (EMAIL, SMS, LINKEDIN_DM, WHATSAPP, INSTAGRAM_DM).
Each message should:
- Match the target tone and communication style
- Include specific role/industry/skills cues
- Include one clear CTA
- Stay concise and channel-appropriate

Format your response EXACTLY as follows:

===EMAIL===
[Subject: Brief subject line]
[Body: Professional email with clear CTA]

===SMS===
[Message: Concise SMS with CTA, under 160 characters]

===LINKEDIN_DM===
[Message: Casual but professional LinkedIn message with CTA]

===WHATSAPP===
[Message: Friendly WhatsApp message with CTA and emojis if appropriate]

===INSTAGRAM_DM===
[Message: Friendly Instagram DM with emojis and CTA]

Now generate the 5 messages for the above persona.
"""
    return prompt



def _parse_messages(response_text: str) -> Dict[str, str]:
    """Parse the LLM response and extract channel messages."""
    messages = {
        "email": "",
        "sms": "",
        "linkedin_dm": "",
        "whatsapp": "",
        "instagram_dm": "",
    }

    channels = {
        "===EMAIL===": "email",
        "===SMS===": "sms",
        "===LINKEDIN_DM===": "linkedin_dm",
        "===WHATSAPP===": "whatsapp",
        "===INSTAGRAM_DM===": "instagram_dm",
    }

    current_channel = None
    current_text: List[str] = []

    for raw_line in response_text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        is_marker = False
        for marker, channel_name in channels.items():
            if marker in line:
                if current_channel and current_text:
                    messages[current_channel] = "\n".join(current_text).strip()
                current_channel = channel_name
                current_text = []
                is_marker = True
                break

        if not is_marker and current_channel:
            current_text.append(line)

    if current_channel and current_text:
        messages[current_channel] = "\n".join(current_text).strip()

    for key in messages:
        if not messages[key]:
            messages[key] = f"[Error generating {key} message - please try again]"

    return messages



def _persona_summary(persona: Dict) -> str:
    if persona.get("persona_summary"):
        return str(persona.get("persona_summary"))

    basic = persona.get("basic_info", {})
    prof = persona.get("professional", {})
    name = basic.get("name", "Unknown")
    role = prof.get("primary_role", "professional")
    company = prof.get("primary_company", "an organization")
    return f"{name}, {role} at {company}"



def _persona_tone(persona: Dict) -> str:
    if persona.get("tone"):
        return str(persona.get("tone"))
    communication = persona.get("communication", {})
    return str(communication.get("overall_style", communication.get("tone", "professional")))



def _persona_seniority(persona: Dict) -> str:
    if persona.get("seniority") and isinstance(persona.get("seniority"), str):
        return str(persona.get("seniority"))
    seniority = persona.get("seniority", {})
    if isinstance(seniority, dict):
        return str(seniority.get("level", "unknown"))
    return "unknown"



def _persona_industry(persona: Dict) -> str:
    if persona.get("industry"):
        return str(persona.get("industry"))
    professional = persona.get("professional", {})
    return str(professional.get("industry", "other"))



def _persona_skills(persona: Dict) -> List[str]:
    if isinstance(persona.get("skills"), list):
        return [str(skill) for skill in persona.get("skills", [])]

    interests = persona.get("interests_and_skills", {})
    key_skills = interests.get("key_skills", [])
    if isinstance(key_skills, list):
        return [str(skill) for skill in key_skills]

    return []



def _get_tone_guidance(tone: str) -> str:
    tone_map = {
        "very_casual": "Use conversational language, emojis can be frequent, keep it human and upbeat.",
        "casual": "Use warm conversational language and light emojis when context fits.",
        "mixed": "Balance professional and conversational language with minimal emojis.",
        "formal": "Use professional language, no slang, respectful business-focused tone.",
        "professional": "Use professional but approachable language.",
    }
    return tone_map.get(tone, "Professional but approachable")



def _get_cta_for_seniority(seniority: str) -> str:
    cta_map = {
        "junior": "Quick learning-oriented chat / coffee chat",
        "mid": "Practical collaboration discussion",
        "senior": "Strategic discussion / thought leadership exchange",
        "founder": "Partnership / growth collaboration",
        "executive": "Executive briefing / strategic partnership",
    }
    return cta_map.get(seniority, "Conversation / collaboration opportunity")


if __name__ == "__main__":
    sample_persona = {
        "persona_summary": "John Doe, Senior ML Engineer at Google, 5+ years, Python expert",
        "tone": "casual",
        "seniority": "senior",
        "industry": "tech",
        "skills": ["Python", "ML", "PyTorch", "Distributed Systems"],
    }

    try:
        messages = generate_messages(sample_persona)
        print("\n=== Generated Messages ===\n")
        for channel, message in messages.items():
            print(f"\n{channel.upper()}:")
            print("-" * 50)
            print(message)
    except OllamaConnectionError as exc:
        print(f"Error: {exc}")
        print("Make sure Ollama is running with: ollama serve")
