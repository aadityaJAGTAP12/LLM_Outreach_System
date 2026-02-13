import json
import logging
import requests
from typing import Dict, Optional, List

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Ollama configuration
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "mistral"  # Can be changed to llama2, neural-chat, etc.


class OllamaConnectionError(Exception):
    """Custom exception for Ollama connection issues"""
    pass


def check_ollama_connection() -> bool:
    """
    Check if Ollama is running and accessible.
    Returns True if connection is successful, False otherwise.
    """
    try:
        response = requests.get(f"{OLLAMA_HOST}/api/models", timeout=5)
        return response.status_code == 200
    except requests.exceptions.RequestException as e:
        logger.error(f"Ollama connection failed: {str(e)}")
        return False


def get_available_models() -> List[str]:
    """Fetch list of available models from Ollama"""
    try:
        response = requests.get(f"{OLLAMA_HOST}/api/models", timeout=5)
        if response.status_code == 200:
            data = response.json()
            return [model["name"].split(":")[0] for model in data.get("models", [])]
    except Exception as e:
        logger.error(f"Failed to fetch models: {str(e)}")
    return []


def generate_messages(persona: Dict, examples: List[Dict] = None) -> Dict[str, str]:
    """
    Generate personalized outreach messages across 5 channels using Ollama.
    
    Args:
        persona: Dictionary containing persona data (tone, seniority, industry, etc.)
        examples: Optional list of similar personas for reference
        
    Returns:
        Dictionary with 5 message types: email, sms, linkedin_dm, whatsapp, instagram_dm
        
    Raises:
        OllamaConnectionError: If Ollama is not accessible
    """
    
    # Check Ollama connection
    if not check_ollama_connection():
        raise OllamaConnectionError(
            f"Cannot connect to Ollama at {OLLAMA_HOST}. "
            "Please ensure Ollama is running: 'ollama serve'"
        )
    
    # Build the prompt
    prompt = _build_prompt(persona, examples)
    
    try:
        # Call Ollama API
        response = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "temperature": 0.7,
            },
            timeout=120,  # 2 minute timeout for generation
        )
        
        if response.status_code != 200:
            raise OllamaConnectionError(
                f"Ollama API returned status {response.status_code}: {response.text}"
            )
        
        response_text = response.json().get("response", "")
        
        # Parse and split the response into 5 messages
        messages = _parse_messages(response_text)
        
        logger.info("Messages generated successfully")
        return messages
        
    except requests.exceptions.Timeout:
        raise OllamaConnectionError(
            "Ollama request timed out. The model may be too large or system is slow."
        )
    except requests.exceptions.RequestException as e:
        raise OllamaConnectionError(f"Request error: {str(e)}")
    except json.JSONDecodeError as e:
        raise OllamaConnectionError(f"Failed to parse Ollama response: {str(e)}")


def _build_prompt(persona: Dict, examples: List[Dict] = None) -> str:
    """
    Build a comprehensive prompt for the LLM with persona context.
    
    Args:
        persona: Persona data dictionary
        examples: Optional similar personas for reference
        
    Returns:
        Formatted prompt string
    """
    
    tone_guidance = _get_tone_guidance(persona.get("tone", "formal"))
    cta_suggestion = _get_cta_for_seniority(persona.get("seniority", "junior"))
    
    examples_text = ""
    if examples:
        examples_text = "\n## Reference Examples (for style/tone reference):\n"
        for i, ex in enumerate(examples[:2], 1):
            examples_text += f"Person {i}: {ex.get('persona_summary', 'N/A')}\n"
    
    prompt = f"""You are an expert B2B outreach copywriter. Your task is to generate highly personalized, 
tone-matched outreach messages for 5 different channels. Each message should feel natural and human-written, 
not generic or corporate. Include a clear, compelling call-to-action.

## Target Persona:
Name: {persona.get('persona_summary', 'Unknown')}
Tone: {persona.get('tone', 'professional')}
Seniority Level: {persona.get('seniority', 'unknown')}
Industry: {persona.get('industry', 'unknown')}
Skills/Interests: {', '.join(persona.get('skills', []))}
Communication Style: {tone_guidance}
Recommended CTA: {cta_suggestion}

{examples_text}

## Instructions:
Generate EXACTLY 5 personalized messages, one for each channel. Each message should:
- Match the target person's communication style and tone
- Include specific details about their role/industry/skills
- Have a clear, compelling CTA appropriate for the channel
- Be concise but personalized (not generic)
- Sound natural and human, not AI-generated

Format your response EXACTLY as follows (use these exact headers):

===EMAIL===
[Subject: Brief subject line]
[Body: Professional email with clear CTA]

===SMS===
[Message: Concise SMS with CTA, under 160 characters]

===LINKEDIN_DM===
[Message: Casual but professional LinkedIn message with CTA]

===WHATSAPP===
[Message: Friendly, casual WhatsApp message with CTA and emojis if appropriate]

===INSTAGRAM_DM===
[Message: Friendly, casual Instagram DM with emojis and CTA]

Now generate the 5 messages for the above persona:
"""
    
    return prompt


def _parse_messages(response_text: str) -> Dict[str, str]:
    """
    Parse the LLM response and extract 5 messages.
    
    Args:
        response_text: Raw response from Ollama
        
    Returns:
        Dictionary with parsed messages for each channel
    """
    
    messages = {
        "email": "",
        "sms": "",
        "linkedin_dm": "",
        "whatsapp": "",
        "instagram_dm": "",
    }
    
    # Split by channel markers
    channels = {
        "===EMAIL===": "email",
        "===SMS===": "sms",
        "===LINKEDIN_DM===": "linkedin_dm",
        "===WHATSAPP===": "whatsapp",
        "===INSTAGRAM_DM===": "instagram_dm",
    }
    
    current_channel = None
    current_text = []
    
    for line in response_text.split("\n"):
        line = line.strip()
        
        # Check if this line is a channel marker
        is_marker = False
        for marker, channel_name in channels.items():
            if marker in line:
                # Save previous channel
                if current_channel and current_text:
                    messages[current_channel] = "\n".join(current_text).strip()
                
                current_channel = channel_name
                current_text = []
                is_marker = True
                break
        
        # If not a marker and we have a current channel, add to it
        if not is_marker and current_channel and line:
            current_text.append(line)
    
    # Save last channel
    if current_channel and current_text:
        messages[current_channel] = "\n".join(current_text).strip()
    
    # Fallback: If parsing failed, return with error messages
    for key in messages:
        if not messages[key]:
            messages[key] = f"[Error generating {key} message - please try again]"
    
    return messages


def _get_tone_guidance(tone: str) -> str:
    """Get guidance text based on tone type"""
    tone_map = {
        "casual": "Use emojis sparingly, conversational language, abbreviations OK, friendly and approachable",
        "formal": "Professional language, no slang, corporate tone, respectful and business-focused",
        "mixed": "Balance between professional and casual, some emojis OK, warm but business-appropriate",
    }
    return tone_map.get(tone, "Professional but approachable")


def _get_cta_for_seniority(seniority: str) -> str:
    """Get appropriate CTA suggestion based on seniority level"""
    cta_map = {
        "junior": "Quick chat / coffee chat / expertise sharing",
        "senior": "Strategic discussion / partnership opportunity / thought leadership",
        "founder": "Collaboration / partnership / growth opportunity",
        "executive": "Executive briefing / strategic partnership",
    }
    return cta_map.get(seniority, "Conversation / collaboration opportunity")


# Example usage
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
            print()
    except OllamaConnectionError as e:
        print(f"Error: {e}")
        print("Make sure Ollama is running with: ollama serve")