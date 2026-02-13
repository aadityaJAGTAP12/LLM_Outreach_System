import logging
from typing import Dict, List, Tuple

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# CTA suggestions by seniority and industry
CTA_SUGGESTIONS = {
    "executive": {
        "tech": ["Strategic board-level discussion", "Executive partnership opportunity", "C-suite briefing"],
        "finance": ["Investment opportunity", "Strategic advisory", "Leadership collaboration"],
        "default": ["Executive briefing", "Strategic partnership", "Board-level discussion"],
    },
    "senior": {
        "tech": ["Thought leadership collaboration", "Technical deep-dive", "Expert advisory"],
        "data": ["Research collaboration", "ML insights sharing", "Industry discussion"],
        "product": ["Product strategy discussion", "Best practices exchange"],
        "default": ["Subject matter expert discussion", "Strategic collaboration", "Knowledge exchange"],
    },
    "mid": {
        "tech": ["Technical chat", "Project collaboration", "Knowledge sharing"],
        "default": ["Quick collaboration chat", "Professional networking", "Opportunity discussion"],
    },
    "junior": {
        "default": ["Mentorship / learning opportunity", "Career growth discussion", "Peer networking"],
    }
}

# Tone descriptions
TONE_DESCRIPTIONS = {
    "very_casual": {
        "description": "Very informal, frequent emojis and slang, conversational",
        "emoji_usage": "Heavy - every message",
        "formality": "Very Low",
        "language_style": "Street-smart, trendy, abbreviations OK",
        "appropriate_for": ["WhatsApp", "Instagram DM"],
    },
    "casual": {
        "description": "Informal, some emojis and casual language, friendly",
        "emoji_usage": "Moderate - contextual",
        "formality": "Low to Medium",
        "language_style": "Conversational, some abbreviations, approachable",
        "appropriate_for": ["WhatsApp", "LinkedIn DM", "Instagram DM"],
    },
    "mixed": {
        "description": "Balance of professional and casual, context-aware",
        "emoji_usage": "Minimal - occasional",
        "formality": "Medium",
        "language_style": "Adaptable, professional but warm",
        "appropriate_for": ["All channels"],
    },
    "formal": {
        "description": "Professional, minimal emojis, corporate language",
        "emoji_usage": "None or rare",
        "formality": "High",
        "language_style": "Corporate, formal, no slang",
        "appropriate_for": ["Email", "LinkedIn DM"],
    }
}

# Channel-specific communication guidelines
CHANNEL_GUIDELINES = {
    "email": {
        "max_length": "200-400 words",
        "tone_fit": ["formal", "mixed"],
        "key_elements": ["Subject line", "Opening hook", "Value prop", "Social proof", "CTA"],
        "emoji_usage": "Avoid or rare",
        "formatting": "Professional, clear paragraphs",
    },
    "sms": {
        "max_length": "100-160 characters",
        "tone_fit": ["casual", "mixed"],
        "key_elements": ["Hook", "Value", "Urgency", "CTA"],
        "emoji_usage": "Avoid",
        "formatting": "Concise, single paragraph",
    },
    "linkedin_dm": {
        "max_length": "150-300 words",
        "tone_fit": ["formal", "mixed"],
        "key_elements": ["Common connection", "Compliment", "Ask", "CTA"],
        "emoji_usage": "Minimal",
        "formatting": "Professional, conversational",
    },
    "whatsapp": {
        "max_length": "200-400 words",
        "tone_fit": ["casual", "mixed"],
        "key_elements": ["Casual greeting", "Hook", "Value", "CTA"],
        "emoji_usage": "Moderate",
        "formatting": "Casual, can use line breaks",
    },
    "instagram_dm": {
        "max_length": "150-300 words",
        "tone_fit": ["casual", "very_casual"],
        "key_elements": ["Comment on post", "Compliment", "Value", "CTA"],
        "emoji_usage": "Heavy",
        "formatting": "Casual, emojis between lines",
    },
}


def build_persona(parsed: Dict) -> Dict:
    """
    Build a comprehensive persona from parsed profile data.
    
    Args:
        parsed: Dictionary returned from ingestion.parse_profile()
        
    Returns:
        Rich persona dictionary with all context for LLM message generation
    """
    
    if not parsed:
        return _get_empty_persona()
    
    # Extract and process information
    seniority, seniority_confidence = _determine_seniority_with_confidence(parsed)
    communication_style = parsed.get("communication_style", "neutral")
    tone = parsed.get("tone", "professional")
    industry = parsed.get("industry", "other")
    
    # Build persona
    persona = {
        # Basic Information
        "basic_info": {
            "name": parsed.get("name", "Unknown"),
            "emails": parsed.get("emails", []),
            "urls": parsed.get("urls", []),
        },
        
        # Professional Details
        "professional": {
            "current_organizations": parsed.get("organizations", []),
            "job_roles": parsed.get("roles", []),
            "primary_role": parsed.get("roles", [""])[0] if parsed.get("roles") else "",
            "primary_company": parsed.get("organizations", [""])[0] if parsed.get("organizations") else "",
            "industry": industry,
            "years_of_experience": parsed.get("years_of_experience", 0),
            "education": parsed.get("education", []),
            "certifications": parsed.get("certifications", []),
        },
        
        # Skills & Interests
        "interests_and_skills": {
            "key_skills": parsed.get("skills", []),
            "top_skills": _get_top_skills(parsed.get("skills", [])),
            "industries_of_interest": _infer_interests(parsed),
        },
        
        # Seniority Classification
        "seniority": {
            "level": seniority,  # executive, senior, mid, junior, unknown
            "confidence_score": seniority_confidence,  # 0-1
            "confidence_reason": _get_seniority_reason(parsed, seniority),
        },
        
        # Communication Style Analysis
        "communication": {
            "overall_style": communication_style,
            "tone": tone,
            "tone_description": TONE_DESCRIPTIONS.get(communication_style, {}).get("description", ""),
            "emoji_usage": {
                "count": parsed.get("emoji_count", 0),
                "density": parsed.get("emoji_density", 0.0),
                "level": _categorize_emoji_level(parsed.get("emoji_density", 0.0)),
            },
            "language_cues": {
                "caps_intensity": round(parsed.get("caps_usage_intensity", 0.0), 3),
                "slang_intensity": round(parsed.get("slang_intensity", 0.0), 3),
                "punctuation_enthusiasm": round(parsed.get("punctuation_enthusiasm", 0.0), 3),
            },
            "language_hints": parsed.get("language_hints", ["english"]),
            "estimated_age_group": _estimate_age_group(communication_style, parsed),
        },
        
        # Communication Guidelines
        "communication_guidelines": _build_communication_guidelines(
            communication_style, seniority, industry, parsed
        ),
        
        # CTA Recommendations
        "recommended_ctas": _get_recommended_ctas(seniority, industry),
        
        # Channel-Specific Recommendations
        "channel_recommendations": _get_channel_recommendations(communication_style, seniority),
        
        # Persona Summary - For LLM Context
        "persona_summary": _generate_persona_summary(parsed, seniority, communication_style),
        
        # Full Raw Parsed Data (for detailed analysis)
        "raw_parsed_data": parsed,
    }
    
    return persona


def _get_empty_persona() -> Dict:
    """Return empty persona structure"""
    return {
        "basic_info": {"name": "", "emails": [], "urls": []},
        "professional": {
            "current_organizations": [],
            "job_roles": [],
            "primary_role": "",
            "primary_company": "",
            "industry": "unknown",
            "years_of_experience": 0,
            "education": [],
            "certifications": [],
        },
        "interests_and_skills": {
            "key_skills": [],
            "top_skills": [],
            "industries_of_interest": [],
        },
        "seniority": {
            "level": "unknown",
            "confidence_score": 0.0,
            "confidence_reason": "Insufficient data",
        },
        "communication": {
            "overall_style": "neutral",
            "tone": "professional",
            "tone_description": "",
            "emoji_usage": {"count": 0, "density": 0.0, "level": "none"},
            "language_cues": {
                "caps_intensity": 0.0,
                "slang_intensity": 0.0,
                "punctuation_enthusiasm": 0.0,
            },
            "language_hints": ["unknown"],
            "estimated_age_group": "unknown",
        },
        "communication_guidelines": {},
        "recommended_ctas": [],
        "channel_recommendations": {},
        "persona_summary": "",
        "raw_parsed_data": {},
    }


def _determine_seniority_with_confidence(parsed: Dict) -> Tuple[str, float]:
    """
    Determine seniority level with confidence score.
    
    Args:
        parsed: Parsed profile data
        
    Returns:
        Tuple of (seniority_level, confidence_score 0-1)
    """
    
    seniority = parsed.get("seniority", "unknown")
    confidence = 0.0
    
    # Build confidence score based on multiple signals
    signals = 0
    
    # Signal 1: Direct seniority detection
    if seniority != "unknown":
        confidence += 0.4
        signals += 1
    
    # Signal 2: Years of experience
    years = parsed.get("years_of_experience", 0)
    if years > 0:
        confidence += 0.2
        signals += 1
        
        # Adjust seniority based on years if not already set
        if years >= 10 and seniority != "executive":
            seniority = "senior"
        elif years >= 5 and seniority not in ["executive", "senior"]:
            seniority = "mid"
    
    # Signal 3: Education level (advanced degree = likely senior)
    education = parsed.get("education", [])
    if any(degree.lower() in str(ed).lower() for degree in ["mba", "phd", "masters"] for ed in education):
        confidence += 0.2
        signals += 1
    
    # Signal 4: Certifications
    certs = parsed.get("certifications", [])
    if len(certs) > 2:
        confidence += 0.15
        signals += 1
    
    # Signal 5: Skills count
    skills = parsed.get("skills", [])
    if len(skills) > 5:
        confidence += 0.05
        signals += 1
    
    # Normalize confidence to 0-1 range
    confidence = min(confidence, 1.0)
    
    return seniority, confidence


def _get_seniority_reason(parsed: Dict, seniority: str) -> str:
    """Get explanation for seniority determination"""
    reasons = []
    
    if seniority == "executive":
        reasons.append("Keywords: CEO, founder, CTO, VP detected")
    elif seniority == "senior":
        reasons.append("Keywords: Senior, lead, director, principal detected")
    elif seniority == "mid":
        reasons.append("5+ years of experience or mid-level keywords")
    elif seniority == "junior":
        reasons.append("Entry-level keywords or <2 years experience")
    
    years = parsed.get("years_of_experience", 0)
    if years > 0:
        reasons.append(f"{years}+ years experience")
    
    return " | ".join(reasons) if reasons else "Auto-detected"


def _get_top_skills(skills: List[str], limit: int = 5) -> List[str]:
    """Get top N skills"""
    return skills[:limit] if skills else []


def _infer_interests(parsed: Dict) -> List[str]:
    """Infer industries/interests based on skills and background"""
    interests = []
    
    skills_lower = [s.lower() for s in parsed.get("skills", [])]
    
    # Map skills to interests
    skill_to_interest = {
        "python": "AI/ML",
        "pytorch": "AI/ML",
        "tensorflow": "AI/ML",
        "react": "Frontend",
        "angular": "Frontend",
        "kubernetes": "DevOps/Cloud",
        "aws": "Cloud Infrastructure",
        "gcp": "Cloud Infrastructure",
        "trading": "Finance",
        "blockchain": "Crypto/Web3",
    }
    
    for skill, interest in skill_to_interest.items():
        if any(skill in s for s in skills_lower):
            interests.append(interest)
    
    # Add from industry
    industry = parsed.get("industry", "")
    if industry and industry != "other":
        interests.append(industry.title())
    
    return list(set(interests)) if interests else ["General"]


def _categorize_emoji_level(density: float) -> str:
    """Categorize emoji usage level"""
    if density == 0:
        return "none"
    elif density < 2:
        return "minimal"
    elif density < 5:
        return "moderate"
    elif density < 10:
        return "heavy"
    else:
        return "very_heavy"


def _estimate_age_group(communication_style: str, parsed: Dict) -> str:
    """Estimate age group based on communication style"""
    slang = parsed.get("slang_intensity", 0.0)
    emoji_density = parsed.get("emoji_density", 0.0)
    
    if communication_style == "very_casual" or (slang > 0.1 and emoji_density > 5):
        return "Gen Z / Young Millennials (18-30)"
    elif communication_style == "casual" or emoji_density > 2:
        return "Millennials (25-40)"
    elif communication_style == "formal" or emoji_density == 0:
        return "Gen X / Older (40+)"
    else:
        return "Millennial / Gen X (30-50)"


def _build_communication_guidelines(
    communication_style: str, seniority: str, industry: str, parsed: Dict
) -> Dict:
    """
    Build detailed communication guidelines.
    
    Returns:
        Dictionary with channel-specific guidelines
    """
    
    tone_info = TONE_DESCRIPTIONS.get(communication_style, {})
    guidelines = {}
    
    for channel, channel_config in CHANNEL_GUIDELINES.items():
        # Check if communication style fits this channel
        if communication_style in channel_config["tone_fit"] or "all" in [communication_style]:
            fit_score = 1.0 if communication_style in channel_config["tone_fit"] else 0.7
        else:
            fit_score = 0.5
        
        guidelines[channel] = {
            "recommended_length": channel_config["max_length"],
            "tone_fit_score": fit_score,
            "key_elements": channel_config["key_elements"],
            "emoji_recommendation": tone_info.get("emoji_usage", "Context-dependent"),
            "formatting_style": channel_config["formatting"],
            "example_tone": f"{communication_style} and {tone_info.get('description', 'professional')}",
        }
    
    return guidelines


def _get_recommended_ctas(seniority: str, industry: str) -> List[str]:
    """Get recommended CTAs based on seniority and industry"""
    # Look up seniority-specific CTAs
    seniority_ctas = CTA_SUGGESTIONS.get(seniority, {})
    
    # Get industry-specific or default
    ctas = seniority_ctas.get(industry, seniority_ctas.get("default", []))
    
    return list(set(ctas))  # Remove duplicates


def _get_channel_recommendations(communication_style: str, seniority: str) -> Dict[str, Dict]:
    """Get channel recommendations with priority scores"""
    
    # Base channel fit scores
    channel_fit = {
        "email": {"very_casual": 0.4, "casual": 0.7, "mixed": 0.9, "formal": 1.0},
        "sms": {"very_casual": 1.0, "casual": 0.9, "mixed": 0.6, "formal": 0.3},
        "linkedin_dm": {"very_casual": 0.5, "casual": 0.8, "mixed": 1.0, "formal": 0.9},
        "whatsapp": {"very_casual": 1.0, "casual": 1.0, "mixed": 0.7, "formal": 0.4},
        "instagram_dm": {"very_casual": 1.0, "casual": 0.9, "mixed": 0.6, "formal": 0.2},
    }
    
    recommendations = {}
    for channel, style_scores in channel_fit.items():
        score = style_scores.get(communication_style, 0.5)
        recommendations[channel] = {
            "fit_score": score,
            "priority": "high" if score > 0.8 else ("medium" if score > 0.5 else "low"),
            "effectiveness": "best" if score == 1.0 else ("good" if score > 0.7 else "moderate"),
        }
    
    return recommendations


def _generate_persona_summary(parsed: Dict, seniority: str, communication_style: str) -> str:
    """Generate a concise summary of the persona for LLM context"""
    
    name = parsed.get("name", "Unknown")
    primary_org = parsed.get("organizations", [""])[0] or "unnamed company"
    primary_role = parsed.get("roles", ["professional"])[0] or "professional"
    years = parsed.get("years_of_experience", 0)
    skills = ", ".join(parsed.get("skills", [])[:3])
    
    summary = f"{name}, {seniority.title()} {primary_role} at {primary_org}"
    
    if years > 0:
        summary += f", {years}+ years experience"
    
    if skills:
        summary += f", expertise in {skills}"
    
    summary += f". Communication style: {communication_style}."
    
    return summary


# Example usage
if __name__ == "__main__":
    from ingestion import parse_profile
    
    sample_profiles = [
        "John Doe, Senior ML Engineer at Google, 7 years exp. Passionate about LLMs! 🚀 Python, PyTorch, Distributed Systems. MBA from Stanford.",
        "hey!! im a dev at startup, working on AI stuff. know python, js, react. yaar, just started 6 months ago haha! 😜",
    ]
    
    for profile_text in sample_profiles:
        print("\n" + "="*70)
        print(f"PROFILE: {profile_text}\n")
        
        parsed = parse_profile(profile_text)
        persona = build_persona(parsed)
        
        print(f"Name: {persona['basic_info']['name']}")
        print(f"Seniority: {persona['seniority']['level']} (confidence: {persona['seniority']['confidence_score']:.2f})")
        print(f"Communication: {persona['communication']['overall_style']}")
        print(f"Tone: {persona['communication']['tone']}")
        print(f"Skills: {persona['interests_and_skills']['key_skills']}")
        print(f"Recommended CTAs: {persona['recommended_ctas']}")
        print(f"\nSummary: {persona['persona_summary']}")
        print(f"\nChannel Recommendations:")
        for channel, rec in persona['channel_recommendations'].items():
            print(f"  {channel}: {rec['priority']} priority ({rec['fit_score']:.2f})")

