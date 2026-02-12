def build_persona(parsed):
    tone = "casual" if parsed["emoji_count"] > 0 else "formal"
    seniority = "senior" if any(x in parsed["raw_text"].lower() for x in ["manager", "lead", "director"]) else "junior"
    industry = "tech" if any(x in parsed["orgs"] for x in ["OpenAI", "Google", "Meta"]) else "other"

    persona_summary = f"{parsed['name']} works at {', '.join(parsed['orgs'])}, interested in {', '.join(parsed['skills'])}."

    return {
        "persona_summary": persona_summary,
        "tone": tone,
        "industry": industry,
        "seniority": seniority
    }
