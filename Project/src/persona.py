# src/persona.py
def build_persona(parsed):
    tone = "casual" if parsed.get("emoji_count", 0) > 0 or parsed.get("sentence_count", 0) <= 3 else "formal"
    lower_text = parsed.get("raw_text", "").lower()
    seniority = "senior" if any(word in lower_text for word in ["manager", "lead", "director", "principal"]) else "junior"

    orgs = parsed.get("orgs", [])
    industry = "tech" if any(o.lower() in ["openai", "google", "meta", "microsoft"] for o in orgs) else "other"

    skills = parsed.get("skills", [])
    name = parsed.get("name") or "This person"

    persona_summary = f"{name} works at {', '.join(orgs) if orgs else 'unknown org'}, interested in {', '.join(skills) if skills else 'various topics'}."

    return {
        "persona_summary": persona_summary,
        "tone": tone,
        "industry": industry,
        "seniority": seniority
    }