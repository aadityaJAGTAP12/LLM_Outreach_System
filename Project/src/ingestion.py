# src/ingestion.py
import spacy
import re
import emoji

nlp = spacy.load("en_core_web_sm")

# compile a regex for skills you care about (case-insensitive)
SKILL_RE = re.compile(r"\b(Python|JavaScript|SQL|ML|AI)\b", re.I)

def parse_profile(text):
    doc = nlp(text)
    # names and orgs found by spaCy
    names = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
    orgs = [ent.text for ent in doc.ents if ent.label_ == "ORG"]

    # count emojis using emoji's regexp
    emoji_matches = emoji.get_emoji_regexp().findall(text)
    emojis = len(emoji_matches)

    # find skills (list)
    skills = SKILL_RE.findall(text)
    skills = [s for s in skills]  # normalize if you want lowercase etc.

    sentences = [sent.text.strip() for sent in doc.sents]

    return {
        "raw_text": text,
        "name": names[0] if names else "",
        "orgs": orgs,
        "emoji_count": emojis,
        "skills": skills,
        "sentence_count": len(sentences),
        "sentences": sentences
    }

# quick example test
if __name__ == "__main__":
    sample_text = "John Doe works at OpenAI. Loves Python 🐍 and ML."
    print(parse_profile(sample_text))
