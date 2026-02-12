import spacy
import re
import emoji

nlp = spacy.load("en_core_web_sm")

def parse_profile(text):
    doc = nlp(text)
    name = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
    orgs = [ent.text for ent in doc.ents if ent.label_ in ["ORG"]]
    emojis = len([c for c in text if c in emoji.UNICODE_EMOJI['en']])
    skills = re.findall(r"\b(Python|JavaScript|SQL|ML|AI)\b", text, re.I)
    sentences = [sent.text for sent in doc.sents]
    return {
        "raw_text": text,
        "name": name[0] if name else "",
        "orgs": orgs,
        "emoji_count": emojis,
        "skills": skills,
        "sentence_count": len(sentences)
    }

# Example usage
if __name__ == "__main__":
    sample_text = "John Doe works at OpenAI. Loves Python 🐍 and ML."
    print(parse_profile(sample_text))
