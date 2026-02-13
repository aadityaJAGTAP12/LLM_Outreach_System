import spacy
import re
import emoji
import logging
from typing import Dict, List, Tuple
from collections import Counter

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    logger.warning("spaCy model not found. Run: python -m spacy download en_core_web_sm")
    nlp = None

# Comprehensive seniority keywords
SENIORITY_KEYWORDS = {
    "executive": ["ceo", "cto", "cfo", "vp", "vice president", "chief", "founder", "head of", "president"],
    "senior": ["senior engineer", "senior manager", "lead", "principal", "staff", "director", "head", "manager"],
    "mid": ["engineer", "specialist", "analyst", "coordinator", "associate"],
    "junior": ["junior", "graduate", "intern", "trainee", "entry level", "apprentice"],
}

# Slang and casual language patterns
CASUAL_INDICATORS = {
    "slang": [
        r"\blol\b", r"\bbtw\b", r"\b(gonna|wanna|gotta)\b", r"\bayyy+\b", r"\byooo?\b",
        r"\b(af|asf|fr|ngl)\b", r"\bvibes\b", r"\blowkey\b", r"\bhighkey\b", r"\b(lit|fire|slay)\b"
    ],
    "abbreviations": [r"\bu\b", r"\br\b", r"\b4u\b", r"\b2day\b", r"\b2morrow\b", r"\bppl\b", r"\bsomething\b"],
    "exclamations": [r"!!!+", r"\?\?+"],
}

# Hinglish/Regional language patterns
HINGLISH_PATTERNS = [
    r"\bkya\b", r"\bhey\b", r"\bphir\b", r"\bacha\b", r"\bnaah\b", r"\byaar\b", 
    r"\barre\b", r"\baise\b", r"\nbhai\b", r"\bji\b", r"\bkahir\b",
    r"[\u0900-\u097F]",  # Devanagari script (Hindi)
]

# Education keywords
EDUCATION_KEYWORDS = [
    "b.tech", "b.e.", "b.s.", "ba", "bcom", "bba",
    "m.tech", "m.e.", "m.s.", "ma", "mcom", "mba",
    "phd", "doctorate", "masters", "bachelors", "graduation",
    "diploma", "certified", "certification", "course", "bootcamp"
]

# Certifications
CERTIFICATION_PATTERNS = [
    r"(AWS|GCP|Azure)\s+(certified|certification)",
    r"(PMP|CISPM|CCNA|CKAD|CKA)",
    r"Google\s+Cloud\s+Certified",
    r"Kubernetes\s+Certified",
    r"AWS\s+Solutions\s+Architect",
]


def parse_profile(text: str) -> Dict:
    """
    Comprehensive profile parser that extracts rich information about a person.
    
    Args:
        text: Raw profile text (LinkedIn bio, resume, etc.)
        
    Returns:
        Rich dictionary with parsed profile information
    """
    
    if not text or not isinstance(text, str):
        return _get_empty_profile()
    
    text = text.strip()
    
    # Process with spaCy if available
    doc = None
    if nlp:
        try:
            doc = nlp(text)
        except Exception as e:
            logger.warning(f"spaCy processing failed: {e}")
    
    # Extract all information
    parsed = {
        "raw_text": text,
        
        # Basic info
        "name": _extract_name(doc, text),
        "emails": _extract_emails(text),
        "urls": _extract_urls(text),
        
        # Professional info
        "organizations": _extract_organizations(doc),
        "roles": _extract_roles(doc, text),
        "skills": _extract_skills(text),
        "education": _extract_education(text),
        "certifications": _extract_certifications(text),
        
        # Seniority & experience
        "seniority": _detect_seniority(doc, text),
        "years_of_experience": _extract_experience_years(text),
        "industry": _detect_industry(text),
        
        # Communication style
        "communication_style": _analyze_communication_style(text),
        "emoji_count": _count_emojis(text),
        "emoji_density": _calculate_emoji_density(text),
        "caps_usage_intensity": _detect_caps_intensity(text),
        "slang_intensity": _detect_slang_intensity(text),
        
        # Language & tone
        "language_hints": _detect_language_hints(text),
        "tone": _determine_tone(text),
        
        # Content metrics
        "sentence_count": len(list(doc.sents)) if doc else len(text.split(".")),
        "word_count": len(text.split()),
        "avg_sentence_length": len(text.split()) / max(len(text.split(".")), 1),
        "punctuation_enthusiasm": _detect_punctuation_enthusiasm(text),
    }
    
    return parsed


def _get_empty_profile() -> Dict:
    """Return an empty profile structure"""
    return {
        "raw_text": "",
        "name": "",
        "emails": [],
        "urls": [],
        "organizations": [],
        "roles": [],
        "skills": [],
        "education": [],
        "certifications": [],
        "seniority": "unknown",
        "years_of_experience": 0,
        "industry": "unknown",
        "communication_style": "neutral",
        "emoji_count": 0,
        "emoji_density": 0.0,
        "caps_usage_intensity": 0.0,
        "slang_intensity": 0.0,
        "language_hints": [],
        "tone": "professional",
        "sentence_count": 0,
        "word_count": 0,
        "avg_sentence_length": 0,
        "punctuation_enthusiasm": 0.0,
    }


def _extract_name(doc, text: str) -> str:
    """Extract person's name using NER"""
    if doc:
        names = [ent.text for ent in doc.ents if ent.label_ == "PERSON"]
        if names:
            return names[0]
    
    # Fallback: first capitalized phrase
    words = text.split()
    if words and words[0][0].isupper():
        for i, word in enumerate(words[:3]):
            if word[0].isupper() and not word.isupper():
                return " ".join(words[:i+1]) if i < 2 else words[0]
    
    return ""


def _extract_emails(text: str) -> List[str]:
    """Extract email addresses"""
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    return re.findall(email_pattern, text)


def _extract_urls(text: str) -> List[str]:
    """Extract URLs (LinkedIn, portfolio, etc.)"""
    url_pattern = r'https?://(?:www\.)?[^\s]+'
    return re.findall(url_pattern, text)


def _extract_organizations(doc) -> List[str]:
    """Extract organizations/companies"""
    if doc:
        orgs = [ent.text for ent in doc.ents if ent.label_ in ["ORG", "PRODUCT"]]
        return orgs
    return []


def _extract_roles(doc, text: str) -> List[str]:
    """Extract job roles/titles"""
    roles = []
    
    role_patterns = [
        r'\b((?:Senior\s+)?(?:Full\s+)?Stack\s+(?:Engineer|Developer))',
        r'\b(Data\s+(?:Scientist|Analyst|Engineer))',
        r'\b(Product\s+Manager)',
        r'\b(DevOps\s+(?:Engineer|Specialist))',
        r'\b(ML\s+(?:Engineer|Scientist))',
        r'\b(UX/UI\s+(?:Designer|Developer))',
        r'\b(Software\s+(?:Engineer|Developer))',
        r'\b(Solutions\s+Architect)',
        r'\b(Frontend\s+(?:Engineer|Developer))',
        r'\b(Backend\s+(?:Engineer|Developer))',
        r'\b(QA\s+(?:Engineer|Specialist))',
        r'\b(Business\s+(?:Analyst|Manager))',
        r'\b(\w+\s+(?:Manager|Director|Lead|Head))',
    ]
    
    for pattern in role_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        roles.extend(matches)
    
    return list(set(roles))


def _extract_skills(text: str) -> List[str]:
    """Extract technical and soft skills"""
    skills = []
    
    skill_patterns = {
        "languages": [r"\b(Python|JavaScript|Java|C\+\+|C#|Go|Rust|PHP|Ruby|Swift|Kotlin|TypeScript)\b"],
        "frameworks": [r"\b(React|Vue|Angular|Django|Flask|FastAPI|Spring|Node\.js|Express)\b"],
        "databases": [r"\b(PostgreSQL|MongoDB|MySQL|Redis|Cassandra|DynamoDB|Firebase)\b"],
        "tools": [r"\b(Docker|Kubernetes|Git|AWS|GCP|Azure|Jenkins|Terraform|Linux)\b"],
        "ml": [r"\b(PyTorch|TensorFlow|Scikit-learn|Pandas|NumPy|CUDA|NLP|Computer Vision|LLM|Transformers)\b"],
        "soft_skills": [r"\b(Leadership|Communication|Problem-solving|Collaboration|Agile|Scrum)\b"],
    }
    
    for category, patterns in skill_patterns.items():
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            skills.extend(matches)
    
    return list(set([s.strip() for s in skills]))


def _extract_education(text: str) -> List[str]:
    """Extract education information"""
    education = []
    
    for keyword in EDUCATION_KEYWORDS:
        if keyword.lower() in text.lower():
            # Extract surrounding context
            pattern = rf'\b\w+\s+{re.escape(keyword)}\b.*?(?=[,.]|$)'
            matches = re.findall(pattern, text, re.IGNORECASE)
            education.extend(matches)
    
    return list(set(education))


def _extract_certifications(text: str) -> List[str]:
    """Extract certifications"""
    certifications = []
    
    for pattern in CERTIFICATION_PATTERNS:
        matches = re.findall(pattern, text, re.IGNORECASE)
        certifications.extend(matches)
    
    # Generic cert pattern
    cert_pattern = r'\b(\w+\s+(?:Certified|Certificate|Certification))\b'
    matches = re.findall(cert_pattern, text, re.IGNORECASE)
    certifications.extend(matches)
    
    return list(set(certifications))


def _detect_seniority(doc, text: str) -> str:
    """Detect seniority level (executive, senior, mid, junior)"""
    text_lower = text.lower()
    
    for level, keywords in SENIORITY_KEYWORDS.items():
        for keyword in keywords:
            if keyword in text_lower:
                return level
    
    # Check for years of experience
    years = _extract_experience_years(text)
    if years:
        if years >= 10:
            return "senior"
        elif years >= 5:
            return "mid"
        elif years < 2:
            return "junior"
        else:
            return "mid"
    
    return "unknown"


def _extract_experience_years(text: str) -> int:
    """Extract years of experience"""
    # Patterns: "5 years", "5y", "5+ years", "5-10 years"
    patterns = [
        r'(\d+)\s*\+?\s*(?:years|yrs|y)\s+(?:of\s+)?(?:experience|exp)',
        r'(\d+)\+\s*(?:years|yrs|y)',
        r'(\d+)\s*-\s*(\d+)\+?\s*(?:years|yrs|y)',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            if isinstance(matches[0], tuple):
                return int(matches[0][0])
            else:
                return int(matches[0])
    
    return 0


def _detect_industry(text: str) -> str:
    """Detect industry/field"""
    industries = {
        "tech": ["software", "tech", "startup", "engineering", "developer", "programmer", "cloud"],
        "finance": ["fintech", "banking", "finance", "trading", "investment", "crypto"],
        "data": ["data science", "machine learning", "ai", "ml", "analytics"],
        "product": ["product manager", "pm", "product"],
        "design": ["designer", "ux", "ui", "design"],
        "marketing": ["marketing", "growth", "sales", "business development"],
        "consulting": ["consultant", "consulting"],
    }
    
    text_lower = text.lower()
    for industry, keywords in industries.items():
        for keyword in keywords:
            if keyword in text_lower:
                return industry
    
    return "other"


def _analyze_communication_style(text: str) -> str:
    """Analyze overall communication style"""
    emoji_count = _count_emojis(text)
    slang_score = _detect_slang_intensity(text)
    caps_score = _detect_caps_intensity(text)
    
    # Scoring
    casual_score = emoji_count + (slang_score * 10) + (caps_score * 5)
    
    if casual_score > 15:
        return "very_casual"
    elif casual_score > 8:
        return "casual"
    elif casual_score > 2:
        return "mixed"
    else:
        return "formal"


def _count_emojis(text: str) -> int:
    """Count total emojis in text"""
    return sum(1 for char in text if char in emoji.UNICODE_EMOJI.get('en', {}))


def _calculate_emoji_density(text: str) -> float:
    """Calculate emoji density (emojis per 100 words)"""
    word_count = len(text.split())
    if word_count == 0:
        return 0.0
    emoji_count = _count_emojis(text)
    return (emoji_count / word_count) * 100


def _detect_caps_intensity(text: str) -> float:
    """Detect intensity of ALL CAPS usage"""
    if not text:
        return 0.0
    
    caps_words = len([w for w in text.split() if w.isupper() and len(w) > 1])
    total_words = len(text.split())
    
    return (caps_words / total_words) if total_words > 0 else 0.0


def _detect_slang_intensity(text: str) -> float:
    """Detect intensity of slang usage"""
    slang_count = 0
    
    for category, patterns in CASUAL_INDICATORS.items():
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            slang_count += len(matches)
    
    word_count = len(text.split())
    return (slang_count / word_count) if word_count > 0 else 0.0


def _detect_language_hints(text: str) -> List[str]:
    """Detect language hints (Hinglish, regional, etc.)"""
    hints = []
    
    hinglish_count = 0
    for pattern in HINGLISH_PATTERNS:
        matches = re.findall(pattern, text, re.IGNORECASE)
        hinglish_count += len(matches)
    
    if hinglish_count > 2:
        hints.append("hinglish")
    
    # Language distribution
    if any(script in text for script in ['\u0900-\u097F']):
        hints.append("hindi_script")
    
    # Accent hints
    if re.search(r"\b(u|ur|ur\'s|gr8|b4|2day)\b", text, re.IGNORECASE):
        hints.append("sms_speak")
    
    return hints if hints else ["english"]


def _determine_tone(text: str) -> str:
    """Determine overall tone"""
    emoji_count = _count_emojis(text)
    slang_score = _detect_slang_intensity(text)
    exclamation_count = len(re.findall(r'!+', text))
    question_count = len(re.findall(r'\?+', text))
    
    enthusiasm_score = emoji_count + exclamation_count + (slang_score * 5)
    
    if enthusiasm_score > 10:
        return "enthusiastic"
    elif enthusiasm_score > 5:
        return "friendly"
    elif question_count > text.count("."):
        return "questioning"
    else:
        return "professional"


def _detect_punctuation_enthusiasm(text: str) -> float:
    """Detect enthusiasm through punctuation patterns"""
    if not text:
        return 0.0
    
    excitement_marks = len(re.findall(r'[!?]{2,}', text))
    total_sentences = max(len(re.findall(r'[.!?]', text)), 1)
    
    return (excitement_marks / total_sentences)


# Example usage
if __name__ == "__main__":
    sample_profiles = [
        "John Doe, Senior ML Engineer at Google, 7 years exp. Passionate about LLMs! 🚀 Python, PyTorch, Distributed Systems. MBA from Stanford.",
        "Jane Smith works at Airbnb as PM. loves design thinking 🎨 and user research. B.Tech IIT Delhi. AWS Certified.",
        "hey!! im a dev at startup, working on AI stuff. know python, js, react. yaar, just started 6 months ago haha! 😜",
    ]
    
    for profile in sample_profiles:
        print("\n" + "="*60)
        print(f"INPUT: {profile}\n")
        result = parse_profile(profile)
        
        # Display key findings
        print(f"Name: {result['name']}")
        print(f"Seniority: {result['seniority']}")
        print(f"Communication: {result['communication_style']}")
        print(f"Tone: {result['tone']}")
        print(f"Skills: {result['skills']}")
        print(f"Organizations: {result['organizations']}")
        print(f"Language Hints: {result['language_hints']}")
        print(f"Emoji Density: {result['emoji_density']:.2f}%")

