# LLM Outreach System

A personalized B2B outreach system that uses offline LLMs to generate highly targeted, tone-matched messages across multiple channels (Email, SMS, LinkedIn DM, WhatsApp, Instagram DM).

## 🎯 Overview

Given information about a target person (LinkedIn profile, bio, publicly available data), the system:
1. **Ingests & Analyzes** data from multiple sources
2. **Builds a Persona** with communication style, seniority, interests, tone
3. **Generates Personalized Messages** across 5 channels with appropriate tone and CTA
4. **Stores Knowledge** about past outreach for smarter future messaging
5. **Runs Completely Offline** using local LLMs (Ollama)

## 📋 Features

✅ Multi-channel message generation (Email, SMS, LinkedIn, WhatsApp, Instagram)  
✅ Tone detection (casual vs formal, slang patterns, emoji usage)  
✅ Seniority & industry classification  
✅ FAISS vector database for persona similarity search  
✅ Streamlit web UI for easy interaction  
✅ Fully offline - no external AI API calls  
✅ Knowledge reuse from past outreach  

## 🛠️ Tech Stack

- **LLM**: Ollama (offline - runs locally)
- **Backend**: Python 3.9+, spaCy (NLP), FAISS (vector search)
- **Frontend**: Streamlit
- **Database**: SQLite + FAISS
- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)

## 📦 Prerequisites

Before installation, ensure you have:
- **Python 3.9+** (download from [python.org](https://www.python.org/))
- **Ollama** installed (download from [ollama.ai](https://ollama.ai))
- **Git** (for cloning the repo)

## 🚀 Installation & Setup

### Step 1: Clone the Repository
```bash
git clone https://github.com/aadityaJAGTAP12/LLM_Outreach_System.git
cd LLM_Outreach_System
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download spaCy Model
```bash
python -m spacy download en_core_web_sm
```

### Step 5: Install & Setup Ollama

#### For Windows/macOS/Linux:
1. Download **Ollama** from [ollama.ai](https://ollama.ai)
2. Install and start the Ollama service
3. Pull a model (choose one):

**Option A: Mistral (Recommended - fastest)**
```bash
ollama pull mistral
```

**Option B: Llama2 (More powerful)**
```bash
ollama pull llama2
```

**Option C: Neural Chat**
```bash
ollama pull neural-chat
```

4. Verify Ollama is running:
```bash
ollama list
```

You should see your downloaded model listed.

### Step 6: Update Model in Config (Optional)
If using a different model than Mistral, create `Project/src/config.py`:
```python
OLLAMA_MODEL = "your-model-name"  # e.g., "llama2", "neural-chat"
OLLAMA_HOST = "http://localhost:11434"
```

## 💻 Running the Application

### Run Streamlit UI (Recommended)
```bash
cd Project
streamlit run src/ui.py
```

The app will open at `http://localhost:8501`

### Run from Command Line
```bash
cd Project
python src/main.py
```

## 📝 Usage

### Via Streamlit UI:
1. Open the app at `http://localhost:8501`
2. Paste a person's profile text (LinkedIn bio, job description, etc.)
3. Click **"Generate"**
4. View personalized messages for:
   - 📧 Cold Email
   - 💬 WhatsApp
   - 💼 LinkedIn DM
   - 📱 SMS
   - 📷 Instagram DM

### Sample Profile Input:
```
John Doe
Senior ML Engineer at Google
5 years experience in AI/ML
Passionate about LLMs and open-source 🚀
Loves Python, PyTorch, and distributed systems
Active on Twitter, shares ML insights daily
Based in San Francisco
```

## 🗂️ Project Structure

```
LLM_Outreach_System/
├── README.md
├── requirements.txt
└── Project/
    └── src/
        ├── ingestion.py       # Profile parsing & data extraction
        ├── persona.py         # Persona building from parsed data
        ├── generator.py       # Message generation using Ollama
        ├── memory.py          # FAISS vector DB & knowledge base
        ├── ui.py              # Streamlit web interface
        ├── main.py            # CLI entry point (coming soon)
        └── config.py          # Configuration (optional)
```

## 🔑 Core Modules

### `ingestion.py`
- Parses profile text using spaCy NLP
- Extracts: name, organizations, skills, tone indicators
- Detects communication style (emoji usage, formality)

### `persona.py`
- Builds structured persona from parsed data
- Identifies: tone, seniority, industry, interests
- Generates persona summary for LLM context

### `generator.py`
- Prompts Ollama LLM for message generation
- Creates 5 message variants (Email, SMS, LinkedIn, WhatsApp, Instagram)
- Ensures tone-matching and CTA clarity

### `memory.py`
- Stores personas in SQLite database
- FAISS vector search for similar profiles
- Enables knowledge reuse for future prospects

### `ui.py`
- Streamlit interface for user interaction
- Real-time message generation and display
- Copy-to-clipboard functionality

## 🎓 Example Workflow

1. **Input**: LinkedIn profile text
   ```
   "Jane Smith, Product Manager at Airbnb, 8 years exp, loves design thinking 🎨"
   ```

2. **Processing**:
   - ✓ Extract: name=Jane, org=Airbnb, role=PM, tone=casual
   - ✓ Build persona: senior level, tech industry, casual tone

3. **Output**: 5 personalized messages
   ```
   EMAIL: Hi Jane! I noticed you're leading product at Airbnb...
   LINKEDIN: Hey Jane 👋 Loved your post on design thinking...
   WHATSAPP: Hey! Quick question about PM best practices 💭...
   SMS: Hi Jane, would love to discuss your Airbnb experience...
   INSTAGRAM: Jane, your design thinking posts are 🔥...
   ```

## ⚙️ Troubleshooting

### "Error: Ollama connection refused"
- Make sure Ollama is running: Open terminal and run `ollama serve`
- Or restart Ollama application

### "spaCy model not found"
```bash
python -m spacy download en_core_web_sm
```

### "FAISS import error"
```bash
pip install faiss-cpu
```

### "Streamlit not found"
```bash
pip install streamlit
```

## 📊 Performance Notes

- **First run**: May take 2-3 minutes (model loading)
- **Subsequent runs**: ~30-60 seconds per message generation
- **Memory requirements**: ~2-3GB RAM (varies by model)

## 🔄 Future Enhancements

- [ ] Batch CSV processing for multiple leads
- [ ] Multi-language support (Hinglish, regional)
- [ ] Message A/B testing variants
- [ ] Analytics dashboard & performance tracking
- [ ] LinkedIn URL direct scraping
- [ ] Reply simulation for conversation testing

## 📜 License

This project is provided as-is for demonstration purposes.

## 🤝 Contributing

Contributions are welcome! Feel free to submit issues or pull requests.

## ❓ Support

For issues or questions, open a GitHub issue or check the troubleshooting section above.
