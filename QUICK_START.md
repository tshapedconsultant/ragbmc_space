# 🚀 Quick Start Guide

Get up and running with the RAG Business Model Canvas Generator in minutes!

## 📋 Prerequisites

- **Python 3.8+** installed on your system
- **API Keys** from:
  - [DeepSeek](https://platform.deepseek.com/) - for LLM
  - [OpenAI](https://platform.openai.com/) - for embeddings

## ⚡ Installation Steps

### Step 1: Clone the Repository

```bash
git clone https://github.com/tshapedconsultant/ragbmc_space.git
cd ragbmc_space
```

### Step 2: Create Virtual Environment

**Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure API Keys

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Edit `.env` and replace placeholder keys with your actual API keys.

### Step 5: Run the Application

```bash
python app.py
```

You should see output like:
```
Configured: DeepSeek + OpenAI Embeddings
Loaded 34 business models
Prepared 34/34 documents for RAG
FAISS ready
Starting RAG Q&A system...
Running on local URL:  http://0.0.0.0:8080
```

### Step 6: Open in Browser

Navigate to: **http://localhost:8080**

## 🎯 First Query

Try asking:

**Information Query:**
```
What is Deloitte's business model?
```

**Generation Query:**
```
Create a BMC for an AI fitness coach
```

**Advisory Query:**
```
How can I monetize a fintech app?
```

## ✅ Verify Installation

Run the test suite to verify everything works:

```bash
python -m pytest tests/ -v
```

Expected output:
```
46 passed
```

## 🔧 Configuration Options

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `DEEPSEEK_API_KEY` | Yes | API key for LLM (DeepSeek) |
| `OPENAI_API_KEY` | Yes | API key for embeddings |
| `PORT` | No | Server port (default: 8080) |
| `GRADIO_SERVER_NAME` | No | Server host (default: 0.0.0.0) |

### API Configuration

The system automatically:
- Prefers DeepSeek + OpenAI combination (cost-effective)
- Falls back to OpenAI-only (`gpt-5-mini` + `text-embedding-3-small`) if DeepSeek unavailable
- Validates API keys on startup

## 🐛 Troubleshooting

### Issue: "No API keys found"

**Solution:** 
- Check that `.env` file exists in project root
- Verify API keys are correctly formatted (no quotes, no spaces)
- Restart the application after creating/editing `.env`

### Issue: "Module not found"

**Solution:**
```bash
pip install -r requirements.txt
```

### Issue: "Port already in use"

**Solution:**
- Change port in `.env`: `PORT=7864`
- Or kill the process using port 7863

### Issue: "No similar business models found"

**Solution:**
- Try more specific queries
- Increase k parameter (number of retrieved models)
- Check that `business-models-json.txt` exists and has data

## 📚 Next Steps

- Read the main [README.md](README.md) for full documentation
- See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module-level code reference
- Explore different query types in the web interface

## 🎉 You're Ready!

Start generating Business Model Canvases! If you encounter any issues, check the troubleshooting section above.

---

**Need help?** Check the logs in your terminal for detailed error messages.

