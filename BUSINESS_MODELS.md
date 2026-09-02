# 📊 Business Models Database

The RAG Business Model Canvas Generator includes a curated database of **34 proven business models** from successful companies across various industries.

## 📈 Overview

The database contains verified business models with complete BMC (Business Model Canvas) information, including:
- Value Propositions
- Customer Segments
- Revenue Streams
- Key Resources
- Key Activities
- Key Partnerships
- Cost Structure
- Channels
- Customer Relationships

## 🏢 Business Models Included

### Technology & Software (12 models)
- **Apple iPod/iTunes** - Digital music ecosystem
- **Netflix** - Streaming subscription service
- **Spotify** - Music streaming with freemium model
- **Google** - Search and advertising platform
- **Microsoft** - Software licensing and cloud services
- **Salesforce** - SaaS CRM platform
- **Amazon.com** - E-commerce marketplace
- **Tesla** - Electric vehicles and energy
- **Stripe** - Payment processing
- **Mastercard** - Financial services network
- **Revolut** - Digital banking
- **Uber** - Ride-sharing platform

### Platforms & Marketplaces (4 models)
- **Airbnb** - Accommodation marketplace
- **Amazon Marketplace** - Third-party seller platform
- **InnoCentive** - Innovation crowdsourcing
- **Etsy** - Handmade goods marketplace

### Consulting & Services (3 models)
- **Deloitte** - Professional services consulting
- **Salesforce (Consulting)** - Implementation services
- **Professional Services** - General consulting model

### Media & Entertainment (2 models)
- **Spotify** - Music streaming
- **Netflix** - Video streaming

### Retail & Consumer Goods (2 models)
- **Nespresso** - Premium coffee subscription
- **Amazon** - Retail and marketplace

### Finance & Banking (3 models)
- **Stripe** - Payment processing
- **Mastercard** - Payment network
- **Revolut** - Digital banking

### Other Industries (8 models)
- **Kickstarter** - Crowdfunding platform
- **Skype** - Communication software
- **Flickr** - Photo sharing
- **Red Hat** - Open-source software
- **Wikipedia** - Non-profit information platform
- And more...

## 📋 Database Format

The database is stored in JSONL format (`business-models-json.txt`), where each line is a JSON object:

```json
{
  "instruction": "Business Model Canvas of [Company Name]",
  "output": "Value Propositions: ...; Customer Segments: ...; Revenue Streams: ...; ..."
}
```

## 🔍 Usage in RAG System

The same JSONL is the retrieval source for the Gradio UI **and** `POST /search_and_answer`. After each query the app also writes a SQLite session (`DATA_STORE`) used by `/export-evidence` and `/audit` — that store is not a second BMC database.

When a user asks a question (UI or REST):

1. **Query is embedded** using OpenAI embeddings
2. **Vector search** finds similar business models using FAISS
3. **Top-k models** are retrieved as context
4. **LLM generates** response grounded in these real business models

### Example Queries

- **"What is Deloitte's business model?"** → Retrieves consulting models
- **"How does Stripe make money?"** → Retrieves payment processing models
- **"Create a BMC for a fintech app"** → Uses Stripe, Revolut, Mastercard as inspiration

## 📊 Statistics

- **Total Models**: 34
- **Industries Covered**: 10+
- **Average Quality Score**: Enterprise-grade verified data
- **Update Frequency**: Database can be easily extended

## 🔄 Adding New Models

To add new business models:

1. Edit `business-models-json.txt`
2. Add a new line with JSON format:
   ```json
   {"instruction": "Business Model Canvas of [Company]", "output": "Value Propositions: ...; Customer Segments: ...; ..."}
   ```
3. Restart the application

The system will automatically:
- Parse the new models
- Create vector embeddings
- Include them in search results

## 🎯 Quality Assurance

All business models in the database are:
- ✅ Verified against official sources
- ✅ Complete with all 9 BMC components
- ✅ Formatted consistently
- ✅ Ready for RAG retrieval

## 📚 References

Business models are based on:
- Official company websites and investor relations
- SEC filings and annual reports
- Verified business model case studies
- Industry analyst reports

---

**Note**: The database focuses on proven, successful business models to provide high-quality grounding for the RAG system.

