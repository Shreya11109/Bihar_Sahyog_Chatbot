# Bihar Sahyog Chatbot 🇮🇳

An intelligent, multilingual AI-powered chatbot designed to help citizens get information and assistance related to the **Bihar Sahyog Portal**, particularly grievance registration, tracking, and portal-related queries.

The chatbot uses **Retrieval-Augmented Generation (RAG)** with hybrid information retrieval to provide relevant, context-aware answers from a structured FAQ knowledge base.

## 🚀 Features

- **Multilingual Support:** Handles queries in English and Hindi.
- **Hinglish Support:** Normalizes Romanized Hindi queries to improve FAQ matching.
- **Hybrid Search:** Combines BM25 keyword retrieval with semantic search using sentence embeddings.
- **Cross-Encoder Reranking:** Reorders retrieved FAQ candidates based on query relevance.
- **RAG-based Answer Generation:** Uses retrieved FAQ information as context for generating answers.
- **Confidence-Based Retrieval:** Evaluates retrieval confidence before returning an answer.
- **Smart Clarification:** Asks users to clarify ambiguous queries instead of guessing.
- **Fallback Mechanism:** Returns the original FAQ answer if the LLM is unavailable or produces an unreliable response.
- **Web Interface:** Interactive chatbot interface built using HTML, CSS, and JavaScript.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Flask | Web application and API |
| Sentence Transformers | Semantic embeddings |
| BM25 | Keyword-based retrieval |
| Cross-Encoder | Search result reranking |
| Ollama | Local LLM inference |
| LiquidAI LFM 2.5 | Answer synthesis |
| Pandas | FAQ dataset processing |
| NumPy | Embedding storage and similarity calculations |
| HTML, CSS, JavaScript | Frontend development |

## 🧠 System Architecture

The chatbot follows a Retrieval-Augmented Generation (RAG) architecture.

### Query Processing Pipeline

1. **User Query:** The user submits a question through the chatbot interface.
2. **Text Preprocessing:** The query is normalized and its language is detected.
3. **Hinglish Normalization:** Romanized Hindi queries are normalized to improve matching.
4. **Hybrid Retrieval:**
   - BM25 retrieves keyword-relevant FAQ entries.
   - Sentence Transformers generate semantic embeddings.
   - Cosine similarity identifies semantically similar questions.
5. **Score Fusion:** Keyword and semantic retrieval scores are combined.
6. **Cross-Encoder Reranking:** The most relevant candidates are reranked.
7. **Confidence Evaluation:** The system determines whether the retrieved answer is reliable.
8. **Context Selection:** Relevant FAQ entries are selected as context.
9. **LLM Synthesis:** Ollama generates a natural-language response using the retrieved context.
10. **Fallback:** If LLM generation fails, the system returns the original FAQ answer.

### Architecture Flow

```text
          User Query
               |
               v
       Text Preprocessing
               |
               v
       Language Detection
               |
               v
       Hinglish Normalization
               |
               v
         Hybrid Retrieval
          /          \
         v            v
       BM25       Embeddings
         \            /
          v          v
         Score Fusion
               |
               v
       Cross-Encoder Reranking
               |
               v
       Confidence Evaluation
               |
               v
        Relevant FAQ Context
               |
               v
        Ollama (Local LLM)
               |
               v
        Generated Answer
               |
               v
         Chatbot Interface
```

## 📁 Project Structure

```text
Bihar_Sahyog_Chatbot/
│
├── chatbot/
│   ├── bm25.py
│   ├── config.py
│   ├── embedding.py
│   ├── hinglish.py
│   ├── ollama_client.py
│   ├── preprocessing.py
│   ├── prompt.py
│   ├── rag_pipeline.py
│   ├── reranker.py
│   ├── retrieval.py
│   └── scoring.py
│
├── data/
│   └── faq_final.xlsx
│
├── static/
│   ├── app.js
│   └── styles.css
│
├── templates/
│   └── index.html
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

### Important Modules

| Module | Responsibility |
|---|---|
| `app.py` | Flask application and chatbot API |
| `retrieval.py` | FAQ retrieval and matching pipeline |
| `bm25.py` | BM25 keyword retrieval |
| `embedding.py` | Semantic embedding generation and caching |
| `hinglish.py` | Hinglish query normalization |
| `preprocessing.py` | FAQ loading, text normalization and language detection |
| `scoring.py` | Retrieval score fusion and confidence calculation |
| `reranker.py` | Cross-encoder-based reranking |
| `rag_pipeline.py` | Orchestrates retrieval, context selection and answer generation |
| `ollama_client.py` | Communication with the local Ollama model |
| `prompt.py` | Builds prompts for LLM answer generation |
| `config.py` | Model settings, thresholds and pipeline configuration |

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Shreya11109/Bihar_Sahyog_Chatbot.git

cd Bihar_Sahyog_Chatbot
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and Configure Ollama

Install Ollama from:

https://ollama.com/

Download the model used by the project:

```bash
ollama pull LiquidAI/lfm2.5-1.2b-instruct
```

Make sure the Ollama service is running before starting the chatbot if you want LLM-generated responses.

**Note:** The chatbot can still provide retrieved FAQ answers when Ollama is unavailable. LLM-based answer synthesis will not be available in that case.

### 5. Run the Application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

The chatbot is now running locally!

## 🔌 API Endpoint

The Flask application exposes a chat endpoint.

**Endpoint:**

```http
POST /api/chat
```

**Request Body:**

```json
{
    "message": "How can I register a grievance?"
}
```

**Response:**

```json
{
    "answer": "Generated chatbot response",
    "matched_question": "Relevant FAQ question",
    "confidence": 0.85,
    "language": "en",
    "is_confident": true,
    "is_small_talk": false,
    "needs_clarification": false,
    "clarification_options": null,
    "llm_synthesized": true,
    "raw_answer": "Original FAQ answer"
}
```

*The response above illustrates the API structure; actual values depend on the user's query and retrieval results.*

## 🎯 Project Objective

The objective of Bihar Sahyog Chatbot is to make portal-related information more accessible through a conversational interface.

Instead of manually searching through FAQs or navigating multiple pages, citizens can ask questions in natural language and receive relevant information.

The project focuses on improving information retrieval through semantic understanding, multilingual query processing, and context-grounded answer generation.

## 🔮 Future Improvements

- Expand the FAQ knowledge base.
- Improve retrieval accuracy through continuous evaluation.
- Add conversation history and contextual follow-up questions.
- Improve handling of regional language variations.
- Deploy the application for public access.
- Integrate additional grievance-related services where supported.

---

**Developed as an AI-powered conversational assistance project focused on improving access to Bihar Sahyog Portal information.**