# Document AI

Document AI is a Retrieval-Augmented Generation (RAG) application built using Python, LangChain, OpenAI, and FAISS.

The application loads PDF documents, splits them into chunks, generates embeddings, stores them in a vector database, retrieves the most relevant context for a user query, and uses an LLM to generate structured answers.

## Features

* PDF document loading
* Recursive text chunking
* OpenAI embeddings
* FAISS vector database
* Semantic similarity search
* Relevant context retrieval
* LangChain Runnable pipelines
* Prompt engineering
* Structured output using Pydantic

## Tech Stack

* Python
* LangChain
* OpenAI API
* FAISS
* Pydantic
* PyPDFLoader
* RecursiveCharacterTextSplitter

## How It Works

```text
PDF Document
    ↓
Text Chunking
    ↓
OpenAI Embeddings
    ↓
FAISS Vector Store
    ↓
User Question
    ↓
Relevant Context Retrieval
    ↓
Prompt + Context
    ↓
OpenAI LLM
    ↓
Structured Response
```

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd document-ai
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.\.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file:

```env
API_KEY=your_openai_api_key
```

Make sure `.env` is included in `.gitignore`.

## Run the Application

Place your PDF inside the `docs` folder:

```text
docs/doc.pdf
```

Run:

```bash
python main.py
```

Then enter a question about the document.

Example:

```text
What is the mechanism of transformer?
```

## Project Flow

The application retrieves the most relevant chunks from FAISS and provides them as context to the LLM.

```text
Question
   ↓
FAISS Retriever
   ↓
Relevant Chunks
   ↓
Prompt
   ↓
LLM
   ↓
Answer
```

## Future Improvements

* [ ] Multiple document support
* [ ] ChromaDB integration
* [ ] Persistent vector storage
* [ ] FastAPI backend
* [ ] React frontend
* [ ] Document upload UI
* [ ] Source citations
* [ ] Chat history
* [ ] Docker support
* [ ] Cloud deployment

## Author

**Navjot Singh**

Built as a hands-on project to understand and implement Retrieval-Augmented Generation using LangChain, OpenAI, embeddings, semantic search, and vector databases.
