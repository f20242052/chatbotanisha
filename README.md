# 🔍 RAG Document Chatbot

A Retrieval Augmented Generation (RAG) chatbot built with Streamlit, FAISS and Groq.

## What document did you use and why?
Any PDF or text file can be uploaded directly in the app. The chatbot reads and indexes it automatically so it works with any document.

## How does your chunking work?
The document is split by paragraphs, then merged into chunks of ~500 characters with a 50-character overlap between chunks so no context is lost at the boundaries.

## Which embedding model did you use?
`all-MiniLM-L6-v2` from `sentence-transformers` — free, fast, and runs locally with no API key needed.

## How to run locally

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the app:
```bash
streamlit run app.py
```

3. Open `http://localhost:8501` in your browser

4. Enter your free Groq API key (console.groq.com), upload a document, click Process, and start chatting!

## Screenshot
See `screenshots/demo.png`

## What would you improve with more time?
- Support multiple documents at once
- Add streaming responses for faster output
- Better chunking using semantic similarity
- Add more LLM provider options
