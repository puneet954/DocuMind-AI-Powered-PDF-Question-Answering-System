# PDF Research Analyst

A small Streamlit app for asking questions about a PDF. Upload a document, and the app retrieves relevant passages and asks a Groq language model to answer from those passages with page citations.

## Features

- Upload a PDF directly in the browser.
- Extract selectable text and split it into overlapping chunks.
- Search relevant chunks using FAISS and `sentence-transformers/all-MiniLM-L6-v2` embeddings.
- Generate answers with Groq, with supporting page references.
- Inspect the passages retrieved for each answer.

## Requirements

- Python 3.10 or newer
- A Groq API key
- Internet access the first time the embedding model is downloaded, and to call the Groq API

## Setup

1. Open a terminal in this project directory.
2. Create and activate a virtual environment (recommended):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS or Linux, activate it with `source .venv/bin/activate`.

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root and add your key:

   ```dotenv
   GROQ_API_KEY=your_groq_api_key
   ```

   Keep `.env` private; do not commit or share your API key.

## Run the app

```bash
streamlit run app.py
```

Streamlit prints a local URL in the terminal. Open it in your browser, upload a PDF, then enter a question in the text box.

## How it works

When a new PDF is uploaded, the app extracts its text, splits it into chunks of up to 1,000 characters with 150 characters of overlap, and creates an in-memory FAISS vector index. For each question, it retrieves the four most similar chunks and sends those excerpts to the configured Groq model (`openai/gpt-oss-20b`). The prompt asks the model to use only the provided excerpts and cite page numbers.

The index is kept in Streamlit session state for the current uploaded document. It is rebuilt when the uploaded PDF changes; it is not persisted by this app between sessions.

## Notes and limitations

- The PDF needs selectable text. Scanned pages without a text layer require OCR, which this app does not perform.
- Answers depend on the retrieved excerpts and can miss information elsewhere in a document. Check the cited pages and retrieved excerpts.
- The first use may take longer while the embedding model is downloaded and initialized.

## Project files

- `app.py` — Streamlit application
- `requirements.txt` — Python dependencies
- `rag.ipynb` — notebook related to the RAG workflow
- `pdf.pdf` — sample PDF in the project directory
- `faiss_pdf_index/` — FAISS index artifacts present in the project; the app currently builds an in-memory index for uploaded PDFs
