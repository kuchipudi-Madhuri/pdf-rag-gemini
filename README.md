# PDF RAG with Gemini and Qdrant

Ask questions about a PDF and get answers with page numbers.

## Setup
1. Run `pip install -r requirements.txt`
2. Create `.env` with `GOOGLE_API_KEY=your-key`
3. Place your PDF in this folder as `Transformerss.pdf`
4. Run `python indexing.py`
5. Run `python retrieval.py`