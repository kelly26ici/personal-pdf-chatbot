# Personal PDF Chat

Upload one or more PDFs and ask questions about them. Answers are grounded in
the uploaded documents and cite the filename and page number.

## Getting started

1. Copy `.env.example` to `.env` and add your NVIDIA API key.
2. Start the app:

   ```bash
   uv run chainlit run app.py -w
   ```

   Or use the project script:

   ```bash
   uv run personal-pdf-chatbot
   ```

3. Upload a PDF in the chat and start asking questions.

## Notes

- The document index is scoped to the current chat session.
- Scanned PDFs without a text layer are not supported (OCR is not enabled).
- Uploaded files and the local Qdrant index are ignored by git.
