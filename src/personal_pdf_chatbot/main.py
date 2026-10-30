"""Implementation map for the personal PDF chatbot.

The original TODO checklist in this module has been implemented:

* ``config/settings.py`` -- typed ``pydantic-settings`` configuration.
* ``config/prompt.py`` -- the system prompt and welcome text.
* ``tools/search_documents.py`` -- the ``search_documents`` tool and input schema.
* ``agents/pdf_agent.py`` -- the LangChain agent factory.
* ``middleware/summarization.py`` -- conversation summarization middleware.
* ``checkpointers/memory.py`` -- the checkpointer factory.
* ``loader.py`` -- PDF text extraction and chunking.
* ``store.py`` -- per-session Qdrant collections.
* ``streaming.py`` -- helpers for the ``astream_events`` v3 protocol.
* ``app.py`` at the project root -- the Chainlit application.

Run the application with::

    uv run chainlit run app.py -w

or use the project script::

    uv run personal-pdf-chatbot
"""
