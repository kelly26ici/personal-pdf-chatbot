# Personal PDF Chatbot

A small, local-first PDF assistant built with [Chainlit](https://chainlit.io/),
[LangChain](https://python.langchain.com/), and NVIDIA NIM models.

Upload one or more PDFs and ask questions about them. The agent searches the
uploaded documents with a `search_documents` tool, answers only from the
retrieved passages, and cites the filename and page number.

## Features

- PDF upload with per-chat document isolation.
- Retrieval-augmented answers with page-level citations.
- Streaming responses through Chainlit.
- Conversation checkpointing and automatic summarization of long chats.
- Local Qdrant storage; no external vector database required.

## Setup

This project uses [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
# Edit .env and set NVIDIA_API_KEY
uv run chainlit run app.py -w
```

Or run the packaged entrypoint:

```bash
uv run personal-pdf-chatbot
```

Get an NVIDIA API key at <https://build.nvidia.com/>. The key starts with
`nvapi-`.

## Configuration

Settings live in `src/personal_pdf_chatbot/config/settings.py` and can be
overridden with environment variables or `.env`. See `.env.example` for the
available options.

| Variable | Default |
| --- | --- |
| `NVIDIA_API_KEY` | required |
| `NVIDIA_CHAT_MODEL` | `stepfun-ai/step-5-preview` |
| `NVIDIA_EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-1b` (2048 dimensions) |
| `MAX_COMPLETION_TOKENS` | `4096` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` |
| `RETRIEVAL_K` | `4` |
| `MAX_UPLOAD_MB` | `50` |
| `QDRANT_PATH` | `.qdrant` |
| `SUMMARIZATION_TRIGGER_TOKENS` | `6000` |
| `SUMMARIZATION_KEEP_MESSAGES` | `20` |

## Architecture

```text
app.py                              Chainlit UI and event streaming
src/personal_pdf_chatbot/
  config/settings.py                Pydantic settings
  config/prompt.py                  System and welcome prompts
  loader/pdf.py                     PDF extraction and chunking (PyMuPDFLoader)
  embeddings/nim.py                 NVIDIA embedding model
  vectors/store.py                  Per-session Qdrant collections
  tools/search_documents.py         Retrieval tool and input schema
  agents/pdf_agent.py               Agent and model factories
  middleware/summarization.py       Conversation summarization
  checkpointers/memory.py           In-memory checkpointer
  streaming.py                      TokenTrimmer for astream_events v3 deltas
```

All I/O-facing helpers (loading, indexing, agent construction, checkpoint
deletion) expose async functions; blocking work runs in worker threads so the
Chainlit event loop never stalls.

`src/personal_pdf_chatbot/main.py` documents which module implemented each TODO
from the original scaffold.

## Development

```bash
uv run pytest
```

The tests use fake embeddings and models, so they do not call the NVIDIA API.

## Modern CLI tooling

This project (and this machine) default to maintained modern replacements for
legacy POSIX utilities:

| Legacy | Modern | Notes |
| ------ | ------ | ----- |
| `grep` | `rg` (ripgrep) | `rga` searches archives/PDFs too |
| `find` | `fd` | accepts find-style `-m N` / `-mN` via a fish compat function |
| `cat` | `bat` | plain output via `--paging=never` |
| `ls` | `eza` | `ll` = `eza -la --git` |
| `du` | `dust` | visual disk usage |
| `df` | `duf` | filesystem usage |
| `diff` | `delta` | git diffs via `core.pager` |
| `sed` | `sd` | simpler find/replace |
| — | `hyperfine` | benchmarks (fish's `time` is a reserved keyword, so no alias) |
| `ps` | `procs` | process listing |
| `top` / `htop` | `btop` | resource monitor |
| `man` | `bat -l man` | via `MANPAGER` |
| `cd` | `zoxide` | frecency-aware `cd` (`--cmd=cd`), plus `z`/`zi` |
| `curl` | `xh` | not a flag-compatible alias — invoked directly |

Notes:

- Fish defaults live in `~/.config/fish/config.fish`; legacy behaviour is always
  reachable with `command <name>` (e.g. `command grep -r foo .`).
- `uutils-coreutils` is installed as `uu-*` binaries (opt-in, e.g. `uu-cat`).
  It is deliberately **not** aliased over GNU coreutils.
- The legacy tools are not uninstalled — they stay available under their real
  names everywhere, including non-fish shells.

## Notes

- The document index is scoped to the current chat session and is deleted when
  the chat ends.
- PDF text is read by `PyMuPDFLoader` from `langchain_community.document_loaders`,
  with `mode="page"` keeping one document per page for citations and
  `extract_images=False` to ignore embedded images.
- PyMuPDF prints its own progress lines straight to stdout; `loader/pdf.py`
  routes them to `/dev/null` on import so our loguru output stays readable.
- The chat model is `stepfun-ai/step-5-preview`, which supports both tool
  calling and streaming. `ChatNVIDIA.get_available_models()` also lists models
  that have already reached their end of life — the StepFun flash models and
  several `nvidia/nemotron` and `meta/llama` entries all return `410 Gone` —
  so a model appearing in that list is not proof that its endpoint works.
  Invoke a model once before switching to it.
- `ChatNVIDIA` may warn that this model's "type is unknown" because the
  catalog metadata does not classify it. The warning is harmless; the endpoint
  works.
- Embeddings also run on NVIDIA (`nvidia/nemotron-3.5-embed-1b`, 2048
  dimensions), using the same `NVIDIA_API_KEY` as the chat model. Nothing runs
  locally and nothing extra has to be downloaded.
- Chunk and query embeddings are sent to NVIDIA's embeddings endpoint. Calling
  `GET https://integrate.api.nvidia.com/v1/models` is the reliable way to see
  which models NVIDIA currently serves — `ChatNVIDIA.get_available_models()`
  only reports chat models and hides the embedding models.
- Scanned PDFs without a text layer are not supported (OCR is not enabled).
- Runtime files such as `.env`, `.files/`, and `.qdrant/` are ignored by git.
