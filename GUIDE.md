# Developer guide

## Files
| File | Purpose |
|---|---|
| `rag.py` | The RAG pipeline. Read this first. |
| `models.py` | The data shapes the LLM must return |
| `app.py` | The interface: sidebar (Sources and Learn modes) and one page function per mode |
| `media.py` | Builds .pptx, the mind map drawing and the .mp4 (no need to edit) |

## Where to change things
| I want to... | Go to |
|---|---|
| Use another Groq model | `rag.py`: `MODEL` |
| Change chunk size | `rag.py`: `CHUNK_SIZE`, `CHUNK_OVERLAP` |
| Change the tone or format of answers | `rag.py`: `CHAT_RULES` |
| Make quizzes harder | `app.py`: the `task` text in the Quiz tab |
| Make the AI more or less creative | `app.py`: `temperature` in `load_tools()` |
| Rename or reorder the learning modes | `app.py`: the `MODES` list (and the `PAGES` list at the bottom, same order) |
| Change the usage limit | `app.py`: `REQUEST_LIMIT` |
| Change the upload size limit | `.streamlit/config.toml`: `maxUploadSize` (MB) |
| Change colours | `.streamlit/config.toml`, the CSS in `app.py`, `PALETTE` in `media.py` |
| Add a feature | Add a class in `models.py`, then a `page_xxx()` function in `app.py` that calls `make(NewClass, "task", topic)`, and add it to `MODES` and `PAGES` |
