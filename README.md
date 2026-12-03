# 🎓 Study Mate Pro

An AI study assistant built with **Retrieval-Augmented Generation (RAG)** and **LangChain**.
Upload your own notes (PDF or TXT) and chat with them, take quizzes, and generate flashcards,
mind maps, slides and short revision videos. Every answer is grounded in your documents and shows its sources.

**Live demo:** _https://studymate-pro-adx2prkxdkatxewjmehiaf.streamlit.app/_

## Features

| Feature | What it does |
|---|---|
| 💬 Chat | Answers from your notes with sources (file and page). Follow-up questions are understood. |
| 📝 Quiz | Multiple-choice questions with scoring and explanations |
| 🃏 Flashcards | Flip cards for quick revision |
| 🧩 Puzzle | Match terms with their definitions |
| 🗺️ Mind Map | Interactive map you can drag and zoom |
| 📄 Summary | Short revision summary |
| 📊 Slides | Downloadable PowerPoint (.pptx) |
| 🎬 Reel | Short vertical revision video with voice-over (.mp4) |

## How it works

```
Indexing (once per upload)
  Load -> Split into chunks -> Embed -> Store in Chroma

Answering (every question)
  Rewrite follow-up -> Retrieve closest chunks -> Prompt -> LLM (Groq) -> Answer + sources
```

Quiz, mind map, slides and reel use the same retrieval step. Only the prompt and the
output shape (Pydantic model) change.

## LangChain concepts used

Document loaders and metadata, `RecursiveCharacterTextSplitter`, custom `Embeddings`,
Chroma vector store and retriever, `ChatPromptTemplate` with `MessagesPlaceholder`,
LCEL chains (`prompt | llm | parser`), history-aware question rewriting,
and structured output with `PydanticOutputParser`.

## Project structure

```
app.py          Streamlit interface
rag.py          RAG pipeline (LangChain)
models.py       Pydantic models for structured output
media.py        PPTX, mind map and video builders
.streamlit/     Theme and upload limit
```

## Run locally

```bash
git clone <your-repo-url>
cd <your-repo>
python -m venv venv
venv\Scripts\activate          # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Create a `.env` file with your key (free at console.groq.com):

```
GROQ_API_KEY=your_key_here
```

```bash
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (never commit `.env`)
2. On share.streamlit.io choose **Create app**, select the repo, branch `main`, file `app.py`
3. In **Advanced settings → Secrets** add: `GROQ_API_KEY = "your_key_here"`
4. Deploy

## Limitations

- Scanned PDFs (images of text) are not supported because there is no OCR
- Answers depend on the quality of the uploaded notes. Verify important information.
- Each visitor session is limited to 60 AI requests to protect the shared API key

## Tech stack

Streamlit · LangChain · ChromaDB · Groq · pypdf · python-pptx · gTTS · ffmpeg
