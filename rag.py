"""
The RAG pipeline (Retrieval-Augmented Generation) built with LangChain.

Instead of sending a whole document to the LLM, we first retrieve only the parts
relevant to the question, then ask the LLM to answer using just those parts.

Indexing (runs once, when the user clicks "Build knowledge base"):
    1. Load     read PDF/TXT files into Document objects
    2. Split    cut the text into small chunks
    3. Embed    turn each chunk into numbers that capture its meaning
    4. Store    save the vectors in a Chroma vector database

Answering (runs for every question):
    5. Retrieve find the chunks closest in meaning to the question
    6. Prompt   put the chunks and the question into a prompt template
    7. Generate the LLM writes the answer
    8. Parse    convert the reply into plain text
"""
import uuid

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# ---------- Settings ----------
MODEL = "openai/gpt-oss-120b"   # Groq model used for all LLM calls
CHUNK_SIZE = 500                # max characters per chunk
CHUNK_OVERLAP = 80              # characters shared between neighbouring chunks

CHAT_RULES = (
    "You are Study Mate, a friendly study assistant. "
    "Answer using ONLY the context given. "
    "Explain in simple English, in 3-5 sentences, like a helpful teacher. "
    "Use a short example or bullet points when it helps. "
    "Use the previous conversation to understand follow-up questions. "
    "If the answer is not in the context, reply exactly: I don't know."
)


def make_llm(api_key, temperature=0, max_tokens=1000):
    """Temperature 0 gives focused, repeatable answers; higher values are more creative."""
    return ChatGroq(model=MODEL, api_key=api_key, temperature=temperature, max_tokens=max_tokens)


class MiniEmbeddings(Embeddings):
    """
    Embeddings map text to vectors so that similar meanings end up close together.
    This wraps Chroma's lightweight MiniLM model in the interface LangChain expects.
    """

    def __init__(self):
        self.model = DefaultEmbeddingFunction()

    def embed_documents(self, texts):
        return [[float(x) for x in v] for v in self.model(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


# =====================================================
# Indexing: steps 1 to 4
# =====================================================
def load_files(files):
    """
    Step 1. Create one Document per page.
    A Document holds the text plus metadata (file name, page number), which we later show as sources.
    """
    docs, skipped = [], []
    for f in files:
        if f.name.lower().endswith(".pdf"):
            for page_no, page in enumerate(PdfReader(f).pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(Document(page_content=text,
                                         metadata={"source": f.name, "page": page_no}))
                else:
                    skipped.append(f"{f.name} (page {page_no})")   # likely a scanned page
        else:
            text = f.getvalue().decode("utf-8", errors="ignore")
            docs.append(Document(page_content=text, metadata={"source": f.name, "page": 1}))
    return docs, skipped


def build_knowledge_base(files, embeddings):
    """Runs steps 1 to 4 and returns (vectorstore, chunks, info)."""
    docs, skipped = load_files(files)

    # Step 2. Split by paragraph first, then sentence, then word, so chunks rarely cut a sentence.
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)          # metadata is copied to every chunk

    if not chunks:
        return None, [], {"chunks": 0, "files": len(files), "skipped": skipped, "per_file": {}}

    per_file = {}                                    # chunks per file, shown in the Sources list
    for c in chunks:
        per_file[c.metadata["source"]] = per_file.get(c.metadata["source"], 0) + 1

    # Steps 3 and 4. Embed every chunk and store it. The random name keeps each visitor's data separate.
    vectorstore = Chroma.from_documents(
        chunks, embeddings, collection_name="kb_" + uuid.uuid4().hex[:12]
    )
    return vectorstore, chunks, {"chunks": len(chunks), "files": len(files),
                                 "skipped": skipped, "per_file": per_file}


# =====================================================
# Answering: steps 5 to 8
# =====================================================
def rewrite_question(llm, question, messages):
    """
    Makes follow-up questions searchable.
    "Give me an example" means nothing on its own, so we ask the LLM to rewrite it
    as a standalone question using the chat history (history-aware retrieval).
    """
    recent = messages[-6:]
    if not recent:
        return question

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Rewrite the student's last question as a standalone question, using the chat "
                   "history to fill in missing details. Return ONLY the rewritten question. "
                   "If it is already standalone, return it unchanged."),
        ("human", "Chat history:\n{history}\n\nLast question: {question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    history_text = "\n".join(f'{m["role"]}: {m["content"]}' for m in recent)
    return chain.invoke({"history": history_text, "question": question}).strip() or question


def answer_question(llm, vectorstore, question, messages, k=4):
    """Returns (answer, retrieved chunks, the query that was searched). k = number of chunks to retrieve."""
    search_query = rewrite_question(llm, question, messages)

    # Step 5. The retriever embeds the query and returns the k closest chunks.
    found = vectorstore.as_retriever(search_kwargs={"k": k}).invoke(search_query)
    context = "\n\n".join(
        f'[{d.metadata["source"]}, page {d.metadata["page"]}]\n{d.page_content}' for d in found
    )

    # Step 6. Prompt template: rules, earlier chat, then the context and question.
    prompt = ChatPromptTemplate.from_messages([
        ("system", CHAT_RULES),
        MessagesPlaceholder("history"),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ])

    # Steps 7 and 8. The "|" operator chains the steps: prompt -> LLM -> text.
    chain = prompt | llm | StrOutputParser()

    history = [
        HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"])
        for m in messages[-6:]
    ]
    reply = chain.invoke({"history": history, "context": context, "question": question})
    return reply, found, search_query


# =====================================================
# Study material: quiz, mind map, slides, reel, summary
# These use the same idea as chat: get notes text, then ask the LLM for a specific output.
# =====================================================
def get_notes_text(vectorstore, chunks, topic=""):
    """With a topic: retrieve its chunks. Without: sample chunks evenly across the notes."""
    if topic.strip():
        docs = vectorstore.as_retriever(search_kwargs={"k": 8}).invoke(topic)
    else:
        step = max(1, len(chunks) // 12)
        docs = chunks[::step][:12]
    return "\n\n".join(d.page_content for d in docs)[:7000]


def generate_structured(llm, vectorstore, chunks, model_cls, task, topic=""):
    """
    Asks the LLM for JSON and parses it into a Pydantic object (structured output).
    model_cls is a class from models.py (Quiz, MindMap, Deck, ...); task says what to create.
    """
    parser = PydanticOutputParser(pydantic_object=model_cls)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You create study material using ONLY the notes given. "
                   "Return ONLY valid JSON, with no extra text.\n{format_instructions}"),
        ("human", "Notes:\n{context}\n\nTask: {task}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | llm | parser
    context = get_notes_text(vectorstore, chunks, topic)

    error = None
    for _ in range(2):                  # the LLM occasionally returns invalid JSON, so retry once
        try:
            return chain.invoke({"context": context, "task": task})
        except Exception as e:
            error = e
    raise error


def summarize(llm, vectorstore, chunks, topic=""):
    """Plain-text output, so this one uses StrOutputParser instead of a Pydantic model."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are Study Mate. Write a clear study summary using ONLY the notes given. "
                   "Use short headings and bullet points. Keep it simple and easy to revise."),
        ("human", "Notes:\n{context}\n\nTopic focus: {topic}"),
    ])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"context": get_notes_text(vectorstore, chunks, topic),
                         "topic": topic or "the whole notes"})
