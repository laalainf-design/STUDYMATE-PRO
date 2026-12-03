"""
Study Mate Pro: Streamlit interface.

Layout
    Sidebar : Sources (upload and list of files), then "Learn" (Chat, Quiz, Mind Map, ...)
    Main    : the page of the selected learning mode

All RAG logic lives in rag.py. Streamlit re-runs this file on every click, so anything that
must survive (chat history, generated quiz, knowledge base) is kept in st.session_state.
"""
import html
import os
import random
import re

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from media import build_pptx, build_reel, mindmap_html
from models import Deck, Flashcards, MindMap, Puzzle, Quiz, Reel
from rag import (MiniEmbeddings, answer_question, build_knowledge_base, generate_structured,
                 make_llm, summarize)

load_dotenv()
st.set_page_config(page_title="Study Mate Pro", page_icon="🎓", layout="wide")

REQUEST_LIMIT = 60      # max AI requests per visitor session (protects the API key on a public app)

st.markdown("""
<style>
.hero {background: linear-gradient(135deg, #6C5CE7, #a29bfe 60%, #74b9ff);
       padding: 1.2rem 1.6rem; border-radius: 18px; color: white; margin-bottom: 1rem;}
.hero h1 {margin: 0; color: white; padding: 0; font-size: 1.8rem;}
.hero p {margin: .25rem 0 0;}
.tile {border: 1px solid #e6e2ff; background: #faf9ff; border-radius: 16px; padding: 1rem 1.2rem; height: 100%;}
.tile b {color: #1F1B3A;}
.flash {min-height: 180px; display: flex; align-items: center; justify-content: center;
        text-align: center; font-size: 1.5rem; font-weight: 600; color: white; padding: 2rem;
        border-radius: 20px; background: linear-gradient(135deg, #6C5CE7, #a29bfe);}
.flash.back {background: linear-gradient(135deg, #00B894, #55efc4); color: #0b3d33;}
</style>
""", unsafe_allow_html=True)

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    st.error("The app is not configured yet: GROQ_API_KEY is missing.")
    st.stop()


@st.cache_resource      # created once and shared, not rebuilt on every rerun
def load_tools():
    llm_chat = make_llm(api_key, temperature=0, max_tokens=1000)
    llm_long = make_llm(api_key, temperature=0.3, max_tokens=3500)
    return llm_chat, llm_long, MiniEmbeddings()


llm_chat, llm_long, embeddings = load_tools()

defaults = {
    "vectorstore": None, "chunks": [], "info": None, "messages": [], "requests": 0,
    "quiz": None, "quiz_id": 0, "quiz_done": False, "quiz_answers": [],
    "cards": None, "card_i": 0, "card_show": False,
    "pairs": None, "pair_defs": None, "pair_id": 0, "pair_done": False, "pair_answers": [],
    "mindmap": None, "summary": None, "deck": None, "pptx": None, "reel": None,
}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)

MODES = ["💬 Chat", "📝 Quiz", "🃏 Flashcards", "🧩 Puzzle", "🗺️ Mind Map",
         "📄 Summary", "📊 Slides", "🎬 Reel"]


def limit_reached():
    """Counts AI requests for this visitor and blocks them after REQUEST_LIMIT."""
    if st.session_state.requests >= REQUEST_LIMIT:
        st.warning("You have reached the usage limit for this session. Please refresh the page to start again.")
        return True
    st.session_state.requests += 1
    return False


def make(model_cls, task, topic):
    """Shortcut for generate_structured with the current notes."""
    return generate_structured(llm_long, st.session_state.vectorstore,
                               st.session_state.chunks, model_cls, task, topic)


def run(message, work):
    """Runs a task with a spinner and shows a friendly error instead of crashing."""
    if limit_reached():
        return None
    with st.spinner(message):
        try:
            return work()
        except Exception as e:
            st.error(f"Something went wrong ({type(e).__name__}). Please try again.")
            return None


# =====================================================
# Sidebar: Sources, then Learn
# =====================================================
with st.sidebar:
    st.markdown("### 📚 Sources")
    files = st.file_uploader("Add PDF or TXT files", type=["txt", "pdf"], accept_multiple_files=True)
    has_kb = st.session_state.vectorstore is not None
    label = "🔄 Update sources" if has_kb else "⚡ Build knowledge base"
    if st.button(label, disabled=not files, use_container_width=True):
        with st.spinner("Reading and indexing your sources..."):
            vs, chunks, info = build_knowledge_base(files, embeddings)
        st.session_state.vectorstore = vs
        st.session_state.chunks = chunks
        st.session_state.info = info
        st.session_state.messages = []
        for name in ("quiz", "cards", "pairs", "mindmap", "summary", "deck", "pptx", "reel"):
            st.session_state[name] = None

    info = st.session_state.info
    if info:
        if info["chunks"]:
            for name, count in info["per_file"].items():
                st.caption(f"📄 **{name}** · {count} chunks")
        else:
            st.error("No readable text found. Scanned PDFs are not supported.")
        for p in info["skipped"]:
            st.warning(f"Skipped (no text): {p}")

    st.markdown("---")
    st.markdown("### 🎯 Learn")
    mode = st.radio("Choose how you want to learn", MODES, label_visibility="collapsed")

    st.markdown("---")
    k = st.slider("Chunks retrieved per question", 1, 6, 4)
    if st.button("🧹 Clear chat", use_container_width=True):
        st.session_state.messages = []
    st.caption("Files are processed in memory for your session. Relevant excerpts are sent to the "
               "Groq API to generate answers.")

# =====================================================
# Header
# =====================================================
st.markdown("""
<div class="hero"><h1>🎓 Study Mate Pro</h1>
<p>Turn your own notes into answers, quizzes, mind maps, slides and short revision reels.</p></div>
""", unsafe_allow_html=True)

# Nothing to study yet: show the landing page for every mode
if st.session_state.vectorstore is None:
    cols = st.columns(3)
    for col, (title, text) in zip(cols, [
        ("1. Add sources", "Upload your PDF or TXT notes in the Sources panel on the left."),
        ("2. Build", "Click “Build knowledge base” so the app can read and index them."),
        ("3. Learn", "Pick a mode on the left: chat, quiz, flashcards, mind map, slides or a reel."),
    ]):
        col.markdown(f'<div class="tile"><b>{title}</b><br>{text}</div>', unsafe_allow_html=True)
    st.write("")
    st.info("Add at least one source to unlock the learning modes.")
    st.caption("Built with LangChain, ChromaDB and Groq.")
    st.stop()

vectorstore = st.session_state.vectorstore


# =====================================================
# Pages (one function per learning mode)
# =====================================================
def page_chat():
    st.subheader("💬 Chat with your notes")
    st.caption("Ask anything. Answers come only from your sources, with page references.")

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.write(m["content"])
            if m.get("sources"):
                with st.expander("Sources"):
                    st.caption(f'Searched for: {m["searched"]}')
                    for d in m["sources"]:
                        st.markdown(f'**{d.metadata["source"]}**, page {d.metadata["page"]}')
                        st.caption(d.page_content)

    question = st.chat_input("Ask a question about your notes...")
    if question and not limit_reached():
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching your notes..."):
                    reply, found, searched = answer_question(
                        llm_chat, vectorstore, question, st.session_state.messages, k)
                st.session_state.messages.append({"role": "user", "content": question})
                st.session_state.messages.append({"role": "assistant", "content": reply,
                                                  "sources": found, "searched": searched})
                st.rerun()          # redraw the chat so the new answer shows with its sources
            except Exception as e:
                st.error(f"Something went wrong ({type(e).__name__}). Please try again.")


def page_quiz():
    st.subheader("📝 Quiz")
    st.caption("Test yourself with multiple-choice questions made from your notes.")
    n_q = st.slider("Number of questions", 3, 10, 5, key="n_q")
    topic_q = st.text_input("Topic (optional)", key="topic_q", placeholder="e.g. supervised learning")

    if st.button("✨ Generate quiz", key="btn_quiz"):
        task = (f"Create {n_q} multiple-choice questions. Each has exactly 4 options, "
                "one correct answer (answer_index 0 to 3) and a one-sentence explanation.")
        quiz = run("Writing your quiz...", lambda: make(Quiz, task, topic_q))
        if quiz:
            st.session_state.quiz = quiz.questions
            st.session_state.quiz_id += 1       # new id gives fresh radio buttons
            st.session_state.quiz_done = False

    quiz = st.session_state.quiz
    if not quiz:
        return
    qid = st.session_state.quiz_id
    if not st.session_state.quiz_done:
        for i, q in enumerate(quiz):
            st.markdown(f"**Q{i + 1}. {q.question}**")
            st.radio("Choose one", q.options, index=None, key=f"quiz{qid}_{i}",
                     label_visibility="collapsed")
        if st.button("Submit answers", key="submit_quiz"):
            # save the answers, because radio values are lost when the page is left
            st.session_state.quiz_answers = [st.session_state.get(f"quiz{qid}_{i}")
                                             for i in range(len(quiz))]
            st.session_state.quiz_done = True
            st.rerun()
    else:
        score = 0
        for i, q in enumerate(quiz):
            correct = q.options[min(max(q.answer_index, 0), len(q.options) - 1)]
            chosen = st.session_state.quiz_answers[i]
            st.markdown(f"**Q{i + 1}. {q.question}**")
            if chosen == correct:
                score += 1
                st.success(f"Your answer: {chosen}. {q.explanation}")
            else:
                st.error(f"Your answer: {chosen or 'none'}. Correct answer: {correct}. {q.explanation}")
        st.metric("Your score", f"{score} / {len(quiz)}")
        if score == len(quiz):
            st.balloons()


def page_cards():
    st.subheader("🃏 Flashcards")
    st.caption("Flip through key terms and answers for quick revision.")
    n_c = st.slider("Number of cards", 5, 15, 8, key="n_c")
    topic_c = st.text_input("Topic (optional)", key="topic_c")

    if st.button("✨ Generate flashcards", key="btn_cards"):
        task = (f"Create {n_c} flashcards. Front: a key term or question. "
                "Back: a short, clear answer (max 25 words).")
        fc = run("Creating flashcards...", lambda: make(Flashcards, task, topic_c))
        if fc:
            st.session_state.cards = fc.cards
            st.session_state.card_i = 0
            st.session_state.card_show = False

    cards = st.session_state.cards
    if not cards:
        return
    i = st.session_state.card_i
    st.progress((i + 1) / len(cards), text=f"Card {i + 1} of {len(cards)}")
    show = st.session_state.card_show
    text = cards[i].back if show else cards[i].front
    st.markdown(f'<div class="flash {"back" if show else ""}">{html.escape(text)}</div>',
                unsafe_allow_html=True)

    def flip():
        st.session_state.card_show = not st.session_state.card_show

    def go(step):
        st.session_state.card_i = (st.session_state.card_i + step) % len(cards)
        st.session_state.card_show = False

    b1, b2, b3 = st.columns(3)
    b1.button("⬅️ Previous", on_click=go, args=(-1,), use_container_width=True)
    b2.button("🔄 Flip card", on_click=flip, use_container_width=True)
    b3.button("Next ➡️", on_click=go, args=(1,), use_container_width=True)


def page_puzzle():
    st.subheader("🧩 Match puzzle")
    st.caption("Match each term with its correct definition.")
    n_p = st.slider("Number of pairs", 4, 8, 5, key="n_p")
    topic_p = st.text_input("Topic (optional)", key="topic_p")

    if st.button("✨ Generate puzzle", key="btn_puzzle"):
        task = (f"Create {n_p} term-definition pairs. Each term is 1-4 words and each definition "
                "is at most 15 words. All terms must be different.")
        pz = run("Building your puzzle...", lambda: make(Puzzle, task, topic_p))
        if pz:
            defs = [p.definition for p in pz.pairs]
            random.shuffle(defs)
            st.session_state.pairs = pz.pairs
            st.session_state.pair_defs = defs
            st.session_state.pair_id += 1
            st.session_state.pair_done = False

    pairs = st.session_state.pairs
    if not pairs:
        return
    pid = st.session_state.pair_id
    if not st.session_state.pair_done:
        options = ["Select..."] + st.session_state.pair_defs
        for i, p in enumerate(pairs):
            st.selectbox(f"**{p.term}**", options, key=f"pz{pid}_{i}")
        if st.button("Check answers", key="check_pz"):
            st.session_state.pair_answers = [st.session_state.get(f"pz{pid}_{i}")
                                             for i in range(len(pairs))]
            st.session_state.pair_done = True
            st.rerun()
    else:
        score = 0
        for i, p in enumerate(pairs):
            if st.session_state.pair_answers[i] == p.definition:
                score += 1
                st.success(f"✅ {p.term}: {p.definition}")
            else:
                st.error(f"❌ {p.term}: {p.definition}")
        st.metric("Matched correctly", f"{score} / {len(pairs)}")


def page_map():
    st.subheader("🗺️ Mind map")
    st.caption("See how the ideas in your notes connect. Drag nodes and scroll to zoom.")
    n_b = st.slider("Main branches", 3, 7, 5, key="n_b")
    topic_m = st.text_input("Topic (optional)", key="topic_m")

    if st.button("✨ Generate mind map", key="btn_map"):
        task = (f"Create a mind map with {n_b} main branches. Each branch has 2 to 4 short "
                "sub-points. The center is the main topic of the notes.")
        mm = run("Drawing your mind map...", lambda: make(MindMap, task, topic_m))
        if mm:
            st.session_state.mindmap = mm

    mm = st.session_state.mindmap
    if mm:
        components.html(mindmap_html(mm), height=650)
        with st.expander("Text outline"):
            st.markdown(f"**{mm.center}**")
            for b in mm.branches:
                st.markdown(f"- **{b.name}**")
                for child in b.children:
                    st.markdown(f"    - {child}")


def page_summary():
    st.subheader("📄 Summary")
    st.caption("A short, easy-to-revise summary of your notes.")
    topic_s = st.text_input("Topic (optional, leave empty to summarize everything)", key="topic_s")
    if st.button("✨ Summarize", key="btn_sum"):
        out = run("Summarizing...", lambda: summarize(
            llm_long, vectorstore, st.session_state.chunks, topic_s))
        if out:
            st.session_state.summary = out
    if st.session_state.summary:
        st.markdown(st.session_state.summary)


def page_slides():
    st.subheader("📊 Slides")
    st.caption("Turn your notes into a PowerPoint presentation you can download.")
    n_s = st.slider("Content slides", 4, 12, 6, key="n_s")
    topic_d = st.text_input("Topic (optional)", key="topic_d")

    if st.button("✨ Create presentation", key="btn_ppt"):
        task = (f"Create a presentation with exactly {n_s} content slides. Each slide has a short "
                "title, 3 to 5 short bullets and brief speaker notes.")

        def make_deck():
            deck = make(Deck, task, topic_d)        # 1) slide content from the LLM
            return deck, build_pptx(deck)           # 2) the .pptx file

        out = run("Designing your slides...", make_deck)
        if out:
            st.session_state.deck, st.session_state.pptx = out

    deck = st.session_state.deck
    if deck:
        filename = re.sub(r"[^A-Za-z0-9]+", "_", deck.title).strip("_") or "study_mate"
        st.download_button("⬇️ Download .pptx", st.session_state.pptx, file_name=f"{filename}.pptx",
                           mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                           type="primary")
        for i, s in enumerate(deck.slides, start=1):
            with st.expander(f"Slide {i}: {s.title}"):
                for b in s.bullets:
                    st.markdown(f"- {b}")


def page_reel():
    st.subheader("🎬 Reel")
    st.caption("Create a short vertical revision video with voice-over from your notes.")
    n_r = st.slider("Number of scenes", 3, 6, 4, key="n_r")
    topic_r = st.text_input("Topic (optional)", key="topic_r")

    if st.button("🎬 Create reel", key="btn_reel"):
        task = (f"Write a 30 to 45 second vertical reel style revision video script with exactly "
                f"{n_r} scenes. Each scene needs a heading, punchy on-screen text and a short "
                "spoken narration.")

        def make_reel():
            script = make(Reel, task, topic_r)      # 1) script from the LLM
            mp4, voice_ok = build_reel(script)      # 2) render the video
            return {"script": script, "mp4": mp4, "voice_ok": voice_ok}

        out = run("Creating your reel. This takes about 30 seconds...", make_reel)
        if out:
            st.session_state.reel = out

    r = st.session_state.reel
    if r:
        left, right = st.columns(2)
        with left:
            st.video(r["mp4"])
        with right:
            if not r["voice_ok"]:
                st.warning("Voice-over could not be generated, so the video is silent.")
            st.download_button("⬇️ Download .mp4", r["mp4"], file_name="study_mate_reel.mp4",
                               mime="video/mp4", type="primary")
            for i, s in enumerate(r["script"].scenes, start=1):
                with st.expander(f"Scene {i}: {s.heading}"):
                    st.markdown(f"**On screen:** {s.on_screen}")
                    st.caption(f"Voice-over: {s.narration}")


# =====================================================
# Show the selected page
# =====================================================
PAGES = dict(zip(MODES, [page_chat, page_quiz, page_cards, page_puzzle,
                         page_map, page_summary, page_slides, page_reel]))
PAGES[mode]()

st.caption("Answers are generated from your uploaded notes. Please verify important information.")
