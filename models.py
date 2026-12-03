"""
Data shapes we ask the LLM to return.

For quizzes, mind maps, slides, etc. we need structured data, not free text.
Each Pydantic class below describes one shape. LangChain tells the LLM about the shape,
then converts the reply back into an object of that class.
The Field descriptions are hints for the LLM, so editing them changes the output.
"""
from typing import List

from pydantic import BaseModel, Field


# ---------- Quiz ----------
class MCQ(BaseModel):
    question: str = Field(description="The question text")
    options: List[str] = Field(description="Exactly 4 answer options")
    answer_index: int = Field(description="Index (0 to 3) of the correct option")
    explanation: str = Field(description="One short sentence explaining the correct answer")


class Quiz(BaseModel):
    questions: List[MCQ]


# ---------- Flashcards ----------
class Card(BaseModel):
    front: str = Field(description="A term or question")
    back: str = Field(description="A short answer or definition")


class Flashcards(BaseModel):
    cards: List[Card]


# ---------- Match puzzle ----------
class Pair(BaseModel):
    term: str = Field(description="A key term (1-4 words)")
    definition: str = Field(description="A short definition (max 15 words)")


class Puzzle(BaseModel):
    pairs: List[Pair]


# ---------- Mind map ----------
class Branch(BaseModel):
    name: str = Field(description="Main branch title (1-4 words)")
    children: List[str] = Field(description="2 to 4 short sub-points (max 6 words each)")


class MindMap(BaseModel):
    center: str = Field(description="The central topic (1-4 words)")
    branches: List[Branch]


# ---------- Presentation ----------
class SlideSpec(BaseModel):
    title: str = Field(description="Slide title (max 8 words)")
    bullets: List[str] = Field(description="3 to 5 short bullets (max 14 words each)")
    notes: str = Field(description="One or two sentences of speaker notes")


class Deck(BaseModel):
    title: str = Field(description="Presentation title")
    slides: List[SlideSpec]


# ---------- Reel video ----------
class ReelScene(BaseModel):
    heading: str = Field(description="Scene heading (2-4 words)")
    on_screen: str = Field(description="Punchy text shown on screen (max 12 words)")
    narration: str = Field(description="Spoken voice-over, 1-2 short sentences (max 30 words)")


class Reel(BaseModel):
    title: str = Field(description="Short video title (max 6 words)")
    scenes: List[ReelScene]
