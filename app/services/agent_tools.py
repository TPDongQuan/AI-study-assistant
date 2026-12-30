"""The four tools the study agent can call.

Every tool works on ONE document: the one the request is about. The model never passes a doc_id, the
server binds it, so a model that wants to read another document simply cannot.

Expected failures (bad arguments, nothing to work on) are raised as ToolError and shown to the model,
which can fix its call or tell the user. Anything else is a bug and is allowed to crash the request.
"""
from dataclasses import dataclass
from typing import Annotated, Any, Callable, Dict, List, Type

from pydantic import BaseModel, Field, StringConstraints, ValidationError

from app.services import extras, vector_store
from app.services.embedding import embed_query


class ToolError(Exception):
    """A failure the model can read and react to."""


# ── Arguments ────────────────────────────────────────────────────────────────
# One Pydantic model per tool. It checks what the model sends AND it is the JSON schema the model is shown,
# so the two can never drift apart.


class SearchArgs(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        description="What to look for in the document, as a short phrase or question."
    )
    top_k: int = Field(4, ge=1, le=8, description="How many passages to return.")


class FlashcardArgs(BaseModel):
    num_cards: int = Field(5, ge=1, le=15, description="How many flashcards to make.")


class QuizArgs(BaseModel):
    num_questions: int = Field(5, ge=1, le=10, description="How many questions to make.")
    num_choices: int = Field(4, ge=2, le=6, description="How many answer choices each question has.")


class SummarizeArgs(BaseModel):
    """No arguments: the whole document is summarised."""


def _without_titles(node: Any) -> Any:
    """Pydantic adds a "title" to every field. It only costs the model tokens, so drop it."""
    if isinstance(node, dict):
        return {k: _without_titles(v) for k, v in node.items() if not (k == "title" and isinstance(v, str))}
    if isinstance(node, list):
        return [_without_titles(v) for v in node]
    return node


def _describe(error: ValidationError) -> str:
    """'query: String should have at least 1 character; top_k: Input should be ...' """
    parts = []
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"]) or "arguments"
        parts.append(f"{where}: {item['msg']}")
    return "; ".join(parts)


# ── Tools ────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: Type[BaseModel]
    run: Callable[[str, Any], Any]  # (doc_id, validated arguments) -> data for the model and for the client

    def definition(self) -> dict:
        """The tool as the API wants it: name, description and a JSON schema of the arguments."""
        schema = _without_titles(self.args_model.model_json_schema())
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": schema},
        }

    def call(self, doc_id: str, arguments: dict) -> Any:
        """Check the arguments, then run. Raises ToolError for arguments the model must fix."""
        try:
            args = self.args_model.model_validate(arguments)
        except ValidationError as e:
            raise ToolError(f"Invalid arguments for {self.name}: {_describe(e)}") from e
        return self.run(doc_id, args)


def _search_document(doc_id: str, args: SearchArgs) -> List[dict]:
    passages = vector_store.search(doc_id, embed_query(args.query), args.top_k)
    return [{"page": p["page"], "chunk_id": p["chunk_id"], "text": p["text"]} for p in passages]


def _make_flashcards(doc_id: str, args: FlashcardArgs) -> List[dict]:
    cards = extras.generate_flashcards(doc_id, args.num_cards)
    if not cards:
        raise ToolError("The document has no content to make flashcards from.")
    return cards


def _make_quiz(doc_id: str, args: QuizArgs) -> List[dict]:
    questions = extras.generate_quiz(doc_id, args.num_questions, args.num_choices)
    if not questions:
        raise ToolError("The document has no content to make a quiz from.")
    return questions


def _summarize(doc_id: str, args: SummarizeArgs) -> dict:
    return {"summary": extras.summarize_document(doc_id)["summary"]}


TOOLS: Dict[str, Tool] = {
    tool.name: tool
    for tool in (
        Tool(
            "search_document",
            "Search the document and return the passages most relevant to the query, with their page "
            "numbers. Use it before answering any question about the document.",
            SearchArgs,
            _search_document,
        ),
        Tool(
            "make_flashcards",
            "Make question-and-answer flashcards from the document. Use it only when the user asks for flashcards.",
            FlashcardArgs,
            _make_flashcards,
        ),
        Tool(
            "make_quiz",
            "Make a multiple-choice quiz from the document. Use it only when the user asks for a quiz.",
            QuizArgs,
            _make_quiz,
        ),
        Tool(
            "summarize",
            "Summarise the whole document. Use it only when the user asks for a summary of the whole document.",
            SummarizeArgs,
            _summarize,
        ),
    )
}


def tool_definitions() -> List[dict]:
    """What is sent to the model: every tool as an OpenAI function definition."""
    return [tool.definition() for tool in TOOLS.values()]