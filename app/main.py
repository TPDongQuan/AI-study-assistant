"""
Entry point FastAPI. Chạy bằng: python run.py (hoặc uvicorn app.main:app --reload)
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.routers import agent, chat, documents, study_tools

app = FastAPI(
    title="AI Study/Note Assistant",
    description="RAG cho tài liệu cá nhân — hỏi đáp, tóm tắt, flashcard, quiz.",
    version="1.0.0",
)

# Cho phép gọi API từ bất kỳ origin nào (demo)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(study_tools.router)
app.include_router(agent.router)


@app.get("/api/health", tags=["health"])
def health_check():
    return {"status": "ok"}


STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
