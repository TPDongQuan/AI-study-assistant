# AI Study/Note Assistant — RAG cho tài liệu cá nhân

Upload PDF/DOCX/TXT → hỏi đáp trực tiếp, tóm tắt, sinh flashcard & quiz ôn tập.
Pipeline RAG chuẩn: **Ingest → Chunk → Embed (MiniLM) → FAISS → Retrieve → Generate (OpenRouter free LLM)**.
Backend: **FastAPI** (không dùng Streamlit) + giao diện web tĩnh (HTML/JS thuần) phục vụ luôn tại `/`.

[![CI](https://github.com/TPDongQuan/AI-study-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/TPDongQuan/AI-study-assistant/actions/workflows/ci.yml)

## Kiến trúc thư mục

```
ai-study-assistant/
├── app/
│   ├── main.py               # khởi tạo FastAPI, gắn router + static
│   ├── config.py             # đọc cấu hình từ .env
│   ├── models/
│   │   └── schemas.py        # Pydantic request/response models
│   ├── services/
│   │   ├── document_loader.py # Bước 1: extract text (pdfplumber / python-docx)
│   │   ├── chunking.py        # Bước 1: chia chunk có overlap
│   │   ├── embedding.py       # Bước 2: encode vector bằng all-MiniLM-L6-v2
│   │   ├── vector_store.py    # Bước 2: FAISS index (lưu RAM + persist ra đĩa)
│   │   ├── llm_client.py      # Bước 4: gọi OpenRouter (thay Ollama)
│   │   ├── rag_pipeline.py    # Bước 3+4: retrieval + prompt + generate có trích nguồn
│   │   ├── extras.py          # Bước 5: tóm tắt / flashcard / quiz
│   │   ├── structured.py      # read and validate JSON from the LLM (Pydantic), retry on a bad format
│   │   ├── agent_tools.py     # the 4 agent tools + Pydantic argument models (also the tool JSON schemas)
│   │   └── agent.py           # agent loop: model <-> tools, step limits
│   ├── routers/
│   │   ├── documents.py      # POST /documents/upload, GET /documents, DELETE /documents/{id}
│   │   ├── chat.py           # POST /chat/ask
│   │   ├── study_tools.py    # POST /study/summary /flashcards /quiz
│   │   └── agent.py          # POST /agent/ask
│   └── utils/
│       └── file_utils.py
├── scripts/
│   └── probe_tool_calling.py # manual check: does an OpenRouter model support tool calling?
├── static/
│   └── index.html            # UI web — không cần build, mở thẳng qua FastAPI
├── storage/                  # FAISS index + metadata từng tài liệu (tự sinh khi upload)
├── requirements.txt
├── .env.example
└── run.py
```

## 1. Cài đặt (trên VS Code)

Mở terminal trong VS Code tại thư mục project:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

> Lần đầu chạy, `sentence-transformers` sẽ tự tải model `all-MiniLM-L6-v2` (~80MB) về máy.

## 2. Cấu hình OpenRouter (LLM free)

1. Tạo tài khoản & lấy API key miễn phí tại: https://openrouter.ai/keys
2. Copy `.env.example` thành `.env`:
   ```bash
   cp .env.example .env      # Windows dùng: copy .env.example .env
   ```
3. Mở `.env`, dán key vào `OPENROUTER_API_KEY=...`

Mặc định `OPENROUTER_MODEL=openrouter/free` (auto-router tự chọn 1 model `:free` còn khả dụng).
Bạn cũng có thể chỉ định thẳng 1 model cụ thể, ví dụ:
```
OPENROUTER_MODEL=qwen/qwen3-coder:free
```
Danh sách model free luôn thay đổi theo thời gian — kiểm tra tại
https://openrouter.ai/models?max_price=0 và cập nhật lại `.env` nếu model bị gỡ.

## 3. Chạy server

```bash
python run.py
```

Hoặc:
```bash
uvicorn app.main:app --reload
```

- Giao diện web: http://localhost:8000
- API docs (Swagger UI tự sinh bởi FastAPI): http://localhost:8000/docs

## 4. Luồng sử dụng

1. Upload file `.pdf` / `.docx` / `.txt` ở sidebar → hệ thống extract → chunk (~700 ký tự, overlap 100) → embed → lưu FAISS.
2. Tab **Hỏi đáp**: nhập câu hỏi → hệ thống lấy top-k chunk liên quan nhất (cosine similarity) → LLM trả lời kèm trích nguồn dạng `Trang X · #chunk`.
3. Tab **Tóm tắt**: tóm tắt map-reduce toàn bộ tài liệu (tóm tắt từng phần rồi gộp lại).
4. Tab **Flashcard**: sinh N thẻ Q&A để ôn tập nhanh.
5. Tab **Quiz**: sinh câu hỏi trắc nghiệm có đáp án + giải thích.

## 5. Gọi thẳng API (không qua UI)

```bash
# Upload
curl -X POST http://localhost:8000/documents/upload -F "file=@/path/to/document.pdf"

# Hỏi đáp
curl -X POST http://localhost:8000/chat/ask \
  -H "Content-Type: application/json" \
  -d '{"doc_id": "abcd1234ef56", "question": "Chương 2 nói gì về mạng neural?"}'

# Tóm tắt
curl -X POST http://localhost:8000/study/summary \
  -H "Content-Type: application/json" -d '{"doc_id": "abcd1234ef56"}'

# Flashcard
curl -X POST http://localhost:8000/study/flashcards \
  -H "Content-Type: application/json" -d '{"doc_id": "abcd1234ef56", "num_cards": 10}'

# Quiz
curl -X POST http://localhost:8000/study/quiz \
  -H "Content-Type: application/json" -d '{"doc_id": "abcd1234ef56", "num_questions": 5, "num_choices": 4}'
```

## 6. Ghi chú kỹ thuật

- **Nhẹ, chạy máy yếu**: FAISS `IndexFlatIP` + MiniLM (~80MB) chạy tốt trên CPU, RAM ~1-2GB, không cần train.
- **Giảm hallucination**: prompt bắt buộc LLM chỉ trả lời dựa trên context truy xuất được, nếu không có thông tin phải nói rõ "tài liệu không đề cập".
- **Trích nguồn**: mỗi chunk giữ số trang gốc (PDF) hoặc "trang ảo" (DOCX/TXT chia mỗi ~1800 ký tự) để hiển thị `Trang X · #chunk`.
- **Persist dữ liệu**: mỗi tài liệu lưu 1 thư mục riêng trong `storage/{doc_id}/` gồm `index.faiss`, `meta.pkl`, `info.json` — restart server không mất dữ liệu.
- **Đổi sang chạy 100% offline**: có thể thay `llm_client.py` để gọi Ollama local (`http://localhost:11434/api/chat`) thay vì OpenRouter nếu muốn, cấu trúc code đã tách riêng module này để dễ swap.


## 7. Cách bước sử dụng ứng dụng:
1. Upload tài liệu
Ở sidebar bên trái, kéo thả (hoặc bấm chọn) file .pdf/.docx/.txt vào ô 'Chọn hoặc kéo thả tài liệu'. VD: bạn upload 'giao-trinh-mang-neural.pdf'. Hệ thống sẽ tự extract text, chia chunk và lưu vào FAISS — mất vài giây tùy độ dài file. Khi xong, thẻ tài liệu xuất hiện trong danh sách với số trang/chunk (VD: '45 trang · 120 chunk').
2. Chọn tài liệu để làm việc
Bấm vào thẻ tài liệu vừa upload trong sidebar (nó sẽ được highlight viền vàng). Màn hình chính bên phải hiện ra tên file + 4 tab: Hỏi đáp, Tóm tắt, Flashcard, Quiz.
3. Tab Hỏi đáp — hỏi trực tiếp thay vì đọc lại cả cuốn
Gõ câu hỏi vào ô text, VD: 'Chương 2 nói gì về mạng neural?' rồi bấm 'Hỏi' (hoặc Enter). Hệ thống lấy top 4 đoạn liên quan nhất rồi gửi cho LLM trả lời. Kết quả hiện answer + các chip nguồn dạng 'Trang 12 · #3 · 87%' — di chuột vào chip để xem đoạn text gốc được trích.
4. Tab Tóm tắt — ôn nhanh cả tài liệu
Bấm 'Tóm tắt tài liệu'. Nếu file dài, hệ thống tự chia nhỏ, tóm tắt từng phần rồi gộp lại thành 1 bản tóm tắt tổng (map-reduce), giúp bạn nắm ý chính mà không cần đọc hết 45 trang.
5. Tab Flashcard — ôn tập kiểu hỏi-đáp
Chỉnh số thẻ muốn tạo (mặc định 10, ô 'Số thẻ'), bấm 'Tạo flashcard'. Mỗi thẻ hiện câu hỏi trước, bấm 'Hiện đáp án' để xem câu trả lời — giống flashcard học từ vựng, phù hợp ôn nhanh trước khi thi.
6. Tab Quiz — tự kiểm tra bằng trắc nghiệm
Chỉnh số câu hỏi và số lựa chọn mỗi câu (mặc định 5 câu, 4 lựa chọn), bấm 'Tạo quiz'. Bấm vào 1 đáp án — hệ thống tô xanh đáp án đúng, tô đỏ nếu bạn chọn sai, kèm giải thích ngắn bên dưới.
7. Đổi/xoá tài liệu khi cần
Muốn làm việc với tài liệu khác, chỉ cần bấm thẻ tài liệu khác trong sidebar hoặc upload file mới. Muốn xoá tài liệu cũ (giải phóng dung lượng storage/), bấm nút 'Xoá' nhỏ ở góc thẻ tài liệu đó.


## 8. Agent: tool calling (`POST /agent/ask`)

`/chat/ask` always runs the same fixed pipeline: retrieve, then answer. `/agent/ask` lets the model decide. It is given four tools, calls the ones it needs (several, one after another, if necessary), reads their results and then answers.

| Tool | What it does | Arguments |
|---|---|---|
| `search_document` | Returns the passages most relevant to a query, with their page numbers | `query`, `top_k` (1-8, default 4) |
| `make_flashcards` | Question-and-answer cards, made and verified by the same code as `/study/flashcards` | `num_cards` (1-15, default 5) |
| `make_quiz` | Multiple-choice questions, same code as `/study/quiz` | `num_questions` (1-10, default 5), `num_choices` (2-6, default 4) |
| `summarize` | Map-reduce summary of the whole document, same code as `/study/summary` | none |

```bash
curl -X POST http://localhost:8000/agent/ask \
  -H "Content-Type: application/json" \
  -d '{"doc_id": "abcd1234ef56", "question": "Where does photosynthesis take place?"}'
```

Response from a real run with `nvidia/nemotron-3.5-lightning:free` (the `output` text is shortened):

```json
{
  "answer": "Photosynthesis takes place in the chloroplast. (p. 1)",
  "steps": [
    {
      "tool": "search_document",
      "arguments": {"query": "photosynthesis location", "top_k": 4},
      "ok": true,
      "output": [{"page": 1, "chunk_id": 0, "text": "Photosynthesis takes place in the chloroplast. ..."}],
      "error": null
    }
  ],
  "model": "nvidia/nemotron-3.5-lightning:free"
}
```

`steps` lists every tool call in order, with its full output. Flashcards and quiz questions therefore reach the client exactly as generated: the model only says what it made. A question that needs no tool (for example "hi") has `"steps": []`.

### How it works

1. The model receives a system prompt, the question and the four tool definitions. The JSON schema of each tool is generated from a Pydantic model. The same model validates the arguments that the LLM sends back, so schema and validation cannot drift apart.
2. If the model asks for tools, the server validates the arguments, runs the tools and sends the results back to the model. This repeats.
3. It stops when the model answers in plain text.

### Design notes

- **The server chooses the document.** No tool has a `doc_id` argument (an extra one is ignored), so the model cannot read another document.
- **Tool errors go back to the model.** Expected failures (bad arguments, an unknown tool, nothing to work on, the LLM failing inside a tool) are returned as `{"ok": false, "error": ...}`. The model can fix its call or tell the user, and the step appears in `steps` with `ok: false`. A bug inside a tool is not hidden: the request fails.
- **Limits per question.** 5 model calls, 6 tool runs, and 8000 characters of one tool result shown to the model (the response keeps the full output). The last model call may not use tools and is told to give its final answer.
- **No junk answers.** A model that still asks for tools on the last call, or writes a tool call as text instead of answering, produces a `502` and not a `200` with a meaningless answer.

| Status | When |
|---|---|
| `404` | unknown document |
| `422` | invalid request (empty question, or more than 2000 characters) |
| `502` | the LLM provider failed, or the model gave no usable answer |

### Choosing the model

Set `OPENROUTER_AGENT_MODEL` in `.env`. The model must support tool calling. Left empty, the agent uses `OPENROUTER_MODEL`, and the default `openrouter/free` can route to a model without tool support. The agent asks OpenRouter to use only providers that support tools, so a model without such a provider fails with a clear error. To check a model before using it:

```bash
python -m scripts.probe_tool_calling --model nvidia/nemotron-3.5-lightning:free --runs 3
```

The agent is tested without network access or an API key: the model is scripted, while the tools and the vector store are real. See `tests/unit/test_agent_tools.py`, `tests/unit/test_agent.py` and `tests/api/test_agent_api.py`.