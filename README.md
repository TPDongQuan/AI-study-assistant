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
│   │   └── extras.py          # Bước 5: tóm tắt / flashcard / quiz
│   ├── routers/
│   │   ├── documents.py      # POST /documents/upload, GET /documents, DELETE /documents/{id}
│   │   ├── chat.py           # POST /chat/ask
│   │   └── study_tools.py    # POST /study/summary /flashcards /quiz
│   └── utils/
│       └── file_utils.py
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