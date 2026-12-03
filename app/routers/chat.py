"""
Router: /chat
- POST /chat/ask -> nhận câu hỏi + doc_id, chạy pipeline RAG, trả lời kèm trích nguồn
file này giống nhân viên phục vụ bàn (waiter): Waiter (nhân viên phục vụ) = file chat.py → không nấu ăn, chỉ nhận order, chuyển vào bếp, rồi bưng đồ ăn ra cho khách.
"""
from fastapi import APIRouter, HTTPException # 	Tạo riêng cho domain "chat", chèn mã HTTP + message

from app.models.schemas import AskRequest, AskResponse # Pydantic model — định nghĩa cấu trúc dữ liệu vào/ra
from app.services import vector_store
from app.services.llm_client import LLMError
from app.services.rag_pipeline import answer_question # Hàm chứa toàn bộ pipeline RAG

# prefix - tránh lặp code, sau này đổi tên nhóm endpoint (ví dụ /chat → /v2/chat), chỉ sửa đúng 1 dòng này.
router = APIRouter(prefix="/chat", tags=["chat"]) # mọi route khai báo trong file này tự động có tiền tố /chat ở đầu URL. Route @router.post("/ask") bên dưới thực chất trở thành /chat/ask

# Hàm ask: Nhận 1 câu hỏi của người dùng gắn với 1 tài liệu cụ thể (doc_id), chạy pipeline RAG để tìm nội dung liên quan và sinh câu trả lời, trả về kèm nguồn trích dẫn.
# Input: payload: AskRequest - AskRequest phải có tối thiểu: doc_id, question, top_k, history
# Output: AskResponse - response_model=AskResponse

# Việc khai báo này bắt FastAPI validate lại output trước khi trả về client — đảm bảo dù logic bên trong trả về gì, response cuối cùng luôn đúng cấu trúc đã cam kết
@router.post("/ask", response_model=AskResponse) 
def ask(payload: AskRequest):

    # Vì sao đặt bước này lên đầu tiên: kỹ thuật gọi là guard clause. Kiểm tra điều kiện bắt buộc và thoát sớm (early return/raise)
    if vector_store.get_info(payload.doc_id) is None: # Bước 1: Kiểm tra tài liệu có tồn tại không
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu, hãy upload trước.") # mã lỗi 404. giúp client (frontend) biết cách xử lý phù hợp (hiển thị thông báo "vui lòng upload tài liệu").

    # payload.history là list các Pydantic object (ví dụ mỗi phần tử có dạng {role: "user", content: "..."}
    # .model_dump() (API của Pydantic v2) convert từng object đó thành dict Python thuần túy.
    # cần bước convert: tầng service là hàm Python thuần. Nguyên tắc decoupling nên rag_pipeline.py có thể được gọi độc lập ở bất kỳ đâu (test script, CLI, background job) mà không cần cài đặt/import FastAPI.
    history = [m.model_dump() for m in payload.history] # Chuẩn hóa lịch sử hội thoại

    try:
        # Logic: đây là nơi gọi sang tầng service thực sự chạy retrieve + generate
        result = answer_question(payload.doc_id, payload.question, payload.top_k, history)

    # try/except để bắt 2 loại lỗi đã biết trước có thể xảy ra:
    except FileNotFoundError as e:
        # 404: Tài nguyên không tồn tại 
        raise HTTPException(status_code=404, detail=str(e)) from e
    except LLMError as e:
        # 502 (Bad Gateway): Server của mình bình thường, nhưng dịch vụ phụ thuộc (LLM) đang lỗi — lỗi phía bên thứ 3 (Gọi API LLM (OpenRouter) thất bại: timeout, hết quota,)
        raise HTTPException(status_code=502, detail=str(e)) from e

    # Trả kết quả. Logic: result là 1 dict Python trả về từ answer_question() (khả năng cao gồm các field như answer, sources, doc_id)
    return AskResponse(**result) # ** unpack dict thành keyword argument để khởi tạo object AskResponse

    # Vì sao không return thẳng dict luôn (vì FastAPI có thể tự serialize dict theo response_model): việc convert tường minh sang AskResponse(**result) giúp lỗi lộ ra sớm và rõ ràng hơn