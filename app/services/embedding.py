"""
Bước 2 (phần a) — Embedding: encode text thành vector bằng model nhỏ `all-MiniLM-L6-v2`.

Model được load 1 lần duy nhất (singleton) để tránh tốn RAM/thời gian load lại mỗi request.
"""
from functools import lru_cache # Decorator cache kết quả trả về của hàm

#from typing import List

from typing import TYPE_CHECKING, List
 
import numpy as np # Thư viện tính toán số/ma trận	

#from sentence_transformers import SentenceTransformer # Thư viện load và chạy model embedding

from app.config import settings # Đọc settings.EMBEDDING_MODEL (file config)

if TYPE_CHECKING:  # type hints only; the real import is lazy, inside get_embedding_model()
    from sentence_transformers import SentenceTransformer

'''
get_embedding_model() — Singleton Pattern:
Chức năng: Load model embedding từ ổ đĩa/internet vào RAM, và đảm bảo việc load này chỉ xảy ra đúng 1 lần trong suốt vòng đời của ứng dụng.
Input: không có tham số (ngoài việc đọc settings.EMBEDDING_MODEL từ config toàn cục).
Output: 1 object SentenceTransformer — model đã sẵn sàng để gọi .encode().
- Đây chính là cách triển khai Singleton Pattern (1 pattern kinh điển trong lập trình hướng đối tượng) theo kiểu "Pythonic" 
không cần viết class riêng với biến static như Java/C++, chỉ cần 1 decorator.
- Load 1 model AI (dù nhỏ như all-MiniLM-L6-v2, khoảng 80MB) từ ổ đĩa vào RAM tốn thời gian đáng kể (thường vài trăm ms đến vài giây) 
nếu không cache, mỗi lần có request gọi embed_texts(), hàm này sẽ load lại model từ đầu, 
khiến mọi request đều chậm như lần đầu tiên, dù model không hề thay đổi.
'''

@lru_cache(maxsize=1)
def get_embedding_model() -> "SentenceTransformer":
    """
    Trả về instance model đã load, cache lại để dùng xuyên suốt vòng đời app.
    """
    # Import here so that importing this module does not load torch.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.EMBEDDING_MODEL)


'''
embed_texts(texts: List[str]) -> np.ndarray:
- Chức năng: Nhận vào 1 danh sách đoạn text (ví dụ các chunk từ 1 tài liệu), trả về ma trận vector tương ứng — mỗi text 1 vector.
- Input: texts: List[str] — danh sách chuỗi text (có thể là 1 hoặc nhiều phần tử).
- Output: np.ndarray — ma trận 2 chiều, shape (số_lượng_text, số_chiều_vector). Với model all-MiniLM-L6-v2, số chiều là 384 
nghĩa là mỗi câu được biểu diễn bằng 384 con số.
Logic từng bước và vì sao cần từng tham số

Bước 1: model = get_embedding_model() — lấy lại model đã cache (không load lại).

Bước 2: model.encode(texts, ...) — đây là bước tính toán thật sự: đưa text qua model neural network, ra vector số. Ba tham số truyền vào đều có lý do cụ thể:
'''

def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Encode danh sách text thành ma trận vector đã chuẩn hoá L2 (để dùng
    cosine similarity thông qua inner product trong FAISS).
    """
    model = get_embedding_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,  # chuẩn hoá sẵn -> inner product = cosine similarity
        show_progress_bar=False,
    )
    return vectors.astype("float32")

'''
embed_query(text: str) -> np.ndarray:
- Chức năng: Encode 1 câu hỏi duy nhất (query của người dùng khi hỏi RAG) thành vector, để dùng cho việc search trong FAISS.
Input: text: str — 1 chuỗi câu hỏi đơn lẻ (không phải list).
Output: np.ndarray — vector shape (1, dim), tức ma trận có 1 hàng, không phải vector 1 chiều đơn thuần.
- Vì sao hàm này chỉ là 1 dòng gọi lại embed_texts
Về mặt logic: encode 1 câu hỏi hay encode nhiều chunk tài liệu về bản chất là cùng 1 phép toán 
đưa text qua cùng 1 model, cùng 1 cách chuẩn hoá. Không có lý do gì để viết lại logic riêng.
- FAISS yêu cầu input cho việc search phải là ma trận 2 chiều, kể cả khi bạn chỉ search 1 câu hỏi 
vì API của FAISS được thiết kế để hỗ trợ search hàng loạt (batch search) nhiều câu hỏi cùng lúc, 
hiệu quả hơn nhiều so với việc gọi search() từng câu một. 
Việc embed_query tái sử dụng embed_texts và tự động cho ra đúng shape (1, dim) giúp code gọi FAISS search phía sau
(vector_store.py) không cần tự reshape lại vector thủ công 
tránh được 1 lớp lỗi rất phổ biến trong các dự án ML là lỗi shape mismatch (kích thước ma trận không khớp) 
khi ghép các bước xử lý lại với nhau.
- Tóm gọn dễ nhớ: embed_query không phải là 1 hàm "làm việc khác" 
nó chỉ là 1 lớp vỏ (wrapper) mỏng giúp code gọi nó ở nơi khác đọc rõ ý nghĩa hơn 
("à, đây là encode 1 câu hỏi để search" thay vì phải tự nhớ "phải bọc list khi gọi embed_texts").
'''

def embed_query(text: str) -> np.ndarray:
    """
    Encode 1 câu hỏi -> vector 2D shape (1, dim) để đưa vào FAISS search.
    """
    return embed_texts([text])
