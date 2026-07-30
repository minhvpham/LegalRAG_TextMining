from __future__ import annotations

import pandas as pd


def build_domain_prompt(query: str, unique_laws: list[str], k_laws: int = 3) -> str:
    return f"""Bạn là một hệ thống phân loại câu hỏi pháp lý.
Hãy đọc câu hỏi sau và dự đoán tối đa {k_laws} bộ luật có khả năng chứa câu trả lời nhất.
Chỉ được chọn chính xác tên luật từ danh sách sau:
{unique_laws}

CÂU HỎI: "{query}"

TRẢ VỀ ĐỊNH DẠNG JSON:
{{"predicted_laws": ["Tên Luật 1", "Tên Luật 2"]}}"""


def build_answer_prompt(query: str, question_type: str, choices: str, context: str) -> tuple[str, str]:
    system_instruction = (
        "Bạn là một Luật sư AI chuyên tư vấn pháp luật Việt Nam. "
        "Hãy trả lời câu hỏi bằng cách phân tích Căn cứ pháp lý được cung cấp."
    )
    prompt = f"CĂN CỨ PHÁP LÝ:\n{context}\n\nCÂU HỎI: {query}\n"

    if pd.notna(choices) and str(choices).strip():
        prompt += f"\nCÁC LỰA CHỌN:\n{choices}\n"
        prompt += "YÊU CẦU TRẢ LỜI: Chỉ đưa ra ký tự đáp án đúng nhất (A, B, C, hoặc D). Không giải thích."
    elif question_type == "Đúng/Sai":
        prompt += "\nYÊU CẦU TRẢ LỜI: Chỉ trả lời 'Đúng' hoặc 'Sai'. Không giải thích."
    else:
        prompt += """\nYÊU CẦU TRẢ LỜI ĐỂ TỐI ƯU ĐỘ TƯƠNG ĐỒNG:
- Đi thẳng vào nội dung chính, không lặp lại câu hỏi.
- Ưu tiên dùng chính xác từ ngữ trong căn cứ pháp lý.
- Không tự thêm 'Theo Điều...', 'Nguồn:...', 'Căn cứ vào...' nếu không cần.
- Nếu căn cứ không đủ thông tin, chỉ đáp: 'Dựa trên căn cứ pháp lý được cung cấp, không có đủ thông tin để trả lời.'"""
    return system_instruction, prompt
