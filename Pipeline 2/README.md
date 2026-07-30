# Pipeline 2 - ALQAC 2025 Legal QA

Refactor từ `pipeline.ipynb` thành package Python có cấu trúc rõ ràng cho bài toán Vietnamese legal question answering:

1. BM25 lexical retrieval trên toàn bộ corpus luật.
2. Dense retrieval bằng SentenceTransformer + FAISS/numpy.
3. LLM domain classifier để giới hạn semantic search theo bộ luật dự đoán.
4. Reciprocal Rank Fusion để gộp các luồng retrieval.
5. Cross-encoder reranking.
6. Optonal Neighboring article expansion để thêm các điều luật liền kề cùng bộ luật.
7. Optional generative reranker.
8. OpenAI generation cho Đúng/Sai, Trắc nghiệm, Tự luận.
9.  Evaluation P/R/F2@k, accuracy và semantic similarity.

## Cấu Trúc

```text
Pipeline 2/
├── data/
│   ├── alqac25_law.csv
│   ├── final_alqac25_qa_train.csv
│   └── alqac25_private_test_task2.json
├── pipeline2/
│   ├── config.py
│   ├── data.py
│   ├── evaluation.py
│   ├── pipeline.py
│   ├── cli.py
│   ├── llm/
│   └── retrieval/
├── outputs/
├── main.py
├── pipeline.ipynb
├── requirements.txt
└── README.md
```

## Cài Đặt

```bash
pip install -r requirements.txt
```

Nếu chạy trên Kaggle/GPU CUDA và muốn dùng FAISS GPU, có thể thay `faiss-cpu` bằng package FAISS GPU phù hợp môi trường CUDA. Code vẫn fallback sang numpy nếu không import được FAISS.

Tạo file `.env` từ mẫu:

```bash
copy .env.example .env
```

Sau đó mở `.env` và điền API key:

```text
OPENAI_API_KEY=your_openai_api_key_here
```

Các cấu hình model, retrieval, data path, output path cũng nằm trong `.env` và được load bởi `pipeline2/config.py`.
`OPENAI_MAX_CONCURRENCY` điều khiển số request OpenAI async chạy đồng thời.

## Cách Chạy

Chạy toàn bộ evaluation giống notebook:

```bash
python main.py
```

Kết quả sẽ được lưu vào:

```text
outputs/evaluation_report.json
outputs/wrong_retrieval_cases.json
```

Các lệnh CLI nâng cao vẫn có thể dùng nếu muốn chạy sample hoặc private test:

```bash
python -m pipeline2.cli --mode sample --sample-index 93
```

Evaluate nhanh 10 câu đầu bằng CLI:

```bash
python -m pipeline2.cli --mode evaluate --limit 10
```

Predict private test:

```bash
python -m pipeline2.cli --mode predict-private
```

Nếu máy yếu hoặc chỉ muốn kiểm tra luồng chạy:

```bash
python -m pipeline2.cli --mode sample --cpu --no-reranker --no-gen-reranker --max-law-articles 50
```

`--max-law-articles` chỉ load/embed N điều luật đầu tiên để test pipeline nhanh. Kết quả retrieval/answer khi dùng cờ này không dùng để đánh giá chất lượng thật.

Chạy gần hơn với paper `pipeline2.pdf`:

```bash
python -m pipeline2.cli --mode evaluate --domain-top-k 1 --no-global-semantic --optimize-context
```

## Ghi Chú Thiết Kế

- Notebook cũ hard-code API key và đường dẫn Kaggle. Bản refactor đọc dữ liệu từ `data/` và yêu cầu `OPENAI_API_KEY` từ môi trường.
- `main.py` load `.env` thông qua `PipelineConfig.from_env()`, vì vậy không cần export API key thủ công nếu đã có `.env`.
- OpenAI calls dùng `AsyncOpenAI`: domain classification được gửi song song trước, answer generation cũng được gửi song song sau khi retrieval/rerank sync hoàn tất.
- `load_train_questions()` xử lý CSV train có cột index thừa không tên.
- `load_private_questions()` xử lý private JSON có `choices` dạng object và chuyển thành text A/B/C/D.
- `DenseRetriever` dùng FAISS nếu có, nếu không thì dùng numpy dot product với embedding đã normalize.
- `OpenAILegalClient` được cô lập trong `llm/` để dễ thay GPT bằng model/local API khác.
- Theo `pipeline2.pdf`, cấu hình retrieval paper là Local semantic top-1 domain + Global BM25 + RRF k=60 + rerank top-10 + neighboring expansion + generative rerank. Code hiện hỗ trợ cấu hình này bằng CLI, đồng thời vẫn giữ được biến thể notebook có thêm global semantic retrieval.

## Nguồn Tham Khảo Online

- ALQAC dataset trên Hugging Face: https://huggingface.co/datasets/nguyenlab/ALQAC
- Các hệ ALQAC/Vietnamese legal QA thường dùng hybrid retrieval BM25 + dense retrieval + reranking.
- Một số paper liên quan: LAURA, ViDRILL, UTEHY-NLU@ALQAC 2025, Top 2 at ALQAC 2024.
