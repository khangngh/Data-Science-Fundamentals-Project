# Problem 3: Phân loại Trích dẫn theo Tác giả (Quote Classification)

## Tổng quan
Mục tiêu của bài toán này là xây dựng một mô hình học máy có khả năng dự đoán tác giả của một câu trích dẫn (quote) dựa trên nội dung văn bản và thông tin năm sinh của tác giả. Đây là một bài toán phân loại văn bản kết hợp với đặc trưng số.

## Dữ liệu
- **`Quotes.csv`**: Chứa danh sách các trích dẫn, tên tác giả và ngày/năm sinh.
- **`tfidf_extracting.csv`**: Dữ liệu sau khi đã trích xuất đặc trưng bằng TF-IDF.

## Kiến trúc Mô hình
Dự án sử dụng thuật toán **Random Forest Classifier** với các bước xử lý trong Pipeline:

### 1. Trích xuất Đặc trưng (Feature Engineering)
- **Văn bản**: Sử dụng `TfidfVectorizer` để chuyển đổi câu trích dẫn thành vector số.
    - Sử dụng `ngram_range=(1, 2)` (Unigram và Bigram).
    - Loại bỏ từ dừng (Stop words).
- **Năm sinh**: Trích xuất năm sinh từ chuỗi ngày tháng và xử lý dữ liệu thiếu bằng phương pháp gán giá trị trung vị (`Median Imputation`), sau đó chuẩn hóa bằng `StandardScaler`.

### 2. Huấn luyện Mô hình
- Sử dụng `ColumnTransformer` để kết hợp đặc trưng văn bản và đặc trưng số.
- Thuật toán Random Forest được cấu hình với `class_weight='balanced'` để xử lý vấn đề mất cân bằng dữ liệu (một số tác giả có nhiều trích dẫn hơn người khác).

## Kết quả Đạt được
Mô hình đạt được hiệu suất khá ấn tượng trên tập dữ liệu mẫu:
- **Độ chính xác (Accuracy)**: **70.6%**
- **Số lượng tác giả**: 15 người
- **Tổng số trích dẫn**: 65 câu

### Báo cáo Phân loại (Trích dẫn):
| Tác giả | Precision | Recall | F1-score |
| :--- | :---: | :---: | :---: |
| Albert Einstein | 0.75 | 1.00 | 0.86 |
| J.K. Rowling | 0.67 | 1.00 | 0.80 |
| C.S. Lewis | 1.00 | 1.00 | 1.00 |
| Dr. Seuss | 1.00 | 1.00 | 1.00 |

## Cách Chạy Mã Nguồn
1. Đảm bảo đã cài đặt các thư viện: `pandas`, `scikit-learn`, `numpy`.
2. Chạy file `RandomForrest.py` hoặc notebook `Problem3.ipynb`.
3. Mô hình sẽ hiển thị độ chính xác và một số ví dụ dự đoán thực tế.

## Hướng Phát triển
- Thu thập thêm trích dẫn cho các tác giả có ít dữ liệu để tăng recall.
- Thử nghiệm với các mô hình ngôn ngữ lớn (LLMs) hoặc Word Embeddings (Word2Vec, BERT) để hiểu ngữ nghĩa tốt hơn.
