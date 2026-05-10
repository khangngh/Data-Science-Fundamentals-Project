# Problem 2: Phân tích Tình trạng Quá tải Thang máy tại IUH

## Tổng quan
Dự án thực hiện phân tích dữ liệu khảo sát sinh viên tại Trường Đại học Công nghiệp TP.HCM (IUH) về vấn đề quá tải thang máy. Mục tiêu là tìm ra các nguyên nhân chính và đề xuất các giải pháp khả thi để cải thiện tình trạng này.

## Quy trình Thực hiện
Dự án được thực hiện thông qua các bước xử lý dữ liệu chuyên sâu trong tệp `Problem2.ipynb`:

### 1. Tiền xử lý Dữ liệu
- Import dữ liệu từ tệp `DuLieu.xlsx`.
- Xử lý các giá trị thiếu (Null) và chuẩn hóa tên cột (Ngành học, Khóa, Tên).
- Phân tách các câu hỏi định lượng và định tính.

### 2. Số hóa Dữ liệu (Encoding)
- **Câu hỏi trắc nghiệm**: Sử dụng thang đo Likert 5 mức độ:
    - 1: Hoàn toàn không đồng ý
    - 2: Không đồng ý
    - 3: Không ý kiến
    - 4: Đồng ý
    - 5: Hoàn toàn đồng ý
- **Câu hỏi mở (Q5, Q12, Q13)**: Mã hóa các ý kiến định tính thành các nhóm số để phân tích thống kê:
    - 0: Không có ý kiến
    - 1: Xây thêm thang máy
    - 2: Mở rộng không gian
    - 3: Phân bổ sinh viên/Lệch ca
    - 4: Khuyến khích đi thang bộ
    - 5: Nâng cấp thiết bị
    - 6: Ứng dụng công nghệ
- **Câu hỏi phức hợp (Q8)**: Sử dụng mã hóa nhị phân để kết hợp hai yếu tố "Đi bộ" và "Sự ảnh hưởng".

### 3. Phân tích & Kết quả
- Xác định mức độ căng thẳng và mệt mỏi của sinh viên khi phải chờ đợi lâu.
- Đánh giá sự ảnh hưởng của việc kẹt thang máy đến lịch học và sinh hoạt.
- Phân tích tính hiệu quả của các giải pháp từ góc nhìn của sinh viên.

## Các Giải pháp Đề xuất
Dựa trên kết quả phân tích, các giải pháp tiềm năng bao gồm:
1. Khuyến khích sinh viên học tại các tầng thấp (1-3) sử dụng cầu thang bộ.
2. Nâng cấp tải trọng và tốc độ di chuyển của hệ thống thang máy hiện tại.
3. Điều chỉnh thời gian bắt đầu và kết thúc tiết học để giảm mật độ tập trung tại một thời điểm.
4. Tuyên truyền và nâng cao ý thức xếp hàng, sử dụng thang máy văn minh.

## Công nghệ Sử dụng
- **Ngôn ngữ**: Python
- **Thư viện**: Pandas, Matplotlib, Seaborn
- **Công cụ**: Jupyter Notebook
