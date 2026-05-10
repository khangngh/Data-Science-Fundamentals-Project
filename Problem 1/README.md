# Problem 1: Khảo sát Thanh niên và Mạng xã hội & Phân tích Phản hồi AI

## Tổng quan
Mục tiêu của bài toán này là nghiên cứu thói quen sử dụng mạng xã hội của thanh niên và đánh giá khả năng phản hồi của AI (ChatGPT) đối với các câu hỏi khảo sát tương tự. Dự án tập trung vào việc so sánh dữ liệu thực tế và dữ liệu do AI tạo ra, đồng thời đánh giá chất lượng phản hồi của AI dựa trên các tiêu chí khoa học.

## Dữ liệu
Dự án sử dụng các tệp dữ liệu sau:
- **`Data.csv`**: Chứa 103 câu hỏi khảo sát về thói quen sử dụng mạng xã hội (tiếng Anh và tiếng Việt) cùng với các câu trả lời mẫu và điểm đánh giá sơ bộ.
- **`DChatGPT.csv`**: Tập dữ liệu gồm 525 câu hỏi và câu trả lời do ChatGPT thực hiện, đi kèm với các chỉ số đánh giá chi tiết:
    - **Clarity (Độ rõ ràng)**
    - **Relevance (Độ liên quan)**
    - **Bias (Độ thiên kiến)**
    - **Response Quality (Chất lượng phản hồi)**
    - **Respondent Experience (Trải nghiệm người trả lời)**
- **`translation_eval_metrics.xlsx`**: Các chỉ số đánh giá chất lượng dịch thuật hoặc tương quan giữa các ngôn ngữ trong khảo sát.

## Nội dung Phân tích
1. **Thói quen sử dụng**: Phân tích tần suất, thời gian và mục đích sử dụng các nền tảng phổ biến như Instagram, TikTok, Facebook.
2. **Tác động tâm lý**: Nghiên cứu các hiện tượng như FOMO (sợ bỏ lỡ), lo âu, stress và ảnh hưởng đến lòng tự trọng do mạng xã hội gây ra.
3. **Đánh giá AI**: 
    - Đánh giá tính chân thực của các câu trả lời do ChatGPT tạo ra so với người thật.
    - Phân tích các ghi chú (Notes) để hiểu rõ hơn về các hạn chế của AI trong việc mô phỏng trải nghiệm con người.
    - Tính toán điểm tổng trung bình (**Avg Total Score**) để xác định hiệu quả của mô hình AI trong từng nhóm chủ đề.

## Kết luận
Bài toán giúp hiểu rõ hơn về sự giao thoa giữa hành vi con người trên không gian số và khả năng của AI trong việc hiểu/phản hồi các vấn đề xã hội phức tạp.
