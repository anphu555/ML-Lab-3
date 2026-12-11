- LLaVA-1.5's training data includes TextCaps, a captioning dataset built on TextVQA's images. Before writing the report, check whether TextCaps actually used any TextVQA validation images. If it did, some val images aren't fully unseen by the model. List it as a limitation either way. Since all your conditions share the same images, the comparison between conditions is still fair.
- The weakness you need to address: §3.4 says to improve "the studied model", and the paper you're studying describes v1. A grader could object that you improved a different model. Two ways to handle it:
1. Explain it in the report. Under §3.3.1 ("a simplified implementation is acceptable when its limitations and differences from the paper are clearly justified"), state that v1.5 is the authors' direct follow-up with the same design. Cite both papers, which the README already does. This is the minimum.
2. Add a small v1 run (stronger). Run baseline and layout_ocr on a few hundred TextVQA questions with the v1 checkpoint. The ScienceQA reproduction already needs the original repo working, so the setup cost is mostly paid. If layout OCR helps on both versions, the objection goes away.

1. easyocr_flat doesn't exist yet. It should be EasyOCR's words in Rosetta's exact format (Reference OCR token: a, b, c). Then:
   - rosetta_ocr vs easyocr_flat measures the gain from the OCR engine.
   - easyocr_flat vs layout_ocr measures the gain from your layout formatting.

   Without it, you can't attribute any gain to your idea.
2. The model has never seen this format. LLaVA-1.5 was evaluated with the Reference OCR token: phrasing, while - [top-center] ... is new to it. That could help or confuse it, and only the ablation will show which.
3. The empty-OCR case is handled differently. rosetta_ocr writes none, while layout_ocr falls back to baseline. It's minor, but it should either be made consistent or stated in the report.
4. Nothing has been tuned yet. The values min_confidence=0.3, gap_factor=1.5, the half-word-height row tolerance and the wording were never tuned. The TODO says to tune them on about 50 questions from the TextVQA train split and then freeze them before touching validation.
5. The OCR cache is reread on every question (cached_ocr_lines reloads the whole jsonl each call). That's slow over 5,000 questions, so it should be loaded once into memory.



Why your plan isn't that:
- §3.4 item 2 lists "a change in preprocessing, feature engineering, ..." as a valid improvement. Running a separate OCR model and building structured layout features from it is a pipeline and feature-engineering change. The new information comes from a second model, not from clever wording.
- You already have evidence that the input pipeline matters: adding OCR tokens moved accuracy from 46.86% to 56.61%.
- What would make it weak is tuning the wording itself. You can avoid that by freezing the wording early, tuning only on the train split, and using the ablations to show where any gain comes from.


Dạ em chào thầy em là Phú nhóm 10 lớp ML 24KHMT2. Nhóm em đang làm lab 3 paper Visual Instruction Tuning (LLaVA NeurIPS 2023) và chọn option cải thiện model nhưng bọn em muốn biết alf liệu cái hướng bọn em đề xuất có tính là hướng cái thiện hợp lệ hay ko

1. Hướng cải thiện của nhóm
Paper có nêu hạn chế là LLaVA thu nhỏ ảnh về độ phân giải thấp nên ko đọc được chữ nhỏ trong ảnh. Nhóm em đánh giá trên tập TextVQA (khác với của paper). Cách cải tiến của nhóm là: chạy OCR trên ảnh gốc trích xuất rồi gom các từ thành dòng theo thứ tự đọc + gắn vị trí tương đối như top left, bottom right,.. rồi đưa cho input văn bản của LLaVA

2. Những điểm nhóm em làm rõ trước
- Phiên bản model: paper này dùng LLaVA v1, nhưng nhóm em cải thiện LLaVA-1.5 (1 paper khác của tác giả, CVPR 2024). Lý do: v1 được train để trả lời kiểu conversation nên ko phù hợp với cách TextVQA chấm, còn v1.5 chạy được trên gpu kaggle free. Kiến trúc 2 bản na ná nhau (CLIP + projector + Vicuna)
- Tác giả đã dùng OCR: Khi đánh giá LLaVA-1.5 trên TextVQA, nhóm tác giả đã đưa sẵn các token OCR (Rosetta) vào prompt. Nhóm em định dùng nó làm baseline để so sánh. Đóng góp của nhóm là phần tổ chức bố cục gom dòng, thứ tự đọc, vị trị + OCR mới

3. Câu hỏi của nhóm em
- Cải thiện kiểu OCR + đưa thông tin có cấu trúc vào prompt có được xem là hợp lệ cho option 2 và có được xét điểm bonus ko ạ?
- Việc thực hiện cải tiến trên v1.5 thay vì v1 có được chấp nhận ko ạ?