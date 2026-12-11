# Kịch bản video demo: cải thiện LLaVA bằng prompt OCR có bố cục

Thời lượng: khoảng 12–14 phút (đề cho tối đa 30 phút).
**[MÀN HÌNH]** là thứ cần chiếu. Phần trong khung `>` là lời đọc.

## Chuẩn bị trước khi quay

1. Mở sẵn **phiên bản notebook đã chạy xong trên Kaggle** (bản 5.000 câu). Không dùng bản trên GitHub: bản đó vẫn ghi 2.000 câu và không có kết quả.
2. Mở sẵn hai ảnh trong `docs/report/figures/`: `demo_peckham.jpg` và `demo_cocacola.jpg`.
3. Mở bài báo ở cuối trang 7 (mục *Limitations*) và trang 8 (Table 6, ảnh tủ lạnh).
4. Mở VS Code với các tệp trong `textvqa/`: `ocr_precompute.py`, `ocr_layout.py`, `prompts.py`, `run_textvqa_v1.py`, `score_textvqa.py`, `compare_textvqa.py`.
5. Mở terminal, phóng to chữ, rồi chạy `cd ~/ML-Lab-3`.
6. Chạy thử ba lệnh:

```bash
python3 textvqa/show_prompts.py 39363
python3 textvqa/show_answers.py 39363 37003
bash textvqa/final_results.sh          # mất khoảng 30 giây
```

---

## Phần 1. Mở đầu và vấn đề (2 phút)

**[MÀN HÌNH]** Trang bìa báo cáo hoặc slide tiêu đề.

> Em chào thầy. Nhóm em là nhóm 10. Trong video này, nhóm em trình bày phần cải thiện mô hình LLaVA, trong bài báo Visual Instruction Tuning, NeurIPS 2023.
>
> LLaVA là mô hình nhận vào một tấm ảnh và một câu hỏi, rồi trả lời bằng văn bản. Nhóm em tập trung vào một điểm yếu: LLaVA đọc chữ trong ảnh chưa tốt.

**[MÀN HÌNH]** Bài báo: cuối trang 7, rồi ảnh tủ lạnh ở trang 8.

> Ở mục Limitations, tác giả đưa ra ví dụ ảnh chụp tủ lạnh. Để biết hộp sữa chua thuộc hãng nào, mô hình phải xử lý được ảnh có độ phân giải cao. Theo nhóm em, đọc chữ nhỏ cũng gặp khó khăn tương tự.

**[MÀN HÌNH]** Ảnh `demo_peckham.jpg`.

> Nguyên nhân nằm ở kích thước ảnh đầu vào. Phiên bản nhóm em dùng thu ảnh về 336 nhân 336, rồi cắt thành 576 ô nhỏ, mỗi ô 14 nhân 14 pixel.
>
> Trong ảnh này, chữ "Peckham" cao khoảng 20 pixel. Sau khi thu nhỏ, nó chỉ còn khoảng 10 pixel, tức là nhỏ hơn một ô. Vì vậy mô hình rất dễ đọc sai.

---

## Phần 2. Ý tưởng cải thiện (2 phút 30 giây)

**[MÀN HÌNH]** Vẫn để ảnh `demo_peckham.jpg`.

> Ý tưởng của nhóm em là: nếu mô hình khó đọc chữ, thì mình đọc giúp nó.
>
> Nhóm em chạy OCR, tức là công cụ nhận dạng chữ, trên ảnh gốc chưa thu nhỏ. Sau đó đưa các chữ đọc được vào prompt, kèm vị trí của chúng trong ảnh. Nhóm em không huấn luyện lại mô hình, chỉ thay đổi prompt.

**[MÀN HÌNH]** Terminal, chạy:
```bash
python3 textvqa/show_prompts.py 39363
```

> Câu hỏi cho ảnh này là: "Tên cuối cùng ở bên phải là gì?". Đáp án đúng là Peckham.
>
> Phía trên là các chữ mà OCR đọc được, kèm độ tin cậy và tọa độ. Từ đó, nhóm em tạo ra các prompt khác nhau.
>
> Prompt đầu tiên là baseline, chỉ có câu hỏi.
>
> Prompt thứ hai là easyocr flat. Nó liệt kê các chữ thành một danh sách, nên mô hình không biết chữ nào nằm ở đâu.
>
> Prompt thứ ba là layout ocr, đề xuất của nhóm em. Mỗi dòng chữ có thêm vị trí. Ở đây Peckham được ghi là middle-right, nên mô hình có thể nối với cụm "bên phải" trong câu hỏi.

**[MÀN HÌNH]** Bảng "Bốn điều kiện prompt" trong báo cáo.

> Để đánh giá công bằng, nhóm em so sánh bốn loại prompt. Ngoài ba loại vừa rồi, còn có rosetta ocr: dùng các chữ OCR có sẵn trong bộ dữ liệu TextVQA. Đây là cách của tác giả LLaVA 1.5, không phải đóng góp của nhóm em.
>
> Cặp so sánh quan trọng nhất là layout ocr với easyocr flat. Hai prompt này dùng cùng những chữ như nhau, chỉ khác cách trình bày, nên cho biết riêng phần bố cục có giúp ích hay không.

---

## Phần 3. Mã nguồn (3 phút)

**[MÀN HÌNH]** `ocr_precompute.py`, chỉ vào dòng có `reader.readtext`.

> Bây giờ nhóm em đi qua các phần chính của mã nguồn.
>
> Bước một là ocr precompute. Tệp này chạy EasyOCR một lần trên mỗi ảnh. Với mỗi chữ, nó lưu nội dung, độ tin cậy và tọa độ khung chữ. Lưu sẵn như vậy thì không phải chạy lại OCR khi đổi prompt.

**[MÀN HÌNH]** `ocr_layout.py`, hàm `keep()`.

> Bước hai là ocr layout, phần đóng góp chính của nhóm em, gồm hai hàm.
>
> Hàm keep bỏ các chữ có độ tin cậy dưới 0,3. Nó cũng giới hạn phần OCR ở khoảng 1.200 token. Lý do là mô hình chỉ chứa được 2.048 token, mà riêng ảnh đã chiếm 576. Nếu quá dài, phần cuối của prompt có thể bị cắt mất.

**[MÀN HÌNH]** Hàm `to_lines()`, cuộn chậm qua từng bước.

> Hàm to lines gom chữ thành dòng và gán vị trí, qua ba bước.
>
> Bước thứ nhất, gom theo chiều cao: các chữ nằm gần cùng một độ cao thì thuộc cùng một hàng.
>
> Bước thứ hai, tách theo khoảng trống: nếu hai chữ cùng hàng nhưng cách nhau quá xa thì tách ra. Như trong ảnh lúc nãy, bốn cái tên nằm cùng hàng, nhưng thuộc bốn chiếc đồng hồ khác nhau, nên phải tách thành bốn dòng.
>
> Bước thứ ba, gán vị trí: chia ảnh thành lưới 3 nhân 3, rồi xem tâm của dòng chữ rơi vào ô nào. Peckham nằm ở khoảng 82% chiều ngang và 60% chiều dọc, nên được gán nhãn middle-right.

**[MÀN HÌNH]** `prompts.py`, hàm `build_prompt()`.

> Bước ba, hàm build prompt ghép câu hỏi với phần OCR để tạo ra bốn loại prompt.

**[MÀN HÌNH]** `run_textvqa_v1.py`, dòng 61 và dòng 92.

> Bước bốn, đưa ảnh và prompt vào LLaVA tại dòng model.generate. Nhóm em đặt do sample bằng False, nghĩa là mô hình luôn chọn từ có xác suất cao nhất, không lấy ngẫu nhiên. Câu trả lời gốc được lưu vào tệp jsonl.

---

## Phần 4. Chạy thực nghiệm trên Kaggle (2 phút)

**[MÀN HÌNH]** Notebook trên Kaggle, ô cấu hình đầu tiên.

> Đây là notebook nhóm em đã chạy trên Kaggle, dùng hai GPU T4. Do giới hạn bộ nhớ, mô hình 13 tỷ tham số được chạy ở chế độ 4-bit.
>
> Ở ô đầu tiên, FULL bằng False là chạy thử 50 câu, còn True là chạy thật. CONDITIONS là danh sách các prompt cần chạy.

**[MÀN HÌNH]** Cuộn xuống mục 1. Setup.

> Phần Setup cài thư viện, nạp dữ liệu và tải mô hình LLaVA v1.

**[MÀN HÌNH]** Cuộn xuống mục 2. Smoke test.

> Mục 2 là chạy thử trên 50 câu của tập train, để kiểm tra lỗi trước khi chạy thật. Nhóm em chỉ dùng tập train ở bước này, để không chỉnh phương pháp theo đáp án của tập validation.

**[MÀN HÌNH]** Cuộn xuống mục 3. Full run, chỉ vào kết quả đã in ra.

> Mục 3 là lần chạy thật. Mỗi prompt trả lời 5.000 câu hỏi của tập validation. Baseline đã được chạy trước đó trong một notebook riêng, với cùng mô hình và cùng thiết lập.
>
> Điểm in ra ở đây là điểm trên câu trả lời gốc, chưa qua xử lý. Điểm chính thức sẽ được tính ở bước tiếp theo.

**[MÀN HÌNH]** Tab Output của Kaggle.

> Toàn bộ câu trả lời được lưu ở tab Output. Nhóm em tải về để chấm điểm trên máy cá nhân, không cần GPU.

---

## Phần 5. Kết quả (2 phút 30 giây)

**[MÀN HÌNH]** `score_textvqa.py`, hàm `short_answer()`.

> Trước hết là cách chấm điểm. Mỗi câu hỏi của TextVQA có câu trả lời của 10 người. Câu trả lời của mô hình phải khớp chính xác với họ. Nếu từ 4 người trở lên trả lời giống mô hình thì được điểm tối đa, ít hơn thì được một phần điểm.
>
> Có một vấn đề: LLaVA v1 hay trả lời cả câu. Ví dụ nó nói "The plane is numbered 34", trong khi đáp án chỉ là "34", nên bị 0 điểm.
>
> Vì vậy, nhóm em viết hàm short answer để rút ra phần trả lời ngắn. Quy tắc này được viết dựa trên 50 câu train, và áp dụng giống nhau cho cả bốn prompt.

**[MÀN HÌNH]** Terminal, chạy (có thể cắt bớt đoạn chờ khi dựng video):
```bash
bash textvqa/final_results.sh
```

> Đây là kết quả trên 5.000 câu. Nhóm em nhìn vào phần VQA accuracy.

**[MÀN HÌNH]** Chỉ vào các dòng điểm trung bình.

> Baseline được 30,23 điểm. Đề xuất của nhóm em, layout ocr, được 34,09. EasyOCR dạng phẳng được 35,93, và Rosetta cao nhất với 38,93.

**[MÀN HÌNH]** Chỉ vào dòng `layout_ocr - baseline`.

> So với LLaVA gốc, đề xuất của nhóm em tăng 3,87 điểm.
>
> Khoảng tin cậy 95% là từ 2,67 đến 5,04. Để có khoảng này, nhóm em không chạy lại mô hình, mà lấy mẫu lại các câu trả lời đã lưu 2.000 lần. Cả khoảng đều lớn hơn 0, nên mức tăng này khó có thể là do may mắn.

**[MÀN HÌNH]** Chỉ vào dòng `layout_ocr - easyocr_flat`.

> Tuy nhiên, khi so với easyocr flat, tức là cùng những chữ đó nhưng không có vị trí, thì layout ocr lại thấp hơn 1,83 điểm.
>
> Vậy kết luận là: đưa chữ OCR vào prompt có giúp mô hình, nhưng thêm bố cục thì không giúp thêm. Giả thuyết về bố cục của nhóm em không được ủng hộ.

---

## Phần 6. Ví dụ và giải thích (2 phút)

**[MÀN HÌNH]** Một bên là `demo_peckham.jpg`, một bên là terminal chạy:
```bash
python3 textvqa/show_answers.py 39363 37003
```

> Đây là hai ví dụ nhóm em chọn ra để minh họa.
>
> Ví dụ thứ nhất là trường hợp thành công. Hỏi tên cuối cùng ở bên phải, cả ba prompt kia đều sai, chỉ có layout ocr trả lời đúng là Peckham, vì nó biết chữ này nằm bên phải.

**[MÀN HÌNH]** Đổi sang ảnh `demo_cocacola.jpg`.

> Ví dụ thứ hai là trường hợp thất bại. Hỏi chữ lớn nhất trong ảnh là gì, baseline trả lời đúng là Coca-Cola. Nhưng EasyOCR không đọc được logo này, mà chỉ đọc được vài chữ nhỏ, nhiều chữ còn bị sai. Với layout ocr, mô hình đã chép lại các chữ đó thay vì tin vào những gì nó nhìn thấy.

**[MÀN HÌNH]** Bảng "VQA accuracy theo loại câu hỏi" trong báo cáo.

> Vì sao bố cục không giúp ích? Nhóm em đưa ra ba nguyên nhân có thể có.
>
> Thứ nhất, ít câu hỏi cần đến vị trí. Chỉ 12% câu hỏi có các từ như "bên trái" hay "bên phải". Ở nhóm này, bố cục không tạo khác biệt rõ ràng, còn ở các câu còn lại thì nó làm giảm 2,15 điểm.
>
> Thứ hai, EasyOCR tìm được ít đáp án hơn Rosetta. Nếu chữ đã bị thiếu hoặc đọc sai, thì biết vị trí cũng không giải quyết được.
>
> Thứ ba, prompt có bố cục khiến mô hình trả lời dài hơn, nên khó khớp chính xác với đáp án.

---

## Phần 7. Hạn chế và kết luận (1 phút)

**[MÀN HÌNH]** Mục "Hạn chế và hướng phát triển" trong báo cáo, hoặc slide kết luận.

> Cách làm của nhóm em còn một số hạn chế. Mô hình chạy ở chế độ 4-bit. Lưới 3 nhân 3 còn khá thô. Ngoài ra, nhóm em thay đổi cùng lúc cách gom dòng, thứ tự đọc và nhãn vị trí, nên chưa biết phần nào làm giảm điểm.
>
> Hướng tiếp theo là áp dụng bố cục cho các chữ của Rosetta, vì bộ OCR này tìm được nhiều đáp án hơn.
>
> Tóm lại, nhóm em đã cải thiện LLaVA v1 thêm 3,87 điểm trên TextVQA mà không cần huấn luyện lại. Thí nghiệm cũng cho thấy phần cải thiện đến từ chữ OCR, chứ không phải từ bố cục.
>
> Em cảm ơn thầy đã theo dõi.

---

## Nếu thầy hỏi

| Câu hỏi | Trả lời ngắn |
| --- | --- |
| Đóng góp riêng của nhóm là gì? | Thuật toán gom dòng và gán vị trí, thí nghiệm bốn prompt, phân tích kết quả. Dùng lại: LLaVA, EasyOCR, chữ Rosetta. |
| Rosetta cao hơn, sao không dùng Rosetta? | Đó là cách của LLaVA-1.5, không phải của nhóm. Nhóm dùng nó làm mốc so sánh. |
| Vì sao vẫn gọi là cải thiện? | Vì cao hơn mô hình gốc 3,87 điểm, khoảng tin cậy không chứa 0. |
| Sao không chỉnh lại cho tốt hơn? | Chỉnh sau khi đã xem kết quả validation thì điểm không còn khách quan. |
| Sao điểm notebook khác điểm cuối? | Notebook chấm câu trả lời gốc, điểm cuối chấm sau khi rút câu trả lời ngắn. Câu trả lời của mô hình không đổi. |
