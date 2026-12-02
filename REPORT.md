# Báo cáo Day 18

Mã số: 2A202603215
Link fork GitHub: https://github.com/VamosHuiJia/K5-L2-DAY18-NguyenGiaHuy-2A202603215-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU NVIDIA Tesla T4.

## 1. Dữ liệu và rà nhãn

Em rà 24 ảnh `test_real` và 30 ảnh `real_train` trên hai trang HTML, xuất XML rồi chuyển sang nhãn YOLO bằng lệnh `labels`. Kết quả sau khi chốt nhãn:

| Tập ảnh | Số ảnh | Car | Person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|---:|
| test_real | 24 | 88 | 30 | 108 | 9 | 1 | 26 |
| real_train | 30 | 131 | 13 | 139 | 1 | 4 | 37 |

Nhãn sơ bộ có box thừa trên nắp capo, box trùng và box chưa bao hết vật thể. Chẳng hạn, ở [r045.jpg](datasets/real_train/images/r045.jpg), box đánh dấu nắp capo sát đáy ảnh đã được xóa. Ở [r024.jpg](datasets/test_real/images/r024.jpg), biên trên của hai box `person` được chỉnh lên để bao phần đầu. Đây là trường hợp khó vì vùng đầu đã được che để ẩn danh, cần phân biệt vùng che với nền để đặt box phù hợp. Xe buýt không thuộc lớp `car` theo quy định của bài; van và xe tải vẫn thuộc lớp này. Hai XML cuối cùng được dùng thống nhất cho cả sáu lượt chạy.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 57.5

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 57.8 | 70.8 | 44.9 | 78.1 |
| synth_only | 38.0 | 44.5 | 31.6 | 95.5 |

`real_only` dùng 30 ảnh thật, còn `synth_only` dùng 448 ảnh mô phỏng; cả hai không bật augmentation. Domain gap của `synth_only` là 95.5 − 38.0 = 57.5 điểm AP50. Trên ảnh thật, baseline này thấp hơn `real_only` 19.8 điểm, dù đạt kết quả cao trên ảnh mô phỏng.

Trong [synth_only_misses.jpg](results/synth_only_misses.jpg), ảnh `r028.jpg` có xe màu bạc lớn sát mép phải và nhiều người phía xa bị đánh dấu đỏ. Cảnh có bóng cây, vật thể chồng lấn và xe chỉ hiện một phần, khiến việc phát hiện khó hơn. So với các ảnh synthetic xuất hiện trong batch, ảnh thật có nền đường và bóng đổ phức tạp hơn, trong khi nhiều ảnh mô phỏng lặp lại cảnh người đứng trước xe buýt. Những khác biệt này có thể góp phần gây domain gap; một lượt chạy chưa đủ để xác định riêng tác động của từng yếu tố.

## 3. Quá trình thử nghiệm

Các lượt đều giữ `seed = 0`, `iterations = 400`, `imgsz = 480`, `freeze = 10` và dùng đủ 30 ảnh train thật một lần. Phần chọn synthetic mới giới hạn số lượng, chưa lọc theo ngày/đêm, mưa, sương hay dùng danh sách loại ảnh. Công cụ chọn ảnh theo seed; danh sách 100 ảnh của `thu2` nằm trong danh sách 200 ảnh của `thu1`. Danh sách từng lượt được lưu tại `datasets/<tên>/train.txt`.

| Lượt | Giả thuyết | Thay đổi | AP50 thật | Kết quả và quyết định tiếp theo |
|---|---|---|---:|---|
| thu1 | Thêm synthetic giúp tăng độ đa dạng dữ liệu. | Trộn 30 ảnh thật với 200 synthetic, không augmentation. | 66.0 | Tăng 8.2 điểm so với real_only; tiếp tục thử giảm lượng synthetic. |
| thu2 | Giảm synthetic có thể giúp cân bằng hai nguồn dữ liệu tốt hơn. | Giảm từ 200 xuống 100 synthetic, giữ các mục khác của thu1. | 68.2 | Tăng 2.2 điểm so với thu1; giữ mức 100 ảnh để thử lật ngang. |
| thu3 | Lật ngang giúp model thích nghi với vị trí vật thể thay đổi. | Thêm fliplr = 0.5 vào thu2. | 65.2 | Giảm 3.0 điểm so với thu2; lật ngang riêng chưa có lợi trong lượt này. Tiếp tục thử thêm mosaic để đo tác động bổ sung. |
| thu4 | Mosaic tạo thêm bố cục và tỉ lệ vật thể khác nhau. | Thêm mosaic = 0.5 vào thu3, giữ fliplr = 0.5. | 70.2 | Tăng 5.0 điểm so với thu3 và 2.0 điểm so với thu2; chọn làm cấu hình cuối. |

Ở [thu3_batch.jpg](results/thu3_batch.jpg), ảnh thật `r059.jpg`, `r046.jpg` và các ảnh synthetic vẫn nhận ra được xe, người; box bám theo vật thể sau lật ngang. Ở [thu4_batch.jpg](results/thu4_batch.jpg), các ô có tên `train-s-03-0009.jpg` và `train-s-01-0056.jpg` cho thấy ảnh được ghép, cắt tại đường nối; box đi theo phần vật thể còn lại. Một số vật thể sát mép bị cắt nên cần chú ý khi đánh giá chất lượng ảnh ghép. Các lượt chỉ dùng augmentation lúc train, không dùng `offline.copies`, vì vậy cột Aug bằng 0 và không có ảnh `*_augmented.jpg`. Em chưa sửa `scripts/augment.py`.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 57.8 | 70.8 | 44.9 | 60.2 | 77.2 | 78.1 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 38.0 | 44.5 | 31.6 | 28.8 | 81.0 | 95.5 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 70.2 | 77.0 | 63.4 | 68.6 | 81.0 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 68.2 | 77.7 | 58.6 | 62.7 | 85.1 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 66.0 | 78.2 | 53.8 | 61.9 | 81.1 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 65.2 | 73.8 | 56.7 | 64.4 | 74.5 | 99.7 |

Em chọn **thu4**: 30 ảnh thật + 100 synthetic, `fliplr = 0.5`, `mosaic = 0.5`, 400 bước mục tiêu, `imgsz = 480`, `freeze = 10`, seed 0. AP50 thật đạt **70.2**, tăng **12.4 điểm** so với `real_only`. AP50 car tăng 6.2 điểm và person tăng 18.5 điểm; recall chung tăng từ 60.2 lên 68.6. So với `thu2`, person tốt hơn nhưng car giảm 0.7 điểm, nên cải thiện không đồng đều giữa hai lớp.

Kết quả cho thấy trộn synthetic với số lượng phù hợp có ích, còn thêm augmentation không phải lúc nào cũng tăng AP50. Tuy nhiên, cả việc so sánh và chọn cấu hình đều dùng chung 24 ảnh thật, nên kết quả có thể thiên về tập này. Các lượt mới dùng một seed và chưa có kết quả trên tập chấm riêng; mức tăng 12.4 điểm chưa chứng minh khả năng cải thiện tương tự trên ảnh mới. Việc chưa lọc chất lượng synthetic cũng là một giới hạn của phần thử nghiệm.
