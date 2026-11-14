# Dự báo độ ẩm đất 20 cm nhiều trạm từ mạng cảm biến USDA SCAN

**Multi-station Soil Moisture Forecasting for Precision Agriculture and Drought Monitoring from the USDA SCAN Sensor Network**

Nhóm 6, môn ADY201m, Đại học FPT TP.HCM, học kỳ Fall 2026 (lớp AI2110)

| | |
|---|---|
| Thành viên | Nguyễn Thiên Bảo (SE203607), Dương Hải Nam (SE200519) |
| Giảng viên hướng dẫn | ThS. Lê Võ Minh Thư |
| Bài báo | ICIIT 2027 (ACM sigconf, 6 trang): [`paper/Multi_station_Soil_Moisture_Forecasting_ICIIT2027.pdf`](paper/Multi_station_Soil_Moisture_Forecasting_ICIIT2027.pdf) |

## Bài toán

Mỗi sáng lúc 06:00, dự báo độ ẩm đất ở độ sâu 20 cm (vùng rễ) sau **24 giờ** và **72 giờ** cho **22 trạm** SCAN ở Great Plains (TX, OK, KS, NE, CO, NM), dùng số liệu theo giờ 2019–2025. Mục tiêu là mức thay đổi Δ; mô hình được chấm bằng skill so với persistence (đoán "ngày mai giống hôm nay").

Giai đoạn 1 so sánh các mô hình trên 16 đặc trưng chỉ nhìn quá khứ. Giai đoạn 2 thêm dự báo mưa NOAA GFS, biến wetting front từ cảm biến nông, kiểm tra đặc tính đất SSURGO so với một giả dược, và đánh giá dự báo như một công cụ cảnh báo tưới và cảnh báo hạn.

## Kết quả chính (test 2024, trung bình 5 seed)

| Skill so với persistence (%) | A · LightGBM gốc | B · + GFS | F · mô hình cuối | C · oracle |
|---|---:|---:|---:|---:|
| 24 giờ, test 2024 | 10,9 | 12,0 | **13,2** | 18,1 |
| 24 giờ, năm 2025 | 12,9 | 13,1 | **14,5** | 17,0 |
| 72 giờ, test 2024 | 13,9 | 16,9 | **16,9** | 27,7 |
| 72 giờ, năm 2025 | 14,9 | 16,0 | **15,9** | 25,4 |

- Mô hình cuối lấp được 32% (24 giờ) và 22% (72 giờ) khoảng cách từ mô hình gốc tới oracle biết trước mưa.
- Đặc tính đất SSURGO không hơn hằng số ngẫu nhiên mỗi trạm, nên không đưa vào mô hình cuối.
- Cảnh báo cần tưới ở 72 giờ: CSI 0,51 so với 0,24 của khí hậu.

## Cấu trúc thư mục

```
├── src/
│   ├── Buoc1_chuyen_dinh_dang.ipynb        Bước 1: file 582 cột → bảng dọc
│   ├── Buoc2_lam_sach.ipynb                Bước 2: làm sạch, chọn 22/35 trạm
│   ├── Buoc3_SQL_dac_trung.ipynb           Bước 3: 55 truy vấn DuckDB, RQ1, bảng đặc trưng
│   ├── Buoc4_chia_du_lieu.ipynb            Bước 4: chia theo năm, mục tiêu Δ, tiền xử lý
│   ├── Buoc5_hinh_RQ1.ipynb                Bước 5: 7 hình RQ1
│   ├── Buoc6_mo_hinh.ipynb                 Bước 6: mô hình, RQ2, RQ3, SHAP
│   ├── Buoc7a … Buoc7d_*.ipynb             Bước 7: dự báo mưa GFS, phân tích oracle
│   ├── Buoc8a … Buoc8c_*.ipynb             Bước 8: đất SSURGO, biến mới từ SCAN
│   ├── Buoc9_mo_hinh_gop.ipynb             Bước 9: mô hình cuối của giai đoạn 2
│   ├── Buoc10_danh_gia_nong_nghiep.ipynb   Bước 10: cảnh báo tưới và cảnh báo hạn
│   └── stage2.py                           hàm dùng chung cho Bước 7–10
├── sql/queries.sql                         toàn bộ truy vấn SQL đã chạy ở Bước 3
├── data/processed/                         dữ liệu đã xử lý, đầu vào của Bước 3 trở đi
├── report/                                 bảng table_*.csv và hình fig_*.png của mọi bước
├── paper/                                  bài báo ICIIT 2027 bản PDF và mã LaTeX
└── dashboard/                              dashboard HTML và dashboard Tableau (build.twbx)
```

## Cách chạy lại

1. Cài Python 3.11 và các thư viện: `pip install -r requirements.txt`.
2. Các notebook nằm trong `src/` nhưng dùng đường dẫn tương đối tính từ **thư mục gốc** của repository, ví dụ `data/processed/...`. Khi chạy, đặt thư mục làm việc về thư mục gốc, chẳng hạn thêm `import os; os.chdir("..")` ở ô đầu tiên.
3. Chạy theo thứ tự Bước 1 → 10. Mỗi notebook kiểm tra mã băm của file nhận từ bước trước và in nhật ký vào `report/table_stepN_log.csv`.

Dữ liệu gốc của SCAN và GFS không nằm trong repository vì quá lớn cho GitHub (file CSV 124 MB, hai file GFS 785 MB); file đất SSURGO nhỏ nên có sẵn. Muốn chạy từ Bước 1 hay Bước 7b, tải lại về `data/raw/`:

| Dữ liệu | Nguồn | Đặt vào |
|---|---|---|
| SCAN theo giờ 2019–2025, 35 trạm | USDA NRCS Soil Climate Analysis Network, Report Generator | `data/raw/SCAN_hourly_2019-2025_wide_filled.csv` |
| Dự báo mưa GFS 0,25° | NSF NCAR GDEX, mã d084001 (ds084.1), trang Get a Subset; chi tiết hai yêu cầu cắt dữ liệu ở `src/Buoc7a_lay_du_lieu_GFS.ipynb` | `data/raw/*.grib2.nc.tar` |
| Đất SSURGO (đã có sẵn) | USDA NRCS Soil Data Access, truy vấn tại tọa độ 22 trạm | `data/raw/soil_ssurgo_raw.csv` |

Từ Bước 3 trở đi có thể chạy ngay bằng `data/processed/`.

## Câu hỏi nghiên cứu

| | Câu hỏi | Notebook |
|---|---|---|
| RQ1 | Độ ẩm thay đổi thế nào theo độ sâu, theo mùa và sau mưa; hai vùng có khác nhau không? | Bước 3, 5 |
| RQ2 | Mô hình nào dự báo tốt nhất ở 24 h và 72 h, và tốt hơn persistence bao nhiêu? | Bước 6 |
| RQ3 | Mô hình có dùng được ở trạm chưa thấy, nhóm biến nào quan trọng? | Bước 6 |
| RQ4 | Dự báo mưa GFS và cảm biến nông lấy lại được bao nhiêu phần skill bị mất do chưa biết mưa? | Bước 7, 8c, 9 |
| RQ5 | Đặc tính đất SSURGO có thêm thông tin thật hay chỉ đóng vai mã trạm? | Bước 8a, 8b |
| RQ6 | Dự báo có dùng được làm cảnh báo tưới và cảnh báo hạn không? | Bước 10 |

## Nguồn dữ liệu

- Schaefer, G. L., Cosh, M. H., and Jackson, T. J. (2007). The USDA Natural Resources Conservation Service Soil Climate Analysis Network (SCAN). *Journal of Atmospheric and Oceanic Technology*, 24, 2073–2077.
- National Centers for Environmental Prediction. NCEP GFS 0.25 Degree Global Forecast Grids Historical Archive. NSF NCAR Geoscience Data Exchange, d084001.
- Soil Survey Staff, USDA NRCS. Soil Survey Geographic (SSURGO) Database.

## Dashboard

- `dashboard/Dashboard_Nhom6_SCAN.html`: mở trực tiếp bằng trình duyệt, 12 trang theo 10 bước.
- `dashboard/build.twbx`: mở bằng Tableau Desktop, 6 dashboard theo RQ1–RQ6. Dữ liệu nguồn ở `dashboard/tableau/`.
