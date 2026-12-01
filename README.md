# GVE-Louvain trên bộ nhớ dùng chung: mã nguồn và thực nghiệm

Nhóm cài đặt lại thuật toán GVE-Louvain (Sahu, arXiv:2312.04876) bằng C++17/OpenMP và chạy lại thực nghiệm của bài báo. Báo cáo và slide nằm trên Overleaf.

## Cấu trúc thư mục

```
code/
  gve_louvain.cpp        mã nguồn chính (khoảng 800 dòng)
  plot_results.py        vẽ biểu đồ từ các tệp CSV
  tiny.mtx               đồ thị nhỏ để chạy thử
  results/               kết quả đo (*.csv, *.log) và biểu đồ (figures/)
data/                    3 đồ thị thực nghiệm (không có trong repo vì quá lớn, tải theo mục bên dưới)
```

## Yêu cầu

- GCC có hỗ trợ C++17 và OpenMP: Linux, hoặc MinGW-w64 trên Windows (ví dụ cài bằng `winget install BrechtSanders.WinLibs.POSIX.UCRT`).
- Python 3 có `matplotlib`, chỉ cần để vẽ biểu đồ.

## Biên dịch

```bash
cd code
g++ -std=c++17 -O3 -march=native -fopenmp -static -o gve_louvain gve_louvain.cpp
```

Trên Linux có thể bỏ `-static`.

## Tải dữ liệu

Tải từ SuiteSparse Matrix Collection (chọn định dạng *Matrix Market*), giải nén vào `data/`:

| Đồ thị | Loại | Trang tải |
|---|---|---|
| asia_osm | Đường bộ (OpenStreetMap) | https://sparse.tamu.edu/DIMACS10/asia_osm |
| com-LiveJournal | Mạng xã hội | https://sparse.tamu.edu/SNAP/com-LiveJournal |
| indochina-2004 | Đồ thị web | https://sparse.tamu.edu/LAW/indochina-2004 |

Mỗi gói tải về có thể chứa thêm các tệp phụ (tọa độ, nhãn cộng đồng có sẵn). Chương trình chỉ dùng tệp `<tên>.mtx` chính. indochina-2004 cần khoảng 8 GB RAM khi chạy.

## Chạy

**1. Kiểm tra tính đúng.** Chạy 7 phép kiểm tra tự động: Q của đồ thị hai tam giác bằng 5/14, tổng cộng dồn song song đúng, tìm đúng 2 cộng đồng với 1, 2, 4, 8 luồng.

```bash
./gve_louvain --test
```

**2. Chạy thử trên đồ thị nhỏ.**

```bash
./gve_louvain tiny.mtx 1 1,2
```

**3. Chạy đo.** Tham số thứ hai là số lần chạy mỗi cấu hình, tham số thứ ba là danh sách số luồng.

```bash
./gve_louvain ../data/asia_osm/asia_osm.mtx 5 1,2,4,8 > results/asia_osm.csv
./gve_louvain ../data/com-LiveJournal/com-LiveJournal.mtx 5 1,2,4,8 > results/com-LiveJournal.csv
./gve_louvain ../data/indochina-2004/indochina-2004.mtx 5 1,2,4,8 > results/indochina-2004.csv
```

Thông tin nạp đồ thị và tiến trình in ra stderr. Muốn lưu lại thì thêm `2> results/<tên>.log`.

**4. Vẽ biểu đồ.**

```bash
python plot_results.py results results/figures
```

Lệnh này tạo `speedup.pdf`, `phase_speedup.pdf` và `phases.pdf`.

## Các cột trong tệp CSV

| Cột | Ý nghĩa |
|---|---|
| `Threads` | số luồng |
| `GeoTime(s)` | thời gian chạy, trung bình nhân của các lần chạy |
| `Speedup_All`, `Speedup_Move`, `Speedup_Agg`, `Speedup_Others` | tăng tốc so với 1 luồng: tổng thể, pha di chuyển, pha tổng hợp, phần còn lại |
| `Modularity` | Q trung bình |
| `Communities` | số cộng đồng ở lần chạy cuối |
| `Throughput(M_edges/s)` | triệu mục kề xử lý mỗi giây |
| `Move(%)`, `Agg(%)`, `Others(%)` | tỷ trọng thời gian của từng phần |
| `FirstPass(%)` | tỷ trọng thời gian của lượt đầu tiên |

## Kết quả của nhóm

Đo trên máy Intel Core i7-1185G7 (4 lõi, 8 luồng), 16 GB RAM:

| Đồ thị | 1 luồng | Nhanh nhất | Tăng tốc | Q |
|---|---|---|---|---|
| asia_osm | 8,74 s | 3,10 s (8 luồng) | 2,81× | 0,999 |
| com-LiveJournal | 5,33 s | 2,09 s (8 luồng) | 2,55× | 0,711 |
| indochina-2004 | 7,81 s | 3,95 s (4 luồng) | 1,98× | 0,964 |

`indochina-2004_rerun.csv` là lần chạy lại các mức 4 và 8 luồng khi máy còn đủ RAM.
