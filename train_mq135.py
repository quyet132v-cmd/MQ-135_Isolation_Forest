
import argparse
import csv
import math
import statistics
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv_file", type=Path)
parser.add_argument("--out", type=Path, default=Path("ket_qua_mq135"))
args = parser.parse_args()
with args.csv_file.open(encoding="utf-8-sig", newline="") as stream:
    rows = sorted(csv.DictReader(stream), key=lambda row: row["Window_start"])

# Chia theo thời gian, không đưa thông tin từ phần kiểm tra vào mô hình.
n_train = len(rows) * 70 // 100
n_cal = len(rows) * 15 // 100
train = rows[:n_train]
cal = rows[n_train:n_train + n_cal]
test = rows[n_train + n_cal:]
if len(train) < 3 or not cal or not test:
    parser.error("Cần thêm dữ liệu cho ba phần học, chọn ngưỡng và kiểm tra.")
if any(row["Fault_any_30min"] == "1" for row in train + cal):
    parser.error("Phần học hoặc chọn ngưỡng chứa nhóm đã xác nhận lỗi.")

def sat_counts(row):
    return [int(row[col]) for col in (
        "Sat_count_0_10min", "Sat_count_10_20min", "Sat_count_20_30min"
    )]

means = [float(row["ADC_mean"]) for row in train]
stds = [float(row["ADC_std"]) for row in train]
a, b = statistics.mean(means), statistics.mean(stds)
v, w = statistics.variance(means), statistics.variance(stds)
cov = statistics.covariance(means, stds)
det = v * w - cov ** 2
if det <= 0:
    parser.error("Hai đặc trưng không đủ biến thiên để tính mô hình.")
# Ba hệ số độc lập của ma trận hiệp phương sai nghịch đảo.
i, j, k = w / det, -cov / det, v / det

def score(row):
    x = float(row["ADC_mean"]) - a
    y = float(row["ADC_std"]) - b
    return i*x*x + 2*j*x*y + k*y*y

cut = sorted(map(score, cal))[math.ceil(0.99 * len(cal)) - 1]
limit = max(max(sat_counts(row)) for row in train)
h=f'''#pragma once
#include <math.h>

enum class TrangThai {{ ThieuDuLieu, TrongNenCSV, LechNenCSV, NghiLoiCamBien }};

// Gọi sau khi chốt nhóm, chỉ với ba đoạn đủ 600 lần đọc liên tiếp.
inline TrangThai phanLoaiMQ135(bool duBaDoan, double meanADC, double stdADC,
                               int sat1, int sat2, int sat3) {{
  if (!duBaDoan || !isfinite(meanADC) || !isfinite(stdADC) ||
      meanADC < 0 || meanADC > 4095 || stdADC < 0 ||
      sat1 < 0 || sat2 < 0 || sat3 < 0 ||
      sat1 > 600 || sat2 > 600 || sat3 > 600)
    return TrangThai::ThieuDuLieu;
  const int gioiHanBaoHoa = {limit};
  if (sat1 > gioiHanBaoHoa || sat2 > gioiHanBaoHoa || sat3 > gioiHanBaoHoa)
    return TrangThai::NghiLoiCamBien;
  const double x = meanADC - {a!r};
  const double y = stdADC - {b!r};
  const double score = {i!r} * x*x + ({2*j!r}) * x*y + {k!r} * y*y;
  return score > {cut!r} ? TrangThai::LechNenCSV : TrangThai::TrongNenCSV;
}}
'''

args.out.mkdir(parents=True, exist_ok=True)
(args.out / "MoHinhMQ135.h").write_text(h, encoding="utf-8")
with (args.out / "kiem_tra.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["Window_start", "Fault_any_30min", "score", "ket_qua"])
    for row in test:
        value = score(row)
        status = "TrongNenCSV"
        if max(sat_counts(row)) > limit:
            status = "NghiLoiCamBien"
        elif value > cut:
            status = "LechNenCSV"
        writer.writerow([row["Window_start"], row["Fault_any_30min"], round(value, 5), status])
print(f"Train={len(train)}, calibration={len(cal)}, test={len(test)}")
print(args.out.resolve())
