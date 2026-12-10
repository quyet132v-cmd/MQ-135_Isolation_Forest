#pragma once
#include <math.h>

enum class TrangThai { ThieuDuLieu, TrongNenCSV, LechNenCSV, NghiLoiCamBien };

// Gọi sau khi chốt nhóm, chỉ với ba đoạn đủ 600 lần đọc liên tiếp.
inline TrangThai phanLoaiMQ135(bool duBaDoan, double meanADC, double stdADC,
                               int sat1, int sat2, int sat3) {
  if (!duBaDoan || !isfinite(meanADC) || !isfinite(stdADC) ||
      meanADC < 0 || meanADC > 4095 || stdADC < 0 ||
      sat1 < 0 || sat2 < 0 || sat3 < 0 ||
      sat1 > 600 || sat2 > 600 || sat3 > 600)
    return TrangThai::ThieuDuLieu;
  const int gioiHanBaoHoa = 25;
  if (sat1 > gioiHanBaoHoa || sat2 > gioiHanBaoHoa || sat3 > gioiHanBaoHoa)
    return TrangThai::NghiLoiCamBien;
  const double x = meanADC - 2964.9320063218393;
  const double y = stdADC - 218.99556934865902;
  const double score = 0.0006940730318546109 * x*x + (0.006983890596111524) * x*y + 0.01813536704459803 * y*y;
  return score > 21.26035336217072 ? TrangThai::LechNenCSV : TrangThai::TrongNenCSV;
}
