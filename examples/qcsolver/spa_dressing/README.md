# SPA dressing: SPA làm tham chiếu cho uCJ, ADAPT-VQE và SQD (prototype)

Mã thử nghiệm cổ điển (statevector, không nhiễu) để trả lời: thêm gì lên trạng thái SPA thì thu được phần
tương quan mà SPA bỏ sót, và tham chiếu SPA có lợi hơn tham chiếu Hartree–Fock không. Đây là prototype nghiên
cứu, không phải API của `pycmf`; nó chỉ dùng `pycmf.qcsolver` (`lucj`, `sqd`) ở hai script SQD.

## Tệp

| Tệp | Nội dung |
|---|---|
| `dressing.py` | Bộ mô phỏng trong sector (N_alpha, N_beta) với toán tử dày/thưa: Hamiltonian, S², các khối ansatz (trao đổi cặp SPA, quay orbital, nhảy cặp, Jastrow, kích thích đôi giữa các cặp), gradient giải tích, **ADAPT** (`build_pool`, `adapt`) |
| `fastsim.py` | Bản không lưu ma trận cho sector lớn hơn (đã chạy tới 8 orbital, 4900 định thức); lấy mẫu và SQD (`sqd_curve`, `solve_fixed`) |
| `run_dressing.py` | Mọi biến thể dressing trên một hệ + **ADAPT từ HF so với ADAPT từ SPA-OO** |
| `run_ucj_study.py`, `run_ucj_robust.py` | Cắt bớt uCJ (quay thực, Jastrow cục bộ, kiểu LUCJ, hai lớp) trên tham chiếu SPA và HF; độ bền của tối ưu ở N2 kéo giãn |
| `check_spa_is_ucj.py` | Kiểm tra trạng thái SPA có phải là một trạng thái uCJ một lớp hay không |
| `run_sqd_study.py` | Mẫu từ SPA-OO, SPA+Jastrow, SPA+uCJ, HF+Jastrow, HF+uCJ, LUCJ/UCJ(CCSD) đưa vào SQD thường |
| `run_obdf_guide_spa.py` | Cùng các nguồn mẫu đưa vào OBDF-Guide SQD (`pycmf.qcsolver.sqd`) trên H_OBDF |
| `test_dressing.py`, `test_fastsim.py` | Tự kiểm tra: Hamiltonian so với CASCI của PySCF, phổ S², gradient so với sai phân hữu hạn, bản nhanh so với bản dày |
| `results/` | Log và JSON của các lần chạy đã hoàn tất (xem bên dưới) |

## Chạy

Cần `pyscf`, `scipy`; hai script SQD cần thêm `ffsim`, `qiskit` và `pycmf` (đã cài hoặc `PYTHONPATH=<repo>/src`).
Chạy trong chính thư mục này (các script import lẫn nhau):

```
python test_dressing.py ; python test_fastsim.py
python run_dressing.py H4_2.0            # khoá: H4_{1.0,2.0,3.0}, H6_{1.0,2.0}, N2_{1.10,1.75,2.40}; 6-31G
python run_ucj_study.py N2_1.75
python run_sqd_study.py H6_2.0           # H6, H8 (minimal active space của chuỗi hydro)
python run_obdf_guide_spa.py H6 2.0 6 10000 95        # SYSTEM R NCAS SHOTS SEEDS [full]
```

Thời gian trên laptop (1 lõi): `run_dressing.py` H4 khoảng 30 s, H6/N2 (6 orbital, 400 định thức) 25–50 phút, phần
lớn là ADAPT; `run_sqd_study.py` H8 (4900 định thức) khoảng 30–40 phút, bộ nhớ đỉnh 160 MB.

## ADAPT từ SPA-OO (phần liên quan tới thử nghiệm ADAPT-VQE)

Trong `run_dressing.py` (mục 5):
- pool: GSD không phân biệt spin, `S(p,q) = E_pq − E_qp` và `D(pq|rs) = E_pq E_rs − h.c.` (loại trùng), 380 toán tử cho 6 orbital;
- "ADAPT from HF": tham chiếu là định thức HF, Hamiltonian trong orbital chính tắc;
- "ADAPT from SPA-OO": tham chiếu là trạng thái SPA, Hamiltonian đã quay sang orbital tối ưu của SPA-OO
  (phép quay orbital được tính là cổ điển);
- mỗi vòng chọn toán tử có |gradient| lớn nhất, tối ưu lại mọi tham số bằng BFGS, dừng ở 80 toán tử hoặc sai số < 1e-5 Ha.

Số toán tử cần để đạt sai số 1.6 mHa / 0.1 mHa so với FCI của không gian hoạt động:

| Hệ (6-31G) | từ HF | từ SPA-OO |
|---|---|---|
| H4 1.0 Å | 6 / 7 | 7 / 12 |
| H4 2.0 Å | 9 / 11 | 8 / 17 |
| H4 3.0 Å | 8 / 12 | 0 / 14 |
| H6 1.0 Å | 20 / 34 | 39 / 65 |
| H6 2.0 Å | 41 / 70 | 44 / không đạt sau 80 toán tử (còn 0.68 mHa) |
| N2 1.10 Å | 14 / 31 | 8 / 26 |
| N2 1.75 Å | 27 / 37 | 16 / 23 |
| N2 2.40 Å | 25 / 38 | 16 / 23 |

Kết quả lẫn lộn: với N2 tham chiếu SPA-OO giảm khoảng 40% số toán tử, với chuỗi hydro thì không lợi hoặc tệ
hơn. Mỗi hệ mới chạy một lần, một pool, không nhiễu.

Giới hạn khi mở rộng: `dressing.py` lưu toán tử trên toàn sector (mảng `E[n, n, ds, ds]` và ma trận pool), nên
ADAPT ở đây chỉ dùng được tới khoảng 6–8 orbital. Để thử hệ lớn hơn cần chuyển ADAPT sang toán tử không lưu ma
trận của `fastsim.py`, hoặc dùng `pycmf.qcsolver.ADAPTVQE` với trạng thái tham chiếu SPA (chưa làm ở đây).

## Kết quả chính khác (sai số so với FCI, mHa; 6 orbital)

| Biến thể | H6 2.0 Å | N2 1.75 Å | N2 2.40 Å |
|---|---|---|---|
| SPA-OO | 15.5 | 51.4 | 81.3 |
| SPA + nhảy cặp / Jastrow trong không gian cặp | 15.4 / 15.5 | 51.1 / 51.4 | 81.3 / 81.3 |
| SPA + kích thích đôi giữa các cặp (SC) | 14.6 | 3.8 | 13.2 |
| SPA 2 lớp / 3 lớp | 1.1 / 0.18 | 26.5 / 7.5 | 59.4 / 13.7 |
| SPA + uCJ (không phân biệt spin) | 0.22 | 11.0 | 10.7 |
| HF + uCJ | 5.2 | 18.8 | 136.8 |

Dressing giữ nguyên cặp không vượt được trần OO-DOCI; uCJ là dressing hiệu quả nhất và tham chiếu SPA tốt hơn HF
rõ nhất ở N2 kéo giãn. Số CNOT trong log là ước lượng sách giáo khoa (kết nối đầy đủ, chưa biên dịch).

## `results/`

`log_*.txt`, `results_*.json` (run_dressing); `ucjlog_*.txt`, `ucj_*.json` (run_ucj_study); `sqdlog_*.txt`,
`sqd_*.json` (run_sqd_study: H6, H8); `obdflog_*.txt`, `obdfguide_*.json` (run_obdf_guide_spa).

Ghi chú về khả năng tái lập:
- `obdflog_H6_2.00_8.txt` là lần chạy ngày 27/12/2026 bằng đúng mã trong thư mục này và `qcsolver/sqd.py` dạng
  vector hoá. Chạy lại với `sqd.py` cũ (dạng vòng lặp) cho cùng kết quả ở mọi dòng trừ `SPA+locJ 2pha_pt1np`
  (0.0024 mHa, D = 3024 thay cho 0.0006 mHa, D = 3025): hai bản dùng dòng số ngẫu nhiên khác nhau.
- Tối ưu biến phân trên tham chiếu HF (`HF+locJ`, `HF+uCJ`) phụ thuộc điểm xuất phát. Ở H6 8 orbital, mã hiện
  tại (3 điểm xuất phát) dừng ở sai số trạng thái 66.5 mHa; một lần chạy trước đó, với phiên bản cũ hơn của hàm
  `optimise`, đạt 9.3 mHa. Các dòng trên tham chiếu SPA tái lập đúng từng chữ số.
- `sqdlog_H8_*` được tạo bởi phiên bản `run_sqd_study.py` trước lần sửa sáng 27/12/2026 và chưa được chạy lại
  với mã hiện tại; thời gian ghi trong hai log này gồm cả khoảng tiến trình bị tạm dừng.
