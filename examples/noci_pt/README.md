# Ví dụ

Gói thư viện nằm ở `pycmf.mol.noci_pt`; chạy các ví dụ từ thư mục gốc của repo với `OMP_NUM_THREADS=1`.
Dữ liệu kiểm tra nhỏ (BH/cc-pVDZ, H₂O/6-31G) nằm ở `tests/noci_pt/data`. Ví dụ 04 cần tập H₂O/cc-pVDZ
(không có trong repo; tạo lại bằng `make_basis.py`). Các script `make_basis.py`, `run_noci_pt.py`
là chương trình chính; `diag_*`, `exact_exp.py`, `evaluate_models.py`, `make_report_tables.py` là phân tích.
`size_consistency.py`, `bootstrap_cc3.py`, `h2o_absolute.py` là các kiểm tra theo peer review (T4, T6) lấy từ báo
cáo đã đóng băng 16/12; chỉ chỉnh import, chưa chạy lại trong repo.
Lý thuyết: `docs/noci_pt/noci_pt_theory.pdf`.

| File | Nội dung | Thời gian |
|---|---|---|
| `01_thouless_overlap.py` | Tính tay S^PQ của một cặp BH bằng khung Thouless; so với engine và FCI (khớp 12 chữ số) | vài giây |
| `02_wick_terms.py` | In các số hạng co Wick của ⟨Φ_I\|T_J\|Φ_J⟩ và ⟨Φ_I\|h T_J\|Φ_J⟩, cùng số số hạng của mọi khối | 1 giây |
| `03_new_molecule.sh [OUT]` | Phân tử mới từ đầu (H₂O/6-31G): tạo định thức O2BMP2, chạy oracle FCI, chạy mọi mô hình, kiểm từng phần tử ma trận | ~15 phút |
| `04_benchmark_vs_cc3.sh [OUT]` | H₂O/cc-pVDZ (69 định thức benchmark) so với CC3, các mô hình bậc một | ~7 phút |
| `05_exercise_fast_hpq.py` | **Bài tập**: viết công thức nhanh cho H^PQ trong khung Thouless; khung kiểm tra so với engine đã có sẵn | — |

Gợi ý cho bài tập 05:
1. Bắt đầu từ công thức S^PQ của ví dụ 01.
2. In ra 30 số hạng hai hạt của khối PQ (ví dụ 02) để thấy cấu trúc.
3. Kiểm tra trường hợp I = J trước (z = 0).
4. Đạt sai số < 1e-10 trên mọi cặp có overlap khác 0.
