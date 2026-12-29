# Ghi chú bàn giao: bài sCC-ref cho Quantum Science and Technology (29/12/2026)

Ghi chú này dành cho phiên làm việc trên máy P500 sẽ làm tiếp bài báo về **sCC-ref** (scaled coupled-cluster
reference). Phiên viết ghi chú là phiên "boss" trên laptop. Mọi con số dưới đây đều lấy từ các tệp JSON trong
`code/`. Bảng của bài được sinh lại bằng `tools/make_tables.py`, và đã kiểm tra là trùng từng ký tự với bản thảo.

## 1. Bài báo là gì

- **Tên làm việc:** bài A, "scaled CC reference". Tác giả duy nhất: Lan Nguyen Tran. Tạp chí dự kiến: Quantum
  Science and Technology (IOP). Người dùng tự đọc, tự quyết và tự nộp; phiên làm việc không bao giờ nộp bài.
- **Nội dung:** UCC dùng thẳng biên độ RCCSD, e^{T−T†}|HF⟩, bị "xoay quá đà". Ở thang và mạng hydro 10–12
  nguyên tử, độ chồng lấp với trạng thái cơ bản sập xuống 0,00–0,05, thấp hơn HF. Một hệ số co toàn cục s sửa
  được điều này:
  - quy tắc tiếp tuyến tập thể s = arctan Λ / Λ, với Λ = ‖T|HF⟩‖;
  - BCH4/BCH6 cho Λ lớn.
  Trạng thái co giữ γ² = 0,81–1,00 cho cụm hydro tới 24 qubit và cho không gian hoạt động 12 orbital
  (cc-pVDZ) của N₂, C₂, H₂O.
- **Bản thảo KHÔNG có trong repo**, vì repo công khai và người dùng chọn không đưa lên. Bản v1.5 (23 trang,
  Tectonic, lớp iopart giả lập bằng `iopshim.sty`) nằm trên laptop tại
  `~/Docs/huong_A_feedback_krylov/manuscript_scaledCC/qst/main_qst_v1.5_2026-12-29.{tex,pdf}`, cùng `refs.bib`,
  `tables/`, `figs/` và `cover_letter.tex`. Muốn sửa bài thì cần người dùng chép thư mục đó sang P500.
- **Bài liên quan (bài 3, AdaSPA-SQD):** do phiên QM viết, mã nằm ở `../spa_dressing/` (xem `NOTE_P500.md` ở
  đó). Bài A trích bài 3 là "in preparation" (khóa `tran_adaspa`, tên bài còn trống). AdaSPA đã bị bỏ khỏi bài A
  theo quyết định của người dùng; bài A chỉ giữ SPA-OO làm trạng thái so sánh.

## 2. Cấu trúc bài v1.5 và nguồn số liệu

| Phần trong bài | Nội dung | Script → kết quả |
|---|---|---|
| 2.1–2.4, fig:rotation | vai trò của trạng thái tham chiếu; định nghĩa s; quy tắc tiếp tuyến | `exp44_colltan.py` → `results_exp44_h_*.json` |
| 4.1 tab:scaling, fig:size | độ chồng lấp theo kích thước H4–H12 (chuỗi 1,0/1,5 Å, thang, mạng) | `exp38_p2.py` → `results_exp38_*.json` |
| 4.2 tab:rules, fig:rule | các quy tắc s (s*, BCH4, BCH6, tiếp tuyến) | `exp39b_bch.py`, `exp41_tangent.py` |
| 4.3 tab:lucj | LUCJ/UCJ từ CCSD, có và không co | `exp40_lucj.py`, `exp43_prune.py` (UCJ) |
| 4.4 tab:cost, fig:cost, **tab:local** | số CNOT biên dịch (Qiskit 2.6.3, mức 2), so với MPS, LUCJ, định thức trội | `exp45_qiskit.py`, `exp45b_mps.py`, `exp45c_recount.py`, **`exp52_local.py`, `exp54_rustiq.py`** |
| 4.5 tab:spa | SPA-OO làm trạng thái so sánh (pyCMF `SPAOO`) | `exp48_spa.py` (chế độ spa), `exp50_spa_circuit.py` |
| 4.6 tab:mol | phân tử, không gian hoạt động 12 orbital cc-pVDZ | `exp42_molecules.py` |
| 4.7 tab:e2e, fig:e2e, **tab:qpe** | Krylov (QKSD) đầu-cuối có nhiễu và QPE kiểu QCELS ở 20–24 qubit | `exp46_e2e.py`, `exp48_spa.py` (chế độ run), **`exp53_e2e_local.py`** |
| 4.8 (hệ nhỏ) | QKSD đầu-cuối, so với ADAPT-VQE tính cả vòng tối ưu | các thí nghiệm cũ exp20–exp37 trong `code/` |
| Phụ lục A | tab:theory (sinh bằng `make_tables.py`), tab:s, tab:s1, tab:adapt (viết tay trong bài, từ các thí nghiệm cũ) | `exp33_theory.py`, exp20–exp37 |

## 3. Kết quả chính (để kiểm tra khi đọc bài)

- **Chi phí mạch** (một bước Trotter, 10% số nhân tử lớn nhất theo |c|, s = BCH4 của bộ sinh đã cắt):
  - thang H10–H12 và mạng: 2,6–5,6 × 10³ CNOT với kết nối toàn phần, ít hơn MPS D=32 từ 5,7 đến 8,9 lần
    mà độ chồng lấp lại cao hơn;
  - trên chuỗi qubit thẳng: 1,4–3,6 × 10⁴ CNOT, ít hơn MPS D=32 (5,0–6,9 × 10⁴) từ 1,9 đến 3,5 lần.
- **Mới ngày 29/12, chuỗi hydro trong orbital định xứ Pipek–Mezey** (`exp52`–`exp54`):
  - H12: 0,888 @ 3,9 × 10³ CNOT, so với 0,732 @ 3,3 × 10³ trong orbital chính tắc và 0,841 @ 3,2 × 10⁴ của
    MPS D=32;
  - H10: 0,914 @ 1,6 × 10³.
  - Chọn hệ orbital theo năng lượng nhỏ nhất của mô hình BCH4 cho bộ sinh đã cắt. Quy tắc này đúng ở cả 9 hệ
    thử: định xứ tốt hơn cho chuỗi, chính tắc tốt hơn cho thang, mạng và N₂.
- **Mới ngày 29/12, tổng hợp mạch rustiq trên chuỗi qubit thẳng:** số CNOT giảm 1,9–2,8 lần. Với kết nối toàn
  phần, cách tổng hợp mặc định của Qiskit vẫn tốt hơn. Bài báo cáo số nhỏ hơn trong hai cách.
- **QKSD có nhiễu** (mô hình nhiễu lấy mẫu Toeplitz, 100 seed, ≤10% thất bại, 1,6 mHa):
  - sCC-ref 10% cần 2,3 × 10⁸–1,2 × 10⁹ phép đo;
  - HF cần nhiều hơn 4–25 lần ở các hệ hydro, và 1,4 × 10⁴ / 6,1 × 10⁴ lần ở N₂ 2,0 / 2,4 Å;
  - UCC với s=1 cần tới 10⁶ lần nhiều hơn, hoặc không đạt;
  - chuỗi trong orbital định xứ: 2,7 × 10⁸ (H10) và 4,5 × 10⁸ (H12) phép đo.
- **QPE (QCELS, N = 200 tín hiệu, nhiễu 0,05):**
  - sCC-ref chính xác cần T = 5–40 E_h⁻¹, ngắn hơn HF 4–21 lần; HF thất bại ở N₂ 2,4 Å;
  - chuỗi trong orbital định xứ: T = 40–58.
- **SPA-OO:**
  - 190–280 CNOT; nếu viết Hamiltonian trong orbital SPA-OO thì chỉ cần 15–18 CNOT;
  - γ² = 0,36–0,40 ở thang và mạng, chỉ quanh mức HF;
  - cạnh tranh được ở chuỗi và N₂.
- **Đoạn "Which reference when"** trong phần Thảo luận (quy tắc a–e) đã thống nhất với phiên QM.

## 4. Việc còn lại

Phần của người dùng:
1. Điền các chỗ đánh dấu đỏ (`\fillin`): đơn vị công tác, nơi lưu dữ liệu và mã, lời cảm ơn, khai báo dùng AI,
   tên bài 3.
2. Quyết định có trích bài rustiq (arXiv:2404.03280, preprint 2024, chưa đăng) và bài Qiskit
   (arXiv:2405.08810, cũng là preprint 2024) như ngoại lệ của quy tắc trích dẫn hay không. Hiện bài chỉ trích
   phần mềm rustiq bằng chú thích chứa đường dẫn GitHub.
3. Kiểm tra giới hạn số từ của tóm tắt trên trang hướng dẫn tác giả QST. Tóm tắt hiện có 258 từ; trang IOP
   chặn truy cập tự động.

Phần của phiên làm việc, khi người dùng yêu cầu:
4. Rà soát cuối: đối chiếu mọi con số trong bài với JSON, kiểm tra tham chiếu chéo, chú thích hình và bảng
   (nhiều đoạn được sửa ngày 29/12), các hộp tràn lề và trích dẫn.
5. Cập nhật `cover_letter.tex`: thêm QPE ở 24 qubit, orbital định xứ và kết quả trên chuỗi qubit thẳng.
6. Sau mỗi lần sửa: chạy `tools/make_tables.py`, chép `tables/` và `figs/` vào thư mục bản thảo, biên dịch bằng
   `tectonic -X compile main.tex`, lưu bản sao `main_qst_vX.Y_<ngày>.{tex,pdf}`.

Những điểm yếu còn lại, đã ghi trong phần Limitations:
- không có hệ vượt 24 qubit (FCI làm mốc không chạy được);
- chỉ có mô hình nhiễu lấy mẫu, không có nhiễu cổng;
- trần do CCSD đặt ra;
- quy tắc chọn orbital mới thử trên 9 hệ.

## 5. Quy tắc làm việc người dùng đã đặt

- Trả lời bằng tiếng Việt, gọi người dùng là "TS. Lân" và xưng "em".
- **Trích dẫn:** chỉ trích bản đã xuất bản và phải tìm đúng bản xuất bản. Preprint chỉ được trích nếu chưa
  xuất bản và ra năm 2026. Kiểm tra từng tài liệu; nên trích nhiều.
- **Mọi con số trong bài phải truy được về log hoặc JSON gốc,** không lấy từ báo cáo tóm tắt.
- **Tính toán:** ước lượng RAM, luồng và thời gian trước khi chạy; báo người dùng nếu một việc mất hơn 1 giờ.
  Trên laptop giới hạn là 8 luồng, 8 GB RAM, mỗi job ≤ 2 GB. Hãy kiểm tra cấu hình P500. Chạy với
  `nice` và `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`.
- Thiếu RAM thì tạm dừng, không cần vội.
- Không sửa tệp của phiên QM (`../spa_dressing/`).
- Email của người dùng chỉ được xuất hiện trong bản thảo cục bộ, không đưa vào repo.

## 6. Bẫy kỹ thuật đã gặp

- **Hai môi trường Python cho kết quả khác nhau:**
  - Python hệ thống (pyscf, qiskit 2.6.3, ffsim) sinh mọi kết quả CCSD trong bài.
  - venv của pyCMF (cần cho `pycmf.qcsolver.spa`) có pyscf/ffsim khác, nên pha MO và biên độ khác. Ở thang
    H12 và mạng 3×4, RCCSD không hội tụ, nên trạng thái sCC-ref ở đó phụ thuộc vào môi trường: trong venv
    γ² = 0,18 thay vì 0,84.
  - LUCJ cho N₂ cũng lệch 0,02–0,03.
  - Quy tắc: mọi trạng thái dựa trên CCSD chạy bằng Python hệ thống; SPA-OO chạy bằng venv. `make_tables.py`
    có assert dừng lại nếu γ² trong exp48/53 khác exp46 quá 1e-4. `exp48_spa.py` có biến `REFS` để chạy một
    phần các trạng thái.
- **Vectơ CI của SPA-OO** dựng trong cơ sở đã xoay rồi đưa về cơ sở chính tắc bằng
  `pyscf.fci.addons.transform_ci(V, nel, u.T)`. Phải kiểm tra năng lượng sau khi chuyển.
- **Tiến trình tách rời** (`nohup … &`) trên macOS chạy chậm dần 5–25 lần. Nên chạy gắn với shell và dùng `wait`.
- **Mạch rustiq** chuẩn bị trạng thái sai khác một phép đánh số lại qubit ở cuối (`t.layout`). Muốn so
  statevector thì phải hoàn tác phép đánh số đó; xem phần kiểm tra trong `exp54_rustiq.py` và trong bài.
- Các script cũ exp27/exp28/exp31* còn đường dẫn tuyệt đối tới `/Users/lantran/pyCMF-v1/...`. Các script khác
  đã dùng đường dẫn tương đối tới thư mục của chính chúng.

## 7. Cách chạy

```bash
cd examples/qcsolver/scaled_cc/code
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
nice python3 exp52_local.py test                    # H6: kiểm tra orbital định xứ và độ trung thực của mạch
nice python3 exp52_local.py run chain10_1.5         # cắt nhân tử trong orbital Pipek–Mezey
nice python3 exp54_rustiq.py chain10_1.5            # số CNOT khi tổng hợp bằng rustiq
nice python3 exp53_e2e_local.py chain10_1.5         # Krylov và QCELS cho trạng thái định xứ
cd ../tools && mkdir -p tables figs && python3 make_tables.py   # sinh lại mọi bảng và hình của bài
```

Thời gian tham khảo trên laptop: H10 (20 qubit) vài phút; H12 (24 qubit) 10–60 phút mỗi tham chiếu cho
Krylov/QCELS; mỗi job dùng dưới 1 GB RAM.
