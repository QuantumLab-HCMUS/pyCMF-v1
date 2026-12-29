# Ghi chú bàn giao: AdaSPA-SQD (29/12/2026)

Ghi chú này dành cho một phiên làm việc khác (ví dụ trên máy P500) cần hiểu phiên trên laptop đang bàn gì và
đã làm tới đâu. Mọi con số dưới đây lấy từ các tệp trong `results/`; chi tiết ở `README.md` cùng thư mục.

## 1. Bối cảnh: ba bản thảo dự kiến

Công việc về các solver lượng tử trên Hamiltonian OBDF được tách thành ba bản thảo (quyết định ngày 28/12/2026):

1. **OBDF-guided SQD** — mã `pycmf.qcsolver.sqd`.
2. **Sparse ADAPT-VQE chọn toán tử bằng OBDF** — mã `pycmf.qcsolver.sparse_adapt`
   (ví dụ `examples/qcsolver/sparse_adapt/`). Trạng thái xuất phát là định thức vỏ đóng.
3. **AdaSPA-SQD** — thư mục này. Chuỗi: mạch SPA-OO → thêm k toán tử ADAPT (dùng bộ máy của bản thảo 2) →
   lấy mẫu → SQD thường (không phải OBDF-guided SQD).

Tên gọi: **SPA-OO** = separable pair approximation có tối ưu orbital (`pycmf.qcsolver.spa.SPAOO`);
**AdaSPA** = mạch SPA-OO + k toán tử ADAPT; **AdaSPA-SQD** = cả chuỗi.

Ngày 29/12/2026 đã bàn việc gộp bản thảo 2 và 3. Kết luận hiện tại (chưa chốt hẳn): **giữ tách riêng**. Lý do:
bản thảo 3 đã có dữ liệu và bản nháp, còn nửa sparse ADAPT chưa có bản nháp. Đừng tự tái cấu trúc theo hướng
nào khi chưa có ý kiến của người phụ trách.

Bản nháp bản thảo 3 (tiếng Anh, 9 trang) và bản tóm tắt tiếng Việt nằm trên laptop, cố ý không đưa vào repo
công khai này.

Bản thảo 3 so AdaSPA với một nguồn mẫu thứ hai, **sCC-ref** (tham chiếu coupled-cluster có thang,
exp(s(T − T†))|HF⟩ với s_ct = arctan(Λ)/Λ). Đây là phương pháp của một bản thảo khác đang soạn trong nhóm (do
một phiên khác phụ trách); bản thảo đó dùng SPA-OO làm trạng thái tham chiếu để so sánh và trích bản thảo 3.
Ngày 29/12/2026 người phụ trách đồng ý đưa mã và số liệu sCC-ref vào repo: nó nằm trong `run_adaspa_large.py`
(tuỳ chọn `noscc` để bỏ) và trong các dòng `sCC ...` của `results/adaspa_large_*`.

## 2. Đã có gì

| Nội dung | Script | Kết quả |
|---|---|---|
| ADAPT thưa từ SPA-OO so với từ định thức | `run_spa_sparse_adapt.py` | `results/spa_sparse_adapt_*` |
| SQD ở kích thước cố định, Jastrow tối ưu tham số | `run_fixed_m_sqd.py` | `results/fixed_m_sqd_*` |
| Mạch AdaSPA 12 qubit: số cổng, độ phủ, SQD | `run_adaspa_circuits.py` | `results/adaspa_circuits_*` |
| 12 và 16 qubit, giao thức thống nhất, có sCC-ref | `run_adaspa_large.py` | `results/adaspa_large_*` |
| Đối chứng: định thức + ADAPT trong orbital SPA-OO | `run_adaspa_ctrl.py` | `results/adaspa_ctrl_*` |
| Đối chứng: như trên trong orbital tự nhiên | `run_adaspa_no.py` | `results/adaspa_mp2no_*`, `adaspa_fcino_*` |

Hệ đã chạy: N2 (6e,6o) và (6e,8o) ở 1.10 / 1.75 / 2.40 Å; chuỗi H6 và H8 ở 1.0 / 2.0 Å; H_OBDF của
OBMP2/cc-pVDZ. Tiêu chí: số cổng hai qubit nhỏ nhất (Qiskit mức 3, kết nối mọi cặp) để SQD với 10⁴ mẫu đạt
1.6 mHa.

## 3. Kết luận đang dùng

- **N2 16 qubit:** AdaSPA cần 383–803 cổng; ADAPT từ định thức trong orbital gốc cần 1139–1776. SQD chỉ dùng
  16–20 trên 56 chuỗi.
- **Phần lớn lợi thế là do cơ sở orbital, không phải do trạng thái xuất phát.** ADAPT từ định thức nhưng trong
  orbital SPA-OO đã xuống 478–648 cổng. Ở N2, orbital tự nhiên (MP2 hoặc của nghiệm chính xác) cho hàm sóng
  gọn ngang orbital SPA-OO. Mạch cặp SPA giảm thêm khoảng 1.5 lần ở hai hình học kéo giãn.
- **H8 2.0 Å:** chỉ orbital SPA-OO làm hàm sóng gọn (43 trên 70 chuỗi, so với 69). Nhưng số cổng của AdaSPA
  (1512) lớn hơn ADAPT từ định thức (834), vốn đạt ngưỡng bằng cách lấy mẫu toàn bộ không gian.
- **Chuỗi hydro cách đều ở 1.0 Å là trường hợp xấu của AdaSPA** (H6: 2015 so với 566 cổng; H8: không nguồn nào
  đạt ngưỡng với 10⁴ mẫu, và với 10⁵ mẫu AdaSPA dừng ở 5.8 mHa).
- **sCC-ref:** ở 16 qubit cần 1202–1570 cổng cho N2 (AdaSPA: 383–803) và 942 cổng cho H8 2.0 Å (AdaSPA: 1512,
  nhưng sCC-ref đạt ngưỡng bằng cách lấy mẫu toàn bộ không gian). Ở 12 qubit nó rẻ hơn AdaSPA ở N2 2.40 Å và
  H6 1.0 Å.
- **LUCJ(CCSD) không tối ưu tham số** rẻ (92–192 cổng) nhưng sai 40–217 mHa ở cả mười hệ.

Thông điệp dự kiến của bản thảo 3 vì thế hẹp: SQD trong cơ sở orbital cặp SPA-OO, mạch SPA là cách rẻ để dựng
các bước đầu; phạm vi là tương quan mạnh kiểu cặp liên kết; chuỗi hydro cách đều trình bày là giới hạn.

## 4. Còn thiếu (theo thứ tự ưu tiên đang bàn)

1. **So sánh với Jastrow tối ưu tham số ở cùng số cổng, và ở 16 qubit.** Ở 12 qubit, Jastrow cục bộ tối ưu
   (62–75 tham số, `run_fixed_m_sqd.py`) đã ngang hoặc hơn AdaSPA ở vài hệ: với 10⁴ mẫu, HF+locJ / SPA+locJ /
   AdaSPA k = 4 cho 1.8 / 7.1 / 0.06 mHa (N2 1.10), 6.2 / 0.0 / 0.0 (N2 1.75), 8.1 / 0.0 / 0.0 (N2 2.40),
   1.9 / 1.0 / 6.5 (H6 1.0), 0.0 / 0.4 / 1.2 (H6 2.0). Chưa chạy ở 16 qubit; chưa được người phụ trách duyệt chạy.
2. **Hệ lớn hơn 16 qubit** (việc hợp với máy lớn). Xem mục 5 về bộ nhớ.
3. Nhiễu; cách định xứ khác cho chuỗi hydro; cách biên dịch khác (số cổng phụ thuộc trình biên dịch).

## 5. Chạy tiếp trên máy lớn

```
PYTHONPATH=<repo>/src python run_adaspa_large.py N2 1.75 8 32 32      # cần numba, openfermion, ffsim, qiskit
python run_adaspa_ctrl.py N2 1.75 8 32 32
python run_adaspa_no.py N2 1.75 8 32 32 mp2no
```

Kiểm tra cài đặt: `python run_adaspa_large.py N2 1.75 6 16 16` chạy khoảng 20 s và phải tái lập
`results/adaspa_large_N2_1.75_6.json` tới 1e-11 mHa (bộ sinh số ngẫu nhiên được gieo theo tên từng dòng).

Giới hạn của script hiện tại khi tăng kích thước:
- Hamiltonian được lưu **dày** trong sector (K, K): bộ nhớ 8·dim² byte. N2 (6e,8o): dim 3136, 79 MB.
  H8: dim 4900, 192 MB. N2 (6e,10o): dim 14400, 1.7 GB. H10 hoặc (10e,10o): dim 63504, 32 GB — cần đổi sang
  Hamiltonian thưa hoặc `direct_spin1.contract_2e` trước khi chạy.
- Trạng thái của mạch là véc-tơ 2^(2·NCAS) phức: 16 MB ở 20 qubit, 256 MB ở 24 qubit; thời gian mô phỏng mạch
  đã phân rã tăng theo số phép quay Pauli × 2^(2·NCAS).
- Biên dịch Qiskit mức 3 trên bản đồ thang là phần chậm nhất ở k lớn; `nogates` bỏ hẳn bước đếm cổng.
- SPA-OO dùng 12 điểm xuất phát (1 đơn vị + 11 ngẫu nhiên) và giữ nghiệm thấp nhất; ở H8 mất vài phút.

## 6. Bẫy đã gặp (đừng lặp lại)

- **Góc cặp:** ADAPT tối ưu lại mọi góc, kể cả góc của các cặp SPA. Mạch AdaSPA phải dùng `2 * ad.theta[:K]`,
  không dùng góc SPA-OO ban đầu. Bản đầu của `run_adaspa_circuits.py` mắc lỗi này (đã sửa, commit `5c8f620`).
- **Trạng thái của mạch:** `Statevector(circuit)` với `PauliEvolutionGate` tính hàm mũ ma trận chính xác (và
  treo ở 2^16). Phải dùng `Statevector(circuit.decompose(reps=3))`: đó mới là tích các phép quay Pauli, trùng
  với mạch đã biên dịch. Chênh lệch năng lượng mạch – mô phỏng thưa là −1.5 đến +0.3 mHa.
- **Chỉ số biên độ:** `active_mp2_t2` trả về `t[i,a,j,b]`, không phải `t[i,j,a,b]`.
- **Nhãn "HF":** là định thức vỏ đóng trong orbital gốc của H_OBDF (orbital tự nhiên OBMP2, bán chính tắc trong
  từng khối hoạt động), không phải orbital Hartree–Fock.
- **Nhãn cặp đảo:** nếu sin²(θ/2) > 0.5 thì đổi nhãn hai orbital của cặp và θ → π − θ trước khi dựng mạch.
- **Dấu định thức:** qubit 2p = alpha p, 2p+1 = beta p; dấu so với quy ước PySCF được kiểm tra lúc khởi động
  script (assert), đừng bỏ.
- Ngưỡng 1.6 mHa với 10 lần lặp có nhiễu thống kê ở các điểm sát ngưỡng (ví dụ N2 1.10 Å 16 qubit: 1.59 mHa).

## 7. Quy ước làm việc với repo

- Luôn `git fetch` và fast-forward trước khi push; không force-push; chạy `ruff format` và `ruff check` trước
  khi commit.
- Repo này công khai: không đưa vào đây bản thảo, tài liệu nội bộ của nhóm, hay phương pháp chưa công bố.
- Trước mỗi lần chạy nặng, ước lượng bộ nhớ, số luồng và thời gian, và báo người phụ trách nếu dự kiến quá
  khoảng một giờ.
