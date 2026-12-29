# Ghi chú kỹ thuật: AdaSPA-SQD và sCC-ref làm nguồn mẫu cho SQD (29/12/2026)

Ghi chú cho một phiên làm việc khác (ví dụ trên máy P500) cần chạy tiếp các tính toán trong thư mục này.
Mọi con số lấy từ các tệp trong `results/`; bảng đầy đủ ở `README.md` cùng thư mục.

## 1. Tên gọi

- **SPA-OO**: separable pair approximation có tối ưu orbital (`pycmf.qcsolver.spa.SPAOO`).
- **AdaSPA**: mạch SPA-OO + k toán tử ADAPT (`pycmf.qcsolver.sparse_adapt`); **AdaSPA-SQD**: mạch đó làm
  nguồn mẫu cho SQD thường.
- **sCC-ref**: exp(s(T − T†))|HF⟩ với biên độ RCCSD và s_ct = arctan(Λ)/Λ; mã gốc của phương pháp ở
  `examples/qcsolver/scaled_cc/`, ở đây chỉ có một khối trong `run_adaspa_large.py` để so sánh.
- **"HF"** trong các bảng: định thức vỏ đóng trong orbital gốc của H_OBDF (orbital tự nhiên OBMP2, bán chính
  tắc trong từng khối hoạt động), không phải orbital Hartree–Fock.

## 2. Đã tính gì

| Nội dung | Script | Kết quả |
|---|---|---|
| ADAPT thưa từ SPA-OO so với từ định thức | `run_spa_sparse_adapt.py` | `results/spa_sparse_adapt_*` |
| SQD ở kích thước cố định, Jastrow tối ưu tham số | `run_fixed_m_sqd.py` | `results/fixed_m_sqd_*` |
| Mạch AdaSPA 12 qubit: số cổng, độ phủ, SQD | `run_adaspa_circuits.py` | `results/adaspa_circuits_*` |
| 12 và 16 qubit, giao thức thống nhất, có sCC-ref | `run_adaspa_large.py` | `results/adaspa_large_*` |
| Đối chứng: định thức + ADAPT trong orbital SPA-OO | `run_adaspa_large.py ... spaorb` | `results/adaspa_ctrl_*` |
| Đối chứng: như trên trong orbital tự nhiên | `run_adaspa_large.py ... mp2no` / `fcino` | `results/adaspa_mp2no_*`, `adaspa_fcino_*` |

Hệ đã chạy: N2 (6e,6o) và (6e,8o) ở 1.10 / 1.75 / 2.40 Å; chuỗi H6 và H8 ở 1.0 / 2.0 Å; H_OBDF của
OBMP2/cc-pVDZ. Tiêu chí: số cổng hai qubit nhỏ nhất (Qiskit mức 3, kết nối mọi cặp) để SQD với 10⁴ mẫu đạt
1.6 mHa.

## 3. Kết quả chính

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

## 4. Chưa tính

1. **Jastrow tối ưu tham số ở cùng số cổng, và ở 16 qubit.** Ở 12 qubit, Jastrow cục bộ tối ưu (62–75 tham
   số, `run_fixed_m_sqd.py`) đã ngang hoặc hơn AdaSPA ở vài hệ: với 10⁴ mẫu, HF+locJ / SPA+locJ / AdaSPA
   k = 4 cho 1.8 / 7.1 / 0.06 mHa (N2 1.10), 6.2 / 0.0 / 0.0 (N2 1.75), 8.1 / 0.0 / 0.0 (N2 2.40),
   1.9 / 1.0 / 6.5 (H6 1.0), 0.0 / 0.4 / 1.2 (H6 2.0).
2. **Hệ lớn hơn 16 qubit.** Xem mục 5 về bộ nhớ.
3. Nhiễu; cách định xứ khác cho chuỗi hydro; cách biên dịch khác (số cổng phụ thuộc trình biên dịch).

## 5. Chạy trên máy lớn

```
export PYTHONPATH=<repo>/src                              # cần numba, openfermion, ffsim, qiskit
python test_adaspa.py                                     # tự kiểm tra, khoảng 1.5 phút
python run_adaspa_large.py N2 1.75 8 32 32                # SYSTEM R NCAS K_HF K_SPA [spaorb|mp2no|fcino] [noscc] [nogates]
python run_adaspa_large.py N2 1.75 8 32 32 spaorb
python run_adaspa_large.py N2 1.75 8 32 32 mp2no
```

`test_adaspa.py` chạy lại N2 1.75 Å 12 qubit (lần chạy chính và đối chứng `spaorb`) và so từng dòng với
`results/`; bộ sinh số ngẫu nhiên được gieo theo tên từng dòng nên số liệu SQD phải trùng tới sai số làm tròn.

Giới hạn của script hiện tại khi tăng kích thước:
- Hamiltonian được lưu **dày** trong sector (K, K): bộ nhớ 8·dim² byte. N2 (6e,8o): dim 3136, 79 MB.
  H8: dim 4900, 192 MB. N2 (6e,10o): dim 14400, 1.7 GB. H10 hoặc (10e,10o): dim 63504, 32 GB — cần đổi sang
  Hamiltonian thưa hoặc `direct_spin1.contract_2e` trước khi chạy.
- Trạng thái của mạch là véc-tơ 2^(2·NCAS) phức: 16 MB ở 20 qubit, 256 MB ở 24 qubit; thời gian mô phỏng mạch
  đã phân rã tăng theo số phép quay Pauli × 2^(2·NCAS).
- Biên dịch Qiskit mức 3 trên bản đồ thang là phần chậm nhất ở k lớn; `nogates` bỏ hẳn bước đếm cổng.
- SPA-OO dùng 12 điểm xuất phát (1 đơn vị + 11 ngẫu nhiên) và giữ nghiệm thấp nhất; ở H8 mất vài phút.
- Tài nguyên đã đo trên laptop: N2 16 qubit khoảng 570 s CPU và 0.85 GB; H8 2.0 Å khoảng 2000 s CPU và 1.5 GB.

## 6. Bẫy đã gặp

- **Góc cặp:** ADAPT tối ưu lại mọi góc, kể cả góc của các cặp SPA. Mạch AdaSPA phải dùng `2 * ad.theta[:K]`,
  không dùng góc SPA-OO ban đầu. Bản đầu của `run_adaspa_circuits.py` mắc lỗi này (đã sửa, commit `5c8f620`).
- **Trạng thái của mạch:** `Statevector(circuit)` với `PauliEvolutionGate` tính hàm mũ ma trận chính xác (và
  treo ở 2^16). Phải dùng `Statevector(circuit.decompose(reps=3))`: đó mới là tích các phép quay Pauli, trùng
  với mạch đã biên dịch. Chênh lệch năng lượng mạch – mô phỏng thưa là −1.5 đến +0.3 mHa.
- **Chỉ số biên độ:** `active_mp2_t2` trả về `t[i,a,j,b]`, không phải `t[i,j,a,b]`.
- **Nhãn cặp đảo:** nếu sin²(θ/2) > 0.5 thì đổi nhãn hai orbital của cặp và θ → π − θ trước khi dựng mạch.
- **Dấu định thức:** qubit 2p = alpha p, 2p+1 = beta p; dấu so với quy ước PySCF được kiểm tra lúc khởi động
  script (assert), đừng bỏ.
- **Orbital suy biến ở N2:** cặp π và π* suy biến nên orbital gốc, orbital tự nhiên MP2 và orbital tự nhiên
  chính xác chỉ xác định tới một phép quay trong cặp. Tuỳ chọn `fcino` không tái lập từng chữ số giữa hai lần
  chạy (lệch tới ~1 mHa ở k = 8); trên máy khác, các số N2 khác cũng có thể lệch, kể cả trong `test_adaspa.py`.
  Chuỗi hydro không bị.
- Ngưỡng 1.6 mHa với 10 lần lặp có nhiễu thống kê ở các điểm sát ngưỡng (ví dụ N2 1.10 Å 16 qubit: 1.59 mHa).
