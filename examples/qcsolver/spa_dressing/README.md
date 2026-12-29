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
| `run_spa_sparse_adapt.py` | **SPA-OO làm trạng thái xuất phát cho ADAPT hàm sóng thưa** (`pycmf.qcsolver.sparse_adapt`: sàng lọc toán tử, không gian định thức), so với xuất phát từ HF |
| `run_fixed_m_sqd.py` | **SQD ở kích thước không gian con cố định**: nguồn mẫu × bộ orbital (HF, SPA-OO), tham chiếu cổ điển, và chuỗi **SPA-OO → ADAPT → SQD** (tuỳ chọn `adapt`) |
| `run_adaspa_circuits.py` | **Mạch AdaSPA** (SPA-OO + k toán tử ADAPT) và mạch đối chứng HF + ADAPT: số cổng hai qubit sau biên dịch, độ phủ với trạng thái cơ bản, SQD lấy mẫu từ chính mạch đó; LUCJ(CCSD) để so sánh |
| `run_adaspa_large.py` | **AdaSPA và sCC-ref ở 12 và 16 qubit**: như `run_adaspa_circuits.py` (thêm nguồn mẫu sCC-ref) nhưng Hamiltonian chỉ giữ trong sector (K, K) định thức, nên chạy được 16 qubit với 1–1.5 GB; SQD 10 lần lặp, 10²–10⁵ mẫu. Tuỳ chọn **đối chứng orbital**: định thức vỏ đóng + ADAPT trong orbital SPA-OO (`spaorb`), orbital tự nhiên MP2 (`mp2no`), orbital tự nhiên của nghiệm chính xác (`fcino`) |
| `test_adaspa.py` | Tự kiểm tra `run_adaspa_large.py`: chạy lại N2 1.75 Å 12 qubit (chính và `spaorb`) và so từng dòng với `results/`; chạy thử `mp2no`, `fcino` trên H4 |
| `plot_adaspa_gates.py`, `check_spa_orbitals.py` | Hình sai số SQD theo số cổng (đọc `results/adaspa_large_*`, `adaspa_ctrl_*`); phép quay orbital của SPA-OO ở N2 |
| `NOTE_P500.md` | Ghi chú kỹ thuật (29/12/2026): đã tính gì, chưa tính gì, cách chạy trên máy lớn, giới hạn bộ nhớ, các bẫy đã gặp |
| `check_fci_support.py` | Số định thức của nghiệm chính xác trong orbital HF và orbital SPA-OO (giải thích cột `ndet`) |
| `test_dressing.py`, `test_fastsim.py` | Tự kiểm tra: Hamiltonian so với CASCI của PySCF, phổ S², gradient so với sai phân hữu hạn, bản nhanh so với bản dày |
| `results/` | Log và JSON của các lần chạy đã hoàn tất (xem bên dưới) |

## Chạy

Cần `pyscf`, `scipy`; hai script SQD cần thêm `ffsim`, `qiskit` và `pycmf` (đã cài hoặc `PYTHONPATH=<repo>/src`).
Chạy trong chính thư mục này (các script import lẫn nhau):

```
python test_dressing.py ; python test_fastsim.py ; python test_adaspa.py
python run_dressing.py H4_2.0            # khoá: H4_{1.0,2.0,3.0}, H6_{1.0,2.0}, N2_{1.10,1.75,2.40}; 6-31G
python run_ucj_study.py N2_1.75
python run_sqd_study.py H6_2.0           # H6, H8 (minimal active space của chuỗi hydro)
python run_obdf_guide_spa.py H6 2.0 6 10000 95        # SYSTEM R NCAS SHOTS SEEDS [full]
python run_spa_sparse_adapt.py N2 1.75 6              # SYSTEM R NCAS [MAX_OPS]; H4, H6, N2; cần numba
python check_fci_support.py N2 1.75 6
python run_fixed_m_sqd.py N2 1.75 6 adapt guide       # SYSTEM R NCAS [adapt] [guide]; 'adapt' cần numba
python run_adaspa_circuits.py N2 1.75 6 8 8           # SYSTEM R NCAS K_HF K_SPA; cần numba, openfermion
python run_adaspa_large.py N2 1.75 8 32 32             # SYSTEM R NCAS K_HF K_SPA [spaorb|mp2no|fcino] [noscc] [nogates]
python run_adaspa_large.py N2 1.75 8 32 32 spaorb      # đối chứng trong orbital SPA-OO
python run_adaspa_large.py N2 1.75 8 32 32 mp2no       # đối chứng trong orbital tự nhiên MP2 (fcino: của nghiệm chính xác)
python plot_adaspa_gates.py results gates.pdf
```

Thời gian trên laptop (1 lõi): `run_dressing.py` H4 khoảng 30 s, H6/N2 (6 orbital, 400 định thức) 25–50 phút, phần
lớn là ADAPT; `run_sqd_study.py` H8 (4900 định thức) khoảng 30–40 phút, bộ nhớ đỉnh 160 MB;
`run_spa_sparse_adapt.py` H4 15 s, N2 (6 orbital) 2–10 phút, H6 1.0 Å 1.5–2 giờ, H6 2.0 Å khoảng 4 giờ (máy đang chạy việc khác).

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
trận của `fastsim.py`, hoặc dùng ADAPT hàm sóng thưa của `pycmf` như ở mục kế tiếp.

## SPA-OO + ADAPT hàm sóng thưa (`pycmf.qcsolver.sparse_adapt`)

`run_spa_sparse_adapt.py` ghép SPA vào `SparseADAPT` / `SpaceADAPT` mà không sửa mã trong `src/`. Hai lớp này
luôn xuất phát từ định thức đóng vỏ của bộ orbital được đưa vào, nên:
- Hamiltonian H_OBDF được quay sang orbital của SPA-OO (`m.h1, m.h2, m.e_core`);
- K toán tử sinh cặp `P†_a P_i − h.c.` được thêm vào pool và nạp sẵn vào `a.ops` với góc `θ_k / 2`. Trạng thái
  trước bước ADAPT đầu tiên khi đó đúng bằng trạng thái SPA-OO (script kiểm tra năng lượng tới 1e-8 Ha); ADAPT
  tối ưu lại K góc này cùng các tham số của nó;
- với `SpaceADAPT`, các định thức của trạng thái SPA được thêm vào không gian V ban đầu.

Ba tham chiếu: `HF` (orbital tự nhiên của OBMP2, cách xuất phát thông thường), `HF/SPAorb` (định thức đóng vỏ
trong orbital SPA-OO, để tách riêng tác dụng của orbital), `SPA-OO` (orbital SPA-OO + trạng thái SPA nạp sẵn).
Ba chế độ: `full` (đo mọi gradient của pool ở mỗi bước), `screen` (sàng lọc toán tử bằng T2, giữ 30% pool),
`space` (`SpaceADAPT`, quy tắc t2 + proj, eta = 1e-3, cùng sàng lọc). Pool: GSD singlet của `pycmf.qcsolver.adapt`
(330 toán tử cho 6 orbital). T2 là biên độ bậc một của Hamiltonian hoạt động trong chính bộ orbital của lần chạy.

Số toán tử ADAPT / số lần tính gradient của pool để đạt 1.6 mHa và 0.1 mHa so với FCI của H_OBDF (cc-pVDZ;
số toán tử của `SPA-OO` không gồm K toán tử cặp nạp sẵn):

| Hệ (sai số HF / SPA-OO, mHa) | ngưỡng | HF, full | HF, screen | HF/SPAorb, screen | SPA-OO, screen |
|---|---|---|---|---|---|
| H4 2.0 Å (172.9 / 6.3) | 1.6 | 7 / 462 | 7 / 278 | 10 / 246 | 10 / 248 |
| | 0.1 | 11 / 726 | 11 / 450 | 13 / 398 | 11 / 316 |
| H6 1.0 Å (76.3 / 24.7) | 1.6 | 21 / 6930 | 22 / 2178 | 46 / 4785 | 43 / 4533 |
| | 0.1 | 36 / 11880 | 39 / 3861 | 76 / 10505 | 73 / 10324 |
| H6 2.0 Å (255.7 / 12.8) | 1.6 | 32 / 10560 | 32 / 3641 | 19 / 2112 | 16 / 1600 |
| | 0.1 | 62 / 20460 | 61 / 6541 | 93 / 10593 | 90 / 9306 |
| N2 1.10 Å (128.2 / 60.2) | 1.6 | 20 / 6600 | 20 / 2211 | 11 / 1320 | 8 / 1033 |
| | 0.1 | 26 / 8580 | 26 / 3036 | 18 / 2244 | 14 / 1866 |
| N2 1.75 Å (320.8 / 80.1) | 1.6 | 27 / 8910 | 27 / 3366 | 17 / 2145 | 15 / 1966 |
| | 0.1 | 41 / 13530 | 40 / 5351 | 22 / 3103 | 20 / 2932 |
| N2 2.40 Å (504.5 / 78.7) | 1.6 | 16 / 5280 | 22 / 2885 | 13 / 2211 | 12 / 1666 |
| | 0.1 | 43 / 14190 | 41 / 5031 | 26 / 3960 | 21 / 2799 |

Nhận xét (mỗi hệ một lần chạy, không nhiễu, 36–400 định thức):
- Sàng lọc toán tử giảm số gradient 2–4 lần ở mọi tham chiếu (1.7 lần ở H4); số toán tử thay đổi ít và không
  theo một chiều (ví dụ N2 2.40 Å từ HF: 22 thay cho 16 toán tử ở ngưỡng 1.6 mHa).
- N2: SPA-OO + sàng lọc cần ít hơn HF + sàng lọc 1.7–2.1 lần về gradient và 1.8–2.5 lần về toán tử ở 1.6 mHa
  (1.6–1.8 lần và 1.9–2.0 lần ở 0.1 mHa); so với ADAPT thông thường từ HF (full) là 3–6 lần về gradient.
- Phần lớn lợi ích đến từ orbital của SPA-OO: `HF/SPAorb` đã thu được gần hết, và nếu tính cả K = 3 toán tử cặp
  nạp sẵn thì tổng số toán tử của `SPA-OO` xấp xỉ `HF/SPAorb`.
- Chuỗi hydro thì ngược lại. H6 2.0 Å đạt 1.6 mHa nhanh gấp đôi với SPA-OO (16 so với 32 toán tử), nhưng cần
  90 thay cho 61 toán tử để đạt 0.1 mHa và không hội tụ tới gtol trong 120 toán tử; điểm giao nằm quanh 1 mHa
  (36 so với 35 toán tử). Ở H6 1.0 Å SPA-OO kém hơn HF ở mọi ngưỡng: 43 so với 22 toán tử (1.6 mHa), 73 so với
  39 (0.1 mHa), và số gradient gấp 2.1–2.7 lần (không sàng lọc: 37 so với 21 và 66 so với 36 toán tử).
- Nhãn orbital của cặp: ở H6 1.0 Å `SPAOO` trả về một cặp có trọng số 0.98 trên orbital được gọi là ảo, tức là
  định thức đóng vỏ theo nhãn của nó là một định thức kích thích đôi (76.9 mHa thành 1296.7 mHa). Script đổi
  hai nhãn của những cặp như vậy (theta → π − theta; in ra `orbital labels exchanged`); trạng thái SPA không
  đổi, nhưng T2 dùng để sàng lọc phải được tính quanh đúng định thức. Bốn hệ còn lại không có cặp nào bị đảo.
- Chế độ `space` cho kết quả trùng `screen` ở N2 và kém hơn ở H6 trong orbital SPA-OO (H6 2.0 Å: 109–116 toán
  tử cho 0.1 mHa): ở cỡ 400 định thức việc giới hạn không gian định thức chưa có tác dụng. Ở H6 1.0 Å với
  eta = 1e-3 nó dừng sớm trong không gian quá nhỏ: từ HF dừng ở 0.37 mHa (|V| = 120), từ SPA-OO ở 1.96 mHa
  (|V| = 166).
- Cột `ndet` của trạng thái hội tụ là tính chất của nghiệm chính xác trong bộ orbital đang dùng
  (`check_fci_support.py`, `results/fci_support.txt`): N2 có 96 định thức trong orbital HF và 56 trong orbital
  SPA-OO; H6 2.0 Å có 200 trong orbital HF và 392 trong orbital SPA-OO, và cần 305 thay cho 191 định thức để giữ
  1 − 1e-5 trọng số (H6 1.0 Å: 253 thay cho 140). Tức là orbital SPA-OO làm hàm sóng của N2 gọn hơn và của
  chuỗi H6 loãng hơn, cùng chiều với số toán tử ADAPT ở 0.1 mHa.

Chưa làm: hệ lớn hơn 400 định thức (nơi `SpaceADAPT` mới có ý nghĩa), nhiễu lấy mẫu, pool khác, và
các biến thể SPA khác (SPA nhiều lớp, SPA + Jastrow) làm trạng thái xuất phát.

## SQD ở kích thước cố định và chuỗi SPA-OO → ADAPT → SQD (AdaSPA-SQD)

Tên gọi: **AdaSPA** là mạch SPA-OO + k toán tử ADAPT (K toán tử cặp nạp sẵn, orbital SPA-OO); **AdaSPA-SQD** là
cả chuỗi AdaSPA → lấy mẫu → SQD.

`run_fixed_m_sqd.py` dùng cùng H_OBDF (cc-pVDZ, 6 orbital, 400 định thức, 20 chuỗi mỗi spin) với mục trên.
Mọi trạng thái nguồn được biểu diễn trong hai bộ orbital (`HF`: orbital tự nhiên OBMP2; `SPA`: orbital SPA-OO)
bằng `pyscf.fci.addons.transform_ci`; trên máy thật đây là một lớp quay orbital trước khi đo.
- *fixed M*: giữ M chuỗi có trọng số biên lớn nhất của trạng thái nguồn, chéo hoá trong A × A.
- *best*: tập M chuỗi tìm bằng đổi chỗ từng chuỗi, nhận khi năng lượng giảm (bản thu nhỏ của product-space
  selected CI, arXiv:2612.38221), làm tham chiếu cổ điển ở cùng M.
- *shots*: SQD thường, mọi chuỗi khác nhau trong N mẫu, trung bình 20 lần.
- `adapt`: nguồn mẫu là trạng thái của `SparseADAPT` (sàng lọc T2, 30% pool) sau k = 2, 4, 8, 12, 16, 24 toán tử,
  từ định thức HF (`ADAPT/HF k`) và từ trạng thái SPA-OO (`ADAPT/SPA k`, k không gồm K toán tử cặp).
- `guide`: cùng các mẫu đó, đo trong orbital HF, đưa vào SQD gốc (`sqd_baseline`) và OBDF-guided SQD
  (`pycmf.qcsolver.sqd`, `pt1` và bản bỏ tham chiếu OBMP2 `pt1np`; 50 mẫu mỗi lô, 3 lần lặp, thêm nguồn mẫu
  ngẫu nhiên đều).

Sai số (mHa) của tập *best* với M = 10 (100 trên 400 định thức):

| | N2 1.10 | N2 1.75 | N2 2.40 | H6 1.0 | H6 2.0 |
|---|---|---|---|---|---|
| orbital HF | 2.1 | 17.3 | 30.5 | 7.8 | 40.8 |
| orbital SPA-OO | 1.6 | 7.0 | 15.3 | 7.0 | 8.6 |

Số toán tử ADAPT (trong ngoặc: số gradient của pool) để đạt 1.6 mHa. ADAPT một mình lấy từ mục trên (chế độ
`screen`); ADAPT → SQD dùng 10^4 mẫu, mỗi nhánh đo trong bộ orbital của nó, ghi mốc k nhỏ nhất đạt ngưỡng:

| Hệ | ADAPT, từ HF | ADAPT, từ SPA-OO | ADAPT → SQD, từ HF | ADAPT → SQD, từ SPA-OO |
|---|---|---|---|---|
| N2 1.10 Å | 20 (2211) | 8 (1033) | 4 (396) | 4 (400) |
| N2 1.75 Å | 27 (3366) | 15 (1966) | 8 (792) | 4 (400) |
| N2 2.40 Å | 22 (2885) | 12 (1666) | 8 (1024) | 4 (633) |
| H6 1.0 Å | 22 (2178) | 43 (4533) | 16 (1584) | 24 (2400) |
| H6 2.0 Å | 32 (3641) | 16 (1600) | 8 (1023) | 4 (400) |

Nhận xét:
- Thêm SQD sau ADAPT giảm số toán tử 1.4–5 lần: SQD chỉ cần đúng tập chuỗi (trạng thái ADAPT sai 72 mHa ở
  N2 1.75 Å, 8 toán tử từ HF, vẫn cho SQD sai 1.1 mHa).
- Xuất phát từ SPA-OO giảm một nửa số toán tử ở ba hệ kéo giãn (4 thay cho 8), ngang HF ở N2 1.10 Å, kém
  hơn ở H6 1.0 Å.
- Orbital SPA-OO cho không gian tích gọn hơn 1.1–4.8 lần ở mọi hệ, kể cả H6, nơi nó làm khai triển định thức
  loãng hơn (mục trên): độ gọn theo định thức và độ gọn theo không gian tích là hai thứ khác nhau.
- SPA-OO trần chỉ có 8 chuỗi trong orbital của nó: SQD dừng ở 10–22 mHa. LUCJ(CCSD) kém nhất ở mọi hệ.
- Ở cùng M, chưa nguồn mẫu nào cho năng lượng thấp hơn tập *best*.
- Giới hạn: chỉ 20 chuỗi, nên sai số 0 ở 10^4 mẫu thường là do đã lấy đủ toàn bộ không gian (ví dụ nhánh HF
  của H6 2.0 Å từ 8 toán tử; nhánh SPA-OO ở đó dừng quanh 0.6–1.2 mHa với khoảng 250 định thức). Một lần chạy
  ADAPT mỗi hệ, không nhiễu; tối ưu Jastrow trên tham chiếu HF phụ thuộc điểm xuất phát.

Cùng các nguồn mẫu với OBDF-guided SQD (`guide`; khoá `guide` trong JSON, bảng đầu của `fixedmlog_*.txt`):
ở cả năm hệ, 9 nguồn (ngẫu nhiên đều, LUCJ(CCSD), HF+uCJ, SPA-OO, SPA+uCJ, ADAPT từ HF và từ SPA-OO với 4 và 8
toán tử) và 100, 1000, 10^4 mẫu, cả `pt1` lẫn `pt1np` đều cho sai số 0.000 mHa với D = 400, tức là toàn bộ
không gian (135 trên 135 trường hợp). SQD gốc trên cùng mẫu sai tới 316 mHa ở N2 1.75 Å (LUCJ(CCSD): 77 mHa
với 10^4 mẫu; SPA-OO + 4 toán tử ADAPT: 0.15 mHa). Ở cỡ 400 định thức phép thử này vì thế không phân biệt được nguồn mẫu (100 mẫu ngẫu nhiên đều
cũng cho 0) và không cho thấy vai trò của tham chiếu OBMP2; khác biệt giữa các nguồn chỉ đo được với SQD
thường. Phép thử có ý nghĩa cần hệ mà không gian đầy đủ không chéo hoá được.

## Mạch AdaSPA: số cổng, độ phủ và SQD từ mạch đã biên dịch

`run_adaspa_circuits.py` dựng mạch thật cho hai nhánh của mục trên (12 qubit, Jordan-Wigner) và lấy mẫu từ
chính trạng thái của mạch (véc-tơ trạng thái 2^12), thay vì từ trạng thái của mô phỏng thưa:
- SPA-OO: một cổng RY và 3 CNOT cho mỗi cặp (9 cổng hai qubit cho K = 3; 12 trên bản đồ thang của LUCJ).
- Mỗi toán tử ADAPT (generator singlet) là một tích các phép quay Pauli của nó; biên dịch bằng Qiskit mức 3
  cho kết nối mọi cặp và cho bản đồ thang của LUCJ (có định tuyến, lấy tốt nhất trong 3 seed).
- Góc của các cặp trong mạch AdaSPA là góc đã được ADAPT tối ưu lại cùng với góc của các toán tử thêm vào
  (tại k = 0 là góc SPA-OO).
- Trạng thái là của mạch đã phân rã thành các phép quay Pauli. Tích này không phải hàm mũ chính xác của
  generator thích nghi spin mà mô phỏng thưa áp dụng; năng lượng của mạch lệch khỏi mô phỏng từ -1.0 đến
  +0.3 mHa (hai giá trị được lưu: `state_err_mHa`, `sim_err_mHa`).
- Sửa ngày 2026-12-28: bản đầu của script dùng góc SPA-OO ban đầu cho các cặp ở mọi k và lấy trạng thái từ
  hàm mũ chính xác của từng cổng, nên mạch AdaSPA kém hơn thực tế (N2 1.75 Å, k = 4: 26.1 mHa và độ phủ
  0.943 thay vì 8.6 mHa và 0.983). Số cổng không đổi; bảng và kết quả dưới đây là của bản đã sửa.

Số cổng hai qubit (kết nối mọi cặp / thang) và sai số SQD với 10^4 mẫu (mHa); k là mốc nhỏ nhất trong
k = 0, 2, 4, 8 (H6 1.0 Å: tới 24) đạt 1.6 mHa:

| Hệ | LUCJ(CCSD): cổng (thang), sai số | HF + ADAPT | AdaSPA | Độ phủ: HF / SPA-OO / AdaSPA tại k đó |
|---|---|---|---|---|
| N2 1.10 Å | 92, 40.2 | k = 4: 462 / 1222, 1.06 | k = 4: 523 / 1370, 0.07 | 0.943 / 0.966 / 0.994 |
| N2 1.75 Å | 92, 75.0 | k = 8: 793 / 2226, 1.11 | k = 4: 382 / 1299, 0.00 | 0.765 / 0.867 / 0.983 |
| N2 2.40 Å | 92, 109.0 | k = 8: 565 / 1632, 0.00 | k = 4: 383 / 1122, 0.00 | 0.477 / 0.751 / 0.993 |
| H6 1.0 Å | 108, 56.0 | k = 16: 930 / 2747, 1.19 | k = 24: 2015 / 5721, 0.40 | 0.930 / 0.971 / 0.993 |
| H6 2.0 Å | 108, 142.5 | k = 8: 571 / 1825, 0.00 | k = 4: 159 / 330, 1.03 | 0.536 / 0.925 / 0.936 |

Nhận xét:
- Phần SPA-OO gần như miễn phí; chi phí nằm ở toán tử ADAPT: 38-151 cổng hai qubit mỗi toán tử khi nối mọi
  cặp (trung bình khoảng 80), và nhiều hơn 2.1-3.4 lần trên thang.
- AdaSPA cần ít cổng hơn HF + ADAPT 1.5-3.6 lần ở ba hệ kéo giãn, hơi nhiều hơn ở N2 1.10 Å và gấp đôi ở
  H6 1.0 Å. LUCJ(CCSD) rẻ nhất (92-108 cổng, khớp sẵn với thang) nhưng sai 40-142 mHa.
- SPA-OO trần (9 cổng) đã có độ phủ 0.75-0.97, nhưng chỉ chứa 8 chuỗi nên SQD dừng ở 9-21 mHa.
- Giới hạn như mục trên (20 chuỗi, không nhiễu); số cổng phụ thuộc cách biên dịch, góc không được tối ưu
  lại sau khi tách thành tích.

## AdaSPA ở 16 qubit và vai trò của cơ sở orbital

`run_adaspa_large.py` lặp lại mục trên cho N2 (6e,8o) ở 1.10 / 1.75 / 2.40 Å và chuỗi H8 ở 1.0 / 2.0 Å
(H_OBDF, cc-pVDZ, 16 qubit; 56 và 70 chuỗi mỗi spin), và chạy lại năm hệ 12 qubit với cùng giao thức
(10 lần lặp SQD, 10²–10⁵ mẫu). "HF" ở đây là định thức vỏ đóng trong orbital gốc của H_OBDF (orbital tự nhiên
OBMP2, bán chính tắc trong từng khối), không phải orbital Hartree–Fock. Tài nguyên trên laptop: N2 khoảng
570 s CPU và 0.85 GB, H8 2.0 Å khoảng 2000 s CPU và 1.5 GB.

Nguồn mẫu thứ tư, **sCC-ref** (tham chiếu coupled-cluster có thang; mã gốc của phương pháp ở
`examples/qcsolver/scaled_cc/`): exp(s(T − T†))|HF⟩ với biên độ RCCSD của Hamiltonian hoạt động, s_ct = arctan(Λ)/Λ,
Λ = ‖(T − T†)|HF⟩‖. Mạch là một bước Trotter tại s_ct trên các thừa số singlet c(τ − τ†) xếp theo |c|, giữ
10 / 20 / 40 / 70 / 100 % thừa số lớn nhất; các dòng `sCC s=1`, `sCC s_ct`, `sCC s*` là hàm mũ chính xác
(s* tối ưu năng lượng, chỉ để tham khảo). Tuỳ chọn `noscc` bỏ phần này.

Số cổng hai qubit nhỏ nhất (kết nối mọi cặp) đạt 1.6 mHa với 10⁴ mẫu, trong các mốc k = 0, 2, 4, 8, 12, 16,
24, 32 (sCC-ref: trong các mức 10–100 % thừa số); trong ngoặc: k hoặc tỉ lệ thừa số, số chuỗi SQD dùng.
"Không" = không mốc nào đạt:

| Hệ (số chuỗi) | LUCJ(CCSD): cổng (thang), sai số mHa | Định thức + ADAPT, orbital gốc | Như trên, orbital SPA-OO | AdaSPA | sCC-ref |
|---|---|---|---|---|---|
| N2 1.10 Å, 12 qubit (20) | 92, 40 | 462 (4; 14) | 462 (4; 14) | 523 (4; 14) | 723 (70 %; 13) |
| N2 1.75 Å, 12 qubit (20) | 92, 78 | 462 (4; 17) | 462 (4; 17) | 382 (4; 20) | 740 (70 %; 20) |
| N2 2.40 Å, 12 qubit (20) | 92, 111 | 565 (8; 20) | 562 (8; 20) | 383 (4; 20) | 277 (20 %; 20) |
| H6 1.0 Å (20) | 108, 56 | 566 (8; 16) | 2307 (32; 18) | 2015 (24; 18) | 560 (40 %; 18) |
| H6 2.0 Å (20) | 108, 133 | 571 (8; 20) | 233 (8; 16) | 159 (4; 16) | 369 (20 %; 20) |
| N2 1.10 Å, 16 qubit (56) | 149, 68 | 1776 (24; 19) | 478 (4; 14) | 803 (12; 16) | 1202 (70 %; 20) |
| N2 1.75 Å, 16 qubit (56) | 149, 129 | 1740 (24; 25) | 648 (8; 18) | 384 (4; 20) | 1464 (70 %; 25) |
| N2 2.40 Å, 16 qubit (56) | 149, 176 | 1139 (16; 27) | 562 (8; 20) | 383 (4; 20) | 1570 (70 %; 26) |
| H8 1.0 Å (70) | 192, 85 | không | không | không | không |
| H8 2.0 Å (70) | 192, 217 | 834 (12; 70 = toàn bộ) | 1798 (32; 46) | 1512 (24; 45) | 942 (20 %; 70 = toàn bộ) |

Đối chứng orbital ở 16 qubit (tuỳ chọn `mp2no`, `fcino`). Cột 2–5: số chuỗi mà hàm sóng chính xác cần để đạt 1.6 mHa
(chuỗi có trọng số biên lớn nhất trước) trong từng cơ sở; cột 6–7: số cổng của định thức + ADAPT trong orbital
tự nhiên, cùng tiêu chí với bảng trên:

| Hệ | Orbital gốc | Tự nhiên MP2 | Tự nhiên chính xác | SPA-OO | Cổng, tự nhiên MP2 | Cổng, tự nhiên chính xác |
|---|---|---|---|---|---|---|
| N2 1.10 Å | 19 | 16 | 16 | 14 | 1406 | 786 |
| N2 1.75 Å | 23 | 19 | 19 | 19 | 758 | 807 |
| N2 2.40 Å | 23 | 20 | 20 | 20 | 562 | 562 |
| H8 1.0 Å | 39 | 39 | 39 | 42 | không | không |
| H8 2.0 Å | 69 | 69 | 69 | 43 | 834 (toàn bộ) | 834 (toàn bộ) |

Lưu ý về khả năng tái lập ở N2: hai orbital π (và π*) suy biến, nên mọi cơ sở trừ orbital SPA-OO chỉ được xác
định tới một phép quay trong từng cặp suy biến, do nhiễu số quyết định. Trên cùng một máy, orbital gốc và
orbital tự nhiên MP2 cho lại đúng từng chữ số; cột "tự nhiên chính xác" thì không, vì véc-tơ xuất phát của
phép chéo hoá là ngẫu nhiên. Chạy lại N2 1.75 Å cho số cổng giống hệt ở k ≤ 8, nhưng sai số trạng thái lệch
0.004 / 0.16 / 0.84 mHa ở k = 2 / 4 / 8 và sai số SQD lệch tới 0.25 mHa ở 10⁴ mẫu (3.5 mHa ở 100 mẫu); số
chuỗi của nghiệm chính xác không đổi (19). Vì vậy cột đó nên đọc với sai số cỡ một mốc k, và trên máy khác
các số N2 của `test_adaspa.py` có thể lệch theo cùng cơ chế. Chuỗi hydro không có suy biến này.

Nhận xét:
- N2 16 qubit: AdaSPA cần 383–803 cổng so với 1139–1776 của ADAPT từ định thức trong orbital gốc, và SQD chỉ
  dùng 16–20 trên 56 chuỗi. Phần lớn lợi thế đến từ cơ sở orbital: cùng ADAPT từ định thức nhưng trong orbital
  SPA-OO đã xuống 478–648 cổng, và orbital tự nhiên cho hàm sóng gọn ngang orbital SPA-OO. Mạch cặp SPA giảm
  thêm khoảng 1.5 lần ở hai hình học kéo giãn; ở 1.10 Å hai cách đều sát ngưỡng (1.59 và 0.95 mHa).
- H8 2.0 Å: chỉ orbital SPA-OO làm hàm sóng gọn (43 trên 70 chuỗi; 69 trong orbital gốc và orbital tự nhiên).
  ADAPT từ định thức trong orbital gốc đạt ngưỡng bằng cách lấy mẫu toàn bộ không gian (khi đó SQD là chéo hoá
  chính xác); AdaSPA đạt với 45 chuỗi nhưng tốn cổng hơn. Trong orbital SPA-OO, bốn toán tử ADAPT đầu tiên từ
  định thức chính là bốn kích thích cặp (60 cổng thay cho 12 của mạch SPA), sau đó hai quỹ đạo trùng nhau.
- Chuỗi hydro cách đều ở 1.0 Å (H6, H8) là trường hợp xấu của AdaSPA: orbital cặp định xứ không làm hàm sóng
  gọn hơn, và ADAPT từ SPA-OO cần nhiều toán tử hơn. Với 10⁵ mẫu ở H8 1.0 Å, ADAPT từ định thức đạt ngưỡng
  (1222 cổng), AdaSPA dừng ở 5.8 mHa tại k = 32.
- sCC-ref: ở 16 qubit cần 1202–1570 cổng cho N2 (nhiều hơn AdaSPA 1.5–4 lần) và 942 cổng cho H8 2.0 Å (ít hơn
  AdaSPA, nhưng đạt ngưỡng bằng cách lấy mẫu toàn bộ không gian). Ở 12 qubit nó rẻ nhất ở N2 2.40 Å (277) và
  H6 1.0 Å (560). Giữ 10 % thừa số là chưa đủ ở mọi hệ (17–162 mHa). Với 10⁵ mẫu ở H8 1.0 Å, sCC-ref đạt ngưỡng
  ở mức 40 % (1781 cổng).
- LUCJ(CCSD) không tối ưu tham số sai 40–217 mHa ở cả mười hệ. Chưa có phép so sánh với Jastrow tối ưu tham số
  ở cùng số cổng; ở 12 qubit, Jastrow cục bộ tối ưu (62–75 tham số) trong mục "SQD ở kích thước cố định" đã
  ngang hoặc hơn AdaSPA ở vài hệ.
- Giới hạn: không nhiễu, một cách biên dịch, không gian tối đa 4900 định thức; ngưỡng 1.6 mHa với 10 lần lặp
  có nhiễu thống kê ở các điểm sát ngưỡng.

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
`sqd_*.json` (run_sqd_study: H6, H8); `obdflog_*.txt`, `obdfguide_*.json` (run_obdf_guide_spa);
`spadaptlog_*.txt`, `spa_sparse_adapt_*.json` (run_spa_sparse_adapt; JSON có sai số và số gradient sau từng toán
tử); `fci_support.txt` (check_fci_support); `fixedmlog_*.txt`, `fixed_m_sqd_*.json` (run_fixed_m_sqd với
`adapt`; JSON có đường sai số theo M của mọi nguồn trong hai bộ orbital); `adaspalog_*.txt`,
`adaspa_circuits_*.json` (run_adaspa_circuits; mỗi dòng JSON có số cổng, độ phủ, sai số SQD và số gradient);
`adaspa_large_*.json`, `adaspa_ctrl_*.json`, `adaspa_mp2no_*.json`, `adaspa_fcino_*.json` và các tệp `*_log.txt`
cùng tên (run_adaspa_large và ba tuỳ chọn đối chứng của nó; khoá `scc` giữ số thừa số, Λ, s_ct, s*; mỗi dòng có `shots` = [số mẫu, số chuỗi trung
bình, sai số SQD mHa], `M16`, `curve` = sai số theo số chuỗi, số cổng `all` / `ladder`, độ phủ, `pair_theta`).

Ghi chú về khả năng tái lập:
- `obdflog_H6_2.00_8.txt` là lần chạy ngày 27/12/2026 bằng đúng mã trong thư mục này và `qcsolver/sqd.py` dạng
  vector hoá. Chạy lại với `sqd.py` cũ (dạng vòng lặp) cho cùng kết quả ở mọi dòng trừ `SPA+locJ 2pha_pt1np`
  (0.0024 mHa, D = 3024 thay cho 0.0006 mHa, D = 3025): hai bản dùng dòng số ngẫu nhiên khác nhau.
- Tối ưu biến phân trên tham chiếu HF (`HF+locJ`, `HF+uCJ`) phụ thuộc điểm xuất phát. Ở H6 8 orbital, mã hiện
  tại (3 điểm xuất phát) dừng ở sai số trạng thái 66.5 mHa; một lần chạy trước đó, với phiên bản cũ hơn của hàm
  `optimise`, đạt 9.3 mHa. Các dòng trên tham chiếu SPA tái lập đúng từng chữ số.
- `sqdlog_H8_*` được tạo bởi phiên bản `run_sqd_study.py` trước lần sửa sáng 27/12/2026 và chưa được chạy lại
  với mã hiện tại; thời gian ghi trong hai log này gồm cả khoảng tiến trình bị tạm dừng.
