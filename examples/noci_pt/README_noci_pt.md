# noci_pt — NOCI giữa các hàm sóng tương quan bậc một (OBMP2/MP1)

> Trong pyCMF: thư viện ở `pycmf.mol.noci_pt`, test ở `tests/noci_pt` (dữ liệu BH-VDZ, H2O-631G ở
> `tests/noci_pt/data`), script và ví dụ ở `examples/noci_pt`. Các tập H2O/NH3/CH2O-VDZ (ghép CC3) và
> `demo/` không đưa vào repo; tạo lại bằng `make_basis.py`.

Mỗi hàm cơ sở NOCI là Ψ_I = Φ_I + T_IΦ_I, trong đó:
- Φ_I là định thức OBMP2/O2BMP2 (hoặc HF) theo trạng thái;
- T_I là biên độ bậc một của chính trạng thái đó.

Gói này tính **chính xác** mọi phần tử ma trận ⟨Φ_I|[T_I†] X [T_J]|Φ_J⟩ với X ∈ {1, H, μ} giữa các định thức không trực giao, kể cả cặp có overlap bằng 0. Sau đó gói giải các mô hình NOCI và so sánh với FCI hoặc CC3.

Đọc trước: `report/noci_pt_theory.pdf` (lý thuyết, kiểm chứng, kết quả demo, việc cho sinh viên).

## Cài đặt
Cần Python ≥ 3.10, numpy, scipy, pyscf ≥ 2.15, pytest và pyCMF.

- Có thể dùng venv sẵn có trên p500: `/media/DATA/lantrann/Docs/TDMs/runs/venv`.
- Bản pyCMF đã cố định ở commit `fa32b9c`, đúng commit của các job benchmark: `/media/DATA/lantrann/Docs/TDMs/runs/pycmf-fa32b9c/src`.

```bash
cd noci_pt
export OMP_NUM_THREADS=1 PYSCF_TMPDIR=/media/DATA/<thư mục tạm của bạn>
python -m pytest -q tests/                      # ~8 phút: 59 test (29 engine ngẫu nhiên, 19 BH, 3 H2O/6-31G, 8 e^A chính xác)
NOCI_PT_FULL=1 python -m pytest -q tests/test_bh.py   # kiểm mọi cặp BH (~30–60 phút)
```

## Chạy
```bash
# phân tử benchmark so với CC3 (chỉ khối bậc một: bare, ovl_sym, pt2_half, pt2_ovl)
python examples/noci_pt/run_noci_pt.py data/H2O-VDZ/O2B data/H2O-VDZ/input.json out/H2O --no-qq \
       --matching data/H2O-VDZ/O2B/matching.json
# đủ mọi mô hình (thêm psi_mu1, psi, ext: cần khối QQ, chậm hơn): bỏ --no-qq
# hệ nhỏ có oracle FCI: kiểm từng phần tử ma trận và sai số so với FCI
python examples/noci_pt/run_noci_pt.py tests/noci_pt/data/BH-VDZ/O2B tests/noci_pt/data/BH-VDZ/input.json out/BH --oracle tests/noci_pt/data/BH-VDZ/O2B
# phân tử mới: tạo bộ định thức bằng pyCMF
python examples/noci_pt/make_basis.py out/mymol --atom "..." --basis cc-pvdz --method O2B --nchannels 10
```
Kết quả nằm trong `OUT/results.json`; ma trận 2N×2N nằm trong `OUT/matrices_wick.npz` (thứ tự [P | Q]).

## Cấu trúc
| File | Nội dung |
|---|---|
| `noci_pt/wick.py` | Engine định lý Wick suy rộng. Sinh tự động các phép co (khai triển Pfaffian), gộp số hạng theo đối xứng tensor, xử lý cặp overlap bằng 0 bằng thác triển giải tích trên vòng tròn phức |
| `noci_pt/wick_pair.py` | `System` (tích phân AO), `pair_elements` (mọi khối của một cặp), `build_matrices` (2N×2N); công thức đóng S^PQ (khung Thouless) làm ví dụ |
| `noci_pt/amplitudes.py` | Orbital chính tắc của f̄_I (giữ pha), biên độ T₂ của pyCMF |
| `noci_pt/models.py` | Các mô hình bare / ovl_sym / pt2_half / pt2_ovl / psi_mu1 / psi / ext |
| `noci_pt/driver.py` | Ghép nghiệm với FCI hoặc CC3, in bảng |
| `noci_pt/oracle_fci.py` | Oracle FCI (CLI) cho hệ nhỏ: ma trận chính xác và các nghiệm FCI |
| `noci_pt/fci_check.py` | Nhúng FCI dùng cho test (định thức và biên độ ngẫu nhiên) |
| `examples/noci_pt/run_noci_pt.py`, `examples/noci_pt/make_basis.py` | Chương trình chính; tạo bộ định thức cho phân tử mới |
| `noci_pt/exp_fci.py`, `examples/noci_pt/exact_exp.py` | Kiểm tra trong không gian FCI (hệ nhỏ): NOCI trên e^{T-T†}Φ chính xác so với Φ+TΦ, `psi_norm`, bậc hai; kết quả ở `demo/exact_exp/` |
| `examples/` | 01 tính tay S^PQ; 02 xem các số hạng Wick; 03 phân tử mới từ đầu (H₂O/6-31G với FCI); 04 so với CC3; **05 bài tập** công thức nhanh cho H^PQ |
| `tests/` | `test_engine.py` (ngẫu nhiên, mọi khối và mọi kiểu overlap bằng 0, so với FCI); `test_bh.py` (trạng thái OBMP2 thật, so với oracle) |
| `data/` | BH-VDZ (O2B/OB/HF, oracle FCI), H2O-631G (O2B/OB/HF, oracle FCI), H2O/NH3/CH2O-VDZ (O2B, CC3 đã ghép) |
| `demo/` | Kết quả và log demo (`demo/run_all.sh`) |

## Quy tắc dùng máy p500 (dùng chung)
- Không kill job của người khác.
- Ai vào trước chạy trước. Job mới chỉ chạy khi đủ lõi rảnh (20 luồng / 10 lõi vật lý) và đủ RAM.
- Không dùng `timeout` để tự cắt job.
- Đặt `PYSCF_TMPDIR` trên `/media/DATA`, vì ổ `/` gần đầy.
- Chạy với `nice -n 19`.
