# Chẩn đoán: độ lệch năng lượng kích thích của mô hình `psi`

Ngày 2026-12-13. Script: `scripts/diag_psi_balance.py`, `scripts/diag_singlet_channels.py`, `scripts/diag_psi_shift.py`. Số liệu: `demo/diag_psi/*.json`.
Mọi số liệu dùng bộ O2B (c_os = 1,2; c_ss = 0). ΔE = E_model − E_ref (eV); Δ|μ| tính bằng e·a₀.

## Giả thuyết cần kiểm tra

Định thức kích thích có khe orbital nhỏ hơn, nên T_I lớn hơn, nên trạng thái kích thích được tương quan quá mức so với trạng thái cơ bản.

## 1. Sai số năng lượng tuyệt đối so với FCI (E_psi − E_FCI, eV)

| Hệ | Cơ bản | Các nhóm kích thích đã ghép | ΔE kích thích | MAE E / \|μ\| |
|---|---|---|---|---|
| BH/cc-pVDZ, `ovl_sym` | +0.912 | Π +0.637; Σ(6) +0.631 | −0.275; −0.281 | |
| BH/cc-pVDZ, `psi` | **+0.368** | Π +0.252; Σ(6) +0.285 | −0.116; −0.083 | 0.280 / 0.167* |
| H₂O/6-31G, `ovl_sym` | +1.090 | +1.03 … +1.34 | −0.07 … +0.25 | 0.093 / 0.069 |
| H₂O/6-31G, `psi` | **+0.560** | +0.550, +0.537, +0.626, +0.521, +0.576 | −0.04 … +0.07 | 0.031 / 0.020 |

\* MAE của BH gồm cả nhóm [7,8], vốn không được mô tả tốt bởi mọi mô hình (+0.64 eV).

- Mọi nghiệm `psi` đều nằm **trên** FCI. Điều này được định lý Hylleraas–Undheim–MacDonald bảo đảm, nên **không phải bằng chứng** cho hay chống giả thuyết (phản biện T1, 14/12). Bằng chứng nằm ở sự cân bằng giữa sai số của trạng thái cơ bản và kích thích, tức là ở năng lượng kích thích (cột ΔE).
- **BH:** sai số của trạng thái cơ bản (+0.37 eV) lớn hơn sai số của trạng thái kích thích (+0.25 đến +0.29 eV). Năng lượng kích thích bị thấp vì **trạng thái cơ bản được mô tả kém hơn**, không phải vì trạng thái kích thích bị tương quan thừa. Điều này phù hợp với việc trạng thái cơ bản của BH có tính gần suy biến 2s²→2p² của nguyên tử B, mà biên độ T bậc một không bắt hết.
- **H₂O/6-31G:** sai số cân bằng (0.52–0.63 eV ở mọi trạng thái), nên năng lượng kích thích rất tốt (MAE 0.031 eV).

## 2. Từng hàm cơ sở

**Độ lớn biên độ ‖T_IΦ_I‖² và mẫu số kích thích đôi nhỏ nhất (Eh):**

| Hệ | ‖TΦ‖² cơ bản | ‖TΦ‖² kích thích | Mẫu số nhỏ nhất: cơ bản / kích thích |
|---|---|---|---|
| H₂O/6-31G | 0.040 | 0.029–0.034 | 1.48 / 0.74–1.13 |
| BH/cc-pVDZ | 0.040 | Π 0.030; Σ(6) 0.033; trung bình 0.11 (gồm cả kênh lõi và kênh năng lượng cao, tối đa 0.61) | 0.88 / 0.47–0.81 |
| H₂O/cc-pVDZ | 0.051 | trung bình 0.072, khoảng 0.041–0.153 | |

Mẫu số của định thức kích thích có nhỏ hơn, nhưng **biên độ của các kênh quan trọng không lớn hơn** của trạng thái cơ bản.

**Phần tương quan bắt được theo kênh singlet** (Ψ_S = Ψ_a ± Ψ_b, so với E_ref là trung bình có trọng số của các nghiệm FCI; chỉ tính các kênh có trọng số singlet ≥ 0.9):

| Hệ | Cơ bản | Kích thích |
|---|---|---|
| H₂O/6-31G | 0.85 | 0.81–0.83 |
| BH | 0.92 | Π 0.89; Σ(6) 0.82 |

Trạng thái kích thích bắt được **ít hơn hoặc bằng** trạng thái cơ bản. E_ref gồm cả các nghiệm FCI cao hơn, nên các tỉ lệ này chỉ là ước lượng, nhưng xu hướng thì rõ.

## 3. Độ nhạy theo λ (T_I → λT_I) và điều chuẩn κ

**MAE năng lượng (eV) theo λ:**

| Biến thể | BH (so với FCI) | H₂O/6-31G (FCI) | H₂O/cc-pVDZ (CC3) |
|---|---|---|---|
| λ cho mọi I = 0.8 / 0.9 / 1.0 / 1.1 | 0.318 / 0.296 / 0.280 / 0.269 | 0.037 / 0.028 / 0.031 / 0.040 | 0.088 / 0.080 / 0.093 / 0.118 |
| λ chỉ cho kênh kích thích = 0.8 / 0.9 / 1.1 | 0.284 / 0.274 / 0.282 | 0.119 / 0.038 / 0.034 | 0.055 / 0.069 / 0.066 |
| ‖T_IΦ_I‖² chuẩn về bằng của trạng thái cơ bản | 0.327 | 0.037 | 0.055 |

- Với λ chỉ áp cho kênh kích thích, năng lượng kích thích có **cực tiểu đúng tại λ = 1**. Trên H₂O/cc-pVDZ, ΔE trung bình của năm trạng thái thấp nhất đi từ −0.12 (tại λ = 1) lên +0.02 (λ = 0.8) và +0.07 (λ = 1.2).
- Như vậy đổi λ chỉ đẩy năng lượng lên bằng cách làm hàm sóng kích thích kém đi. Đó là triệt tiêu sai số ngẫu nhiên, không phải sửa nguyên nhân.
- Không có giá trị λ nào tốt trên cả ba hệ.

**Điều chuẩn κ**, t → t(1 − e^{−κ|Δ|})², giữ nguyên orbital:

| κ | BH: MAE E / \|μ\| | Π: Δ\|μ\| | H₂O/6-31G: MAE E / \|μ\| |
|---|---|---|---|
| ∞ (`psi`) | 0.280 / 0.167 | 0.136 | 0.031 / 0.020 |
| 6 | 0.282 / 0.167 | 0.137 | 0.031 / 0.020 |
| 3 | 0.298 / 0.173 | 0.145 | 0.031 / 0.021 |
| 1.45 | 0.355 / 0.196 | 0.176 | 0.032 / 0.025 |

Điều chuẩn κ không sửa năng lượng và làm |μ| xấu đi. Kiểm tra dựng lại ma trận (κ = ∞) khớp `matrices_2N` tới 1e-14.

## 4. Dịch đường chéo về năng lượng OBMP2 (`psi_ovl`)

| Hệ | `psi` | `psi_ovl` |
|---|---|---|
| BH (FCI) | 0.280 / 0.167 | 0.385 / 0.168 |
| H₂O/6-31G (FCI) | 0.031 / 0.020 | 0.043 / 0.020 |
| H₂O (CC3) | 0.093 / 0.008 | 0.088 / 0.009 |
| NH₃ (CC3) | 0.077 / 0.017 | 0.078 / 0.020 |
| CH₂O (CC3) | 0.226 / 0.017 | **0.166** / 0.019 |

`psi_ovl` giữ được |μ|, cải thiện CH₂O so với CC3, nhưng làm xấu đi so với FCI. Đây không phải cách sửa có cơ sở.

## Kết luận

1. **Giả thuyết sai (trên BH và H₂O/6-31G).** So với FCI, năng lượng kích thích không bị hạ do tương quan thừa ở trạng thái kích thích: biên độ của các kênh kích thích không lớn hơn trạng thái cơ bản, và phần tương quan bắt được của chúng bằng hoặc thấp hơn.
2. **Khi có mất cân bằng thì phía yếu là trạng thái cơ bản.** Ở BH, sai số tuyệt đối của trạng thái cơ bản là +0.37 eV, so với +0.25 đến +0.29 eV của trạng thái kích thích; nguyên nhân là tương quan gần suy biến mà T bậc một không bắt được. H₂O/6-31G cân bằng.
3. **Không biện pháp rẻ nào đưa năng lượng về khoảng 0.1 eV trên mọi hệ mà vẫn giữ |μ|.** λ và `norm=GS` chỉ là triệt tiêu sai số. κ làm |μ| xấu đi. `psi_ovl` chỉ giúp CH₂O.
4. **Nguồn sai số so với CC3 chưa tách được.** Độ hạ lớn ở CH₂O (R01, R03, R09, R10: −0.26 đến −0.44 eV) không tái hiện được trong các phép thử FCI ở cơ sở nhỏ. Có ba khả năng: (a) trạng thái cơ bản thiếu tương quan trong cơ sở lớn hơn, như ở BH; (b) phụ thuộc vào loại trạng thái (Rydberg/n→π*); (c) sai số của chính CC3.
5. **Bước tiếp theo đề xuất:**
   - Tạo tham chiếu chính xác cho H₂O/cc-pVDZ bằng FCI có đóng băng lõi (khoảng 78 triệu định thức; cần khoảng 8 GB RAM và máy rảnh), hoặc bằng CI chọn lọc (SHCI).
   - Thử bổ sung tương quan cho trạng thái cơ bản: thêm định thức kích thích đôi (ví dụ HOMO²→LUMO²) vào không gian NOCI.

## Bổ sung sau phản biện vòng 1 (14/12)

**Không có mâu thuẫn giữa BH và tập CC3 ở dấu của sai số.** Trên BH, năng lượng kích thích của `psi` cũng bị hạ (ΔE = −0.116 và −0.083 eV). "Trạng thái cơ bản là phía yếu" và "trạng thái kích thích được ổn định tương đối" là cùng một quan sát ΔE < 0. Chỉ khi có năng lượng tuyệt đối chính xác (FCI) mới biết phía nào gây ra. Tập CC3 chỉ có năng lượng kích thích, nên không thể quy độ lệch −0.08 eV cho phía cơ bản hay phía kích thích.

**Phụ thuộc cơ sở (chưa tách được):**
- H₂O/6-31G so với FCI: cân bằng, ΔE từ −0.04 đến +0.07.
- H₂O/cc-pVDZ so với CC3: R01–R05 lệch −0.09 đến −0.14.

Khác biệt này có thể do ba nguồn:
- (a) Tương quan của trạng thái cơ bản tăng mạnh khi có hàm phân cực d, mà T bậc một không bắt đủ.
- (b) Sai số của CC3.
- (c) Khác biệt về loại trạng thái.

Chưa có phép thử nào phân biệt được ba nguồn này.

**Tương quan với đặc trưng của trạng thái CC3:** số liệu lấy từ `data/*-VDZ/input.json`, gồm `r1_norm_ratio` và `outside_singles`.
- Hệ số Spearman giữa ΔE_psi và r1 là ρ = 0.15 (p = 0.51); giữa ΔE_psi và E_CC3 là ρ = 0.16 (p = 0.47). Không có xu hướng có ý nghĩa.
- Bốn nhóm bị hạ mạnh nhất đều thuộc CH₂O: R10 −0.44, R09 −0.42, R03 −0.32, R01 −0.26. Các nhóm này có r1 thấp (0.944–0.957), tức là có nhiều thành phần kích thích đôi hơn, đúng vùng CC3 kém chính xác hơn.
- Tuy vậy, R02 (r1 = 0.949) lại lệch +0.04, và R01 (n→π*, 4.08 eV) là trạng thái hoá trị chứ không phải Rydberg.
- Vì vậy chưa thể quy độ lệch cho tính Rydberg hay cho CC3.

**Phép thử phân biệt (cần tính toán mới, chờ hết đợt ưu tiên máy):**
1. So năng lượng tuyệt đối của trạng thái cơ bản `psi` với CCSD(T)/cc-pVDZ, và năng lượng tuyệt đối của trạng thái kích thích với E_GS(CC3) + ΔE_CC3, trên H₂O.
2. FCI đóng băng lõi cho H₂O/cc-pVDZ.
3. Cùng phân tử trong cơ sở 6-31G và cc-pVDZ, mỗi cơ sở có tham chiếu tương ứng.

## Phép thử năng lượng tuyệt đối trên H₂O/cc-pVDZ (14/12)

Script `scripts/h2o_absolute.py`, kết quả `demo/review/h2o_abs/`. Tham chiếu: CCSD(T)/cc-pVDZ all-electron E = −76.243207 Eh (frozen-core −76.241093). Năng lượng tuyệt đối của trạng thái kích thích lấy bằng E_GS(CCSD(T)) + ΔE_CC3.

| Mô hình | Cơ bản | Kích thích R01–R07 |
|---|---|---|
| `ovl_sym` | +1.777 | +1.76, +1.73, +1.67, +1.67, +1.67, +1.26, +1.97 |
| `psi` | +1.167 | +1.06, +1.04, +1.08, +1.03, +1.04, +1.19, +1.14 |

Bảng là sai số tuyệt đối (eV) so với tham chiếu all-electron.

- Mọi trạng thái đều thiếu tương quan khoảng 1 eV. `psi` bắt được khoảng 80% năng lượng tương quan CCSD(T) của trạng thái cơ bản (5.89 eV).
- Trạng thái kích thích thiếu ít hơn trạng thái cơ bản khoảng 0.1 eV, cùng hình ảnh như BH.
- **Giới hạn: phép thử này không phân biệt được (a) và (b).** Tách theo cách này, hiệu "kích thích − cơ bản" luôn đúng bằng ΔE_psi − ΔE_CC3 với mọi tham chiếu cho trạng thái cơ bản. Thông tin mới duy nhất là mức tuyệt đối: không trạng thái nào bị tương quan thừa so với CCSD(T). Nếu chính ΔE_CC3 sai thì kết luận về phía yếu cũng sai theo.
- Để tách sai số CC3 vẫn cần một tham chiếu chính xác hơn CC3, ví dụ FCI đóng băng lõi.

## Size-consistency (BH + X ở 100 Å, 14/12)

Script `scripts/size_consistency.py`, kết quả `demo/review/size/`. Bảng số liệu nằm trong báo cáo, Mục "Tính size-consistency".
- `psi` thay đổi năng lượng kích thích tới 0.017 eV khi thêm He và 0.18 eV khi thêm Ne.
- `pt2_half` thay đổi tới 0.43 eV khi thêm Ne.
- `ovl_sym` không đổi (dưới 4e-4 eV).
