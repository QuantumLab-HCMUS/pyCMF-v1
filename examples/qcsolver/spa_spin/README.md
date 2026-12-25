# SPA + xoay orbital riêng cho từng spin (prototype)

Thư mục này chứa mã thử nghiệm cho hướng mở rộng ansatz SPA ra ngoài không gian seniority-0 (Ω = 0). Đây là prototype cổ điển, chạy trên trạng thái đầy đủ của Fock space, dùng tích phân CAS trần. Nó **không** nằm trong `src/pycmf` và chưa có test trong `tests/`.

Báo cáo đi kèm: `report_spa_spin_rotation.tex` (biên dịch bằng `tectonic` hoặc XeLaTeX).

## 1. Lấy code về

```bash
git clone https://github.com/QuantumLab-HCMUS/pyCMF-v1.git
cd pyCMF-v1
git switch feature/spa-spin
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[qc,test]" matplotlib
cd examples/qcsolver/spa_spin
```

Nếu đã clone từ trước: `git fetch origin && git switch feature/spa-spin`.

Chỉ cần `numpy`, `scipy` và `pyscf` (đã có trong `.[qc]`). Không cần qiskit cho các script này.

## 2. Các file

| File | Nội dung |
|---|---|
| `spa_spin_rot.py` | Ansatz: SPA(θ), xoay chung spin (`spin_summed`), xoay riêng spin (`spin_dependent`); tối ưu BFGS nhiều điểm khởi đầu; đếm trọng số Ω > 0. |
| `spin_check.py` | Tính ⟨S²⟩ của trạng thái tối ưu, trọng số S = 0, và năng lượng sau khi chiếu lên S = 0 (chiếu sau biến phân). |
| `fci_singlet_check.py` | Kiểm tra tham chiếu FCI có phải singlet cơ bản không (so cực tiểu trên toàn bộ sector N với cực tiểu trong S = 0). |
| `check_h4_r1.py` | Kiểm tra độ ổn định của tối ưu tại H₄ R = 1,0 Å với 12 điểm khởi đầu. |
| `run_n2.py` | Chạy N₂ tại R = 1,75 và 2,40 Å. |
| `report_spa_spin_rotation.tex` | Báo cáo kết quả và hướng phát triển (mục 5 có các nhiệm vụ cho sinh viên). |

## 3. Chạy

Nên chạy nền và ghi log ra file, vì N₂ mất vài phút mỗi điểm:

```bash
mkdir -p runs/$(date +%Y%m%d_%H%M) && cd runs/$(date +%Y%m%d_%H%M)
python3 -u ../../spin_check.py > spin_check.log 2>&1 &
python3 -u ../../run_n2.py > n2_run.log 2>&1 &
python3 -u ../../fci_singlet_check.py > fci_singlet_check.log 2>&1
```

Mỗi lần chạy nên có một thư mục \texttt{runs/} riêng như trên, để log không bị ghi đè. Ghi lại \texttt{git rev-parse --short HEAD} vào đầu file log.

Kết quả in ra dạng bảng: hệ, ansatz, năng lượng (Ha), sai số so với FCI (mHa), ⟨S²⟩, trọng số S = 0, và sai số sau khi chiếu.

Lưu ý khi đọc kết quả:
- Trọng số S = 0 của trạng thái chưa chiếu cho biết mức phá đối xứng spin. Đây là lý do cần báo cáo ⟨S²⟩ cùng với mọi số liệu về xoay riêng spin.
- Cột "sau khi chiếu" là năng lượng của trạng thái đã chiếu lên S = 0 (chiếu sau biến phân). Đây là một cận biến phân hợp lệ cho năng lượng singlet, vì trạng thái đã chiếu được chuẩn hóa. Nó **không** phải là kết quả tối ưu trong không gian singlet; con số tối ưu hơn có thể thu được khi tối ưu lại với ràng buộc S = 0. Phải ghi rõ điều này trong báo cáo.
- Với N₂ R = 2,40 Å, trọng số S = 0 chỉ khoảng 27%, nên chi phí shots để đo phần singlet tăng khoảng 1/0,27 ≈ 3,7 lần.

## 4. Tham chiếu FCI

Tham chiếu là năng lượng cơ bản singlet trong cùng không gian hoạt động. Hàm \texttt{fci()} trong \texttt{spa\_spin\_rot.py} trả về cực tiểu trên toàn bộ sector số hạt, không riêng singlet. Với bốn điểm đã kiểm tra (H$_4$ R = 2,0 và 3,0 Å; N$_2$ R = 1,75 và 2,40 Å), hai giá trị trùng nhau đến 0,000 mHa. Chạy \texttt{fci\_singlet\_check.py} để kiểm tra lại cho hệ khác. Nếu kết quả không trùng, ghi rõ bang spin của từng số trong báo cáo.

## 5. Các kết quả hiện có

Xem bảng đầy đủ trong `report_spa_spin_rotation.tex`. Tóm tắt:
- Xoay riêng spin giảm sai số so với xoay chung spin ở H₄ R = 2,0 và 3,0 Å, và N₂ R = 1,75 Å, kể cả sau khi chiếu lên singlet.
- Trạng thái tối ưu phá đối xứng spin (⟨S²⟩ từ 0,22 đến 2,74).
- Chưa có tối ưu trong không gian singlet và chưa có chi phí mạch.

## 6. Cách dùng trong báo cáo của sinh viên

1. Ghi rõ phiên bản code: `git rev-parse --short HEAD` và tên nhánh `feature/spa-spin`.
2. Ghi rõ lệnh đã chạy và tệp log (mỗi lần chạy nên lưu `log` riêng).
3. Với mọi số liệu về xoay riêng spin, luôn kèm ⟨S²⟩ và trọng số S = 0.
4. Ghi rõ tích phân là CAS trần, không phải OBDF, cho đến khi có kết quả OBDF.
5. Các nhiệm vụ mở và tiêu chí hoàn thành nằm trong mục 5 của `report_spa_spin_rotation.tex`.

## 7. Không làm

- Không sửa `src/pycmf`. Nếu cần chức năng trong thư viện, báo lại người hướng dẫn để quyết định.
- Không công bố kết quả chưa qua kiểm tra singlet-constrained.
