"""LaTeX tables of the report from demo/*/results.json and the logs.

usage: python examples/noci_pt/make_report_tables.py demo report
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

demo, rep = Path(sys.argv[1]), Path(sys.argv[2])
NAMES = ['bare', 'ovl_sym', 'pt2_half', 'pt2_ovl', 'psi_mu1', 'psi', 'ext']
TT = {n: r'\texttt{' + n.replace('_', r'\_') + '}' for n in NAMES}


def load(d):
    f = demo / d / 'results.json'
    return json.loads(f.read_text()) if f.exists() else None


def circle_fraction(r):
    """Fraction of pairs I<J evaluated on the circle (singular value of M below 1e-2)."""
    return r.get('circle_fraction', float('nan'))


def minutes(d):
    log = demo / f'{d}.log'
    if not log.exists():
        return None
    m = re.findall(r'matrices: (\d+) s', log.read_text())
    return int(m[-1]) / 60 if m else None


# --- validation
lines = [
    r'\begin{table}[H]\centering\small',
    r'\caption{Kiểm chứng engine Wick với oracle FCI: sai số tuyệt đối lớn nhất trên \emph{mọi} phần tử của các khối $PP$, $PQ$, $QP$, $QQ$ (đơn vị nguyên tử). Vòng tròn: tỉ lệ cặp $I<J$ có giá trị kỳ dị $<10^{-2}$ của $M$ ở ít nhất một spin (tính bằng thác triển giải tích). Thời gian: dựng ma trận $2N\times2N$ (mọi khối), 1 luồng trên máy dùng chung, phụ thuộc tải máy. OB và HF có thêm khối biên độ cùng spin nên chậm hơn O2B.}',  # noqa: E501
    r'\label{tab:val}',
    r'\begin{tabular}{llrrrrrr}',
    r'\toprule',
    r'Hệ & Orbital & $N$ & vòng tròn & $\max|\Delta S|$ & $\max|\Delta H|$ & $\max|\Delta\mu|$ & phút\\',
    r'\midrule',
]
for sysn, label in (('BH', 'BH/cc-pVDZ'), ('H2O631', 'H$_2$O/6-31G')):
    for tag in ('O2B', 'OB', 'HF'):
        d = f'{sysn}-{tag}'
        r = load(d)
        if r is None or 'oracle_check' not in r:
            continue
        c = r['oracle_check']
        frac = circle_fraction(r)
        n = r['ndet']
        mx = {x: max(v for k, v in c.items() if k.startswith(x)) for x in 'SHM'}
        t = minutes(d)
        lines.append(
            f'{label} & {tag} & {n} & {100 * frac:.0f}\\% & {mx["S"]:.0e} & {mx["H"]:.0e} & {mx["M"]:.0e} & '
            f'{"" if t is None else f"{t:.0f}"}\\\\'
        )
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
(rep / 'tab_validation.tex').write_text('\n'.join(lines) + '\n')

# --- BH vs FCI
lines = [
    r'\begin{table}[H]\centering\small',
    r'\caption{BH/cc-pVDZ, sai số so với FCI: $\Delta E$ (eV) / $\Delta|\mu|$ (\mua). FCI: $\Pi$ 3,020~eV, 0,600; $^1\Sigma^+$ 9,992~eV, 1,719. Ma trận tính bằng engine Wick (trùng oracle, Bảng~\ref{tab:val}).}',  # noqa: E501
    r'\begin{tabular}{llrrrr}',
    r'\toprule',
    r'Orbital & Mô hình & \multicolumn{2}{c}{$\Pi$} & \multicolumn{2}{c}{$^1\Sigma^+$ (R06)}\\',
    r' & & $\Delta E$ & $\Delta|\mu|$ & $\Delta E$ & $\Delta|\mu|$\\',
    r'\midrule',
]
for tag in ('O2B', 'OB', 'HF'):
    r = load(f'BH-{tag}')
    if r is None:
        continue
    rows = {tuple(json.loads(x['states'][0][3:])): x for x in r['fci_rows']}
    for k, n in enumerate(NAMES):
        cells = []
        for g in ((1, 2), (6,)):
            m = rows[g]['models'][n]
            cells += [f'{m["e"] - rows[g]["fci_e"]:+.3f}', f'{m["mu"] - rows[g]["fci_mu"]:+.3f}']
        lines.append(f'{tag if k == 0 else ""} & {TT[n]} & ' + ' & '.join(cells) + r'\\')
    lines.append(r'\midrule')
lines[-1] = r'\bottomrule'
lines += [r'\end{tabular}', r'\end{table}']
(rep / 'tab_bh.tex').write_text('\n'.join(lines) + '\n')

# --- CC3 molecules
lines = [
    r'\begin{table}[H]\centering\small',
    r'\caption{Demo trên ba phân tử benchmark (O2BMP2, cc-pVDZ), so với CC3: MAE $E$ (eV) / MAE $|\mu|$ (\mua) trên các trạng thái đã được bộ ghép root của benchmark gán (nhóm suy biến tính một lần). $n$: số nhóm trạng thái. Hàng cuối gộp các phân tử đã có đủ mọi mô hình; ``--'  # noqa: E501
    ': lần chạy có khối $QQ$ chưa xong.}',
    r'\resizebox{\linewidth}{!}{\begin{tabular}{lrr' + 'r' * len(NAMES) + '}',
    r'\toprule',
    r'Phân tử & $N$ & $n$ & ' + ' & '.join(TT[n] for n in NAMES) + r'\\',
    r'\midrule',
]
allerr = {n: [] for n in NAMES}
pooled = []
for m in ('H2O', 'NH3', 'CH2O'):
    r = load(f'{m}-O2B') or load(f'{m}-O2B-pt2')
    if r is None:
        continue
    cells = []
    complete = all(n in r['cc3_mae'] for n in NAMES)
    for n in NAMES:
        if n in r['cc3_mae']:
            cells.append(f'{r["cc3_mae"][n]["mae_e"]:.3f}/{r["cc3_mae"][n]["mae_mu"]:.3f}')
            if complete:  # pooled row only over molecules with every model
                allerr[n] += [
                    (row['models'][n]['e'] - row['cc3_e'], row['models'][n]['mu'] - row['cc3_mu'])
                    for row in r['cc3_rows']
                ]
        else:
            cells.append('--')
    if complete:
        pooled.append(m)
    name = {'H2O': 'H$_2$O', 'NH3': 'NH$_3$', 'CH2O': 'CH$_2$O'}[m]
    lines.append(f'{name} & {r["ndet"]} & {len(r["cc3_rows"])} & ' + ' & '.join(cells) + r'\\')
lines.append(r'\midrule')
lines.append(
    r'Chung ('
    + ', '.join(pooled)
    + ') & & '
    + str(len(allerr['bare']))
    + ' & '
    + ' & '.join(
        f'{np.mean([abs(a) for a, _ in allerr[n]]):.3f}/{np.mean([abs(b) for _, b in allerr[n]]):.3f}'
        if allerr[n]
        else '--'
        for n in NAMES
    )
    + r'\\'
)
lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
(rep / 'tab_cc3.tex').write_text('\n'.join(lines) + '\n')

# timings of the CC3 demo runs
tl = []
for m in ('H2O', 'NH3', 'CH2O'):
    a, b = minutes(f'{m}-O2B-pt2'), minutes(f'{m}-O2B')
    tl.append(f'{m}: pt2 {a and round(a)} min, full {b and round(b)} min')
(rep / 'timings.txt').write_text('\n'.join(tl) + '\n')
print('\n'.join(tl))

# linear Phi + T Phi versus the exact OBMP2 function e^{T - T^dag} Phi (FCI space, demo/exact_exp)
EXP = ['ovl_sym', 'psi', 'psi_norm', 'psi2', 'exp']
lines = [
    r'\begin{table}[H]\centering\small',
    r'\caption{NOCI trên hàm tuyến tính hoá và trên $e^{\hat A_I}\Phi_I$ chính xác (dựng trong không gian FCI), '  # noqa: E501
    r'so với FCI: $\Delta E$ (eV) / $\Delta|\mu|$ (\mua) theo từng nhóm trạng thái có overlap \texttt{ovl\_sym} $>0{,}5$, '  # noqa: E501
    r'và MAE. \texttt{psi2}: $(1-\tfrac{n_I}{2})\Phi_I+T_I\Phi_I+\tfrac12T_I^2\Phi_I$.}\label{tab:exp}',
    r'\resizebox{\linewidth}{!}{\begin{tabular}{llr' + 'r' * len(EXP) + '}',
    r'\toprule',
    r'Hệ & nhóm FCI & $E_\mathrm{FCI}$ & '
    + ' & '.join(r'\texttt{' + n.replace('_', r'\_') + '}' for n in EXP)
    + r'\\',
    r'\midrule',
]
sysname = {'BH-O2B': 'BH, O2B', 'BH-OB': 'BH, OB', 'H2O631-O2B': 'H$_2$O/6-31G, O2B'}
for k, (d, label) in enumerate(sysname.items()):
    f = demo / 'exact_exp' / d / 'exact_exp.json'
    if not f.exists():
        continue
    r = json.loads(f.read_text())
    good = [x for x in r['rows'] if x['models']['ovl_sym']['overlap2'] > 0.5]
    for i, x in enumerate(good):
        cells = [
            f'{x["models"][n]["e"] - x["fci_e"]:+.3f}/{x["models"][n]["mu"] - x["fci_mu"]:+.3f}' for n in EXP
        ]
        lines.append(
            f'{label if i == 0 else ""} & {x["fci_roots"]} & {x["fci_e"]:.2f} & ' + ' & '.join(cells) + r'\\'
        )
    lines.append(
        r' & MAE & & ' + ' & '.join(f'{r["mae"][n]["e"]:.3f}/{r["mae"][n]["mu"]:.3f}' for n in EXP) + r'\\'
    )
    if k < len(sysname) - 1:
        lines.append(r'\midrule')
lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
(rep / 'tab_exp.tex').write_text('\n'.join(lines) + '\n')
