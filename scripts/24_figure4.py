"""
Figure 4 — Hospital-specific incremental value (ΔBrier, M2−M1).
Clean forest plot, no title clutter. Publication-quality aesthetics.
"""
import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import FIG_DIR, PHASE4_P4_HOSP_CSV
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.stats import t as t_dist

# ---- Data ----
a7_data = [
    (403,  0.000244, 1345), (404, -0.000025, 1968), (407, -0.000277, 5162),
    (411, -0.000036, 12341), (413, -0.000219, 8283), (416, -0.000443, 12182),
    (417, -0.000224, 8691), (419, -0.000071, 2068), (420, -0.000049, 37284),
    (421, -0.000006, 3608), (422,  0.000027, 2333), (424, -0.000221, 2269),
    (429,  0.000009, 1910), (434, -0.000052, 1856), (435, -0.000058, 6908),
    (440,  0.000126, 6424), (443, -0.000097, 26967), (444,  0.000082, 5701),
    (449, -0.000121, 14514), (452, -0.000367, 3923), (458, -0.000331, 23410),
    (459, -0.000060, 2383),
]

csv_path = PHASE4_P4_HOSP_CSV
df_csv = pd.read_csv(csv_path)
ci_map = dict(zip(df_csv['hospitalid'], zip(df_csv['ci_lo'], df_csv['ci_hi'])))

hosp_ids  = [d[0] for d in a7_data]
deltas    = np.array([d[1] for d in a7_data])
n_wins    = np.array([d[2] for d in a7_data])
ci_lo_arr = np.array([ci_map.get(h, (np.nan, np.nan))[0] for h in hosp_ids])
ci_hi_arr = np.array([ci_map.get(h, (np.nan, np.nan))[1] for h in hosp_ids])

order = np.argsort(deltas)
hosp_ids, deltas, n_wins = [hosp_ids[i] for i in order], deltas[order], n_wins[order]
ci_lo_arr, ci_hi_arr = ci_lo_arr[order], ci_hi_arr[order]
n = len(deltas)

# Meta-analysis (A7)
re_mean, re_ci_lo, re_ci_hi = -0.000104, -0.000163, -0.000046
tau, I2 = 0.000134, 96.7
t_crit = t_dist.ppf(0.975, n - 2)
re_SE = (re_ci_hi - re_ci_lo) / (2 * 1.96)
pi_se  = np.sqrt(tau**2 + re_SE**2)
pi_lo  = re_mean - t_crit * pi_se
pi_hi  = re_mean + t_crit * pi_se

# ---- Aesthetics ----
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 9,
    'axes.titlesize': 0,   # no title
    'axes.labelsize': 9,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5,
    'axes.linewidth': 0.6,
})

fig = plt.figure(figsize=(7.0, 8.6))
ax  = fig.add_subplot(1, 1, 1)

# ---- Layout: y positions ----
ys_hosp   = list(reversed(range(n)))
diamond_y = ys_hosp[-1] - 1.6
pi_y      = diamond_y - 0.9
n_label_y = pi_y - 0.6

# ---- Plot hospitals ----
for i in range(n):
    y = ys_hosp[i]
    lo, hi = ci_lo_arr[i], ci_hi_arr[i]
    ax.plot([lo, hi], [y, y], color='#444444', lw=1.6,
            solid_capstyle='round', zorder=3, alpha=0.82)
    ax.scatter([deltas[i]], [y], marker='D', s=22, color='#333333',
               edgecolors='white', linewidth=0.3, zorder=6)

# ---- RE diamond ----
dh = 0.32
ax.fill([re_ci_lo, re_mean, re_ci_hi, re_mean],
        [diamond_y, diamond_y + dh, diamond_y, diamond_y - dh],
        color='#222222', alpha=0.90, zorder=8, edgecolor='none')
ax.text(re_mean, diamond_y + dh + 0.15,
        f'RE  {re_mean:+.6f}   [{re_ci_lo:+.6f},  {re_ci_hi:+.6f}]',
        ha='center', va='bottom', fontsize=7.2, fontweight='bold',
        fontfamily='DejaVu Sans Mono', color='#222222')

# ---- 95% PI line ----
ax.plot([pi_lo, pi_hi], [pi_y, pi_y], color='#888888', lw=1.1,
        linestyle='--', zorder=5, alpha=0.55)
for px in [pi_lo, pi_hi]:
    ax.plot([px, px], [pi_y - 0.12, pi_y + 0.12], color='#888888',
            lw=1.1, zorder=5, alpha=0.55)
ax.text((pi_lo + pi_hi) / 2, pi_y - 0.25,
        f'95% PI  [{pi_lo:+.6f},  {pi_hi:+.6f}]',
        ha='center', va='top', fontsize=6.5, color='#999999',
        fontfamily='DejaVu Sans Mono')

# ---- Zero line (dashed, elegant) ----
ax.axvline(x=0, color='#444444', lw=0.7, ls='--', zorder=2, alpha=0.50)

# ---- Shaded "M2 better" region ----
# Very subtle left-of-zero shading to indicate direction
ax.axvspan(-0.01, 0, alpha=0.025, color='#2166ac', zorder=0)
ax.text(-0.00002, ys_hosp[0] * 1.02, '← M2 better',
        ha='right', va='bottom', fontsize=6.5, color='#2166ac', alpha=0.45,
        fontstyle='italic')
ax.text(+0.00002, ys_hosp[0] * 1.02, 'M2 worse →',
        ha='left',  va='bottom', fontsize=6.5, color='#b2182b', alpha=0.35,
        fontstyle='italic')

# ---- X-axis ----
x_all = np.concatenate([ci_lo_arr, ci_hi_arr, [pi_lo, pi_hi]])
x_rng = x_all.max() - x_all.min()
x_lo = x_all.min() - x_rng * 0.08
x_hi = x_all.max() + x_rng * 0.08
ax.set_xlim(x_lo, x_hi)

ax.xaxis.set_major_locator(ticker.MultipleLocator(0.0010))
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:.3f}'))
ax.set_xlabel(r'$\Delta$Brier$_{(w)}$ (M2 $-$ M1)', fontsize=9, labelpad=8)
ax.xaxis.set_tick_params(pad=4)

# ---- Y-axis labels ----
y_labels = [f'Hospital {i+1}' for i in range(n)]
ax.set_yticks(ys_hosp + [diamond_y])
ax.set_yticklabels(y_labels + ['Pooled  RE'], fontsize=7.2)
ax.tick_params(axis='y', length=0, pad=8)
ax.set_ylim(n_label_y - 0.5, ys_hosp[0] + 1.2)

# ---- Hospital size annotations (right-aligned in margin) ----
for i in range(n):
    y = ys_hosp[i]
    ax.text(x_lo + x_rng * 0.015, y, f'{n_wins[i]:,}',
            ha='left', va='center', fontsize=5.2, color='#cccccc',
            fontfamily='DejaVu Sans Mono')

# ---- Grid ----
ax.grid(axis='x', alpha=0.09, lw=0.4, ls='-')
ax.set_axisbelow(True)

# ---- Spine cleanup ----
for sp in ['top', 'right']:
    ax.spines[sp].set_visible(False)
for sp in ['left', 'bottom']:
    ax.spines[sp].set_linewidth(0.5)

# ---- Meta-data line below PI ----
ax.text(x_lo + x_rng * 0.5, n_label_y + 0.05,
        f'I²  =  {I2:.1f}%         τ  =  {tau:.6f}',
        ha='center', va='top', fontsize=6.2, color='#888888',
        fontfamily='DejaVu Sans Mono', fontstyle='italic')

# ---- Footer ----
fig.text(0.50, 0.004,
         'Qualifying: n_patients ≥ 200  OR  n_events ≥ 20  '
         '(22 hospitals;  92.7% windows;  93.4% events).   '
         'Prediction-level bootstrap 95% CIs.   '
         'Full 36-hospital analysis in Supplement.',
         ha='center', fontsize=5.8, color='#aaaaaa', fontstyle='italic')

plt.subplots_adjust(left=0.14, right=0.97, top=0.98, bottom=0.10)

# ---- Save ----
out_png = os.path.join(FIG_DIR, 'figure4_hospital_forest.png')
out_pdf = os.path.join(FIG_DIR, 'figure4_hospital_forest.pdf')
fig.savefig(out_png, dpi=400, bbox_inches='tight', facecolor='white', edgecolor='none')
fig.savefig(out_pdf, bbox_inches='tight', facecolor='white', edgecolor='none')
print(f"Figure 4 saved.\n  {out_png}\n  {out_pdf}")
plt.close()
