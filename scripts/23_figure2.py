"""
Figure 2 — Forest plot: Incremental predictive value of metadata (M2 vs M1).
Labels placed in a fixed-right column, never overlapping data.
"""
import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import FIG_DIR
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ---- Data ----
labels = [
    "MIMIC-IV  temporal\n(logistic)",
    "eICU  dynamic\n(logistic)",
    "eICU  single landmark\n(logistic)",
    "MIMIC-IV\n(LightGBM)",
    "eICU  dynamic\n(LightGBM)",
    "MIMIC-IV nested\nMinimal (5 vars)",
    "MIMIC-IV nested\nIntermediate (8 vars)",
    "MIMIC-IV nested\nRich (12 vars)",
]
deltas  = [+0.00010, -0.000136, -0.00130, +0.00006, +0.00129, -0.00007, +0.00017, +0.00010]
cis_lo  = [-0.00017, -0.000180, -0.00153, -0.0015, +0.0010, -0.00040, -0.00015, -0.00015]
cis_hi  = [+0.00037, -0.000092, -0.00106, +0.0017, +0.0016, +0.00028, +0.00046, +0.00037]

m3_data = [
    ("MIMIC", 0.560),
    ("eICU\ndynamic", 0.681),
    ("MIMIC\n(LGB)", 0.572),
    ("eICU dyn\n(LGB)", 0.557),
]

# ---- Colours ----
c_blue   = '#2166ac'
c_red    = '#b2182b'
c_orange = '#d6604d'
c_lgb    = '#4d9221'
c_nest   = '#8c510a'
colors   = [c_blue, c_red, c_orange, c_lgb, c_lgb, c_nest, c_nest, c_nest]

# ---- Layout ----
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 8,
})
fig = plt.figure(figsize=(9.4, 5.2))
gs = fig.add_gridspec(1, 2, width_ratios=[2.8, 1], wspace=0.12,
                       left=0.06, right=0.98, top=0.90, bottom=0.12)

# ============================================================
# Panel A — Forest plot
# ============================================================
ax = fig.add_subplot(gs[0, 0])
n = len(labels)
ys = list(reversed([i * 1.2 for i in range(n)]))

# ---- Group separators ----
for idx in [2, 4]:
    y_mid = (ys[idx] + ys[idx + 1]) / 2
    ax.axhline(y=y_mid, color='#dddddd', linewidth=0.5, zorder=0)

# ---- X limits (accommodate widest CI: MIMIC LGB [-0.0015, +0.0017]) ----
x_data_lo = -0.00165
x_data_hi = +0.00185
# Annotation column inside data area, tightly to the right
annot_x = x_data_hi + 0.00020

# Total xlim only slightly beyond annotation column
ax.set_xlim(x_data_lo, annot_x + 0.00060)

# ---- Plot CI lines and points ----
for i in range(n):
    y = ys[i]
    lo, hi = cis_lo[i], cis_hi[i]
    delta = deltas[i]

    # CI line — clip to visible range
    lo_vis = max(lo, x_data_lo)
    hi_vis = min(hi, x_data_hi)
    ax.plot([lo_vis, hi_vis], [y, y], color=colors[i], linewidth=2.2,
            solid_capstyle='round', zorder=3, alpha=0.88)

    # Point estimate (only if within visible range)
    if x_data_lo <= delta <= x_data_hi:
        ax.scatter([delta], [y], color=colors[i], edgecolors='white',
                   linewidth=0.3, s=30, zorder=6)

    # Numeric label — always at fixed right position, leader line from point
    sign_char = '+' if delta >= 0 else '\N{MINUS SIGN}'
    if abs(delta) < 0.001:
        txt = f"{sign_char}{abs(delta):.6f}"
    else:
        txt = f"{sign_char}{abs(delta):.5f}"

    # Place annotation at fixed x position in the right margin
    ax.text(annot_x, y, txt, ha='left', va='center', fontsize=6.2,
            color='#333333', fontfamily='DejaVu Sans Mono', fontweight='bold')

    # Thin leader line from CI right end to annotation
    leader_start = max(delta, hi_vis)  # rightmost visible data point
    gap = annot_x - leader_start
    if gap > 0.00008:
        ax.plot([leader_start, annot_x - 0.00002], [y, y],
                color='#bbbbbb', linewidth=0.25, linestyle='-', zorder=1)

# ---- Zero line ----
ax.axvline(x=0, color='black', linewidth=0.6, zorder=2, alpha=0.55)

# ---- ±0.00035 reference zone ----
ax.axvspan(-0.00035, 0.00035, alpha=0.06, color='#4daf4a', zorder=0)
ax.axvline(x=-0.00035, color='#4daf4a', linewidth=0.3, linestyle=':', alpha=0.40)
ax.axvline(x=+0.00035, color='#4daf4a', linewidth=0.3, linestyle=':', alpha=0.40)
ax.text(0.00040, ys[0] + 0.85, r'$\pm$0.00035', ha='left', va='bottom',
        fontsize=5.8, color='#4daf4a', alpha=0.65)

# ---- X-axis formatting ----
ax.xaxis.set_major_locator(ticker.MultipleLocator(0.0005))
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:.4f}'))
ax.set_xlabel(r'$\Delta$Brier$_{(w)}$  =  Brier(M2) $-$ Brier(M1)',
              fontsize=8.5, fontweight='medium', labelpad=6)
ax.xaxis.set_tick_params(labelsize=7)

# ---- Y-axis ----
ax.set_yticks(ys)
ax.set_yticklabels(labels, fontsize=6.8, linespacing=1.2)
ax.tick_params(axis='y', length=0, pad=12)
ax.invert_yaxis()
ax.set_ylim(ys[-1] - 0.7, ys[0] + 1.5)

# ---- Grid ----
ax.grid(axis='x', alpha=0.09, linewidth=0.35, linestyle='-')
ax.set_axisbelow(True)

# ---- Title ----
ax.set_title('A   Incremental value: $\Delta$Brier$_{(w)}$ (M2 $-$ M1)',
             fontsize=9.5, fontweight='bold', loc='left', pad=8)

# ---- Only show x-tick labels within x_data range ----
# (already handled by set_xlim — ticker will only put ticks in visible range)

# ---- Spine ----
for sp in ['top', 'right']:
    ax.spines[sp].set_visible(False)
ax.spines['left'].set_linewidth(0.5)
ax.spines['bottom'].set_linewidth(0.5)

# ---- Visual separator for annotation column ----
ax.axvline(x=x_data_hi, color='#dddddd', linewidth=0.4, linestyle='-', 
           ymin=0.02, ymax=0.98, zorder=0, alpha=0.5)

# ---- Legend ----
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='s', color='w', markerfacecolor=c_blue, markersize=7,
           markeredgecolor='white', markeredgewidth=0.5, label='Logistic'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor=c_lgb, markersize=7,
           markeredgecolor='white', markeredgewidth=0.5, label='LightGBM'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor=c_nest, markersize=7,
           markeredgecolor='white', markeredgewidth=0.5, label='Nested baseline'),
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=6,
          frameon=True, framealpha=0.92, edgecolor='#dddddd',
          borderpad=0.35, handlelength=1.2, handletextpad=0.5)

# ============================================================
# Panel B — M3 AUROC
# ============================================================
ax_m3 = fig.add_subplot(gs[0, 1])
m3_labels = [m[0] for m in m3_data]
m3_vals   = [m[1] for m in m3_data]
m3_colors = [c_blue, c_red, c_lgb, c_lgb]

xpos = np.arange(len(m3_labels))
bar_w = 0.50

bars = ax_m3.bar(xpos, m3_vals, bar_w, color=m3_colors,
                 edgecolor='white', linewidth=0.5, alpha=0.88, zorder=3)

ax_m3.axhline(y=0.50, color='grey', linewidth=0.5, linestyle='--', alpha=0.35, zorder=1)
ax_m3.text(len(m3_labels) - 0.5, 0.505, 'chance (0.50)', fontsize=5.5,
           color='grey', alpha=0.45, ha='left', va='bottom')

for bar, val in zip(bars, m3_vals):
    ax_m3.text(bar.get_x() + bar.get_width() / 2, val + 0.015,
               f'{val:.3f}', ha='center', va='bottom',
               fontsize=7.2, fontweight='bold', color='#333333',
               fontfamily='DejaVu Sans Mono')

ax_m3.set_ylabel('AUROC', fontsize=8)
ax_m3.set_ylim(0.46, 0.76)
ax_m3.yaxis.set_major_locator(ticker.MultipleLocator(0.05))
ax_m3.set_xticks(xpos)
ax_m3.set_xticklabels(m3_labels, fontsize=7)
ax_m3.set_xlim(-0.6, len(m3_labels) - 0.4)
ax_m3.grid(axis='y', alpha=0.09, linewidth=0.35, linestyle='-')
ax_m3.set_axisbelow(True)
ax_m3.set_title('B   Marginal value: M3 AUROC',
                fontsize=9.5, fontweight='bold', loc='left', pad=8)
for sp in ['top', 'right']:
    ax_m3.spines[sp].set_visible(False)
ax_m3.spines['left'].set_linewidth(0.5)
ax_m3.spines['bottom'].set_linewidth(0.5)

# ---- Footer ----
fig.text(0.50, 0.01,
         'Point estimates $\pm$ 95% patient-level bootstrap CI.   '
         'Green zone: $\pm$0.00035 strict equivalence margin.   '
         'M3: metadata-only model (11 measurement-process features).',
         ha='center', fontsize=5.8, color='#999999', fontstyle='italic')

# ---- Save ----
out_png = os.path.join(FIG_DIR, 'figure2_forest.png')
out_pdf = os.path.join(FIG_DIR, 'figure2_forest.pdf')
fig.savefig(out_png, dpi=400, bbox_inches='tight', facecolor='white', edgecolor='none')
fig.savefig(out_pdf, bbox_inches='tight', facecolor='white', edgecolor='none')
print(f"Figure 2 saved.\n  {out_png}\n  {out_pdf}")
plt.close()
