import os, sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from statsmodels.nonparametric.smoothers_lowess import lowess

sys.path.insert(0, os.path.dirname(__file__))
from cns_theme import (
    apply_cns_style, add_panel_tag, draw_raincloud, add_sig_bracket,
    fmt_p, p_star, subtle_grid, save_fig,
    SUBTYPE_ORDER, SUBTYPE_COLORS, SUBTYPE_LS
)

apply_cns_style()
ROOT = r'D:\zcode\科研综合\ebvgc-tme'
DATA = os.path.join(ROOT, 'v2_cns', 'data')
OUT = os.path.join(ROOT, 'v2_cns', 'figures')
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(os.path.join(DATA, 'master_integrated_v2.csv'))
pcor = pd.read_csv(os.path.join(DATA, 'partial_correlations_v2.csv'))
vd = pd.read_csv(os.path.join(DATA, 'cd274_variance_decomp.csv'))
acrg = pd.read_csv(os.path.join(DATA, 'acrg_replication_v2.csv'))
gse_aim3 = pd.read_csv(os.path.join(ROOT, 'output', 'stage4_external', 'gse51575_aim3.csv'))

# Completely redesigned 4-row balanced CNS layout (8 panels A-H, ZERO inset collisions!)
fig = plt.figure(figsize=(8.6, 10.6))
gs = gridspec.GridSpec(4, 12, figure=fig, height_ratios=[1.32, 1.30, 1.48, 1.42],
                       hspace=0.56, wspace=1.40, left=0.10, right=0.96, top=0.94, bottom=0.05)

# ==================== Row 1: Panel A (7 cols) Regression + Panel B (5 cols) Standalone Partial-rho Forest ====================
axA = fig.add_subplot(gs[0, 0:7])
add_panel_tag(axA, 'A', x=-0.09, y=1.10)
subtle_grid(axA, 'both')
for st in SUBTYPE_ORDER:
    sub = df[df['subtype']==st].dropna(subset=['T25_gsva', 'expr_CD274'])
    x, y = sub['T25_gsva'].values, sub['expr_CD274'].values
    axA.scatter(x, y, s=16, color=SUBTYPE_COLORS[st], alpha=0.62, edgecolors='white', lw=0.25, zorder=3)
    slope, intercept, _, _, _ = stats.linregress(x, y)
    xg = np.linspace(x.min(), x.max(), 60)
    yg = intercept + slope * xg
    resid = y - (intercept + slope * x)
    s_err = np.sqrt(np.sum(resid**2) / (len(x) - 2))
    ci = 1.96 * s_err * np.sqrt(1/len(x) + (xg - x.mean())**2 / np.sum((x - x.mean())**2))
    axA.plot(xg, yg, color=SUBTYPE_COLORS[st], ls=SUBTYPE_LS[st], lw=1.7, label=f'{st} (n={len(sub)})', zorder=4)
    axA.fill_between(xg, yg - ci, yg + ci, color=SUBTYPE_COLORS[st], alpha=0.10, zorder=2)
axA.set_xlabel('T25 score (GSVA)')
axA.set_ylabel('CD274 (log₂ RPKM)')
axA.set_ylim(-0.6, 7.8)
axA.legend(frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.01), fontsize=5.8, handlelength=2.0, columnspacing=1.0)

axB = fig.add_subplot(gs[0, 7:12])
add_panel_tag(axB, 'B', x=-0.22, y=1.10)
ord_b = ['ALL', 'EBV', 'CIN', 'GS', 'MSI']
sub_b = pcor[pcor['pair'].str.startswith('T25–CD274') & pcor['group'].isin(ord_b)].copy()
sub_b['ord'] = sub_b['group'].map({g:i for i,g in enumerate(ord_b[::-1])})
sub_b = sub_b.sort_values('ord').reset_index(drop=True)
for i in range(len(sub_b)):
    if i % 2 == 0:
        axB.axhspan(i-0.42, i+0.42, color='#F5F7F9', zorder=0)
for i, r in sub_b.iterrows():
    col = '#222222' if r['group']=='ALL' else SUBTYPE_COLORS[r['group']]
    mk = 'D' if r['group']=='ALL' else 'o'
    axB.plot([r['ci_lo'], r['ci_hi']], [i, i], color=col, lw=1.8, zorder=2)
    axB.scatter([r['rho']], [i], color=col, marker=mk, s=34 if mk=='D' else 30, edgecolors='white', lw=0.4, zorder=4)
    axB.text(0.95, i, f'{r["rho"]:.2f}{p_star(r["p"])}', va='center', ha='left', fontsize=5.2, color=col, fontweight='bold')
axB.axvline(0, color='#666666', ls='--', lw=0.75, zorder=1)
axB.set_yticks(range(len(sub_b)))
axB.set_yticklabels([f'{r["group"]} (n={int(r["n"])})' for _, r in sub_b.iterrows()], fontsize=5.7, fontweight='bold')
axB.set_xlim(-0.06, 1.24)
axB.set_xlabel('Purity-adjusted partial ρ (95% CI)')
axB.text(0.5, 1.015, 'T25–CD274 coupling', transform=axB.transAxes, ha='center', va='bottom', fontsize=5.4, color='#444444')

# ==================== Row 2: C (9p24.1 Raincloud) | D (Variance Decomp) | E (EBV Dose-Response) ====================
axC = fig.add_subplot(gs[1, 0:4])
add_panel_tag(axC, 'C', x=-0.20, y=1.09)
subtle_grid(axC, 'y')
g_order = [-2, -1, 0, 1, 2]
g_labels = ['Del\n(-2)', 'Loss\n(-1)', 'Neu\n(0)', 'Gain\n(+1)', 'Amp\n(+2)']
g_colors = ['#2166AC', '#92C5DE', '#A6B0B8', '#F4A582', '#B2182B']
vals_g = [df.loc[df['CD274_gistic']==g, 'expr_CD274'].dropna().values for g in g_order]
draw_raincloud(axC, vals_g, range(5), g_colors, width=0.30, point_size=4.5, jitter_w=0.055, box_w=0.09)
neu_v = vals_g[2]
ymax_c = max(v.max() for v in vals_g)
p_amp = stats.mannwhitneyu(neu_v, vals_g[4]).pvalue
p_gain = stats.mannwhitneyu(neu_v, vals_g[3]).pvalue
if p_star(p_gain):
    add_sig_bracket(axC, 2, 3, ymax_c + 0.15, 0.18, p_star(p_gain), fontsize=6.4)
if p_star(p_amp):
    add_sig_bracket(axC, 2, 4, ymax_c + 0.85, 0.18, p_star(p_amp), fontsize=6.4)
axC.set_ylim(0.0, ymax_c + 1.55)
axC.set_xlim(-0.55, 4.55)
axC.set_xticks(range(5)); axC.set_xticklabels(g_labels, fontsize=5.3)
axC.set_ylabel('CD274 (log₂ RPKM)')
n_amp = int((df['CD274_gistic']==2).sum()); n_tot = int(df['CD274_gistic'].notna().sum())
axC.text(0.5, 1.015, f'Focal amp: {n_amp}/{n_tot} ({100*n_amp/n_tot:.1f}%)', transform=axC.transAxes, ha='center', va='bottom', fontsize=5.2, color='#B2182B', fontweight='bold')

axD = fig.add_subplot(gs[1, 4:8])
add_panel_tag(axD, 'D', x=-0.28, y=1.09)
subtle_grid(axD, 'x')
vd_s = vd.sort_values('marginal_R2', ascending=True).reset_index(drop=True)
y_d = np.arange(len(vd_s)); h = 0.34
axD.barh(y_d + h/2, vd_s['marginal_R2'], height=h, color='#7FA8C9', label='Marginal R²', zorder=3)
axD.barh(y_d - h/2, vd_s['unique_delta_R2'], height=h, color='#B2182B', label='Unique ΔR²', zorder=3)
for i, (m, u) in enumerate(zip(vd_s['marginal_R2'], vd_s['unique_delta_R2'])):
    axD.text(m + 0.012, i + h/2, f'{m:.3f}', va='center', fontsize=4.8, color='#2B4C6B')
    axD.text(u + 0.012, i - h/2, f'{u:.3f}', va='center', fontsize=4.8, color='#8B1A26', fontweight='bold')
axD.set_yticks(y_d); axD.set_yticklabels(['Purity','EBV reads','CD274 CNA','T25 Tex','IFNG expr'] if vd_s['factor'].iloc[0]=='Purity' else vd_s['factor'], fontsize=5.4)
axD.set_xlim(0, 0.66)
axD.set_xlabel(f'CD274 variance (full R² = {vd_s["full_R2"].iloc[0]:.3f})')
axD.legend(frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.45, 1.01), fontsize=5.0, handlelength=0.9)

axE = fig.add_subplot(gs[1, 8:12])
add_panel_tag(axE, 'E', x=-0.22, y=1.09)
subtle_grid(axE, 'both')
df_ebv = df.dropna(subset=['ebv_reads_max', 'expr_CD274']).copy()
df_ebv['log_ebv'] = np.log10(df_ebv['ebv_reads_max'] + 1)
for st in SUBTYPE_ORDER:
    sub = df_ebv[df_ebv['subtype']==st]
    axE.scatter(sub['log_ebv'], sub['expr_CD274'], s=14, color=SUBTYPE_COLORS[st], alpha=0.68, edgecolors='white', lw=0.25, zorder=3)
# Safe LOWESS using finite unique spacing
x_e, y_e = df_ebv['log_ebv'].values, df_ebv['expr_CD274'].values
with np.errstate(invalid='ignore', divide='ignore'):
    sm_curve = lowess(y_e, x_e, frac=0.55)
ok_sm = np.isfinite(sm_curve[:,0]) & np.isfinite(sm_curve[:,1])
axE.plot(sm_curve[ok_sm,0], sm_curve[ok_sm,1], color='#1A1A1A', lw=1.7, zorder=4)
r_ebv, p_ebv = stats.spearmanr(x_e, y_e)
axE.set_xlabel('log₁₀(EBV reads + 1)')
axE.set_ylabel('CD274 (log₂ RPKM)')
axE.set_ylim(0.0, 7.8)
axE.text(0.5, 1.015, f'ρ = {r_ebv:.2f} ({fmt_p(p_ebv)})', transform=axE.transAxes, ha='center', va='bottom', fontsize=5.2, color='#333333')

# ==================== Row 3: Panel F (6 cols) Co-expression Matrix + Panel G (6 cols) Spacious Network ====================
axF = fig.add_subplot(gs[2, 0:6])
add_panel_tag(axF, 'F', x=-0.16, y=1.08)
ck = ['CD274','PDCD1LG2','PDCD1','CTLA4','LAG3','TIGIT','HAVCR2','IFNG','STAT1','CXCL9','CXCL10','IDO1']
ck_cols = [f'expr_{g}' for g in ck if f'expr_{g}' in df.columns]
ck_lbl = [c.replace('expr_','') for c in ck_cols]
cmat = df[ck_cols].corr(method='spearman').values
m = len(ck_lbl); cmap_c = plt.cm.RdBu_r
for i in range(m):
    for j in range(m):
        v = cmat[i, j]
        if j > i:
            axF.scatter([j], [i], s=abs(v)*88 + 6, c=[cmap_c((v+1)/2)], edgecolors='#444444', lw=0.25, zorder=3)
        elif j < i:
            axF.text(j, i, f'{v:.2f}'[1:] if 0 < v < 1 else f'{v:.1f}', ha='center', va='center', fontsize=4.6, color='#222222')
        else:
            axF.add_patch(plt.Rectangle((j-0.46, i-0.46), 0.92, 0.92, facecolor='#EFEFEF', edgecolor='none'))
axF.set_xlim(-0.5, m-0.5); axF.set_ylim(m-0.5, -0.5)
axF.set_xticks(range(m)); axF.set_xticklabels(ck_lbl, rotation=42, ha='right', fontsize=5.4)
axF.set_yticks(range(m)); axF.set_yticklabels(ck_lbl, fontsize=5.4)

axG = fig.add_subplot(gs[2, 6:12])
add_panel_tag(axG, 'G', x=-0.06, y=1.08)
axG.set_xlim(-0.08, 1.08); axG.set_ylim(0.0, 1.0); axG.axis('off')
axG.add_patch(FancyBboxPatch((-0.05, 0.04), 1.10, 0.92, boxstyle='round,pad=0.02,rounding_size=0.04',
                             facecolor='#FAFBFB', edgecolor='#E2E6E8', lw=0.7, zorder=0))

nodes = {
    'EBV reads':  (0.14, 0.78, '#0B775E'),
    'IFNG hub':   (0.52, 0.80, '#D55E00'),
    'T25 (Tex)':  (0.88, 0.62, '#C85200'),
    '9p24.1 CNA': (0.14, 0.25, '#7570B3'),
    'CD274\n(PD-L1)': (0.52, 0.28, '#B2182B'),
    'PDCD1LG2\n(PD-L2)': (0.88, 0.25, '#8C9E5E'),
}
def get_r(pref):
    sub = pcor[pcor['pair'].str.startswith(pref) & (pcor['group']=='ALL')]
    return float(sub['rho'].iloc[0]) if len(sub) else 0.0
edges = [
    ('EBV reads', 'CD274\n(PD-L1)', get_r('EBV reads'), '#0B775E'),
    ('IFNG hub', 'T25 (Tex)', get_r('IFNG–T25'), '#D55E00'),
    ('IFNG hub', 'CD274\n(PD-L1)', get_r('IFNG–CD274'), '#D55E00'),
    ('T25 (Tex)', 'CD274\n(PD-L1)', get_r('T25–CD274'), '#C85200'),
    ('9p24.1 CNA', 'CD274\n(PD-L1)', get_r('CD274 CNA'), '#7570B3'),
    ('PDCD1LG2\n(PD-L2)', 'CD274\n(PD-L1)', get_r('PDCD1LG2'), '#8C9E5E'),
]
for a, b, w, ecol in edges:
    x1, y1, _ = nodes[a]; x2, y2, _ = nodes[b]
    axG.plot([x1, x2], [y1, y2], color=ecol, lw=0.9 + abs(w)*3.8, alpha=0.62, zorder=1)
    mx, my = (x1+x2)/2, (y1+y2)/2
    axG.text(mx, my, f'{w:.2f}', fontsize=5.3, fontweight='bold', ha='center', va='center', color='#1A1A1A',
             bbox=dict(boxstyle='round,pad=0.18', fc='white', ec=ecol, lw=0.55), zorder=2)

for lbl, (x, y, col) in nodes.items():
    pw = 0.24 if '\n' in lbl else 0.22
    ph = 0.14 if '\n' in lbl else 0.11
    axG.add_patch(FancyBboxPatch((x-pw/2, y-ph/2), pw, ph, boxstyle='round,pad=0.01,rounding_size=0.03',
                                 facecolor=col, edgecolor='white', lw=1.2, zorder=3))
    axG.text(x, y, lbl, ha='center', va='center', fontsize=5.1, fontweight='bold', color='white', zorder=4)
axG.text(0.52, 0.08, 'Edge weights: purity-adjusted partial Spearman ρ  |  Two layers: Cytokine (top) + Dosage (bottom-left)',
         ha='center', va='bottom', fontsize=4.6, color='#4A5568')

# ==================== Row 4: Full-Width Hero Three-Cohort Replication Forest (Panel H!) ====================
axH = fig.add_subplot(gs[3, :])
add_panel_tag(axH, 'H', x=-0.06, y=1.08)
subtle_grid(axH, 'x')

def get_tcga(pair_prefix):
    row = pcor[pcor['pair'].str.startswith(pair_prefix) & (pcor['group']=='ALL')]
    return float(row['rho'].iloc[0]), float(row['ci_lo'].iloc[0]), float(row['ci_hi'].iloc[0]), int(row['n'].iloc[0])
def get_acrg(pair_str):
    row = acrg[acrg['pair']==pair_str]
    return float(row['rho'].iloc[0]), float(row['ci_lo'].iloc[0]), float(row['ci_hi'].iloc[0]), int(row['n'].iloc[0])
def boot_sp(sub_df, n_boot=1000, seed=42):
    arr = sub_df[['exh','cd274']].dropna().values
    r0, _ = stats.spearmanr(arr[:,0], arr[:,1])
    rng = np.random.default_rng(seed)
    boots = [stats.spearmanr(arr[idx:=rng.integers(0, len(arr), len(arr)), 0], arr[idx, 1])[0] for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(r0), float(lo), float(hi), len(arr)

rep_rows = [
    ('T25–PDL1',   'TCGA',  *get_tcga('T25–CD274'),                  '#0B775E'),
    ('T25–PDL1',   'ACRG',  *get_acrg('T25_score vs CD274'),         '#D55E00'),
    ('T25–PDL1',   'G515A', *boot_sp(gse_aim3),                      '#7570B3'),
    ('T25–PDL1',   'G515−', *boot_sp(gse_aim3[gse_aim3['ebv']=='EBV-']), '#8C9E5E'),
    ('T25–PDL1',   'G515+', *boot_sp(gse_aim3[gse_aim3['ebv']=='EBV+']), '#4E79A7'),
    ('IFNG–PDL1',  'TCGA',  *get_tcga('IFNG–CD274'),                 '#0B775E'),
    ('IFNG–PDL1',  'ACRG',  *get_acrg('IFNG_sig vs CD274'),          '#D55E00'),
    ('IFNG–T25',   'TCGA',  *get_tcga('IFNG–T25'),                   '#0B775E'),
    ('IFNG–T25',   'ACRG',  *get_acrg('T25_score vs IFNG_sig'),      '#D55E00'),
    ('PDL2–PDL1',  'TCGA',  *get_tcga('PDCD1LG2–CD274'),             '#0B775E'),
    ('PDL2–PDL1',  'ACRG',  *get_acrg('PDCD1LG2 vs CD274'),          '#D55E00'),
    ('CXCL9–PDL1', 'TCGA',  *get_tcga('CXCL9–CD274'),                '#0B775E'),
    ('CXCL9–PDL1', 'ACRG',  *get_acrg('CXCL9 vs CD274'),             '#D55E00'),
]

ys = np.arange(len(rep_rows))[::-1]
for i, yv in enumerate(ys):
    if i % 2 == 0:
        axH.axhspan(yv-0.46, yv+0.46, color='#F5F7F9', zorder=0)
for sep_y in [7.5, 5.5, 3.5, 1.5]:
    axH.axhline(sep_y, color='#D9DFE5', lw=0.75, ls='-', zorder=1)
for yv, (pair, coh, r, lo, hi, n, col) in zip(ys, rep_rows):
    axH.plot([lo, hi], [yv, yv], color=col, lw=2.0, zorder=2)
    axH.scatter([r], [yv], color=col, s=34, edgecolors='white', lw=0.45, zorder=4)
    axH.text(1.01, yv, f'{r:.2f} [{lo:.2f},{hi:.2f}] n={n}', va='center', ha='left', fontsize=5.6, fontweight='bold', color='#1F2933')
axH.axvline(0, color='#333333', ls='--', lw=0.85, zorder=1)
axH.set_yticks(ys)
axH.set_yticklabels([f'{p} ({c})' for p,c,_,_,_,_,_ in rep_rows], fontsize=5.9, fontweight='bold')
axH.set_xlim(-0.32, 1.48)
axH.set_xlabel('Spearman ρ (95% CI) · 3 cohorts, n = 588', fontweight='bold')
for lbl, c in [('TCGA (262)','#0B775E'), ('ACRG (300)','#D55E00'), ('G515 All (26)','#7570B3'), ('G515 EBV− (14)','#8C9E5E'), ('G515 EBV+ (12)','#4E79A7')]:
    axH.scatter([], [], color=c, s=26, label=lbl)
axH.legend(frameon=False, ncol=5, loc='lower center', bbox_to_anchor=(0.48, 1.01), fontsize=5.6, handletextpad=0.25, columnspacing=0.9)

save_fig(fig, os.path.join(OUT, 'Figure4_ifng_pdl1_axis'))
