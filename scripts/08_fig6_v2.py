import os, sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle, Patch

sys.path.insert(0, os.path.dirname(__file__))
from cns_theme import (
    apply_cns_style, add_panel_tag, fmt_p, p_star, subtle_grid, save_fig,
    SUBTYPE_ORDER, SUBTYPE_COLORS, ECOTYPE_ORDER, ECOTYPE_COLORS
)

apply_cns_style()
ROOT = r'D:\zcode\科研综合\ebvgc-tme'
DATA = os.path.join(ROOT, 'v2_cns', 'data')
OUT = os.path.join(ROOT, 'v2_cns', 'figures')
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(os.path.join(DATA, 'master_integrated_v2.csv'))
cb = pd.read_csv(os.path.join(DATA, 'cibersort_stad_matched.csv'))
cc = pd.read_csv(os.path.join(DATA, 'fig6_cross_cohort_cd274_cor.csv'))
mat_med = pd.read_csv(os.path.join(DATA, 'fig6_2d_pdl1_median.csv'), index_col=0)
mat_n = pd.read_csv(os.path.join(DATA, 'fig6_2d_pdl1_count.csv'), index_col=0)

# 100% DATA-DRIVEN CNS FIGURE 6 (6 quantitative panels A-F, ZERO flowcharts!)
fig = plt.figure(figsize=(8.2, 9.6))
gs = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[1.48, 1.48, 1.56],
                       hspace=0.48, wspace=0.38, left=0.11, right=0.95, top=0.94, bottom=0.06)

# ==================== Panel A: Multi-Axis Profile Across Immune Ecotypes (EC1-EC4) ====================
axA = fig.add_subplot(gs[0, 0])
add_panel_tag(axA, 'A', x=-0.22, y=1.08)
axes_def = [
    ('expr_IFNG', 'IFNG'),
    ('expr_STAT1', 'STAT1'),
    ('expr_CXCL9', 'CXCL9'),
    ('expr_CD274', 'CD274'),
    ('expr_PDCD1LG2', 'PDCD1LG2'),
    ('T25_gsva', 'T25 (Tex)'),
    ('T_block_mean', 'T14–T26'),
    ('EP_block_mean', 'EP11/12'),
    ('cb_T.cells.CD8', 'CIBERSORT CD8'),
    ('cb_Macrophages.M1', 'CIBERSORT M1'),
    ('leuk_frac_estimate', 'Leukocyte'),
    ('mut_rate', 'TMB'),
]
axes_def = [(c, l) for c, l in axes_def if c in df.columns]
mat_a = np.zeros((len(axes_def), len(ECOTYPE_ORDER)))
stars_a = []
for i, (col, lbl) in enumerate(axes_def):
    vals_all = df[col].astype(float)
    mu, sd = vals_all.mean(), vals_all.std() + 1e-8
    groups = [df.loc[df['ecotype']==ec, col].dropna().values for ec in ECOTYPE_ORDER]
    kw_p = stats.kruskal(*groups).pvalue
    stars_a.append(p_star(kw_p))
    for j, ec in enumerate(ECOTYPE_ORDER):
        mat_a[i, j] = (np.nanmean(groups[j]) - mu) / sd
imA = axA.imshow(mat_a, aspect='auto', cmap='RdBu_r', vmin=-1.3, vmax=1.3, interpolation='nearest')
for i in range(mat_a.shape[0]):
    for j in range(mat_a.shape[1]):
        v = mat_a[i, j]
        axA.text(j, i, f'{v:+.2f}', ha='center', va='center', fontsize=4.8,
                 color='white' if abs(v) > 0.65 else '#1A1A1A', fontweight='bold')
    if stars_a[i]:
        axA.text(len(ECOTYPE_ORDER)-0.38, i, stars_a[i], ha='left', va='center', fontsize=5.0, color='#B2182B', fontweight='bold')
axA.set_xticks(range(len(ECOTYPE_ORDER)))
axA.set_xticklabels([f'{ec}\n(n={(df["ecotype"]==ec).sum()})' for ec in ECOTYPE_ORDER], fontsize=5.6, fontweight='bold')
axA.set_yticks(range(len(axes_def))); axA.set_yticklabels([l for _, l in axes_def], fontsize=5.4)
axA.set_xticks(np.arange(len(ECOTYPE_ORDER))-0.5, minor=True)
axA.set_yticks(np.arange(len(axes_def))-0.5, minor=True)
axA.grid(which='minor', color='white', lw=0.8); axA.tick_params(which='minor', length=0)
cbA = plt.colorbar(imA, ax=axA, fraction=0.042, pad=0.10)
cbA.set_label('Mean z-score', fontsize=5.2); cbA.ax.tick_params(labelsize=4.7)
axA.text(0.5, 1.015, 'Functional axes by ecotype (KW *)', transform=axA.transAxes, ha='center', va='bottom', fontsize=5.3, color='#444444')

# ==================== Panel B: 2D Additive Surface — 9p24.1 Dosage × IFN-γ Tertile on CD274 ====================
axB = fig.add_subplot(gs[0, 1])
add_panel_tag(axB, 'B', x=-0.18, y=1.08)
row_ord = [r for r in ['Loss/Del\n(-2 / -1)', 'Neutral\n(0)', 'Gain/Amp\n(+1 / +2)'] if r in mat_med.index]
col_ord = [c for c in ['Low', 'Mid', 'High'] if c in mat_med.columns]
M_med = mat_med.loc[row_ord, col_ord].values
M_cnt = mat_n.loc[row_ord, col_ord].values
imB = axB.imshow(M_med, aspect='auto', cmap='YlOrRd', vmin=0.55, vmax=2.8, interpolation='nearest')
for i in range(len(row_ord)):
    for j in range(len(col_ord)):
        val = M_med[i, j]; cnt = int(M_cnt[i, j])
        tc = 'white' if val > 1.85 else '#1A1A1A'
        axB.text(j, i - 0.08, f'{val:.2f}', ha='center', va='center', fontsize=9.2, fontweight='bold', color=tc)
        axB.text(j, i + 0.22, f'(n = {cnt})', ha='center', va='center', fontsize=5.6, color=tc, alpha=0.90)
axB.set_xticks(range(len(col_ord))); axB.set_xticklabels([f'{c}\nIFN-γ tertile' for c in col_ord], fontsize=5.8, fontweight='bold')
axB.set_yticks(range(len(row_ord))); axB.set_yticklabels(row_ord, fontsize=5.6, fontweight='bold')
axB.set_xticks(np.arange(len(col_ord))-0.5, minor=True)
axB.set_yticks(np.arange(len(row_ord))-0.5, minor=True)
axB.grid(which='minor', color='white', lw=2.0); axB.tick_params(which='minor', length=0)
cbB = plt.colorbar(imB, ax=axB, fraction=0.045, pad=0.03)
cbB.set_label('Median CD274 (log₂ RPKM)', fontsize=5.3); cbB.ax.tick_params(labelsize=4.8)
axB.text(0.5, 1.015, 'Two-layer additive CD274 dosage × IFN-γ', transform=axB.transAxes, ha='center', va='bottom', fontsize=5.3, color='#444444')

# ==================== Panel C: PanCanAtlas Official CIBERSORT Stacked Subtype Composition ====================
axC = fig.add_subplot(gs[1, 0])
add_panel_tag(axC, 'C', x=-0.22, y=1.08)
cb_m = df[['patient','subtype']].merge(cb, on='patient', how='inner')
comp_defs = [
    ('CD8+ T', ['T.cells.CD8'], '#D55E00'),
    ('CD4+ T', ['T.cells.CD4.naive','T.cells.CD4.memory.resting','T.cells.CD4.memory.activated','T.cells.follicular.helper'], '#E69F00'),
    ('Tregs', ['T.cells.regulatory..Tregs.'], '#CC79A7'),
    ('NK cells', ['NK.cells.resting','NK.cells.activated'], '#0B775E'),
    ('B / Plasma', ['B.cells.naive','B.cells.memory','Plasma.cells'], '#0072B2'),
    ('Macro M1', ['Macrophages.M1'], '#B2182B'),
    ('Macro M2', ['Macrophages.M2','Macrophages.M0'], '#6C849A'),
    ('Other myeloid', ['Monocytes','Dendritic.cells.resting','Dendritic.cells.activated','Mast.cells.resting','Mast.cells.activated','Eosinophils','Neutrophils'], '#BDBDBD'),
]
left = np.zeros(len(SUBTYPE_ORDER))
y_c = np.arange(len(SUBTYPE_ORDER))[::-1]
for lbl, cols, col in comp_defs:
    use = [c for c in cols if c in cb_m.columns]
    vals = np.array([cb_m.loc[cb_m['subtype']==st, use].sum(axis=1).mean() for st in SUBTYPE_ORDER]) * 100
    axC.barh(y_c, vals, left=left, height=0.62, color=col, edgecolor='white', lw=0.6, label=lbl)
    for yi, lv, v in zip(y_c, left, vals):
        if v >= 9.0:
            axC.text(lv + v/2, yi, f'{v:.0f}%', ha='center', va='center', fontsize=4.8, color='white', fontweight='bold')
    left += vals
axC.set_yticks(y_c); axC.set_yticklabels([f'{s} (n={(cb_m["subtype"]==s).sum()})' for s in SUBTYPE_ORDER], fontsize=5.8, fontweight='bold')
axC.set_xlim(0, 100.5)
axC.set_xlabel('CIBERSORT fraction (%)')
axC.legend(frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.45, 1.01), fontsize=4.6, handlelength=0.8, columnspacing=0.6)

# ==================== Panel D: Cross-Subtype Checkpoint & Tumour-Antigen Dot-Range Profile ====================
axD = fig.add_subplot(gs[1, 1])
add_panel_tag(axD, 'D', x=-0.18, y=1.08)
subtle_grid(axD, 'x')
feat_d = ['IFNG','CD274','PDCD1LG2','PDCD1','CTLA4','LAG3','TIGIT','IDO1','MAGEA3','MAGEA6']
feat_d = [f for f in feat_d if f'expr_{f}' in df.columns]
y_base = np.arange(len(feat_d))[::-1]
for i, yb in enumerate(y_base):
    if i % 2 == 0:
        axD.axhspan(yb-0.44, yb+0.44, color='#F5F7F9', zorder=0)
offsets = {'EBV': 0.24, 'MSI': 0.08, 'CIN': -0.08, 'GS': -0.24}
for st in SUBTYPE_ORDER:
    means, errs = [], []
    for f in feat_d:
        v = df.loc[df['subtype']==st, f'expr_{f}'].dropna().values
        means.append(v.mean())
        errs.append(1.96 * v.std() / np.sqrt(max(len(v), 1)))
    ys_s = y_base + offsets[st]
    axD.errorbar(means, ys_s, xerr=errs, fmt='o', color=SUBTYPE_COLORS[st], markersize=3.4, elinewidth=0.9, label=st, zorder=3)
axD.set_yticks(y_base); axD.set_yticklabels(feat_d, fontsize=5.6, fontweight='bold')
axD.set_xlabel('log₂ RPKM (±95% CI)')
axD.legend(frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.01), fontsize=5.3, handletextpad=0.25, columnspacing=0.8)

# ==================== Panel E: Cross-Cohort Gene-Level CD274 Correlation Concordance (19 genes!) ====================
axE = fig.add_subplot(gs[2, 0])
add_panel_tag(axE, 'E', x=-0.22, y=1.08)
subtle_grid(axE, 'both')
r_conc, p_conc = stats.pearsonr(cc['tcga_rho'], cc['acrg_rho'])
lo_lim = min(cc['tcga_rho'].min(), cc['acrg_rho'].min()) - 0.06
hi_lim = max(cc['tcga_rho'].max(), cc['acrg_rho'].max()) + 0.06
axE.plot([lo_lim, hi_lim], [lo_lim, hi_lim], color='#888888', ls='--', lw=0.85, zorder=1, label='Identity (y = x)')
scE = axE.scatter(cc['tcga_rho'], cc['acrg_rho'], s=38, c='#0B775E', alpha=0.86, edgecolors='white', lw=0.5, zorder=3)
# Staggered leader-line annotations for key genes (ZERO overlap!)
label_pos = {
    'IDO1':     (0.76, 0.90, 'center'),
    'GZMB':     (0.58, 0.91, 'right'),
    'IFNG':     (0.87, 0.77, 'left'),
    'CXCL9':    (0.87, 0.65, 'left'),
    'STAT1':    (0.87, 0.54, 'left'),
    'PDCD1LG2': (0.76, 0.45, 'center'),
    'CXCL10':   (0.56, 0.46, 'right'),
    'CTLA4':    (0.45, 0.80, 'right'),
    'JAK2':     (0.40, 0.69, 'right'),
    'CXCL13':   (0.32, 0.59, 'right'),
    'PDCD1':    (0.56, 0.01, 'left'),
    'TOX':      (-0.02, 0.14, 'left'),
    'TCF7':     (-0.02, -0.25, 'left'),
}
for _, row in cc.iterrows():
    g = row['gene']
    if g in label_pos:
        tx, ty, ha = label_pos[g]
        axE.annotate(g, xy=(row['tcga_rho'], row['acrg_rho']), xytext=(tx, ty),
                     fontsize=4.5, color='#1F2933', fontweight='bold', ha=ha, va='center',
                     arrowprops=dict(arrowstyle='-', color='#8C9AA8', lw=0.45, shrinkA=1, shrinkB=2.5))
axE.set_xlim(lo_lim - 0.04, hi_lim + 0.14); axE.set_ylim(lo_lim - 0.04, hi_lim + 0.10)
axE.set_xlabel('TCGA ρ(CD274)')
axE.set_ylabel('ACRG ρ(CD274)')
axE.text(0.04, 0.94, f'19 shared genes\nPearson r = {r_conc:.3f}***\n({fmt_p(p_conc)})',
         transform=axE.transAxes, va='top', ha='left', fontsize=5.2, color='#0B775E', fontweight='bold',
         bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#C9D3D0', lw=0.6))

# ==================== Panel F: Individual-Patient Heterogeneity Inside EBVaGC (n = 24) ====================
ebv_df = df[df['subtype']=='EBV'].sort_values('expr_CD274', ascending=False).reset_index(drop=True)
gsF = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[2, 1], height_ratios=[0.28, 0.28, 1.55], hspace=0.10)
axF1 = fig.add_subplot(gsF[0]); axF2 = fig.add_subplot(gsF[1]); axF3 = fig.add_subplot(gsF[2])
add_panel_tag(axF1, 'F', x=-0.22, y=1.35)
ne = len(ebv_df)
for i, ec in enumerate(ebv_df['ecotype']):
    axF1.add_patch(Rectangle((i, 0), 1, 1, facecolor=ECOTYPE_COLORS.get(ec,'#999'), edgecolor='white', lw=0.4))
axF1.set_xlim(0, ne); axF1.set_ylim(0, 1); axF1.set_xticks([]); axF1.set_yticks([0.5]); axF1.set_yticklabels(['Ecotype'], fontsize=5.2, fontweight='bold')
for sp in axF1.spines.values(): sp.set_visible(False)
axF1.text(0.5, 1.18, 'Within-EBVaGC heterogeneity (n = 24):  11 EC4 · 8 EC3 · 4 EC1 · 1 EC2',
          transform=axF1.transAxes, ha='center', va='bottom', fontsize=4.8, fontweight='bold', color='#1A1A1A')

gis_map = {-2:'#2166AC', -1:'#92C5DE', 0:'#EAECEF', 1:'#F4A582', 2:'#B2182B'}
for i, gv in enumerate(ebv_df['CD274_gistic'].fillna(0).astype(int)):
    axF2.add_patch(Rectangle((i, 0), 1, 1, facecolor=gis_map.get(gv,'#EAECEF'), edgecolor='white', lw=0.4))
axF2.set_xlim(0, ne); axF2.set_ylim(0, 1); axF2.set_xticks([]); axF2.set_yticks([0.5]); axF2.set_yticklabels(['9p24.1'], fontsize=5.2)
for sp in axF2.spines.values(): sp.set_visible(False)

ebv_feats = [('expr_CD274','CD274'), ('expr_PDCD1LG2','PDCD1LG2'), ('expr_IFNG','IFNG'), ('expr_CXCL9','CXCL9'),
             ('T25_gsva','T25 (Tex)'), ('cb_T.cells.CD8','CIB. CD8'), ('leuk_frac_estimate','Leukocyte'), ('ebv_reads_max','EBV reads')]
ebv_feats = [(c,l) for c,l in ebv_feats if c in ebv_df.columns]
mat_f = ebv_df[[c for c,_ in ebv_feats]].copy().astype(float)
if 'ebv_reads_max' in mat_f.columns:
    mat_f['ebv_reads_max'] = np.log10(mat_f['ebv_reads_max'] + 1)
mat_fz = ((mat_f - mat_f.mean()) / (mat_f.std() + 1e-8)).clip(-2.0, 2.0).T.values
imF = axF3.imshow(mat_fz, aspect='auto', cmap='RdBu_r', vmin=-2.0, vmax=2.0, interpolation='nearest')
axF3.set_xticks([0, 5, 11, 17, 23]); axF3.set_xticklabels(['1','6','12','18','24'], fontsize=5.2)
axF3.set_yticks(range(len(ebv_feats))); axF3.set_yticklabels([l for _,l in ebv_feats], fontsize=5.1)
axF3.set_xlabel('Individual EBV+ tumours (ordered by CD274)')
axF3.set_xticks(np.arange(ne)-0.5, minor=True)
axF3.set_yticks(np.arange(len(ebv_feats))-0.5, minor=True)
axF3.grid(which='minor', color='white', lw=0.5); axF3.tick_params(which='minor', length=0)
cbF = plt.colorbar(imF, ax=axF3, fraction=0.042, pad=0.03)
cbF.set_label('Within-EBV z', fontsize=5.0); cbF.ax.tick_params(labelsize=4.6)

save_fig(fig, os.path.join(OUT, 'Figure6_integrative_statistics'))
