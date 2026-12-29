import os, sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Ellipse, Patch

sys.path.insert(0, os.path.dirname(__file__))
from cns_theme import (
    apply_cns_style, add_panel_tag, draw_raincloud, add_sig_bracket,
    p_star, subtle_grid, save_fig, LINEAGE_COLORS
)

apply_cns_style()
ROOT = r'D:\zcode\科研综合\ebvgc-tme'
DATA = os.path.join(ROOT, 'v2_cns', 'data')
OUT = os.path.join(ROOT, 'v2_cns', 'figures')
os.makedirs(OUT, exist_ok=True)

sm = pd.read_csv(os.path.join(DATA, 'sc_state_taxonomy_v2.csv'))
tdf = pd.read_csv(os.path.join(DATA, 'sc_t_tpex_tex_v2.csv'))
lr = pd.read_csv(os.path.join(DATA, 'sc_lr_potential_v2.csv'))
pt = pd.read_csv(os.path.join(DATA, 'sc_patient_lineage_frac.csv'))
pb = pd.read_csv(os.path.join(ROOT, 'data', 'ref', 'pseudobulk_state.tsv'), sep='\t', index_col=0)
pb_log = np.log2(pb.div(pb.sum(axis=0), axis=1) * 1e6 + 1)

fig = plt.figure(figsize=(8.0, 9.2))
gs = gridspec.GridSpec(3, 3, figure=fig, height_ratios=[1.62, 1.42, 1.38],
                       hspace=0.52, wspace=0.46, left=0.09, right=0.96, top=0.92, bottom=0.08)

lin_order = [l for l in ['CD8+ T','CD4+ T','Innate lymphoid','B','Plasma','Myeloid','Mast','Epithelial','Fibroblast','Endothelial','Mural','Glial'] if l in sm['lineage'].unique()]

# ==================== Panel A: Hero 110-State PCA Embedding ====================
axA = fig.add_subplot(gs[0, 0:2])
add_panel_tag(axA, 'A', x=-0.07, y=1.10)
subtle_grid(axA, 'both')
for lin in lin_order:
    sub = sm[sm['lineage']==lin]
    col = LINEAGE_COLORS.get(lin, '#777777')
    axA.scatter(sub['PC1'], sub['PC2'], s=np.clip(np.sqrt(sub['n_cells'])*1.25, 18, 125),
                color=col, alpha=0.84, edgecolors='white', lw=0.45, label=lin, zorder=3)
    if len(sub) >= 4:
        x, y = sub['PC1'].values, sub['PC2'].values
        cov = np.cov(x, y)
        vals, vecs = np.linalg.eigh(cov)
        ord_i = vals.argsort()[::-1]; vals, vecs = vals[ord_i], vecs[:, ord_i]
        theta = np.degrees(np.arctan2(*vecs[:,0][::-1]))
        w, h = 2 * np.sqrt(3.219 * np.maximum(vals, 1e-4))
        axA.add_patch(Ellipse((x.mean(), y.mean()), w, h, angle=theta, facecolor=col, edgecolor='none', alpha=0.09, zorder=1))
        axA.add_patch(Ellipse((x.mean(), y.mean()), w, h, angle=theta, facecolor='none', edgecolor=col, lw=0.75, ls='--', zorder=2))
axA.set_xlabel('State pseudobulk PC1')
axA.set_ylabel('State pseudobulk PC2')
axA.set_ylim(-38, 60)
axA.set_xlim(-36, 52)
# Legend completely OUTSIDE above frame (zero overlap with clusters!)
axA.legend(frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.02),
           fontsize=5.6, handletextpad=0.25, columnspacing=0.9)
# Stats callout cleanly tucked in empty bottom-left whitespace below clusters
axA.text(0.02, 0.03, 'PERMANOVA lineage R² = 0.447***   |   110 states · 111,140 cells · 24 donors',
         transform=axA.transAxes, fontsize=5.3, va='bottom', ha='left', color='#2D3748',
         bbox=dict(boxstyle='round,pad=0.24', fc='white', ec='#D5D9DF', lw=0.6))

# ==================== Panel B: Crisp Lineage Marker DotPlot ====================
axB = fig.add_subplot(gs[0, 2])
add_panel_tag(axB, 'B', x=-0.22, y=1.10)
markers = ['CD3D','CD8A','CD4','NKG7','MS4A1','MZB1','CD68','C1QA','EPCAM','COL1A1','PECAM1','ACTA2']
markers = [m for m in markers if m in pb_log.index]
lin_short = {'CD8+ T':'CD8T','CD4+ T':'CD4T','Innate lymphoid':'ILC','B':'B','Plasma':'Plas',
             'Myeloid':'Mye','Mast':'Mast','Epithelial':'Epi','Fibroblast':'Fib','Endothelial':'Endo','Mural':'Mur','Glial':'Gli'}
mat = np.zeros((len(markers), len(lin_order)))
for j, lin in enumerate(lin_order):
    sts = sm.loc[sm['lineage']==lin, 'state'].tolist()
    mat[:, j] = pb_log.loc[markers, sts].mean(axis=1).values
mat_z = np.clip((mat - mat.mean(axis=1, keepdims=True)) / (mat.std(axis=1, keepdims=True) + 1e-8), -2, 2)
sz = (mat / (mat.max(axis=1, keepdims=True) + 1e-8)) * 58 + 5
xs, ys = np.meshgrid(range(len(lin_order)), range(len(markers)))
sc = axB.scatter(xs.ravel(), ys.ravel(), s=sz.ravel(), c=mat_z.ravel(), cmap='RdBu_r', vmin=-2, vmax=2,
                 edgecolors='#222222', lw=0.28, zorder=3)
axB.set_xticks(range(len(lin_order))); axB.set_xticklabels([lin_short.get(l,l) for l in lin_order], rotation=48, ha='right', fontsize=5.5)
axB.set_yticks(range(len(markers))); axB.set_yticklabels(markers, fontsize=5.7)
axB.invert_yaxis()
subtle_grid(axB, 'both')
cbB = plt.colorbar(sc, ax=axB, fraction=0.05, pad=0.03)
cbB.set_label('Mean expr z', fontsize=5.5); cbB.ax.tick_params(labelsize=4.9)

# ==================== Panel C: Tpex vs Tex Differentiation Continuum ====================
axC = fig.add_subplot(gs[1, 0])
add_panel_tag(axC, 'C', x=-0.18, y=1.08)
subtle_grid(axC, 'both')
scC = axC.scatter(tdf['tpex_z'], tdf['tex_z'], s=np.clip(np.sqrt(tdf['n_cells'])*1.65, 22, 140),
                  c=tdf['cyto_z'], cmap='viridis', edgecolors='#222222', lw=0.45, alpha=0.92, zorder=3)
axC.axhline(0, color='#888888', ls='--', lw=0.65, zorder=1)
axC.axvline(0, color='#888888', ls='--', lw=0.65, zorder=1)
# Clean quadrant labels
axC.text(0.97, 0.97, 'Transitional', transform=axC.transAxes, ha='right', va='top', fontsize=4.8, color='#777777', style='italic')
axC.text(0.03, 0.97, 'Tex apex', transform=axC.transAxes, ha='left', va='top', fontsize=4.8, color='#B2182B', fontweight='bold')
axC.text(0.97, 0.03, 'Tpex pole', transform=axC.transAxes, ha='right', va='bottom', fontsize=4.8, color='#0B775E', fontweight='bold')
top_lbl = pd.concat([
    tdf.sort_values('tex_z', ascending=False).head(4),
    tdf.sort_values('tpex_z', ascending=False).head(3),
]).drop_duplicates('state')
for _, r in top_lbl.iterrows():
    dx, dy, ha = 0.08, 0.06, 'left'
    if r['state'] == 'T25': dx, dy, ha = 0.08, -0.22, 'left'
    elif r['state'] == 'T24': dx, dy, ha = 0.14, 0.04, 'left'
    elif r['state'] == 'T02': dx, dy, ha = -0.14, 0.05, 'right'
    elif r['state'] == 'T09': dx, dy, ha = -0.14, 0.07, 'right'
    elif r['state'] == 'T08': dx, dy, ha = -0.10, 0.10, 'right'
    elif r['state'] == 'T06': dx, dy, ha = -0.12, 0.05, 'right'
    axC.text(r['tpex_z'] + dx, r['tex_z'] + dy, r['state'], fontsize=5.3, fontweight='bold', color='#111111', ha=ha)
axC.set_xlim(tdf['tpex_z'].min()-0.34, tdf['tpex_z'].max()+0.34)
axC.set_ylim(tdf['tex_z'].min()-0.28, tdf['tex_z'].max()+0.52)
axC.set_xlabel('Tpex score')
axC.set_ylabel('Tex score')
cbC = plt.colorbar(scC, ax=axC, fraction=0.048, pad=0.03)
cbC.set_label('Cytotoxicity z', fontsize=5.4); cbC.ax.tick_params(labelsize=4.9)

# ==================== Panel D: Paired Tumour vs Normal T-cell Fraction (* significance ONLY!) ====================
axD = fig.add_subplot(gs[1, 1])
add_panel_tag(axD, 'D', x=-0.18, y=1.08)
subtle_grid(axD, 'y')
t_cols = [c for c in ['CD8+ T','CD4+ T'] if c in pt.columns]
pt['T_frac'] = pt[t_cols].sum(axis=1)
piv = pt.pivot_table(index='Patient', columns='Tissue', values='T_frac').dropna()
c_n = [c for c in piv.columns if 'norm' in c.lower()][0]
c_t = [c for c in piv.columns if 'tum' in c.lower()][0]
vn, vt = piv[c_n].values, piv[c_t].values
# Draw paired slope lines behind rainclouds
for a, b in zip(vn, vt):
    col_l = '#D55E00' if b > a else '#6C849A'
    axD.plot([0.07, 0.93], [a, b], color=col_l, lw=0.65, alpha=0.45, zorder=1)
draw_raincloud(axD, [vn, vt], [0, 1], ['#6C849A', '#D55E00'], width=0.24, point_size=8.5, jitter_w=0.055, box_w=0.09)
wp = stats.wilcoxon(vt, vn).pvalue
ymax_d = max(vt.max(), vn.max())
add_sig_bracket(axD, 0, 1, ymax_d + 0.04, 0.028, p_star(wp), fontsize=8.5)
axD.set_ylim(-0.04, ymax_d + 0.16)
axD.set_xlim(-0.46, 1.48)
axD.set_xticks([0, 1]); axD.set_xticklabels([f'Normal\n(n={len(vn)})', f'Tumour\n(n={len(vt)})'], fontweight='bold')
axD.set_ylabel('T-cell fraction')
axD.text(0.5, 1.015, 'Paired Wilcoxon (orange = ↑ in tumour)', transform=axD.transAxes,
         ha='center', va='bottom', fontsize=5.1, color='#444444')

# ==================== Panel E: CNS-Grade Differential Lineage Abundance (Lollipop + Exact Values) ====================
axE = fig.add_subplot(gs[1, 2])
add_panel_tag(axE, 'E', x=-0.24, y=1.08)
lfc_rows = []
for lin in lin_order:
    if lin in pt.columns:
        vn_l = pt.loc[pt['Tissue'].str.lower().str.contains('norm'), lin].values
        vt_l = pt.loc[pt['Tissue'].str.lower().str.contains('tum'), lin].values
        lfc = np.log2((vt_l.mean() + 1e-4)/(vn_l.mean() + 1e-4))
        p_l = stats.mannwhitneyu(vt_l, vn_l).pvalue
        lfc_rows.append((lin, lfc, p_l))
lfc_df = pd.DataFrame(lfc_rows, columns=['lineage','log2FC','p']).sort_values('log2FC').reset_index(drop=True)
# Subtle alternating horizontal stripes
for i in range(len(lfc_df)):
    if i % 2 == 0:
        axE.axhspan(i-0.45, i+0.45, color='#F5F7F9', zorder=0)
axE.axvspan(0, 3.3, color='#B2182B', alpha=0.025, zorder=0)
axE.axvspan(-2.2, 0, color='#2166AC', alpha=0.025, zorder=0)
colsE = ['#B2182B' if v > 0 else '#2166AC' for v in lfc_df['log2FC']]
axE.hlines(range(len(lfc_df)), 0, lfc_df['log2FC'], color=colsE, lw=2.0, zorder=2)
axE.scatter(lfc_df['log2FC'], range(len(lfc_df)), color=colsE, s=30, edgecolors='white', lw=0.4, zorder=3)
for i, r in lfc_df.iterrows():
    st = p_star(r['p'])
    txt = f'{r["log2FC"]:+.2f}{st}'
    if r['log2FC'] >= 0:
        axE.text(r['log2FC'] + 0.12, i, txt, va='center', ha='left', fontsize=4.6, color='#7F1D1D', fontweight='bold' if st else 'normal')
    else:
        axE.text(r['log2FC'] - 0.12, i, txt, va='center', ha='right', fontsize=4.6, color='#1E3A8A', fontweight='bold' if st else 'normal')
axE.axvline(0, color='#222222', lw=0.8, ls='--', zorder=1)
axE.set_xlim(-2.3, 3.45)
axE.set_yticks(range(len(lfc_df))); axE.set_yticklabels(lfc_df['lineage'], fontsize=5.4)
axE.set_xlabel('log₂FC (Tumour vs Normal)')
leg_e = [Patch(facecolor='#B2182B', label='Tumour ↑'), Patch(facecolor='#2166AC', label='Normal ↑')]
axE.legend(handles=leg_e, frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.01), fontsize=5.2, handlelength=0.9)

# ==================== Panel F: Ligand-Receptor Communication Heatmap ====================
axF = fig.add_subplot(gs[2, 0:2])
add_panel_tag(axF, 'F', x=-0.07, y=1.08)
key_pairs = ['IFNG→IFNGR1','IFNG→IFNGR2','CXCL9→CXCR3','CXCL10→CXCR3','CD274→PDCD1','PDCD1LG2→PDCD1','CD86→CTLA4','CCL5→CCR5','LGALS9→HAVCR2']
key_pairs = [p for p in key_pairs if p in lr['pair'].values]
lr_sub = lr[lr['pair'].isin(key_pairs) & lr['sender'].isin(['CD8+ T','CD4+ T','Myeloid','Epithelial','Fibroblast']) & lr['receiver'].isin(['CD8+ T','Myeloid','Epithelial','B'])].copy()
lr_sub['route'] = lr_sub['sender'].str.replace('Epithelial','Epi').str.replace('Fibroblast','Fib').str.replace('Myeloid','Mye') + '→' + lr_sub['receiver'].str.replace('Epithelial','Epi').str.replace('Myeloid','Mye')
piv_lr = lr_sub.pivot_table(index='pair', columns='route', values='score', aggfunc='mean')
top_routes = piv_lr.max(axis=0).sort_values(ascending=False).head(12).index
piv_lr = piv_lr.loc[key_pairs, top_routes]
imF = axF.imshow(piv_lr.values, aspect='auto', cmap='magma_r', interpolation='nearest')
# Subtle white cell grid lines for crisp CNS heatmap polish
axF.set_xticks(np.arange(len(top_routes))-0.5, minor=True)
axF.set_yticks(np.arange(len(key_pairs))-0.5, minor=True)
axF.grid(which='minor', color='white', lw=0.7)
axF.tick_params(which='minor', length=0)
axF.set_xticks(range(len(top_routes))); axF.set_xticklabels(top_routes, rotation=36, ha='right', fontsize=5.5)
axF.set_yticks(range(len(key_pairs))); axF.set_yticklabels(key_pairs, fontsize=5.7)
cbF = plt.colorbar(imF, ax=axF, fraction=0.025, pad=0.02)
cbF.set_label('LR potential', fontsize=5.5); cbF.ax.tick_params(labelsize=4.9)

# ==================== Panel G: Donor Composition w/ Top CD8+ Sparkline ====================
gsG = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2, 2], height_ratios=[0.42, 1.55], hspace=0.08)
axGt = fig.add_subplot(gsG[0]); axG = fig.add_subplot(gsG[1])
add_panel_tag(axGt, 'G', x=-0.22, y=1.18)
tum_pt = pt[pt['Tissue'].str.lower().str.contains('tum')].copy()
tum_pt = tum_pt.sort_values('CD8+ T', ascending=False).reset_index(drop=True)
axGt.bar(range(len(tum_pt)), tum_pt['CD8+ T']*100, color='#D55E00', width=0.84, alpha=0.88)
axGt.set_xlim(-0.5, len(tum_pt)-0.5); axGt.set_xticks([]); axGt.set_yticks([0, 50])
axGt.set_ylabel('CD8\n%', fontsize=4.9, rotation=0, labelpad=10, va='center')
axGt.tick_params(axis='y', labelsize=4.6, length=1.8)
axGt.text(0.5, 1.08, 'Sorted by CD8+ T fraction', transform=axGt.transAxes, ha='center', va='bottom', fontsize=4.9, color='#555555')

bottom = np.zeros(len(tum_pt))
for lin in lin_order:
    if lin in tum_pt.columns:
        vals = tum_pt[lin].values
        axG.bar(range(len(tum_pt)), vals, bottom=bottom, width=0.86,
                color=LINEAGE_COLORS.get(lin, '#999999'), edgecolor='white', lw=0.25)
        bottom += vals
axG.set_xlim(-0.5, len(tum_pt)-0.5); axG.set_ylim(0, 1.01)
axG.set_xticks([0, 5, 11, 17, 23]); axG.set_xticklabels(['1','6','12','18','24'], fontsize=5.3)
axG.set_xlabel(f'Atlas tumour donors (n = {len(tum_pt)})')
axG.set_ylabel('Lineage fraction')

save_fig(fig, os.path.join(OUT, 'Figure2_singlecell_circuits'))
