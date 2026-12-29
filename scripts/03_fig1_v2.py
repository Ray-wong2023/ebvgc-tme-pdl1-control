import os, sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle, Circle, Polygon
from matplotlib.colors import LinearSegmentedColormap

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
muts = pd.read_csv(os.path.join(ROOT, 'output', 'extended', 'mutations_long.csv'))
pca_df = pd.read_csv(os.path.join(ROOT, 'data', 'processed', 'expr_pca.csv'))

df['sub_rank'] = df['subtype'].map({s:i for i,s in enumerate(SUBTYPE_ORDER)})
df = df.sort_values(['sub_rank', 'expr_CD274'], ascending=[True, False]).reset_index(drop=True)

fig = plt.figure(figsize=(8.0, 9.7))
gs = gridspec.GridSpec(4, 3, figure=fig, height_ratios=[1.25, 2.30, 1.55, 1.38],
                       hspace=0.46, wspace=0.35, left=0.08, right=0.95, top=0.97, bottom=0.05)

# ==================== Panel A: Richly Illustrated Workflow Schematic (图文并茂) ====================
axA = fig.add_subplot(gs[0, :])
axA.set_xlim(0, 100); axA.set_ylim(0, 29); axA.axis('off')
add_panel_tag(axA, 'A', x=-0.03, y=1.01)

# Subtle backdrop ribbon
axA.add_patch(FancyBboxPatch((0.5, 1.5), 99, 26.2, boxstyle='round,pad=0.2,rounding_size=1.2',
                             facecolor='#FAFBFB', edgecolor='#E2E6E8', lw=0.7, zorder=0))

cards = [
    (2.0,  3.2, 21.8, 22.8, '#EEF6F4', '#0B775E', '1. Discovery Cohort', 'TCGA-STAD (n = 262)'),
    (26.8, 3.2, 21.8, 22.8, '#FEF3EA', '#D55E00', '2. Single-Cell Atlas', 'Kang 2022 (111,140 cells)'),
    (51.6, 3.2, 21.8, 22.8, '#F0EEF7', '#7570B3', '3. Ecosystem Mapping', '108 State Programmes'),
    (76.4, 3.2, 21.8, 22.8, '#F2F5EC', '#6B7E3E', '4. External & Clinical', 'Total n = 588 Tumours'),
]
for x, y, w, h, fc, ec, title, sub in cards:
    axA.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.2,rounding_size=1.1',
                                 facecolor=fc, edgecolor=ec, lw=1.15, zorder=1))
    # Header bar
    axA.add_patch(FancyBboxPatch((x, y+h-4.6), w, 4.6, boxstyle='round,pad=0.1,rounding_size=0.9',
                                 facecolor=ec, edgecolor=ec, lw=0.5, zorder=2))
    axA.text(x+w/2, y+h-1.6, title, ha='center', va='center', fontsize=6.2, fontweight='bold', color='white', zorder=3)
    axA.text(x+w/2, y+h-3.4, sub, ha='center', va='center', fontsize=5.0, color='#F2F2F2', zorder=3)

# --- Mini Illustration 1: TCGA Subtype Proportional Bar + Multi-omics Dots ---
x0, y0 = 3.5, 11.4
axA.add_patch(FancyBboxPatch((x0, y0), 18.8, 8.2, boxstyle='round,pad=0.15,rounding_size=0.6',
                             facecolor='white', edgecolor='#CDE0DC', lw=0.6, zorder=2))
# Stacked horizontal subtype bar
tot = 262.0; cur = x0 + 1.0; bw = 16.8
for st, cnt in [('EBV',24),('MSI',57),('CIN',127),('GS',54)]:
    seg = bw * cnt / tot
    axA.add_patch(Rectangle((cur, y0+4.8), seg, 2.0, facecolor=SUBTYPE_COLORS[st], edgecolor='white', lw=0.4, zorder=3))
    if cnt >= 50:
        axA.text(cur+seg/2, y0+5.8, st, ha='center', va='center', fontsize=4.3, color='white', fontweight='bold', zorder=4)
    cur += seg
axA.text(x0+1.0, y0+3.7, 'EBV (24)', fontsize=4.0, color='#0B775E', fontweight='bold', zorder=4)
# Mini multi-omics pills
for pi, (lbl, col) in enumerate([('RNA','#4E79A7'),('CNA','#B2182B'),('CIMP','#7570B3'),('TMB','#D55E00')]):
    px = x0 + 1.0 + pi*4.25
    axA.add_patch(FancyBboxPatch((px, y0+0.9), 3.7, 2.0, boxstyle='round,pad=0.1,rounding_size=0.4',
                                 facecolor=col, edgecolor='none', alpha=0.88, zorder=3))
    axA.text(px+1.85, y0+1.9, lbl, ha='center', va='center', fontsize=4.1, color='white', fontweight='bold', zorder=4)
axA.text(12.9, 7.6, '• RNA-seq · GISTIC2.0 · CIMP\n• PanCanAtlas CIBERSORT (262)\n• Thorsson 160 signatures (261)',
         ha='center', va='center', fontsize=4.7, color='#2D3A37', linespacing=1.35, zorder=3)

# --- Mini Illustration 2: Single-Cell Cluster Dots + Tpex->Tex Arrow ---
x0, y0 = 28.3, 11.4
axA.add_patch(FancyBboxPatch((x0, y0), 18.8, 8.2, boxstyle='round,pad=0.15,rounding_size=0.6',
                             facecolor='white', edgecolor='#F3D5BC', lw=0.6, zorder=2))
rng_i = np.random.default_rng(7)
clusters = [
    (x0+3.4, y0+5.0, '#D55E00', 'CD8+'),
    (x0+6.6, y0+2.8, '#0072B2', 'B/P'),
    (x0+10.0, y0+5.6, '#009E73', 'Mye'),
    (x0+13.4, y0+2.7, '#8C6D31', 'Epi'),
    (x0+16.0, y0+5.5, '#777777', 'Fib'),
]
for cx, cy, col, clbl in clusters:
    pts_x = cx + rng_i.normal(0, 0.72, 11)
    pts_y = cy + rng_i.normal(0, 0.62, 11)
    axA.scatter(pts_x, pts_y, s=4.5, color=col, alpha=0.82, edgecolors='none', zorder=3)
    axA.text(cx, cy-1.55 if cy>4 else cy+1.55, clbl, ha='center', va='center', fontsize=3.8, color=col, fontweight='bold', zorder=4)
# Mini Tpex -> Tex curve at top
axA.annotate('', xy=(x0+8.2, y0+6.9), xytext=(x0+2.6, y0+6.9),
             arrowprops=dict(arrowstyle='-|>', color='#B2182B', lw=0.9, mutation_scale=6), zorder=4)
axA.text(x0+5.4, y0+7.6, 'Tpex → Tex', ha='center', va='center', fontsize=3.9, color='#B2182B', fontweight='bold', zorder=4)
axA.text(37.7, 7.6, '• 24 donors · 12 lineages · 110 states\n• TCF7+ Tpex vs TOX+ Tex axis\n• Pseudobulk LR circuits (13 pairs)',
         ha='center', va='center', fontsize=4.7, color='#3A312A', linespacing=1.35, zorder=3)

# --- Mini Illustration 3: Mini GSVA Heatmap + 4 Ecotype Pills ---
x0, y0 = 53.1, 11.4
axA.add_patch(FancyBboxPatch((x0, y0), 18.8, 8.2, boxstyle='round,pad=0.15,rounding_size=0.6',
                             facecolor='white', edgecolor='#D5CEE5', lw=0.6, zorder=2))
# 6x10 mini heatmap matrix
mini_cmap = plt.cm.RdBu_r
hm_vals = np.array([
    [0.15,0.2,0.3,0.4,0.55,0.6,0.75,0.85,0.92,0.95],
    [0.1,0.25,0.2,0.45,0.5,0.65,0.7,0.8,0.88,0.9],
    [0.3,0.35,0.5,0.55,0.45,0.5,0.6,0.55,0.65,0.7],
    [0.85,0.8,0.7,0.5,0.45,0.4,0.3,0.2,0.15,0.1],
    [0.9,0.75,0.65,0.55,0.5,0.35,0.25,0.2,0.12,0.08],
])
for ri in range(5):
    for ci in range(10):
        axA.add_patch(Rectangle((x0+1.1+ci*1.66, y0+3.0+ri*0.92), 1.56, 0.82,
                                facecolor=mini_cmap(hm_vals[ri, ci]), edgecolor='none', zorder=3))
# 4 ecotype pills under mini heatmap
for ei, (el, col) in enumerate([('EC1','#4E79A7'),('EC2','#B07AA1'),('EC3','#F28E2B'),('EC4','#0B775E')]):
    px = x0 + 1.1 + ei*4.2
    axA.add_patch(FancyBboxPatch((px, y0+0.8), 3.6, 1.65, boxstyle='round,pad=0.08,rounding_size=0.35',
                                 facecolor=col, edgecolor='none', zorder=3))
    axA.text(px+1.8, y0+1.62, el, ha='center', va='center', fontsize=4.0, color='white', fontweight='bold', zorder=4)
axA.text(62.5, 7.6, '• GSVA state projection (≥100 cells)\n• 4 immune ecotypes (EC1–EC4)\n• Purity & leukocyte adjusted M1',
         ha='center', va='center', fontsize=4.7, color='#312D3E', linespacing=1.35, zorder=3)

# --- Mini Illustration 4: Mini Forest Plot + Mini KM Curve ---
x0, y0 = 77.9, 11.4
axA.add_patch(FancyBboxPatch((x0, y0), 18.8, 8.2, boxstyle='round,pad=0.15,rounding_size=0.6',
                             facecolor='white', edgecolor='#D3DEC4', lw=0.6, zorder=2))
# Left sub-icon: mini replication forest
axA.plot([x0+2.2, x0+2.2], [y0+1.6, y0+7.2], color='#999999', ls='--', lw=0.5, zorder=3)
for fi, (lo, pt, hi, col) in enumerate([(0.55,0.64,0.72,'#0B775E'),(0.68,0.77,0.82,'#D55E00'),(0.50,0.74,0.88,'#7570B3')]):
    yy = y0 + 6.0 - fi*1.6
    axA.plot([x0+2.2+lo*6.2, x0+2.2+hi*6.2], [yy, yy], color=col, lw=1.0, zorder=3)
    axA.scatter([x0+2.2+pt*6.2], [yy], s=10, color=col, zorder=4)
axA.text(x0+4.9, y0+1.0, '3 Cohorts', ha='center', va='center', fontsize=3.8, color='#444444', fontweight='bold', zorder=4)
# Divider
axA.plot([x0+9.6, x0+9.6], [y0+1.2, y0+7.2], color='#E5E5E5', lw=0.6, zorder=3)
# Right sub-icon: mini KM curve
kx = np.array([0,1.2,2.2,3.5,5.0,6.5,7.4]) + x0 + 10.6
ky1 = np.array([7.0,6.6,5.8,5.8,4.9,4.2,3.5]) + y0
ky2 = np.array([7.0,6.0,4.8,3.6,3.0,2.2,2.0]) + y0
axA.step(kx, ky1, where='post', color='#0B775E', lw=1.0, zorder=3)
axA.step(kx, ky2, where='post', color='#B07AA1', lw=1.0, ls='--', zorder=3)
axA.plot([x0+10.6, x0+18.1], [y0+1.8, y0+1.8], color='#666666', lw=0.5, zorder=3)
axA.plot([x0+10.6, x0+10.6], [y0+1.8, y0+7.3], color='#666666', lw=0.5, zorder=3)
axA.text(x0+14.3, y0+1.0, 'KM & Power', ha='center', va='center', fontsize=3.8, color='#444444', fontweight='bold', zorder=4)
axA.text(87.3, 7.6, '• ACRG GSE62254 (n = 300)\n• GSE51575 paired (n = 26)\n• Two-layer PD-L1 variance model',
         ha='center', va='center', fontsize=4.7, color='#313829', linespacing=1.35, zorder=3)

# Connecting arrows between the 4 stages
for x1 in [24.0, 48.8, 73.6]:
    axA.annotate('', xy=(x1+2.6, 14.6), xytext=(x1, 14.6),
                 arrowprops=dict(arrowstyle='-|>', color='#4A5568', lw=1.4, mutation_scale=10), zorder=5)

# ==================== Panel B: Hero Multi-Track Heatmap (full width) ====================
gsB = gridspec.GridSpecFromSubplotSpec(6, 1, subplot_spec=gs[1, :],
                                        height_ratios=[0.42, 0.56, 0.42, 0.42, 0.96, 1.88], hspace=0.09)
n = len(df); xs = np.arange(n)

axB1 = fig.add_subplot(gsB[0])
add_panel_tag(axB1, 'B', x=-0.03, y=1.35)
for i, st in enumerate(df['subtype']):
    axB1.add_patch(Rectangle((i, 0), 1, 1, facecolor=SUBTYPE_COLORS[st], edgecolor='none'))
axB1.set_xlim(0, n); axB1.set_ylim(0, 1); axB1.set_xticks([]); axB1.set_yticks([0.5])
axB1.set_yticklabels(['Subtype'], fontsize=6.2, fontweight='bold')
for sp in axB1.spines.values(): sp.set_visible(False)
start = 0
for st in SUBTYPE_ORDER:
    cnt = (df['subtype'] == st).sum()
    axB1.text(start + cnt/2, 1.18, f'{st} (n={cnt})', ha='center', va='bottom',
              fontsize=6.3, fontweight='bold', color=SUBTYPE_COLORS[st])
    start += cnt

axB2 = fig.add_subplot(gsB[1])
tmb_vals = np.log10(df['mut_rate'].fillna(df['mut_rate'].median()) + 0.1)
axB2.bar(xs, tmb_vals, width=1.0, color='#526577', edgecolor='none', alpha=0.88)
axB2.set_xlim(0, n); axB2.set_xticks([]); axB2.set_yticks([0, 2])
axB2.set_ylabel('log₁₀\nTMB', fontsize=5.6, rotation=0, labelpad=14, va='center')
axB2.tick_params(axis='y', labelsize=5.2, length=2)

axB3 = fig.add_subplot(gsB[2])
leuk_col = 'leuk_frac_estimate'
lk = df[leuk_col].fillna(df[leuk_col].median()).values[None, :]
im_lk = axB3.imshow(lk, aspect='auto', cmap='YlOrRd', interpolation='nearest')
axB3.set_xticks([]); axB3.set_yticks([0]); axB3.set_yticklabels(['Leukocyte'], fontsize=5.9)
for sp in axB3.spines.values(): sp.set_visible(False)

axB4 = fig.add_subplot(gsB[3])
gis_map = {-2: '#2166AC', -1: '#92C5DE', 0: '#EAECEF', 1: '#F4A582', 2: '#B2182B'}
gis_vals = df['CD274_gistic'].fillna(0).astype(int).values
for i, gv in enumerate(gis_vals):
    axB4.add_patch(Rectangle((i, 0), 1, 1, facecolor=gis_map.get(gv, '#EAECEF'), edgecolor='none'))
axB4.set_xlim(0, n); axB4.set_ylim(0, 1); axB4.set_xticks([]); axB4.set_yticks([0.5])
axB4.set_yticklabels(['9p24.1 CNA'], fontsize=5.9)
for sp in axB4.spines.values(): sp.set_visible(False)

axB5 = fig.add_subplot(gsB[4])
drivers = ['TP53', 'PIK3CA', 'ARID1A', 'KRAS', 'RHOA']
mut_col_id = 'patient' if 'patient' in muts.columns else muts.columns[0]
mut_gene_col = 'gene' if 'gene' in muts.columns else [c for c in muts.columns if 'gene' in c.lower()][0]
mut_val_col = 'mut' if 'mut' in muts.columns else [c for c in muts.columns if c not in (mut_col_id, mut_gene_col, 'subtype')][0]
mut_piv = muts.pivot_table(index=mut_gene_col, columns=mut_col_id, values=mut_val_col, aggfunc='max')
mut_mat = np.zeros((len(drivers), n))
for gi, g in enumerate(drivers):
    if g in mut_piv.index:
        for pi, pat in enumerate(df['patient']):
            if pat in mut_piv.columns:
                v = mut_piv.loc[g, pat]
                mut_mat[gi, pi] = 1 if (pd.notna(v) and v not in (0, '0', False, 'WT', 'wt')) else 0
cmap_mut = LinearSegmentedColormap.from_list('mut', ['#F1F3F5', '#8B1E3F'])
axB5.imshow(mut_mat, aspect='auto', cmap=cmap_mut, vmin=0, vmax=1, interpolation='nearest')
axB5.set_xticks([]); axB5.set_yticks(range(len(drivers)))
axB5.set_yticklabels(drivers, fontsize=5.6, fontweight='bold')
for sp in axB5.spines.values(): sp.set_visible(False)

axB6 = fig.add_subplot(gsB[5])
ck_genes = ['CD274','PDCD1LG2','IFNG','STAT1','CXCL9','CXCL10','PDCD1','CTLA4','LAG3','TIGIT','HAVCR2','IDO1','GZMB','PRF1']
ck_cols = [f'expr_{g}' for g in ck_genes if f'expr_{g}' in df.columns]
ck_labels = [c.replace('expr_','') for c in ck_cols]
ck_mat = df[ck_cols].copy()
ck_z = ((ck_mat - ck_mat.mean()) / (ck_mat.std() + 1e-8)).clip(-2.2, 2.2).T.values
im = axB6.imshow(ck_z, aspect='auto', cmap='RdBu_r', vmin=-2.2, vmax=2.2, interpolation='nearest')
axB6.set_xticks([]); axB6.set_yticks(range(len(ck_labels)))
axB6.set_yticklabels(ck_labels, fontsize=5.5)
axB6.set_xlabel(f'TCGA-STAD primary tumours (n = {n}, ordered by subtype and CD274 expression)', fontsize=6.4, labelpad=3)
for sp in axB6.spines.values(): sp.set_visible(False)

cum = 0
for st in SUBTYPE_ORDER[:-1]:
    cum += (df['subtype'] == st).sum()
    for ax_sub in [axB1, axB2, axB3, axB4, axB5, axB6]:
        ax_sub.axvline(cum - 0.5, color='#222222', lw=0.72, alpha=0.85)

# Clean side colourbar for B6 + compact CNA legend below B6 edge
cax = fig.add_axes([0.962, 0.445, 0.011, 0.11])
cb = plt.colorbar(im, cax=cax)
cb.set_label('Expr z', fontsize=5.6); cb.ax.tick_params(labelsize=5.0)

# Compact legend strip for 9p24.1 CNA right next to B4
ax_cna_leg = fig.add_axes([0.958, 0.595, 0.04, 0.045]); ax_cna_leg.axis('off')
for idx, (lbl, col) in enumerate([('Del','#2166AC'),('Loss','#92C5DE'),('Neu','#EAECEF'),('Gain','#F4A582'),('Amp','#B2182B')]):
    yy = 0.85 - idx*0.21
    ax_cna_leg.add_patch(Rectangle((0, yy), 0.25, 0.14, facecolor=col, edgecolor='#666', lw=0.25))
    ax_cna_leg.text(0.35, yy+0.07, lbl, fontsize=4.2, va='center', ha='left')

# ==================== Panels C, D, E: Collision-Free Rainclouds w/ Significance Brackets ====================
def plot_rc_panel(ax, tag, col_name, ylabel, show_gs_note=False):
    add_panel_tag(ax, tag, x=-0.16, y=1.08)
    subtle_grid(ax, 'y')
    vals_list = [df.loc[df['subtype']==s, col_name].dropna().values for s in SUBTYPE_ORDER]
    draw_raincloud(ax, vals_list, range(4), [SUBTYPE_COLORS[s] for s in SUBTYPE_ORDER])
    kw = stats.kruskal(*vals_list)
    ebv_v = vals_list[0]
    ymax = max(v.max() for v in vals_list)
    yrng = ymax - min(v.min() for v in vals_list)
    # Place clean stepped significance brackets vs EBV strictly ABOVE all data points
    cur_y = ymax + yrng * 0.05
    step = yrng * 0.09
    for i in [1, 2, 3]:
        p = stats.mannwhitneyu(ebv_v, vals_list[i]).pvalue
        st = p_star(p)
        if st:
            add_sig_bracket(ax, 0, i, cur_y, yrng*0.025, st, fontsize=6.8)
            cur_y += step
    ax.set_ylim(min(v.min() for v in vals_list) - yrng*0.07, cur_y + yrng*0.06)
    ax.set_xlim(-0.52, 3.60)
    ax.set_xticks(range(4)); ax.set_xticklabels(SUBTYPE_ORDER, fontweight='bold')
    ax.set_ylabel(ylabel)
    # Clean KW omnibus annotation ABOVE the plot frame (ZERO data collision!)
    note = f'Kruskal–Wallis {fmt_p(kw.pvalue)}'
    if show_gs_note:
        note += f'  (EBV {np.median(ebv_v):.3f} vs GS {np.median(vals_list[3]):.3f})'
    ax.text(0.5, 1.015, note, transform=ax.transAxes, ha='center', va='bottom', fontsize=5.3, color='#333333')

plot_rc_panel(fig.add_subplot(gs[2, 0]), 'C', 'leuk_frac_estimate', 'Leukocyte fraction', show_gs_note=True)
plot_rc_panel(fig.add_subplot(gs[2, 1]), 'D', 'ifn', 'IFN-γ score')
plot_rc_panel(fig.add_subplot(gs[2, 2]), 'E', 'mcp_CD8_T_cells', 'CD8+ T score (MCP)')

# ==================== Panel F: Expression PCA (clean top legend outside data) ====================
axF = fig.add_subplot(gs[3, 0:2])
add_panel_tag(axF, 'F', x=-0.06, y=1.08)
subtle_grid(axF, 'both')
p_id = 'patient' if 'patient' in pca_df.columns else pca_df.columns[0]
pca_df['patient'] = pca_df[p_id].astype(str).str[:12]
pm = pca_df.drop(columns=['subtype'], errors='ignore').merge(df[['patient','subtype']], on='patient', how='inner')
for st in SUBTYPE_ORDER:
    sub = pm[pm['subtype']==st]
    x, y = sub['PC1'].values, sub['PC2'].values
    axF.scatter(x, y, s=16, color=SUBTYPE_COLORS[st], alpha=0.72, edgecolors='white', lw=0.25, label=f'{st} (n={len(sub)})', zorder=3)
    if len(x) >= 5:
        cov = np.cov(x, y)
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]; vals, vecs = vals[order], vecs[:, order]
        theta = np.degrees(np.arctan2(*vecs[:,0][::-1]))
        w, h = 2 * np.sqrt(3.219 * vals)
        axF.add_patch(Ellipse((x.mean(), y.mean()), w, h, angle=theta,
                              facecolor=SUBTYPE_COLORS[st], edgecolor='none', alpha=0.09, zorder=1))
        axF.add_patch(Ellipse((x.mean(), y.mean()), w, h, angle=theta,
                              facecolor='none', edgecolor=SUBTYPE_COLORS[st], lw=1.1, ls=SUBTYPE_LS[st], zorder=2))
axF.set_xlabel('Expression PC1')
axF.set_ylabel('Expression PC2')
# Legend cleanly placed ABOVE axes frame (zero point overlap)
axF.legend(frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.01), handletextpad=0.35, columnspacing=1.2)

# ==================== Panel G: Viral Reads ROC (Zero Diagonal Overlap!) ====================
axG = fig.add_subplot(gs[3, 2])
add_panel_tag(axG, 'G', x=-0.16, y=1.08)
subtle_grid(axG, 'both')
y_true = (df['subtype'] == 'EBV').astype(int).values
y_score = df['ebv_reads_max'].fillna(0).values
fpr, tpr, _ = roc_curve(y_true, y_score)
roc_auc = auc(fpr, tpr)
axG.plot(fpr, tpr, color='#0B775E', lw=2.2, label=f'Viral reads (AUC = {roc_auc:.3f})', zorder=4)
axG.plot([0,1], [0,1], color='#AAAAAA', ls='--', lw=0.85, zorder=2)
axG.fill_between(fpr, tpr, alpha=0.11, color='#0B775E', zorder=1)
axG.set_xlabel('1 − Specificity')
axG.set_ylabel('Sensitivity')
axG.set_xlim(-0.03, 1.03); axG.set_ylim(-0.03, 1.06)
# Put BOTH legend and κ box neatly inside bottom-right blank triangle (well clear of diagonal!)
axG.text(0.96, 0.08, f'Viral reads: AUC = {roc_auc:.3f}\nNature 2014 vs cBioPortal:\nκ = 1.00 (295/295)',
         transform=axG.transAxes, ha='right', va='bottom', fontsize=5.3, color='#1F2933', linespacing=1.35,
         bbox=dict(boxstyle='round,pad=0.32', fc='white', ec='#C9D3D0', lw=0.7), zorder=5)

save_fig(fig, os.path.join(OUT, 'Figure1_cohort_multiomics'))
