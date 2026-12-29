import os, sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle, PathPatch, Patch
from matplotlib.path import Path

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
m1 = pd.read_csv(os.path.join(ROOT, 'output', 'stage3_survival', 'M1_state_subtype_gsva.csv'))
gsva_raw = pd.read_csv(os.path.join(ROOT, 'output', 'stage2_bayesprism', 'state_gsva_scores.csv'), index_col=0)
gsva = gsva_raw.T.copy() if gsva_raw.shape[0] < gsva_raw.shape[1] else gsva_raw.copy()
gsva.index = [s[:12] for s in gsva.index]
gsva = gsva[~gsva.index.duplicated(keep='first')]
thor = pd.read_csv(os.path.join(DATA, 'thorsson160_ebv_adjusted.csv'))
conc = pd.read_csv(os.path.join(DATA, 'cross_tool_concordance_ci_v2.csv'))

df['eco_rank'] = df['ecotype'].map({e:i for i,e in enumerate(ECOTYPE_ORDER)})
df = df.sort_values(['eco_rank', 'T25_gsva'], ascending=[True, True]).reset_index(drop=True)
gsva_ord = gsva.reindex(df['patient'].values)

fig = plt.figure(figsize=(8.0, 9.4))
gs = gridspec.GridSpec(3, 3, figure=fig, height_ratios=[1.88, 1.56, 1.36],
                       hspace=0.48, wspace=0.50, left=0.09, right=0.96, top=0.95, bottom=0.06)

# ==================== Panel A: Hero Ecotype Clustered Heatmap ====================
gsA = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[0, 0:2], height_ratios=[0.24, 0.22, 1.72], hspace=0.06)
axA1 = fig.add_subplot(gsA[0]); axA2 = fig.add_subplot(gsA[1]); axA3 = fig.add_subplot(gsA[2])
add_panel_tag(axA1, 'A', x=-0.09, y=1.38)
n = len(df)
for i, ec in enumerate(df['ecotype']):
    axA1.add_patch(Rectangle((i, 0), 1, 1, facecolor=ECOTYPE_COLORS.get(ec, '#999'), edgecolor='none'))
axA1.set_xlim(0, n); axA1.set_ylim(0, 1); axA1.set_xticks([]); axA1.set_yticks([0.5]); axA1.set_yticklabels(['Ecotype'], fontsize=5.8, fontweight='bold')
for sp in axA1.spines.values(): sp.set_visible(False)
start = 0
for ec in ECOTYPE_ORDER:
    cnt = (df['ecotype']==ec).sum()
    axA1.text(start+cnt/2, 1.18, f'{ec}\n(n={cnt})', ha='center', va='bottom', fontsize=5.6, fontweight='bold', color=ECOTYPE_COLORS[ec])
    start += cnt

for i, st in enumerate(df['subtype']):
    axA2.add_patch(Rectangle((i, 0), 1, 1, facecolor=SUBTYPE_COLORS.get(st, '#999'), edgecolor='none'))
axA2.set_xlim(0, n); axA2.set_ylim(0, 1); axA2.set_xticks([]); axA2.set_yticks([0.5]); axA2.set_yticklabels(['Subtype'], fontsize=5.8)
for sp in axA2.spines.values(): sp.set_visible(False)

top_prog = gsva_ord.var(axis=0).sort_values(ascending=False).head(30).index
mat_z = ((gsva_ord[top_prog] - gsva_ord[top_prog].mean()) / (gsva_ord[top_prog].std() + 1e-8)).clip(-2.2, 2.2).T.values
imA = axA3.imshow(mat_z, aspect='auto', cmap='RdBu_r', vmin=-2.2, vmax=2.2, interpolation='nearest')
axA3.set_xticks([]); axA3.set_yticks(range(0, len(top_prog), 2)); axA3.set_yticklabels(top_prog[::2], fontsize=5.0)
axA3.set_xlabel(f'TCGA-STAD tumours (n = {n}, ordered by Ecotype EC1–EC4)')
for sp in axA3.spines.values(): sp.set_visible(False)
cum = 0
for ec in ECOTYPE_ORDER[:-1]:
    cum += (df['ecotype']==ec).sum()
    for ax_s in [axA1, axA2, axA3]:
        ax_s.axvline(cum-0.5, color='#222222', lw=0.72)
cbA = plt.colorbar(imA, ax=axA3, fraction=0.03, pad=0.02)
cbA.set_label('GSVA z', fontsize=5.5); cbA.ax.tick_params(labelsize=4.9)

# ==================== Panel B: Alluvial / Sankey ====================
axB = fig.add_subplot(gs[0, 2])
add_panel_tag(axB, 'B', x=-0.20, y=1.06)
ct = pd.crosstab(df['subtype'], df['ecotype']).reindex(index=SUBTYPE_ORDER, columns=ECOTYPE_ORDER, fill_value=0)
chi2, p_chi, _, _ = stats.chi2_contingency(ct)
tot = ct.values.sum(); gap = 0.035
ly = {}; y_cur = 1.0
for st in SUBTYPE_ORDER:
    h = ct.loc[st].sum() / tot * (1 - gap*(len(SUBTYPE_ORDER)-1))
    ly[st] = (y_cur - h, y_cur)
    axB.add_patch(Rectangle((0.0, y_cur - h), 0.14, h, facecolor=SUBTYPE_COLORS[st], edgecolor='white', lw=0.5))
    axB.text(-0.04, y_cur - h/2, f'{st}\n({ct.loc[st].sum()})', ha='right', va='center', fontsize=5.5, fontweight='bold', color=SUBTYPE_COLORS[st])
    y_cur -= (h + gap)
ry = {}; y_cur = 1.0
for ec in ECOTYPE_ORDER:
    h = ct[ec].sum() / tot * (1 - gap*(len(ECOTYPE_ORDER)-1))
    ry[ec] = (y_cur - h, y_cur)
    axB.add_patch(Rectangle((0.86, y_cur - h), 0.14, h, facecolor=ECOTYPE_COLORS[ec], edgecolor='white', lw=0.5))
    axB.text(1.04, y_cur - h/2, f'{ec}\n({ct[ec].sum()})', ha='left', va='center', fontsize=5.5, fontweight='bold', color=ECOTYPE_COLORS[ec])
    y_cur -= (h + gap)
l_off = {s: ly[s][1] for s in SUBTYPE_ORDER}
r_off = {e: ry[e][1] for e in ECOTYPE_ORDER}
for st in SUBTYPE_ORDER:
    lh = ly[st][1] - ly[st][0]; lt = ct.loc[st].sum()
    for ec in ECOTYPE_ORDER:
        cnt = ct.loc[st, ec]
        if cnt == 0: continue
        rh = ry[ec][1] - ry[ec][0]; rt = ct[ec].sum()
        h1 = lh * (cnt / lt); h2 = rh * (cnt / rt)
        y1_hi, y1_lo = l_off[st], l_off[st] - h1
        y2_hi, y2_lo = r_off[ec], r_off[ec] - h2
        l_off[st] -= h1; r_off[ec] -= h2
        verts = [(0.14, y1_hi), (0.50, y1_hi), (0.50, y2_hi), (0.86, y2_hi),
                 (0.86, y2_lo), (0.50, y2_lo), (0.50, y1_lo), (0.14, y1_lo), (0.14, y1_hi)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
                 Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
        axB.add_patch(PathPatch(Path(verts, codes), facecolor=SUBTYPE_COLORS[st], edgecolor='none', alpha=0.40))
axB.set_xlim(-0.28, 1.28); axB.set_ylim(-0.09, 1.05); axB.axis('off')
axB.text(0.5, -0.05, f'χ² = {chi2:.1f}, {fmt_p(p_chi)}', ha='center', va='center', fontsize=5.8, fontweight='bold')

# ==================== Panel C: 4-Quadrant Volcano ====================
axC = fig.add_subplot(gs[1, 0])
add_panel_tag(axC, 'C', x=-0.18, y=1.08)
subtle_grid(axC, 'both')
bcol = [c for c in m1.columns if 'beta' in c.lower() or 'est' in c.lower()][0]
fcol = [c for c in m1.columns if 'fdr' in c.lower() or 'padj' in c.lower()][0]
scol = m1.columns[0]
m1['mlog10'] = -np.log10(m1[fcol].clip(lower=1e-16))
sig_up = (m1[fcol] < 0.05) & (m1[bcol] > 0)
sig_dn = (m1[fcol] < 0.05) & (m1[bcol] < 0)
axC.axvspan(0, 0.21, color='#B2182B', alpha=0.03, zorder=0)
axC.axvspan(-0.21, 0, color='#2166AC', alpha=0.03, zorder=0)
axC.scatter(m1.loc[~(sig_up|sig_dn), bcol], m1.loc[~(sig_up|sig_dn), 'mlog10'], s=14, color='#BBBBBB', alpha=0.75, zorder=2)
axC.scatter(m1.loc[sig_up, bcol], m1.loc[sig_up, 'mlog10'], s=20, color='#B2182B', alpha=0.88, label=f'Up ({sig_up.sum()})', zorder=3)
axC.scatter(m1.loc[sig_dn, bcol], m1.loc[sig_dn, 'mlog10'], s=20, color='#2166AC', alpha=0.88, label=f'Down ({sig_dn.sum()})', zorder=3)
axC.axhline(-np.log10(0.05), color='#444444', ls='--', lw=0.7, zorder=1)
axC.axvline(0, color='#444444', ls='--', lw=0.7, zorder=1)
top_u = m1[sig_up].sort_values(bcol, ascending=False).head(4).reset_index(drop=True)
for i, r in top_u.iterrows():
    axC.annotate(str(r[scol]), xy=(r[bcol], r['mlog10']), xytext=(0.165, 12.1 - i*1.15),
                 fontsize=5.0, fontweight='bold', ha='left', va='center',
                 arrowprops=dict(arrowstyle='-', color='#888888', lw=0.45))
top_d = m1[sig_dn].sort_values(bcol, ascending=True).head(2)
for _, r in top_d.iterrows():
    axC.text(r[bcol] - 0.008, r['mlog10'], str(r[scol]), fontsize=5.0, fontweight='bold', ha='right', va='center')
axC.set_xlim(-0.20, 0.215); axC.set_ylim(-0.4, 13.4)
axC.set_xlabel('EBV β (GSVA)')
axC.set_ylabel('−log₁₀(FDR)')
axC.legend(frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.01), fontsize=5.5, handletextpad=0.25)

# ==================== Panel D: CNS-Grade Top 16 State Programmes Forest ====================
axD = fig.add_subplot(gs[1, 1])
add_panel_tag(axD, 'D', x=-0.20, y=1.08)
secol = [c for c in m1.columns if 'se' == c.lower() or 'stderr' in c.lower()][0]
top16 = m1[m1[fcol]<0.05].assign(ab=m1[bcol].abs()).sort_values('ab', ascending=False).head(16).sort_values(bcol).reset_index(drop=True)
for i in range(len(top16)):
    if i % 2 == 0:
        axD.axhspan(i-0.46, i+0.46, color='#F5F7F9', zorder=0)
# Left lineage colour strip
for i, nm in enumerate(top16[scol].astype(str)):
    lcol = '#B2182B' if nm.startswith('T') else ('#2166AC' if nm.startswith('EP') else '#888888')
    axD.add_patch(Rectangle((-0.242, i-0.38), 0.014, 0.76, facecolor=lcol, edgecolor='none', zorder=3))
axD.errorbar(top16[bcol], range(len(top16)), xerr=1.96*top16[secol], fmt='none', ecolor='#555555', elinewidth=0.95, zorder=2)
colsD = ['#B2182B' if v > 0 else '#2166AC' for v in top16[bcol]]
axD.scatter(top16[bcol], range(len(top16)), c=colsD, s=26, edgecolors='white', lw=0.35, zorder=4)
for i, r in top16.iterrows():
    axD.text(0.215, i, p_star(r[fcol]), va='center', ha='left', fontsize=5.2, color='#B2182B' if r[bcol]>0 else '#2166AC', fontweight='bold')
axD.axvline(0, color='#222222', ls='--', lw=0.75, zorder=1)
axD.set_xlim(-0.245, 0.255)
axD.set_yticks(range(len(top16))); axD.set_yticklabels(top16[scol], fontsize=5.1)
axD.set_xlabel('EBV β (95% CI)')
leg_d = [Patch(facecolor='#B2182B', label='CD8+ T'), Patch(facecolor='#2166AC', label='Epi'), Patch(facecolor='#888888', label='Fib')]
axD.legend(handles=leg_d, frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.01), fontsize=5.0, handlelength=0.8, columnspacing=0.6)

# ==================== Panel E: CNS-Grade Thorsson 160 Validation Forest (CLEAN LABELS!) ====================
axE = fig.add_subplot(gs[1, 2])
add_panel_tag(axE, 'E', x=-0.32, y=1.08)
th_top = thor[thor['fdr']<0.05].assign(ab=thor['beta_ebv'].abs()).sort_values('ab', ascending=False).head(14).sort_values('beta_ebv').reset_index(drop=True)
clean_map = {
    'Macrophages.M1': 'Macrophages M1',
    'STAT1_19272155': 'STAT1 pathway',
    'TAMsurr_score': 'TAM surrogate',
    'ICR_ACT_SCORE': 'ICR activation',
    'ICR_SCORE': 'ICR total score',
    'NHI_5gene_score': 'NHI 5-gene',
    'Cytotoxic cells': 'Cytotoxic cells',
    'T.cells.CD8': 'CD8+ T cells',
    'ICR_INHIB_SCORE': 'ICR inhibition',
    'PDL1_data': 'PD-L1 expression',
    'CD8A': 'CD8A expression',
    'CD8_PCA_16704732': 'CD8 PCA score',
    'TcClassII_score': 'Tc Class II',
    'T cells': 'Total T cells',
}
clean_labels = [clean_map.get(s, s.replace('_score_21050467','').replace('_',' '))[:16] for s in th_top['signature']]
for i in range(len(th_top)):
    if i % 2 == 0:
        axE.axhspan(i-0.46, i+0.46, color='#F5F7F9', zorder=0)
axE.errorbar(th_top['beta_ebv'], range(len(th_top)), xerr=1.96*th_top['se'], fmt='none', ecolor='#4E6E66', elinewidth=0.95, zorder=2)
axE.scatter(th_top['beta_ebv'], range(len(th_top)), c='#0B775E', s=26, edgecolors='white', lw=0.35, zorder=4)
for i, r in th_top.iterrows():
    axE.text(1.94, i, f'{r["beta_ebv"]:.2f}{p_star(r["fdr"])}', va='center', ha='left', fontsize=4.6, color='#0B775E', fontweight='bold')
axE.axvline(0, color='#222222', ls='--', lw=0.75, zorder=1)
axE.set_xlim(-0.12, 2.38)
axE.set_yticks(range(len(th_top))); axE.set_yticklabels(clean_labels, fontsize=5.0)
axE.set_xlabel('Thorsson 160 β (95% CI)')
axE.text(0.5, 1.015, '90/160 signatures FDR < 0.05 (adj.)', transform=axE.transAxes, ha='center', va='bottom', fontsize=5.0, color='#0B775E', fontweight='bold')

# ==================== Panel F: Orthogonal Concordance Lollipop w/ 95% Bootstrap CI & Stars ====================
axF = fig.add_subplot(gs[2, 0])
add_panel_tag(axF, 'F', x=-0.24, y=1.08)
subtle_grid(axF, 'x')
conc_s = conc.sort_values('rho').reset_index(drop=True)
for i in range(len(conc_s)):
    if i % 2 == 0:
        axF.axhspan(i-0.42, i+0.42, color='#F7F8FA', zorder=0)
colsF = ['#0B775E' if p < 0.05 and r >= 0.30 else ('#5E88A8' if p < 0.05 else '#9AA5B1') for r, p in zip(conc_s['rho'], conc_s['p'])]
axF.hlines(range(len(conc_s)), 0, conc_s['rho'], color=colsF, lw=1.4, alpha=0.55, zorder=1)
axF.errorbar(conc_s['rho'], range(len(conc_s)),
             xerr=[conc_s['rho']-conc_s['ci_lo'], conc_s['ci_hi']-conc_s['rho']],
             fmt='none', ecolor='#2B2B2B', elinewidth=1.0, capsize=2.0, capthick=0.8, zorder=2)
axF.scatter(conc_s['rho'], range(len(conc_s)), c=colsF, s=36, edgecolors='white', lw=0.45, zorder=4)
for i, r in conc_s.iterrows():
    st = p_star(r['p']) or 'ns'
    axF.text(r['ci_hi'] + 0.03, i, f'{r["rho"]:.2f} {st}', va='center', ha='left', fontsize=5.0,
             fontweight='bold' if st!='ns' else 'normal', color='#222222')
axF.axvline(0, color='#333333', lw=0.7, ls='--', zorder=1)
axF.set_yticks(range(len(conc_s))); axF.set_yticklabels(conc_s['comparison'], fontsize=5.6)
axF.set_xlim(-0.15, 0.96)
axF.set_xlabel('Spearman ρ (95% CI)')
axF.text(0.5, 1.015, 'MCP-counter vs CIBERSORT', transform=axF.transAxes, ha='center', va='bottom', fontsize=5.1, color='#444444')

# ==================== Panel G: Composition Control w/ 95% CI Ribbons & Outside Legend ====================
axG = fig.add_subplot(gs[2, 1:3])
add_panel_tag(axG, 'G', x=-0.07, y=1.08)
subtle_grid(axG, 'both')
for st in SUBTYPE_ORDER:
    sub = df[df['subtype']==st].dropna(subset=['leuk_frac_estimate', 'T_block_mean'])
    x, y = sub['leuk_frac_estimate'].values, sub['T_block_mean'].values
    axG.scatter(x, y, s=16, color=SUBTYPE_COLORS[st], alpha=0.68, edgecolors='white', lw=0.25, label=st, zorder=3)
    slope, intercept, _, _, _ = stats.linregress(x, y)
    xg = np.linspace(x.min(), x.max(), 50)
    yg = intercept + slope * xg
    resid = y - (intercept + slope * x)
    s_err = np.sqrt(np.sum(resid**2) / max(len(x)-2, 1))
    ci = 1.96 * s_err * np.sqrt(1/len(x) + (xg - x.mean())**2 / (np.sum((x - x.mean())**2) + 1e-12))
    axG.plot(xg, yg, color=SUBTYPE_COLORS[st], lw=1.6, zorder=4)
    axG.fill_between(xg, yg-ci, yg+ci, color=SUBTYPE_COLORS[st], alpha=0.10, zorder=2)
axG.set_xlabel('Leukocyte fraction')
axG.set_ylabel('T14–T26 score (GSVA)')
axG.set_ylim(-0.06, 0.50)
axG.legend(frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.01), fontsize=5.8, handletextpad=0.35, columnspacing=1.2)
r_all, p_all = stats.spearmanr(df['leuk_frac_estimate'].dropna(), df.loc[df['leuk_frac_estimate'].notna(), 'T_block_mean'])
axG.text(0.98, 0.04, f'Overall ρ = {r_all:.2f}, {fmt_p(p_all)}  |  EBV+ elevated at matched leukocyte level',
         transform=axG.transAxes, ha='right', va='bottom', fontsize=5.1, color='#222222',
         bbox=dict(boxstyle='round,pad=0.24', fc='white', ec='#D5D9DF', lw=0.6))

save_fig(fig, os.path.join(OUT, 'Figure3_ecotypes_programmes'))
