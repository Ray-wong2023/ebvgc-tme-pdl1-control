import os, sys
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
from statsmodels.duration.hazard_regression import PHReg

sys.path.insert(0, os.path.dirname(__file__))
from cns_theme import (
    apply_cns_style, add_panel_tag, add_sig_bracket, fmt_p, p_star, subtle_grid, save_fig,
    SUBTYPE_ORDER, SUBTYPE_COLORS, SUBTYPE_LS, ECOTYPE_ORDER, ECOTYPE_COLORS
)

apply_cns_style()
ROOT = r'D:\zcode\科研综合\ebvgc-tme'
DATA = os.path.join(ROOT, 'v2_cns', 'data')
OUT = os.path.join(ROOT, 'v2_cns', 'figures')
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(os.path.join(DATA, 'master_integrated_v2.csv'))
m4 = pd.read_csv(os.path.join(ROOT, 'output', 'stage3_survival', 'M4_incremental.csv'))
m2b = pd.read_csv(os.path.join(ROOT, 'output', 'stage3_survival', 'M2b_state_survival_maineffect.csv'))

def km_curve(times, events):
    t = np.asarray(times, dtype=float); e = np.asarray(events, dtype=float)
    ok = np.isfinite(t) & np.isfinite(e); t, e = t[ok], e[ok]
    uniq = np.sort(np.unique(t[e==1]))
    xs = [0.0]; ys = [1.0]; s = 1.0
    for u in uniq:
        n_risk = np.sum(t >= u); d = np.sum((t == u) & (e == 1))
        if n_risk > 0: s *= (1.0 - d / n_risk)
        xs.append(u); ys.append(s)
    return np.array(xs), np.array(ys)

def logrank_k(df_sub, group_col, time_col, event_col):
    sub = df_sub[[group_col, time_col, event_col]].dropna()
    groups = sorted(sub[group_col].unique())
    t_ev = np.sort(sub.loc[sub[event_col]==1, time_col].unique())
    O = np.zeros(len(groups)); E = np.zeros(len(groups))
    for u in t_ev:
        at_risk = [np.sum((sub[group_col]==g) & (sub[time_col]>=u)) for g in groups]
        obs = [np.sum((sub[group_col]==g) & (sub[time_col]==u) & (sub[event_col]==1)) for g in groups]
        n_tot = sum(at_risk); d_tot = sum(obs)
        if n_tot > 0:
            for i in range(len(groups)):
                O[i] += obs[i]; E[i] += d_tot * at_risk[i] / n_tot
    chi2 = np.sum((O - E)**2 / np.maximum(E, 1e-8))
    return chi2, stats.chi2.sf(chi2, df=max(len(groups)-1, 1))

fig = plt.figure(figsize=(8.2, 9.5))
gs = gridspec.GridSpec(3, 3, figure=fig, height_ratios=[1.40, 1.72, 1.44],
                       hspace=0.52, wspace=0.58, left=0.09, right=0.96, top=0.94, bottom=0.06)

# ==================== Panel A: CNS-Grade Paired Dumbbell Optimism-Gap Plot w/ LRT * Stars ====================
axA = fig.add_subplot(gs[0, 0:2])
add_panel_tag(axA, 'A', x=-0.10, y=1.10)
subtle_grid(axA, 'x')
names_m = ['Base\n+Type+State', 'Base\n+Type', 'Clinical\nBase']
cv_vals = [float(m4['cindex_cv5'].iloc[2]), float(m4['cindex_cv5'].iloc[1]), float(m4['cindex_cv5'].iloc[0])]
app_vals = [float(m4['cindex_apparent'].iloc[2]), float(m4['cindex_apparent'].iloc[1]), float(m4['cindex_apparent'].iloc[0])]
cv_cols = ['#0B775E', '#7A8B99', '#4E79A7']
lrt_p_bt = float(m4['lrt_p'].iloc[1])   # base vs base+type (0.0143 -> *)
lrt_p_ts = float(m4['lrt_p'].iloc[2])   # base+type vs base+type+state (1.000 -> ns)

ys_a = np.arange(3)
for i in range(3):
    if i % 2 == 0:
        axA.axhspan(i - 0.36, i + 0.36, color='#F5F7F9', zorder=0)
    cv, ap, col = cv_vals[i], app_vals[i], cv_cols[i]
    # Shaded optimism / overfitting gap bar connecting CV5 <-> Apparent
    axA.plot([cv, ap], [i, i], color='#D97706', lw=5.5, alpha=0.28, solid_capstyle='round', zorder=2)
    axA.plot([cv, ap], [i, i], color='#B45309', lw=1.2, ls='-', zorder=3)
    # CV5 endpoint (solid circle) & Apparent endpoint (hollow diamond)
    axA.scatter([cv], [i], s=78, color=col, edgecolors='white', lw=1.0, zorder=5,
                label='5-fold CV C-index' if i==0 else None)
    axA.scatter([ap], [i], s=66, marker='D', facecolor='#F59E0B', edgecolor='#1A1A1A', lw=0.85, zorder=5,
                label='Apparent (training)' if i==0 else None)
    # Crisp numeric labels + gap delta
    axA.text(cv - 0.016, i, f'{cv:.3f}', ha='right', va='center', fontsize=6.4, fontweight='bold', color=col)
    axA.text(ap + 0.016, i, f'{ap:.3f}', ha='left', va='center', fontsize=6.0, fontweight='bold', color='#92400E')
    gap_v = ap - cv
    axA.text((cv + ap)/2, i + 0.21, f'gap {gap_v:.3f}', ha='center', va='bottom', fontsize=5.2, fontweight='bold', color='#92400E')

# Vertical LRT & CV significance brackets on the right side (ZERO overlap!)
def add_v_bracket(ax, x, y1, y2, w, label, color='#1A1A1A', fs=6.2):
    ax.plot([x, x+w, x+w, x], [y1, y1, y2, y2], color=color, lw=0.85, clip_on=False)
    ax.text(x+w+0.012, (y1+y2)/2, label, ha='left', va='center', fontsize=fs, fontweight='bold', color=color, clip_on=False)

add_v_bracket(axA, 1.075, 1.05, 1.95, 0.016, f'LRT {p_star(lrt_p_bt)}', color='#B2182B', fs=6.5)
add_v_bracket(axA, 1.075, 0.05, 0.95, 0.016, f'LRT ns', color='#555555', fs=5.8)
add_v_bracket(axA, 1.195, 0.0, 2.0, 0.016, 'ΔC = +0.015\n(ns)', color='#0B775E', fs=5.8)

axA.axvline(0.50, color='#888888', ls='--', lw=0.9, label='Random (0.500)', zorder=1)
axA.set_yticks(ys_a); axA.set_yticklabels(names_m, fontsize=6.8, fontweight='bold')
axA.set_xlim(0.46, 1.33); axA.set_ylim(-0.52, 2.55)
axA.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
axA.set_xlabel('Concordance index (C-index)', fontweight='bold')
axA.legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.45, 1.02), fontsize=5.9, handletextpad=0.3, columnspacing=1.0)

# ==================== Panel B: 108-Programme Cox Main-Effect Waterfall (Clipped Outlier Note!) ====================
axB = fig.add_subplot(gs[0, 2])
add_panel_tag(axB, 'B', x=-0.22, y=1.08)
subtle_grid(axB, 'y')
hr_col = [c for c in m2b.columns if 'hr' in c.lower()][0]
fdr_col = [c for c in m2b.columns if 'fdr' in c.lower() or 'padj' in c.lower()][0]
m2b_s = m2b.sort_values(hr_col).reset_index(drop=True)
raw_loghr = np.log2(m2b_s[hr_col].clip(lower=1e-6))
# Clip extreme sparse-event left tail at -3.5 and mark honestly with arrow
clipped = raw_loghr.clip(-3.5, 2.5)
n_clip = int((raw_loghr < -3.5).sum())
axB.bar(range(len(m2b_s)), clipped, width=1.0, color='#6D8299', edgecolor='none', alpha=0.88, zorder=3)
axB.axhline(0, color='#222222', lw=0.75, zorder=2)
axB.set_ylim(-4.0, 2.6)
axB.set_xlabel('108 state programmes (ranked)')
axB.set_ylabel('log₂(Hazard ratio, OS)')
axB.text(0.5, 1.015, '0/108 significant (BH-FDR < 0.05)', transform=axB.transAxes, ha='center', va='bottom', fontsize=5.2, color='#B2182B', fontweight='bold')
if n_clip > 0:
    axB.annotate(f'{n_clip} sparse\n(<−3.5)', xy=(1.5, -3.5), xytext=(22, -3.35),
                 fontsize=4.6, color='#555555', va='center',
                 arrowprops=dict(arrowstyle='->', color='#555555', lw=0.6))

# ==================== Panel C: KM OS by Ecotype w/ Collision-Free Risk Table ====================
gsC = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], height_ratios=[3.0, 1.25], hspace=0.22)
axC = fig.add_subplot(gsC[0]); axCt = fig.add_subplot(gsC[1])
add_panel_tag(axC, 'C', x=-0.22, y=1.08)
subtle_grid(axC, 'y')
for ec in ECOTYPE_ORDER:
    sub = df[df['ecotype']==ec]
    xs, ys = km_curve(sub['os_time'], sub['os_event'])
    axC.step(xs/365.25, ys, where='post', color=ECOTYPE_COLORS[ec], lw=1.55, label=f'{ec} (n={len(sub)})', zorder=3)
_, p_ec = logrank_k(df, 'ecotype', 'os_time', 'os_event')
axC.set_ylim(-0.02, 1.05); axC.set_xlim(-0.2, 8.6)
axC.set_ylabel('Overall survival prob.')
axC.set_xticks([])
axC.legend(frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.005), fontsize=4.8, handlelength=1.1, columnspacing=0.6)
axC.text(0.96, 0.94, f'Log-rank\n{fmt_p(p_ec)}', transform=axC.transAxes, ha='right', va='top', fontsize=5.0,
         bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#DDE1E6', lw=0.5))
ticks_yr = [0, 2, 4, 6, 8]
for ri, ec in enumerate(ECOTYPE_ORDER):
    sub = df[df['ecotype']==ec]
    for ty in ticks_yr:
        nr = int(((sub['os_time']/365.25) >= ty).sum())
        axCt.text(ty, len(ECOTYPE_ORDER)-1-ri, str(nr), ha='center', va='center', fontsize=5.0, color=ECOTYPE_COLORS[ec], fontweight='bold')
axCt.set_xlim(-0.9, 8.6); axCt.set_ylim(-0.6, len(ECOTYPE_ORDER)-0.4)
axCt.set_xticks(ticks_yr); axCt.set_xlabel('Time (years)', fontsize=6.4)
axCt.set_yticks(range(len(ECOTYPE_ORDER))); axCt.set_yticklabels(ECOTYPE_ORDER[::-1], fontsize=5.1, fontweight='bold')
for sp in ['top','right','left']: axCt.spines[sp].set_visible(False)
axCt.tick_params(axis='y', length=0, pad=4)

# ==================== Panel D: KM DSS by Subtype w/ Collision-Free Risk Table ====================
gsD = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1], height_ratios=[3.0, 1.25], hspace=0.22)
axD = fig.add_subplot(gsD[0]); axDt = fig.add_subplot(gsD[1])
add_panel_tag(axD, 'D', x=-0.22, y=1.08)
subtle_grid(axD, 'y')
for st in SUBTYPE_ORDER:
    sub = df[df['subtype']==st].dropna(subset=['DSS.time','DSS'])
    xs, ys = km_curve(sub['DSS.time'], sub['DSS'])
    axD.step(xs/365.25, ys, where='post', color=SUBTYPE_COLORS[st], ls=SUBTYPE_LS[st], lw=1.55, label=f'{st} (n={len(sub)})', zorder=3)
_, p_dss = logrank_k(df, 'subtype', 'DSS.time', 'DSS')
axD.set_ylim(-0.02, 1.05); axD.set_xlim(-0.2, 8.6)
axD.set_ylabel('Disease-specific survival')
axD.set_xticks([])
axD.legend(frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.005), fontsize=4.8, handlelength=1.2, columnspacing=0.6)
axD.text(0.96, 0.94, f'Log-rank\n{fmt_p(p_dss)}', transform=axD.transAxes, ha='right', va='top', fontsize=5.0,
         bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#DDE1E6', lw=0.5))
for ri, st in enumerate(SUBTYPE_ORDER):
    sub = df[df['subtype']==st].dropna(subset=['DSS.time','DSS'])
    for ty in ticks_yr:
        nr = int(((sub['DSS.time']/365.25) >= ty).sum())
        axDt.text(ty, len(SUBTYPE_ORDER)-1-ri, str(nr), ha='center', va='center', fontsize=5.0, color=SUBTYPE_COLORS[st], fontweight='bold')
axDt.set_xlim(-0.9, 8.6); axDt.set_ylim(-0.6, len(SUBTYPE_ORDER)-0.4)
axDt.set_xticks(ticks_yr); axDt.set_xlabel('Time (years)', fontsize=6.4)
axDt.set_yticks(range(len(SUBTYPE_ORDER))); axDt.set_yticklabels(SUBTYPE_ORDER[::-1], fontsize=5.1, fontweight='bold')
for sp in ['top','right','left']: axDt.spines[sp].set_visible(False)
axDt.tick_params(axis='y', length=0, pad=4)

# ==================== Panel E: Multivariable Cox Forest w/ Clean Right Tabular HR Column ====================
axE = fig.add_subplot(gs[1, 2])
add_panel_tag(axE, 'E', x=-0.30, y=1.08)
cox_df = df[['os_time','os_event','stage_num','age','sex','purity','is_ebv','T25_gsva','expr_CD274']].copy()
cox_df['is_male'] = cox_df['sex'].astype(str).str.upper().str.startswith('M').astype(float)
for c in ['age','purity','T25_gsva','expr_CD274']:
    cox_df[c] = (cox_df[c] - cox_df[c].mean()) / (cox_df[c].std() + 1e-8)
cox_df = cox_df.dropna()
exog = cox_df[['stage_num','age','is_male','purity','is_ebv','T25_gsva','expr_CD274']]
mod = PHReg(cox_df['os_time'].values, exog.values, status=cox_df['os_event'].values).fit()
beta = mod.params; se = mod.bse; pvals = mod.pvalues
hrs = np.exp(beta); lo = np.exp(beta - 1.96*se); hi = np.exp(beta + 1.96*se)
terms = ['Stage (I–IV)', 'Age (z)', 'Male sex', 'Purity (z)', 'EBV status', 'T25 (z)', 'CD274 (z)']
pd.DataFrame({'term':terms,'HR':hrs,'CI_lo':lo,'CI_hi':hi,'p':pvals}).to_csv(os.path.join(DATA, 'multivariable_cox_os_v2.csv'), index=False)

ysE = np.arange(len(terms))[::-1]
for i, yv in enumerate(ysE):
    if i % 2 == 0:
        axE.axhspan(yv-0.44, yv+0.44, color='#F5F7F9', zorder=0)
for yv, hr, l, h, p in zip(ysE, hrs, lo, hi, pvals):
    col = '#B2182B' if p < 0.05 else '#5A6B7C'
    axE.plot([l, h], [yv, yv], color=col, lw=1.7, zorder=2)
    axE.scatter([hr], [yv], color=col, s=28, edgecolors='white', lw=0.4, zorder=4)
    st = p_star(p) or 'ns'
    axE.text(4.0, yv, f'{hr:.2f} {st}', va='center', ha='left', fontsize=4.9, color=col, fontweight='bold' if st!='ns' else 'normal')
axE.axvline(1.0, color='#333333', ls='--', lw=0.75, zorder=1)
axE.set_xscale('log')
axE.set_xlim(0.30, 10.5)
axE.set_xticks([0.5, 1.0, 2.0, 4.0]); axE.set_xticklabels(['0.5','1.0','2.0','4.0'])
axE.xaxis.set_minor_locator(plt.NullLocator())
axE.set_yticks(ysE); axE.set_yticklabels(terms, fontsize=5.3)
axE.set_xlabel('Hazard ratio (OS, 95% CI)')
axE.text(0.5, 1.015, 'Multivariable Cox (n = 247)', transform=axE.transAxes, ha='center', va='bottom', fontsize=5.1, color='#444444')

# ==================== Panel F: Analytical Schoenfeld Power Contours ====================
axF = fig.add_subplot(gs[2, 0:2])
add_panel_tag(axF, 'F', x=-0.09, y=1.08)
ns = np.linspace(20, 400, 140); hrs_g = np.linspace(1.15, 3.0, 140)
N, H = np.meshgrid(ns, hrs_g)
event_rate = float(df['os_event'].mean())
power = stats.norm.cdf(np.log(H) * np.sqrt(N * event_rate) / 2.0 - 1.96)
imF = axF.contourf(N, H, power, levels=np.linspace(0, 1, 11), cmap='YlGnBu')
cs = axF.contour(N, H, power, levels=[0.5, 0.7, 0.8, 0.9], colors=['#FFFFFF','#FFFFFF','#111111','#111111'], linewidths=[0.8,0.8,1.3,1.0])
axF.clabel(cs, fmt=lambda v: f'{int(v*100)}%', fontsize=5.4)
axF.axvline(24, color='#D55E00', ls='--', lw=1.35)
axF.text(30, 2.86, 'EBV+ subgroup\n(n = 24)', color='#D55E00', fontsize=5.5, fontweight='bold', va='top',
         bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='#D55E00', lw=0.45, alpha=0.88))
axF.axvline(262, color='#0B775E', ls='--', lw=1.35)
axF.text(268, 1.32, 'Full TCGA\n(n = 262)', color='#0B775E', fontsize=5.5, fontweight='bold', va='bottom',
         bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='#0B775E', lw=0.45, alpha=0.88))
axF.set_xlabel('Sample size (n)')
axF.set_ylabel('Hazard ratio (HR)')
cbF = plt.colorbar(imF, ax=axF, fraction=0.025, pad=0.02)
cbF.set_label('Power', fontsize=5.4); cbF.ax.tick_params(labelsize=4.9)

# ==================== Panel G: Verdict Matrix ====================
axG = fig.add_subplot(gs[2, 2])
add_panel_tag(axG, 'G', x=-0.26, y=1.08)
rows_g = ['H1: State>Lk', 'Thorsson 160', 'Ecotypes', 'H2a: T25-PDL1', 'H2b: EBV-sp.', 'H3: Int. OS', 'M4: ΔC>0.05']
cols_g = ['TCGA', 'ACRG', 'GSE51575', 'scRNA']
mat_g = np.array([
    [ 2,  1,  1,  1],
    [ 2, -1, -1, -1],
    [ 2, -1, -1,  1],
    [ 2,  2,  1,  1],
    [ 0, -1,  0, -1],
    [-1, -1, -1, -1],
    [ 0, -1, -1, -1],
])
cmap_g = {2: '#0B775E', 1: '#E69F00', 0: '#B2182B', -1: '#E3E6EA'}
tmap_g = {2: 'PASS', 1: 'PART', 0: 'NULL', -1: 'N/A'}
for i in range(len(rows_g)):
    for j in range(len(cols_g)):
        v = mat_g[i, j]
        axG.add_patch(Rectangle((j-0.46, i-0.44), 0.92, 0.88, facecolor=cmap_g[v], edgecolor='white', lw=1.0))
        axG.text(j, i, tmap_g[v], ha='center', va='center', fontsize=4.6, fontweight='bold', color='white' if v in (2,0) else '#2D3748')
axG.set_xlim(-0.5, len(cols_g)-0.5); axG.set_ylim(len(rows_g)-0.5, -0.5)
axG.set_xticks(range(len(cols_g))); axG.set_xticklabels(cols_g, fontsize=5.2, rotation=26, ha='right', fontweight='bold')
axG.set_yticks(range(len(rows_g))); axG.set_yticklabels(rows_g, fontsize=5.1)
for sp in axG.spines.values(): sp.set_visible(False)
axG.tick_params(length=0)

save_fig(fig, os.path.join(OUT, 'Figure5_survival_power'))
