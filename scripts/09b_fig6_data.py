import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = r'D:\zcode\科研综合\ebvgc-tme'
DATA = os.path.join(ROOT, 'v2_cns', 'data')

df = pd.read_csv(os.path.join(DATA, 'master_integrated_v2.csv'))
acrg = pd.read_csv(os.path.join(DATA, 'acrg_scores_v2.csv'))

# 1. Cross-cohort gene-level Spearman rho with CD274 (TCGA vs ACRG)
shared_genes = ['PDCD1LG2','IFNG','STAT1','CXCL9','CXCL10','CXCL11','PDCD1','CTLA4','LAG3',
                'TIGIT','HAVCR2','TOX','TCF7','CD8A','GZMB','PRF1','CXCL13','IDO1','JAK2']
rows = []
for g in shared_genes:
    tc = f'expr_{g}'
    if tc in df.columns and g in acrg.columns:
        s1 = df[['expr_CD274', tc]].dropna()
        s2 = acrg[['CD274', g]].dropna()
        r1, p1 = stats.spearmanr(s1['expr_CD274'], s1[tc])
        r2, p2 = stats.spearmanr(s2['CD274'], s2[g])
        rows.append({'gene': g, 'tcga_rho': float(r1), 'tcga_p': float(p1), 'tcga_n': len(s1),
                     'acrg_rho': float(r2), 'acrg_p': float(p2), 'acrg_n': len(s2)})
cc_df = pd.DataFrame(rows)
cc_df.to_csv(os.path.join(DATA, 'fig6_cross_cohort_cd274_cor.csv'), index=False)
r_conc, p_conc = stats.pearsonr(cc_df['tcga_rho'], cc_df['acrg_rho'])
print(f'1. Cross-cohort gene-level CD274 rho concordance: {len(cc_df)} genes, Pearson r={r_conc:.3f}, p={p_conc:.2e}')
print(cc_df.sort_values('tcga_rho', ascending=False).head(8).to_string(index=False))

# 2. Check CIBERSORT columns matched
cb = pd.read_csv(os.path.join(DATA, 'cibersort_stad_matched.csv'))
cb_m = df[['patient','subtype']].merge(cb, on='patient', how='inner')
print('\n2. CIBERSORT cols:', [c for c in cb.columns if c!='patient'][:15])

# 3. 2D 9p24.1 GISTIC x IFNG tertile median CD274 table
df2 = df.dropna(subset=['CD274_gistic', 'expr_IFNG', 'expr_CD274']).copy()
def g_bin(v):
    if v <= -1: return 'Loss/Del\n(-2 / -1)'
    if v == 0:  return 'Neutral\n(0)'
    return 'Gain/Amp\n(+1 / +2)'
df2['gistic_bin'] = df2['CD274_gistic'].apply(g_bin)
df2['ifng_tert'] = pd.qcut(df2['expr_IFNG'], 3, labels=['Low', 'Mid', 'High'])
mat_med = df2.pivot_table(index='gistic_bin', columns='ifng_tert', values='expr_CD274', aggfunc='median', observed=False)
mat_n = df2.pivot_table(index='gistic_bin', columns='ifng_tert', values='expr_CD274', aggfunc='count', observed=False)
print('\n3. 2D 9p24.1 x IFNG median CD274:')
print(mat_med.round(2))
print('Counts:')
print(mat_n)
mat_med.to_csv(os.path.join(DATA, 'fig6_2d_pdl1_median.csv'))
mat_n.to_csv(os.path.join(DATA, 'fig6_2d_pdl1_count.csv'))

# 4. Within-EBV+ heterogeneity check (n=24)
ebv = df[df['subtype']=='EBV'].sort_values('expr_CD274', ascending=False)
print(f'\n4. EBV+ patients n={len(ebv)}, ecotypes: {ebv["ecotype"].value_counts().to_dict()}, gistic: {ebv["CD274_gistic"].value_counts().to_dict()}')

# 5. Cross-tool concordance with 1000-bootstrap 95% CI and exact p for Fig 3F
mcp_cb_pairs = [
    ('mcp_CD8_T_cells', 'cb_T.cells.CD8', 'CD8+ T cells'),
    ('mcp_B_lineage', 'cb_B.cells.memory', 'Memory B cells'),
    ('mcp_Monocytic_lineage', 'cb_Macrophages.M1', 'Macrophages M1'),
    ('mcp_Monocytic_lineage', 'cb_Macrophages.M2', 'Macrophages M2'),
    ('mcp_B_lineage', 'cb_Plasma.cells', 'Plasma cells'),
]
rng = np.random.default_rng(42)
conc_rows = []
for mc, cc, lbl in mcp_cb_pairs:
    sub = df[[mc, cc]].dropna()
    arr = sub.values
    r0, p0 = stats.spearmanr(arr[:,0], arr[:,1])
    boots = [stats.spearmanr(arr[i:=rng.integers(0,len(arr),len(arr)),0], arr[i,1])[0] for _ in range(1000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    conc_rows.append({'comparison': lbl, 'rho': float(r0), 'ci_lo': float(lo), 'ci_hi': float(hi), 'p': float(p0), 'n': len(sub)})
pd.DataFrame(conc_rows).to_csv(os.path.join(DATA, 'cross_tool_concordance_ci_v2.csv'), index=False)
print('\n5. Cross-tool concordance w/ 95% CI:')
print(pd.DataFrame(conc_rows).to_string(index=False))

# 6. Pairwise EBV vs subtypes for Fig 1C-E & Fig 6D
for col in ['leuk_frac_estimate', 'ifn', 'mcp_CD8_T_cells']:
    if col in df.columns:
        ebv_v = df.loc[df['subtype']=='EBV', col].dropna()
        ps = {s: float(stats.mannwhitneyu(ebv_v, df.loc[df['subtype']==s, col].dropna()).pvalue) for s in ['MSI','CIN','GS']}
        print(f'   EBV vs others ({col}): {ps}')

# 7. Exact ACRG T25-CD274, IFNG-CD274 stats
acrg_rep = pd.read_csv(os.path.join(DATA, 'acrg_replication_v2.csv'))
print('\n7. ACRG key stats:')
print(acrg_rep.to_string(index=False))
