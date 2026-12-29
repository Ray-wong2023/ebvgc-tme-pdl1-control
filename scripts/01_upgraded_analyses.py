import os
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, roc_auc_score
from sklearn.manifold import TSNE
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import warnings
warnings.filterwarnings('ignore')

ROOT = r'D:\zcode\科研综合\ebvgc-tme'
OUT = os.path.join(ROOT, 'v2_cns', 'data')
os.makedirs(OUT, exist_ok=True)

print("1. Loading core TCGA-STAD cohort & existing stage outputs...")
cohort = pd.read_csv(os.path.join(ROOT, 'data', 'processed', 'cohort_patient.csv'))
surv = pd.read_csv(os.path.join(ROOT, 'output', 'extended', 'survival_input.csv'))
gsva_raw = pd.read_csv(os.path.join(ROOT, 'output', 'stage2_bayesprism', 'state_gsva_scores.csv'), index_col=0)
# Orient gsva: samples x programmes
if gsva_raw.shape[0] < gsva_raw.shape[1]:
    gsva = gsva_raw.T.copy()
else:
    gsva = gsva_raw.copy()
gsva.index = [s[:12] for s in gsva.index]
gsva = gsva[~gsva.index.duplicated(keep='first')]

# Align cohort to the 262 expression-available patients
print(f"   gsva shape: {gsva.shape}, surv shape: {surv.shape}")
# Inspect surv id column
id_col = 'patient' if 'patient' in surv.columns else surv.columns[0]
surv['patient'] = surv[id_col].astype(str).str[:12]
df = surv.drop_duplicates('patient').copy()
df = df[df['patient'].isin(gsva.index)].copy()

# Merge extra columns from cohort_patient if missing
for col in ['stage','ajcc_pathologic_tumor_stage','lauren','sex','gender','age','cimp','mut_rate','purity_absolute','purity_s11','ploidy_absolute','ploidy_s11','leuk_frac_estimate','ebv_reads_max','subtype','is_ebv','OS','OS.time','DSS','DSS.time','PFI','PFI.time']:
    if col not in df.columns and col in cohort.columns:
        df = df.merge(cohort[['patient', col]].drop_duplicates('patient'), on='patient', how='left')

# Explicit 4-tier stage mapping (fixing legacy truncation bug)
def map_stage(s):
    if pd.isna(s): return np.nan
    s = str(s).strip().upper().replace('STAGE ', '')
    if s in ('I','IA','IB'): return 'I'
    if s in ('II','IIA','IIB','IIC'): return 'II'
    if s in ('III','IIIA','IIIB','IIIC'): return 'III'
    if s in ('IV','IVA','IVB'): return 'IV'
    return np.nan

df['stage_4'] = np.nan
for col in ['stage', 'ajcc_pathologic_tumor_stage']:
    if col in df.columns:
        m = df[col].apply(map_stage)
        if m.notna().sum() > df['stage_4'].notna().sum():
            df['stage_4'] = m
stage_num_map = {'I':1, 'II':2, 'III':3, 'IV':4}
df['stage_num'] = df['stage_4'].map(stage_num_map)

# Merge CNA & IFNG & MCP
cna = pd.read_csv(os.path.join(ROOT, 'output', 'extended', 'cna_by_patient.csv'))
cna_id = 'patient' if 'patient' in cna.columns else cna.columns[0]
cna['patient'] = cna[cna_id].astype(str).str[:12]
cna_cols = [c for c in cna.columns if c != 'patient' and c not in df.columns]
df = df.merge(cna[['patient'] + cna_cols].drop_duplicates('patient'), on='patient', how='left')

ifng = pd.read_csv(os.path.join(ROOT, 'output', 'extended', 'ifng_score.csv'))
ifng_id = 'patient' if 'patient' in ifng.columns else ifng.columns[0]
ifng['patient'] = ifng[ifng_id].astype(str).str[:12]
ifng_cols = [c for c in ifng.columns if c != 'patient' and c not in df.columns]
df = df.merge(ifng[['patient'] + ifng_cols].drop_duplicates('patient'), on='patient', how='left')

print(f"   Master table n={len(df)}, subtypes: {df['subtype'].value_counts().to_dict()}")
print(f"   Master columns sample: {list(df.columns[:25])}")

# ------------------------------------------------------------------
# 2. PanCanAtlas Official CIBERSORT (22 immune cell types)
# ------------------------------------------------------------------
print("2. Integrating PanCanAtlas official CIBERSORT...")
cb = pd.read_csv(os.path.join(ROOT, 'data', 'raw', 'gdc', 'cibersort_relative.tsv'), sep='\t')
cb = cb[cb['CancerType']=='STAD'].copy()
cb['patient'] = cb['SampleID'].str.replace('.', '-', regex=False).str[:12]
cb_num_cols = [c for c in cb.columns if c not in ('SampleID','CancerType','patient')]
cb_pat = cb.groupby('patient')[cb_num_cols].mean().reset_index()
cb_pat.to_csv(os.path.join(OUT, 'cibersort_stad_matched.csv'), index=False)
cb_merged = df[['patient','subtype']].merge(cb_pat, on='patient', how='inner')
print(f"   CIBERSORT matched to analysed cohort: {len(cb_merged)}/{len(df)}")

# Compute MCP-counter wide matrix for cross-tool concordance
mcp = pd.read_csv(os.path.join(ROOT, 'output', 'stage1_deconv', 'type_mcpcounter.csv'), index_col=0)
if mcp.shape[0] < mcp.shape[1]:
    mcp = mcp.T
mcp.index = [s[:12] for s in mcp.index]
mcp = mcp[~mcp.index.duplicated(keep='first')]
mcp_matched = mcp.reindex(df['patient'].values)

# ------------------------------------------------------------------
# 3. Thorsson 2018 (Immunity) 160 Immune Signatures
# ------------------------------------------------------------------
print("3. Integrating Thorsson et al. Immunity 2018 160 signatures...")
sc160 = pd.read_csv(os.path.join(ROOT, 'data', 'raw', 'gdc', 'Scores_160.tsv.gz'), sep='\t')
sc160 = sc160.set_index('SetName').drop(columns=['Source'])
sc160.columns = [c[:12] for c in sc160.columns]
sc160 = sc160.loc[:, ~sc160.columns.duplicated(keep='first')].T
sc160_stad = sc160.reindex(df['patient'].values)
sc160_stad.to_csv(os.path.join(OUT, 'thorsson160_stad_matched.csv'))
print(f"   Thorsson 160 matched (non-NA rows): {sc160_stad.notna().any(axis=1).sum()}/{len(df)}")

# Save key Thorsson signatures comparison (EBV vs others, adjusted for purity & leukocyte fraction)
purity_col = 'purity_s11' if 'purity_s11' in df.columns else 'purity_absolute'
leuk_col = 'leuk_frac_estimate' if 'leuk_frac_estimate' in df.columns else 'leuk_s11'
cov = df[['patient','subtype',purity_col,leuk_col,'age']].copy()
cov['is_ebv'] = (cov['subtype']=='EBV').astype(int)
cov['is_male'] = df['sex'].astype(str).str.upper().str.startswith('M').astype(int) if 'sex' in df.columns else 0
cov = cov.set_index('patient')

thor_res = []
for sig in sc160_stad.columns:
    y = sc160_stad[sig]
    tmp = pd.concat([y.rename('y'), cov], axis=1).dropna()
    if len(tmp) < 100 or tmp['y'].std() == 0:
        continue
    tmp['y_z'] = (tmp['y'] - tmp['y'].mean()) / tmp['y'].std()
    try:
        m = sm.OLS(tmp['y_z'], sm.add_constant(tmp[['is_ebv', purity_col, leuk_col, 'age', 'is_male']])).fit()
        thor_res.append({
            'signature': sig,
            'beta_ebv': m.params['is_ebv'],
            'se': m.bse['is_ebv'],
            'p': m.pvalues['is_ebv'],
            'mean_ebv': tmp.loc[tmp['is_ebv']==1, 'y_z'].mean(),
            'mean_other': tmp.loc[tmp['is_ebv']==0, 'y_z'].mean(),
            'n': len(tmp)
        })
    except Exception:
        pass
thor_df = pd.DataFrame(thor_res)
if len(thor_df):
    thor_df['fdr'] = multipletests(thor_df['p'], method='fdr_bh')[1]
    thor_df = thor_df.sort_values('p')
    thor_df.to_csv(os.path.join(OUT, 'thorsson160_ebv_adjusted.csv'), index=False)
    print(f"   Thorsson 160 EBV-associated (FDR<0.05, purity+leuk adj): {(thor_df['fdr']<0.05).sum()}/{len(thor_df)}")

# ------------------------------------------------------------------
# 4. Single-Cell State Taxonomy, Tpex/Tex Axis & LR Communication
# ------------------------------------------------------------------
print("4. Computing scRNA Tpex/Tex axis, PCA/t-SNE & LR potential...")
pb = pd.read_csv(os.path.join(ROOT, 'data', 'ref', 'pseudobulk_state.tsv'), sep='\t', index_col=0)
# Normalize to log2(CPM+1)
pb_cpm = pb.div(pb.sum(axis=0), axis=1) * 1e6
pb_log = np.log2(pb_cpm + 1)

cm = pd.read_csv(os.path.join(ROOT, 'data', 'raw', 'sc', 'cell_metadata.csv'))
state_meta = cm.groupby('Subtype').agg(
    lineage=('Type', lambda x: x.mode().iloc[0]),
    n_cells=('Type', 'count'),
    tumor_frac=('Tissue', lambda x: (x.str.lower().str.contains('tum')).mean()),
    n_patients=('Patient', 'nunique')
).reset_index().rename(columns={'Subtype':'state'})
state_meta = state_meta[state_meta['state'].isin(pb_log.columns)].copy()

# PCA on top 2000 variable genes across 110 states
gv = pb_log.var(axis=1).sort_values(ascending=False).head(2000).index
X_sc = StandardScaler().fit_transform(pb_log.loc[gv, state_meta['state']].T)
pca_sc = PCA(n_components=10, random_state=42)
coords_pca = pca_sc.fit_transform(X_sc)
state_meta['PC1'] = coords_pca[:,0]
state_meta['PC2'] = coords_pca[:,1]
state_meta['PC3'] = coords_pca[:,2]

# Helper for gene set mean z-score across states
def gs_score(genes, mat):
    g_use = [g for g in genes if g in mat.index]
    if not g_use: return pd.Series(np.nan, index=mat.columns)
    z = mat.loc[g_use].apply(lambda r: (r - r.mean()) / (r.std() + 1e-8), axis=1)
    return z.mean(axis=0)

tpex_genes = ['TCF7','LEF1','IL7R','CCR7','SELL']
tex_genes = ['PDCD1','CTLA4','LAG3','TIGIT','HAVCR2','TOX','CXCL13']
cyto_genes = ['GZMB','PRF1','IFNG','NKG7','GNLY']
prolif_genes = ['MKI67','TOP2A','STMN1']
ifn_genes = ['CXCL9','CXCL10','CXCL11','STAT1','ISG15','GBP1','IDO1']

state_meta['tpex_score'] = gs_score(tpex_genes, pb_log).reindex(state_meta['state']).values
state_meta['tex_score'] = gs_score(tex_genes, pb_log).reindex(state_meta['state']).values
state_meta['cyto_score'] = gs_score(cyto_genes, pb_log).reindex(state_meta['state']).values
state_meta['prolif_score'] = gs_score(prolif_genes, pb_log).reindex(state_meta['state']).values
state_meta['ifn_score'] = gs_score(ifn_genes, pb_log).reindex(state_meta['state']).values
state_meta.to_csv(os.path.join(OUT, 'sc_state_taxonomy_v2.csv'), index=False)

# T-cell specific Tpex vs Tex z-scores (within CD8+ T & CD4+ T states)
t_states = sorted([s for s in state_meta.loc[state_meta['lineage'].isin(['CD8+ T','CD4+ T']),'state']])
pb_t = pb_log[t_states]
t_df = pd.DataFrame({
    'state': t_states,
    'tpex_z': gs_score(tpex_genes, pb_t).values,
    'tex_z': gs_score(tex_genes, pb_t).values,
    'cyto_z': gs_score(cyto_genes, pb_t).values,
    'prolif_z': gs_score(prolif_genes, pb_t).values,
    'ifng_expr': pb_t.loc['IFNG'].values if 'IFNG' in pb_t.index else np.nan,
    'pdcd1_expr': pb_t.loc['PDCD1'].values if 'PDCD1' in pb_t.index else np.nan,
    'tcf7_expr': pb_t.loc['TCF7'].values if 'TCF7' in pb_t.index else np.nan,
    'tox_expr': pb_t.loc['TOX'].values if 'TOX' in pb_t.index else np.nan,
    'havcr2_expr': pb_t.loc['HAVCR2'].values if 'HAVCR2' in pb_t.index else np.nan,
    'cxcl13_expr': pb_t.loc['CXCL13'].values if 'CXCL13' in pb_t.index else np.nan,
    'cd8a_expr': pb_t.loc['CD8A'].values if 'CD8A' in pb_t.index else np.nan,
    'cd4_expr': pb_t.loc['CD4'].values if 'CD4' in pb_t.index else np.nan,
}).merge(state_meta[['state','lineage','n_cells','tumor_frac']], on='state', how='left')
t_df['tpex_minus_tex'] = t_df['tpex_z'] - t_df['tex_z']
t_df.to_csv(os.path.join(OUT, 'sc_t_tpex_tex_v2.csv'), index=False)
print(f"   T states: {len(t_df)}, top Tex: {t_df.sort_values('tex_z', ascending=False)['state'].head(4).tolist()}, top Tpex: {t_df.sort_values('tpex_z', ascending=False)['state'].head(4).tolist()}")

# Lineage-level Ligand-Receptor Communication Potential (pseudobulk mean log2(CPM+1) geometric mean)
lin_expr = {}
for lin, grp in state_meta.groupby('lineage'):
    lin_expr[lin] = pb_log[grp['state']].mean(axis=1)
lin_df = pd.DataFrame(lin_expr)

lr_pairs = [
    ('IFNG','IFNGR1'), ('IFNG','IFNGR2'),
    ('CXCL9','CXCR3'), ('CXCL10','CXCR3'), ('CXCL11','CXCR3'),
    ('CD274','PDCD1'), ('PDCD1LG2','PDCD1'),
    ('CD80','CTLA4'), ('CD86','CTLA4'),
    ('CD80','CD28'), ('CD86','CD28'),
    ('CXCL13','CXCR5'), ('CCL5','CCR5'),
    ('LGALS9','HAVCR2'), ('TGFB1','TGFBR1'),
    ('CSF1','CSF1R')
]
lr_rows = []
key_lins = [l for l in ['CD8+ T','CD4+ T','Myeloid','B','Plasma','Epithelial','Fibroblast','Endothelial','Innate lymphoid'] if l in lin_df.columns]
for lig, rec in lr_pairs:
    if lig not in lin_df.index or rec not in lin_df.index:
        continue
    for s in key_lins:
        for r in key_lins:
            lv = float(lin_df.loc[lig, s])
            rv = float(lin_df.loc[rec, r])
            lr_rows.append({
                'pair': f'{lig}→{rec}',
                'ligand': lig, 'receptor': rec,
                'sender': s, 'receiver': r,
                'lig_expr': lv, 'rec_expr': rv,
                'score': np.sqrt(max(lv,0)*max(rv,0))
            })
lr_df = pd.DataFrame(lr_rows)
lr_df.to_csv(os.path.join(OUT, 'sc_lr_potential_v2.csv'), index=False)
print(f"   LR pairs computed: {lr_df['pair'].nunique()} pairs across {len(key_lins)} lineages")

# Paired patient tumour vs normal lineage fractions
pt_lin = cm.groupby(['Patient','Tissue','Type']).size().unstack(fill_value=0)
pt_lin_frac = pt_lin.div(pt_lin.sum(axis=1), axis=0).reset_index()
pt_lin_frac.to_csv(os.path.join(OUT, 'sc_patient_lineage_frac.csv'), index=False)

# ------------------------------------------------------------------
# 5. Multicellular Immune Ecotypes (EcoTyper-inspired)
# ------------------------------------------------------------------
print("5. Building Multicellular Immune Ecotypes on 262 TCGA-STAD tumours...")
gsva_aligned = gsva.reindex(df['patient'].values).dropna(how='all')
scaler = StandardScaler()
Xg = scaler.fit_transform(gsva_aligned.values)

sil_scores = {}
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=50, random_state=42).fit(Xg)
    sil_scores[k] = float(silhouette_score(Xg, km.labels_))
print(f"   Silhouette scores (k=2..6): {sil_scores}")

# Choose k=4 for crisp biological interpretability & subtype mapping
best_k = 4
km4 = KMeans(n_clusters=best_k, n_init=100, random_state=42).fit(Xg)
raw_labels = km4.labels_

# Order ecotypes from lowest to highest T25/cytotoxic immune activation
t25_col = 'T25' if 'T25' in gsva_aligned.columns else gsva_aligned.columns[0]
order_df = pd.DataFrame({'raw': raw_labels, 't25': gsva_aligned[t25_col].values})
raw_order = order_df.groupby('raw')['t25'].mean().sort_values().index.tolist()
eco_map = {r: f'EC{i+1}' for i, r in enumerate(raw_order)}
eco_desc = {
    'EC1': 'EC1 (Immune-desert)',
    'EC2': 'EC2 (Stromal/Epi)',
    'EC3': 'EC3 (Intermediate)',
    'EC4': 'EC4 (Inflamed-T/IFNγ)'
}
ecotypes = pd.Series([eco_map[x] for x in raw_labels], index=gsva_aligned.index, name='ecotype')

# Save master integrated table
master = df.copy().set_index('patient')
master['ecotype'] = ecotypes.reindex(master.index)
master['T25_gsva'] = gsva_aligned[t25_col].reindex(master.index) if t25_col in gsva_aligned.columns else np.nan
# Mean of T14-T26 block
t_block = [c for c in [f'T{i}' for i in range(14,27)] if c in gsva_aligned.columns]
master['T_block_mean'] = gsva_aligned[t_block].mean(axis=1).reindex(master.index)
ep_block = [c for c in ['EP11','EP12'] if c in gsva_aligned.columns]
master['EP_block_mean'] = gsva_aligned[ep_block].mean(axis=1).reindex(master.index)

# Add key Thorsson scores
for s in ['IFNG_score_21050467','STAT1_score','APM1','APM2','Chemokine12_score','TGFB_score_21050467','Bcell_receptors_score','LIexpression_score','Macrophage_Regulation','Lymphocyte_Infiltration_Signature_Score','IFN_gamma_Response']:
    if s in sc160_stad.columns:
        master[f'th_{s}'] = sc160_stad[s].reindex(master.index)

# Add CIBERSORT summary composites
cb_idx = cb_pat.set_index('patient')
for col in ['T.cells.CD8','T.cells.CD4.memory.activated','T.cells.regulatory..Tregs.','NK.cells.activated','Macrophages.M1','Macrophages.M2','Plasma.cells','B.cells.memory']:
    if col in cb_idx.columns:
        master[f'cb_{col}'] = cb_idx[col].reindex(master.index)

# Add MCP key populations
for col in ['CD8 T cells','Cytotoxic lymphocytes','T cells','B lineage','Monocytic lineage','Fibroblasts','Endothelial cells']:
    if col in mcp_matched.columns:
        master[f'mcp_{col.replace(" ","_")}'] = mcp_matched[col].reindex(master.index)

# Add expression of key genes directly from expr_log2.csv (lightweight row read)
expr_path = os.path.join(ROOT, 'data', 'processed', 'expr_log2.csv')
want_genes = {'CD274','PDCD1LG2','PDCD1','CTLA4','LAG3','TIGIT','HAVCR2','IFNG','IFNGR1','IFNGR2','STAT1','JAK2','CXCL9','CXCL10','CXCL11','CXCL13','CD8A','TCF7','TOX','MKI67','IDO1','GZMB','PRF1','MAGEA3','MAGEA6'}
print("6. Extracting key gene expression from expr_log2.csv...")
gene_rows = {}
with open(expr_path, 'r', encoding='utf-8') as f:
    header = f.readline().strip().replace('"','').split(',')
    cols_12 = [h[:12] for h in header[1:]]
    for line in f:
        idx_comma = line.find(',')
        if idx_comma == -1: continue
        g = line[:idx_comma].strip().replace('"','')
        if g in want_genes:
            vals = line[idx_comma+1:].strip().split(',')
            gene_rows[g] = [float(v) if v not in ('','NA','NaN') else np.nan for v in vals]
expr_sub = pd.DataFrame(gene_rows, index=cols_12)
expr_sub = expr_sub[~expr_sub.index.duplicated(keep='first')]
for g in expr_sub.columns:
    master[f'expr_{g}'] = expr_sub[g].reindex(master.index)
print(f"   Extracted {len(expr_sub.columns)} key genes: {sorted(expr_sub.columns)}")

# Contingency test: Subtype x Ecotype
ct_eco = pd.crosstab(master['subtype'], master['ecotype'])
chi2_eco, p_eco, _, _ = stats.chi2_contingency(ct_eco)
print(f"   Subtype x Ecotype chi2={chi2_eco:.2f}, p={p_eco:.2e}")
print(ct_eco)
ct_eco.to_csv(os.path.join(OUT, 'ecotype_by_subtype.csv'))

# Save master table
master.reset_index().to_csv(os.path.join(OUT, 'master_integrated_v2.csv'), index=False)

# ------------------------------------------------------------------
# 7. Variance Decomposition of CD274 Expression (Cytokine vs CNA vs Subtype)
# ------------------------------------------------------------------
print("7. Running variance decomposition & partial correlations for CD274 axis...")
def partial_spearman(x, y, z):
    m = pd.concat([x, y, z], axis=1).dropna()
    if len(m) < 8:
        return np.nan, np.nan, len(m)
    rx = stats.rankdata(m.iloc[:,0])
    ry = stats.rankdata(m.iloc[:,1])
    rz = stats.rankdata(m.iloc[:,2])
    bx = np.polyval(np.polyfit(rz, rx, 1), rz)
    by = np.polyval(np.polyfit(rz, ry, 1), rz)
    r, p = stats.spearmanr(rx - bx, ry - by)
    return float(r), float(p), len(m)

def boot_partial_spearman(x, y, z, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    m = pd.concat([x, y, z], axis=1).dropna().values
    if len(m) < 10: return np.nan, np.nan, np.nan, len(m)
    r0, _, n = partial_spearman(pd.Series(m[:,0]), pd.Series(m[:,1]), pd.Series(m[:,2]))
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(m), size=len(m))
        sub = m[idx]
        rb, _, _ = partial_spearman(pd.Series(sub[:,0]), pd.Series(sub[:,1]), pd.Series(sub[:,2]))
        if not np.isnan(rb): boots.append(rb)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return r0, float(lo), float(hi), n

cna_col = 'CD274_cna'
gistic_col = 'CD274_gistic'
jak2_cna_col = 'JAK2_cna'
ifng_col = 'expr_IFNG' if 'expr_IFNG' in master.columns else 'ifng_score'

pcor_rows = []
for sub in ['ALL','EBV','MSI','CIN','GS']:
    sub_df = master if sub=='ALL' else master[master['subtype']==sub]
    r, lo, hi, n = boot_partial_spearman(sub_df['T25_gsva'], sub_df['expr_CD274'], sub_df[purity_col], n_boot=1000)
    _, p_raw, _ = partial_spearman(sub_df['T25_gsva'], sub_df['expr_CD274'], sub_df[purity_col])
    pcor_rows.append({'group': sub, 'pair': 'T25–CD274 | purity', 'rho': r, 'ci_lo': lo, 'ci_hi': hi, 'p': p_raw, 'n': n})
    if sub == 'ALL':
        for nm, a, b in [
            ('IFNG–T25 | purity', sub_df[ifng_col], sub_df['T25_gsva']),
            ('IFNG–CD274 | purity', sub_df[ifng_col], sub_df['expr_CD274']),
            ('CXCL9–CD274 | purity', sub_df['expr_CXCL9'], sub_df['expr_CD274']),
            ('PDCD1LG2–CD274 | purity', sub_df['expr_PDCD1LG2'], sub_df['expr_CD274']),
            ('CD274 CNA–CD274 | purity', sub_df[cna_col], sub_df['expr_CD274']),
            ('EBV reads–CD274 | purity', np.log1p(sub_df['ebv_reads_max'].fillna(0)), sub_df['expr_CD274']),
            ('JAK2 CNA–IFNG | purity', sub_df[jak2_cna_col], sub_df[ifng_col]),
        ]:
            r2, lo2, hi2, n2 = boot_partial_spearman(a, b, sub_df[purity_col], n_boot=1000)
            _, p2, _ = partial_spearman(a, b, sub_df[purity_col])
            pcor_rows.append({'group': 'ALL', 'pair': nm, 'rho': r2, 'ci_lo': lo2, 'ci_hi': hi2, 'p': p2, 'n': n2})

pcor_df = pd.DataFrame(pcor_rows)
pcor_df.to_csv(os.path.join(OUT, 'partial_correlations_v2.csv'), index=False)

# OLS variance decomposition of CD274 expression (unique ΔR²)
vd_cols = ['expr_CD274', 'expr_IFNG', 'T25_gsva', cna_col, purity_col]
vd_df = master[vd_cols].copy()
vd_df['log_ebv'] = np.log1p(master['ebv_reads_max'].fillna(0))
vd_df = vd_df.dropna()
X_full = sm.add_constant(StandardScaler().fit_transform(vd_df[['expr_IFNG','T25_gsva',cna_col,'log_ebv',purity_col]]))
y_vd = (vd_df['expr_CD274'] - vd_df['expr_CD274'].mean()) / vd_df['expr_CD274'].std()
r2_full = sm.OLS(y_vd, X_full).fit().rsquared
var_names = ['IFNG expr','T25 exhaustion','CD274 CNA','EBV reads (log)','Purity']
vd_res = []
for i, vn in enumerate(var_names):
    keep = [j for j in range(5) if j != i]
    Xr = sm.add_constant(StandardScaler().fit_transform(vd_df[['expr_IFNG','T25_gsva',cna_col,'log_ebv',purity_col]].iloc[:, keep]))
    r2_red = sm.OLS(y_vd, Xr).fit().rsquared
    # Marginal R2 (univariate)
    Xu = sm.add_constant(StandardScaler().fit_transform(vd_df[['expr_IFNG','T25_gsva',cna_col,'log_ebv',purity_col]].iloc[:, [i]]))
    r2_uni = sm.OLS(y_vd, Xu).fit().rsquared
    vd_res.append({'factor': vn, 'marginal_R2': float(r2_uni), 'unique_delta_R2': float(r2_full - r2_red), 'full_R2': float(r2_full)})
vd_out = pd.DataFrame(vd_res)
vd_out.to_csv(os.path.join(OUT, 'cd274_variance_decomp.csv'), index=False)
print("   CD274 variance decomposition (full R²={:.3f}):".format(r2_full))
print(vd_out.to_string(index=False))

# Cross-tool concordance summary (MCP vs CIBERSORT)
conc_pairs = [
    ('mcp_CD8_T_cells', 'cb_T.cells.CD8', 'CD8 T cells'),
    ('mcp_B_lineage', 'cb_B.cells.memory', 'B cells (mem)'),
    ('mcp_B_lineage', 'cb_Plasma.cells', 'Plasma cells'),
    ('mcp_Monocytic_lineage', 'cb_Macrophages.M1', 'Macrophages M1'),
    ('mcp_Monocytic_lineage', 'cb_Macrophages.M2', 'Macrophages M2'),
]
conc_rows = []
for mcol, ccol, label in conc_pairs:
    if mcol in master.columns and ccol in master.columns:
        sub = master[[mcol, ccol]].dropna()
        r, p = stats.spearmanr(sub[mcol], sub[ccol])
        conc_rows.append({'comparison': label, 'rho': float(r), 'p': float(p), 'n': len(sub)})
pd.DataFrame(conc_rows).to_csv(os.path.join(OUT, 'cross_tool_concordance_v2.csv'), index=False)
print("   Cross-tool MCP vs CIBERSORT concordance:")
print(pd.DataFrame(conc_rows).to_string(index=False))

# Summary JSON for quick manuscript grounding
summary = {
    'n_tcga_master': int(len(master)),
    'subtype_counts': master['subtype'].value_counts().to_dict(),
    'ecotype_counts': master['ecotype'].value_counts().to_dict(),
    'ecotype_chi2_p': float(p_eco),
    'silhouette_k': sil_scores,
    'n_thorsson_matched': int(sc160_stad.notna().any(axis=1).sum()),
    'n_thorsson_ebv_fdr05': int((thor_df['fdr']<0.05).sum()) if len(thor_df) else 0,
    'n_cibersort_matched': int(len(cb_merged)),
    'cd274_full_R2': float(r2_full),
    'cna_col_used': cna_col,
    'gistic_col_used': gistic_col
}
with open(os.path.join(OUT, 'summary_v2.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2)
print("DONE! All v2 analysis tables saved to", OUT)
