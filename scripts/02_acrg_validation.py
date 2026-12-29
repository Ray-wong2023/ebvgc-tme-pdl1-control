import gzip, os, json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = r'D:\zcode\科研综合\ebvgc-tme'
OUT = os.path.join(ROOT, 'v2_cns', 'data')
os.makedirs(OUT, exist_ok=True)

print("1. Parsing GPL570 probe -> gene symbol mapping...")
p2g = {}
with gzip.open(os.path.join(ROOT, 'data', 'raw', 'geo', 'GPL570.annot.gz'), 'rt', encoding='utf-8', errors='ignore') as f:
    in_tbl = False
    id_i = sym_i = None
    for line in f:
        if line.startswith('!platform_table_begin'):
            in_tbl = True
            header = f.readline().strip().split('\t')
            id_i = header.index('ID')
            sym_i = header.index('Gene symbol')
            continue
        if line.startswith('!platform_table_end'):
            break
        if in_tbl:
            parts = line.rstrip('\n').split('\t')
            if len(parts) > max(id_i, sym_i):
                sym = parts[sym_i].split('///')[0].strip()
                if sym and sym != '---':
                    p2g[parts[id_i].strip()] = sym
print(f"   Mapped {len(p2g)} probes to gene symbols")

print("2. Parsing GSE62254 series matrix (ACRG, n=300)...")
mat_path = os.path.join(ROOT, 'data', 'raw', 'geo', 'GSE62254_series_matrix.txt.gz')
want_genes = {'CD274','PDCD1LG2','IFNG','STAT1','CXCL9','CXCL10','CXCL11','PDCD1','CTLA4','LAG3','TIGIT','HAVCR2','TOX','TCF7','CD8A','GZMB','PRF1','NKG7','GNLY','CXCL13','IDO1','JAK2','CD68','CD163'}

# Also load T25 & T14-T26 gene sets from state_genesets.gmt (2-column TSV: set, gene)
gmt = {}
gmt_df = pd.read_csv(os.path.join(ROOT, 'output', 'stage2_bayesprism', 'state_genesets.gmt'), sep='\t')
for s, g in gmt_df.groupby(gmt_df.columns[0]):
    gmt[str(s)] = set(g[gmt_df.columns[1]].astype(str).tolist())
t25_genes = gmt.get('T25', set())
t_block_genes = set()
for k in [f'T{i}' for i in range(14, 27)]:
    t_block_genes |= gmt.get(k, set())
ep_block_genes = gmt.get('EP11', set()) | gmt.get('EP12', set())
all_want = want_genes | t25_genes | t_block_genes | ep_block_genes

gsm_ids = []
probe_rows = []
with gzip.open(mat_path, 'rt', encoding='utf-8', errors='ignore') as f:
    in_tbl = False
    for line in f:
        if line.startswith('!Sample_geo_accession'):
            gsm_ids = [x.strip('"') for x in line.strip().split('\t')[1:]]
        if line.startswith('!series_matrix_table_begin'):
            in_tbl = True
            header = [x.strip('"') for x in f.readline().strip().split('\t')]
            continue
        if line.startswith('!series_matrix_table_end'):
            break
        if in_tbl:
            idx = line.find('\t')
            pid = line[:idx].strip('"')
            sym = p2g.get(pid)
            if sym in all_want:
                vals = [float(v) if v not in ('','NA','null','"null"') else np.nan for v in line[idx+1:].strip().split('\t')]
                probe_rows.append((sym, vals))

print(f"   Samples: {len(gsm_ids)}, matched probes for target/programme genes: {len(probe_rows)}")
df_p = pd.DataFrame([v for _, v in probe_rows], columns=gsm_ids)
df_p['gene'] = [g for g, _ in probe_rows]
# Keep highest-variance probe per gene
df_p['var'] = df_p[gsm_ids].var(axis=1)
expr = df_p.sort_values('var', ascending=False).drop_duplicates('gene').drop(columns=['var']).set_index('gene').T
print(f"   Gene-level ACRG matrix: {expr.shape}")

# Score z-mean programme scores (fast, monotonic, cohort-internal)
def zmean(mat, genes):
    gu = [g for g in genes if g in mat.columns]
    if not gu: return pd.Series(np.nan, index=mat.index), 0
    z = (mat[gu] - mat[gu].mean(axis=0)) / (mat[gu].std(axis=0) + 1e-8)
    return z.mean(axis=1), len(gu)

acrg = pd.DataFrame(index=expr.index)
for g in want_genes:
    if g in expr.columns:
        acrg[g] = expr[g]
acrg['T25_score'], n_t25 = zmean(expr, t25_genes)
acrg['T_block_score'], n_tb = zmean(expr, t_block_genes)
acrg['EP_block_score'], n_ep = zmean(expr, ep_block_genes)
acrg['IFNG_sig'], n_ifn = zmean(expr, ['IFNG','STAT1','CXCL9','CXCL10','CXCL11','IDO1'])
acrg['Cytotoxic_sig'], n_cyt = zmean(expr, ['GZMB','PRF1','IFNG','NKG7','GNLY','CD8A'])

# Key correlations in ACRG (n=300)
pairs = [
    ('T25_score', 'CD274'),
    ('T25_score', 'IFNG_sig'),
    ('IFNG_sig', 'CD274'),
    ('PDCD1LG2', 'CD274'),
    ('CXCL9', 'CD274'),
    ('T_block_score', 'CD274'),
    ('T25_score', 'PDCD1LG2'),
]
cor_rows = []
for a, b in pairs:
    sub = acrg[[a, b]].dropna()
    r, p = stats.spearmanr(sub[a], sub[b])
    # Bootstrap 95% CI
    rng = np.random.default_rng(42)
    arr = sub.values
    boots = [stats.spearmanr(arr[i:=rng.integers(0, len(arr), len(arr)), 0], arr[i, 1])[0] for _ in range(1000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    cor_rows.append({'cohort': 'ACRG (GSE62254)', 'pair': f'{a} vs {b}', 'rho': float(r), 'ci_lo': float(lo), 'ci_hi': float(hi), 'p': float(p), 'n': len(sub)})

cor_df = pd.DataFrame(cor_rows)
cor_df.to_csv(os.path.join(OUT, 'acrg_replication_v2.csv'), index=False)
acrg.reset_index().rename(columns={'index':'GSM'}).to_csv(os.path.join(OUT, 'acrg_scores_v2.csv'), index=False)
print(f"   Genes mapped: T25={n_t25}/{len(t25_genes)}, T_block={n_tb}/{len(t_block_genes)}, EP_block={n_ep}/{len(ep_block_genes)}")
print(cor_df.to_string(index=False))
print("DONE ACRG GSE62254 validation!")
