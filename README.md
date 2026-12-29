# Dissecting leukocyte abundance from T-cell state quality reveals dual-layer IFN-γ and 9p24.1 control of PD-L1 across gastric cancer

Analysis and visualization scripts accompanying the manuscript submitted to *Scientific Reports*:

> **Authors:** Chunhong Liao, Ka Zhang\*, and Yanlin Huang\*  
> **Affiliation:** Department of Infectious Diseases & Guangdong Provincial Key Laboratory of Liver Disease Research, The Third Affiliated Hospital of Sun Yat-sen University, Guangzhou 510630, Guangdong, P. R. China.  
> **Correspondence:** `zhangka2@mail.sysu.edu.cn` (K.Z.); `hyanlin3@alumni.sysu.edu.cn` (Y.H.)

## Overview

This repository provides the reproducible Python analysis and figure-generation code used to:
1. Integrate TCGA-STAD multi-omics (*n* = 262), PanCanAtlas CIBERSORT & Thorsson 2018 immune signatures (`Scores_160.tsv.gz`), and the Kang 2022 gastric cancer single-cell atlas (111,140 cells).
2. Dissect immune leukocyte abundance from T-cell state quality (`T25` / Tpex–Tex continuum) and derive four multicellular immune ecotypes (`EC1–EC4`).
3. Perform purity- and leukocyte-adjusted partial Spearman analyses and OLS variance decomposition of `CD274` (PD-L1) into IFN-γ signaling and 9p24.1 copy-number control.
4. Replicate findings in two independent cohorts: ACRG `GSE62254` (*n* = 300) and paired `GSE51575` (*n* = 26).
5. Evaluate cross-validated survival discrimination (5-fold CV C-index, multivariable Cox) and Schoenfeld power contours.
6. Reproduce all six main publication figures (`Figure 1`–`Figure 6`).

## Repository Structure

```text
scripts/
├── cns_theme.py               # Shared palette, typography, raincloud/bracket helpers
├── 01_upgraded_analyses.py    # Core TCGA-STAD, CIBERSORT, Thorsson 160, scRNA & OLS analyses
├── 02_acrg_validation.py      # Independent replication in ACRG GSE62254 (n = 300)
├── 09b_fig6_data.py           # Cross-cohort concordance & 2D 9p24.1 × IFN-γ surface tables
├── 03_fig1_v2.py              # Figure 1: Cohort multi-omics & workflow
├── 04_fig2_v2.py              # Figure 2: Single-cell T-cell circuits & LR heatmap
├── 05_fig3_v2.py              # Figure 3: Ecotypes & adjusted state programmes
├── 06_fig4_v2.py              # Figure 4: Dual-layer IFN-γ & 9p24.1 control of PD-L1
├── 07_fig5_v2.py              # Figure 5: Survival optimism-gap, Cox & power contours
├── 08_fig6_v2.py              # Figure 6: Integrative functional & cross-cohort statistics
└── verify_dois.py             # Reference DOI verification helper via CrossRef API
```

## Public Data Sources

No restricted or raw patient-level data are stored in this repository. All analyses use publicly available datasets:

- **TCGA-STAD** (molecular subtypes, RNA-seq, GISTIC2.0 CNA, clinical survival): TCGA PanCanAtlas / cBioPortal / GDC
- **PanCanAtlas Immune Landscape** (`cibersort_relative.tsv`, `Scores_160.tsv.gz`): Thorsson et al., *Immunity* 2018
- **Single-cell gastric cancer atlas**: Kang et al., 2022 (111,140 cells across 24 donors)
- **External validation cohorts**: NCBI GEO `GSE62254` (ACRG, *n* = 300) and `GSE51575` (*n* = 26)

Processed source data tables underlying Figures 1–6 and Tables 1–2 are provided in the `Source_Data.xlsx` file accompanying the manuscript submission.

## Requirements

Tested with Python ≥ 3.10. Install dependencies with:

```bash
pip install -r requirements.txt
```

## Running the Pipeline

After downloading the public datasets and updating input/output paths at the top of the scripts to match your local directory layout:

```bash
python scripts/01_upgraded_analyses.py
python scripts/02_acrg_validation.py
python scripts/09b_fig6_data.py
python scripts/03_fig1_v2.py
python scripts/04_fig2_v2.py
python scripts/05_fig3_v2.py
python scripts/06_fig4_v2.py
python scripts/07_fig5_v2.py
python scripts/08_fig6_v2.py
```

## License

This code is released under the [MIT License](LICENSE).
