# Single-cell atlas of MATE transporters in the Arabidopsis root

Portfolio project (Raja Ram Kisku). It maps the Arabidopsis MATE (DTX) transporter family
across root cell types and developmental trajectories in a public single-cell root atlas.
It then builds and validates an ML model that ranks transporters by how strongly they are
associated with root specialized-metabolism pathways. The model's outputs are
**predictions**, and the validation section states how far they can be trusted.

## Data and citation

- Shahan R, Hsu C-W, Nolan TM, *et al.* (2022) A single-cell Arabidopsis root atlas reveals
  developmental trajectories in wild-type and cell identity mutants. *Dev Cell* 57:543-560.
  doi:[10.1016/j.devcel.2022.01.008](https://doi.org/10.1016/j.devcel.2022.01.008)
- NCBI GEO [GSE152766](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152766):
  per-sample filtered spliced/unspliced count matrices.
- EBI Single Cell Expression Atlas
  [E-GEOD-152766](https://www.ebi.ac.uk/gxa/sc/experiments/E-GEOD-152766): EBI's own
  re-processing of the reads (Alevin, Ensembl 51 / TAIR10): filtered count matrix, cell
  metadata with the authors' 12 cell-type labels.
- Ensembl Plants release 63 TAIR10 proteome and Pfam PF01554 (MatE) HMM from InterPro.
- Paper supplement, Data S3: the authors' per-cell metadata for the 110,427 wild-type atlas
  cells, including `celltype.anno`, `time.anno` (developmental zone) and `consensus.time`.
  Publisher sites block scripted downloads, so download `1-s2.0-S1534580722000338-mmc3.zip`
  by hand from the article's supplementary material into `data/raw/paper/`, unzip it to
  `data/raw/paper/mmc3/`, then run `python scripts/01_convert_data_s3.py`.

Note: EBI's `E-GEOD-152766.project.h5ad` is truncated on the server (its HDF5 header expects
9.35 GB but the file is 1.09 GB; checked 2026-12-12). This project uses EBI's filtered
raw-count MatrixMarket files instead.

`bash scripts/download_data.sh` fetches every input listed in
`config/download_manifest.tsv` into `data/raw/`, which git ignores, and writes md5 checksums.
The download is about 2.3 GB. Raw reads (PRJNA640389, about 310 GB) are not used.

## Layout

```
config/       config.yaml (all paths and parameters), download_manifest.tsv
scripts/      download_data.sh, then numbered analysis steps 01_, 02_, ...
src/mate_atlas/  reusable functions (installed with `pip install -e .`)
notebooks/    numbered narrative notebooks, executed top to bottom
results/      figures/ and tables/ (small outputs only)
data/         git-ignored: raw/, interim/, processed/, reference/
```

## Environment

```bash
conda env create -f environment.yml
conda activate mate-atlas
pip install --no-deps --no-build-isolation -e .
```

`environment.yml` pins the direct dependencies. `environment.lock.yml` is the full export.
Versions used (solved 2026-12-15):

| package | version | package | version |
|---|---|---|---|
| python | 3.13.18 | scikit-learn | 1.10.0 |
| scanpy | 1.13.1 | matplotlib | 3.11.2 |
| anndata | 0.14.0 | seaborn | 0.13.2 |
| numpy | 2.5.5 | hmmer | 3.4 |
| scipy | 1.18.1 | pyhmmer | 0.12.3 |
| pandas | 3.1.2 | leidenalg | 0.12.0 |
| h5py | 3.16.0 | umap-learn | 0.6.0 |
| openpyxl | 3.1.5 | | |

Analysis machine: Ubuntu 26.04, AMD Ryzen 7 5700X (8 cores), 32 GB RAM. Matrices stay sparse.

## Status

- [x] Inspect the available downloads
- [x] Convert the authors' per-cell atlas annotations (Data S3)
- [x] Rebuild the wild-type atlas (13 of 16 samples; 96,099 cells; UMI totals match Data S3 for every cell)
- [x] Reproduce the atlas cell types, FRD3 in vascular/pericycle cells and TT12 largely absent from the root
  (step 03; see results/tables/03_* and results/figures/03_reproduce_atlas/)
- [x] Identify MATE genes (HMMER, Pfam MatE PF01554, gathering threshold): 57 genes, of which
  56 are full-length and 1 (AT2G04066, 171 aa, next to DTX1) is a likely fragment; matches the
  owner's 56-gene reference list exactly by gene ID. All 9 functionally characterised MATEs checked are recovered (step 04).
- [x] MATE expression across cell types and developmental zones (step 05): 43 of 56 detected
  (>= 1% of cells in some cell type); specificity (tau) and per-sample consistency in
  results/tables/05_mate_specificity.tsv. Limits: 10x data miss lowly expressed genes, so
  "not detected" is not "not expressed"; Quiescent Center (109 cells) never reaches 30 cells
  per sample, so genes whose top cell type is QC have no per-sample support.
- [x] ML ranking with held-out validation (steps 06-07; see below)
- [x] One-page summary figure (step 08): results/figures/08_summary/summary_one_page.pdf

## ML ranking of MATEs (steps 06-07): results and limits

Question: which MATEs are expressed in the same root cell types and zones as known coumarin
and glucosinolate pathway genes? Each gene's features are its z-scored mean expression across
37 cell type x zone groups. 25 detected pathway genes are positives (4 coumarin,
21 glucosinolate); 20,572 other detected genes are negatives. MATEs and three known pathway
transporters are never trained on. Validation is 20 x repeated stratified 5-fold CV.

| method | ROC-AUC | average precision (random = 0.0012) |
|---|---|---|
| random forest | 0.81 +/- 0.10 | 0.155 +/- 0.135 |
| centroid similarity (no ML) | 0.75 +/- 0.11 | 0.112 +/- 0.122 |
| logistic regression | 0.76 +/- 0.11 | 0.044 +/- 0.045 |
| random | 0.48 | 0.0025 |

- The random forest beats the no-ML baseline in 73% of the paired folds. That is a modest
  gain, not a decisive one.
- The signal comes from glucosinolate genes (out-of-fold AUC 0.85). For coumarin, with only
  4 detected genes, AUC is 0.60, which is close to chance. The coumarin part is **not
  validated**.
- Held-out transporters: GTR1 and GTR2 rank at about the 94th percentile. The coumarin
  exporter ABCG37/PDR9 ranks at about the 32nd, which is consistent with the point above.
- MATE candidates (results/tables/07_mate_candidate_ranking.tsv): only FRD3, DTX18,
  AT4G22790 and AT1G33110 stay above the 65th percentile in 90% of CV models. FRD3 ranks
  first, but it is a known citrate/iron-mobilisation transporter. That shows what the model
  really learns: shared *location* (here, pericycle and vasculature, where many indole
  glucosinolate genes are expressed), not pathway function. All rankings are **candidates**.
- Limitations: the negatives include unknown pathway genes (positive-unlabelled data), so
  precision is a lower bound. Patterns of genes detected in few cells are noisy (for example,
  TT12 is detected in at most 1.8% of cells). The seedlings were grown on standard media, so
  Fe-deficiency-induced coumarin genes are silent.
