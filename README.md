# MATE transporters in the Arabidopsis root at single-cell resolution

This project looks at where the MATE (DTX) transporter family is expressed across the
cell types and developmental zones of the Arabidopsis root, using the public single-cell
root atlas from Shahan et al. (2022). I then ask which MATEs share their expression
pattern with known coumarin and glucosinolate pathway genes, train a classifier for that,
and test how far its ranking can be trusted. The ranked MATEs are candidates for follow-up
work, not confirmed pathway transporters.

A one-page overview is in `results/figures/08_summary/summary_one_page.pdf`.

## Data

- Shahan R, Hsu C-W, Nolan TM, et al. (2022) A single-cell Arabidopsis root atlas reveals
  developmental trajectories in wild-type and cell identity mutants. Dev Cell 57:543-560.
  doi:[10.1016/j.devcel.2022.01.008](https://doi.org/10.1016/j.devcel.2022.01.008)
- GEO [GSE152766](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152766): filtered
  spliced and unspliced count matrices for each sample.
- EBI Single Cell Expression Atlas
  [E-GEOD-152766](https://www.ebi.ac.uk/gxa/sc/experiments/E-GEOD-152766): cell metadata and
  a filtered count matrix. The project.h5ad on the EBI server is truncated (the HDF5 header
  expects 9.35 GB but the file is 1.09 GB), so it is not used.
- Data S3 from the paper: the authors' labels for all 110,427 wild-type atlas cells
  (cell type, developmental zone, pseudotime). The publisher blocks scripted downloads, so
  download `1-s2.0-S1534580722000338-mmc3.zip` from the article page, put it in
  `data/raw/paper/` and unzip it to `data/raw/paper/mmc3/`.
- Ensembl Plants release 63 TAIR10 proteome, and the Pfam PF01554 (MatE) profile from InterPro.

`bash scripts/download_data.sh` downloads everything else (about 2.3 GB) into `data/raw/`,
which is not tracked by git.

## How to run

```bash
conda env create -f environment.yml
conda activate mate-atlas
pip install --no-deps --no-build-isolation -e .
bash scripts/download_data.sh
for s in scripts/0*.py; do python "$s"; done
```

All paths and parameters are in `config/config.yaml` and the random seed is fixed, so a
rerun gives the same tables. Steps 02 and 03 need about 12 GB of RAM; the full run takes
around half an hour on an 8-core desktop.

| step | what it does |
|---|---|
| 01 | converts Data S3 to a plain table |
| 02 | rebuilds the wild-type atlas from the GEO counts and the authors' labels |
| 03 | embedding, clustering and checks against known results |
| 04 | finds the MATE family with HMMER |
| 05 | MATE expression by cell type and zone |
| 06 | builds expression-pattern features for every detected gene |
| 07 | trains and validates the models and ranks the MATEs |
| 08 | draws the one-page summary |

Code that is reused across steps is in `src/mate_atlas/`. Figures and tables are written to
`results/`.

## Results

### Rebuilding the atlas

I used 13 of the 16 wild-type samples in the published atlas (the other three are only
available as Seurat objects), which gives 96,099 cells. For every cell, the UMI total
from the GEO matrices is exactly the nCount_RNA in Data S3, so these are the same cells
and counts the authors used.

Clustering my own embedding recovers the authors' cell types well (median cluster purity
0.96; ARI 0.45, which is lower mostly because cell types split by zone). Five of seven
marker genes peak in the expected cell type. WOX5 peaks in cortex instead of the quiescent
centre, and SMB peaks in the quiescent centre (a group of only 109 cells) ahead of the
lateral root cap. FRD3 is found mainly in the phloem- and xylem-pole pericycle (about 7% of
cells), and TT12 is close to absent (about 1% everywhere), both as expected.

### The MATE family

A search with the Pfam MatE profile at its gathering threshold finds 57 genes. One of
them, AT2G04066, is a 171 amino acid fragment next to DTX1, which leaves 56 full-length
genes. These 56 are the same genes, by ID, as the published family of 56, and all nine
MATEs with a known function are among them. With plain E-value cutoffs the count ranges
from 48 (E below 1e-50) to 57 (E below 1e-5).

### Where MATEs are expressed

43 of the 56 MATEs are detected (in at least 1% of the cells of some cell type). Many are
specific to one cell type and the pattern repeats across samples. Examples are AT1G71140 in
columella, AT2G34360 in protoxylem, AT1G33090 and AT1G33100 in trichoblasts, and FRD3 in
the pericycle. Not being detected doesn't mean a gene is off, since 10x data miss many
weakly expressed transcripts.

### Ranking MATEs against pathway genes

Each gene is described by its z-scored expression across 37 cell type x zone groups. The
positives are the 25 pathway genes that are detected in the root (4 coumarin and 21
glucosinolate genes), and the other 20,572 detected genes are negatives. The MATEs and
three known pathway transporters (ABCG37/PDR9, GTR1 and GTR2) are never used for training.
Results are from 20 repeats of stratified 5-fold cross-validation.

| method | ROC-AUC | average precision |
|---|---|---|
| random forest | 0.81 (sd 0.10) | 0.155 (sd 0.135) |
| centroid similarity, no ML | 0.75 (sd 0.11) | 0.112 (sd 0.122) |
| logistic regression | 0.76 (sd 0.11) | 0.044 (sd 0.045) |
| random scores | 0.48 | 0.0025 |

The random forest does better than the simple centroid baseline in 73% of the paired
folds, so the gain from ML is real but modest. Almost all of the signal comes from the
glucosinolate genes (AUC 0.85). The coumarin genes reach only 0.60, which is close to
chance, so the coumarin side of the model is not validated. The held-out transporters
agree with this: GTR1 and GTR2 rank around the 94th percentile, but the coumarin exporter
ABCG37 sits around the 32nd.

Among the MATEs, FRD3, DTX18, AT4G22790 and AT1G33110 stay above the 65th percentile in 90%
of the cross-validation models; the rest move around a lot between models
(`results/tables/07_mate_candidate_ranking.tsv`). FRD3 comes out on top, but it is a known
citrate transporter involved in iron transport. This shows what the model actually picks
up: genes expressed in the same place as the pathway genes (here the pericycle and
vasculature), not genes with the same function.

### Limitations

- Some of the "negative" genes are surely unknown pathway genes, so the precision values
  are a lower bound.
- Genes detected in only a few cells give noisy patterns; TT12, for example, is seen in at
  most 1.8% of cells.
- The seedlings were grown with enough iron, so the iron-deficiency coumarin genes (S8H,
  CYP82C4, MYB72) are silent and could not be used.
- The model measures co-location of expression. It says nothing about what a transporter
  carries.

## Environment

Tested on Ubuntu 26.04 with an AMD Ryzen 7 5700X and 32 GB of RAM. `environment.yml` pins
the direct dependencies and `environment.lock.yml` has the full export.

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
