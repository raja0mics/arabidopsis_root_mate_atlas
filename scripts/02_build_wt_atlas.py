"""Step 02: build the wild-type atlas AnnData from GEO counts and the authors' labels.

What it does
  1. Reads each wild-type atlas sample's filtered counts from GSE152766
     (spliced + unspliced = total counts, as in the paper).
  2. Keeps only the cells that are in the published atlas (Data S3) and attaches
     their annotations (celltype.anno, time.anno, consensus.time, QC columns).
  3. Checks that our total UMI count per cell equals the authors' nCount_RNA.
     A match shows the cells and counts are the ones the paper used.
  4. Writes one sparse AnnData with raw counts to data/processed/.

Limitation: dc1, dc2 (GSE123818) and pp1 (GSE123013) are in the published atlas, but
GSE152766 only provides them as multi-GB Seurat objects, so they are left out here.

Source: Shahan et al. 2022, Dev Cell 57:543-560, doi:10.1016/j.devcel.2022.01.008;
GEO GSE152766.

Usage: python scripts/02_build_wt_atlas.py   (from the repository root)
"""

import glob

import anndata as ad
import numpy as np
import pandas as pd

from mate_atlas.config import load_config, repo_path
from mate_atlas.io import read_geo_sample

# Data S3 columns carried into adata.obs (the rest are intermediate annotation scores).
KEEP_COLUMNS = [
    "orig.ident", "nCount_RNA", "nFeature_RNA", "percent.mt", "percent.cp",
    "celltype.anno", "time.anno", "consensus.time", "consensus.time.group", "branch.anno",
]  # fmt: skip


def main() -> None:
    cfg = load_config()
    meta = pd.read_csv(repo_path(cfg["interim"]["atlas_cell_metadata"]), sep="\t")
    meta["barcode"] = meta["cell_barcode_id"].str.split("_").str[0]
    workdir = repo_path(cfg["paths"]["interim"]) / "tmp"
    geo_dir = repo_path(cfg["paths"]["raw"]) / "geo"

    parts, report = [], []
    for sample in cfg["samples"]["atlas_wt"]:
        (tar_path,) = glob.glob(str(geo_dir / f"GSM*_{sample}_mtx.tar.gz"))
        adata = read_geo_sample(tar_path, workdir)
        n_geo = adata.n_obs
        m = meta.loc[meta["orig.ident"] == sample].set_index("barcode")
        shared = adata.obs_names.intersection(m.index)
        adata = adata[shared].copy()
        adata.obs = m.loc[shared, ["cell_barcode_id", *KEEP_COLUMNS]].copy()
        adata.obs_names = adata.obs.pop("cell_barcode_id").to_numpy()

        our_counts = np.asarray(adata.X.sum(axis=1)).ravel()
        n_equal = int((our_counts == adata.obs["nCount_RNA"].to_numpy()).sum())
        report.append(
            dict(sample=sample, geo_cells=n_geo, atlas_cells=len(m),
                 matched=len(shared), ncount_equal=n_equal)
        )  # fmt: skip
        print(report[-1], flush=True)
        parts.append(adata)

    atlas = ad.concat(parts, join="outer", merge="same")
    for col in ["orig.ident", "celltype.anno", "time.anno", "branch.anno"]:
        atlas.obs[col] = atlas.obs[col].astype("category")
    atlas.uns["source"] = "Shahan et al. 2022 Dev Cell (GSE152766 counts, Data S3 labels)"

    out = repo_path(cfg["processed"]["wt_atlas_counts"])
    out.parent.mkdir(parents=True, exist_ok=True)
    atlas.write_h5ad(out, compression="gzip")

    table = pd.DataFrame(report)
    table.to_csv(repo_path(cfg["paths"]["tables"]) / "wt_atlas_build_report.tsv", sep="\t",
                 index=False)  # fmt: skip
    print(table.to_string(index=False))
    print(f"{atlas.n_obs:,} cells x {atlas.n_vars:,} genes, {atlas.X.nnz:,} nonzeros -> {out}")


if __name__ == "__main__":
    main()
