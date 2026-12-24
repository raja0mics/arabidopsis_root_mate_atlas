"""Readers for the raw GEO archives and the paper's Data S3."""

import tarfile
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import openpyxl
import pandas as pd
import scipy.io
import scipy.sparse as sp


def _read_mtx_dir(directory: Path) -> tuple[sp.csr_matrix, list[str], list[str]]:
    """Read a 10x-style folder and return (cells x genes matrix, barcodes, gene ids)."""
    mat = scipy.io.mmread(directory / "matrix.mtx").T.tocsr().astype(np.float32)
    barcodes = pd.read_csv(directory / "barcodes.tsv", header=None)[0].tolist()
    genes = pd.read_csv(directory / "genes.tsv", header=None, sep="\t")[0].tolist()
    return mat, barcodes, genes


def read_geo_sample(
    tar_path: str | Path, workdir: str | Path, keep_layers: bool = False
) -> ad.AnnData:
    """Read one GSE152766 sample archive into an AnnData of raw counts.

    The archive has separate spliced and unspliced matrices. The paper's nCount_RNA is
    their sum, so X is the sum here too. Set keep_layers to also keep the two parts
    (only useful for RNA velocity, and it triples memory).
    """
    tar_path = Path(tar_path)
    Path(workdir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        with tarfile.open(tar_path) as tf:
            tf.extractall(tmp, filter="data")
        spliced, barcodes, genes = _read_mtx_dir(next(Path(tmp).rglob("spliced_counts_filtered")))
        unspliced, barcodes_u, genes_u = _read_mtx_dir(
            next(Path(tmp).rglob("unspliced_counts_filtered"))
        )
    if barcodes != barcodes_u or genes != genes_u:
        raise ValueError(f"{tar_path.name}: spliced and unspliced files are not aligned")

    return ad.AnnData(
        X=spliced + unspliced,
        obs=pd.DataFrame(index=pd.Index(barcodes, name="barcode")),
        var=pd.DataFrame(index=pd.Index(genes, name="gene_id")),
        layers={"spliced": spliced, "unspliced": unspliced} if keep_layers else None,
    )


def read_data_s3(path: str | Path, sheet: str = "atlas meta data") -> pd.DataFrame:
    """Read the per-cell table from Data S3 (Shahan et al. 2022).

    The file is an .xltx template, which pandas won't open, so it is read with openpyxl.
    Row 1 is a title and row 2 holds the column names.
    """
    wb = openpyxl.load_workbook(path, read_only=True)
    rows = wb[sheet].iter_rows(min_row=2, values_only=True)
    header = next(rows)
    df = pd.DataFrame(list(rows), columns=header)
    wb.close()
    return df.dropna(axis=0, how="all")


def read_data_s3_legend(path: str | Path, sheet: str = "Legend for column name") -> pd.DataFrame:
    """Read the column descriptions sheet of Data S3."""
    wb = openpyxl.load_workbook(path, read_only=True)
    rows = [r[:2] for r in wb[sheet].iter_rows(min_row=3, values_only=True) if r[0]]
    wb.close()
    legend = pd.DataFrame(rows, columns=["column", "description"])
    legend["description"] = legend["description"].str.strip()
    return legend
