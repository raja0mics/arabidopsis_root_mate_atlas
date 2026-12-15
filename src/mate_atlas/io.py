"""Readers for the raw inputs in data/raw/."""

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
    """Read one 10x-style folder (matrix.mtx, barcodes.tsv, genes.tsv).

    Returns the matrix as cells x genes CSR (float32), the barcodes and the gene ids.
    """
    mat = scipy.io.mmread(directory / "matrix.mtx").T.tocsr().astype(np.float32)
    barcodes = pd.read_csv(directory / "barcodes.tsv", header=None)[0].tolist()
    genes = pd.read_csv(directory / "genes.tsv", header=None, sep="\t")[0].tolist()
    return mat, barcodes, genes


def read_geo_sample(
    tar_path: str | Path, workdir: str | Path, keep_layers: bool = False
) -> ad.AnnData:
    """Read one GSE152766 per-sample archive (``GSM..._<sample>_mtx.tar.gz``).

    Each archive holds filtered spliced and unspliced count matrices for the same
    cells and genes. As in Shahan et al. 2022 (where nCount_RNA = spliced + unspliced),
    the total count matrix ``X`` is their sum. With ``keep_layers=True`` the two parts
    are also kept as layers (triples memory; only needed for RNA velocity).

    The archive is unpacked into a temporary folder inside ``workdir`` (with tarfile's
    ``data`` filter, which refuses absolute paths and links) and removed afterwards.

    Returns
    -------
    AnnData (cells x genes) with raw counts, ``obs_names`` = barcodes without suffix.
    """
    tar_path = Path(tar_path)
    Path(workdir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        with tarfile.open(tar_path) as tf:
            tf.extractall(tmp, filter="data")
        spliced_dir = next(Path(tmp).rglob("spliced_counts_filtered"))
        unspliced_dir = next(Path(tmp).rglob("unspliced_counts_filtered"))
        spliced, barcodes, genes = _read_mtx_dir(spliced_dir)
        unspliced, barcodes_u, genes_u = _read_mtx_dir(unspliced_dir)
    if barcodes != barcodes_u or genes != genes_u:
        raise ValueError(f"{tar_path.name}: spliced and unspliced files are not aligned")

    adata = ad.AnnData(
        X=spliced + unspliced,
        obs=pd.DataFrame(index=pd.Index(barcodes, name="barcode")),
        var=pd.DataFrame(index=pd.Index(genes, name="gene_id")),
        layers={"spliced": spliced, "unspliced": unspliced} if keep_layers else None,
    )
    return adata


def read_data_s3(path: str | Path, sheet: str = "atlas meta data") -> pd.DataFrame:
    """Read Shahan et al. 2022 Data S3 (per-cell metadata of the wild-type atlas).

    The sheet has a one-line title in row 1 and the column names in row 2, so the
    header is taken from row 2. The file is an Excel template (.xltx), which pandas
    does not open directly, so rows are streamed with openpyxl in read-only mode.

    Parameters
    ----------
    path
        Path to ``SuppData3_complete.xltx``.
    sheet
        Worksheet holding the per-cell table.

    Returns
    -------
    DataFrame with one row per atlas cell and the authors' column names.
    """
    wb = openpyxl.load_workbook(path, read_only=True)
    rows = wb[sheet].iter_rows(min_row=2, values_only=True)
    header = next(rows)
    df = pd.DataFrame(list(rows), columns=header)
    wb.close()
    return df.dropna(axis=0, how="all")


def read_data_s3_legend(path: str | Path, sheet: str = "Legend for column name") -> pd.DataFrame:
    """Read the column legend sheet of Data S3 as a two-column DataFrame (column, description)."""
    wb = openpyxl.load_workbook(path, read_only=True)
    rows = [r[:2] for r in wb[sheet].iter_rows(min_row=3, values_only=True) if r[0]]
    wb.close()
    legend = pd.DataFrame(rows, columns=["column", "description"])
    legend["description"] = legend["description"].str.strip()
    return legend
