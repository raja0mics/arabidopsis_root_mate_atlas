"""Readers for the raw inputs in data/raw/."""

from pathlib import Path

import openpyxl
import pandas as pd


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
