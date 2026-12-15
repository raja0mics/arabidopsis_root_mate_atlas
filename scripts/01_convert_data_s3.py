"""Step 01: convert the paper's per-cell atlas metadata (Data S3) to a plain table.

Why: Data S3 is the only small source of the authors' final annotations
(celltype.anno, time.anno, consensus.time) for the 110,427 wild-type atlas cells.
The Excel template is slow to read, so it is converted once to a gzipped TSV in
data/interim/, and small summary tables go to results/tables/.

Source: Shahan et al. 2022, Dev Cell 57:543-560, doi:10.1016/j.devcel.2022.01.008, Data S3.

Usage: python scripts/01_convert_data_s3.py   (from the repository root)
"""

from mate_atlas.config import load_config, repo_path
from mate_atlas.io import read_data_s3, read_data_s3_legend


def main() -> None:
    cfg = load_config()
    src = repo_path(cfg["inputs"]["data_s3"])
    out_meta = repo_path(cfg["interim"]["atlas_cell_metadata"])
    tables = repo_path(cfg["paths"]["tables"])
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    meta = read_data_s3(src)
    legend = read_data_s3_legend(src)
    print(f"Data S3: {len(meta):,} cells x {meta.shape[1]} columns")

    meta.to_csv(out_meta, sep="\t", index=False)
    legend.to_csv(tables / "data_s3_column_legend.tsv", sep="\t", index=False)

    # Small summaries used to check the reproduction against the paper.
    by_sample = meta["orig.ident"].value_counts().rename_axis("sample").rename("n_cells")
    by_sample.to_csv(tables / "atlas_cells_per_sample.tsv", sep="\t")
    ct_zone = meta.pivot_table(
        index="celltype.anno",
        columns="time.anno",
        values="cell_barcode_id",
        aggfunc="count",
        fill_value=0,
    )
    ct_zone.to_csv(tables / "atlas_celltype_by_zone_counts.tsv", sep="\t")

    print(by_sample.to_string())
    print(ct_zone.to_string())
    print(f"Wrote {out_meta}")


if __name__ == "__main__":
    main()
