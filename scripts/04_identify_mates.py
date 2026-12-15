"""Step 04: identify the Arabidopsis MATE family with HMMER and reconcile the count.

Method
  - Proteome: Ensembl Plants release 63, Arabidopsis thaliana TAIR10, all isoforms.
  - Profile: Pfam PF01554 (MatE), from InterPro.
  - hmmsearch (pyhmmer) of every isoform; each gene is represented by its best isoform.
  - Primary call: the Pfam gathering threshold (GA), the curated cutoff Pfam uses for
    family membership. Genes just below GA are listed, not silently dropped.
  - Sensitivity check: how the count changes with a plain E-value cutoff.
  - Sanity check: MATE genes with published functions must all be recovered.

The count is compared with the published family size of 56 (the reference count the
project owner used earlier; the literature reports 56-58 depending on annotation).

Usage: python scripts/04_identify_mates.py   (from the repository root)
"""

import anndata as ad
import pandas as pd

from mate_atlas.config import load_config, repo_path
from mate_atlas.mates import search_mate_domains, summarise_by_gene


def main() -> None:
    cfg = load_config()
    tables = repo_path(cfg["paths"]["tables"])
    mcfg = cfg["mate"]

    hits = search_mate_domains(
        repo_path(cfg["inputs"]["proteome"]), repo_path(cfg["inputs"]["mate_hmm"])
    )
    genes = summarise_by_gene(hits)
    print(f"Proteins with any MatE hit (E <= 10): {len(hits):,}; genes: {len(genes):,}")
    print(f"Pfam gathering thresholds: sequence {genes.ga_seq[0]}, domain {genes.ga_dom[0]}")

    mates = genes[genes["passes_ga"]].copy()
    # MATE transporters are ~12-TM proteins of ~450-600 aa with two MatE domains. A hit far
    # shorter than that is flagged as a likely fragment. NOTE: this length rule was added
    # after seeing the hits (one 171-aa hit next to DTX1), so it is a reconciliation aid,
    # not an independent test.
    mates["likely_fragment"] = mates["protein_length"] < mcfg["min_full_length_aa"]
    near = genes[~genes["passes_ga"]].head(10)
    n = len(mates)
    print(f"\nMATE genes at the Pfam gathering threshold: {n} (published reference: "
          f"{mcfg['published_count']})")  # fmt: skip
    frag = mates[mates["likely_fragment"]]
    print(
        f"Full-length (>= {mcfg['min_full_length_aa']} aa): {n - len(frag)}; likely "
        f"fragments: {len(frag)} {frag[['gene_id', 'protein_length']].values.tolist()}"
    )

    # Sensitivity: count under plain E-value cutoffs.
    sens = pd.DataFrame(
        [dict(cutoff=f"E <= {e:g}", n_genes=int((genes["seq_evalue"] <= e).sum()))
         for e in [1e-50, 1e-20, 1e-10, 1e-5, 1e-3]]
        + [dict(cutoff="Pfam GA (primary)", n_genes=n),
           dict(cutoff="Pfam GA, full-length only", n_genes=n - len(frag))]
    )  # fmt: skip
    print(sens.to_string(index=False))

    # Gene-by-gene comparison with the owner's reference list of 56 MATEs.
    ref_path = repo_path(mcfg["reference_ids"])
    ref = {ln.strip() for ln in ref_path.read_text().splitlines() if ln.strip()[:2] == "AT"}
    ours = set(mates["gene_id"])
    mates["in_reference_56"] = mates["gene_id"].isin(ref)
    print(
        f"\nReference list: {len(ref)} genes; shared {len(ours & ref)}; "
        f"only in HMMER: {sorted(ours - ref)}; only in reference: {sorted(ref - ours)}"
    )

    # Sanity: genes with published MATE functions must be in the set.
    known = pd.DataFrame(mcfg["known_mates"])
    known["found"] = known["gene_id"].isin(mates["gene_id"])
    print("\nKnown MATEs recovered:\n" + known.to_string(index=False))

    # Are the MATE genes present in the atlas count matrix, and detected at all?
    atlas = ad.read_h5ad(repo_path(cfg["processed"]["wt_atlas_counts"]), backed="r")
    in_atlas = mates["gene_id"].isin(atlas.var_names)
    detected = pd.Series(0, index=mates["gene_id"])
    ids = mates.loc[in_atlas, "gene_id"].tolist()
    x = atlas[:, ids].to_memory().X
    detected.loc[ids] = (x > 0).sum(axis=0).A1 if hasattr(x, "toarray") else (x > 0).sum(0)
    mates["in_atlas_matrix"] = in_atlas.to_numpy()
    mates["atlas_cells_detected"] = detected.loc[mates["gene_id"]].to_numpy()
    mates["atlas_pct_cells_detected"] = 100 * mates["atlas_cells_detected"] / atlas.n_obs
    print(f"\nIn atlas matrix: {int(in_atlas.sum())}/{n}; "
          f"detected in >=1% of cells: {(mates.atlas_pct_cells_detected >= 1).sum()}")  # fmt: skip

    cols = ["gene_id", "symbol", "protein_id", "protein_length", "seq_score", "seq_evalue",
            "n_domains_ga", "best_domain_score"]  # fmt: skip
    mates.sort_values("gene_id")[
        cols
        + [
            "likely_fragment",
            "in_reference_56",
            "in_atlas_matrix",
            "atlas_cells_detected",
            "atlas_pct_cells_detected",
        ]
    ].to_csv(tables / "04_mate_genes.tsv", sep="\t", index=False)
    near[cols].to_csv(tables / "04_mate_near_threshold.tsv", sep="\t", index=False)
    sens.to_csv(tables / "04_mate_count_sensitivity.tsv", sep="\t", index=False)
    known.to_csv(tables / "04_known_mates_recovered.tsv", sep="\t", index=False)
    print("\nBest genes below GA:\n" + near[cols].to_string(index=False))


if __name__ == "__main__":
    main()
