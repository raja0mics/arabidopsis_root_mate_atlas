"""Find MATE genes in a proteome with the Pfam MatE profile (PF01554)."""

import gzip
import re
from pathlib import Path

import pandas as pd
import pyhmmer


def _text(x: str | bytes | None) -> str:
    # pyhmmer gives bytes in some versions and str in others
    if x is None:
        return ""
    return x.decode() if isinstance(x, bytes) else x


def _open(path: str | Path):
    path = Path(path)
    return gzip.open(path, "rb") if path.suffix == ".gz" else open(path, "rb")


def search_mate_domains(proteome: str | Path, hmm_path: str | Path) -> pd.DataFrame:
    """Run hmmsearch with the MatE profile and return one row per protein hit.

    The search is deliberately loose (E <= 10) so that genes just under the Pfam
    gathering threshold can still be inspected. The real cutoff is applied in
    summarise_by_gene. Gene ids and symbols are parsed from Ensembl FASTA headers.
    """
    with _open(hmm_path) as fh, pyhmmer.plan7.HMMFile(fh) as hmm_file:
        hmm = hmm_file.read()
    ga_seq, ga_dom = hmm.cutoffs.gathering

    alphabet = pyhmmer.easel.Alphabet.amino()
    with (
        _open(proteome) as fh,
        pyhmmer.easel.SequenceFile(fh, digital=True, alphabet=alphabet) as seq_file,
    ):
        seqs = seq_file.read_block()
    lengths = {_text(s.name): len(s) for s in seqs}

    rows = []
    for hits in pyhmmer.hmmsearch([hmm], seqs, E=10.0, domE=10.0):
        for hit in hits:
            desc = _text(hit.description)
            gene = re.search(r"gene:(\S+)", desc)
            symbol = re.search(r"gene_symbol:(\S+)", desc)
            name = _text(hit.name)
            rows.append(
                dict(
                    protein_id=name,
                    gene_id=gene.group(1) if gene else name.split(".")[0],
                    symbol=symbol.group(1) if symbol else "",
                    protein_length=lengths.get(name),
                    seq_score=hit.score,
                    seq_evalue=hit.evalue,
                    n_domains_ga=sum(d.score >= ga_dom for d in hit.domains),
                    best_domain_score=max(d.score for d in hit.domains),
                )
            )
    out = pd.DataFrame(rows)
    out["ga_seq"], out["ga_dom"] = ga_seq, ga_dom
    return out


def summarise_by_gene(hits: pd.DataFrame) -> pd.DataFrame:
    """Keep the best-scoring isoform per gene and mark which genes pass Pfam's GA.

    A gene passes if its sequence score and at least one domain reach the gathering
    threshold, which is the same rule Pfam uses for family membership.
    """
    best = (
        hits.sort_values("seq_score", ascending=False)
        .drop_duplicates("gene_id")
        .reset_index(drop=True)
    )
    best["passes_ga"] = (best["seq_score"] >= best["ga_seq"]) & (best["n_domains_ga"] >= 1)
    return best
