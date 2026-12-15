"""Identify MATE transporter genes from a proteome with the Pfam MatE profile (PF01554)."""

import gzip
import re
from pathlib import Path

import pandas as pd
import pyhmmer


def _text(x: str | bytes | None) -> str:
    """pyhmmer returns names as bytes in some versions and str in others."""
    if x is None:
        return ""
    return x.decode() if isinstance(x, bytes) else x


def _open(path: str | Path):
    """Open a plain or gzipped file in binary mode."""
    path = Path(path)
    return gzip.open(path, "rb") if path.suffix == ".gz" else open(path, "rb")


def search_mate_domains(proteome: str | Path, hmm_path: str | Path) -> pd.DataFrame:
    """Search every protein in ``proteome`` with the MatE HMM and report one row per protein.

    No score cutoff is applied here, so that proteins just below the Pfam gathering
    threshold remain visible; :func:`summarise_by_gene` applies the cutoffs.

    Parameters
    ----------
    proteome
        FASTA (optionally .gz) of all protein isoforms. Ensembl headers are expected,
        with ``gene:<AGI>`` and optionally ``gene_symbol:<name>`` in the description.
    hmm_path
        HMMER3 profile of Pfam PF01554 (optionally .gz).

    Returns
    -------
    DataFrame with protein id, gene id, symbol, protein length, full-sequence score and
    E-value, the number of MatE domains above the gathering threshold, and the
    profile's gathering thresholds (``ga_seq``, ``ga_dom``).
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
    """Collapse protein-level hits to one row per gene (its best-scoring isoform).

    Adds ``passes_ga``: the best isoform's full-sequence score reaches the Pfam
    gathering threshold and at least one domain does too. This is how Pfam itself
    decides family membership, so it is the primary call; the E-value is kept
    for the sensitivity check.
    """
    best = (
        hits.sort_values("seq_score", ascending=False)
        .drop_duplicates("gene_id")
        .reset_index(drop=True)
    )
    best["passes_ga"] = (best["seq_score"] >= best["ga_seq"]) & (best["n_domains_ga"] >= 1)
    return best
