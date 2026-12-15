#!/usr/bin/env bash
# Fetch every input file listed in config/download_manifest.tsv into data/raw/.
#
# Sources (cite in README and figure captions):
#   Shahan et al. 2022, Dev Cell 57:543-560, doi:10.1016/j.devcel.2022.01.008
#   NCBI GEO GSE152766 (per-sample filtered count matrices, series SOFT file)
#   EBI Single Cell Expression Atlas E-GEOD-152766 (re-processed AnnData + metadata)
#
# Behaviour:
#   - resumes partial downloads (wget -c) and skips files that are already complete
#   - checks the downloaded size against the server's Content-Length
#   - writes md5 checksums to data/raw/MD5SUMS.txt
#
# Usage: bash scripts/download_data.sh [manifest]   (run from the repository root)
set -euo pipefail

MANIFEST="${1:-config/download_manifest.tsv}"
RAW_DIR="data/raw"
LOG="${RAW_DIR}/download_log.tsv"
mkdir -p "${RAW_DIR}"
[[ -f "${LOG}" ]] || printf "date\tdest\tbytes\turl\n" > "${LOG}"

remote_size() {
    # Content-Length after following redirects; empty if the server does not report it.
    # Retries because the EBI server sometimes refuses a connection (curl exit 7).
    local headers=""
    for _ in 1 2 3 4 5; do
        if headers="$(curl -sIL --max-time 60 "$1")"; then break; fi
        sleep 10
    done
    printf "%s" "${headers}" | tr -d '\r' | awk 'tolower($1)=="content-length:"{n=$2} END{print n}'
}

grep -v '^#' "${MANIFEST}" | while IFS=$'\t' read -r source url dest; do
    [[ -z "${url}" ]] && continue
    out="${RAW_DIR}/${dest}"
    mkdir -p "$(dirname "${out}")"
    expected="$(remote_size "${url}")"

    if [[ -f "${out}" && -n "${expected}" && "$(stat -c %s "${out}")" == "${expected}" ]]; then
        echo "[skip] ${dest} (complete)"
        continue
    fi
    if [[ -z "${expected}" && -s "${out}" ]]; then
        # Server gives no size (e.g. generated zip): keep the existing copy; delete it to refetch.
        echo "[skip] ${dest} (exists; server reports no size)"
        continue
    fi

    echo "[get ] ${dest} (${expected:-unknown} bytes) from ${source}"
    # The EBI server sometimes drops long connections; retry and resume where it stopped.
    for attempt in $(seq 1 10); do
        if wget -q -c --tries=3 --waitretry=10 --read-timeout=120 -O "${out}" "${url}"; then
            break
        fi
        echo "[retry] ${dest} attempt ${attempt} failed; resuming in 30 s" >&2
        sleep 30
    done

    actual="$(stat -c %s "${out}")"
    if [[ -n "${expected}" && "${actual}" != "${expected}" ]]; then
        echo "[FAIL] ${dest}: got ${actual} bytes, expected ${expected}" >&2
        exit 1
    fi
    printf "%s\t%s\t%s\t%s\n" "$(date -Iseconds)" "${dest}" "${actual}" "${url}" >> "${LOG}"
done

echo "Computing md5 checksums..."
(cd "${RAW_DIR}" && find ebi geo $(test -d paper && echo paper) $(test -d reference && echo reference) -type f ! -name "*.part" -print0 | sort -z | xargs -0 md5sum > MD5SUMS.txt)
echo "Done. Checksums in ${RAW_DIR}/MD5SUMS.txt"
