#!/usr/bin/env bash
set -Eeuo pipefail

# Unattended remote wrapper for the four-task manipulation completion matrix.
# Required paths are environment variables so no host address or credential is
# stored in the repository.

: "${SAFE_HUMANOID_ROOT:?set SAFE_HUMANOID_ROOT to the runtime checkout}"
: "${MANIPULATION_CLEAN_ROOT:?set MANIPULATION_CLEAN_ROOT to the selected Clean runs}"
: "${MANIPULATION_OUTPUT_ROOT:?set MANIPULATION_OUTPUT_ROOT to fast local storage}"
: "${MANIPULATION_EXPORT_DIR:?set MANIPULATION_EXPORT_DIR to persistent storage}"

mkdir -p "${MANIPULATION_EXPORT_DIR}"
STATUS_PATH="${MANIPULATION_EXPORT_DIR}/$(basename "${MANIPULATION_OUTPUT_ROOT}").status.json"
STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

write_status() {
    local status="$1"
    local exit_code="$2"
    local completed_utc
    completed_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf '{\n  "status": "%s",\n  "exit_code": %s,\n  "started_utc": "%s",\n  "updated_utc": "%s",\n  "output_root": "%s"\n}\n' \
        "${status}" "${exit_code}" "${STARTED_UTC}" "${completed_utc}" \
        "${MANIPULATION_OUTPUT_ROOT}" > "${STATUS_PATH}"
}

archive_results() {
    local exit_code="$1"
    local parent name bundle
    parent="$(dirname "${MANIPULATION_OUTPUT_ROOT}")"
    name="$(basename "${MANIPULATION_OUTPUT_ROOT}")"
    bundle="${parent}/${name}-portable.tar.gz"
    if [[ -d "${MANIPULATION_OUTPUT_ROOT}" ]]; then
        # Periodic training checkpoints and validation rollouts are omitted.
        # The pipeline separately materializes every selected checkpoint.
        tar -czf "${bundle}" \
            --exclude="${name}/train" \
            --exclude="${name}/validation" \
            -C "${parent}" "${name}"
        cp "${bundle}" "${MANIPULATION_EXPORT_DIR}/"
    fi
    return 0
}

finish() {
    local exit_code=$?
    trap - EXIT
    if [[ ${exit_code} -eq 0 ]]; then
        write_status completed 0
    else
        write_status failed "${exit_code}"
    fi
    archive_results "${exit_code}"
    exit "${exit_code}"
}
trap finish EXIT

write_status running 0
cd "${SAFE_HUMANOID_ROOT}"
source .venv/bin/activate
export TERM=xterm-256color
export OMNI_KIT_ACCEPT_EULA=YES
export LD_LIBRARY_PATH="/mnt/afs/250010179/.sysdeps/root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"

python scripts/manipulation/run_completion_matrix.py \
    --clean-root "${MANIPULATION_CLEAN_ROOT}" \
    --output-root "${MANIPULATION_OUTPUT_ROOT}"
