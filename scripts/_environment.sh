# Shared environment for the experiment scripts.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

require_environment() {
    if [[ ! -x .venv/bin/python ]]; then
        printf '%s\n' 'Run ./scripts/setup.sh first.' >&2
        exit 1
    fi
}

run_experiment() {
    require_environment
    exec .venv/bin/python -u -m hnsw_study.experiment_queue --experiment "$@"
}
