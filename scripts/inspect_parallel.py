import argparse

import numpy as np
from numba import config, get_num_threads

from acoustic_waves.solver import parallel_update, serial_update


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect fresh Numba specializations.")
    parser.add_argument(
        "--types", action="store_true", help="also print both kernels' type reports"
    )
    args = parser.parse_args()
    print(f"effective_threads={get_num_threads()} maximum_threads={config.NUMBA_NUM_THREADS}")
    for dtype in (np.float32, np.float64):
        curr = np.ones((31, 43), dtype=dtype)
        prev, nxt = curr.copy(), np.empty_like(curr)
        fluid = np.ones(curr.shape, dtype=bool)
        a = np.full_like(curr, 2)
        b = np.full_like(curr, -1)
        d = np.full_like(curr, 0.1)
        serial_update(prev, curr, nxt, fluid, a, b, d)
        parallel_update(prev, curr, nxt, fluid, a, b, d)
    # Cached overloads can lack the metadata needed by parallel_diagnostics.
    parallel_update.recompile()
    parallel_update.parallel_diagnostics(level=4)
    if args.types:
        serial_update.inspect_types()
        parallel_update.inspect_types()


if __name__ == "__main__":
    main()
