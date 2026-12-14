import pytest
from numba import config, get_num_threads, set_num_threads

from acoustic_waves.solver import parallel_update, serial_update


@pytest.fixture(params=[serial_update, parallel_update], ids=["serial", "parallel"])
def update(request):
    original = get_num_threads()
    try:
        set_num_threads(min(4, config.NUMBA_NUM_THREADS))
        yield request.param
    finally:
        set_num_threads(original)
