"""LTC vs CT-RNN trajectory length at initialisation. Pins BLAS to one thread before numpy loads: the work is
parallelised over draws with processes, and multi-threaded BLAS on small dense matrices only slows it down."""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
