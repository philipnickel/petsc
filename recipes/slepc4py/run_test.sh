#!/bin/bash
# conda-forge's run_test (slepc4py-feedstock 8f0c9e2): the test suite, serial and on two processes.
set -ex
cd test
python3 -m unittest -v
mpiexec -n 2 python3 -m unittest -v
