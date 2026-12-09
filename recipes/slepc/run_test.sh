#!/bin/bash
# conda-forge's run_test.sh (slepc-feedstock f8d6e6f), without its CUDA branch.
set -e

pkg-config --cflags SLEPc
pkg-config --libs   SLEPc

# Fix gethostbyname() issues in Azure Pipelines
if [[ $(uname) == Darwin ]]; then
    export HYDRA_IFACE=lo0
fi

export PETSC_DIR=${PREFIX}
export SLEPC_DIR=${PREFIX}
cd "tests"
make test10
make test14f

make runtest10 MPIEXEC=mpiexec
make runtest14f MPIEXEC=mpiexec
