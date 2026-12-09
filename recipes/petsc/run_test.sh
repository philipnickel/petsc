#!/bin/bash
# conda-forge's run_test.sh (petsc-feedstock 6750f0a), without its CUDA branch.
set -exu

export PETSC_DIR=${PREFIX}

# this seems to significantly improve performance for mpich
# on CI, at least
export FI_PROVIDER=tcp

pkg-config --validate PETSc
pkg-config --cflags PETSc | grep -v isystem
pkg-config --libs PETSc

# show petscvariables, etc.
cat $PREFIX/lib/petsc/conf/petscvariables

cd tests

make ex1
make ex1f

make runex1 MPIEXEC=mpiexec
make runex1f MPIEXEC=mpiexec

make exocca
make runexocca MPIEXEC=mpiexec
