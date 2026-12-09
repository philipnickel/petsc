#pragma once

#include <petscvec.h>

/* SUBMANSEC = Vec */

#if PetscDefined(HAVE_OCCA)
  #include <occa.hpp>

PETSC_EXTERN PetscErrorCode VecOccaGetDevice(occa::device *);
PETSC_EXTERN PetscErrorCode VecOccaGetMemory(Vec, occa::memory *);
PETSC_EXTERN PetscErrorCode VecOccaRestoreMemory(Vec, occa::memory *);
PETSC_EXTERN PetscErrorCode VecOccaGetMemoryRead(Vec, occa::memory *);
PETSC_EXTERN PetscErrorCode VecOccaRestoreMemoryRead(Vec, occa::memory *);
PETSC_EXTERN PetscErrorCode VecOccaGetMemoryWrite(Vec, occa::memory *);
PETSC_EXTERN PetscErrorCode VecOccaRestoreMemoryWrite(Vec, occa::memory *);
PETSC_EXTERN PetscErrorCode VecOccaSetPadding(Vec, PetscInt);
PETSC_EXTERN PetscErrorCode VecOccaGetPadding(Vec, PetscInt *);
#endif
