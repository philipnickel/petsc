#pragma once

#include <petscdevice.h>

/* MANSEC = Sys */
/* SUBMANSEC = Device */

#if PetscDefined(HAVE_OCCA) && defined(__cplusplus)
  #include <occa.hpp>

PETSC_EXTERN PetscErrorCode PetscDeviceContextGetOCCADevice(PetscDeviceContext, occa::device *);
PETSC_EXTERN PetscErrorCode PetscDeviceContextGetOCCAStream(PetscDeviceContext, occa::stream *);
#endif
