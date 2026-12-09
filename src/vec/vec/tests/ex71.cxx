static char help[] = "Tests VecOccaSetPadding(): OCCA memory past the local values, kept by VecDuplicate() and left alone by the vector operations.\n\n";

#include <petscvec.h>
#include <petscvec_occa.hpp>

int main(int argc, char **argv)
{
  Vec          x, y;
  occa::memory m;
  PetscInt     n = 100, padding = 7, got, N;
  PetscScalar  dot;
  PetscBool    single = PETSC_FALSE;
  float       *f      = NULL;
  PetscScalar *a      = NULL;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  PetscCall(VecCreate(PETSC_COMM_WORLD, &x));
  PetscCall(VecSetSizes(x, n, PETSC_DECIDE));
  PetscCall(VecSetFromOptions(x));
  PetscCall(PetscObjectTypeCompareAny((PetscObject)x, &single, VECSEQOCCASINGLE, VECMPIOCCASINGLE, ""));
  PetscCall(VecSet(x, 1.0)); // on the device: the padding comes after the values already there
  PetscCall(VecOccaSetPadding(x, padding));
  PetscCall(VecDuplicate(x, &y));
  PetscCall(VecOccaGetPadding(y, &got));
  PetscCheck(got == padding, PETSC_COMM_SELF, PETSC_ERR_PLIB, "VecDuplicate() lost the padding: %" PetscInt_FMT, got);
  // The padding of both is the caller's: mark it, then work on the vectors
  for (Vec v : {x, y}) {
    PetscCall(VecOccaGetMemory(v, &m));
    PetscCheck((PetscInt)m.length() >= n + padding, PETSC_COMM_SELF, PETSC_ERR_PLIB, "OCCA memory of %zu entries", (size_t)m.length());
    if (single) f = m.ptr<float>();
    else a = m.ptr<PetscScalar>();
    for (PetscInt i = n; i < n + padding; i++) {
      if (single) f[i] = -7.0f;
      else a[i] = -7.0;
    }
    PetscCall(VecOccaRestoreMemory(v, &m));
  }
  PetscCall(VecSet(y, 2.0));
  PetscCall(VecAXPY(y, 3.0, x));
  PetscCall(VecScale(x, 0.5));
  PetscCall(VecCopy(y, x));
  PetscCall(VecDot(x, y, &dot));
  PetscCall(VecGetSize(x, &N));
  for (Vec v : {x, y}) {
    PetscCall(VecOccaGetMemoryRead(v, &m));
    if (single) f = m.ptr<float>();
    else a = m.ptr<PetscScalar>();
    for (PetscInt i = 0; i < n + padding; i++) {
      const PetscReal value = single ? (PetscReal)f[i] : PetscRealPart(a[i]);

      PetscCheck(value == (i < n ? 5.0 : -7.0), PETSC_COMM_SELF, PETSC_ERR_PLIB, "Entry %" PetscInt_FMT " is %g", i, (double)value);
    }
    PetscCall(VecOccaRestoreMemoryRead(v, &m));
  }
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "(x, y) / N = %g\n", (double)(PetscRealPart(dot) / N)));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&y));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  build:
    requires: occa !complex

  testset:
    output_file: output/ex71_1.out
    nsize: {{1 2}}
    test:
      suffix: occa
      args: -vec_type occa
    test:
      suffix: single
      args: -vec_type occasingle

TEST*/
