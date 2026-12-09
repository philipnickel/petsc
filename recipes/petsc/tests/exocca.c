/* VECOCCA smoke test: a few device operations against values known on the host. */
#include <petscvec.h>

int main(int argc, char **argv)
{
  Vec         x, y;
  PetscScalar dot;
  PetscReal   nrm;
  PetscInt    n = 1000;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  PetscCall(VecCreate(PETSC_COMM_WORLD, &x));
  PetscCall(VecSetSizes(x, PETSC_DECIDE, n));
  PetscCall(VecSetType(x, VECOCCA));
  PetscCall(VecDuplicate(x, &y));
  PetscCall(VecSet(x, 2.0));
  PetscCall(VecSet(y, 1.0));
  PetscCall(VecAXPY(y, 3.0, x)); /* y = 7 */
  PetscCall(VecDot(x, y, &dot)); /* 14 n */
  PetscCall(VecNorm(y, NORM_2, &nrm));
  PetscCheck(PetscAbsScalar(dot - 14.0 * n) < 1e-10, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "VecDot() on VECOCCA gave %g", (double)PetscRealPart(dot));
  PetscCheck(PetscAbsReal(nrm - 7.0 * PetscSqrtReal((PetscReal)n)) < 1e-10, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "VecNorm() on VECOCCA gave %g", (double)nrm);
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "VECOCCA ok\n"));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&y));
  PetscCall(PetscFinalize());
  return 0;
}
