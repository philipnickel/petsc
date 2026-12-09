static char help[] = "Tests KSPCHEBYSHEV and PCJACOBI on vectors without a host array (VECOCCASINGLE).\n\n";

/*
  A MATSHELL applies A = D + u u^T on vectors of the type given by -vec_type (VECOCCASINGLE by default:
  float values on the device, no PetscScalar array). Its setup reads no values on the host:

  - KSPCHEBYSHEV estimates the extreme eigenvalues from the noisy right-hand side (KSPSetNoisy_Private()),
  - PCJACOBI checks the diagonal for zeros (with VecMin() and VecMax()), and replaces them by 1.

  The solve of A x = A 1 converges, and a zero on the diagonal is replaced by 1 in the PCJACOBI that
  the second operator gets.
*/

#include <petscksp.h>

typedef struct {
  Vec d, u; // the diagonal D and the vector u of A = D + u u^T
} Shell;

static PetscErrorCode MatMult_Shell(Mat A, Vec x, Vec y)
{
  Shell      *s;
  PetscScalar a;

  PetscFunctionBeginUser;
  PetscCall(MatShellGetContext(A, &s));
  PetscCall(VecPointwiseMult(y, s->d, x));
  PetscCall(VecDot(x, s->u, &a));
  PetscCall(VecAXPY(y, a, s->u));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetDiagonal_Shell(Mat A, Vec diag)
{
  Shell *s;

  PetscFunctionBeginUser;
  PetscCall(MatShellGetContext(A, &s));
  PetscCall(VecPointwiseMult(diag, s->u, s->u));
  PetscCall(VecAXPY(diag, 1.0, s->d));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// The shell of A = D + u u^T, D_i = 1 + (i mod 50) and u_i = 0.1, with D_0 = u_0 = 0 if zero is true
static PetscErrorCode CreateShell(PetscInt n, VecType type, PetscBool zero, Shell *s, Mat *A)
{
  Vec      host;
  PetscInt lo, hi;

  PetscFunctionBeginUser;
  PetscCall(VecCreate(PETSC_COMM_WORLD, &host));
  PetscCall(VecSetSizes(host, PETSC_DECIDE, n));
  PetscCall(VecSetType(host, VECSTANDARD));
  PetscCall(VecGetOwnershipRange(host, &lo, &hi));
  PetscCall(VecCreate(PETSC_COMM_WORLD, &s->d));
  PetscCall(VecSetSizes(s->d, hi - lo, n));
  PetscCall(VecSetType(s->d, type));
  PetscCall(VecDuplicate(s->d, &s->u));
  for (PetscInt i = lo; i < hi; i++) PetscCall(VecSetValue(host, i, zero && i == 0 ? 0.0 : 1.0 + (PetscScalar)(i % 50), INSERT_VALUES));
  PetscCall(VecAssemblyBegin(host));
  PetscCall(VecAssemblyEnd(host));
  PetscCall(VecCopyCast(host, s->d));
  for (PetscInt i = lo; i < hi; i++) PetscCall(VecSetValue(host, i, zero && i == 0 ? 0.0 : 0.1, INSERT_VALUES));
  PetscCall(VecAssemblyBegin(host));
  PetscCall(VecAssemblyEnd(host));
  PetscCall(VecCopyCast(host, s->u));
  PetscCall(VecDestroy(&host));
  PetscCall(MatCreateShell(PETSC_COMM_WORLD, hi - lo, hi - lo, n, n, s, A));
  PetscCall(MatShellSetVecType(*A, type));
  PetscCall(MatShellSetOperation(*A, MATOP_MULT, (PetscErrorCodeFn *)MatMult_Shell));
  PetscCall(MatShellSetOperation(*A, MATOP_GET_DIAGONAL, (PetscErrorCodeFn *)MatGetDiagonal_Shell));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  Shell              s, sz;
  Mat                A, Az;
  KSP                ksp;
  PC                 pc;
  Vec                x, b, r, host;
  PetscInt           n = 200, lo, nlocal;
  PetscReal          rnorm, bnorm;
  PetscScalar        first;
  const PetscScalar *a;
  char               type[256] = VECOCCASINGLE;
  KSPConvergedReason reason;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-vec_type", type, sizeof(type), NULL));

  // KSPCHEBYSHEV + PCJACOBI with eigenvalue estimates from the noisy right-hand side
  PetscCall(CreateShell(n, type, PETSC_FALSE, &s, &A));
  PetscCall(MatCreateVecs(A, &x, &b));
  PetscCall(VecDuplicate(b, &r));
  PetscCall(VecSet(x, 1.0));
  PetscCall(MatMult(A, x, b));
  PetscCall(VecSet(x, 0.0));
  PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
  PetscCall(KSPSetOperators(ksp, A, A));
  PetscCall(KSPSetType(ksp, KSPCHEBYSHEV));
  PetscCall(KSPChebyshevEstEigSet(ksp, 0.0, 0.1, 0.0, 1.1));
  PetscCall(KSPChebyshevEstEigSetUseNoisy(ksp, PETSC_TRUE));
  PetscCall(KSPSetTolerances(ksp, 1e-5, PETSC_CURRENT, PETSC_CURRENT, 200));
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCSetType(pc, PCJACOBI));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(KSPSolve(ksp, b, x));
  PetscCall(KSPGetConvergedReason(ksp, &reason));
  PetscCall(MatMult(A, x, r));
  PetscCall(VecAXPY(r, -1.0, b));
  PetscCall(VecNorm(r, NORM_2, &rnorm));
  PetscCall(VecNorm(b, NORM_2, &bnorm));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Chebyshev converged: %s, relative residual below 1e-4: %s\n", reason > 0 ? "yes" : "no", rnorm < 1e-4 * bnorm ? "yes" : "no"));

  // PCJACOBI on an operator with a zero on the diagonal: 1 there
  PetscCall(CreateShell(n, type, PETSC_TRUE, &sz, &Az));
  PetscCall(PCSetOperators(pc, Az, Az));
  PetscCall(PCSetUp(pc));
  PetscCall(VecSet(b, 1.0));
  PetscCall(PCApply(pc, b, x));
  PetscCall(VecGetLocalSize(x, &nlocal));
  PetscCall(VecCreate(PETSC_COMM_WORLD, &host));
  PetscCall(VecSetSizes(host, nlocal, n));
  PetscCall(VecSetType(host, VECSTANDARD));
  PetscCall(VecCopyCast(x, host));
  PetscCall(VecGetOwnershipRange(host, &lo, NULL));
  PetscCall(VecGetArrayRead(host, &a));
  first = lo == 0 ? a[0] : 1.0;
  PetscCall(VecRestoreArrayRead(host, &a));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "zero on the diagonal replaced by 1: %s\n", first == 1.0 ? "yes" : "no"));

  PetscCall(VecDestroy(&host));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(VecDestroy(&r));
  PetscCall(KSPDestroy(&ksp));
  PetscCall(MatDestroy(&A));
  PetscCall(MatDestroy(&Az));
  PetscCall(VecDestroy(&s.d));
  PetscCall(VecDestroy(&s.u));
  PetscCall(VecDestroy(&sz.d));
  PetscCall(VecDestroy(&sz.u));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  build:
    requires: occa double !complex

  testset:
    output_file: output/ex93_1.out
    nsize: {{1 2}}
    test:
      suffix: host
      args: -vec_type standard
    test:
      suffix: occasingle
      args: -vec_type occasingle
    test:
      suffix: occa
      args: -vec_type occa

TEST*/
