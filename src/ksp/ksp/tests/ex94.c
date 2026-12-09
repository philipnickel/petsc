static char help[] = "Tests KSPCG on double-float vectors (VECSEQOCCADF) to double precision accuracy.\n\n";

/*
  A MATSHELL applies A = D + u u^T, D_i = 1 + (kappa - 1) i / (n - 1) and u_i = 0.1, with vector operations of the
  type given by -vec_type (VECSEQOCCADF by default). CG solves A x = A 1 to -ksp_rtol 1e-12. The true residual and
  the error are computed again in double on VECSEQ copies: with double-float vectors both reach double precision
  levels, which a float Krylov method cannot.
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

// the shell on vectors of the given type, from its VECSEQ vectors d and u
static PetscErrorCode CreateShell(Vec d, Vec u, VecType type, Shell *s, Mat *A)
{
  PetscInt n;

  PetscFunctionBeginUser;
  PetscCall(VecGetSize(d, &n));
  PetscCall(VecCreate(PETSC_COMM_SELF, &s->d));
  PetscCall(VecSetSizes(s->d, n, n));
  PetscCall(VecSetType(s->d, type));
  PetscCall(VecDuplicate(s->d, &s->u));
  PetscCall(VecCopyCast(d, s->d));
  PetscCall(VecCopyCast(u, s->u));
  PetscCall(MatCreateShell(PETSC_COMM_SELF, n, n, n, n, s, A));
  PetscCall(MatShellSetVecType(*A, type));
  PetscCall(MatShellSetOperation(*A, MATOP_MULT, (PetscErrorCodeFn *)MatMult_Shell));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  Shell              s, h;
  Mat                A, Ah;
  KSP                ksp;
  Vec                d, u, x, b, xh, bh, rh;
  PetscInt           n         = 1000, its;
  PetscReal          kappa     = 1e3, rnorm, bnorm, err;
  char               type[256] = VECSEQOCCADF;
  KSPConvergedReason reason;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-kappa", &kappa, NULL));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-vec_type", type, sizeof(type), NULL));
  PetscCall(VecCreateSeq(PETSC_COMM_SELF, n, &d));
  PetscCall(VecDuplicate(d, &u));
  for (PetscInt i = 0; i < n; i++) PetscCall(VecSetValue(d, i, 1.0 + (kappa - 1.0) * i / PetscMax(n - 1, 1), INSERT_VALUES));
  PetscCall(VecAssemblyBegin(d));
  PetscCall(VecAssemblyEnd(d));
  PetscCall(VecSet(u, 0.1));
  PetscCall(CreateShell(d, u, VECSEQ, &h, &Ah));
  PetscCall(CreateShell(d, u, type, &s, &A));

  // b = A 1 in double, then CG on the vector type
  PetscCall(MatCreateVecs(Ah, &xh, &bh));
  PetscCall(VecDuplicate(bh, &rh));
  PetscCall(VecSet(xh, 1.0));
  PetscCall(MatMult(Ah, xh, bh));
  PetscCall(MatCreateVecs(A, &x, &b));
  PetscCall(VecCopyCast(bh, b));
  PetscCall(KSPCreate(PETSC_COMM_SELF, &ksp));
  PetscCall(KSPSetOperators(ksp, A, A));
  PetscCall(KSPSetType(ksp, KSPCG));
  PetscCall(KSPSetTolerances(ksp, 1e-12, PETSC_CURRENT, PETSC_CURRENT, 10000));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(KSPSolve(ksp, b, x));
  PetscCall(KSPGetConvergedReason(ksp, &reason));
  PetscCall(KSPGetIterationNumber(ksp, &its));

  // true residual and error in double
  PetscCall(VecCopyCast(x, xh));
  PetscCall(MatMult(Ah, xh, rh));
  PetscCall(VecAYPX(rh, -1.0, bh));
  PetscCall(VecNorm(rh, NORM_2, &rnorm));
  PetscCall(VecNorm(bh, NORM_2, &bnorm));
  PetscCall(VecShift(xh, -1.0));
  PetscCall(VecNorm(xh, NORM_INFINITY, &err));
  PetscCall(PetscInfo(NULL, "%" PetscInt_FMT " iterations, true relative residual %g, error %g\n", its, (double)(rnorm / bnorm), (double)err));
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "CG converged: %s, true relative residual below 1e-11: %s, error below 1e-7: %s\n", reason > 0 ? "yes" : "no", rnorm < 1e-11 * bnorm ? "yes" : "no", err < 1e-7 ? "yes" : "no"));

  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(VecDestroy(&xh));
  PetscCall(VecDestroy(&bh));
  PetscCall(VecDestroy(&rh));
  PetscCall(KSPDestroy(&ksp));
  PetscCall(MatDestroy(&A));
  PetscCall(MatDestroy(&Ah));
  PetscCall(VecDestroy(&s.d));
  PetscCall(VecDestroy(&s.u));
  PetscCall(VecDestroy(&h.d));
  PetscCall(VecDestroy(&h.u));
  PetscCall(VecDestroy(&d));
  PetscCall(VecDestroy(&u));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  build:
    requires: occa double !complex

  testset:
    output_file: output/ex94_1.out
    test:
      suffix: seq
      args: -vec_type seq
    test:
      suffix: occadf
      args: -vec_type seqoccadf
    test:
      suffix: occadf_large
      args: -vec_type seqoccadf -n 100000

TEST*/
