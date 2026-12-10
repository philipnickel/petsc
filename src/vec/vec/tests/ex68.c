static char help[] = "Tests VECSEQOCCADF, double-float values in OCCA memory, against VECSEQ in double.\n\n";

/*
  Every operation of VECSEQOCCADF runs on double-float copies of random vectors and on the VECSEQ originals.
  The results agree to about 48 bits: the test reports each operation whose relative difference exceeds tol
  (for the dot product, relative to |x| |y|).
  The 2-norm is also checked on vectors whose squares underflow or overflow the float range.
*/

#include <petscvec.h>

// relative difference between a double-float vector and a VECSEQ one, in the infinity norm
static PetscErrorCode Compare(const char *name, Vec df, Vec ref, PetscReal tol)
{
  Vec       c;
  PetscReal e, r;

  PetscFunctionBeginUser;
  PetscCall(VecDuplicate(ref, &c));
  PetscCall(VecCopyCast(df, c));
  PetscCall(VecAXPY(c, -1.0, ref));
  PetscCall(VecNorm(c, NORM_INFINITY, &e));
  PetscCall(VecNorm(ref, NORM_INFINITY, &r));
  if (e > tol * r) PetscCall(PetscPrintf(PETSC_COMM_SELF, "%s: relative difference %g\n", name, (double)(e / r)));
  PetscCall(VecDestroy(&c));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CompareScalar(const char *name, PetscReal df, PetscReal ref, PetscReal tol)
{
  PetscFunctionBeginUser;
  if (PetscAbsReal(df - ref) > tol * PetscAbsReal(ref)) PetscCall(PetscPrintf(PETSC_COMM_SELF, "%s: relative difference %g\n", name, (double)(PetscAbsReal(df - ref) / PetscAbsReal(ref))));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  const PetscScalar a = 1.0 / 3.0, b = -2.0 / 7.0;
  PetscInt          n   = 1000;
  PetscReal         tol = 1e-13, nd, nr, nds[2], nrs[2];
  PetscScalar       dd, dr;
  PetscPrecision    precision;
  PetscRandom       rand;
  Vec               x, y, w, X, Y, W;
  NormType          types[] = {NORM_1, NORM_2, NORM_INFINITY};
  const char       *names[] = {"norm 1", "norm 2", "norm infinity"};

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  PetscCall(PetscRandomCreate(PETSC_COMM_SELF, &rand));
  PetscCall(PetscRandomSetInterval(rand, -1.0, 1.0));
  PetscCall(VecCreateSeq(PETSC_COMM_SELF, n, &x));
  PetscCall(VecDuplicate(x, &y));
  PetscCall(VecDuplicate(x, &w));
  PetscCall(VecSetRandom(x, rand));
  PetscCall(VecSetRandom(y, rand));
  PetscCall(VecCreate(PETSC_COMM_SELF, &X));
  PetscCall(VecSetSizes(X, n, n));
  PetscCall(VecSetType(X, VECSEQOCCADF));
  PetscCall(VecGetPrecision(X, &precision));
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "precision %s\n", PetscPrecisionTypes[precision]));
  PetscCall(VecDuplicate(X, &Y));
  PetscCall(VecDuplicate(X, &W));
  PetscCall(VecCopyCast(x, X));
  PetscCall(VecCopyCast(y, Y));
  PetscCall(Compare("copy cast", X, x, 0.0));

  PetscCall(VecDot(X, Y, &dd));
  PetscCall(VecDot(x, y, &dr));
  // the dot product cancels: compare relative to |x| |y|, which bounds its rounding error
  PetscCall(VecNorm(x, NORM_2, &nr));
  PetscCall(VecNorm(y, NORM_2, &nd));
  if (PetscAbsScalar(dd - dr) > tol * nr * nd) PetscCall(PetscPrintf(PETSC_COMM_SELF, "dot: difference %g relative to |x| |y|\n", (double)(PetscAbsScalar(dd - dr) / (nr * nd))));
  for (PetscInt t = 0; t < 3; ++t) {
    PetscCall(VecNorm(X, types[t], &nd));
    PetscCall(VecNorm(x, types[t], &nr));
    PetscCall(CompareScalar(names[t], nd, nr, tol));
  }
  PetscCall(VecNorm(X, NORM_1_AND_2, nds));
  PetscCall(VecNorm(x, NORM_1_AND_2, nrs));
  PetscCall(CompareScalar("norm 1 and 2", nds[0] + nds[1], nrs[0] + nrs[1], tol));

  PetscCall(VecAXPY(Y, a, X));
  PetscCall(VecAXPY(y, a, x));
  PetscCall(Compare("axpy", Y, y, tol));
  PetscCall(VecAYPX(Y, b, X));
  PetscCall(VecAYPX(y, b, x));
  PetscCall(Compare("aypx", Y, y, tol));
  PetscCall(VecAXPBY(Y, a, b, X));
  PetscCall(VecAXPBY(y, a, b, x));
  PetscCall(Compare("axpby", Y, y, tol));
  PetscCall(VecWAXPY(W, b, X, Y));
  PetscCall(VecWAXPY(w, b, x, y));
  PetscCall(Compare("waxpy", W, w, tol));
  PetscCall(VecPointwiseMult(W, X, Y));
  PetscCall(VecPointwiseMult(w, x, y));
  PetscCall(Compare("pointwise mult", W, w, tol));
  PetscCall(VecScale(W, a));
  PetscCall(VecScale(w, a));
  PetscCall(Compare("scale", W, w, tol));
  PetscCall(VecSwap(W, Y));
  PetscCall(VecSwap(w, y));
  PetscCall(Compare("swap", W, w, tol));
  PetscCall(VecCopy(X, W));
  PetscCall(Compare("copy", W, x, 0.0));
  PetscCall(VecSet(W, a));
  PetscCall(VecSet(w, a));
  PetscCall(Compare("set", W, w, tol));

  // squares below and above the float range: the 2-norm scales the entries
  PetscCall(VecScale(x, 1e-25));
  PetscCall(VecCopyCast(x, X));
  PetscCall(VecNorm(X, NORM_2, &nd));
  PetscCall(VecNorm(x, NORM_2, &nr));
  PetscCall(CompareScalar("norm 2 of small entries", nd, nr, tol));
  PetscCall(VecScale(x, 1e45));
  PetscCall(VecCopyCast(x, X));
  PetscCall(VecNorm(X, NORM_2, &nd));
  PetscCall(VecNorm(x, NORM_2, &nr));
  PetscCall(CompareScalar("norm 2 of large entries", nd, nr, tol));

  PetscCall(VecDestroy(&X));
  PetscCall(VecDestroy(&Y));
  PetscCall(VecDestroy(&W));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&y));
  PetscCall(VecDestroy(&w));
  PetscCall(PetscRandomDestroy(&rand));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  build:
    requires: occa double !complex

  test:
    args: -n {{1 1000 100000}}
    output_file: output/ex68_1.out

TEST*/
