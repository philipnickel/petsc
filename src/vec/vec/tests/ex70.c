static char help[] = "Tests VECOCCASINGLE: vector operations in single precision on the device and VecCopyCast() to and from it.\n\n";

#include <petscvec.h>

// The largest difference between x, cast to PetscScalar, and the values a, relative to the largest of a
static PetscErrorCode Difference(Vec x, Vec wide, const PetscScalar a[], PetscReal *d)
{
  const PetscScalar *w;
  PetscReal          largest = 0.0, diff = 0.0;
  PetscInt           n;

  PetscFunctionBeginUser;
  PetscCall(VecCopyCast(x, wide));
  PetscCall(VecGetLocalSize(wide, &n));
  PetscCall(VecGetArrayRead(wide, &w));
  for (PetscInt i = 0; i < n; i++) {
    largest = PetscMax(largest, PetscAbsScalar(a[i]));
    diff    = PetscMax(diff, PetscAbsScalar(w[i] - a[i]));
  }
  PetscCall(VecRestoreArrayRead(wide, &w));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &largest, 1, MPIU_REAL, MPIU_MAX, PetscObjectComm((PetscObject)x)));
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &diff, 1, MPIU_REAL, MPIU_MAX, PetscObjectComm((PetscObject)x)));
  *d = diff / largest;
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  Vec            x, y, w, z, xs, ys, ws, zs, v[2];
  PetscInt       n = 1000, lo, hi, imax, imaxs, imin, imins;
  PetscScalar    dot, dots, sum, sums, mdots[2], alpha[2] = {0.5, -0.25};
  PetscScalar   *a;
  PetscReal      norm, norms, d, tol = 1e-5, rtol = 1e-12, vmax, vmaxs, vmin, vmins; // tol: a few roundings of float
  PetscPrecision precision;
  VecType        type;
  PetscBool      single;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  // rtol: the reductions' error, larger where they accumulate in float
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-rtol", &rtol, NULL));
  // in double: the reference, a vector of the type given by -vec_type
  PetscCall(VecCreate(PETSC_COMM_WORLD, &x));
  PetscCall(VecSetSizes(x, PETSC_DECIDE, n));
  PetscCall(VecSetFromOptions(x));
  PetscCall(VecGetOwnershipRange(x, &lo, &hi));
  for (PetscInt i = lo; i < hi; i++) PetscCall(VecSetValue(x, i, 1.0 + 0.001 * i, INSERT_VALUES));
  PetscCall(VecAssemblyBegin(x));
  PetscCall(VecAssemblyEnd(x));
  PetscCall(VecDuplicate(x, &y));
  PetscCall(VecDuplicate(x, &w));
  PetscCall(VecDuplicate(x, &z));
  for (PetscInt i = lo; i < hi; i++) PetscCall(VecSetValue(y, i, 2.0 - 0.0005 * i, INSERT_VALUES));
  PetscCall(VecAssemblyBegin(y));
  PetscCall(VecAssemblyEnd(y));
  // in single
  PetscCall(VecCreate(PETSC_COMM_WORLD, &xs));
  PetscCall(VecSetSizes(xs, hi - lo, n));
  PetscCall(VecSetType(xs, VECOCCASINGLE));
  PetscCall(VecGetPrecision(xs, &precision));
  PetscCall(VecGetType(xs, &type));
  PetscCall(PetscObjectTypeCompareAny((PetscObject)xs, &single, VECSEQOCCASINGLE, VECMPIOCCASINGLE, ""));
  PetscCheck(single && precision == PETSC_PRECISION_SINGLE, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Wrong type %s or precision %s", type, PetscPrecisionTypes[precision]);
  PetscCall(VecDuplicate(xs, &ys));
  PetscCall(VecDuplicate(xs, &ws));
  PetscCall(VecDuplicate(xs, &zs));
  PetscCall(VecCopyCast(x, xs));
  PetscCall(VecCopyCast(y, ys));

  // the same operations in both precisions
  PetscCall(VecWAXPY(w, 2.5, x, y));
  PetscCall(VecWAXPY(ws, 2.5, xs, ys));
  PetscCall(VecAYPX(w, -1.0, x));
  PetscCall(VecAYPX(ws, -1.0, xs));
  PetscCall(VecAXPY(w, 0.5, y));
  PetscCall(VecAXPY(ws, 0.5, ys));
  PetscCall(VecAXPBY(w, 0.75, 1.5, x));
  PetscCall(VecAXPBY(ws, 0.75, 1.5, xs));
  PetscCall(VecAXPBYPCZ(w, 1.0, -2.0, 0.5, x, y));
  PetscCall(VecAXPBYPCZ(ws, 1.0, -2.0, 0.5, xs, ys));
  PetscCall(VecScale(w, 3.0));
  PetscCall(VecScale(ws, 3.0));
  PetscCall(VecShift(w, 7.0));
  PetscCall(VecShift(ws, 7.0));
  PetscCall(VecPointwiseMult(z, w, y));
  PetscCall(VecPointwiseMult(zs, ws, ys));
  PetscCall(VecPointwiseDivide(z, z, x));
  PetscCall(VecPointwiseDivide(zs, zs, xs));
  PetscCall(VecReciprocal(z));
  PetscCall(VecReciprocal(zs));
  v[0] = x;
  v[1] = y;
  PetscCall(VecMAXPY(z, 2, alpha, v));
  v[0] = xs;
  v[1] = ys;
  PetscCall(VecMAXPY(zs, 2, alpha, v));
  PetscCall(VecSwap(ws, zs));
  PetscCall(VecSwap(ws, zs));

  PetscCall(VecGetArray(w, &a));
  PetscCall(Difference(ws, x, a, &d));
  PetscCall(VecRestoreArray(w, &a));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "updates agree to single precision: %s\n", d < tol ? "yes" : "no"));
  PetscCall(VecGetArray(z, &a));
  PetscCall(Difference(zs, x, a, &d));
  PetscCall(VecRestoreArray(z, &a));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "pointwise products agree to single precision: %s\n", d < tol ? "yes" : "no"));

  // reductions of the stored values: exact but for the order of the sums, when they accumulate in double
  PetscCall(VecCopyCast(ws, w));
  PetscCall(VecCopyCast(zs, z));
  PetscCall(VecDot(w, z, &dot));
  PetscCall(VecDot(ws, zs, &dots));
  PetscCall(VecNorm(w, NORM_2, &norm));
  PetscCall(VecNorm(ws, NORM_2, &norms));
  PetscCall(VecSum(z, &sum));
  PetscCall(VecSum(zs, &sums));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "dot, norm and sum of the stored values: %s\n", PetscAbsScalar(dot - dots) < rtol * PetscAbsScalar(dot) && PetscAbsReal(norm - norms) < rtol * norm && PetscAbsScalar(sum - sums) < rtol * PetscAbsScalar(sum) ? "yes" : "no"));
  v[0] = ws;
  v[1] = zs;
  PetscCall(VecMDot(ws, 2, v, mdots));
  PetscCall(VecNorm(ws, NORM_1, &norms));
  PetscCall(VecNorm(w, NORM_1, &norm));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "mdot and 1-norm: %s\n", PetscAbsScalar(mdots[1] - dot) < rtol * PetscAbsScalar(dot) && PetscAbsReal(norm - norms) < rtol * norm ? "yes" : "no"));
  PetscCall(VecNorm(ws, NORM_INFINITY, &norms));
  PetscCall(VecNorm(w, NORM_INFINITY, &norm));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "max-norm: %s\n", norm == norms ? "yes" : "no"));
  PetscCall(VecMax(w, &imax, &vmax));
  PetscCall(VecMax(ws, &imaxs, &vmaxs));
  PetscCall(VecMin(w, &imin, &vmin));
  PetscCall(VecMin(ws, &imins, &vmins));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "max and min with their index: %s\n", vmax == vmaxs && imax == imaxs && vmin == vmins && imin == imins ? "yes" : "no"));
  PetscCall(VecAbs(w));
  PetscCall(VecAbs(ws));
  PetscCall(VecMin(w, NULL, &vmin));
  PetscCall(VecMin(ws, NULL, &vmins));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "abs: %s\n", vmin == vmins && vmin >= 0.0 ? "yes" : "no"));
  PetscCall(VecCopy(ws, zs));
  PetscCall(VecSet(ws, 0.0));
  PetscCall(VecNorm(ws, NORM_2, &norms));
  PetscCall(VecNorm(zs, NORM_2, &norm));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "set and copy: %s\n", norms == 0.0 && norm > 0.0 ? "yes" : "no"));

  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&y));
  PetscCall(VecDestroy(&w));
  PetscCall(VecDestroy(&z));
  PetscCall(VecDestroy(&xs));
  PetscCall(VecDestroy(&ys));
  PetscCall(VecDestroy(&ws));
  PetscCall(VecDestroy(&zs));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  build:
    requires: occa !complex

  testset:
    output_file: output/ex70_1.out
    nsize: {{1 2}}
    test:
      suffix: host
      args: -vec_type standard
    test:
      suffix: occa
      args: -vec_type occa
    test:
      suffix: occa_gpu_shape
      args: -vec_type occa -vec_occa_gpu_shape
    test:
      # the kernels of a device without double (Metal): float accumulators, a host reference
      suffix: occa_no_double
      args: -vec_type standard -vec_occa_no_double -vec_occa_gpu_shape {{0 1}} -rtol 1e-6

TEST*/
