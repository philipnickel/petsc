static char help[] = "Tests -pc_precision on a PC whose operator has a twin in another precision.\n\n";

/*
  A vector type of this test stores float values, and a MATSHELL applies a matrix on such vectors. The AIJ matrix and the
  shell are twins: each one's "MatGetPrecisionTwin_C" gives the other. Two solves of the 1D Laplacian:

  - in double: KSP on the AIJ matrix, its PC run in single precision (-pc_precision single) on the shell;
  - in single: KSP on the shell, on float vectors, its PC run in double precision (-f_pc_precision double) on the AIJ matrix.

  Both residuals are computed in double with the AIJ matrix.
*/

#include <petscksp.h>
#include <petsc/private/vecimpl.h>

#define VECTESTFLOAT "testfloat"

static PetscErrorCode VecCreate_TestFloat(Vec);

static PetscErrorCode VecDuplicate_TestFloat(Vec x, Vec *y)
{
  PetscFunctionBeginUser;
  PetscCall(VecCreate(PetscObjectComm((PetscObject)x), y));
  PetscCall(PetscLayoutReference(x->map, &(*y)->map));
  PetscCall(VecSetType(*y, VECTESTFLOAT));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecDuplicateVecs_TestFloat(Vec x, PetscInt m, Vec *V[])
{
  PetscFunctionBeginUser;
  PetscCall(PetscMalloc1(m, V));
  for (PetscInt i = 0; i < m; i++) PetscCall(VecDuplicate_TestFloat(x, *V + i));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecDestroyVecs_TestFloat(PetscInt m, Vec V[])
{
  PetscFunctionBeginUser;
  for (PetscInt i = 0; i < m; i++) PetscCall(VecDestroy(&V[i]));
  PetscCall(PetscFree(V));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecDestroy_TestFloat(Vec x)
{
  PetscFunctionBeginUser;
  PetscCall(PetscObjectComposeFunction((PetscObject)x, "VecCopyCast_C", NULL));
  PetscCall(PetscFree(x->data));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecGetSize_TestFloat(Vec x, PetscInt *n)
{
  PetscFunctionBeginUser;
  *n = x->map->N;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecGetLocalSize_TestFloat(Vec x, PetscInt *n)
{
  PetscFunctionBeginUser;
  *n = x->map->n;
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Sums are accumulated in double
static PetscErrorCode VecDot_TestFloat(Vec x, Vec y, PetscScalar *dot)
{
  const float *X = (const float *)x->data, *Y = (const float *)y->data;
  double       sum = 0.0;

  PetscFunctionBeginUser;
  for (PetscInt i = 0; i < x->map->n; i++) sum += (double)X[i] * (double)Y[i];
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, PetscObjectComm((PetscObject)x)));
  *dot = sum;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecMDot_TestFloat(Vec x, PetscInt m, const Vec y[], PetscScalar *dots)
{
  PetscFunctionBeginUser;
  for (PetscInt j = 0; j < m; j++) PetscCall(VecDot_TestFloat(x, y[j], dots + j));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecNorm_TestFloat(Vec x, NormType type, PetscReal *norm)
{
  PetscScalar dot;

  PetscFunctionBeginUser;
  PetscCheck(type == NORM_2, PETSC_COMM_SELF, PETSC_ERR_SUP, "Only the 2-norm");
  PetscCall(VecDot_TestFloat(x, x, &dot));
  *norm = PetscSqrtReal(PetscRealPart(dot));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecSum_TestFloat(Vec x, PetscScalar *sum)
{
  const float *X = (const float *)x->data;
  double       s = 0.0;

  PetscFunctionBeginUser;
  for (PetscInt i = 0; i < x->map->n; i++) s += (double)X[i];
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &s, 1, MPI_DOUBLE, MPI_SUM, PetscObjectComm((PetscObject)x)));
  *sum = s;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecSet_TestFloat(Vec x, PetscScalar alpha)
{
  float *X = (float *)x->data;

  PetscFunctionBeginUser;
  for (PetscInt i = 0; i < x->map->n; i++) X[i] = (float)PetscRealPart(alpha);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecShift_TestFloat(Vec x, PetscScalar alpha)
{
  float *X = (float *)x->data;

  PetscFunctionBeginUser;
  for (PetscInt i = 0; i < x->map->n; i++) X[i] += (float)PetscRealPart(alpha);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecScale_TestFloat(Vec x, PetscScalar alpha)
{
  float *X = (float *)x->data;

  PetscFunctionBeginUser;
  for (PetscInt i = 0; i < x->map->n; i++) X[i] *= (float)PetscRealPart(alpha);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecCopy_TestFloat(Vec x, Vec y)
{
  PetscFunctionBeginUser;
  PetscCall(PetscArraycpy((float *)y->data, (const float *)x->data, x->map->n));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// y = alpha x + beta y
static PetscErrorCode VecAXPBY_TestFloat(Vec y, PetscScalar alpha, PetscScalar beta, Vec x)
{
  const float *X = (const float *)x->data;
  float       *Y = (float *)y->data;
  const float  a = (float)PetscRealPart(alpha), b = (float)PetscRealPart(beta);

  PetscFunctionBeginUser;
  for (PetscInt i = 0; i < x->map->n; i++) Y[i] = a * X[i] + b * Y[i];
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecAXPY_TestFloat(Vec y, PetscScalar alpha, Vec x)
{
  PetscFunctionBeginUser;
  PetscCall(VecAXPBY_TestFloat(y, alpha, 1.0, x));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecAYPX_TestFloat(Vec y, PetscScalar beta, Vec x)
{
  PetscFunctionBeginUser;
  PetscCall(VecAXPBY_TestFloat(y, 1.0, beta, x));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecWAXPY_TestFloat(Vec w, PetscScalar alpha, Vec x, Vec y)
{
  const float *X = (const float *)x->data, *Y = (const float *)y->data;
  float       *W = (float *)w->data;
  const float  a = (float)PetscRealPart(alpha);

  PetscFunctionBeginUser;
  for (PetscInt i = 0; i < x->map->n; i++) W[i] = a * X[i] + Y[i];
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecMAXPY_TestFloat(Vec y, PetscInt m, const PetscScalar *alpha, Vec x[])
{
  PetscFunctionBeginUser;
  for (PetscInt j = 0; j < m; j++) PetscCall(VecAXPBY_TestFloat(y, alpha[j], 1.0, x[j]));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecPointwiseMult_TestFloat(Vec w, Vec x, Vec y)
{
  const float *X = (const float *)x->data, *Y = (const float *)y->data;
  float       *W = (float *)w->data;

  PetscFunctionBeginUser;
  for (PetscInt i = 0; i < x->map->n; i++) W[i] = X[i] * Y[i];
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Rounds a vector of PetscScalar to float, or widens float to PetscScalar
static PetscErrorCode VecCopyCast_TestFloat(Vec x, Vec y)
{
  PetscBool          fromfloat;
  const PetscScalar *X;
  PetscScalar       *Y;

  PetscFunctionBeginUser;
  PetscCall(PetscObjectTypeCompare((PetscObject)x, VECTESTFLOAT, &fromfloat));
  if (fromfloat) {
    const float *F = (const float *)x->data;

    PetscCall(VecGetArrayWrite(y, &Y));
    for (PetscInt i = 0; i < x->map->n; i++) Y[i] = (PetscScalar)F[i];
    PetscCall(VecRestoreArrayWrite(y, &Y));
  } else {
    float *F = (float *)y->data;

    PetscCall(VecGetArrayRead(x, &X));
    for (PetscInt i = 0; i < x->map->n; i++) F[i] = (float)PetscRealPart(X[i]);
    PetscCall(VecRestoreArrayRead(x, &X));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecView_TestFloat(Vec x, PetscViewer viewer)
{
  PetscReal norm;

  PetscFunctionBeginUser;
  PetscCall(VecNorm_TestFloat(x, NORM_2, &norm));
  PetscCall(PetscViewerASCIIPrintf(viewer, "%" PetscInt_FMT " values in single precision, 2-norm %g\n", x->map->N, (double)norm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// No getarray: nothing reads the float values as PetscScalar
static PetscErrorCode VecCreate_TestFloat(Vec v)
{
  float *values;

  PetscFunctionBeginUser;
  PetscCall(PetscLayoutSetUp(v->map));
  PetscCall(PetscCalloc1(v->map->n, &values));
  v->data               = values;
  v->precision          = PETSC_PRECISION_SINGLE;
  v->ops->duplicate     = VecDuplicate_TestFloat;
  v->ops->duplicatevecs = VecDuplicateVecs_TestFloat;
  v->ops->destroyvecs   = VecDestroyVecs_TestFloat;
  v->ops->destroy       = VecDestroy_TestFloat;
  v->ops->view          = VecView_TestFloat;
  v->ops->getsize       = VecGetSize_TestFloat;
  v->ops->getlocalsize  = VecGetLocalSize_TestFloat;
  v->ops->dot           = VecDot_TestFloat;
  v->ops->tdot          = VecDot_TestFloat;
  v->ops->mdot          = VecMDot_TestFloat;
  v->ops->mtdot         = VecMDot_TestFloat;
  v->ops->norm          = VecNorm_TestFloat;
  v->ops->sum           = VecSum_TestFloat;
  v->ops->set           = VecSet_TestFloat;
  v->ops->shift         = VecShift_TestFloat;
  v->ops->scale         = VecScale_TestFloat;
  v->ops->copy          = VecCopy_TestFloat;
  v->ops->axpy          = VecAXPY_TestFloat;
  v->ops->aypx          = VecAYPX_TestFloat;
  v->ops->axpby         = VecAXPBY_TestFloat;
  v->ops->waxpy         = VecWAXPY_TestFloat;
  v->ops->maxpy         = VecMAXPY_TestFloat;
  v->ops->pointwisemult = VecPointwiseMult_TestFloat;
  PetscCall(PetscObjectComposeFunction((PetscObject)v, "VecCopyCast_C", VecCopyCast_TestFloat));
  PetscCall(PetscObjectChangeTypeName((PetscObject)v, VECTESTFLOAT));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// The shell: the AIJ matrix's rows in float
typedef struct {
  Mat       aij;
  PetscInt *rowptr, *cols;
  float    *vals, *diag;
} ShellCtx;

static PetscErrorCode MatMult_Shell(Mat A, Vec x, Vec y)
{
  ShellCtx    *ctx;
  const float *X = (const float *)x->data;
  float       *Y = (float *)y->data;

  PetscFunctionBeginUser;
  PetscCall(MatShellGetContext(A, &ctx));
  for (PetscInt i = 0; i < x->map->n; i++) {
    float sum = 0.0f;

    for (PetscInt k = ctx->rowptr[i]; k < ctx->rowptr[i + 1]; k++) sum += ctx->vals[k] * X[ctx->cols[k]];
    Y[i] = sum;
  }
  PetscCall(PetscObjectStateIncrease((PetscObject)y));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatGetDiagonal_Shell(Mat A, Vec d)
{
  ShellCtx *ctx;

  PetscFunctionBeginUser;
  PetscCall(MatShellGetContext(A, &ctx));
  PetscCall(PetscArraycpy((float *)d->data, ctx->diag, d->map->n));
  PetscCall(PetscObjectStateIncrease((PetscObject)d));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode MatDestroy_Shell(Mat A)
{
  ShellCtx *ctx;

  PetscFunctionBeginUser;
  PetscCall(MatShellGetContext(A, &ctx));
  PetscCall(MatDestroy(&ctx->aij));
  PetscCall(PetscFree4(ctx->rowptr, ctx->cols, ctx->vals, ctx->diag));
  PetscCall(PetscFree(ctx));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatGetPrecisionTwin_C", NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// The shell's twin in double: the AIJ matrix
static PetscErrorCode MatGetPrecisionTwin_Shell(Mat A, PetscPrecision precision, Mat *twin)
{
  ShellCtx *ctx;

  PetscFunctionBeginUser;
  *twin = NULL;
  if (precision != PETSC_PRECISION_DOUBLE) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(MatShellGetContext(A, &ctx));
  PetscCall(PetscObjectReference((PetscObject)ctx->aij));
  *twin = ctx->aij;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CreateShell(Mat aij, Mat *shell)
{
  ShellCtx *ctx;
  PetscInt  n, nz = 0;

  PetscFunctionBeginUser;
  PetscCall(MatGetLocalSize(aij, &n, NULL));
  PetscCall(PetscNew(&ctx));
  for (PetscInt i = 0; i < n; i++) {
    PetscInt ncols;

    PetscCall(MatGetRow(aij, i, &ncols, NULL, NULL));
    nz += ncols;
    PetscCall(MatRestoreRow(aij, i, &ncols, NULL, NULL));
  }
  PetscCall(PetscMalloc4(n + 1, &ctx->rowptr, nz, &ctx->cols, nz, &ctx->vals, n, &ctx->diag));
  ctx->rowptr[0] = 0;
  for (PetscInt i = 0; i < n; i++) {
    const PetscInt    *cols;
    const PetscScalar *vals;
    PetscInt           ncols;

    PetscCall(MatGetRow(aij, i, &ncols, &cols, &vals));
    ctx->diag[i] = 0.0f;
    for (PetscInt k = 0; k < ncols; k++) {
      ctx->cols[ctx->rowptr[i] + k] = cols[k];
      ctx->vals[ctx->rowptr[i] + k] = (float)PetscRealPart(vals[k]);
      if (cols[k] == i) ctx->diag[i] = (float)PetscRealPart(vals[k]);
    }
    ctx->rowptr[i + 1] = ctx->rowptr[i] + ncols;
    PetscCall(MatRestoreRow(aij, i, &ncols, &cols, &vals));
  }
  PetscCall(PetscObjectReference((PetscObject)aij));
  ctx->aij = aij;
  PetscCall(MatCreateShell(PetscObjectComm((PetscObject)aij), n, n, PETSC_DETERMINE, PETSC_DETERMINE, ctx, shell));
  PetscCall(MatShellSetVecType(*shell, VECTESTFLOAT));
  PetscCall(MatShellSetOperation(*shell, MATOP_MULT, (PetscErrorCodeFn *)MatMult_Shell));
  PetscCall(MatShellSetOperation(*shell, MATOP_MULT_TRANSPOSE, (PetscErrorCodeFn *)MatMult_Shell));
  PetscCall(MatShellSetOperation(*shell, MATOP_GET_DIAGONAL, (PetscErrorCodeFn *)MatGetDiagonal_Shell));
  PetscCall(MatShellSetOperation(*shell, MATOP_DESTROY, (PetscErrorCodeFn *)MatDestroy_Shell));
  PetscCall(PetscObjectComposeFunction((PetscObject)*shell, "MatGetPrecisionTwin_C", MatGetPrecisionTwin_Shell));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// The AIJ matrix's twin in single: a new shell (which holds the AIJ matrix, so the AIJ matrix does not hold it)
static PetscErrorCode MatGetPrecisionTwin_AIJ(Mat A, PetscPrecision precision, Mat *twin)
{
  PetscFunctionBeginUser;
  *twin = NULL;
  if (precision == PETSC_PRECISION_SINGLE) PetscCall(CreateShell(A, twin));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// The relative residual of the solution x (any precision) in double
static PetscErrorCode Residual(Mat A, Vec b, Vec x, PetscReal *relative)
{
  Vec       xd, r;
  PetscReal norm, normb;

  PetscFunctionBeginUser;
  PetscCall(MatCreateVecs(A, &xd, &r));
  PetscCall(VecCopyCast(x, xd));
  PetscCall(MatMult(A, xd, r));
  PetscCall(VecAYPX(r, -1.0, b));
  PetscCall(VecNorm(r, NORM_2, &norm));
  PetscCall(VecNorm(b, NORM_2, &normb));
  *relative = norm / normb;
  PetscCall(VecDestroy(&xd));
  PetscCall(VecDestroy(&r));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  Mat                A, shell;
  Vec                b, x, bf, xf;
  KSP                ksp;
  PC                 pc;
  PetscInt           n = 64, Istart, Iend;
  PetscReal          relative;
  PetscPrecision     precision;
  KSPConvergedReason reason;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  PetscCall(VecRegister(VECTESTFLOAT, VecCreate_TestFloat));

  PetscCall(MatCreateAIJ(PETSC_COMM_SELF, PETSC_DECIDE, PETSC_DECIDE, n, n, 3, NULL, 0, NULL, &A));
  PetscCall(MatGetOwnershipRange(A, &Istart, &Iend));
  for (PetscInt i = Istart; i < Iend; i++) {
    if (i > 0) PetscCall(MatSetValue(A, i, i - 1, -1.0, INSERT_VALUES));
    if (i < n - 1) PetscCall(MatSetValue(A, i, i + 1, -1.0, INSERT_VALUES));
    PetscCall(MatSetValue(A, i, i, 2.0 + 1.0 / (PetscReal)(i + 1), INSERT_VALUES));
  }
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatGetPrecisionTwin_C", MatGetPrecisionTwin_AIJ));
  PetscCall(MatCreateVecs(A, &x, &b));
  PetscCall(VecSet(b, 1.0));

  // In double, the PC in single
  PetscCall(KSPCreate(PETSC_COMM_SELF, &ksp));
  PetscCall(KSPSetOperators(ksp, A, A));
  PetscCall(KSPSetTolerances(ksp, 1.e-10, PETSC_CURRENT, PETSC_CURRENT, PETSC_CURRENT));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(KSPSolve(ksp, b, x));
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCGetPrecision(pc, &precision));
  PetscCall(KSPGetConvergedReason(ksp, &reason));
  PetscCall(Residual(A, b, x, &relative));
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "Solve in double, PC in %s: %s, relative residual below 1e-9: %s\n", PetscPrecisionTypes[precision], KSPConvergedReasons[reason], relative < 1.e-9 ? "yes" : "no"));
  PetscCall(KSPDestroy(&ksp));

  // In single, the PC in double
  PetscCall(CreateShell(A, &shell));
  PetscCall(MatCreateVecs(shell, &xf, &bf));
  PetscCall(VecCopyCast(b, bf));
  PetscCall(KSPCreate(PETSC_COMM_SELF, &ksp));
  PetscCall(KSPSetOptionsPrefix(ksp, "f_"));
  PetscCall(KSPSetOperators(ksp, shell, shell));
  PetscCall(KSPSetTolerances(ksp, 1.e-5, PETSC_CURRENT, PETSC_CURRENT, PETSC_CURRENT));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(KSPSolve(ksp, bf, xf));
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCGetPrecision(pc, &precision));
  PetscCall(KSPGetConvergedReason(ksp, &reason));
  PetscCall(Residual(A, b, xf, &relative));
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "Solve in single, PC in %s: %s, relative residual below 1e-4: %s\n", PetscPrecisionTypes[precision], KSPConvergedReasons[reason], relative < 1.e-4 ? "yes" : "no"));
  PetscCall(KSPDestroy(&ksp));

  PetscCall(VecDestroy(&bf));
  PetscCall(VecDestroy(&xf));
  PetscCall(MatDestroy(&shell));
  PetscCall(VecDestroy(&b));
  PetscCall(VecDestroy(&x));
  PetscCall(PetscObjectComposeFunction((PetscObject)A, "MatGetPrecisionTwin_C", NULL));
  PetscCall(MatDestroy(&A));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

   build:
      requires: double !complex

   test:
      suffix: ksp
      args: -ksp_type fgmres -pc_type ksp -pc_precision single -ksp_ksp_type cg -ksp_ksp_max_it 10 -ksp_pc_type none -f_ksp_type cg -f_pc_type jacobi -f_pc_precision double

   test:
      suffix: view
      args: -ksp_type fgmres -pc_type ksp -pc_precision single -ksp_ksp_type cg -ksp_ksp_max_it 10 -ksp_pc_type none -ksp_view ::ascii_info -f_ksp_type cg -f_pc_type jacobi -f_pc_precision double -f_ksp_view ::ascii_info
      filter: grep -E "precision|type:|KSP Object|PC Object"

   test:
      suffix: same
      args: -ksp_type cg -pc_type jacobi -pc_precision double -f_ksp_type fgmres -f_pc_type ksp -f_pc_precision single -f_ksp_ksp_type cg -f_ksp_ksp_max_it 5 -f_ksp_pc_type none

TEST*/
