static char help[] = "Tests PCFIELDSPLIT with grouped fields on a DM whose field decomposition gives no field DMs.\n";

#include <petscksp.h>
#include <petscdmshell.h>

typedef struct {
  PetscInt n; // rows per field on each rank
  PetscInt start;
} AppCtx;

static PetscErrorCode CreateShell(MPI_Comm comm, PetscInt localSize, AppCtx *user, DM *dm);

static PetscErrorCode FieldIS(DM dm, PetscInt numFields, const PetscInt fields[], IS *is)
{
  AppCtx   *user;
  PetscInt *rows;

  PetscFunctionBeginUser;
  PetscCall(DMShellGetContext(dm, &user));
  PetscCall(PetscMalloc1(numFields * user->n, &rows));
  for (PetscInt f = 0; f < numFields; ++f)
    for (PetscInt i = 0; i < user->n; ++i) rows[f * user->n + i] = user->start + fields[f] * user->n + i;
  PetscCall(ISCreateGeneral(PetscObjectComm((PetscObject)dm), numFields * user->n, rows, PETSC_OWN_POINTER, is));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CreateFieldDecomposition(DM dm, PetscInt *len, char ***names, IS **islist, DM **dmlist)
{
  const char *fieldNames[] = {"a", "b", "c"};

  PetscFunctionBeginUser;
  if (len) *len = 3;
  if (names) {
    PetscCall(PetscMalloc1(3, names));
    for (PetscInt f = 0; f < 3; ++f) PetscCall(PetscStrallocpy(fieldNames[f], &(*names)[f]));
  }
  if (islist) {
    PetscCall(PetscMalloc1(3, islist));
    for (PetscInt f = 0; f < 3; ++f) PetscCall(FieldIS(dm, 1, &f, &(*islist)[f]));
  }
  if (dmlist) *dmlist = NULL;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CreateSubDM(DM dm, PetscInt numFields, const PetscInt fields[], IS *is, DM *subdm)
{
  AppCtx *user;

  PetscFunctionBeginUser;
  PetscCall(DMShellGetContext(dm, &user));
  if (is) PetscCall(FieldIS(dm, numFields, fields, is));
  if (subdm) PetscCall(CreateShell(PetscObjectComm((PetscObject)dm), numFields * user->n, NULL, subdm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CreateShell(MPI_Comm comm, PetscInt localSize, AppCtx *user, DM *dm)
{
  Vec x;

  PetscFunctionBeginUser;
  PetscCall(DMShellCreate(comm, dm));
  PetscCall(VecCreateFromOptions(comm, NULL, 1, localSize, PETSC_DECIDE, &x));
  PetscCall(DMShellSetGlobalVector(*dm, x));
  PetscCall(VecDestroy(&x));
  if (user) {
    PetscCall(DMShellSetContext(*dm, user));
    PetscCall(DMShellSetCreateFieldDecomposition(*dm, CreateFieldDecomposition));
    PetscCall(DMShellSetCreateSubDM(*dm, CreateSubDM));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  AppCtx    user;
  DM        dm;
  Mat       A;
  Vec       x, b, r;
  KSP       ksp, *subksp;
  PC        pc;
  PetscInt  N, rstart, rend, nsplits;
  PetscReal norm;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  user.n = 4;
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &user.n, NULL));
  PetscCall(MatCreateAIJ(PETSC_COMM_WORLD, 3 * user.n, 3 * user.n, PETSC_DETERMINE, PETSC_DETERMINE, 3, NULL, 2, NULL, &A));
  PetscCall(MatGetSize(A, &N, NULL));
  PetscCall(MatGetOwnershipRange(A, &rstart, &rend));
  user.start = rstart;
  for (PetscInt i = rstart; i < rend; ++i) {
    if (i > 0) PetscCall(MatSetValue(A, i, i - 1, -1.0, INSERT_VALUES));
    if (i < N - 1) PetscCall(MatSetValue(A, i, i + 1, -1.0, INSERT_VALUES));
    PetscCall(MatSetValue(A, i, i, 3.0, INSERT_VALUES));
  }
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  PetscCall(CreateShell(PETSC_COMM_WORLD, 3 * user.n, &user, &dm));

  PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
  PetscCall(KSPSetDM(ksp, dm));
  PetscCall(KSPSetDMActive(ksp, KSP_DMACTIVE_ALL, PETSC_FALSE));
  PetscCall(KSPSetOperators(ksp, A, A));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(MatCreateVecs(A, &x, &b));
  PetscCall(VecSet(b, 1.0));
  PetscCall(KSPSolve(ksp, b, x));

  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCFieldSplitGetSubKSP(pc, &nsplits, &subksp));
  for (PetscInt s = 0; s < nsplits; ++s) {
    const char *prefix;
    DM          subdm;
    Vec         y;
    PetscInt    size;

    PetscCall(KSPGetOptionsPrefix(subksp[s], &prefix));
    PetscCall(KSPGetDM(subksp[s], &subdm));
    PetscCall(DMGetGlobalVector(subdm, &y));
    PetscCall(VecGetLocalSize(y, &size));
    PetscCall(DMRestoreGlobalVector(subdm, &y));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Split %s: DM with %" PetscInt_FMT " local rows\n", prefix, size));
  }
  PetscCall(PetscFree(subksp));
  PetscCall(VecDuplicate(b, &r));
  PetscCall(MatResidual(A, b, x, r));
  PetscCall(VecNorm(r, NORM_2, &norm));
  PetscCheck(norm < 1e-8, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Residual norm %g too large", (double)norm);

  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(VecDestroy(&r));
  PetscCall(KSPDestroy(&ksp));
  PetscCall(MatDestroy(&A));
  PetscCall(DMDestroy(&dm));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  test:
    nsize: {{1 2}}
    args: -ksp_type fgmres -ksp_rtol 1e-12 -pc_type fieldsplit -pc_fieldsplit_type multiplicative -pc_fieldsplit_0_fields 0,1 -pc_fieldsplit_1_fields 2 -fieldsplit_ksp_type gmres -fieldsplit_ksp_rtol 1e-12 -fieldsplit_pc_type jacobi
    output_file: output/ex16_1.out

TEST*/
