static char help[] = "Tests transfers to a refined DMForest across turned faces and hanging nodes.\n\n";

#include <petscdmforest.h>
#include <petscdmplex.h>

static PetscErrorCode Linear(PetscInt dim, PetscReal time, const PetscReal x[], PetscInt Nc, PetscScalar u[], PetscCtx ctx)
{
  PetscFunctionBeginUser;
  u[0] = 1.0;
  for (PetscInt d = 0; d < dim; ++d) u[0] += (d + 1) * x[d];
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Two hexahedra whose vertex orders turn the shared face against each other */
static PetscErrorCode CreateTurned(DM *dm)
{
  const PetscInt  cells[16]  = {0, 3, 4, 1, 6, 7, 10, 9, 4, 10, 11, 5, 1, 2, 8, 7};
  const PetscReal coords[36] = {0, 0, 0, 1, 0, 0, 2, 0, 0, 0, 1, 0, 1, 1, 0, 2, 1, 0, 0, 0, 1, 1, 0, 1, 2, 0, 1, 0, 1, 1, 1, 1, 1, 2, 1, 1};
  PetscMPIInt     rank;

  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
  PetscCall(DMPlexCreateFromCellListPetsc(PETSC_COMM_WORLD, 3, rank ? 0 : 2, rank ? 0 : 12, 8, PETSC_TRUE, cells, 3, coords, dm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode Discretize(DM dm)
{
  PetscFE  fe;
  PetscInt dim;

  PetscFunctionBeginUser;
  PetscCall(DMGetDimension(dm, &dim));
  PetscCall(PetscFECreateDefault(PetscObjectComm((PetscObject)dm), dim, 1, PETSC_FALSE, NULL, PETSC_DETERMINE, &fe));
  PetscCall(DMAddField(dm, NULL, (PetscObject)fe));
  PetscCall(DMCreateDS(dm));
  PetscCall(PetscFEDestroy(&fe));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Refine every stride-th local cell */
static PetscErrorCode Refine(DM coarse, PetscInt stride, DM *fine)
{
  DMLabel  label;
  PetscInt cStart, cEnd;

  PetscFunctionBeginUser;
  PetscCall(DMLabelCreate(PETSC_COMM_SELF, "adapt", &label));
  PetscCall(DMLabelSetDefaultValue(label, DM_ADAPT_KEEP));
  PetscCall(DMForestGetCellChart(coarse, &cStart, &cEnd));
  for (PetscInt c = cStart; c < cEnd; c += stride) PetscCall(DMLabelSetValue(label, c, DM_ADAPT_REFINE));
  /* The template keeps the discretization */
  PetscCall(DMForestTemplate(coarse, PetscObjectComm((PetscObject)coarse), fine));
  PetscCall(DMForestSetAdaptivityPurpose(*fine, DM_ADAPT_REFINE));
  PetscCall(DMForestSetAdaptivityLabel(*fine, label));
  PetscCall(DMSetCoarseDM(*fine, coarse));
  PetscCall(DMSetUp(*fine));
  PetscCall(DMLabelDestroy(&label));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode Check(Vec found, Vec exact, const char name[])
{
  PetscReal error;

  PetscFunctionBeginUser;
  PetscCall(VecAXPY(found, -1.0, exact));
  PetscCall(VecNorm(found, NORM_INFINITY, &error));
  if (error > 1.0e-10) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s misses a linear function by %g\n", name, (double)error));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  PetscSimplePointFn *funcs[1] = {Linear};
  void               *ctxs[1]  = {NULL};
  DM                  base, coarse, fine;
  Mat                 interp;
  Vec                 uc, uf, exact;
  PetscInt            dim, steps = 2, stride = 1;
  PetscBool           turned = PETSC_FALSE;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscOptionsBegin(PETSC_COMM_WORLD, "", "Forest transfer test options", "DMFOREST");
  PetscCall(PetscOptionsBool("-turned", "Use two hexahedra with a turned shared face", NULL, turned, &turned, NULL));
  PetscCall(PetscOptionsInt("-steps", "Number of refinements", NULL, steps, &steps, NULL));
  PetscCall(PetscOptionsInt("-stride", "Refine every stride-th cell", NULL, stride, &stride, NULL));
  PetscOptionsEnd();
  if (turned) PetscCall(CreateTurned(&base));
  else {
    PetscCall(DMCreate(PETSC_COMM_WORLD, &base));
    PetscCall(DMSetType(base, DMPLEX));
    PetscCall(DMSetFromOptions(base));
  }
  PetscCall(DMGetDimension(base, &dim));
  PetscCall(DMCreate(PETSC_COMM_WORLD, &coarse));
  PetscCall(DMSetType(coarse, dim == 2 ? DMP4EST : DMP8EST));
  PetscCall(DMForestSetBaseDM(coarse, base));
  PetscCall(DMSetFromOptions(coarse));
  PetscCall(DMSetUp(coarse));
  PetscCall(Discretize(coarse));
  for (PetscInt step = 0; step < steps; ++step) {
    PetscCall(Refine(coarse, stride, &fine));
    PetscCall(DMCreateGlobalVector(coarse, &uc));
    PetscCall(DMCreateGlobalVector(fine, &uf));
    PetscCall(VecDuplicate(uf, &exact));
    PetscCall(DMProjectFunction(coarse, 0.0, funcs, ctxs, INSERT_ALL_VALUES, uc));
    PetscCall(DMProjectFunction(fine, 0.0, funcs, ctxs, INSERT_ALL_VALUES, exact));
    PetscCall(DMCreateInterpolation(coarse, fine, &interp, NULL));
    PetscCall(MatMult(interp, uc, uf));
    PetscCall(Check(uf, exact, "DMCreateInterpolation()"));
    PetscCall(DMForestTransferVec(coarse, uc, fine, uf, PETSC_FALSE, 0.0));
    PetscCall(Check(uf, exact, "DMForestTransferVec()"));
    PetscCall(MatDestroy(&interp));
    PetscCall(VecDestroy(&exact));
    PetscCall(VecDestroy(&uf));
    PetscCall(VecDestroy(&uc));
    PetscCall(DMDestroy(&coarse));
    coarse = fine;
  }
  PetscCall(DMDestroy(&coarse));
  PetscCall(DMDestroy(&base));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  build:
    requires: p4est

  testset:
    requires: !single
    args: -dm_forest_partition_overlap 1
    output_file: output/empty.out
    test:
      suffix: hanging_2d
      nsize: {{1 2}}
      args: -dm_plex_simplex 0 -dm_plex_dim 2 -dm_plex_box_faces 2,2 -stride 3 -petscspace_degree {{1 3}}
    test:
      suffix: hanging_3d
      nsize: 2
      args: -dm_plex_simplex 0 -dm_plex_dim 3 -dm_plex_box_faces 2,2,2 -stride 5 -petscspace_degree 2
    test:
      suffix: turned
      nsize: {{1 2}}
      args: -turned -petscspace_degree {{2 3}}
    test:
      suffix: turned_hanging
      args: -turned -steps 3 -stride 5 -petscspace_degree 3

TEST*/
