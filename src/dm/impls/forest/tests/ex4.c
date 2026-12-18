static char help[] = "Tests cell-weighted repartitioning of a DMForest.\n\n";

#include <petscdmforest.h>
#include <petscdmplex.h>
#include <petscsf.h>

typedef struct {
  PetscReal heavy;    /* weight of a cell in the heavy region; other cells weigh one */
  PetscReal split[3]; /* cells with every centroid coordinate below these are heavy */
} AppCtx;

static PetscErrorCode ComputeCellWeights(DM forest, AppCtx *user, PetscReal **weights)
{
  DM       plex;
  PetscInt cStart, cEnd, c;

  PetscFunctionBeginUser;
  PetscCall(DMConvert(forest, DMPLEX, &plex));
  PetscCall(DMForestGetCellChart(forest, &cStart, &cEnd));
  PetscCall(PetscMalloc1(cEnd - cStart, weights));
  for (c = cStart; c < cEnd; c++) {
    PetscReal centroid[3];

    PetscCall(DMPlexComputeCellGeometryFVM(plex, c, NULL, centroid, NULL));
    (*weights)[c - cStart] = centroid[0] < user->split[0] && centroid[1] < user->split[1] && centroid[2] < user->split[2] ? user->heavy : 1.;
  }
  PetscCall(DMDestroy(&plex));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Ratio of the largest to the mean weight of the cells each process owns */
static PetscErrorCode ComputeImbalance(DM forest, AppCtx *user, PetscReal *imbalance)
{
  PetscSF         cellSF;
  PetscReal      *weights;
  PetscReal       load = 0., maxLoad, sumLoad;
  PetscBool      *ghost;
  PetscInt        cStart, cEnd, c, nleaves, l;
  const PetscInt *leaves;
  PetscMPIInt     size;

  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)forest), &size));
  PetscCall(ComputeCellWeights(forest, user, &weights));
  PetscCall(DMForestGetCellChart(forest, &cStart, &cEnd));
  PetscCall(PetscCalloc1(cEnd - cStart, &ghost));
  PetscCall(DMForestGetCellSF(forest, &cellSF));
  if (cellSF) {
    PetscCall(PetscSFGetGraph(cellSF, NULL, &nleaves, &leaves, NULL));
    for (l = 0; l < nleaves; l++) ghost[leaves ? leaves[l] : l] = PETSC_TRUE;
  }
  for (c = cStart; c < cEnd; c++)
    if (!ghost[c - cStart]) load += weights[c - cStart];
  PetscCallMPI(MPIU_Allreduce(&load, &maxLoad, 1, MPIU_REAL, MPIU_MAX, PetscObjectComm((PetscObject)forest)));
  PetscCallMPI(MPIU_Allreduce(&load, &sumLoad, 1, MPIU_REAL, MPIU_SUM, PetscObjectComm((PetscObject)forest)));
  *imbalance = maxLoad / (sumLoad / size);
  PetscCall(PetscFree(ghost));
  PetscCall(PetscFree(weights));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM         forest, weighted, plex;
  AppCtx     user;
  PetscReal *weights;
  PetscReal  lower[3], upper[3], before, after;
  PetscBool  refine = PETSC_FALSE;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  user.heavy = 3.;
  PetscOptionsBegin(PETSC_COMM_WORLD, NULL, "Weighted partition test options", "DMFOREST");
  PetscCall(PetscOptionsReal("-heavy", "weight of a cell in the heavy region", NULL, user.heavy, &user.heavy, NULL));
  PetscCall(PetscOptionsBool("-refine", "refine uniformly while repartitioning", NULL, refine, &refine, NULL));
  PetscOptionsEnd();

  PetscCall(DMCreate(PETSC_COMM_WORLD, &forest));
  PetscCall(DMSetType(forest, DMP8EST));
  PetscCall(DMForestSetTopology(forest, "brick"));
  PetscCall(DMSetFromOptions(forest));
  PetscCall(DMSetUp(forest));
  PetscCall(DMConvert(forest, DMPLEX, &plex));
  PetscCall(DMGetBoundingBox(plex, lower, upper));
  PetscCall(DMDestroy(&plex));
  for (PetscInt d = 0; d < 3; d++) user.split[d] = 0.5 * (lower[d] + upper[d]);
  PetscCall(ComputeImbalance(forest, &user, &before));

  PetscCall(ComputeCellWeights(forest, &user, &weights));
  PetscCall(DMForestSetCellWeights(forest, weights, PETSC_OWN_POINTER));
  PetscCall(DMForestTemplate(forest, MPI_COMM_NULL, &weighted));
  if (refine) {
    DMLabel label;

    PetscCall(DMLabelCreate(PETSC_COMM_SELF, "refine", &label));
    PetscCall(DMLabelSetDefaultValue(label, DM_ADAPT_REFINE));
    PetscCall(DMForestSetAdaptivityLabel(weighted, label));
    PetscCall(DMLabelDestroy(&label));
  }
  PetscCall(DMSetUp(weighted));
  PetscCall(ComputeImbalance(weighted, &user, &after));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Weighted load max/mean: cell count partition %.3f, weighted partition %.3f\n", (double)before, (double)after));
  PetscCheck(after < before, PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Weighted partition did not improve the balance");

  PetscCall(DMDestroy(&weighted));
  PetscCall(DMDestroy(&forest));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  build:
    requires: p4est

  testset:
    nsize: 4
    args: -dm_p4est_brick_size 4,4,4 -dm_forest_initial_refinement 1

    test:
      suffix: overlap0
      args: -dm_forest_partition_overlap 0

    test:
      suffix: overlap1
      args: -dm_forest_partition_overlap 1

    test:
      suffix: refine
      args: -dm_forest_partition_overlap 1 -refine

TEST*/
