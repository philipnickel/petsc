static char help[] = "Tests the octree keys of the cells of a DMForest.\n\n";

#include <petscdmforest.h>
#include <petscdmplex.h>

int main(int argc, char **argv)
{
  DM          forest, adapted, plex;
  DMLabel     refine;
  PetscInt    dim, cStart, cEnd, *tree, *level, *coords, counts[2] = {0, 0}, total[2];
  PetscReal   error = 0., maxError, *origin;
  PetscMPIInt rank;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
  PetscCall(DMCreate(PETSC_COMM_WORLD, &forest));
  PetscCall(DMSetType(forest, DMP8EST));
  PetscCall(DMSetFromOptions(forest));
  PetscCall(DMSetUp(forest));
  PetscCall(DMGetDimension(forest, &dim));
  // Refine the first cell of rank 0 once more, so the cells have two levels
  PetscCall(DMLabelCreate(PETSC_COMM_SELF, "refine", &refine));
  PetscCall(DMLabelSetDefaultValue(refine, DM_ADAPT_KEEP));
  if (rank == 0) PetscCall(DMLabelSetValue(refine, 0, DM_ADAPT_REFINE));
  PetscCall(DMAdaptLabel(forest, refine, &adapted));
  PetscCall(DMLabelDestroy(&refine));
  PetscCall(DMDestroy(&forest));
  forest = adapted;

  PetscCall(DMConvert(forest, DMPLEX, &plex));
  PetscCall(DMForestGetCellChart(forest, &cStart, &cEnd));
  PetscCall(PetscMalloc3(cEnd - cStart, &tree, cEnd - cStart, &level, dim * (cEnd - cStart), &coords));
  PetscCall(DMP8estGetCellKeys(forest, tree, level, coords));
  // Each brick tree is a unit cube: the first cell of a tree fixes its origin, and every other cell must agree
  PetscCall(PetscMalloc1(dim * cEnd, &origin));
  for (PetscInt i = 0; i < dim * cEnd; i++) origin[i] = PETSC_MAX_REAL;
  for (PetscInt c = cStart; c < cEnd; c++) {
    PetscReal centroid[3], volume, *lower;
    PetscReal size = PetscPowRealInt(0.5, level[c - cStart]);
    PetscInt  i    = c - cStart;

    PetscCall(DMPlexComputeCellGeometryFVM(plex, c, &volume, centroid, NULL));
    lower = &origin[dim * tree[i]];
    if (lower[0] == PETSC_MAX_REAL)
      for (PetscInt d = 0; d < dim; d++) lower[d] = centroid[d] - (coords[dim * i + d] + 0.5) * size;
    for (PetscInt d = 0; d < dim; d++) error = PetscMax(error, PetscAbsReal(centroid[d] - lower[d] - (coords[dim * i + d] + 0.5) * size));
    error = PetscMax(error, PetscAbsReal(volume - PetscPowRealInt(size, dim)));
    if (level[i] == 2) counts[1]++;
    else counts[0]++;
  }
  PetscCallMPI(MPIU_Allreduce(&error, &maxError, 1, MPIU_REAL, MPIU_MAX, PETSC_COMM_WORLD));
  PetscCallMPI(MPIU_Allreduce(counts, total, 2, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Cells (ghosts included) at level 1: %" PetscInt_FMT ", at level 2: %" PetscInt_FMT "\n", total[0], total[1]));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Keys place every cell centroid: %s\n", maxError < 1e-12 ? "yes" : "no"));
  PetscCall(PetscFree3(tree, level, coords));
  PetscCall(PetscFree(origin));
  PetscCall(DMDestroy(&plex));
  PetscCall(DMDestroy(&forest));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  build:
    requires: p4est

  testset:
    args: -dm_forest_topology brick -dm_p4est_brick_size 3,2,2 -dm_forest_initial_refinement 1

    test:
      suffix: serial

    test:
      suffix: overlap
      nsize: 2
      args: -dm_forest_partition_overlap 1

TEST*/
