static char help[] = "Tests that a DMForest base coordinate mapping receives the base cell of each point.\n\n";

#include <petscdmforest.h>
#include <petscdmplex.h>

/* Identity map that counts points outside the bounding box of their base cell */
static PetscErrorCode CheckTree(DM base, PetscInt coarsePoint, PetscInt dim, const PetscReal coordIn[], PetscReal coordOut[], void *ctx)
{
  PetscInt          *outside = (PetscInt *)ctx;
  const PetscScalar *array;
  PetscScalar       *coords = NULL;
  PetscBool          isDG;
  PetscInt           n, i, d;
  PetscBool          inside = PETSC_TRUE;

  PetscFunctionBeginUser;
  PetscCall(DMPlexGetCellCoordinates(base, coarsePoint, &isDG, &n, &array, &coords));
  for (d = 0; d < dim; d++) {
    PetscReal lo = PETSC_MAX_REAL, hi = PETSC_MIN_REAL;

    for (i = d; i < n; i += dim) {
      lo = PetscMin(lo, PetscRealPart(coords[i]));
      hi = PetscMax(hi, PetscRealPart(coords[i]));
    }
    if (coordIn[d] < lo - PETSC_SMALL || coordIn[d] > hi + PETSC_SMALL) inside = PETSC_FALSE;
    coordOut[d] = coordIn[d];
  }
  PetscCall(DMPlexRestoreCellCoordinates(base, coarsePoint, &isDG, &n, &array, &coords));
  if (!inside) (*outside)++;
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM       base, forest, fine, plex;
  PetscInt outside = 0, total;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(DMCreate(PETSC_COMM_WORLD, &base));
  PetscCall(DMSetType(base, DMPLEX));
  PetscCall(DMSetFromOptions(base));
  PetscCall(DMCreate(PETSC_COMM_WORLD, &forest));
  PetscCall(DMSetType(forest, DMP4EST));
  PetscCall(DMForestSetBaseDM(forest, base));
  PetscCall(DMForestSetBaseCoordinateMapping(forest, CheckTree, &outside));
  PetscCall(DMSetFromOptions(forest));
  PetscCall(DMSetUp(forest));
  PetscCall(DMRefine(forest, PETSC_COMM_WORLD, &fine));
  PetscCall(DMConvert(fine, DMPLEX, &plex));
  PetscCallMPI(MPIU_Allreduce(&outside, &total, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Points mapped outside their base cell: %" PetscInt_FMT "\n", total));
  PetscCall(DMDestroy(&plex));
  PetscCall(DMDestroy(&fine));
  PetscCall(DMDestroy(&forest));
  PetscCall(DMDestroy(&base));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  build:
    requires: p4est

  test:
    nsize: 3
    args: -dm_plex_simplex 0 -dm_plex_box_faces 4,4 -dm_forest_partition_overlap 1

TEST*/
