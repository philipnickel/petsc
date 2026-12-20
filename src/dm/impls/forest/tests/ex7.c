static char help[] = "Tests DMCreateInterpolation() between two clones of one DMForest with different discretizations.\n\n";

#include <petscdmforest.h>
#include <petscdmplex.h>

typedef struct {
  PetscInt dim;
  PetscInt degree; /* Polynomial degree of the exact field, at most the coarse degree */
} AppCtx;

static PetscErrorCode Polynomial(PetscInt dim, PetscReal time, const PetscReal x[], PetscInt Nc, PetscScalar u[], PetscCtx ctx)
{
  AppCtx *user = (AppCtx *)ctx;

  PetscFunctionBeginUser;
  for (PetscInt c = 0; c < Nc; ++c) {
    u[c] = 1.0 + c;
    for (PetscInt d = 0; d < dim; ++d) u[c] *= PetscPowReal(x[d] + 0.5 * (d + 1), (PetscReal)(user->degree - (c + d) % 2));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CreateDiscretization(DM forest, const char prefix[], AppCtx *user, DM *dm)
{
  PetscFE fe;

  PetscFunctionBeginUser;
  PetscCall(DMClone(forest, dm));
  PetscCall(PetscFECreateDefault(PetscObjectComm((PetscObject)forest), user->dim, 2, PETSC_FALSE, prefix, PETSC_DETERMINE, &fe));
  PetscCall(DMAddField(*dm, NULL, (PetscObject)fe));
  PetscCall(DMCreateDS(*dm));
  PetscCall(PetscFEDestroy(&fe));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM                  base, forest, coarse, fine;
  Mat                 interp;
  Vec                 uc, uf, exact;
  AppCtx              user;
  PetscSimplePointFn *funcs[1] = {Polynomial};
  void               *ctxs[1]  = {&user};
  PetscReal           error, norm;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  user.degree = 1;
  PetscOptionsBegin(PETSC_COMM_WORLD, "", "Same-forest interpolation test options", "DMFOREST");
  PetscCall(PetscOptionsInt("-degree", "Degree of the exact polynomial", NULL, user.degree, &user.degree, NULL));
  PetscOptionsEnd();
  PetscCall(DMCreate(PETSC_COMM_WORLD, &base));
  PetscCall(DMSetType(base, DMPLEX));
  PetscCall(DMSetFromOptions(base));
  PetscCall(DMGetDimension(base, &user.dim));
  PetscCall(DMCreate(PETSC_COMM_WORLD, &forest));
  PetscCall(DMSetType(forest, user.dim == 2 ? DMP4EST : DMP8EST));
  PetscCall(DMForestSetBaseDM(forest, base));
  PetscCall(DMSetFromOptions(forest));
  PetscCall(DMSetUp(forest));
  PetscCall(CreateDiscretization(forest, "coarse_", &user, &coarse));
  PetscCall(CreateDiscretization(forest, "fine_", &user, &fine));

  PetscCall(DMCreateInterpolation(coarse, fine, &interp, NULL));
  PetscCall(DMCreateGlobalVector(coarse, &uc));
  PetscCall(DMCreateGlobalVector(fine, &uf));
  PetscCall(VecDuplicate(uf, &exact));
  PetscCall(DMProjectFunction(coarse, 0.0, funcs, ctxs, INSERT_ALL_VALUES, uc));
  PetscCall(DMProjectFunction(fine, 0.0, funcs, ctxs, INSERT_ALL_VALUES, exact));
  PetscCall(MatMult(interp, uc, uf));
  PetscCall(VecAXPY(uf, -1.0, exact));
  PetscCall(VecNorm(uf, NORM_INFINITY, &error));
  PetscCall(VecNorm(exact, NORM_INFINITY, &norm));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Interpolation is %s\n", error <= 1.0e-10 * norm ? "exact" : "wrong"));

  PetscCall(VecDestroy(&exact));
  PetscCall(VecDestroy(&uf));
  PetscCall(VecDestroy(&uc));
  PetscCall(MatDestroy(&interp));
  PetscCall(DMDestroy(&fine));
  PetscCall(DMDestroy(&coarse));
  PetscCall(DMDestroy(&forest));
  PetscCall(DMDestroy(&base));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  build:
    requires: p4est

  testset:
    requires: !single
    args: -dm_plex_simplex 0 -dm_plex_box_faces 2,2,2 -dm_forest_initial_refinement 1 -dm_forest_partition_overlap 1
    output_file: output/ex7.out
    test:
      suffix: cg_2d
      nsize: {{1 2}}
      args: -dm_plex_dim 2 -degree 1 -coarse_petscspace_degree 1 -fine_petscspace_degree 2
    test:
      suffix: cg_dg_3d
      nsize: 2
      args: -dm_plex_dim 3 -degree 2 -coarse_petscspace_degree 2 -fine_petscspace_degree 2 -fine_petscdualspace_lagrange_continuity 0
    test:
      suffix: dg_3d
      nsize: 3
      args: -dm_plex_dim 3 -degree 1 -coarse_petscspace_degree 1 -fine_petscspace_degree 3 -coarse_petscdualspace_lagrange_continuity 0 -fine_petscdualspace_lagrange_continuity 0

TEST*/
