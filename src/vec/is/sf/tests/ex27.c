static const char help[] = "Test PetscSF Bcast, Reduce and FetchAndOp on MPI_FLOAT and MPI_DOUBLE units of several block sizes.\n\
Options:\n\
  -real (float|double) - the MPI real type, independent of PetscReal\n\
  -bs bs               - the number of reals in a unit; a unit of several is an MPI_Type_contiguous()\n\
  -contiguous          - store the leaves contiguously instead of at every other entry\n\n";

#include <petscsf.h>

typedef struct {
  PetscBool isfloat;
  PetscInt  bs;
} Unit;

static void Set(Unit u, void *a, PetscInt k, PetscInt v)
{
  if (u.isfloat) ((float *)a)[k] = (float)v;
  else ((double *)a)[k] = (double)v;
}

static PetscInt Get(Unit u, const void *a, PetscInt k)
{
  return u.isfloat ? (PetscInt)((const float *)a)[k] : (PetscInt)((const double *)a)[k];
}

// Exact small integers, so float sums are exact
static PetscInt RootValue(PetscMPIInt rank, PetscInt i, PetscInt j)
{
  return 1000 * rank + 10 * i + j;
}

static PetscInt LeafValue(PetscMPIInt rank, PetscInt i, PetscInt j)
{
  return 100 * rank + 7 * i + j + 1;
}

// Leaf i of rank r points to root (i*3) % nroots of rank (r + i%2) % size: local and remote edges with repeated roots
static void Target(PetscMPIInt r, PetscInt i, PetscMPIInt size, PetscInt nroots, PetscMPIInt *trank, PetscInt *tindex)
{
  *trank  = (PetscMPIInt)((r + i % 2) % size);
  *tindex = (i * 3) % nroots;
}

static PetscErrorCode FillRoots(Unit u, PetscMPIInt rank, PetscInt nroots, void *root)
{
  PetscFunctionBeginUser;
  for (PetscInt i = 0; i < nroots; i++)
    for (PetscInt j = 0; j < u.bs; j++) Set(u, root, i * u.bs + j, RootValue(rank, i, j));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FillLeaves(Unit u, PetscMPIInt rank, PetscInt nleaves, PetscInt leafsize, const PetscInt *ilocal, void *leaf)
{
  PetscFunctionBeginUser;
  for (PetscInt k = 0; k < leafsize * u.bs; k++) Set(u, leaf, k, -1);
  for (PetscInt i = 0; i < nleaves; i++) {
    PetscInt l = ilocal ? ilocal[i] : i;

    for (PetscInt j = 0; j < u.bs; j++) Set(u, leaf, l * u.bs + j, LeafValue(rank, i, j));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CheckLeaves(Unit u, PetscMPIInt rank, PetscMPIInt size, PetscInt nroots, PetscInt nleaves, PetscInt leafsize, const PetscInt *ilocal, const void *leaf, MPI_Op op, const char *name)
{
  PetscFunctionBeginUser;
  for (PetscInt l = 0; l < leafsize; l++)
    for (PetscInt j = 0; j < u.bs; j++) {
      PetscInt    i = ilocal ? (l % 2 ? l / 2 : -1) : l, expect = -1, tindex;
      PetscMPIInt trank;

      if (i >= 0 && i < nleaves) {
        Target(rank, i, size, nroots, &trank, &tindex);
        expect = RootValue(trank, tindex, j) + (op == MPI_SUM ? LeafValue(rank, i, j) : 0);
      }
      PetscCheck(Get(u, leaf, l * u.bs + j) == expect, PETSC_COMM_SELF, PETSC_ERR_PLIB, "%s: leaf entry %" PetscInt_FMT " component %" PetscInt_FMT " is %" PetscInt_FMT ", expected %" PetscInt_FMT, name, l, j, Get(u, leaf, l * u.bs + j), expect);
    }
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Roots after a reduction from every rank's leaves; with MPI_REPLACE a root takes one of its leaves, any one
static PetscErrorCode CheckRoots(Unit u, PetscMPIInt rank, PetscMPIInt size, PetscInt nroots, PetscInt nleaves, const void *root, MPI_Op op, const char *name)
{
  PetscFunctionBeginUser;
  for (PetscInt t = 0; t < nroots; t++)
    for (PetscInt j = 0; j < u.bs; j++) {
      PetscInt  value = Get(u, root, t * u.bs + j), sum = RootValue(rank, t, j), tindex;
      PetscBool hit = PETSC_FALSE, match = PETSC_FALSE;

      for (PetscMPIInt r = 0; r < size; r++)
        for (PetscInt i = 0; i < nleaves; i++) {
          PetscMPIInt trank;

          Target(r, i, size, nroots, &trank, &tindex);
          if (trank != rank || tindex != t) continue;
          hit = PETSC_TRUE;
          sum += LeafValue(r, i, j);
          if (value == LeafValue(r, i, j)) match = PETSC_TRUE;
        }
      if (op == MPI_SUM) PetscCheck(value == sum, PETSC_COMM_SELF, PETSC_ERR_PLIB, "%s: root %" PetscInt_FMT " component %" PetscInt_FMT " is %" PetscInt_FMT ", expected %" PetscInt_FMT, name, t, j, value, sum);
      else PetscCheck(hit ? match : value == RootValue(rank, t, j), PETSC_COMM_SELF, PETSC_ERR_PLIB, "%s: root %" PetscInt_FMT " component %" PetscInt_FMT " is %" PetscInt_FMT ", not one of its leaves", name, t, j, value);
    }
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  PetscSF      sf;
  PetscSFNode *iremote;
  PetscInt    *ilocal = NULL, nroots = 5, nleaves = 8, leafsize, bs = 1;
  PetscMPIInt  rank, size;
  PetscBool    contiguous = PETSC_FALSE;
  char         real[8]    = "float";
  Unit         u;
  MPI_Datatype unit, basic;
  void        *root, *leaf, *update;
  size_t       bytes;
  MPI_Op       ops[]   = {MPI_REPLACE, MPI_SUM};
  const char  *names[] = {"replace", "sum"};

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
  PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-real", real, sizeof(real), NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-bs", &bs, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-contiguous", &contiguous, NULL));
  PetscCall(PetscStrcmp(real, "float", &u.isfloat));
  u.bs  = bs;
  basic = u.isfloat ? MPI_FLOAT : MPI_DOUBLE;
  bytes = u.isfloat ? sizeof(float) : sizeof(double);
  if (bs == 1) unit = basic;
  else {
    PetscCallMPI(MPI_Type_contiguous((PetscMPIInt)bs, basic, &unit));
    PetscCallMPI(MPI_Type_commit(&unit));
  }

  leafsize = contiguous ? nleaves : 2 * nleaves + 1;
  PetscCall(PetscMalloc1(nleaves, &iremote));
  if (!contiguous) PetscCall(PetscMalloc1(nleaves, &ilocal));
  for (PetscInt i = 0; i < nleaves; i++) {
    PetscMPIInt trank;

    Target(rank, i, size, nroots, &trank, &iremote[i].index);
    iremote[i].rank = trank;
    if (ilocal) ilocal[i] = 2 * i + 1;
  }
  PetscCall(PetscSFCreate(PETSC_COMM_WORLD, &sf));
  PetscCall(PetscSFSetFromOptions(sf));
  PetscCall(PetscSFSetGraph(sf, nroots, nleaves, ilocal, PETSC_OWN_POINTER, iremote, PETSC_OWN_POINTER));
  PetscCall(PetscSFSetUp(sf));
  if (!contiguous) PetscCall(PetscSFGetGraph(sf, NULL, NULL, (const PetscInt **)&ilocal, NULL));

  PetscCall(PetscMalloc3(nroots * bs * bytes, &root, leafsize * bs * bytes, &leaf, leafsize * bs * bytes, &update));
  for (size_t o = 0; o < PETSC_STATIC_ARRAY_LENGTH(ops); o++) {
    PetscCall(FillRoots(u, rank, nroots, root));
    PetscCall(FillLeaves(u, rank, nleaves, leafsize, ilocal, leaf));
    PetscCall(PetscSFBcastBegin(sf, unit, root, leaf, ops[o]));
    PetscCall(PetscSFBcastEnd(sf, unit, root, leaf, ops[o]));
    PetscCall(CheckLeaves(u, rank, size, nroots, nleaves, leafsize, ilocal, leaf, ops[o], names[o]));

    PetscCall(FillRoots(u, rank, nroots, root));
    PetscCall(FillLeaves(u, rank, nleaves, leafsize, ilocal, leaf));
    PetscCall(PetscSFReduceBegin(sf, unit, leaf, root, ops[o]));
    PetscCall(PetscSFReduceEnd(sf, unit, leaf, root, ops[o]));
    PetscCall(CheckRoots(u, rank, size, nroots, nleaves, root, ops[o], names[o]));
  }

  PetscCall(FillRoots(u, rank, nroots, root));
  PetscCall(FillLeaves(u, rank, nleaves, leafsize, ilocal, leaf));
  PetscCall(PetscSFFetchAndOpBegin(sf, unit, root, leaf, update, MPI_SUM));
  PetscCall(PetscSFFetchAndOpEnd(sf, unit, root, leaf, update, MPI_SUM));
  PetscCall(CheckRoots(u, rank, size, nroots, nleaves, root, MPI_SUM, "fetch and sum"));

  PetscCall(PetscFree3(root, leaf, update));
  if (bs > 1) PetscCallMPI(MPI_Type_free(&unit));
  PetscCall(PetscSFDestroy(&sf));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

   testset:
      output_file: output/empty.out
      args: -real {{float double}} -bs {{1 2 3 4 8 16}} -contiguous {{0 1}}

      test:
         suffix: 1

      test:
         suffix: 2
         nsize: 2
         args: -sf_type {{basic neighbor}}

      test:
         suffix: 2_shm
         nsize: 3
         args: -sf_type shm
         requires: defined(PETSC_HAVE_MPI_PROCESS_SHARED_MEMORY)

      test:
         suffix: 3
         nsize: 3

TEST*/
