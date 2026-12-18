#include <../src/vec/is/sf/impls/basic/sfpack.h>
#include <../src/vec/is/sf/impls/basic/sfbasic.h>
#include <sched.h>

/* Slots of each rank's shared segment; a writer reuses a slot only after its readers acknowledged it */
#define SHM_SLOTS  4
#define SHM_HEADER 128

typedef struct {
  SFBASICHEADER;
  MPI_Win    win;             /* Shared window holding every rank's segment, or MPI_WIN_NULL before the first operation */
  char     **seg;             /* [size] Segment of each rank in this process's address space */
  size_t    *slotbytes;       /* [size] Slot size of each rank */
  size_t     unitcap;         /* Largest unit size in bytes the slots hold */
  PetscInt64 ops;             /* Operations started on this SF, the same sequence on every rank */
  PetscInt64 issued;          /* Reads of my segment that other ranks owe me, summed over operations */
  PetscInt64 owed[SHM_SLOTS]; /* Value of issued after the last operation that used each slot */
  PetscInt  *bcastsrc;        /* [nranks - ndranks] Offset, in units, of my data in each root rank's root buffer */
  PetscInt  *reducesrc;       /* [niranks - ndiranks] Offset, in units, of my data in each leaf rank's leaf buffer */
} PetscSF_Shm;

static MPI_Win  *shm_retired  = NULL;
static PetscInt  shm_nretired = 0, shm_maxretired = 0;
static PetscBool shm_registered = PETSC_FALSE;

/* Freeing a window is collective, but PetscSFDestroy() may run at different times on different ranks, so windows are freed in PetscFinalize() */
static PetscErrorCode PetscSFShmFreeRetired(void)
{
  PetscFunctionBegin;
  for (PetscInt i = 0; i < shm_nretired; i++) PetscCallMPI(MPI_Win_free(&shm_retired[i]));
  PetscCall(PetscFree(shm_retired));
  shm_nretired = shm_maxretired = 0;
  shm_registered                = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PetscSFShmRetire(MPI_Win *win)
{
  PetscFunctionBegin;
  if (*win == MPI_WIN_NULL) PetscFunctionReturn(PETSC_SUCCESS);
  if (shm_nretired == shm_maxretired) {
    MPI_Win *grown;

    shm_maxretired = shm_maxretired ? 2 * shm_maxretired : 16;
    PetscCall(PetscMalloc1(shm_maxretired, &grown));
    if (shm_nretired) PetscCall(PetscArraycpy(grown, shm_retired, shm_nretired));
    PetscCall(PetscFree(shm_retired));
    shm_retired = grown;
  }
  shm_retired[shm_nretired++] = *win;
  *win                        = MPI_WIN_NULL;
  if (!shm_registered) {
    PetscCall(PetscRegisterFinalize(PetscSFShmFreeRetired));
    shm_registered = PETSC_TRUE;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static inline PetscInt64 *PetscSFShmReady(char *seg)
{
  return (PetscInt64 *)seg;
}

static inline PetscInt64 *PetscSFShmAcks(char *seg)
{
  return (PetscInt64 *)(seg + 64);
}

static inline void PetscSFShmWait(PetscInt64 *counter, PetscInt64 value)
{
  for (unsigned spins = 1; __atomic_load_n(counter, __ATOMIC_ACQUIRE) < value; spins++)
    if (!(spins & 0x3fff)) sched_yield();
}

/* Allocate the shared segments, or grow them collectively when a larger unit arrives; every rank sees the same units in the same order */
static PetscErrorCode PetscSFShmEnsureWindow(PetscSF sf, size_t unitbytes)
{
  PetscSF_Shm *dat  = (PetscSF_Shm *)sf->data;
  MPI_Comm     comm = PetscObjectComm((PetscObject)sf);
  PetscMPIInt  size;
  PetscInt     entries;
  size_t       mine;
  MPI_Aint     bytes;
  char        *base;

  PetscFunctionBegin;
  if (dat->win != MPI_WIN_NULL && unitbytes <= dat->unitcap) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCheck(dat->win == MPI_WIN_NULL || (dat->inuse && !dat->inuse->next), comm, PETSC_ERR_SUP, "PETSCSFSHM cannot grow its shared buffers while other operations on the PetscSF are outstanding");
  PetscCall(PetscSFShmRetire(&dat->win));
  dat->unitcap = PetscMax(unitbytes, 2 * dat->unitcap);
  PetscCallMPI(MPI_Comm_size(comm, &size));
  entries = PetscMax(dat->rootbuflen[PETSCSF_REMOTE], sf->leafbuflen[PETSCSF_REMOTE]);
  mine    = ((entries * dat->unitcap + 63) / 64) * 64;
  PetscCallMPI(MPI_Allgather(&mine, sizeof(size_t), MPI_BYTE, dat->slotbytes, sizeof(size_t), MPI_BYTE, comm));
  PetscCallMPI(MPI_Win_allocate_shared((MPI_Aint)(SHM_HEADER + SHM_SLOTS * mine), 64, MPI_INFO_NULL, comm, &base, &dat->win));
  for (PetscMPIInt r = 0; r < size; r++) {
    PetscMPIInt unit;

    PetscCallMPI(MPI_Win_shared_query(dat->win, r, &bytes, &unit, &dat->seg[r]));
  }
  __atomic_store_n(PetscSFShmReady(base), dat->ops, __ATOMIC_RELEASE);
  __atomic_store_n(PetscSFShmAcks(base), dat->issued, __ATOMIC_RELEASE);
  PetscCallMPI(MPI_Barrier(comm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Copy my remote buffer into my next slot and announce it */
static PetscErrorCode PetscSFLinkStartCommunication_Shm(PetscSF sf, PetscSFLink link, PetscSFDirection direction)
{
  PetscSF_Shm *dat = (PetscSF_Shm *)sf->data;
  PetscMPIInt  rank;
  PetscInt64   op;
  PetscInt     slot, readers, entries;
  const void  *src;

  PetscFunctionBegin;
  if (direction == PETSCSF_ROOT2LEAF) {
    PetscCall(PetscSFLinkCopyRootBufferInCaseNotUseGpuAwareMPI(sf, link, PETSC_TRUE));
    readers = dat->niranks - dat->ndiranks;
    entries = dat->rootbuflen[PETSCSF_REMOTE];
    src     = link->rootbuf[PETSCSF_REMOTE][PETSC_MEMTYPE_HOST];
  } else {
    PetscCall(PetscSFLinkCopyLeafBufferInCaseNotUseGpuAwareMPI(sf, link, PETSC_TRUE));
    readers = sf->nranks - sf->ndranks;
    entries = sf->leafbuflen[PETSCSF_REMOTE];
    src     = link->leafbuf[PETSCSF_REMOTE][PETSC_MEMTYPE_HOST];
  }
  PetscCall(PetscSFLinkSyncStreamBeforeCallMPI(sf, link));
  PetscCall(PetscSFShmEnsureWindow(sf, (size_t)link->unitbytes));
  PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)sf), &rank));
  op          = ++dat->ops;
  link->shmop = op;
  slot        = (PetscInt)(op % SHM_SLOTS);
  PetscSFShmWait(PetscSFShmAcks(dat->seg[rank]), dat->owed[slot]);
  if (entries) PetscCall(PetscMemcpy(dat->seg[rank] + SHM_HEADER + slot * dat->slotbytes[rank], src, entries * link->unitbytes));
  dat->issued += readers;
  dat->owed[slot] = dat->issued;
  __atomic_store_n(PetscSFShmReady(dat->seg[rank]), op, __ATOMIC_RELEASE);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/* Copy each source rank's piece of its slot into my remote buffer, then acknowledge the read */
static PetscErrorCode PetscSFLinkFinishCommunication_Shm(PetscSF sf, PetscSFLink link, PetscSFDirection direction)
{
  PetscSF_Shm       *dat  = (PetscSF_Shm *)sf->data;
  const PetscInt64   op   = link->shmop;
  const PetscInt     slot = (PetscInt)(op % SHM_SLOTS);
  const size_t       unit = (size_t)link->unitbytes;
  PetscMPIInt        first, last;
  const PetscMPIInt *ranks;
  const PetscInt    *offset, *src;
  char              *dst;

  PetscFunctionBegin;
  if (direction == PETSCSF_ROOT2LEAF) {
    first  = sf->ndranks;
    last   = sf->nranks;
    ranks  = sf->ranks;
    offset = sf->roffset;
    src    = dat->bcastsrc;
    dst    = (char *)link->leafbuf[PETSCSF_REMOTE][PETSC_MEMTYPE_HOST];
  } else {
    first  = dat->ndiranks;
    last   = dat->niranks;
    ranks  = dat->iranks;
    offset = dat->ioffset;
    src    = dat->reducesrc;
    dst    = (char *)link->rootbuf[PETSCSF_REMOTE][PETSC_MEMTYPE_HOST];
  }
  for (PetscMPIInt i = first; i < last; i++) {
    const PetscMPIInt r   = ranks[i];
    char             *seg = dat->seg[r];

    PetscSFShmWait(PetscSFShmReady(seg), op);
    PetscCall(PetscMemcpy(dst + (offset[i] - offset[first]) * unit, seg + SHM_HEADER + slot * dat->slotbytes[r] + src[i - first] * unit, (offset[i + 1] - offset[i]) * unit));
    __atomic_fetch_add(PetscSFShmAcks(seg), 1, __ATOMIC_RELEASE);
  }
  if (direction == PETSCSF_ROOT2LEAF) PetscCall(PetscSFLinkCopyLeafBufferInCaseNotUseGpuAwareMPI(sf, link, PETSC_FALSE));
  else PetscCall(PetscSFLinkCopyRootBufferInCaseNotUseGpuAwareMPI(sf, link, PETSC_FALSE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PetscSFSetCommunicationOps_Shm(PetscSF sf, PetscSFLink link)
{
  PetscFunctionBegin;
  link->InitMPIRequests     = NULL;
  link->StartCommunication  = PetscSFLinkStartCommunication_Shm;
  link->FinishCommunication = PetscSFLinkFinishCommunication_Shm;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PetscSFSetUp_Shm(PetscSF sf)
{
  PetscSF_Shm *dat  = (PetscSF_Shm *)sf->data;
  MPI_Comm     comm = PetscObjectComm((PetscObject)sf), node;
  PetscMPIInt  size, nodesize, nleaf, nroot, tag;
  MPI_Request *reqs;
  PetscInt    *sendroot, *sendleaf;

  PetscFunctionBegin;
  PetscCall(PetscSFSetUp_Basic(sf));
  PetscCallMPI(MPI_Comm_size(comm, &size));
  PetscCallMPI(MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node));
  PetscCallMPI(MPI_Comm_size(node, &nodesize));
  PetscCallMPI(MPI_Comm_free(&node));
  PetscCheck(nodesize == size, comm, PETSC_ERR_SUP, "PETSCSFSHM needs every rank of the PetscSF on one shared-memory node, but %d of %d are", nodesize, size);
  sf->nleafreqs  = 0;
  dat->nrootreqs = 0;
  dat->win       = MPI_WIN_NULL;
  nleaf          = sf->nranks - sf->ndranks;
  nroot          = dat->niranks - dat->ndiranks;
  PetscCall(PetscMalloc2(size, &dat->seg, size, &dat->slotbytes));
  PetscCall(PetscMalloc2(nleaf, &dat->bcastsrc, nroot, &dat->reducesrc));
  PetscCall(PetscMalloc2(nroot, &sendroot, nleaf, &sendleaf));
  PetscCall(PetscMalloc1(2 * (nleaf + nroot), &reqs));
  /* Each root rank tells its leaf ranks where their data starts in its root buffer, and each leaf rank tells its root ranks the same for its leaf buffer */
  PetscCall(PetscCommGetNewTag(comm, &tag));
  for (PetscMPIInt i = 0; i < nroot; i++) sendroot[i] = dat->ioffset[dat->ndiranks + i] - dat->ioffset[dat->ndiranks];
  for (PetscMPIInt j = 0; j < nleaf; j++) sendleaf[j] = sf->roffset[sf->ndranks + j] - sf->roffset[sf->ndranks];
  for (PetscMPIInt j = 0; j < nleaf; j++) PetscCallMPI(MPIU_Irecv(&dat->bcastsrc[j], 1, MPIU_INT, sf->ranks[sf->ndranks + j], tag, comm, &reqs[j]));
  for (PetscMPIInt i = 0; i < nroot; i++) PetscCallMPI(MPIU_Irecv(&dat->reducesrc[i], 1, MPIU_INT, dat->iranks[dat->ndiranks + i], tag + 1, comm, &reqs[nleaf + i]));
  for (PetscMPIInt i = 0; i < nroot; i++) PetscCallMPI(MPIU_Isend(&sendroot[i], 1, MPIU_INT, dat->iranks[dat->ndiranks + i], tag, comm, &reqs[nleaf + nroot + i]));
  for (PetscMPIInt j = 0; j < nleaf; j++) PetscCallMPI(MPIU_Isend(&sendleaf[j], 1, MPIU_INT, sf->ranks[sf->ndranks + j], tag + 1, comm, &reqs[nleaf + 2 * nroot + j]));
  PetscCallMPI(MPI_Waitall(2 * (nleaf + nroot), reqs, MPI_STATUSES_IGNORE));
  PetscCall(PetscFree(reqs));
  PetscCall(PetscFree2(sendroot, sendleaf));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PetscSFReset_Shm(PetscSF sf)
{
  PetscSF_Shm *dat = (PetscSF_Shm *)sf->data;

  PetscFunctionBegin;
  PetscCall(PetscSFShmRetire(&dat->win));
  PetscCall(PetscFree2(dat->seg, dat->slotbytes));
  PetscCall(PetscFree2(dat->bcastsrc, dat->reducesrc));
  dat->unitcap = 0;
  dat->ops = dat->issued = 0;
  for (PetscInt i = 0; i < SHM_SLOTS; i++) dat->owed[i] = 0;
  PetscCall(PetscSFReset_Basic(sf));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PetscSFDestroy_Shm(PetscSF sf)
{
  PetscFunctionBegin;
  PetscCall(PetscSFReset_Shm(sf));
  PetscCall(PetscFree(sf->data));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
  PETSCSFSHM - A `PetscSF` that moves data between ranks of one node through an MPI shared-memory window.

  Level: advanced

  Notes:
  Packing, unpacking and local communication are those of `PETSCSFBASIC`. Instead of MPI messages, each rank copies its
  packed remote buffer into its own segment of a shared window and publishes a counter. A receiving rank polls the counters
  of the ranks it reads from, copies its piece and acknowledges the read. This avoids the per-message cost of the MPI
  library, which dominates halo exchanges of a few hundred bytes.

  All ranks of the `PetscSF` must share one node, and operations must be started in the same order on every rank. Device
  data is staged through host buffers. Shared windows of destroyed `PetscSF` are freed in `PetscFinalize()`, because freeing
  a window is collective.

.seealso: [](sec_petscsf), `PetscSF`, `PetscSFType`, `PETSCSFBASIC`, `PetscSFSetType()`
M*/
PETSC_INTERN PetscErrorCode PetscSFCreate_Shm(PetscSF sf)
{
  PetscSF_Shm *dat;

  PetscFunctionBegin;
  sf->ops->CreateEmbeddedRootSF = PetscSFCreateEmbeddedRootSF_Basic;
  sf->ops->BcastBegin           = PetscSFBcastBegin_Basic;
  sf->ops->BcastEnd             = PetscSFBcastEnd_Basic;
  sf->ops->ReduceBegin          = PetscSFReduceBegin_Basic;
  sf->ops->ReduceEnd            = PetscSFReduceEnd_Basic;
  sf->ops->FetchAndOpBegin      = PetscSFFetchAndOpBegin_Basic;
  sf->ops->FetchAndOpEnd        = PetscSFFetchAndOpEnd_Basic;
  sf->ops->GetLeafRanks         = PetscSFGetLeafRanks_Basic;
  sf->ops->View                 = PetscSFView_Basic;
  sf->ops->SetUp                = PetscSFSetUp_Shm;
  sf->ops->Reset                = PetscSFReset_Shm;
  sf->ops->Destroy              = PetscSFDestroy_Shm;
  sf->ops->SetCommunicationOps  = PetscSFSetCommunicationOps_Shm;

  sf->persistent        = PETSC_FALSE;
  sf->collective        = PETSC_FALSE;
  sf->use_gpu_aware_mpi = PETSC_FALSE;

  PetscCall(PetscNew(&dat));
  dat->win = MPI_WIN_NULL;
  sf->data = (void *)dat;
  PetscFunctionReturn(PETSC_SUCCESS);
}
