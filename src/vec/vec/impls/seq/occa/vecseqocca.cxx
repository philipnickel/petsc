/*
  VECSEQOCCA: the sequential VECOCCA, its OCCA device, kernels and logging.
  See include/petsc/private/vecoccaimpl.hpp for the layout and the table of operations.
*/
#include <petsc/private/vecoccaimpl.hpp>
#include <petsc/private/deviceimpl.h>
#include <petscdevice_occa.h>

using namespace Petsc::vec::occa;

PetscInt      Petsc::vec::occa::VecOccaSubVectorStateId = -1;
PetscLogEvent Petsc::vec::occa::VEC_OccaCopyToDevice = 0, Petsc::vec::occa::VEC_OccaCopyToHost = 0, Petsc::vec::occa::VEC_OccaHost[num_ops] = {};

namespace
{

/*
  The kernels, in OKL. dfloat is the storage type, dint is PetscInt. A
  reduction kernel takes the length n and the number of blocks nb, and writes one partial result per
  block, accumulated in double, which the host combines.

  The loops have two shapes, chosen by the device's memory (VecOccaGetKernel_Private()):
  - VECOCCA_CPU 0 (CUDA, HIP and other devices): BLOCK threads per block. Reductions stride over the
    vector and combine each block's results in shared memory.
  - VECOCCA_CPU 1 (Serial, OpenMP): the vector is cut into CHUNKS contiguous pieces, one @outer
    iteration each, so that the compiler vectorizes the inner loop and OpenMP threads take whole
    pieces. Reductions use VECOCCA_LANES accumulators per piece.
*/
const char *okl_source = R"OKL(
#define VECOCCA_ADD(a, b) ((a) + (b))
#define VECOCCA_MAX(a, b) ((a) > (b) ? (a) : (b))
#if VECOCCA_CPU
// independent accumulators of a reduction, enough to hide the latency of vector floating-point adds
#define VECOCCA_LANES 16
// the first index of piece b of m pieces of [0, n)
#define VECOCCA_START(b, m) ((n / (m)) * (b) + ((b) < n % (m) ? (b) : n % (m)))
#define VECOCCA_FOR(i) \
  for (dint vecocca_b = 0; vecocca_b < CHUNKS; ++vecocca_b; @outer) \
    for (dint vecocca_t = 0; vecocca_t < 1; ++vecocca_t; @inner) \
      for (dint i = VECOCCA_START(vecocca_b, CHUNKS), vecocca_end = VECOCCA_START(vecocca_b + 1, CHUNKS); i < vecocca_end; ++i)
#define VECOCCA_REDUCE(TERM, COMBINE) \
  for (dint b = 0; b < nb; ++b; @outer) { \
    for (dint t = 0; t < 1; ++t; @inner) { \
      const dint end = VECOCCA_START(b + 1, nb); \
      double     a[VECOCCA_LANES], r = 0; \
      dint       i = VECOCCA_START(b, nb); \
      for (int k = 0; k < VECOCCA_LANES; ++k) a[k] = 0; \
      for (; i + VECOCCA_LANES <= end; i += VECOCCA_LANES) \
        for (int k = 0; k < VECOCCA_LANES; ++k) a[k] = COMBINE(a[k], TERM(i + k)); \
      for (; i < end; ++i) r = COMBINE(r, TERM(i)); \
      for (int k = 0; k < VECOCCA_LANES; ++k) r = COMBINE(r, a[k]); \
      partial[b] = r; \
    } \
  }
#else
#define VECOCCA_FOR(i) for (dint i = 0; i < n; ++i; @tile(BLOCK, @outer, @inner))
#define VECOCCA_REDUCE(TERM, COMBINE) \
  for (dint b = 0; b < nb; ++b; @outer) { \
    @shared double s[BLOCK]; \
    for (dint t = 0; t < BLOCK; ++t; @inner) { \
      double acc = 0; \
      for (dint i = b * BLOCK + t; i < n; i += nb * BLOCK) acc = COMBINE(acc, TERM(i)); \
      s[t] = acc; \
    } \
    for (dint alive = BLOCK / 2; alive > 0; alive /= 2) { \
      for (dint t = 0; t < BLOCK; ++t; @inner) { \
        if (t < alive) s[t] = COMBINE(s[t], s[t + alive]); \
      } \
    } \
    for (dint t = 0; t < BLOCK; ++t; @inner) { \
      if (t == 0) partial[b] = s[0]; \
    } \
  }
#endif

@kernel void vecocca_set(const dint n, const dfloat alpha, dfloat *x) {
  VECOCCA_FOR(i) x[i] = alpha;
}
@kernel void vecocca_scale(const dint n, const dfloat alpha, dfloat *x) {
  VECOCCA_FOR(i) x[i] *= alpha;
}
@kernel void vecocca_copy(const dint n, const dfloat *x, dfloat *y) {
  VECOCCA_FOR(i) y[i] = x[i];
}
@kernel void vecocca_swap(const dint n, dfloat *x, dfloat *y) {
  VECOCCA_FOR(i) {
    const dfloat t = x[i];
    x[i] = y[i];
    y[i] = t;
  }
}
@kernel void vecocca_axpy(const dint n, const dfloat alpha, const dfloat *x, dfloat *y) {
  VECOCCA_FOR(i) y[i] += alpha * x[i];
}
@kernel void vecocca_aypx(const dint n, const dfloat beta, const dfloat *x, dfloat *y) {
  VECOCCA_FOR(i) y[i] = x[i] + beta * y[i];
}
@kernel void vecocca_axpby(const dint n, const dfloat alpha, const dfloat beta, const dfloat *x, dfloat *y) {
  VECOCCA_FOR(i) y[i] = (beta == 0) ? alpha * x[i] : alpha * x[i] + beta * y[i];
}
@kernel void vecocca_axpbypcz(const dint n, const dfloat alpha, const dfloat beta, const dfloat gamma, const dfloat *x, const dfloat *y, dfloat *z) {
  VECOCCA_FOR(i) z[i] = (gamma == 0) ? alpha * x[i] + beta * y[i] : alpha * x[i] + beta * y[i] + gamma * z[i];
}
@kernel void vecocca_waxpy(const dint n, const dfloat alpha, const dfloat *x, const dfloat *y, dfloat *w) {
  VECOCCA_FOR(i) w[i] = alpha * x[i] + y[i];
}
@kernel void vecocca_pointwisemult(const dint n, const dfloat *x, const dfloat *y, dfloat *w) {
  VECOCCA_FOR(i) w[i] = x[i] * y[i];
}
@kernel void vecocca_pointwisedivide(const dint n, const dfloat *x, const dfloat *y, dfloat *w) {
  VECOCCA_FOR(i) w[i] = (y[i] == 0) ? 0 : x[i] / y[i];
}

#define VECOCCA_DOT(i) ((double)x[i] * (double)y[i])
#define VECOCCA_ABS(i) ((double)(x[i] < 0 ? -x[i] : x[i]))
#define VECOCCA_SQUARE(i) ((double)x[i] * (double)x[i])
@kernel void vecocca_dot(const dint n, const dint nb, const dfloat *x, const dfloat *y, double *partial) {
  VECOCCA_REDUCE(VECOCCA_DOT, VECOCCA_ADD)
}
@kernel void vecocca_norm1(const dint n, const dint nb, const dfloat *x, double *partial) {
  VECOCCA_REDUCE(VECOCCA_ABS, VECOCCA_ADD)
}
@kernel void vecocca_norm2(const dint n, const dint nb, const dfloat *x, double *partial) {
  VECOCCA_REDUCE(VECOCCA_SQUARE, VECOCCA_ADD)
}
@kernel void vecocca_norminf(const dint n, const dint nb, const dfloat *x, double *partial) {
  VECOCCA_REDUCE(VECOCCA_ABS, VECOCCA_MAX)
}
)OKL";

struct OccaState {
  ::occa::device                                  device;
  std::unordered_map<std::string, ::occa::kernel> kernels;
  PetscInt                                        chunks = 0; // pieces of a vector in the CPU shape of the kernels, 0 for the GPU shape
};

OccaState *state            = nullptr;
PetscBool  package_finalize = PETSC_FALSE;

PetscErrorCode VecOccaFinalizePackage_Private(void)
{
  PetscFunctionBegin;
  PetscCallCXX(delete state);
  state            = nullptr;
  package_finalize = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecOccaGetState_Private(OccaState **s)
{
  PetscFunctionBegin;
  if (!state) {
    PetscDeviceContext dctx;
    ::occa::stream     stream;

    PetscCall(PetscDeviceContextGetCurrentContextAssertType_Internal(&dctx, PETSC_DEVICE_OCCA));
    PetscCallCXX(state = new OccaState());
    PetscCall(PetscDeviceContextGetOCCADevice(dctx, &state->device));
    PetscCall(PetscDeviceContextGetOCCAStream(dctx, &stream));
    PetscCallCXX(state->device.setStream(stream));
    // Serial runs one piece; OpenMP splits the pieces among its threads
    if (state->device.mode() == "Serial") state->chunks = 1;
    else if (state->device.mode() == "OpenMP") state->chunks = Impl<PetscScalar>::max_blocks;
    PetscCall(PetscInfo(NULL, "VECOCCA uses the OCCA device of PetscDeviceContext %s, mode %s\n", ((PetscObject)dctx)->name, state->device.mode().c_str()));
  }
  *s = state;
  PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace

PetscErrorCode Petsc::vec::occa::VecOccaGetDevice_Private(::occa::device **device)
{
  OccaState *s;

  PetscFunctionBegin;
  PetscCall(VecOccaGetState_Private(&s));
  *device = &s->device;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Petsc::vec::occa::VecOccaGetKernel_Private(const char *name, const char *scalar, ::occa::kernel *kernel)
{
  OccaState  *s;
  std::string key;

  PetscFunctionBegin;
  PetscCall(VecOccaGetState_Private(&s));
  PetscCallCXX(key = std::string(name) + ":" + scalar);
  auto it = s->kernels.find(key);
  if (it == s->kernels.end()) {
    ::occa::json props;

    PetscCallCXX(props["defines/dfloat"] = scalar);
    PetscCallCXX(props["defines/dint"] = sizeof(PetscInt) == 8 ? "long long" : "int");
    PetscCallCXX(props["defines/BLOCK"] = Impl<PetscScalar>::block);
    PetscCallCXX(props["defines/VECOCCA_CPU"] = s->chunks > 0 ? 1 : 0);
    PetscCallCXX(props["defines/CHUNKS"] = s->chunks);
    PetscCall(PetscInfo(NULL, "Building the VECOCCA kernel %s\n", key.c_str()));
    PetscCallCXX(it = s->kernels.emplace(key, s->device.buildKernelFromString(okl_source, name, props)).first);
  }
  *kernel = it->second;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Petsc::vec::occa::VecOccaGetChunks_Private(PetscInt *chunks)
{
  OccaState *s;

  PetscFunctionBegin;
  PetscCall(VecOccaGetState_Private(&s));
  *chunks = s->chunks;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Petsc::vec::occa::VecOccaGetMemType_Private(PetscMemType *mtype)
{
  OccaState  *s;
  std::string mode;

  PetscFunctionBegin;
  PetscCall(VecOccaGetState_Private(&s));
  PetscCallCXX(mode = s->device.mode());
  if (mode == "Serial" || mode == "OpenMP") *mtype = PETSC_MEMTYPE_HOST;
  else if (mode == "CUDA") *mtype = PETSC_MEMTYPE_CUDA;
  else if (mode == "HIP") *mtype = PETSC_MEMTYPE_HIP;
  else SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "VECOCCA does not know the memory type of OCCA mode %s", mode.c_str());
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Petsc::vec::occa::VecOccaInitializePackage_Private(void)
{
  PetscFunctionBegin;
  if (package_finalize) PetscFunctionReturn(PETSC_SUCCESS);
  package_finalize = PETSC_TRUE;
  PetscCall(PetscLogEventRegister("VecOccaCopyTo", VEC_CLASSID, &VEC_OccaCopyToDevice));
  PetscCall(PetscLogEventRegister("VecOccaCopyFrom", VEC_CLASSID, &VEC_OccaCopyToHost));
  PetscCall(PetscLogEventSetCollective(VEC_OccaCopyToDevice, PETSC_FALSE));
  PetscCall(PetscLogEventSetCollective(VEC_OccaCopyToHost, PETSC_FALSE));
  {
    PetscBool listed[num_ops] = {};

#define VECOCCA_REGISTER(op, kind) \
  do { \
    const std::size_t i = offsetof(struct _VecOps, op) / sizeof(PetscErrorCode (*)(void)); \
    PetscCheck(!listed[i], PETSC_COMM_SELF, PETSC_ERR_PLIB, "VECOCCA_OPS() lists %s twice", #op); \
    listed[i] = PETSC_TRUE; \
    PetscCall(PetscLogEventRegister("VecOccaHost_" #op, VEC_CLASSID, &VEC_OccaHost[i])); \
    PetscCall(PetscLogEventSetCollective(VEC_OccaHost[i], PETSC_FALSE)); \
  } while (0);
    // one event per slot; only HOST_* operations, and DEVICE ones given host operands, log to it
    VECOCCA_OPS(VECOCCA_REGISTER)
#undef VECOCCA_REGISTER
  }
  PetscCall(PetscRegisterFinalize(VecOccaFinalizePackage_Private));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
   VECSEQOCCA - VECSEQOCCA = "seqocca" - The basic sequential vector, with its values in OCCA memory

   Options Database Keys:
+  -vec_type seqocca      - sets the vector type to `VECSEQOCCA` during a call to `VecSetFromOptions()`
-  -device_occa_mode mode - the OCCA mode of the `PETSC_DEVICE_OCCA` device, for example Serial or OpenMP

   Level: beginner

   Notes:
   The host copy is a `VECSEQ`; the offload mask records which copy is valid. About twenty
   operations (the updates, reductions and pointwise products that Krylov methods call) run as OCCA
   kernels. Every other operation runs on the host by declaration, in `include/petsc/private/vecoccaimpl.hpp`,
   and is logged as `VecOccaHost_<op>` in `-log_view`, next to the copies `VecOccaCopyTo` and
   `VecOccaCopyFrom`.

.seealso: [](ch_vectors), `VecCreate()`, `VecSetType()`, `VecSetFromOptions()`, `VECOCCA`, `VECMPIOCCA`, `VECSEQ`, `VecOccaGetMemory()`
M*/
PETSC_EXTERN PetscErrorCode VecCreate_SeqOcca(Vec v)
{
  PetscFunctionBegin;
  PetscCall(VecCreate_Seq(v));
  PetscCall(Impl<PetscScalar>::Convert<Impl<PetscScalar>>(v, VECSEQOCCA));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
   VECOCCA - VECOCCA = "occa" - A `VECSEQOCCA` on a single-process communicator, and `VECMPIOCCA` otherwise

   Options Database Key:
.  -vec_type occa - sets the vector type to `VECOCCA` during a call to `VecSetFromOptions()`

   Level: beginner

.seealso: [](ch_vectors), `VecCreate()`, `VecSetType()`, `VecSetFromOptions()`, `VECSEQOCCA`, `VECMPIOCCA`
M*/
PETSC_EXTERN PetscErrorCode VecCreate_Occa(Vec v)
{
  PetscMPIInt size;

  PetscFunctionBegin;
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)v), &size));
  PetscCall(VecSetType(v, size == 1 ? VECSEQOCCA : VECMPIOCCA));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecOccaCheck_Private(Vec v)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscCheck(Impl<PetscScalar>::IsOcca(v), PetscObjectComm((PetscObject)v), PETSC_ERR_ARG_WRONG, "Vector of type %s is not a VECOCCA", ((PetscObject)v)->type_name);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@C
  VecOccaGetDevice - Gets the OCCA device on which `VECOCCA` vectors keep their values

  Not Collective

  Output Parameter:
. device - the OCCA device

  Level: intermediate

  Note:
  The device is the one of the current `PetscDeviceContext`, of type `PETSC_DEVICE_OCCA`, whose mode is set by `-device_occa_mode`.

.seealso: [](ch_vectors), `VECOCCA`, `PetscDeviceContextGetOCCADevice()`, `VecOccaGetMemory()`
@*/
PetscErrorCode VecOccaGetDevice(occa::device *device)
{
  ::occa::device *d;

  PetscFunctionBegin;
  PetscAssertPointer(device, 1);
  PetscCall(VecOccaGetDevice_Private(&d));
  *device = *d;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@C
  VecOccaGetMemory - Gets the OCCA memory of a `VECOCCA` with its current values, to read and change

  Logically Collective

  Input Parameter:
. v - the vector

  Output Parameter:
. m - the OCCA memory with the local values

  Level: intermediate

  Note:
  Restore it with `VecOccaRestoreMemory()`, which marks the device copy as the valid one.

.seealso: [](ch_vectors), `VECOCCA`, `VecOccaRestoreMemory()`, `VecOccaGetMemoryRead()`, `VecOccaGetMemoryWrite()`, `VecGetArrayAndMemType()`
@*/
PetscErrorCode VecOccaGetMemory(Vec v, occa::memory *m)
{
  PetscFunctionBegin;
  PetscCall(VecOccaCheck_Private(v));
  PetscAssertPointer(m, 2);
  PetscCall(Impl<PetscScalar>::DeviceReadWrite(v, m));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@C
  VecOccaRestoreMemory - Restores the OCCA memory obtained with `VecOccaGetMemory()`

  Logically Collective

  Input Parameters:
+ v - the vector
- m - the OCCA memory

  Level: intermediate

.seealso: [](ch_vectors), `VECOCCA`, `VecOccaGetMemory()`
@*/
PetscErrorCode VecOccaRestoreMemory(Vec v, occa::memory *m)
{
  PetscFunctionBegin;
  PetscCall(VecOccaCheck_Private(v));
  v->offloadmask = PETSC_OFFLOAD_GPU;
  PetscCall(PetscObjectStateIncrease((PetscObject)v));
  if (m) PetscCallCXX(*m = ::occa::memory());
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@C
  VecOccaGetMemoryRead - Gets the OCCA memory of a `VECOCCA` with its current values, to read only

  Not Collective

  Input Parameter:
. v - the vector

  Output Parameter:
. m - the OCCA memory with the local values

  Level: intermediate

.seealso: [](ch_vectors), `VECOCCA`, `VecOccaRestoreMemoryRead()`, `VecOccaGetMemory()`
@*/
PetscErrorCode VecOccaGetMemoryRead(Vec v, occa::memory *m)
{
  PetscFunctionBegin;
  PetscCall(VecOccaCheck_Private(v));
  PetscAssertPointer(m, 2);
  PetscCall(Impl<PetscScalar>::DeviceRead(v, m));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@C
  VecOccaRestoreMemoryRead - Restores the OCCA memory obtained with `VecOccaGetMemoryRead()`

  Not Collective

  Input Parameters:
+ v - the vector
- m - the OCCA memory

  Level: intermediate

.seealso: [](ch_vectors), `VECOCCA`, `VecOccaGetMemoryRead()`
@*/
PetscErrorCode VecOccaRestoreMemoryRead(Vec v, occa::memory *m)
{
  PetscFunctionBegin;
  PetscCall(VecOccaCheck_Private(v));
  if (m) PetscCallCXX(*m = ::occa::memory());
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@C
  VecOccaGetMemoryWrite - Gets the OCCA memory of a `VECOCCA` to overwrite; its values are not brought up to date

  Logically Collective

  Input Parameter:
. v - the vector

  Output Parameter:
. m - the OCCA memory for the local values

  Level: intermediate

.seealso: [](ch_vectors), `VECOCCA`, `VecOccaRestoreMemoryWrite()`, `VecOccaGetMemory()`
@*/
PetscErrorCode VecOccaGetMemoryWrite(Vec v, occa::memory *m)
{
  PetscFunctionBegin;
  PetscCall(VecOccaCheck_Private(v));
  PetscAssertPointer(m, 2);
  PetscCall(Impl<PetscScalar>::DeviceWrite(v, m));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@C
  VecOccaRestoreMemoryWrite - Restores the OCCA memory obtained with `VecOccaGetMemoryWrite()`

  Logically Collective

  Input Parameters:
+ v - the vector
- m - the OCCA memory

  Level: intermediate

.seealso: [](ch_vectors), `VECOCCA`, `VecOccaGetMemoryWrite()`
@*/
PetscErrorCode VecOccaRestoreMemoryWrite(Vec v, occa::memory *m)
{
  PetscFunctionBegin;
  PetscCall(VecOccaRestoreMemory(v, m));
  PetscFunctionReturn(PETSC_SUCCESS);
}
