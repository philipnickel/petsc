/*
  VECSEQOCCA: the sequential VECOCCA, its OCCA device, kernels and logging.
  See include/petsc/private/vecoccaimpl.hpp for the layout and the table of operations.
*/
#include <petsc/private/vecoccaimpl.hpp>
#include <petsc/private/deviceimpl.h>
#include <petscdevice_occa.h>

#include <vector>

using namespace Petsc::vec::occa;

PetscInt      Petsc::vec::occa::VecOccaSubVectorStateId = -1;
PetscLogEvent Petsc::vec::occa::VEC_OccaCopyToDevice = 0, Petsc::vec::occa::VEC_OccaCopyToHost = 0, Petsc::vec::occa::VEC_OccaHost[num_ops] = {};

namespace
{

/*
  The kernels, in OKL. dfloat is the storage type, dscalar is PetscScalar, dint is PetscInt and dacc
  is the accumulator of reductions: double, or float on devices without double (VECOCCA_DOUBLE 0,
  Metal), where the kernels that need double are left out. A reduction kernel takes the length n and
  the number of blocks nb, and writes one partial result per block, which the host combines.
  VECOCCA_REDUCE(ACC, TERM, COMBINE, INIT) starts every accumulator of type ACC at INIT, the identity
  of COMBINE.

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
#define VECOCCA_MIN(a, b) ((a) < (b) ? (a) : (b))
#if VECOCCA_CPU
// independent accumulators of a reduction, enough to hide the latency of vector floating-point adds
#define VECOCCA_LANES 16
// the first index of piece b of m pieces of [0, n)
#define VECOCCA_START(b, m) ((n / (m)) * (b) + ((b) < n % (m) ? (b) : n % (m)))
#define VECOCCA_FOR(i) \
  for (dint vecocca_b = 0; vecocca_b < CHUNKS; ++vecocca_b; @outer) \
    for (dint vecocca_t = 0; vecocca_t < 1; ++vecocca_t; @inner) \
      for (dint i = VECOCCA_START(vecocca_b, CHUNKS), vecocca_end = VECOCCA_START(vecocca_b + 1, CHUNKS); i < vecocca_end; ++i)
#define VECOCCA_REDUCE(ACC, TERM, COMBINE, INIT) \
  for (dint b = 0; b < nb; ++b; @outer) { \
    for (dint t = 0; t < 1; ++t; @inner) { \
      const dint end = VECOCCA_START(b + 1, nb); \
      ACC        a[VECOCCA_LANES], r = (INIT); \
      dint       i = VECOCCA_START(b, nb); \
      for (int k = 0; k < VECOCCA_LANES; ++k) a[k] = (INIT); \
      for (; i + VECOCCA_LANES <= end; i += VECOCCA_LANES) \
        for (int k = 0; k < VECOCCA_LANES; ++k) a[k] = COMBINE(a[k], TERM(i + k)); \
      for (; i < end; ++i) r = COMBINE(r, TERM(i)); \
      for (int k = 0; k < VECOCCA_LANES; ++k) r = COMBINE(r, a[k]); \
      partial[b] = r; \
    } \
  }
#else
#define VECOCCA_FOR(i) for (dint i = 0; i < n; ++i; @tile(BLOCK, @outer, @inner))
#define VECOCCA_REDUCE(ACC, TERM, COMBINE, INIT) \
  for (dint b = 0; b < nb; ++b; @outer) { \
    @shared ACC s[BLOCK]; \
    for (dint t = 0; t < BLOCK; ++t; @inner) { \
      ACC acc = (INIT); \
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
@kernel void vecocca_shift(const dint n, const dfloat alpha, dfloat *x) {
  VECOCCA_FOR(i) x[i] += alpha;
}
@kernel void vecocca_reciprocal(const dint n, dfloat *x) {
  VECOCCA_FOR(i) x[i] = (x[i] == 0) ? 0 : 1 / x[i];
}
@kernel void vecocca_abs(const dint n, dfloat *x) {
  VECOCCA_FOR(i) x[i] = (x[i] < 0) ? -x[i] : x[i];
}
@kernel void vecocca_pointwisedivide(const dint n, const dfloat *x, const dfloat *y, dfloat *w) {
  VECOCCA_FOR(i) w[i] = (y[i] == 0) ? 0 : x[i] / y[i];
}
#if VECOCCA_DOUBLE
@kernel void vecocca_widen(const dint n, const dfloat *x, dscalar *y) {
  VECOCCA_FOR(i) y[i] = (dscalar)x[i];
}
@kernel void vecocca_narrow(const dint n, const dscalar *x, dfloat *y) {
  VECOCCA_FOR(i) y[i] = (dfloat)x[i];
}
#endif

#define VECOCCA_DOT(i) ((dacc)x[i] * (dacc)y[i])
#define VECOCCA_VALUE(i) ((dacc)x[i])
#define VECOCCA_ABS(i) ((dacc)(x[i] < 0 ? -x[i] : x[i]))
#define VECOCCA_SQUARE(i) ((dacc)x[i] * (dacc)x[i])
@kernel void vecocca_dot(const dint n, const dint nb, const dfloat *x, const dfloat *y, dacc *partial) {
  VECOCCA_REDUCE(dacc, VECOCCA_DOT, VECOCCA_ADD, 0)
}
@kernel void vecocca_sum(const dint n, const dint nb, const dfloat *x, dacc *partial) {
  VECOCCA_REDUCE(dacc, VECOCCA_VALUE, VECOCCA_ADD, 0)
}
@kernel void vecocca_norm1(const dint n, const dint nb, const dfloat *x, dacc *partial) {
  VECOCCA_REDUCE(dacc, VECOCCA_ABS, VECOCCA_ADD, 0)
}
@kernel void vecocca_norm2(const dint n, const dint nb, const dfloat *x, dacc *partial) {
  VECOCCA_REDUCE(dacc, VECOCCA_SQUARE, VECOCCA_ADD, 0)
}
@kernel void vecocca_norminf(const dint n, const dint nb, const dfloat *x, dacc *partial) {
  VECOCCA_REDUCE(dacc, VECOCCA_ABS, VECOCCA_MAX, 0)
}
// the largest and smallest value, from init (the smallest and largest real), and the first index with value (n if there is none)
@kernel void vecocca_max(const dint n, const dint nb, const dacc init, const dfloat *x, dacc *partial) {
  VECOCCA_REDUCE(dacc, VECOCCA_VALUE, VECOCCA_MAX, init)
}
@kernel void vecocca_min(const dint n, const dint nb, const dacc init, const dfloat *x, dacc *partial) {
  VECOCCA_REDUCE(dacc, VECOCCA_VALUE, VECOCCA_MIN, init)
}
#define VECOCCA_INDEX_OF(i) (x[i] == value ? i : n)
@kernel void vecocca_indexof(const dint n, const dint nb, const dfloat value, const dfloat *x, dint *partial) {
  VECOCCA_REDUCE(dint, VECOCCA_INDEX_OF, VECOCCA_MIN, n)
}
)OKL";

struct OccaState {
  ::occa::device                                  device;
  std::unordered_map<std::string, ::occa::kernel> kernels;
  PetscInt                                        chunks     = 0;          // pieces of a vector in the CPU shape of the kernels, 0 for the GPU shape
  PetscBool                                       has_double = PETSC_TRUE; // whether the kernels may use double; Metal has none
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
    PetscBool          gpu_shape = PETSC_FALSE, no_double = PETSC_FALSE;

    PetscCall(PetscDeviceContextGetCurrentContextAssertType_Internal(&dctx, PETSC_DEVICE_OCCA));
    PetscCallCXX(state = new OccaState());
    PetscCall(PetscDeviceContextGetOCCADevice(dctx, &state->device));
    // Serial runs one piece; OpenMP splits the pieces among its threads
    if (state->device.mode() == "Serial") state->chunks = 1;
    else if (state->device.mode() == "OpenMP") state->chunks = Impl<PetscScalar>::max_blocks;
    state->has_double = state->device.mode() == "Metal" ? PETSC_FALSE : PETSC_TRUE;
    // test the GPU shape of the kernels, and the kernels of a device without double, on a CPU device
    PetscCall(PetscOptionsGetBool(NULL, NULL, "-vec_occa_gpu_shape", &gpu_shape, NULL));
    PetscCall(PetscOptionsGetBool(NULL, NULL, "-vec_occa_no_double", &no_double, NULL));
    if (gpu_shape) state->chunks = 0;
    if (no_double) state->has_double = PETSC_FALSE;
    PetscCall(PetscInfo(NULL, "VECOCCA uses the OCCA device of PetscDeviceContext %s, mode %s\n", ((PetscObject)dctx)->name, state->device.mode().c_str()));
  }
  *s = state;
  PetscFunctionReturn(PETSC_SUCCESS);
}

// the state, its device set to the stream of the current PetscDeviceContext, so that VECOCCA's work is ordered with the other work there
PetscErrorCode VecOccaGetStateOnCurrentStream_Private(OccaState **s)
{
  PetscDeviceContext dctx;
  ::occa::stream     stream;

  PetscFunctionBegin;
  PetscCall(VecOccaGetState_Private(s));
  PetscCall(PetscDeviceContextGetCurrentContextAssertType_Internal(&dctx, PETSC_DEVICE_OCCA));
  PetscCall(PetscDeviceContextGetOCCAStream(dctx, &stream));
  if (!((*s)->device.getStream() == stream)) PetscCallCXX((*s)->device.setStream(stream));
  PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace

PetscErrorCode Petsc::vec::occa::VecOccaGetDevice_Private(::occa::device **device)
{
  OccaState *s;

  PetscFunctionBegin;
  PetscCall(VecOccaGetStateOnCurrentStream_Private(&s));
  *device = &s->device;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Petsc::vec::occa::VecOccaGetKernel_Private(const char *name, const char *scalar, ::occa::kernel *kernel)
{
  OccaState  *s;
  std::string key;

  PetscFunctionBegin;
  PetscCall(VecOccaGetStateOnCurrentStream_Private(&s));
  PetscCallCXX(key = std::string(name) + ":" + scalar);
  auto it = s->kernels.find(key);
  if (it == s->kernels.end()) {
    ::occa::json props;

    PetscCheck(s->has_double || (std::string(scalar) != "double" && std::string(name) != "vecocca_widen" && std::string(name) != "vecocca_narrow"), PETSC_COMM_SELF, PETSC_ERR_SUP, "OCCA mode %s has no double: use -vec_type occasingle or a host vector",
               s->device.mode().c_str());
    PetscCallCXX(props["defines/dfloat"] = scalar);
    PetscCallCXX(props["defines/dscalar"] = ScalarName<PetscScalar>::value);
    PetscCallCXX(props["defines/dacc"] = s->has_double ? "double" : "float");
    PetscCallCXX(props["defines/VECOCCA_DOUBLE"] = s->has_double ? 1 : 0);
    // Metal has long, not long long
    PetscCallCXX(props["defines/dint"] = sizeof(PetscInt) == 8 ? (s->device.mode() == "Metal" ? "long" : "long long") : "int");
    // Metal compiles with fast math by default, which drops NaN and Inf and divides approximately
    if (s->device.mode() == "Metal") PetscCallCXX(props["compiler_flags"] = "-fno-fast-math");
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

PetscErrorCode Petsc::vec::occa::VecOccaHasDouble_Private(PetscBool *has_double)
{
  OccaState *s;

  PetscFunctionBegin;
  PetscCall(VecOccaGetState_Private(&s));
  *has_double = s->has_double;
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Serial and OpenMP run on the host; Metal on Apple silicon shares the host memory (the buffer contents are host pointers)
PetscErrorCode Petsc::vec::occa::VecOccaIsShared_Private(PetscBool *shared)
{
  OccaState  *s;
  std::string mode;

  PetscFunctionBegin;
  PetscCall(VecOccaGetState_Private(&s));
  PetscCallCXX(mode = s->device.mode());
  *shared = (PetscBool)(mode == "Serial" || mode == "OpenMP" || mode == "Metal");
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
.  -device_occa_mode mode - the OCCA mode of the `PETSC_DEVICE_OCCA` device, for example Serial or OpenMP
.  -vec_occa_gpu_shape    - run the kernels in their GPU shape (blocks of threads, shared-memory reductions) also on a CPU mode, to test them
-  -vec_occa_no_double    - build the kernels as for a device without `double` (Metal) also on a CPU mode, to test them

   Level: beginner

   Notes:
   The host copy is a `VECSEQ`; the offload mask records which copy is valid. About twenty
   operations (the updates, reductions and pointwise products that Krylov methods call) run as OCCA
   kernels. Every other operation runs on the host by declaration, in `include/petsc/private/vecoccaimpl.hpp`,
   and is logged as `VecOccaHost_<op>` in `-log_view`, next to the copies `VecOccaCopyTo` and
   `VecOccaCopyFrom`.

   The Metal mode has no `double`, so `VECSEQOCCA` is not available there with a double `PetscScalar`.
   `VECSEQOCCASINGLE` is, and its reductions accumulate in `float`.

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

/*MC
   VECSEQOCCASINGLE - VECSEQOCCASINGLE = "seqoccasingle" - A sequential vector whose values are stored in single precision in OCCA memory

   Options Database Key:
.  -vec_type seqoccasingle - sets the vector type to `VECSEQOCCASINGLE` during a call to `VecSetFromOptions()`

   Level: intermediate

   Notes:
   The values exist on the device only, as `float`, whatever `PetscScalar` is. `VecGetPrecision()` gives
   `PETSC_PRECISION_SINGLE`. The vector has the operations of `VECSEQOCCA` that run as OCCA kernels, with reductions
   accumulated in double, and also `VecSum()`, `VecShift()`, `VecReciprocal()`, `VecSetRandom()` and an ASCII `VecView()`.
   It has no array of `PetscScalar`: `VecGetArray()` and every operation that needs one generate an error, and so does an
   operation with an operand of another type. Its values reach other vectors through `VecCopyCast()`, on the device for a
   `VECOCCA` and through a logged copy (`VecOccaCopyTo`, `VecOccaCopyFrom`) for any other type.

   Its use is a preconditioner in single precision under a Krylov method in double, see `PCSetPrecision()`, whose
   operators are `MATSHELL`s that act on the OCCA memory (`VecOccaGetMemory()`).

.seealso: [](ch_vectors), `VECOCCASINGLE`, `VECMPIOCCASINGLE`, `VECSEQOCCA`, `VecCopyCast()`, `VecGetPrecision()`, `PCSetPrecision()`
M*/
PETSC_EXTERN PetscErrorCode VecCreate_SeqOccaSingle(Vec v)
{
  PetscMPIInt size;

  PetscFunctionBegin;
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)v), &size));
  PetscCheck(size <= 1, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Cannot create VECSEQOCCASINGLE on more than one process");
  PetscCall(VecCreate_Seq_Private(v, NULL));
  PetscCall(Impl<float>::Convert<Impl<float>>(v, VECSEQOCCASINGLE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
   VECOCCASINGLE - VECOCCASINGLE = "occasingle" - A `VECSEQOCCASINGLE` on a single-process communicator, and `VECMPIOCCASINGLE` otherwise

   Options Database Key:
.  -vec_type occasingle - sets the vector type to `VECOCCASINGLE` during a call to `VecSetFromOptions()`

   Level: intermediate

.seealso: [](ch_vectors), `VECSEQOCCASINGLE`, `VECMPIOCCASINGLE`, `VECOCCA`
M*/
PETSC_EXTERN PetscErrorCode VecCreate_OccaSingle(Vec v)
{
  PetscMPIInt size;

  PetscFunctionBegin;
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)v), &size));
  PetscCall(VecSetType(v, size == 1 ? VECSEQOCCASINGLE : VECMPIOCCASINGLE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// y = x between a VECOCCASINGLE and a vector in PetscScalar precision, either way (VecCopyCast())
PetscErrorCode Petsc::vec::occa::VecOccaCopyCast_Private(Vec x, Vec y)
{
  using Single         = Impl<float>;
  using Scalar         = Impl<PetscScalar>;
  const PetscInt     n = x->map->n;
  ::occa::memory     xd, yd;
  ::occa::kernel     k;
  std::vector<float> values;

  PetscFunctionBegin;
  if (Single::IsOcca(x)) {
    PetscCheck(y->precision == PETSC_SCALAR_PRECISION, PetscObjectComm((PetscObject)x), PETSC_ERR_SUP, "A vector of type %s is cast to one in %s precision only", ((PetscObject)x)->type_name, PetscPrecisionTypes[PETSC_SCALAR_PRECISION]);
    PetscCall(Single::DeviceRead(x, &xd));
    if (Scalar::AllOnDevice(y)) {
      PetscCall(Scalar::DeviceWrite(y, &yd));
      PetscCall(Single::Kernel("vecocca_widen", &k));
      PetscCall(PetscLogGpuTimeBegin());
      if (n) PetscCallCXX(k(n, xd, yd));
      PetscCall(PetscLogGpuTimeEnd());
    } else {
      PetscScalar *a;

      PetscCallCXX(values.resize(n));
      PetscCall(PetscLogEventBegin(VEC_OccaCopyToHost, x, 0, 0, 0));
      if (n) PetscCallCXX(xd.copyTo(values.data(), n));
      PetscCall(PetscLogGpuToCpu(n * sizeof(float)));
      PetscCall(PetscLogEventEnd(VEC_OccaCopyToHost, x, 0, 0, 0));
      PetscCall(VecGetArrayWrite(y, &a));
      for (PetscInt i = 0; i < n; ++i) a[i] = (PetscScalar)values[i];
      PetscCall(VecRestoreArrayWrite(y, &a));
    }
  } else {
    PetscCheck(Single::IsOcca(y) && x->precision == PETSC_SCALAR_PRECISION, PetscObjectComm((PetscObject)x), PETSC_ERR_SUP, "A vector of type %s is cast to one of type %s", ((PetscObject)x)->type_name, ((PetscObject)y)->type_name);
    PetscCall(Single::DeviceWrite(y, &yd));
    if (Scalar::AllOnDevice(x)) {
      PetscCall(Scalar::DeviceRead(x, &xd));
      PetscCall(Single::Kernel("vecocca_narrow", &k));
      PetscCall(PetscLogGpuTimeBegin());
      if (n) PetscCallCXX(k(n, xd, yd));
      PetscCall(PetscLogGpuTimeEnd());
    } else {
      const PetscScalar *a;

      PetscCallCXX(values.resize(n));
      PetscCall(VecGetArrayRead(x, &a));
      for (PetscInt i = 0; i < n; ++i) values[i] = (float)PetscRealPart(a[i]);
      PetscCall(VecRestoreArrayRead(x, &a));
      PetscCall(PetscLogEventBegin(VEC_OccaCopyToDevice, y, 0, 0, 0));
      if (n) PetscCallCXX(yd.copyFrom(values.data(), n));
      PetscCall(PetscLogCpuToGpu(n * sizeof(float)));
      PetscCall(PetscLogEventEnd(VEC_OccaCopyToDevice, y, 0, 0, 0));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode VecOccaCheck_Private(Vec v)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(v, VEC_CLASSID, 1);
  PetscCheck(Impl<PetscScalar>::IsOcca(v) || Impl<float>::IsOcca(v) || VecOccaDFIs_Private(v), PetscObjectComm((PetscObject)v), PETSC_ERR_ARG_WRONG, "Vector of type %s is not a VECOCCA, VECOCCASINGLE or VECSEQOCCADF", ((PetscObject)v)->type_name);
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

  Notes:
  Restore it with `VecOccaRestoreMemory()`, which marks the device copy as the valid one.

  The memory holds `PetscScalar` for a `VECOCCA`, `float` for a `VECOCCASINGLE`, and 2n `float`s, the pairs (hi, lo), for a `VECSEQOCCADF`.

.seealso: [](ch_vectors), `VECOCCA`, `VecOccaRestoreMemory()`, `VecOccaGetMemoryRead()`, `VecOccaGetMemoryWrite()`, `VecGetArrayAndMemType()`
@*/
PetscErrorCode VecOccaGetMemory(Vec v, occa::memory *m)
{
  PetscFunctionBegin;
  PetscCall(VecOccaCheck_Private(v));
  PetscAssertPointer(m, 2);
  if (VecOccaDFIs_Private(v)) PetscCall(VecOccaDFGetMemory_Private(v, m));
  else if (Impl<float>::IsOcca(v)) PetscCall(Impl<float>::DeviceReadWrite(v, m));
  else PetscCall(Impl<PetscScalar>::DeviceReadWrite(v, m));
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
  if (VecOccaDFIs_Private(v)) PetscCall(VecOccaDFGetMemory_Private(v, m));
  else if (Impl<float>::IsOcca(v)) PetscCall(Impl<float>::DeviceRead(v, m));
  else PetscCall(Impl<PetscScalar>::DeviceRead(v, m));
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
  if (VecOccaDFIs_Private(v)) PetscCall(VecOccaDFGetMemory_Private(v, m));
  else if (Impl<float>::IsOcca(v)) PetscCall(Impl<float>::DeviceWrite(v, m));
  else PetscCall(Impl<PetscScalar>::DeviceWrite(v, m));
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

/*@C
  VecOccaSetPadding - Makes the OCCA memory of a `VECOCCA` or `VECOCCASINGLE` hold entries past its local values

  Logically Collective

  Input Parameters:
+ v       - the vector
- padding - the number of entries past the local values

  Level: advanced

  Notes:
  The memory from `VecOccaGetMemory()` then holds the local values followed by `padding` entries that belong to the
  caller: no operation of the vector reads or writes them, and they are not copied to the host. A kernel can use
  them for the values of other processes it reads together with the local ones, as the ghost values of
  `VecCreateGhost()` follow the local values on the host. `VecDuplicate()` keeps the padding; the padding of the new
  vector starts out with unspecified values. The values already on the device are kept.

.seealso: [](ch_vectors), `VECOCCA`, `VecOccaGetPadding()`, `VecOccaGetMemory()`, `VecCreateGhost()`
@*/
PetscErrorCode VecOccaSetPadding(Vec v, PetscInt padding)
{
  PetscFunctionBegin;
  PetscCall(VecOccaCheck_Private(v));
  PetscValidLogicalCollectiveInt(v, padding, 2);
  PetscCheck(padding >= 0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Padding %" PetscInt_FMT " must be nonnegative", padding);
  if (Impl<float>::IsOcca(v)) PetscCall(Impl<float>::SetPadding(v, padding));
  else PetscCall(Impl<PetscScalar>::SetPadding(v, padding));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@C
  VecOccaGetPadding - Gets the number of entries the OCCA memory of a `VECOCCA` or `VECOCCASINGLE` holds past its local values

  Not Collective

  Input Parameter:
. v - the vector

  Output Parameter:
. padding - the number of entries past the local values

  Level: advanced

.seealso: [](ch_vectors), `VECOCCA`, `VecOccaSetPadding()`
@*/
PetscErrorCode VecOccaGetPadding(Vec v, PetscInt *padding)
{
  PetscFunctionBegin;
  PetscCall(VecOccaCheck_Private(v));
  PetscAssertPointer(padding, 2);
  *padding = Impl<float>::IsOcca(v) ? VecOccaCast<float>(v)->padding : VecOccaCast<PetscScalar>(v)->padding;
  PetscFunctionReturn(PETSC_SUCCESS);
}
