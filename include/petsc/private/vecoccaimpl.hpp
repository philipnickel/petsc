#pragma once

#include <petscvec_occa.hpp>
#include <petsc/private/vecimpl.h>
#include <../src/vec/vec/impls/dvecimpl.h>
#include <../src/vec/vec/impls/mpi/pvecimpl.h>

#include <cfloat>
#include <cstddef>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

/*
  VECOCCA: a Vec whose values live in an occa::memory, with a host copy in the VECSEQ/VECMPI array.

  The host side is a plain VECSEQ or VECMPI (v->data), so assembly, set values, viewers and every
  other host routine work unchanged. The device side is a Vec_Occa in v->spptr. v->offloadmask says
  which copy is valid (PETSC_OFFLOAD_CPU, PETSC_OFFLOAD_GPU or PETSC_OFFLOAD_BOTH), as in VECCUPM.

  Every slot of _VecOps is declared in VECOCCA_OPS() with one of these kinds:
    DEVICE     - an OCCA kernel
    MEMORY     - VECOCCA's own array access and memory management (computes no values)
    HOST_READ  - the VECSEQ/VECMPI operation on the host copy; reads the values
    HOST_WRITE - the VECSEQ/VECMPI operation on the host copy; changes the values
    BASE       - unchanged from VECSEQ/VECMPI: touches no values, or is NULL so that the interface
                 default runs through VecGetArray()
  A host operation copies the valid data to the host first, and is logged as its own event
  (VecOccaHost_<op>), so -log_view shows how many host round trips a run made. A DEVICE operation
  whose operands are not all VECOCCA, or are bound to the CPU, runs the same logged host path.
  Moving an operation to the device is a change of its kind here plus its kernel.

  VECOCCASINGLE is the same implementation with float storage (Impl<float>). It has no host copy:
  its DEVICE and MEMORY-for-the-device operations are its only ones, every HOST_* and getarray
  slot is NULL, so PETSc refuses what would read its values as PetscScalar ("Cannot get array"),
  and an operation with an operand that is not a VECOCCASINGLE generates an error. Its values reach
  other vectors through VecCopyCast() only. Reductions accumulate in double for both types, or in
  float on a device without double (Metal), where VECOCCA itself is not available.
*/
#define VECOCCA_OPS(X) \
  X(duplicate, MEMORY) \
  X(duplicatevecs, MEMORY) \
  X(destroyvecs, BASE) \
  X(dot, DEVICE) \
  X(mdot, DEVICE) \
  X(norm, DEVICE) \
  X(tdot, DEVICE) \
  X(mtdot, DEVICE) \
  X(scale, DEVICE) \
  X(copy, DEVICE) \
  X(set, DEVICE) \
  X(swap, DEVICE) \
  X(axpy, DEVICE) \
  X(axpby, DEVICE) \
  X(maxpy, DEVICE) \
  X(aypx, DEVICE) \
  X(waxpy, DEVICE) \
  X(axpbypcz, DEVICE) \
  X(pointwisemult, DEVICE) \
  X(pointwisedivide, DEVICE) \
  X(setvalues, HOST_WRITE) \
  X(assemblybegin, HOST_READ) \
  X(assemblyend, HOST_WRITE) \
  X(getarray, MEMORY) \
  X(getsize, BASE) \
  X(getlocalsize, BASE) \
  X(restorearray, MEMORY) \
  X(max, DEVICE) \
  X(min, DEVICE) \
  X(setrandom, HOST_WRITE) \
  X(setoption, BASE) \
  X(setvaluesblocked, HOST_WRITE) \
  X(destroy, MEMORY) \
  X(view, HOST_READ) \
  X(placearray, MEMORY) \
  X(replacearray, MEMORY) \
  X(dot_local, DEVICE) \
  X(tdot_local, DEVICE) \
  X(norm_local, DEVICE) \
  X(mdot_local, DEVICE) \
  X(mtdot_local, DEVICE) \
  X(load, HOST_WRITE) \
  X(reciprocal, DEVICE) \
  X(conjugate, HOST_WRITE) \
  X(setlocaltoglobalmapping, BASE) \
  X(getlocaltoglobalmapping, BASE) \
  X(resetarray, MEMORY) \
  X(setfromoptions, BASE) \
  X(maxpointwisedivide, HOST_READ) \
  X(pointwisemax, HOST_WRITE) \
  X(pointwisemaxabs, HOST_WRITE) \
  X(pointwisemin, HOST_WRITE) \
  X(getvalues, HOST_READ) \
  X(sqrt, BASE) \
  X(abs, DEVICE) \
  X(exp, BASE) \
  X(log, BASE) \
  X(shift, DEVICE) \
  X(create, BASE) \
  X(stridegather, HOST_WRITE) \
  X(stridescatter, HOST_WRITE) \
  X(dotnorm2, BASE) \
  X(getsubvector, MEMORY) \
  X(restoresubvector, MEMORY) \
  X(getarrayread, MEMORY) \
  X(restorearrayread, MEMORY) \
  X(stridesubsetgather, HOST_WRITE) \
  X(stridesubsetscatter, HOST_WRITE) \
  X(viewnative, HOST_READ) \
  X(loadnative, HOST_WRITE) \
  X(createlocalvector, BASE) \
  X(getlocalvector, BASE) \
  X(restorelocalvector, BASE) \
  X(getlocalvectorread, BASE) \
  X(restorelocalvectorread, BASE) \
  X(bindtocpu, MEMORY) \
  X(getarraywrite, MEMORY) \
  X(restorearraywrite, MEMORY) \
  X(getarrayandmemtype, MEMORY) \
  X(restorearrayandmemtype, MEMORY) \
  X(getarrayreadandmemtype, MEMORY) \
  X(restorearrayreadandmemtype, MEMORY) \
  X(getarraywriteandmemtype, MEMORY) \
  X(restorearraywriteandmemtype, MEMORY) \
  X(concatenate, BASE) \
  X(sum, DEVICE) \
  X(setpreallocationcoo, HOST_READ) \
  X(setvaluescoo, HOST_WRITE) \
  X(errorwnorm, BASE) \
  X(maxpby, BASE) \
  X(setstdbasis, BASE)

namespace Petsc
{
namespace vec
{
namespace occa
{

constexpr std::size_t num_ops = sizeof(struct _VecOps) / sizeof(PetscErrorCode (*)(void));

#define VECOCCA_COUNT_(op, kind) +1
static_assert(num_ops == 0 VECOCCA_OPS(VECOCCA_COUNT_), "VECOCCA_OPS() must list every slot of _VecOps");
#undef VECOCCA_COUNT_

PETSC_INTERN PetscLogEvent  VEC_OccaCopyToDevice, VEC_OccaCopyToHost, VEC_OccaHost[num_ops];
PETSC_INTERN PetscErrorCode VecOccaInitializePackage_Private(void);
PETSC_INTERN PetscErrorCode VecOccaGetDevice_Private(::occa::device **);
PETSC_INTERN PetscErrorCode VecOccaGetKernel_Private(const char *, const char *, ::occa::kernel *);
PETSC_INTERN PetscErrorCode VecOccaGetChunks_Private(PetscInt *);
PETSC_INTERN PetscErrorCode VecOccaHasDouble_Private(PetscBool *);
PETSC_INTERN PetscErrorCode VecOccaIsShared_Private(PetscBool *);
PETSC_INTERN PetscErrorCode VecOccaCopyCast_Private(Vec, Vec);
PETSC_INTERN PetscInt       VecOccaSubVectorStateId;
PETSC_INTERN PetscBool      VecOccaDFIs_Private(Vec);
PETSC_INTERN PetscErrorCode VecOccaDFGetMemory_Private(Vec, ::occa::memory *);

// The OCCA type name of T, used as dfloat in the kernels
template <typename T>
struct ScalarName;
template <>
struct ScalarName<double> {
  static constexpr const char *value = "double";
};
template <>
struct ScalarName<float> {
  static constexpr const char *value = "float";
};

// The device data of a VECOCCA
template <typename T>
struct Vec_Occa {
  ::occa::memory d;                                   // device copy of the local values
  ::occa::memory partial;                             // per-block partial results of reductions, max_blocks of 8 bytes
  PetscInt       padding                   = 0;       // entries of d past the local values, the caller's (VecOccaSetPadding())
  struct _VecOps host_ops                  = {};      // the VECSEQ/VECMPI operations, for the host path
  PetscErrorCode (*setops)(Vec, PetscBool) = nullptr; // fills v->ops for the device or the host
};

template <typename T>
static inline Vec_Occa<T> *VecOccaCast(Vec v)
{
  return static_cast<Vec_Occa<T> *>(v->spptr);
}

static inline PetscErrorCode VecOccaLogFlops(PetscLogDouble n)
{
  PetscFunctionBegin;
  PetscCall(PetscLogGpuFlops(n));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  The implementation, a template over the scalar type T (CUPM pattern). Impl<T> serves VECSEQOCCA;
  ImplMPI<T> derives from it and replaces the operations that need a reduction across processes.
*/
template <typename T>
struct Impl {
  using scalar = T;

  // whether T is PetscScalar, so that a host copy (VECSEQ, VECMPI) can hold the values
  static constexpr bool IsScalar = std::is_same<T, PetscScalar>::value;

  static constexpr int block      = 256; // threads per block in the kernels
  static constexpr int max_blocks = 256; // blocks in a reduction

  // ---------------------------------------------------------------------------------------
  // Memory and validity
  // ---------------------------------------------------------------------------------------
  static bool IsOcca(Vec x) noexcept { return x && x->ops->duplicate == Impl<T>::duplicate; }

  static PetscErrorCode IsOnDevice(Vec x, PetscBool *flg) noexcept
  {
    PetscFunctionBegin;
    *flg = (PetscBool)(IsOcca(x) && !x->boundtocpu);
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  template <typename... Vecs>
  static bool AllOnDevice(Vecs... xs) noexcept
  {
    return ((IsOcca(xs) && !xs->boundtocpu) && ...);
  }

  static T *HostArray(Vec v) noexcept { return *reinterpret_cast<T **>(v->data); }

  // whether the host copy of v is its device memory, on a device the host addresses (VecOccaIsShared_Private())
  static bool Aliased(Vec v) noexcept
  {
    auto *o = VecOccaCast<T>(v);

    if constexpr (!IsScalar) return false;
    else return o->d.isInitialized() && HostArray(v) == o->d.template ptr<T>();
  }

  // on a device whose memory the host addresses, the host copy of v becomes its device memory, so that moving values between them is a synchronization; a host array v does not own stays
  static PetscErrorCode Alias(Vec v) noexcept
  {
    auto     *o   = VecOccaCast<T>(v);
    auto     *seq = static_cast<Vec_Seq *>(v->data);
    PetscBool shared;

    PetscFunctionBegin;
    if constexpr (IsScalar) {
      PetscCall(VecOccaIsShared_Private(&shared));
      if (shared && seq->array_allocated && seq->array == seq->array_allocated && !seq->unplacedarray) {
        PetscCall(DeviceAllocate(v));
        if (v->map->n) PetscCallCXX(o->d.copyFrom(seq->array, v->map->n));
        PetscCall(PetscFree(seq->array_allocated));
        PetscCallCXX(seq->array = o->d.template ptr<T>());
      }
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode DeviceAllocate(Vec v) noexcept
  {
    auto           *o = VecOccaCast<T>(v);
    std::size_t     n = static_cast<std::size_t>(PetscMax(v->map->n + o->padding, 1));
    ::occa::device *dev;

    PetscFunctionBegin;
    if (o->d.isInitialized() && o->d.length() >= n) PetscFunctionReturn(PETSC_SUCCESS);
    PetscCall(VecOccaGetDevice_Private(&dev));
    PetscCallCXX(o->d = dev->malloc<T>(n));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // device memory for the local values and `padding` entries past them; values on the device are kept
  static PetscErrorCode SetPadding(Vec v, PetscInt padding) noexcept
  {
    auto *o = VecOccaCast<T>(v);

    PetscFunctionBegin;
    if (o->d.isInitialized() && o->d.length() < static_cast<std::size_t>(v->map->n + padding)) {
      ::occa::memory old     = o->d;
      const bool     aliased = Aliased(v);

      o->d       = ::occa::memory();
      o->padding = padding;
      PetscCall(DeviceAllocate(v));
      if (v->map->n && (aliased || v->offloadmask == PETSC_OFFLOAD_GPU || v->offloadmask == PETSC_OFFLOAD_BOTH)) PetscCallCXX(o->d.copyFrom(old, v->map->n));
      if constexpr (IsScalar) {
        if (aliased) PetscCallCXX(static_cast<Vec_Seq *>(v->data)->array = o->d.template ptr<T>());
      }
    }
    o->padding = padding;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode CopyToDevice(Vec v) noexcept
  {
    PetscFunctionBegin;
    PetscCall(DeviceAllocate(v));
    if constexpr (!IsScalar) {
      // no host copy: the device memory holds the values from the start, zero
      if (v->offloadmask != PETSC_OFFLOAD_GPU) {
        ::occa::kernel k;

        v->offloadmask = PETSC_OFFLOAD_GPU;
        PetscCall(Kernel("vecocca_set", &k));
        if (v->map->n) PetscCallCXX(k(v->map->n, (T)0, VecOccaCast<T>(v)->d));
      }
      PetscFunctionReturn(PETSC_SUCCESS);
    }
    if (v->offloadmask == PETSC_OFFLOAD_CPU || v->offloadmask == PETSC_OFFLOAD_UNALLOCATED) {
      const std::size_t bytes = static_cast<std::size_t>(v->map->n) * sizeof(T);

      if (Aliased(v)) {
        v->offloadmask = PETSC_OFFLOAD_BOTH;
        PetscFunctionReturn(PETSC_SUCCESS);
      }
      PetscCall(PetscLogEventBegin(VEC_OccaCopyToDevice, v, 0, 0, 0));
      if (bytes) PetscCallCXX(VecOccaCast<T>(v)->d.copyFrom(HostArray(v), v->map->n));
      PetscCall(PetscLogCpuToGpu(bytes));
      PetscCall(PetscLogEventEnd(VEC_OccaCopyToDevice, v, 0, 0, 0));
      v->offloadmask = PETSC_OFFLOAD_BOTH;
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode CopyToHost(Vec v) noexcept
  {
    PetscFunctionBegin;
    if (v->offloadmask == PETSC_OFFLOAD_GPU) {
      const std::size_t bytes = static_cast<std::size_t>(v->map->n) * sizeof(T);

      if (Aliased(v)) {
        ::occa::device *dev;

        // the host reads the device memory itself, once the kernels that write it are done
        PetscCall(VecOccaGetDevice_Private(&dev));
        PetscCallCXX(dev->finish());
        v->offloadmask = PETSC_OFFLOAD_BOTH;
        PetscFunctionReturn(PETSC_SUCCESS);
      }
      PetscCall(PetscLogEventBegin(VEC_OccaCopyToHost, v, 0, 0, 0));
      if (bytes) PetscCallCXX(VecOccaCast<T>(v)->d.copyTo(HostArray(v), v->map->n));
      PetscCall(PetscLogGpuToCpu(bytes));
      PetscCall(PetscLogEventEnd(VEC_OccaCopyToHost, v, 0, 0, 0));
      v->offloadmask = PETSC_OFFLOAD_BOTH;
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // device memory that holds the current values, to read
  static PetscErrorCode DeviceRead(Vec v, ::occa::memory *m) noexcept
  {
    PetscFunctionBegin;
    PetscCall(CopyToDevice(v));
    *m = VecOccaCast<T>(v)->d;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // device memory to read and change; the caller marks the device valid
  static PetscErrorCode DeviceReadWrite(Vec v, ::occa::memory *m) noexcept
  {
    PetscFunctionBegin;
    PetscCall(CopyToDevice(v));
    *m             = VecOccaCast<T>(v)->d;
    v->offloadmask = PETSC_OFFLOAD_GPU;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // device memory to overwrite; its old values are not copied
  static PetscErrorCode DeviceWrite(Vec v, ::occa::memory *m) noexcept
  {
    PetscFunctionBegin;
    PetscCall(DeviceAllocate(v));
    *m             = VecOccaCast<T>(v)->d;
    v->offloadmask = PETSC_OFFLOAD_GPU;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // ---------------------------------------------------------------------------------------
  // Kernels
  // ---------------------------------------------------------------------------------------
  static PetscErrorCode Kernel(const char *name, ::occa::kernel *k) noexcept
  {
    PetscFunctionBegin;
    PetscCall(VecOccaGetKernel_Private(name, ScalarName<T>::value, k));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // blocks of a reduction: the device's pieces in the CPU shape of the kernels, else enough blocks of BLOCK threads
  static PetscErrorCode NumBlocks(PetscInt n, PetscInt *nb) noexcept
  {
    PetscInt chunks;

    PetscFunctionBegin;
    PetscCall(VecOccaGetChunks_Private(&chunks));
    *nb = chunks > 0 ? chunks : PetscMin((n + block - 1) / block, (PetscInt)max_blocks);
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // how Reduce() combines the per-block partial results of a reduction kernel
  enum class Combine {
    SUM,
    MAX,
    MIN
  };

  // the per-block partial results of type A of a reduction kernel, combined; the kernel's own arguments follow n and nb
  template <typename A, typename... Args>
  static PetscErrorCode ReduceAs(Vec v, const char *name, Combine combine, A *result, Args &&...args) noexcept
  {
    static_assert(sizeof(A) <= 8, "a partial result has at most 8 bytes");
    auto           *o  = VecOccaCast<T>(v);
    const PetscInt  n  = v->map->n;
    PetscInt        nb = 0;
    A               partial[max_blocks];
    ::occa::memory  typed;
    ::occa::kernel  k;
    ::occa::device *dev;
    A               r = 0;

    PetscFunctionBegin;
    if (n) {
      PetscCall(NumBlocks(n, &nb));
      if (!o->partial.isInitialized()) {
        PetscCall(VecOccaGetDevice_Private(&dev));
        PetscCallCXX(o->partial = dev->malloc<char>(max_blocks * 8));
      }
      PetscCall(Kernel(name, &k));
      PetscCall(PetscLogGpuTimeBegin());
      PetscCallCXX(typed = o->partial.cast(::occa::dtype::get<A>()));
      PetscCallCXX(k(n, nb, std::forward<Args>(args)..., typed));
      PetscCallCXX(typed.copyTo(partial, nb));
      PetscCall(PetscLogGpuTimeEnd());
      PetscCall(PetscLogGpuToCpu(nb * sizeof(A)));
      r = partial[0];
      for (PetscInt b = 1; b < nb; ++b) {
        if (combine == Combine::SUM) r += partial[b];
        else if (combine == Combine::MAX) r = PetscMax(r, partial[b]);
        else r = PetscMin(r, partial[b]);
      }
    }
    *result = r;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // a reduction in the device's accumulator, double or float (dacc in the kernels)
  template <typename... Args>
  static PetscErrorCode Reduce(Vec v, const char *name, Combine combine, PetscReal *result, Args &&...args) noexcept
  {
    PetscBool has_double;

    PetscFunctionBegin;
    PetscCall(VecOccaHasDouble_Private(&has_double));
    if (has_double) {
      double r;

      PetscCall(ReduceAs<double>(v, name, combine, &r, std::forward<Args>(args)...));
      *result = (PetscReal)r;
    } else {
      float r;

      PetscCall(ReduceAs<float>(v, name, combine, &r, std::forward<Args>(args)...));
      *result = (PetscReal)r;
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // ---------------------------------------------------------------------------------------
  // The host path: the VECSEQ/VECMPI operation on the host copy, logged per operation
  // ---------------------------------------------------------------------------------------
  static PetscErrorCode SyncHost(Vec x) noexcept
  {
    PetscFunctionBegin;
    if (IsOcca(x)) PetscCall(CopyToHost(x));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  template <typename A>
  static PetscErrorCode SyncHost(const A &) noexcept
  {
    return PETSC_SUCCESS;
  }
  static PetscErrorCode MarkHost(Vec x) noexcept
  {
    PetscFunctionBegin;
    if (IsOcca(x)) x->offloadmask = PETSC_OFFLOAD_CPU;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  template <typename A>
  static PetscErrorCode MarkHost(const A &) noexcept
  {
    return PETSC_SUCCESS;
  }

  template <typename M, M slot, bool writes>
  struct Host;

  template <typename... Args, PetscErrorCode (*_VecOps::*slot)(Vec, Args...), bool writes>
  struct Host<PetscErrorCode (*_VecOps::*)(Vec, Args...), slot, writes> {
    static std::size_t Index() noexcept
    {
      static const struct _VecOps ops = {};

      return static_cast<std::size_t>(reinterpret_cast<const char *>(&(ops.*slot)) - reinterpret_cast<const char *>(&ops)) / sizeof(PetscErrorCode (*)(void));
    }

    static PetscErrorCode Apply(Vec v, Args... args) noexcept
    {
      const PetscLogEvent event = VEC_OccaHost[Index()];
      auto               *o     = VecOccaCast<T>(v);
      PetscErrorCode      ierr  = PETSC_SUCCESS;

      PetscFunctionBegin;
      PetscCheck(IsScalar, PetscObjectComm((PetscObject)v), PETSC_ERR_SUP, "A vector of type %s is combined only with vectors of its type, whose values are on the device; use VecCopyCast() to reach vectors of other types", ((PetscObject)v)->type_name);
      PetscCheck(o && o->host_ops.*slot, PETSC_COMM_SELF, PETSC_ERR_PLIB, "VECOCCA has no host operation for this slot");
      PetscCall(PetscLogEventBegin(event, v, 0, 0, 0));
      PetscCall(SyncHost(v));
      ((ierr = ierr ? ierr : SyncHost(args)), ...);
      PetscCall(ierr);
      PetscCall((o->host_ops.*slot)(v, args...));
      if (writes) {
        PetscCall(MarkHost(v));
        ((ierr = ierr ? ierr : MarkHost(args)), ...);
        PetscCall(ierr);
      }
      PetscCall(PetscLogEventEnd(event, v, 0, 0, 0));
      PetscFunctionReturn(PETSC_SUCCESS);
    }
  };

#define VECOCCA_HOST(op, writes) Host<decltype(&_VecOps::op), &_VecOps::op, writes>::Apply

  // ---------------------------------------------------------------------------------------
  // MEMORY operations
  // ---------------------------------------------------------------------------------------
  static PetscErrorCode duplicate(Vec v, Vec *y) noexcept
  {
    PetscFunctionBegin;
    PetscCall(VecCreateWithLayout_Private(v->map, y));
    PetscCall(VecSetType(*y, ((PetscObject)v)->type_name));
    PetscCall(PetscObjectListDuplicate(((PetscObject)v)->olist, &((PetscObject)*y)->olist));
    PetscCall(PetscFunctionListDuplicate(((PetscObject)v)->qlist, &((PetscObject)*y)->qlist));
    (*y)->ops[0]             = v->ops[0]; // keeps operations set with VecSetOperation(), and a binding to the CPU
    (*y)->boundtocpu         = v->boundtocpu;
    (*y)->bindingpropagates  = v->bindingpropagates;
    (*y)->stash.donotstash   = v->stash.donotstash;
    (*y)->stash.ignorenegidx = v->stash.ignorenegidx;
    (*y)->stash.bs           = v->stash.bs;
    (*y)->bstash.bs          = v->bstash.bs;

    VecOccaCast<T>(*y)->padding = VecOccaCast<T>(v)->padding;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode duplicatevecs(Vec v, PetscInt m, Vec *V[]) noexcept
  {
    PetscFunctionBegin;
    PetscCall(VecDuplicateVecs_Default(v, m, V));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode destroy(Vec v) noexcept
  {
    auto *o = VecOccaCast<T>(v);

    PetscFunctionBegin;
    if (o) {
      auto host_destroy = o->host_ops.destroy;

      PetscCallCXX(delete o);
      v->spptr = nullptr;
      if (!IsScalar) PetscCall(PetscObjectComposeFunction((PetscObject)v, "VecCopyCast_C", NULL));
      PetscCall(host_destroy(v));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode bindtocpu(Vec, PetscBool) noexcept;

  static PetscErrorCode getarray(Vec v, PetscScalar **a) noexcept
  {
    PetscFunctionBegin;
    PetscCall(CopyToHost(v));
    *a = HostArray(v);
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode restorearray(Vec v, PetscScalar **) noexcept
  {
    PetscFunctionBegin;
    v->offloadmask = PETSC_OFFLOAD_CPU;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode getarrayread(Vec v, const PetscScalar **a) noexcept
  {
    PetscFunctionBegin;
    PetscCall(CopyToHost(v));
    *a = HostArray(v);
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode restorearrayread(Vec, const PetscScalar **) noexcept { return PETSC_SUCCESS; }

  // The current values too: PCApply_HYPRE() zeroes y with VecSet(), then reads it as its initial guess through VecGetArrayWrite()
  static PetscErrorCode getarraywrite(Vec v, PetscScalar **a) noexcept
  {
    PetscFunctionBegin;
    PetscCall(CopyToHost(v));
    *a = HostArray(v);
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode restorearraywrite(Vec v, PetscScalar **) noexcept
  {
    PetscFunctionBegin;
    v->offloadmask = PETSC_OFFLOAD_CPU;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  /*
    The *AndMemType() pair hands out device memory where the host addresses it (VecOccaIsShared_Private()),
    as host memory, and the host copy elsewhere: PETSc has no PetscSF for memory it was not built for
  */
  static PetscErrorCode getarrayandmemtype(Vec v, PetscScalar **a, PetscMemType *mtype) noexcept
  {
    ::occa::memory m;
    PetscBool      shared;

    PetscFunctionBegin;
    PetscCall(VecOccaIsShared_Private(&shared));
    if (shared) {
      PetscCall(DeviceReadWrite(v, &m));
      PetscCallCXX(*a = m.ptr<T>());
    } else PetscCall(getarray(v, a));
    if (mtype) *mtype = PETSC_MEMTYPE_HOST;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode restorearrayandmemtype(Vec v, PetscScalar **) noexcept
  {
    PetscBool shared;

    PetscFunctionBegin;
    PetscCall(VecOccaIsShared_Private(&shared));
    v->offloadmask = shared ? PETSC_OFFLOAD_GPU : PETSC_OFFLOAD_CPU;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode getarrayreadandmemtype(Vec v, const PetscScalar **a, PetscMemType *mtype) noexcept
  {
    ::occa::memory m;
    PetscBool      shared;

    PetscFunctionBegin;
    PetscCall(VecOccaIsShared_Private(&shared));
    if (shared) {
      PetscCall(DeviceRead(v, &m));
      PetscCallCXX(*a = m.ptr<T>());
    } else PetscCall(getarrayread(v, a));
    if (mtype) *mtype = PETSC_MEMTYPE_HOST;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode restorearrayreadandmemtype(Vec, const PetscScalar **) noexcept { return PETSC_SUCCESS; }

  static PetscErrorCode getarraywriteandmemtype(Vec v, PetscScalar **a, PetscMemType *mtype) noexcept
  {
    ::occa::memory m;
    PetscBool      shared;

    PetscFunctionBegin;
    PetscCall(VecOccaIsShared_Private(&shared));
    if (shared) {
      PetscCall(DeviceWrite(v, &m));
      PetscCallCXX(*a = m.ptr<T>());
    } else PetscCall(getarraywrite(v, a));
    if (mtype) *mtype = PETSC_MEMTYPE_HOST;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode restorearraywriteandmemtype(Vec v, PetscScalar **, PetscMemType *) noexcept
  {
    PetscBool shared;

    PetscFunctionBegin;
    PetscCall(VecOccaIsShared_Private(&shared));
    v->offloadmask = shared ? PETSC_OFFLOAD_GPU : PETSC_OFFLOAD_CPU;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // The placed array holds the values from now on; the original array keeps the current values
  static PetscErrorCode placearray(Vec v, const PetscScalar *a) noexcept
  {
    PetscFunctionBegin;
    PetscCall(CopyToHost(v));
    PetscCall(VecOccaCast<T>(v)->host_ops.placearray(v, a));
    v->offloadmask = PETSC_OFFLOAD_CPU;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode replacearray(Vec v, const PetscScalar *a) noexcept
  {
    PetscFunctionBegin;
    PetscCall(VecOccaCast<T>(v)->host_ops.replacearray(v, a));
    v->offloadmask = PETSC_OFFLOAD_CPU;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // The placed array receives the current values before the original array comes back
  static PetscErrorCode resetarray(Vec v) noexcept
  {
    PetscFunctionBegin;
    PetscCall(CopyToHost(v));
    PetscCall(VecOccaCast<T>(v)->host_ops.resetarray(v));
    v->offloadmask = PETSC_OFFLOAD_CPU;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // A contiguous subvector is a VECOCCA on X's host array, so X is brought to the host first and,
  // if the subvector changed, X's host copy becomes the valid one when it is restored
  static PetscErrorCode getsubvector(Vec X, IS is, Vec *Z) noexcept
  {
    PetscBool contig;
    PetscInt  n, N, start, bs, lock;

    PetscFunctionBegin;
    PetscCall(ISGetLocalSize(is, &n));
    PetscCall(ISGetSize(is, &N));
    PetscCall(VecGetSubVectorContiguityAndBS_Private(X, is, &contig, &start, &bs));
    if (!contig) PetscCall(VecGetSubVectorThroughVecScatter_Private(X, is, bs, Z));
    else {
      PetscObjectState state;

      PetscCall(CopyToHost(X));
      PetscCall(VecCreate(PetscObjectComm((PetscObject)X), Z));
      PetscCall(VecSetType(*Z, ((PetscObject)X)->type_name));
      PetscCall(VecSetSizes(*Z, n, N));
      PetscCall(VecSetBlockSize(*Z, bs));
      PetscCall(VecPlaceArray(*Z, PetscSafePointerPlusOffset(HostArray(X), start)));
      (*Z)->ops->placearray   = nullptr;
      (*Z)->ops->replacearray = nullptr;
      PetscCall(VecLockGet(X, &lock));
      if (lock) PetscCall(VecLockReadPush(*Z));
      if (VecOccaSubVectorStateId < 0) PetscCall(PetscObjectComposedDataRegister(&VecOccaSubVectorStateId));
      PetscCall(PetscObjectStateGet((PetscObject)*Z, &state));
      PetscCall(PetscObjectComposedDataSetInt((PetscObject)*Z, VecOccaSubVectorStateId, (PetscInt)state));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode restoresubvector(Vec X, IS, Vec *Y) noexcept
  {
    VecScatter       scatter;
    PetscObjectState state;
    PetscInt         saved = -1;
    PetscBool        found = PETSC_FALSE;

    PetscFunctionBegin;
    PetscCall(PetscObjectQuery((PetscObject)*Y, "VecGetSubVector_Scatter", (PetscObject *)&scatter));
    if (scatter) {
      PetscCall(VecScatterBegin(scatter, *Y, X, INSERT_VALUES, SCATTER_REVERSE));
      PetscCall(VecScatterEnd(scatter, *Y, X, INSERT_VALUES, SCATTER_REVERSE));
    } else {
      PetscCall(PetscObjectStateGet((PetscObject)*Y, &state));
      if (VecOccaSubVectorStateId >= 0) PetscCall(PetscObjectComposedDataGetInt((PetscObject)*Y, VecOccaSubVectorStateId, saved, found));
      if (!found || (PetscObjectState)saved != state) {
        PetscCall(VecResetArray(*Y)); // brings Y's values into X's host array
        X->offloadmask = PETSC_OFFLOAD_CPU;
        PetscCall(PetscObjectStateIncrease((PetscObject)X));
      }
    }
    PetscCall(VecDestroy(Y));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // ---------------------------------------------------------------------------------------
  // DEVICE operations
  // ---------------------------------------------------------------------------------------
  static PetscErrorCode set(Vec x, PetscScalar alpha) noexcept
  {
    ::occa::memory xd;
    ::occa::kernel k;

    PetscFunctionBegin;
    if (!AllOnDevice(x)) PetscCall(VECOCCA_HOST(set, true)(x, alpha));
    else {
      PetscCall(DeviceWrite(x, &xd));
      PetscCall(Kernel("vecocca_set", &k));
      PetscCall(PetscLogGpuTimeBegin());
      if (x->map->n) PetscCallCXX(k(x->map->n, (T)alpha, xd));
      PetscCall(PetscLogGpuTimeEnd());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode scale(Vec x, PetscScalar alpha) noexcept
  {
    ::occa::memory xd;
    ::occa::kernel k;

    PetscFunctionBegin;
    if (!AllOnDevice(x)) PetscCall(VECOCCA_HOST(scale, true)(x, alpha));
    else if (alpha == (PetscScalar)0.0) PetscCall(set(x, alpha));
    else if (alpha != (PetscScalar)1.0) {
      PetscCall(DeviceReadWrite(x, &xd));
      PetscCall(Kernel("vecocca_scale", &k));
      PetscCall(PetscLogGpuTimeBegin());
      if (x->map->n) PetscCallCXX(k(x->map->n, (T)alpha, xd));
      PetscCall(PetscLogGpuTimeEnd());
      PetscCall(VecOccaLogFlops(x->map->n));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode copy(Vec x, Vec y) noexcept
  {
    ::occa::memory xd, yd;
    ::occa::kernel k;

    PetscFunctionBegin;
    if (!AllOnDevice(x, y)) PetscCall(VECOCCA_HOST(copy, true)(x, y));
    else if (x != y) {
      if (x->offloadmask == PETSC_OFFLOAD_CPU) {
        // the values are on the host: copy them there, and leave the device of y stale
        PetscCall(PetscArraycpy(HostArray(y), HostArray(x), x->map->n));
        y->offloadmask = PETSC_OFFLOAD_CPU;
      } else {
        // a kernel, not a memory copy, so that OpenMP threads share the work
        PetscCall(DeviceRead(x, &xd));
        PetscCall(DeviceWrite(y, &yd));
        PetscCall(Kernel("vecocca_copy", &k));
        PetscCall(PetscLogGpuTimeBegin());
        if (x->map->n) PetscCallCXX(k(x->map->n, xd, yd));
        PetscCall(PetscLogGpuTimeEnd());
      }
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode swap(Vec x, Vec y) noexcept
  {
    ::occa::memory xd, yd;
    ::occa::kernel k;

    PetscFunctionBegin;
    if (!AllOnDevice(x, y)) PetscCall(VECOCCA_HOST(swap, true)(x, y));
    else if (x != y) {
      PetscCall(DeviceReadWrite(x, &xd));
      PetscCall(DeviceReadWrite(y, &yd));
      PetscCall(Kernel("vecocca_swap", &k));
      PetscCall(PetscLogGpuTimeBegin());
      if (x->map->n) PetscCallCXX(k(x->map->n, xd, yd));
      PetscCall(PetscLogGpuTimeEnd());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // y = alpha x + y
  static PetscErrorCode axpy(Vec y, PetscScalar alpha, Vec x) noexcept
  {
    ::occa::memory xd, yd;
    ::occa::kernel k;

    PetscFunctionBegin;
    if (!AllOnDevice(y, x)) PetscCall(VECOCCA_HOST(axpy, true)(y, alpha, x));
    else {
      PetscCall(DeviceRead(x, &xd));
      PetscCall(DeviceReadWrite(y, &yd));
      PetscCall(Kernel("vecocca_axpy", &k));
      PetscCall(PetscLogGpuTimeBegin());
      if (y->map->n) PetscCallCXX(k(y->map->n, (T)alpha, xd, yd));
      PetscCall(PetscLogGpuTimeEnd());
      PetscCall(VecOccaLogFlops(2.0 * y->map->n));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // y = x + beta y
  static PetscErrorCode aypx(Vec y, PetscScalar beta, Vec x) noexcept
  {
    ::occa::memory xd, yd;
    ::occa::kernel k;

    PetscFunctionBegin;
    if (!AllOnDevice(y, x)) PetscCall(VECOCCA_HOST(aypx, true)(y, beta, x));
    else if (beta == (PetscScalar)0.0) PetscCall(copy(x, y));
    else {
      PetscCall(DeviceRead(x, &xd));
      PetscCall(DeviceReadWrite(y, &yd));
      PetscCall(Kernel("vecocca_aypx", &k));
      PetscCall(PetscLogGpuTimeBegin());
      if (y->map->n) PetscCallCXX(k(y->map->n, (T)beta, xd, yd));
      PetscCall(PetscLogGpuTimeEnd());
      PetscCall(VecOccaLogFlops(2.0 * y->map->n));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // y = alpha x + beta y
  static PetscErrorCode axpby(Vec y, PetscScalar alpha, PetscScalar beta, Vec x) noexcept
  {
    ::occa::memory xd, yd;
    ::occa::kernel k;

    PetscFunctionBegin;
    if (!AllOnDevice(y, x)) PetscCall(VECOCCA_HOST(axpby, true)(y, alpha, beta, x));
    else if (alpha == (PetscScalar)0.0) PetscCall(scale(y, beta));
    else if (beta == (PetscScalar)1.0) PetscCall(axpy(y, alpha, x));
    else {
      PetscCall(DeviceRead(x, &xd));
      if (beta == (PetscScalar)0.0) PetscCall(DeviceWrite(y, &yd));
      else PetscCall(DeviceReadWrite(y, &yd));
      PetscCall(Kernel("vecocca_axpby", &k));
      PetscCall(PetscLogGpuTimeBegin());
      if (y->map->n) PetscCallCXX(k(y->map->n, (T)alpha, (T)beta, xd, yd));
      PetscCall(PetscLogGpuTimeEnd());
      PetscCall(VecOccaLogFlops(3.0 * y->map->n));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // z = alpha x + beta y + gamma z
  static PetscErrorCode axpbypcz(Vec z, PetscScalar alpha, PetscScalar beta, PetscScalar gamma, Vec x, Vec y) noexcept
  {
    ::occa::memory xd, yd, zd;
    ::occa::kernel k;

    PetscFunctionBegin;
    if (!AllOnDevice(z, x, y)) PetscCall(VECOCCA_HOST(axpbypcz, true)(z, alpha, beta, gamma, x, y));
    else {
      PetscCall(DeviceRead(x, &xd));
      PetscCall(DeviceRead(y, &yd));
      if (gamma == (PetscScalar)0.0) PetscCall(DeviceWrite(z, &zd));
      else PetscCall(DeviceReadWrite(z, &zd));
      PetscCall(Kernel("vecocca_axpbypcz", &k));
      PetscCall(PetscLogGpuTimeBegin());
      if (z->map->n) PetscCallCXX(k(z->map->n, (T)alpha, (T)beta, (T)gamma, xd, yd, zd));
      PetscCall(PetscLogGpuTimeEnd());
      PetscCall(VecOccaLogFlops(5.0 * z->map->n));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // w = alpha x + y
  static PetscErrorCode waxpy(Vec w, PetscScalar alpha, Vec x, Vec y) noexcept
  {
    ::occa::memory xd, yd, wd;
    ::occa::kernel k;

    PetscFunctionBegin;
    if (!AllOnDevice(w, x, y)) PetscCall(VECOCCA_HOST(waxpy, true)(w, alpha, x, y));
    else {
      PetscCall(DeviceRead(x, &xd));
      PetscCall(DeviceRead(y, &yd));
      if (w == x || w == y) PetscCall(DeviceReadWrite(w, &wd));
      else PetscCall(DeviceWrite(w, &wd));
      PetscCall(Kernel("vecocca_waxpy", &k));
      PetscCall(PetscLogGpuTimeBegin());
      if (w->map->n) PetscCallCXX(k(w->map->n, (T)alpha, xd, yd, wd));
      PetscCall(PetscLogGpuTimeEnd());
      PetscCall(VecOccaLogFlops(2.0 * w->map->n));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // y = y + sum_j alpha[j] x[j]
  static PetscErrorCode maxpy(Vec y, PetscInt nv, const PetscScalar *alpha, Vec *x) noexcept
  {
    PetscBool on_device = (PetscBool)AllOnDevice(y);

    PetscFunctionBegin;
    for (PetscInt j = 0; j < nv && on_device; ++j) on_device = (PetscBool)AllOnDevice(x[j]);
    if (!on_device) PetscCall(VECOCCA_HOST(maxpy, true)(y, nv, alpha, x));
    else
      for (PetscInt j = 0; j < nv; ++j) PetscCall(axpy(y, alpha[j], x[j]));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  template <bool divide>
  static PetscErrorCode Pointwise(Vec w, Vec x, Vec y) noexcept
  {
    ::occa::memory xd, yd, wd;
    ::occa::kernel k;

    PetscFunctionBegin;
    PetscCall(DeviceRead(x, &xd));
    PetscCall(DeviceRead(y, &yd));
    if (w == x || w == y) PetscCall(DeviceReadWrite(w, &wd));
    else PetscCall(DeviceWrite(w, &wd));
    PetscCall(Kernel(divide ? "vecocca_pointwisedivide" : "vecocca_pointwisemult", &k));
    PetscCall(PetscLogGpuTimeBegin());
    if (w->map->n) PetscCallCXX(k(w->map->n, xd, yd, wd));
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(VecOccaLogFlops(w->map->n));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode pointwisemult(Vec w, Vec x, Vec y) noexcept
  {
    PetscFunctionBegin;
    if (!AllOnDevice(w, x, y)) PetscCall(VECOCCA_HOST(pointwisemult, true)(w, x, y));
    else PetscCall(Pointwise<false>(w, x, y));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode pointwisedivide(Vec w, Vec x, Vec y) noexcept
  {
    PetscFunctionBegin;
    if (!AllOnDevice(w, x, y)) PetscCall(VECOCCA_HOST(pointwisedivide, true)(w, x, y));
    else PetscCall(Pointwise<true>(w, x, y));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // Local reductions; with real scalars dot and tdot agree
  static PetscErrorCode DotLocal(Vec x, Vec y, PetscScalar *z) noexcept
  {
    ::occa::memory xd, yd;
    PetscReal      r;

    PetscFunctionBegin;
    PetscCall(DeviceRead(x, &xd));
    PetscCall(DeviceRead(y, &yd));
    PetscCall(Reduce(x, "vecocca_dot", Combine::SUM, &r, xd, yd));
    *z = r;
    PetscCall(VecOccaLogFlops(PetscMax(2.0 * x->map->n - 1, 0.0)));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode NormLocal(Vec x, NormType type, PetscReal *z) noexcept
  {
    ::occa::memory xd;

    PetscFunctionBegin;
    PetscCall(DeviceRead(x, &xd));
    if (type == NORM_2 || type == NORM_FROBENIUS) {
      PetscCall(Reduce(x, "vecocca_norm2", Combine::SUM, z, xd));
      *z = PetscSqrtReal(*z);
      PetscCall(VecOccaLogFlops(PetscMax(2.0 * x->map->n - 1, 0.0)));
    } else if (type == NORM_1) {
      PetscCall(Reduce(x, "vecocca_norm1", Combine::SUM, z, xd));
      PetscCall(VecOccaLogFlops(PetscMax(x->map->n - 1.0, 0.0)));
    } else if (type == NORM_INFINITY) {
      PetscCall(Reduce(x, "vecocca_norminf", Combine::MAX, z, xd));
    } else if (type == NORM_1_AND_2) {
      PetscCall(NormLocal(x, NORM_1, z));
      PetscCall(NormLocal(x, NORM_2, z + 1));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode dot(Vec x, Vec y, PetscScalar *z) noexcept
  {
    PetscFunctionBegin;
    if (!AllOnDevice(x, y)) PetscCall(VECOCCA_HOST(dot, false)(x, y, z));
    else PetscCall(DotLocal(x, y, z));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode tdot(Vec x, Vec y, PetscScalar *z) noexcept
  {
    PetscFunctionBegin;
    if (!AllOnDevice(x, y)) PetscCall(VECOCCA_HOST(tdot, false)(x, y, z));
    else PetscCall(DotLocal(x, y, z));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode mdot(Vec x, PetscInt nv, const Vec y[], PetscScalar *z) noexcept
  {
    PetscBool on_device = (PetscBool)AllOnDevice(x);

    PetscFunctionBegin;
    for (PetscInt j = 0; j < nv && on_device; ++j) on_device = (PetscBool)AllOnDevice(y[j]);
    if (!on_device) PetscCall(VECOCCA_HOST(mdot, false)(x, nv, y, z));
    else
      for (PetscInt j = 0; j < nv; ++j) PetscCall(DotLocal(x, y[j], z + j));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode mtdot(Vec x, PetscInt nv, const Vec y[], PetscScalar *z) noexcept
  {
    PetscBool on_device = (PetscBool)AllOnDevice(x);

    PetscFunctionBegin;
    for (PetscInt j = 0; j < nv && on_device; ++j) on_device = (PetscBool)AllOnDevice(y[j]);
    if (!on_device) PetscCall(VECOCCA_HOST(mtdot, false)(x, nv, y, z));
    else
      for (PetscInt j = 0; j < nv; ++j) PetscCall(DotLocal(x, y[j], z + j));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode norm(Vec x, NormType type, PetscReal *z) noexcept
  {
    PetscFunctionBegin;
    if (!AllOnDevice(x)) PetscCall(VECOCCA_HOST(norm, false)(x, type, z));
    else PetscCall(NormLocal(x, type, z));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode dot_local(Vec x, Vec y, PetscScalar *z) noexcept
  {
    PetscFunctionBegin;
    if (!AllOnDevice(x, y)) PetscCall(VECOCCA_HOST(dot_local, false)(x, y, z));
    else PetscCall(DotLocal(x, y, z));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode tdot_local(Vec x, Vec y, PetscScalar *z) noexcept
  {
    PetscFunctionBegin;
    if (!AllOnDevice(x, y)) PetscCall(VECOCCA_HOST(tdot_local, false)(x, y, z));
    else PetscCall(DotLocal(x, y, z));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode mdot_local(Vec x, PetscInt nv, const Vec y[], PetscScalar *z) noexcept
  {
    PetscBool on_device = (PetscBool)AllOnDevice(x);

    PetscFunctionBegin;
    for (PetscInt j = 0; j < nv && on_device; ++j) on_device = (PetscBool)AllOnDevice(y[j]);
    if (!on_device) PetscCall(VECOCCA_HOST(mdot_local, false)(x, nv, y, z));
    else
      for (PetscInt j = 0; j < nv; ++j) PetscCall(DotLocal(x, y[j], z + j));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode mtdot_local(Vec x, PetscInt nv, const Vec y[], PetscScalar *z) noexcept
  {
    PetscBool on_device = (PetscBool)AllOnDevice(x);

    PetscFunctionBegin;
    for (PetscInt j = 0; j < nv && on_device; ++j) on_device = (PetscBool)AllOnDevice(y[j]);
    if (!on_device) PetscCall(VECOCCA_HOST(mtdot_local, false)(x, nv, y, z));
    else
      for (PetscInt j = 0; j < nv; ++j) PetscCall(DotLocal(x, y[j], z + j));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode norm_local(Vec x, NormType type, PetscReal *z) noexcept
  {
    PetscFunctionBegin;
    if (!AllOnDevice(x)) PetscCall(VECOCCA_HOST(norm_local, false)(x, type, z));
    else PetscCall(NormLocal(x, type, z));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode SumLocal(Vec x, PetscScalar *z) noexcept
  {
    ::occa::memory xd;
    PetscReal      r;

    PetscFunctionBegin;
    PetscCall(DeviceRead(x, &xd));
    PetscCall(Reduce(x, "vecocca_sum", Combine::SUM, &r, xd));
    *z = r;
    PetscCall(VecOccaLogFlops(PetscMax(x->map->n - 1.0, 0.0)));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode sum(Vec x, PetscScalar *z) noexcept
  {
    PetscFunctionBegin;
    if (!AllOnDevice(x)) {
      const PetscScalar *a;

      PetscCall(VecGetArrayRead(x, &a));
      *z = 0.0;
      for (PetscInt i = 0; i < x->map->n; ++i) *z += a[i];
      PetscCall(VecRestoreArrayRead(x, &a));
    } else PetscCall(SumLocal(x, z));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // x = x + alpha, or x = 1 / x where x is not zero
  template <bool invert>
  static PetscErrorCode Elementwise(Vec x, PetscScalar alpha) noexcept
  {
    ::occa::memory xd;
    ::occa::kernel k;

    PetscFunctionBegin;
    PetscCall(DeviceReadWrite(x, &xd));
    PetscCall(Kernel(invert ? "vecocca_reciprocal" : "vecocca_shift", &k));
    PetscCall(PetscLogGpuTimeBegin());
    if (x->map->n) {
      if (invert) PetscCallCXX(k(x->map->n, xd));
      else PetscCallCXX(k(x->map->n, (T)alpha, xd));
    }
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(VecOccaLogFlops(x->map->n));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode shift(Vec x, PetscScalar alpha) noexcept
  {
    PetscFunctionBegin;
    if (!AllOnDevice(x)) {
      PetscScalar *a;

      PetscCall(VecGetArray(x, &a));
      for (PetscInt i = 0; i < x->map->n; ++i) a[i] += alpha;
      PetscCall(VecRestoreArray(x, &a));
    } else if (alpha != (PetscScalar)0.0) PetscCall(Elementwise<false>(x, alpha));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode reciprocal(Vec x) noexcept
  {
    PetscFunctionBegin;
    if (!AllOnDevice(x)) PetscCall(VECOCCA_HOST(reciprocal, true)(x));
    else PetscCall(Elementwise<true>(x, 0.0));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode abs(Vec x) noexcept
  {
    ::occa::memory xd;
    ::occa::kernel k;

    PetscFunctionBegin;
    if (!AllOnDevice(x)) {
      PetscScalar *a;

      PetscCall(VecGetArray(x, &a));
      for (PetscInt i = 0; i < x->map->n; ++i) a[i] = PetscAbsScalar(a[i]);
      PetscCall(VecRestoreArray(x, &a));
    } else {
      PetscCall(DeviceReadWrite(x, &xd));
      PetscCall(Kernel("vecocca_abs", &k));
      PetscCall(PetscLogGpuTimeBegin());
      if (x->map->n) PetscCallCXX(k(x->map->n, xd));
      PetscCall(PetscLogGpuTimeEnd());
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // The local largest (or smallest) value and the first index that has it, -1 and the smallest (largest) real when empty, as VecMax_Seq()
  template <bool is_max>
  static PetscErrorCode MinMaxLocal(Vec x, PetscInt *idx, PetscReal *z) noexcept
  {
    const char    *name    = is_max ? "vecocca_max" : "vecocca_min";
    const Combine  combine = is_max ? Combine::MAX : Combine::MIN;
    ::occa::memory xd;
    PetscBool      has_double;

    PetscFunctionBegin;
    *z = is_max ? PETSC_MIN_REAL : PETSC_MAX_REAL;
    if (idx) *idx = -1;
    if (x->map->n) {
      PetscCall(DeviceRead(x, &xd));
      PetscCall(VecOccaHasDouble_Private(&has_double));
      if (has_double) {
        double r;

        PetscCall(ReduceAs<double>(x, name, combine, &r, is_max ? -DBL_MAX : DBL_MAX, xd));
        *z = (PetscReal)r;
      } else {
        float r;

        PetscCall(ReduceAs<float>(x, name, combine, &r, is_max ? -FLT_MAX : FLT_MAX, xd));
        *z = (PetscReal)r;
      }
      if (idx) PetscCall(ReduceAs<PetscInt>(x, "vecocca_indexof", Combine::MIN, idx, (T)*z, xd));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode max(Vec x, PetscInt *idx, PetscReal *z) noexcept
  {
    PetscFunctionBegin;
    if (!AllOnDevice(x)) PetscCall(VECOCCA_HOST(max, false)(x, idx, z));
    else PetscCall(MinMaxLocal<true>(x, idx, z));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode min(Vec x, PetscInt *idx, PetscReal *z) noexcept
  {
    PetscFunctionBegin;
    if (!AllOnDevice(x)) PetscCall(VECOCCA_HOST(min, false)(x, idx, z));
    else PetscCall(MinMaxLocal<false>(x, idx, z));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // ---------------------------------------------------------------------------------------
  // VECOCCASINGLE's own operations: those that a VECOCCA takes from its host copy
  // ---------------------------------------------------------------------------------------

  // Random values made on the host and copied to the device
  static PetscErrorCode setrandom(Vec x, PetscRandom r) noexcept
  {
    std::vector<T> values;
    ::occa::memory xd;

    PetscFunctionBegin;
    PetscCallCXX(values.resize(x->map->n));
    for (auto &value : values) {
      PetscScalar v;

      PetscCall(PetscRandomGetValue(r, &v));
      value = (T)PetscRealPart(v);
    }
    PetscCall(DeviceWrite(x, &xd));
    PetscCall(PetscLogEventBegin(VEC_OccaCopyToDevice, x, 0, 0, 0));
    if (x->map->n) PetscCallCXX(xd.copyFrom(values.data(), x->map->n));
    PetscCall(PetscLogCpuToGpu(x->map->n * sizeof(T)));
    PetscCall(PetscLogEventEnd(VEC_OccaCopyToDevice, x, 0, 0, 0));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode view(Vec x, PetscViewer viewer) noexcept
  {
    PetscBool ascii;
    PetscReal norm;

    PetscFunctionBegin;
    PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &ascii));
    PetscCheck(ascii, PetscObjectComm((PetscObject)x), PETSC_ERR_SUP, "A vector of type %s is viewed with an ASCII viewer only", ((PetscObject)x)->type_name);
    PetscCall(VecNorm(x, NORM_2, &norm));
    PetscCall(PetscObjectPrintClassNamePrefixType((PetscObject)x, viewer));
    PetscCall(PetscViewerASCIIPrintf(viewer, "%" PetscInt_FMT " values in %s precision on the device, 2-norm %g\n", x->map->N, PetscPrecisionTypes[x->precision], (double)norm));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // ---------------------------------------------------------------------------------------
  // Filling the operations table from VECOCCA_OPS()
  // ---------------------------------------------------------------------------------------
  template <class I>
  static PetscErrorCode SetOps(Vec v, PetscBool usehost) noexcept
  {
    const struct _VecOps &h = VecOccaCast<T>(v)->host_ops;

    PetscFunctionBegin;
    if constexpr (!IsScalar) {
      // the device operations only, and the host ones that touch no values
      PetscCall(PetscMemzero(v->ops, sizeof(struct _VecOps)));
#define VECOCCA_SET_SINGLE_DEVICE(op)     v->ops->op = I::op;
#define VECOCCA_SET_SINGLE_MEMORY(op)     ;
#define VECOCCA_SET_SINGLE_HOST_READ(op)  ;
#define VECOCCA_SET_SINGLE_HOST_WRITE(op) ;
#define VECOCCA_SET_SINGLE_BASE(op)       ;
#define VECOCCA_SET_SINGLE(op, kind)      VECOCCA_SET_SINGLE_##kind(op)
      VECOCCA_OPS(VECOCCA_SET_SINGLE)
#undef VECOCCA_SET_SINGLE
#undef VECOCCA_SET_SINGLE_BASE
#undef VECOCCA_SET_SINGLE_HOST_WRITE
#undef VECOCCA_SET_SINGLE_HOST_READ
#undef VECOCCA_SET_SINGLE_MEMORY
#undef VECOCCA_SET_SINGLE_DEVICE
      v->ops->duplicate               = I::duplicate;
      v->ops->duplicatevecs           = I::duplicatevecs;
      v->ops->destroyvecs             = h.destroyvecs;
      v->ops->destroy                 = I::destroy;
      v->ops->bindtocpu               = I::bindtocpu;
      v->ops->getsize                 = h.getsize;
      v->ops->getlocalsize            = h.getlocalsize;
      v->ops->setoption               = h.setoption;
      v->ops->setfromoptions          = h.setfromoptions;
      v->ops->setlocaltoglobalmapping = h.setlocaltoglobalmapping;
      v->ops->getlocaltoglobalmapping = h.getlocaltoglobalmapping;
      v->ops->setrandom               = I::setrandom;
      v->ops->view                    = I::view;
    } else {
#define VECOCCA_SET_DEVICE(op)     v->ops->op = usehost ? h.op : I::op;
#define VECOCCA_SET_MEMORY(op)     v->ops->op = usehost ? h.op : I::op;
#define VECOCCA_SET_HOST_READ(op)  v->ops->op = (usehost || !h.op) ? h.op : I::template Host<decltype(&_VecOps::op), &_VecOps::op, false>::Apply;
#define VECOCCA_SET_HOST_WRITE(op) v->ops->op = (usehost || !h.op) ? h.op : I::template Host<decltype(&_VecOps::op), &_VecOps::op, true>::Apply;
#define VECOCCA_SET_BASE(op)       v->ops->op = h.op;
#define VECOCCA_SET(op, kind)      VECOCCA_SET_##kind(op)
      VECOCCA_OPS(VECOCCA_SET)
#undef VECOCCA_SET
#undef VECOCCA_SET_BASE
#undef VECOCCA_SET_HOST_WRITE
#undef VECOCCA_SET_HOST_READ
#undef VECOCCA_SET_MEMORY
#undef VECOCCA_SET_DEVICE
      // these stay VECOCCA's own on the host too: the type, its device memory and the binding
      v->ops->duplicate = I::duplicate;
      v->ops->destroy   = I::destroy;
      v->ops->bindtocpu = I::bindtocpu;
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // Turn the VECSEQ or VECMPI v into a VECOCCA of the given type
  template <class I>
  static PetscErrorCode Convert(Vec v, VecType type) noexcept
  {
    Vec_Occa<T> *o;

    PetscFunctionBegin;
    PetscCheck(!PetscDefined(USE_COMPLEX), PetscObjectComm((PetscObject)v), PETSC_ERR_SUP, "VECOCCA supports real scalars only");
    PetscCall(VecOccaInitializePackage_Private());
    PetscCall(PetscObjectChangeTypeName((PetscObject)v, type));
    PetscCheck(!v->spptr, PETSC_COMM_SELF, PETSC_ERR_PLIB, "v->spptr is not NULL");
    PetscCallCXX(o = new Vec_Occa<T>());
    o->host_ops = *v->ops;
    // DuplicateVecs_*_GEMV and MDot_*_GEMV share one host allocation between vectors
    o->host_ops.duplicatevecs = VecDuplicateVecs_Default;
    o->setops                 = SetOps<I>;
    v->spptr                  = o;
    v->offloadmask            = IsScalar ? PETSC_OFFLOAD_CPU : PETSC_OFFLOAD_UNALLOCATED;
    v->boundtocpu             = PETSC_FALSE;
    PetscCall(SetOps<I>(v, PETSC_FALSE));
    PetscCall(Alias(v));
    if constexpr (!IsScalar) {
      // no array of PetscScalar: VecGetArray() and its kin generate an error
      v->petscnative = PETSC_FALSE;
      v->precision   = PETSC_PRECISION_SINGLE;
      PetscCall(PetscObjectComposeFunction((PetscObject)v, "VecCopyCast_C", VecOccaCopyCast_Private));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }
};

template <typename T>
inline PetscErrorCode Impl<T>::bindtocpu(Vec v, PetscBool usehost) noexcept
{
  PetscFunctionBegin;
  PetscCheck(IsScalar || !usehost, PetscObjectComm((PetscObject)v), PETSC_ERR_SUP, "A vector of type %s has no host copy to bind to the CPU", ((PetscObject)v)->type_name);
  if (!IsScalar) PetscFunctionReturn(PETSC_SUCCESS);
  // the host operations write the host array directly, so the device copy goes stale while bound
  if (usehost) {
    PetscCall(CopyToHost(v));
    v->offloadmask = PETSC_OFFLOAD_CPU;
  }
  v->boundtocpu = usehost;
  PetscCall(VecOccaCast<T>(v)->setops(v, usehost));
  PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace occa
} // namespace vec
} // namespace Petsc
