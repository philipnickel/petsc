/*
  VECMPIOCCA: the parallel VECOCCA. The host side is a VECMPI; the local operations are those of
  VECSEQOCCA, and the reductions add an MPI_Allreduce() through the *_MPI_Default() helpers.
*/
#include <petsc/private/vecoccaimpl.hpp>

using namespace Petsc::vec::occa;

namespace
{

template <typename T>
struct ImplMPI : Impl<T> {
  using base = Impl<T>;

  static PetscErrorCode dot(Vec x, Vec y, PetscScalar *z) noexcept
  {
    PetscFunctionBegin;
    if (!base::AllOnDevice(x, y)) PetscCall(base::template Host<decltype(&_VecOps::dot), &_VecOps::dot, false>::Apply(x, y, z));
    else PetscCall(VecXDot_MPI_Default(x, y, z, base::DotLocal));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode tdot(Vec x, Vec y, PetscScalar *z) noexcept
  {
    PetscFunctionBegin;
    if (!base::AllOnDevice(x, y)) PetscCall(base::template Host<decltype(&_VecOps::tdot), &_VecOps::tdot, false>::Apply(x, y, z));
    else PetscCall(VecXDot_MPI_Default(x, y, z, base::DotLocal));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode mdot(Vec x, PetscInt nv, const Vec y[], PetscScalar *z) noexcept
  {
    PetscFunctionBegin;
    PetscCall(VecMXDot_MPI_Default(x, nv, y, z, base::mdot_local));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode mtdot(Vec x, PetscInt nv, const Vec y[], PetscScalar *z) noexcept
  {
    PetscFunctionBegin;
    PetscCall(VecMXDot_MPI_Default(x, nv, y, z, base::mtdot_local));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode norm(Vec x, NormType type, PetscReal *z) noexcept
  {
    PetscFunctionBegin;
    if (!base::AllOnDevice(x)) PetscCall(base::template Host<decltype(&_VecOps::norm), &_VecOps::norm, false>::Apply(x, type, z));
    else PetscCall(VecNorm_MPI_Default(x, type, z, base::NormLocal));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode max(Vec x, PetscInt *idx, PetscReal *z) noexcept
  {
    const MPI_Op ops[] = {MPIU_MAXLOC, MPIU_MAX};

    PetscFunctionBegin;
    if (!base::AllOnDevice(x)) PetscCall(base::template Host<decltype(&_VecOps::max), &_VecOps::max, false>::Apply(x, idx, z));
    else PetscCall(VecMinMax_MPI_Default(x, idx, z, base::template MinMaxLocal<true>, ops));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode min(Vec x, PetscInt *idx, PetscReal *z) noexcept
  {
    const MPI_Op ops[] = {MPIU_MINLOC, MPIU_MIN};

    PetscFunctionBegin;
    if (!base::AllOnDevice(x)) PetscCall(base::template Host<decltype(&_VecOps::min), &_VecOps::min, false>::Apply(x, idx, z));
    else PetscCall(VecMinMax_MPI_Default(x, idx, z, base::template MinMaxLocal<false>, ops));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
};

} // namespace

/*MC
   VECMPIOCCA - VECMPIOCCA = "mpiocca" - The basic parallel vector, with its values in OCCA memory

   Options Database Keys:
+  -vec_type mpiocca      - sets the vector type to `VECMPIOCCA` during a call to `VecSetFromOptions()`
-  -device_occa_mode mode - the OCCA mode of the `PETSC_DEVICE_OCCA` device, for example Serial or OpenMP

   Level: beginner

   Note:
   The host copy is a `VECMPI` without ghost points. See `VECSEQOCCA` for which operations run on the device.

.seealso: [](ch_vectors), `VecCreate()`, `VecSetType()`, `VecSetFromOptions()`, `VECOCCA`, `VECSEQOCCA`, `VECMPI`
M*/
PETSC_EXTERN PetscErrorCode VecCreate_MPIOcca(Vec v)
{
  PetscFunctionBegin;
  PetscCall(VecCreate_MPI(v));
  PetscCall(Impl<PetscScalar>::Convert<ImplMPI<PetscScalar>>(v, VECMPIOCCA));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
   VECMPIOCCASINGLE - VECMPIOCCASINGLE = "mpioccasingle" - A parallel vector whose values are stored in single precision in OCCA memory

   Options Database Key:
.  -vec_type mpioccasingle - sets the vector type to `VECMPIOCCASINGLE` during a call to `VecSetFromOptions()`

   Level: intermediate

   Note:
   See `VECSEQOCCASINGLE`. It has no ghost points and no host copy.

.seealso: [](ch_vectors), `VECOCCASINGLE`, `VECSEQOCCASINGLE`, `VECMPIOCCA`, `VecCopyCast()`
M*/
PETSC_EXTERN PetscErrorCode VecCreate_MPIOccaSingle(Vec v)
{
  PetscFunctionBegin;
  PetscCall(VecCreate_MPI_Private(v, PETSC_FALSE, 0, NULL));
  PetscCall(Impl<float>::Convert<ImplMPI<float>>(v, VECMPIOCCASINGLE));
  PetscFunctionReturn(PETSC_SUCCESS);
}
