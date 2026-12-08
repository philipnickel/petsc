#pragma once

#include "../impldevicebase.hpp" /* I "petscdevice.h" */

#include <occa.hpp>

#include <array>
#include <string>

namespace Petsc
{

namespace device
{

namespace occadev
{

class Device : public ::Petsc::device::impl::DeviceBase<Device> {
public:
  PETSC_DEVICE_IMPL_BASE_CLASS_HEADER(base_type, Device);

  ~Device() { auto PETSC_UNUSED _ = finalize_(); }

  static PetscErrorCode initialize(MPI_Comm, PetscInt *, PetscBool *, PetscDeviceInitType *) noexcept;

  // the occa::device behind the PetscDevice with this id
  static PetscErrorCode getOccaDevice(PetscInt, ::occa::device *) noexcept;

private:
  // the OCCA mode of every device of this process, for example "Serial", "OpenMP" or "Metal"
  static std::string mode_;

  static std::array<::occa::device *, PETSC_DEVICE_MAX_DEVICES> devices_;

  // this rank's default device, -1 if OCCA devices are disabled
  static int defaultDevice_;

  static bool initialized_;

  static PetscErrorCode finalize_() noexcept;
  static PetscErrorCode properties_(int, ::occa::json *) noexcept;

  PETSC_CXX_COMPAT_DECL(constexpr PetscDeviceType PETSC_DEVICE_IMPL_()) { return PETSC_DEVICE_OCCA; }
  PetscErrorCode        init_device_id_(PetscInt *) const noexcept;
  static PetscErrorCode view_device_(PetscDevice, PetscViewer) noexcept;
  static PetscErrorCode get_attribute_(PetscInt, PetscDeviceAttribute, void *) noexcept;
};

} // namespace occadev

} // namespace device

} // namespace Petsc
