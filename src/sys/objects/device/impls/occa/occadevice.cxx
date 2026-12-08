#include "occadevice.hpp"

#include <cstdlib> // std::getenv
#include <limits>  // std::numeric_limits

namespace Petsc
{

namespace device
{

namespace occadev
{

std::string                                            Device::mode_          = "Serial";
std::array<::occa::device *, PETSC_DEVICE_MAX_DEVICES> Device::devices_       = {};
int                                                    Device::defaultDevice_ = -1;
bool                                                   Device::initialized_   = false;

// Serial and OpenMP run on the host and have exactly one device, which takes no device_id
static bool OccaModeIsHost(const std::string &mode)
{
  return mode == "Serial" || mode == "OpenMP";
}

/*
  OCCA 2.0's OpenMP mode adds -fopenmp to the kernels' compiler flags before the Serial mode picks its
  default flags (OCCA_CXXFLAGS, else CXXFLAGS, else -O3), so it compiles kernels that set no flags of
  their own with -fopenmp alone, that is without optimization. The OpenMP device gets the Serial
  mode's default flags as its kernels' flags, so that both modes compile a kernel with the same flags.
*/
static PetscErrorCode OccaSerialCompilerFlags(std::string *flags)
{
  const char *env = nullptr;

  PetscFunctionBegin;
  for (const char *name : {"OCCA_CXXFLAGS", "CXXFLAGS"}) {
    env = std::getenv(name);
    if (env && env[0]) break;
    env = nullptr;
  }
  PetscCallCXX(*flags = env ? env : "-O3");
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Device::properties_(int id, ::occa::json *props) noexcept
{
  PetscFunctionBegin;
  PetscCallCXX((*props)["mode"] = mode_);
  if (!OccaModeIsHost(mode_)) PetscCallCXX((*props)["device_id"] = id);
  if (mode_ == "OpenMP") {
    std::string flags;

    PetscCall(OccaSerialCompilerFlags(&flags));
    PetscCallCXX((*props)["kernel/compiler_flags"] = flags);
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Device::initialize(MPI_Comm comm, PetscInt *defaultDeviceId, PetscBool *defaultView, PetscDeviceInitType *defaultInitType) noexcept
{
  auto         id       = *defaultDeviceId;
  auto         initType = *defaultInitType;
  auto         view = *defaultView, flg = PETSC_FALSE;
  char         mode[64];
  PetscInt     ndev = 0;
  ::occa::json props;

  PetscFunctionBegin;
  if (initialized_) PetscFunctionReturn(PETSC_SUCCESS);
  initialized_ = true;
  PetscCall(PetscRegisterFinalize(finalize_));
  PetscCall(PetscStrncpy(mode, mode_.c_str(), sizeof(mode)));
  PetscOptionsBegin(comm, nullptr, "PetscDevice occa Options", "Sys");
  PetscCall(base_type::PetscOptionDeviceInitialize(PetscOptionsObject, &initType, nullptr));
  PetscCall(PetscOptionsString("-device_occa_mode", "OCCA mode of the OCCA devices, for example Serial, OpenMP, Metal or CUDA", "PetscDeviceCreate()", mode, mode, sizeof(mode), nullptr));
  PetscCall(base_type::PetscOptionDeviceSelect(PetscOptionsObject, "Which OCCA device to use? Pass PETSC_DECIDE (" PetscStringize(PETSC_DECIDE) ") to let PETSc decide, 0 and up for a specific device", "PetscDeviceCreate()", id, &id, nullptr, PETSC_DECIDE, std::numeric_limits<int>::max()));
  PetscCall(base_type::PetscOptionDeviceView(PetscOptionsObject, &view, &flg));
  PetscOptionsEnd();
  PetscCallCXX(mode_ = mode);

  PetscCallCXX(props["mode"] = mode_);
  PetscCallCXX(ndev = OccaModeIsHost(mode_) ? (::occa::getDeviceCount(props) > 0 ? 1 : 0) : ::occa::getDeviceCount(props));
  if (initType == PETSC_DEVICE_INIT_NONE) id = -1; // the user disabled OCCA devices
  else {
    PetscCheck(ndev > 0, comm, PETSC_ERR_SUP_SYS, "OCCA mode %s has no device: the mode is not built into this OCCA library, or no device of this kind exists (-device_occa_mode)", mode_.c_str());
    PetscCheck(id < ndev, comm, PETSC_ERR_USER_INPUT, "-device_select_occa %" PetscInt_FMT " but OCCA mode %s has %" PetscInt_FMT " device(s)", id, mode_.c_str(), ndev);
    PetscCall(PetscDeviceCheckDeviceCount_Internal(ndev));
    if (id == PETSC_DECIDE) {
      PetscMPIInt rank;

      PetscCallMPI(MPI_Comm_rank(comm, &rank));
      id = rank % ndev;
    }
    if (view) initType = PETSC_DEVICE_INIT_EAGER;
  }
  defaultDevice_ = static_cast<int>(id);
  PetscCheck(initType != PETSC_DEVICE_INIT_EAGER || id >= 0, comm, PETSC_ERR_USER_INPUT, "Cannot eagerly initialize OCCA devices as you disabled them by -device_enable_occa none");
  *defaultDeviceId = id;
  *defaultView     = view;
  *defaultInitType = initType;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Device::finalize_() noexcept
{
  PetscFunctionBegin;
  if (!initialized_) PetscFunctionReturn(PETSC_SUCCESS);
  for (auto &&dev : devices_) {
    delete dev;
    dev = nullptr;
  }
  mode_          = "Serial";
  defaultDevice_ = -1;
  initialized_   = false;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Device::init_device_id_(PetscInt *inid) const noexcept
{
  const auto id = *inid == PETSC_DECIDE ? defaultDevice_ : static_cast<int>(*inid);

  PetscFunctionBegin;
  PetscCheck(defaultDevice_ >= 0, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Trying to retrieve an OCCA PetscDevice when OCCA devices have been disabled");
  PetscCheck(id >= 0 && id < PETSC_DEVICE_MAX_DEVICES, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Only supports %zu number of devices but trying to get device with id %d", devices_.size(), id);
  if (!devices_[id]) {
    ::occa::json props;

    PetscCall(properties_(id, &props));
    PetscCallCXX(devices_[id] = new ::occa::device(props));
  }
  *inid = id;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Device::getOccaDevice(PetscInt id, ::occa::device *device) noexcept
{
  PetscFunctionBegin;
  PetscCheck(id >= 0 && id < PETSC_DEVICE_MAX_DEVICES && devices_[id], PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "OCCA device %" PetscInt_FMT " is not initialized", id);
  *device = *devices_[id];
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Device::view_device_(PetscDevice device, PetscViewer viewer) noexcept
{
  MPI_Comm    comm;
  PetscMPIInt rank;
  PetscBool   isascii;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare(PetscObjectCast(viewer), PETSCVIEWERASCII, &isascii));
  if (isascii) {
    PetscViewer sviewer;
    const auto  dev = devices_[device->deviceId];

    PetscCall(PetscObjectGetComm(PetscObjectCast(viewer), &comm));
    PetscCallMPI(MPI_Comm_rank(comm, &rank));
    PetscCall(PetscViewerGetSubViewer(viewer, PETSC_COMM_SELF, &sviewer));
    if (OccaModeIsHost(dev->mode())) PetscCall(PetscViewerASCIIPrintf(sviewer, "[%d] OCCA mode: %s\n", rank, dev->mode().c_str()));
    else PetscCall(PetscViewerASCIIPrintf(sviewer, "[%d] OCCA mode: %s, device_id: %" PetscInt_FMT "\n", rank, dev->mode().c_str(), device->deviceId));
    PetscCall(PetscViewerFlush(sviewer));
    PetscCall(PetscViewerRestoreSubViewer(viewer, PETSC_COMM_SELF, &sviewer));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode Device::get_attribute_(PetscInt, PetscDeviceAttribute attr, void *value) noexcept
{
  PetscFunctionBegin;
  switch (attr) {
  case PETSC_DEVICE_ATTR_SIZE_T_SHARED_MEM_PER_BLOCK:
    // OCCA exposes no portable query; 32 KiB is the minimum @shared size every OCCA GPU backend supports
    *static_cast<std::size_t *>(value) = 32768;
    break;
  case PETSC_DEVICE_ATTR_MAX:
    break;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace occadev

} // namespace device

} // namespace Petsc
