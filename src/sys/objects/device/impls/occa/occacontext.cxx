#include "occadevice.hpp"
#include <petscdevice_occa.h>
#include <chrono>

namespace Petsc
{

namespace device
{

namespace occadev
{

namespace impl
{

class DeviceContext {
public:
  struct PetscDeviceContext_OCCA {
    ::occa::device device;
    ::occa::stream stream;
#if PetscDefined(USE_DEBUG)
    PetscBool timerInUse{};
#endif
    std::chrono::time_point<std::chrono::steady_clock> timeBegin{};
  };

  const struct _DeviceContextOps ops = {destroy, changeStreamType, setUp, query, waitForContext, synchronize, getBlasHandle, getSolverHandle, getStreamHandle, beginTimer, endTimer, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};

  DeviceContext() noexcept = default;

  static PetscDeviceContext_OCCA *impls(PetscDeviceContext dctx) noexcept { return static_cast<PetscDeviceContext_OCCA *>(dctx->data); }

  // All of these functions MUST be static in order to be callable from C
  static PetscErrorCode destroy(PetscDeviceContext dctx) noexcept
  {
    PetscFunctionBegin;
    if (const auto dci = impls(dctx)) {
      if (dci->stream.isInitialized()) PetscCallCXX(dci->stream.finish());
      delete dci;
    }
    dctx->data = nullptr;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode setUp(PetscDeviceContext dctx) noexcept
  {
    const auto  dci = impls(dctx);
    PetscDevice dev;
    PetscInt    id;

    PetscFunctionBegin;
#if PetscDefined(USE_DEBUG)
    dci->timerInUse = PETSC_FALSE;
#endif
    PetscCall(PetscDeviceContextGetDevice(dctx, &dev));
    PetscCall(PetscDeviceGetDeviceId(dev, &id));
    PetscCall(Device::getOccaDevice(id, &dci->device));
    PetscCallCXX(dci->stream = dci->device.createStream());
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // OCCA cannot query a stream without waiting for it, so this waits
  static PetscErrorCode query(PetscDeviceContext dctx, PetscBool *idle) noexcept
  {
    PetscFunctionBegin;
    PetscCallCXX(impls(dctx)->stream.finish());
    *idle = PETSC_TRUE;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode synchronize(PetscDeviceContext dctx) noexcept
  {
    PetscFunctionBegin;
    PetscCallCXX(impls(dctx)->stream.finish());
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // OCCA has no stream-to-stream wait, so the host waits for the other stream
  static PetscErrorCode waitForContext(PetscDeviceContext, PetscDeviceContext dctxb) noexcept
  {
    PetscFunctionBegin;
    PetscCall(synchronize(dctxb));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode getStreamHandle(PetscDeviceContext dctx, void **handle) noexcept
  {
    PetscFunctionBegin;
    *reinterpret_cast<::occa::stream **>(handle) = &impls(dctx)->stream;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode beginTimer(PetscDeviceContext dctx) noexcept
  {
    const auto dci = impls(dctx);

    PetscFunctionBegin;
#if PetscDefined(USE_DEBUG)
    PetscCheck(!dci->timerInUse, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Forgot to call PetscLogGpuTimeEnd()?");
    dci->timerInUse = PETSC_TRUE;
#endif
    PetscCallCXX(dci->stream.finish());
    PetscCallCXX(dci->timeBegin = std::chrono::steady_clock::now());
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode endTimer(PetscDeviceContext dctx, PetscLogDouble *elapsed) noexcept
  {
    const auto                    dci = impls(dctx);
    std::chrono::duration<double> duration;

    PetscFunctionBegin;
#if PetscDefined(USE_DEBUG)
    PetscCheck(dci->timerInUse, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Forgot to call PetscLogGpuTimeBegin()?");
    dci->timerInUse = PETSC_FALSE;
#endif
    PetscCallCXX(dci->stream.finish());
    PetscCallCXX(duration = std::chrono::steady_clock::now() - dci->timeBegin);
    *elapsed = duration.count();
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  // OCCA streams have no types: finish the old stream, setUp() creates the new one
  static PetscErrorCode changeStreamType(PetscDeviceContext dctx, PetscStreamType) noexcept
  {
    const auto dci = impls(dctx);

    PetscFunctionBegin;
    if (dci->stream.isInitialized()) PetscCallCXX(dci->stream.finish());
    PetscCallCXX(dci->stream = ::occa::stream());
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  static PetscErrorCode getBlasHandle(PetscDeviceContext, void *) noexcept { SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "OCCA has no BLAS handle"); }
  static PetscErrorCode getSolverHandle(PetscDeviceContext, void *) noexcept { SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "OCCA has no solver handle"); }
};

} // namespace impl

} // namespace occadev

} // namespace device

} // namespace Petsc

PetscErrorCode PetscDeviceContextCreate_OCCA(PetscDeviceContext dctx)
{
  using namespace Petsc::device::occadev::impl;

  static const DeviceContext occactx;

  PetscFunctionBegin;
  PetscCallCXX(dctx->data = new DeviceContext::PetscDeviceContext_OCCA());
  dctx->ops[0] = occactx.ops;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode PetscDeviceContextGetOCCA_Private(PetscDeviceContext *dctx)
{
  PetscDeviceType dtype;

  PetscFunctionBegin;
  PetscCall(PetscDeviceContextGetOptionalNullContext_Internal(dctx));
  PetscCall(PetscDeviceContextGetDeviceType(*dctx, &dtype));
  PetscCheck(dtype == PETSC_DEVICE_OCCA, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "PetscDeviceContext has PetscDeviceType %s, not %s", PetscDeviceTypes[dtype], PetscDeviceTypes[PETSC_DEVICE_OCCA]);
  PetscCall(PetscDeviceContextSetUp(*dctx));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@C
  PetscDeviceContextGetOCCADevice - Get the `occa::device` of an OCCA `PetscDeviceContext`

  Not Collective

  Input Parameter:
. dctx - the `PetscDeviceContext` of type `PETSC_DEVICE_OCCA`, or `NULL` for the current context

  Output Parameter:
. device - the `occa::device`, a reference-counted handle that the caller may keep

  Level: developer

  Note:
  Kernels launched on `device` run on the device's active stream. Set it with
  `device.setStream()` to the stream from `PetscDeviceContextGetOCCAStream()` before a launch, so
  the work is ordered with the other work on `dctx`.

.seealso: `PETSC_DEVICE_OCCA`, `PetscDeviceContextGetOCCAStream()`, `PetscDeviceContextGetStreamHandle()`
@*/
PetscErrorCode PetscDeviceContextGetOCCADevice(PetscDeviceContext dctx, occa::device *device)
{
  PetscFunctionBegin;
  PetscAssertPointer(device, 2);
  PetscCall(PetscDeviceContextGetOCCA_Private(&dctx));
  *device = Petsc::device::occadev::impl::DeviceContext::impls(dctx)->device;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@C
  PetscDeviceContextGetOCCAStream - Get the `occa::stream` of an OCCA `PetscDeviceContext`

  Not Collective

  Input Parameter:
. dctx - the `PetscDeviceContext` of type `PETSC_DEVICE_OCCA`, or `NULL` for the current context

  Output Parameter:
. stream - the `occa::stream`, a reference-counted handle that the caller may keep

  Level: developer

.seealso: `PETSC_DEVICE_OCCA`, `PetscDeviceContextGetOCCADevice()`, `PetscDeviceContextGetStreamHandle()`
@*/
PetscErrorCode PetscDeviceContextGetOCCAStream(PetscDeviceContext dctx, occa::stream *stream)
{
  PetscFunctionBegin;
  PetscAssertPointer(stream, 2);
  PetscCall(PetscDeviceContextGetOCCA_Private(&dctx));
  *stream = Petsc::device::occadev::impl::DeviceContext::impls(dctx)->stream;
  PetscFunctionReturn(PETSC_SUCCESS);
}
