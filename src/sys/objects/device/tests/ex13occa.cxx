static const char help[] = "Tests PetscDeviceContextGetOCCADevice() and PetscDeviceContextGetOCCAStream() by running an OCCA kernel on a PetscDeviceContext's stream.\n\n";

#include <petscdevice_occa.h>

static const char kernelSource[] = "@kernel void addOne(const int n, double *x) {\n"
                                   "  for (int i = 0; i < n; ++i; @tile(16, @outer, @inner)) x[i] += 1.0;\n"
                                   "}\n";

int main(int argc, char *argv[])
{
  const int          n = 100;
  PetscDeviceContext dctx;
  occa::device       device;
  occa::stream       stream, *handle;
  occa::kernel       addOne;
  occa::memory       x;
  double             h[n];

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, nullptr, help));
  PetscCall(PetscDeviceContextGetCurrentContext(&dctx));
  PetscCall(PetscDeviceContextGetOCCADevice(dctx, &device));
  PetscCall(PetscDeviceContextGetOCCAStream(dctx, &stream));
  PetscCall(PetscDeviceContextGetStreamHandle(dctx, (void **)&handle));
  PetscCheck(*handle == stream, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Stream handle is not the OCCA stream");
  for (int i = 0; i < n; ++i) h[i] = i;
  PetscCallCXX(device.setStream(stream));
  PetscCallCXX(addOne = device.buildKernelFromString(kernelSource, "addOne"));
  PetscCallCXX(x = device.malloc<double>(n, h));
  PetscCallCXX(addOne(n, x));
  PetscCall(PetscDeviceContextSynchronize(dctx));
  PetscCallCXX(x.copyTo(h));
  for (int i = 0; i < n; ++i) PetscCheck(h[i] == i + 1.0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "x[%d] = %g, expected %g", i, h[i], i + 1.0);
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "OCCA mode %s: kernel ran on the context's stream\n", device.mode().c_str()));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  build:
    requires: occa

  test:
    requires: occa
    args: -device_occa_mode {{Serial OpenMP}separate output}
    env: OCCA_CACHE_DIR=${PETSC_DIR}/${PETSC_ARCH}/tests/occa-cache

TEST*/
