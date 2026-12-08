import config.package

class Configure(config.package.CMakePackage):
  def __init__(self, framework):
    '''Configure OCCA, a portable kernel language and JIT runtime, used by the VECOCCA vector type.'''
    config.package.CMakePackage.__init__(self, framework)
    self.version          = '2.0.0'
    self.gitcommit        = '65efd39c1fd1fe1de0317f4ed5b176bd142303dc' # v2.0.0-3
    self.download         = ['git://https://github.com/libocca/occa.git',
                             'https://github.com/libocca/occa/archive/'+self.gitcommit+'.tar.gz']
    self.includes         = ['occa.hpp']
    self.liblist          = [['libocca.a'],['libocca.so']]
    self.functionsCxx     = [1,'namespace occa {void finish();}','occa::finish();']
    self.buildLanguages   = ['Cxx']
    self.minCxxVersion    = 'c++17'
    self.minCmakeVersion  = (3,21,0)
    self.devicePackage    = 1 # like Kokkos, OCCA is a device package even in its CPU modes
    return

  def setupDependencies(self, framework):
    config.package.CMakePackage.setupDependencies(self, framework)
    self.openmp = framework.require('config.packages.OpenMP',self)
    self.odeps  = [self.openmp]
    return

  def formCMakeConfigureArgs(self):
    args = config.package.CMakePackage.formCMakeConfigureArgs(self)
    args.append('-DOCCA_ENABLE_OPENMP=' + ('ON' if self.openmp.found else 'OFF'))
    for backend in ['CUDA','HIP','OPENCL','DPCPP','METAL','FORTRAN']:
      args.append('-DOCCA_ENABLE_'+backend+'=OFF')
    args.append('-DOCCA_ENABLE_TESTS=OFF')
    args.append('-DOCCA_ENABLE_EXAMPLES=OFF')
    return args
