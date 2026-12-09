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

  def applyPatches(self):
    '''On Apple arm64, call kernels through fixed-arity function types (libocca/occa#810): a variadic call passes the arguments on the stack, where the kernel does not read them'''
    import os
    if not (config.setCompilers.Configure.isDarwin(self.log) and config.setCompilers.Configure.isARM(self.log)): return
    lines = ['switch (argc) {']
    for n in range(129):
      types = ', '.join(['void*'] * n) if n else 'void'
      args  = ', '.join('args[%d]' % i for i in range(n))
      lines += ['  case %d:' % n, '    ((void (*)(%s)) f)(%s);' % (types, args), '    break;']
    lines += ['  default:', '    OCCA_FORCE_ERROR("TOO MANY KERNEL ARGUMENTS REQUESTED");', '}', '']
    with open(os.path.join(self.packageDir, 'scripts', 'codegen', 'runFunction.cpp_codegen.in'), 'w') as f:
      f.write('\n'.join(lines))
    return

  def formCMakeConfigureArgs(self):
    args = config.package.CMakePackage.formCMakeConfigureArgs(self)
    args.append('-DOCCA_ENABLE_OPENMP=' + ('ON' if self.openmp.found else 'OFF'))
    # Metal on macOS: its kernels are compiled at run time with xcrun metal
    darwin = config.setCompilers.Configure.isDarwin(self.log)
    args.append('-DOCCA_ENABLE_METAL=' + ('ON' if darwin else 'OFF'))
    if darwin:
      # OCCA's FindMETAL passes the framework paths as one bad -F flag and links only AppKit
      frameworks = '-framework Metal -framework CoreServices -framework Foundation'
      for flags in ['CMAKE_EXE_LINKER_FLAGS', 'CMAKE_SHARED_LINKER_FLAGS']:
        prefix = '-D'+flags+':STRING="'
        found = [i for i, a in enumerate(args) if a.startswith(prefix)]
        if found: args[found[0]] = args[found[0]][:-1]+' '+frameworks+'"'
        else: args.append(prefix+frameworks+'"')
    for backend in ['CUDA','HIP','OPENCL','DPCPP','FORTRAN']:
      args.append('-DOCCA_ENABLE_'+backend+'=OFF')
    args.append('-DOCCA_ENABLE_TESTS=OFF')
    args.append('-DOCCA_ENABLE_EXAMPLES=OFF')
    return args
