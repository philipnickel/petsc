/*
  VECSEQOCCADF: a sequential vector whose values are double-float pairs (hi + lo, two floats) in OCCA memory.

  The prototype of an emulated double precision for devices without FP64 (Metal). Every value is the unevaluated
  sum of two floats, stored interleaved (hi, lo) so that the pair of one entry is 8 contiguous bytes. Arithmetic
  uses error-free transformations: TwoSum for additions and TwoProd with FMA for products, about 48 significand
  bits. Reductions accumulate in double-float on the device, so the kernels need no FP64; the host combines the
  per-block partial results in PetscScalar.

  Like VECSEQOCCASINGLE, the vector has no host copy and no array of PetscScalar: its values reach other vectors
  through VecCopyCast() only.
*/
#include <petsc/private/vecoccaimpl.hpp>

#include <cfloat>
#include <cmath>
#include <vector>

using namespace Petsc::vec::occa;

namespace
{

/*
  The kernels, in OKL. A vector of length n is 2n floats, entry i at (x[2i], x[2i + 1]). Scalars arrive as
  pairs (ah, al). The loops have the two shapes of VECOCCA's kernels (VECOCCA_CPU, CHUNKS, BLOCK).
  The double-float functions must be compiled without FP contraction or fast math, or TwoSum loses its error term:
  dfocca_check tests that on the device.
*/
const char *okl_source = R"OKL(
#ifndef DF_FMA
#define DF_FMA fmaf
#endif
#ifndef DF_NO_DOUBLE
#define DF_NO_DOUBLE 0
#endif

struct dfpair {
  float h, l;
};

// s + e == a + b exactly
inline dfpair df_two_sum(const float a, const float b) {
  dfpair r;
  r.h = a + b;
  const float bb = r.h - a;
  r.l = (a - (r.h - bb)) + (b - bb);
  return r;
}

// s + e == a + b exactly, for |a| >= |b|
inline dfpair df_fast_two_sum(const float a, const float b) {
  dfpair r;
  r.h = a + b;
  r.l = b - (r.h - a);
  return r;
}

inline dfpair df_add(const dfpair a, const dfpair b) {
  dfpair s = df_two_sum(a.h, b.h);
  const dfpair t = df_two_sum(a.l, b.l);
  s.l += t.h;
  s = df_fast_two_sum(s.h, s.l);
  s.l += t.l;
  return df_fast_two_sum(s.h, s.l);
}

inline dfpair df_mul(const dfpair a, const dfpair b) {
  const float p = a.h * b.h;
  float       e = DF_FMA(a.h, b.h, -p);
  e = DF_FMA(a.h, b.l, e);
  e = DF_FMA(a.l, b.h, e);
  return df_fast_two_sum(p, e);
}

// a * a, cheaper than df_mul(a, a)
inline dfpair df_sqr(const dfpair a) {
  const float p = a.h * a.h;
  float       e = DF_FMA(a.h, a.h, -p);
  e = DF_FMA(a.h + a.h, a.l, e);
  return df_fast_two_sum(p, e);
}

inline dfpair df_neg(const dfpair a) {
  dfpair r;
  r.h = -a.h;
  r.l = -a.l;
  return r;
}

inline dfpair df_abs(const dfpair a) { return a.h < 0 || (a.h == 0 && a.l < 0) ? df_neg(a) : a; }

inline bool df_greater(const dfpair a, const dfpair b) { return a.h > b.h || (a.h == b.h && a.l > b.l); }

inline dfpair df_make(const float h, const float l) {
  dfpair r;
  r.h = h;
  r.l = l;
  return r;
}

inline dfpair df_zero() { return df_make(0, 0); }

inline dfpair df_load(const float *x, const dint i) { return df_make(x[2 * i], x[2 * i + 1]); }

inline void df_store(float *x, const dint i, const dfpair v) {
  x[2 * i]     = v.h;
  x[2 * i + 1] = v.l;
}

#define DF_SUM(a, b) df_add(a, b)
#define DF_MAX(a, b) (df_greater(a, b) ? (a) : (b))

#if VECOCCA_CPU
#define DF_LANES 8
#define DF_START(b, m) ((n / (m)) * (b) + ((b) < n % (m) ? (b) : n % (m)))
#define DF_FOR(i) \
  for (dint df_b = 0; df_b < CHUNKS; ++df_b; @outer) \
    for (dint df_t = 0; df_t < 1; ++df_t; @inner) \
      for (dint i = DF_START(df_b, CHUNKS), df_end = DF_START(df_b + 1, CHUNKS); i < df_end; ++i)
// the accumulators as separate hi and lo arrays, so that the compiler vectorizes over the lanes
#define DF_REDUCE(TERM, COMBINE) \
  for (dint b = 0; b < nb; ++b; @outer) { \
    for (dint t = 0; t < 1; ++t; @inner) { \
      const dint end = DF_START(b + 1, nb); \
      float      ah[DF_LANES], al[DF_LANES]; \
      dfpair     r = df_zero(); \
      dint       i = DF_START(b, nb); \
      for (int k = 0; k < DF_LANES; ++k) { \
        ah[k] = 0; \
        al[k] = 0; \
      } \
      for (; i + DF_LANES <= end; i += DF_LANES) \
        for (int k = 0; k < DF_LANES; ++k) { \
          const dfpair c = COMBINE(df_make(ah[k], al[k]), TERM(i + k)); \
          ah[k]          = c.h; \
          al[k]          = c.l; \
        } \
      for (; i < end; ++i) r = COMBINE(r, TERM(i)); \
      for (int k = 0; k < DF_LANES; ++k) r = COMBINE(r, df_make(ah[k], al[k])); \
      df_store(partial, b, r); \
    } \
  }
// a sum: hi accumulated with TwoSum, its errors and the terms' lo parts summed in lo, renormalised every DF_RENORM steps
#define DF_RENORM 8
#define DF_REDUCE_SUM(TERM) \
  for (dint b = 0; b < nb; ++b; @outer) { \
    for (dint t = 0; t < 1; ++t; @inner) { \
      const dint end = DF_START(b + 1, nb); \
      float      ah[DF_LANES], al[DF_LANES]; \
      dfpair     r = df_zero(); \
      dint       i = DF_START(b, nb); \
      for (int k = 0; k < DF_LANES; ++k) { \
        ah[k] = 0; \
        al[k] = 0; \
      } \
      while (i + DF_LANES <= end) { \
        for (int m = 0; m < DF_RENORM && i + DF_LANES <= end; ++m, i += DF_LANES) \
          for (int k = 0; k < DF_LANES; ++k) { \
            const dfpair c = TERM(i + k); \
            const dfpair s = df_two_sum(ah[k], c.h); \
            ah[k]          = s.h; \
            al[k]          = al[k] + (s.l + c.l); \
          } \
        for (int k = 0; k < DF_LANES; ++k) { \
          const dfpair s = df_fast_two_sum(ah[k], al[k]); \
          ah[k]          = s.h; \
          al[k]          = s.l; \
        } \
      } \
      for (; i < end; ++i) r = df_add(r, TERM(i)); \
      for (int k = 0; k < DF_LANES; ++k) r = df_add(r, df_fast_two_sum(ah[k], al[k])); \
      df_store(partial, b, r); \
    } \
  }
#else
#define DF_FOR(i) for (dint i = 0; i < n; ++i; @tile(BLOCK, @outer, @inner))
#define DF_REDUCE(TERM, COMBINE) \
  for (dint b = 0; b < nb; ++b; @outer) { \
    @shared float df_s[2 * BLOCK]; \
    for (dint t = 0; t < BLOCK; ++t; @inner) { \
      dfpair acc = df_zero(); \
      for (dint i = b * BLOCK + t; i < n; i += nb * BLOCK) acc = COMBINE(acc, TERM(i)); \
      df_store(df_s, t, acc); \
    } \
    for (dint alive = BLOCK / 2; alive > 0; alive /= 2) { \
      for (dint t = 0; t < BLOCK; ++t; @inner) { \
        if (t < alive) df_store(df_s, t, COMBINE(df_load(df_s, t), df_load(df_s, t + alive))); \
      } \
    } \
    for (dint t = 0; t < BLOCK; ++t; @inner) { \
      if (t == 0) df_store(partial, b, df_load(df_s, 0)); \
    } \
  }
#define DF_REDUCE_SUM(TERM) DF_REDUCE(TERM, DF_SUM)
#endif

@kernel void dfocca_set(const dint n, const float ah, const float al, float *x) {
  DF_FOR(i) { df_store(x, i, df_make(ah, al)); }
}
@kernel void dfocca_scale(const dint n, const float ah, const float al, float *x) {
  DF_FOR(i) { df_store(x, i, df_mul(df_make(ah, al), df_load(x, i))); }
}
@kernel void dfocca_copy(const dint n, const float *x, float *y) {
  DF_FOR(i) { y[2 * i] = x[2 * i]; y[2 * i + 1] = x[2 * i + 1]; }
}
@kernel void dfocca_swap(const dint n, float *x, float *y) {
  DF_FOR(i) {
    const dfpair xi = df_load(x, i);
    df_store(x, i, df_load(y, i));
    df_store(y, i, xi);
  }
}
// y = a x + y
@kernel void dfocca_axpy(const dint n, const float ah, const float al, const float *x, float *y) {
  DF_FOR(i) { df_store(y, i, df_add(df_mul(df_make(ah, al), df_load(x, i)), df_load(y, i))); }
}
// y = x + b y
@kernel void dfocca_aypx(const dint n, const float bh, const float bl, const float *x, float *y) {
  DF_FOR(i) { df_store(y, i, df_add(df_load(x, i), df_mul(df_make(bh, bl), df_load(y, i)))); }
}
// y = a x + b y
@kernel void dfocca_axpby(const dint n, const float ah, const float al, const float bh, const float bl, const float *x, float *y) {
  DF_FOR(i) { df_store(y, i, df_add(df_mul(df_make(ah, al), df_load(x, i)), df_mul(df_make(bh, bl), df_load(y, i)))); }
}
// w = a x + y
@kernel void dfocca_waxpy(const dint n, const float ah, const float al, const float *x, const float *y, float *w) {
  DF_FOR(i) { df_store(w, i, df_add(df_mul(df_make(ah, al), df_load(x, i)), df_load(y, i))); }
}
// w = x .* y
@kernel void dfocca_pointwisemult(const dint n, const float *x, const float *y, float *w) {
  DF_FOR(i) { df_store(w, i, df_mul(df_load(x, i), df_load(y, i))); }
}

#define DF_DOT_TERM(i) df_mul(df_load(x, i), df_load(y, i))
@kernel void dfocca_dot(const dint n, const dint nb, const float *x, const float *y, float *partial) {
  DF_REDUCE_SUM(DF_DOT_TERM)
}
// sum of (s x)^2 with s a power of two, so that the scaling is exact
#define DF_SSQ_TERM(i) df_sqr(df_mul(df_make(s, 0), df_load(x, i)))
@kernel void dfocca_ssq(const dint n, const dint nb, const float s, const float *x, float *partial) {
  DF_REDUCE_SUM(DF_SSQ_TERM)
}
#define DF_SQR_TERM(i) df_sqr(df_load(x, i))
@kernel void dfocca_sqr(const dint n, const dint nb, const float *x, float *partial) {
  DF_REDUCE_SUM(DF_SQR_TERM)
}
#define DF_ASUM_TERM(i) df_abs(df_load(x, i))
@kernel void dfocca_asum(const dint n, const dint nb, const float *x, float *partial) {
  DF_REDUCE_SUM(DF_ASUM_TERM)
}
@kernel void dfocca_amax(const dint n, const dint nb, const float *x, float *partial) {
  DF_REDUCE(DF_ASUM_TERM, DF_MAX)
}

#if !DF_NO_DOUBLE
// VecCopyCast() with a vector in double on the same device (Metal has no double)
@kernel void dfocca_widen(const dint n, const float *x, double *y) {
  DF_FOR(i) {
    const double h = x[2 * i], l = x[2 * i + 1];
    y[i]           = h + l;
  }
}
@kernel void dfocca_narrow(const dint n, const double *x, float *y) {
  DF_FOR(i) {
    const float  h  = x[i];
    const double hd = h;
    const float  l  = x[i] - hd;
    y[2 * i]        = h;
    y[2 * i + 1]    = l;
  }
}
#endif

// TwoSum of (a[i], b[i]) into (s, e), so the host can check that the compiler kept it exact
@kernel void dfocca_check(const dint n, const float *a, const float *b, float *s) {
  DF_FOR(i) { df_store(s, i, df_two_sum(a[i], b[i])); }
}
)OKL";

std::unordered_map<std::string, ::occa::kernel> *kernels = nullptr;

PetscErrorCode VecOccaDFFinalize_Private(void)
{
  PetscFunctionBegin;
  PetscCallCXX(delete kernels);
  kernels = nullptr;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecOccaDFCheckTwoSum_Private(::occa::device *dev);

PetscErrorCode Kernel(const char *name, ::occa::kernel *k)
{
  ::occa::device *dev;
  PetscInt        chunks;

  PetscFunctionBegin;
  PetscCall(VecOccaGetDevice_Private(&dev));
  PetscCall(VecOccaGetChunks_Private(&chunks));
  if (!kernels) {
    PetscCallCXX(kernels = new std::unordered_map<std::string, ::occa::kernel>());
    PetscCall(PetscRegisterFinalize(VecOccaDFFinalize_Private));
    PetscCall(VecOccaDFCheckTwoSum_Private(dev));
  }
  auto it = kernels->find(name);
  if (it == kernels->end()) {
    ::occa::json props;
    std::string  mode;
    PetscBool    has_double;

    PetscCall(VecOccaHasDouble_Private(&has_double));
    PetscCallCXX(props["defines/DF_NO_DOUBLE"] = has_double ? 0 : 1);
    PetscCallCXX(props["defines/dint"] = sizeof(PetscInt) == 8 ? "long long" : "int");
    PetscCallCXX(props["defines/BLOCK"] = Impl<PetscScalar>::block);
    PetscCallCXX(props["defines/VECOCCA_CPU"] = chunks > 0 ? 1 : 0);
    PetscCallCXX(props["defines/CHUNKS"] = chunks);
    PetscCallCXX(mode = dev->mode());
    if (mode == "Serial" || mode == "OpenMP") {
      std::string flags = "-O3";

      // the device's flags, then no FP contraction: a fused a + b * c breaks TwoSum
      if (dev->properties().has("kernel/compiler_flags")) PetscCallCXX(flags = dev->properties()["kernel/compiler_flags"].toString());
      // TwoProd needs a hardware FMA (-march=native), else fmaf() is a slow library call
      PetscCallCXX(props["compiler_flags"] = flags + " -march=native -ffp-contract=off -fno-fast-math");
      PetscCallCXX(props["defines/DF_FMA"] = "__builtin_fmaf");
    } else if (mode == "Metal") {
      // Metal compiles with fast math by default, which may reassociate TwoSum away
      PetscCallCXX(props["compiler_flags"] = "-O3 -fno-fast-math");
      PetscCallCXX(props["defines/DF_FMA"] = "fma");
    }
    PetscCall(PetscInfo(NULL, "Building the VECSEQOCCADF kernel %s\n", name));
    PetscCallCXX(it = kernels->emplace(name, dev->buildKernelFromString(okl_source, name, props)).first);
  }
  *k = it->second;
  PetscFunctionReturn(PETSC_SUCCESS);
}

// TwoSum must be exact on the device: s + e == a + b in double for float a, b
PetscErrorCode VecOccaDFCheckTwoSum_Private(::occa::device *dev)
{
  const PetscInt     n = 64;
  std::vector<float> a(n), b(n), s(2 * n);
  ::occa::memory     ad, bd, sd;
  ::occa::kernel     k;

  PetscFunctionBegin;
  for (PetscInt i = 0; i < n; ++i) {
    a[i] = (float)(1.0 + i / 3.0);
    b[i] = (float)(1e-5 / (i + 1.0)) * (i % 2 ? -1 : 1);
  }
  PetscCallCXX(ad = dev->malloc<float>(n, a.data()));
  PetscCallCXX(bd = dev->malloc<float>(n, b.data()));
  PetscCallCXX(sd = dev->malloc<float>(2 * n));
  PetscCall(Kernel("dfocca_check", &k));
  PetscCallCXX(k(n, ad, bd, sd));
  PetscCallCXX(sd.copyTo(s.data(), 2 * n));
  for (PetscInt i = 0; i < n; ++i)
    PetscCheck((double)s[2 * i] + (double)s[2 * i + 1] == (double)a[i] + (double)b[i], PETSC_COMM_SELF, PETSC_ERR_LIB, "The OCCA compiler does not keep TwoSum exact (entry %" PetscInt_FMT "): build the kernels without FP contraction or fast math", i);
  PetscFunctionReturn(PETSC_SUCCESS);
}

struct Vec_OccaDF {
  ::occa::memory d;       // 2n floats, (hi, lo) per entry
  ::occa::memory partial; // 2 * max_blocks floats, the partial results of reductions
};

inline Vec_OccaDF *Cast(Vec v)
{
  return static_cast<Vec_OccaDF *>(v->spptr);
}

PetscErrorCode VecDuplicate_SeqOccaDF(Vec, Vec *);

inline bool IsDF(Vec v)
{
  return v && v->ops->duplicate == VecDuplicate_SeqOccaDF;
}

inline void Split(PetscScalar a, float *h, float *l)
{
  const double x = (double)PetscRealPart(a);

  *h = (float)x;
  *l = (float)(x - (double)*h);
}

// device memory of v, allocated and set to zero on first use
PetscErrorCode Memory(Vec v, ::occa::memory *m)
{
  auto *o = Cast(v);

  PetscFunctionBegin;
  if (!o->d.isInitialized()) {
    ::occa::device *dev;
    ::occa::kernel  k;

    PetscCall(VecOccaGetDevice_Private(&dev));
    PetscCallCXX(o->d = dev->malloc<float>(2 * PetscMax(v->map->n, 1)));
    PetscCall(Kernel("dfocca_set", &k));
    if (v->map->n) PetscCallCXX(k(v->map->n, 0.0f, 0.0f, o->d));
    v->offloadmask = PETSC_OFFLOAD_GPU;
  }
  *m = o->d;
  PetscFunctionReturn(PETSC_SUCCESS);
}

template <typename... Vecs>
PetscErrorCode CheckOperands(Vec v, Vecs... xs)
{
  PetscFunctionBegin;
  PetscCheck((IsDF(xs) && ...), PetscObjectComm((PetscObject)v), PETSC_ERR_SUP, "A vector of type %s is combined only with vectors of its type; use VecCopyCast() to reach vectors of other types", ((PetscObject)v)->type_name);
  PetscFunctionReturn(PETSC_SUCCESS);
}

// one kernel over the entries; the arguments follow n
template <typename... Args>
PetscErrorCode Launch(Vec v, const char *name, PetscLogDouble flops, Args &&...args)
{
  ::occa::kernel k;

  PetscFunctionBegin;
  if (!v->map->n) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(Kernel(name, &k));
  PetscCall(PetscLogGpuTimeBegin());
  PetscCallCXX(k(v->map->n, std::forward<Args>(args)...));
  PetscCall(PetscLogGpuTimeEnd());
  PetscCall(PetscLogGpuFlops(flops * v->map->n));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// a reduction kernel; returns the per-block partial results, as pairs
template <typename... Args>
PetscErrorCode Reduce(Vec v, const char *name, std::vector<float> &partial, Args &&...args)
{
  auto           *o = Cast(v);
  const PetscInt  n = v->map->n;
  PetscInt        nb, chunks;
  ::occa::kernel  k;
  ::occa::device *dev;

  PetscFunctionBegin;
  partial.clear();
  if (!n) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(VecOccaGetChunks_Private(&chunks));
  nb = chunks > 0 ? chunks : PetscMin((n + Impl<PetscScalar>::block - 1) / Impl<PetscScalar>::block, (PetscInt)Impl<PetscScalar>::max_blocks);
  if (!o->partial.isInitialized()) {
    PetscCall(VecOccaGetDevice_Private(&dev));
    PetscCallCXX(o->partial = dev->malloc<float>(2 * Impl<PetscScalar>::max_blocks));
  }
  PetscCall(Kernel(name, &k));
  PetscCall(PetscLogGpuTimeBegin());
  PetscCallCXX(k(n, nb, std::forward<Args>(args)..., o->partial));
  PetscCallCXX(partial.resize(2 * nb));
  PetscCallCXX(o->partial.copyTo(partial.data(), 2 * nb));
  PetscCall(PetscLogGpuTimeEnd());
  PetscCall(PetscLogGpuToCpu(2 * nb * sizeof(float)));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscReal SumPartial(const std::vector<float> &p)
{
  PetscReal r = 0.0;

  for (std::size_t b = 0; b < p.size(); b += 2) r += (PetscReal)p[b] + (PetscReal)p[b + 1];
  return r;
}

PetscErrorCode VecDuplicate_SeqOccaDF(Vec v, Vec *y)
{
  PetscFunctionBegin;
  PetscCall(VecCreateWithLayout_Private(v->map, y));
  PetscCall(VecSetType(*y, ((PetscObject)v)->type_name));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecDestroy_SeqOccaDF(Vec v)
{
  PetscFunctionBegin;
  PetscCallCXX(delete Cast(v));
  v->spptr = nullptr;
  PetscCall(PetscObjectComposeFunction((PetscObject)v, "VecCopyCast_C", NULL));
  PetscCall(VecDestroy_Seq(v));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecSet_SeqOccaDF(Vec x, PetscScalar alpha)
{
  ::occa::memory xd;
  float          h, l;

  PetscFunctionBegin;
  PetscCall(Memory(x, &xd));
  Split(alpha, &h, &l);
  PetscCall(Launch(x, "dfocca_set", 0, h, l, xd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecScale_SeqOccaDF(Vec x, PetscScalar alpha)
{
  ::occa::memory xd;
  float          h, l;

  PetscFunctionBegin;
  PetscCall(Memory(x, &xd));
  Split(alpha, &h, &l);
  PetscCall(Launch(x, "dfocca_scale", 1, h, l, xd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecCopy_SeqOccaDF(Vec x, Vec y)
{
  ::occa::memory xd, yd;

  PetscFunctionBegin;
  PetscCall(CheckOperands(x, y));
  PetscCall(Memory(x, &xd));
  PetscCall(Memory(y, &yd));
  PetscCall(Launch(x, "dfocca_copy", 0, xd, yd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecSwap_SeqOccaDF(Vec x, Vec y)
{
  ::occa::memory xd, yd;

  PetscFunctionBegin;
  PetscCall(CheckOperands(x, y));
  PetscCall(Memory(x, &xd));
  PetscCall(Memory(y, &yd));
  PetscCall(Launch(x, "dfocca_swap", 0, xd, yd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecAXPY_SeqOccaDF(Vec y, PetscScalar alpha, Vec x)
{
  ::occa::memory xd, yd;
  float          h, l;

  PetscFunctionBegin;
  PetscCall(CheckOperands(y, x));
  PetscCall(Memory(x, &xd));
  PetscCall(Memory(y, &yd));
  Split(alpha, &h, &l);
  PetscCall(Launch(y, "dfocca_axpy", 2, h, l, xd, yd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecAYPX_SeqOccaDF(Vec y, PetscScalar beta, Vec x)
{
  ::occa::memory xd, yd;
  float          h, l;

  PetscFunctionBegin;
  PetscCall(CheckOperands(y, x));
  PetscCall(Memory(x, &xd));
  PetscCall(Memory(y, &yd));
  Split(beta, &h, &l);
  PetscCall(Launch(y, "dfocca_aypx", 2, h, l, xd, yd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecAXPBY_SeqOccaDF(Vec y, PetscScalar alpha, PetscScalar beta, Vec x)
{
  ::occa::memory xd, yd;
  float          ah, al, bh, bl;

  PetscFunctionBegin;
  PetscCall(CheckOperands(y, x));
  PetscCall(Memory(x, &xd));
  PetscCall(Memory(y, &yd));
  Split(alpha, &ah, &al);
  Split(beta, &bh, &bl);
  PetscCall(Launch(y, "dfocca_axpby", 3, ah, al, bh, bl, xd, yd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecWAXPY_SeqOccaDF(Vec w, PetscScalar alpha, Vec x, Vec y)
{
  ::occa::memory wd, xd, yd;
  float          h, l;

  PetscFunctionBegin;
  PetscCall(CheckOperands(w, x, y));
  PetscCall(Memory(w, &wd));
  PetscCall(Memory(x, &xd));
  PetscCall(Memory(y, &yd));
  Split(alpha, &h, &l);
  PetscCall(Launch(w, "dfocca_waxpy", 2, h, l, xd, yd, wd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecPointwiseMult_SeqOccaDF(Vec w, Vec x, Vec y)
{
  ::occa::memory wd, xd, yd;

  PetscFunctionBegin;
  PetscCall(CheckOperands(w, x, y));
  PetscCall(Memory(w, &wd));
  PetscCall(Memory(x, &xd));
  PetscCall(Memory(y, &yd));
  PetscCall(Launch(w, "dfocca_pointwisemult", 1, xd, yd, wd));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecDot_SeqOccaDF(Vec x, Vec y, PetscScalar *z)
{
  ::occa::memory     xd, yd;
  std::vector<float> partial;

  PetscFunctionBegin;
  PetscCall(CheckOperands(x, y));
  PetscCall(Memory(x, &xd));
  PetscCall(Memory(y, &yd));
  PetscCall(Reduce(x, "dfocca_dot", partial, xd, yd));
  *z = SumPartial(partial);
  PetscCall(PetscLogGpuFlops(2.0 * x->map->n));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode AbsMax(Vec x, ::occa::memory xd, PetscReal *z)
{
  std::vector<float> partial;
  PetscReal          r = 0.0;

  PetscFunctionBegin;
  PetscCall(Reduce(x, "dfocca_amax", partial, xd));
  for (std::size_t b = 0; b < partial.size(); b += 2) r = PetscMax(r, (PetscReal)partial[b] + (PetscReal)partial[b + 1]);
  *z = r;
  PetscFunctionReturn(PETSC_SUCCESS);
}

// The 2-norm from the sum of squares; if that underflows or overflows the float range, again with the entries scaled by a power of two
PetscErrorCode Norm2(Vec x, ::occa::memory xd, PetscReal *z)
{
  std::vector<float> partial;
  PetscReal          ssq, amax;

  PetscFunctionBegin;
  PetscCall(Reduce(x, "dfocca_sqr", partial, xd));
  ssq = SumPartial(partial);
  if (!(ssq > 1e3 * FLT_MIN && ssq < 1e-3 * FLT_MAX)) {
    PetscCall(AbsMax(x, xd, &amax));
    if (amax == 0.0) ssq = 0.0;
    else {
      const int   e = std::ilogb(amax);
      const float s = std::ldexp(1.0f, -e); // exact power of two

      PetscCall(Reduce(x, "dfocca_ssq", partial, s, xd));
      ssq = SumPartial(partial) * std::ldexp(1.0, 2 * e);
    }
  }
  *z = PetscSqrtReal(ssq);
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode VecNorm_SeqOccaDF(Vec x, NormType type, PetscReal *z)
{
  ::occa::memory     xd;
  std::vector<float> partial;

  PetscFunctionBegin;
  PetscCall(Memory(x, &xd));
  if (type == NORM_2 || type == NORM_FROBENIUS) PetscCall(Norm2(x, xd, z));
  else if (type == NORM_INFINITY) PetscCall(AbsMax(x, xd, z));
  else {
    PetscCall(Reduce(x, "dfocca_asum", partial, xd));
    z[0] = SumPartial(partial);
    if (type == NORM_1_AND_2) PetscCall(Norm2(x, xd, z + 1));
  }
  PetscCall(PetscLogGpuFlops(2.0 * x->map->n));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// y = x between a VECSEQOCCADF and a vector in PetscScalar precision, either way (VecCopyCast())
PetscErrorCode VecCopyCast_SeqOccaDF(Vec x, Vec y)
{
  const PetscInt     n = x->map->n;
  ::occa::memory     dd, sd;
  std::vector<float> values;
  PetscBool          has_double;

  PetscFunctionBegin;
  PetscCall(VecOccaHasDouble_Private(&has_double));
  if (IsDF(x)) {
    PetscCheck(y->precision == PETSC_SCALAR_PRECISION, PetscObjectComm((PetscObject)x), PETSC_ERR_SUP, "A vector of type %s is cast to one in %s precision only", ((PetscObject)x)->type_name, PetscPrecisionTypes[PETSC_SCALAR_PRECISION]);
    PetscCall(Memory(x, &dd));
    if (has_double && Impl<PetscScalar>::AllOnDevice(y)) {
      PetscCall(Impl<PetscScalar>::DeviceWrite(y, &sd));
      PetscCall(Launch(x, "dfocca_widen", 1, dd, sd));
    } else {
      PetscScalar *a;

      PetscCallCXX(values.resize(2 * n));
      PetscCall(PetscLogEventBegin(VEC_OccaCopyToHost, x, 0, 0, 0));
      if (n) PetscCallCXX(dd.copyTo(values.data(), 2 * n));
      PetscCall(PetscLogGpuToCpu(2 * n * sizeof(float)));
      PetscCall(PetscLogEventEnd(VEC_OccaCopyToHost, x, 0, 0, 0));
      PetscCall(VecGetArrayWrite(y, &a));
      for (PetscInt i = 0; i < n; ++i) a[i] = (PetscScalar)values[2 * i] + (PetscScalar)values[2 * i + 1];
      PetscCall(VecRestoreArrayWrite(y, &a));
    }
  } else {
    PetscCheck(IsDF(y) && x->precision == PETSC_SCALAR_PRECISION, PetscObjectComm((PetscObject)x), PETSC_ERR_SUP, "A vector of type %s is cast to one of type %s", ((PetscObject)x)->type_name, ((PetscObject)y)->type_name);
    PetscCall(Memory(y, &dd));
    if (has_double && Impl<PetscScalar>::AllOnDevice(x)) {
      PetscCall(Impl<PetscScalar>::DeviceRead(x, &sd));
      PetscCall(Launch(y, "dfocca_narrow", 1, sd, dd));
    } else {
      const PetscScalar *a;

      PetscCallCXX(values.resize(2 * n));
      PetscCall(VecGetArrayRead(x, &a));
      for (PetscInt i = 0; i < n; ++i) Split(a[i], &values[2 * i], &values[2 * i + 1]);
      PetscCall(VecRestoreArrayRead(x, &a));
      PetscCall(PetscLogEventBegin(VEC_OccaCopyToDevice, y, 0, 0, 0));
      if (n) PetscCallCXX(dd.copyFrom(values.data(), 2 * n));
      PetscCall(PetscLogCpuToGpu(2 * n * sizeof(float)));
      PetscCall(PetscLogEventEnd(VEC_OccaCopyToDevice, y, 0, 0, 0));
    }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace

PetscBool Petsc::vec::occa::VecOccaDFIs_Private(Vec v)
{
  return IsDF(v) ? PETSC_TRUE : PETSC_FALSE;
}

PetscErrorCode Petsc::vec::occa::VecOccaDFGetMemory_Private(Vec v, ::occa::memory *m)
{
  PetscFunctionBegin;
  PetscCall(Memory(v, m));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
   VECSEQOCCADF - VECSEQOCCADF = "seqoccadf" - A sequential vector whose values are double-float pairs in OCCA memory

   Options Database Key:
.  -vec_type seqoccadf - sets the vector type to `VECSEQOCCADF` during a call to `VecSetFromOptions()`

   Level: developer

   Notes:
   Each value is the unevaluated sum of two `float`s (hi + lo), about 48 significand bits, with the exponent range of
   `float`. The arithmetic uses only `float` operations, so the kernels run on devices without double precision.
   `VecGetPrecision()` gives `PETSC_PRECISION_DOUBLEFLOAT`.

   The vector has `VecSet()`, `VecScale()`, `VecCopy()`, `VecSwap()`, `VecAXPY()`, `VecAYPX()`, `VecAXPBY()`,
   `VecWAXPY()`, `VecPointwiseMult()`, `VecDot()` and `VecNorm()`. It has no array of `PetscScalar`: its values reach
   other vectors through `VecCopyCast()`, and a `MATSHELL` acts on its memory (`VecOccaGetMemory()`), 2n `float`s with
   the pair of entry i at 2i and 2i + 1.

   This is a prototype: a sequential type only, without the operations GMRES and other Krylov methods need beyond CG.

.seealso: [](ch_vectors), `VECSEQOCCA`, `VECSEQOCCASINGLE`, `VecCopyCast()`, `VecGetPrecision()`
M*/
PETSC_EXTERN PetscErrorCode VecCreate_SeqOccaDF(Vec v)
{
  PetscMPIInt    size;
  struct _VecOps base;

  PetscFunctionBegin;
  PetscCheck(!PetscDefined(USE_COMPLEX), PetscObjectComm((PetscObject)v), PETSC_ERR_SUP, "VECSEQOCCADF supports real scalars only");
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)v), &size));
  PetscCheck(size <= 1, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Cannot create VECSEQOCCADF on more than one process");
  PetscCall(VecOccaInitializePackage_Private());
  PetscCall(VecCreate_Seq_Private(v, NULL));
  PetscCall(PetscObjectChangeTypeName((PetscObject)v, VECSEQOCCADF));
  // keep the VECSEQ operations that touch no values; every other one is the device's or absent
  base = *v->ops;
  PetscCall(PetscMemzero(v->ops, sizeof(struct _VecOps)));
#define VECOCCADF_KEEP_BASE_(op, kind) \
  if (VECOCCADF_IS_BASE_##kind) v->ops->op = base.op;
#define VECOCCADF_IS_BASE_BASE       1
#define VECOCCADF_IS_BASE_DEVICE     0
#define VECOCCADF_IS_BASE_MEMORY     0
#define VECOCCADF_IS_BASE_HOST_READ  0
#define VECOCCADF_IS_BASE_HOST_WRITE 0
  VECOCCA_OPS(VECOCCADF_KEEP_BASE_)
#undef VECOCCADF_KEEP_BASE_
  v->ops->duplicate     = VecDuplicate_SeqOccaDF;
  v->ops->duplicatevecs = VecDuplicateVecs_Default;
  v->ops->destroy       = VecDestroy_SeqOccaDF;
  v->ops->set           = VecSet_SeqOccaDF;
  v->ops->scale         = VecScale_SeqOccaDF;
  v->ops->copy          = VecCopy_SeqOccaDF;
  v->ops->swap          = VecSwap_SeqOccaDF;
  v->ops->axpy          = VecAXPY_SeqOccaDF;
  v->ops->aypx          = VecAYPX_SeqOccaDF;
  v->ops->axpby         = VecAXPBY_SeqOccaDF;
  v->ops->waxpy         = VecWAXPY_SeqOccaDF;
  v->ops->pointwisemult = VecPointwiseMult_SeqOccaDF;
  v->ops->dot           = VecDot_SeqOccaDF;
  v->ops->tdot          = VecDot_SeqOccaDF;
  v->ops->dot_local     = VecDot_SeqOccaDF;
  v->ops->tdot_local    = VecDot_SeqOccaDF;
  v->ops->norm          = VecNorm_SeqOccaDF;
  v->ops->norm_local    = VecNorm_SeqOccaDF;
  PetscCallCXX(v->spptr = new Vec_OccaDF());
  v->offloadmask = PETSC_OFFLOAD_UNALLOCATED;
  v->petscnative = PETSC_FALSE;
  v->precision   = PETSC_PRECISION_DOUBLEFLOAT;
  PetscCall(PetscObjectComposeFunction((PetscObject)v, "VecCopyCast_C", VecCopyCast_SeqOccaDF));
  PetscFunctionReturn(PETSC_SUCCESS);
}
