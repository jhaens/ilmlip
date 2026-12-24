// ilmlip on the CPU: energy, forces and virial of one structure per call.
//
// The torch model's descriptor and readout by hand, forward and backward, over a Verlet candidate
// list (every pair within rcut + skin, both directions).  One call runs these stages over chunks
// of atoms (OpenMP):
//   PRE    candidates inside rcut, ZBL, layer 0's density and products, the next message
//   MID    layers 1 .. L-2 from the neighbours' messages (L > 2 only)
//   LAST   the last layer's density and products, the features, the readout MLP forward and backward,
//          back through the last layer's bonds
//   BACK   layers L-2 .. 0: an atom's message gradient gathered from the chunks, back to its bonds
//   FORCE  forces from dE/d(bond) of an atom's bonds and of their reverses; virial
//
// Bounds (model.py): each layer's bond sums are gated by one factor per atom (PRE, MID, LAST; BACK takes the
// factor's derivative, and layer 0's also through the back-flow), the features may be squashed before the
// readout, and the learned energy is switched off by the atom's ZBL energy (FILTER, LAST).
//
// Layer 0 is summed per neighbour species, so a bond costs one outer product.  An atom's bonds add
// to their neighbours' message gradients in rows of the chunk's own (its halo), so threads never
// write to the same rows.  Bond vectors are formed in double precision; forces and virial
// accumulate in double.
//
// A layer's products work on Blocks (layer 0: one per channel group of a tapered model).  Radial
// weights per ordered pair of species (FiLM, back-flow) are tables made when a structure first has
// the pair, not for all S^2 pairs at load.
//
// Built by ilmlip/cpu.py with g++ -O3 -march=native -fopenmp (GCC >= 8).

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __AVX__
#include <immintrin.h>
#endif

namespace {

// SIMD vectors of 64 (AVX-512) or 32 bytes, and halves of them (AVX-512 only: rows of few channels).  u is the
// same vector at an element's alignment, for loads and stores anywhere.
// GCC 8 copies 32 bytes through the stack in two halves, so each load waits for its store.
typedef float V8f __attribute__((vector_size(32)));
typedef double V4d __attribute__((vector_size(32)));
template <typename V> struct Lanes;
template <> struct Lanes<V8f> {
  typedef float T;
  typedef float u __attribute__((vector_size(32), aligned(4), may_alias));
  static constexpr int N = 8;
};
template <> struct Lanes<V4d> {
  typedef double T;
  typedef double u __attribute__((vector_size(32), aligned(8), may_alias));
  static constexpr int N = 4;
};
template <typename T> struct Simd;
#ifdef __AVX512F__
typedef float V16f __attribute__((vector_size(64)));
typedef double V8d __attribute__((vector_size(64)));
template <> struct Lanes<V16f> {
  typedef float T;
  typedef float u __attribute__((vector_size(64), aligned(4), may_alias));
  static constexpr int N = 16;
};
template <> struct Lanes<V8d> {
  typedef double T;
  typedef double u __attribute__((vector_size(64), aligned(8), may_alias));
  static constexpr int N = 8;
};
template <> struct Simd<float> {
  typedef V16f v;
  typedef V8f h;
};
template <> struct Simd<double> {
  typedef V8d v;
  typedef V4d h;
};
constexpr int VREGS = 32;
#else
template <> struct Simd<float> {
  typedef V8f v;
  typedef V8f h;
};
template <> struct Simd<double> {
  typedef V4d v;
  typedef V4d h;
};
#ifdef __wasm__
constexpr int VREGS = 8;                           // 16 registers of 16 bytes
#else
constexpr int VREGS = 16;
#endif
#endif
#define INLINE inline __attribute__((always_inline))

template <typename V> INLINE V ld(const typename Lanes<V>::T* p) {
  return *reinterpret_cast<const typename Lanes<V>::u*>(p);
}
template <typename V> INLINE void st(typename Lanes<V>::T* p, V x) {
  *reinterpret_cast<typename Lanes<V>::u*>(p) = x;
}
template <typename V> INLINE V splat(typename Lanes<V>::T s) { return s - V{}; }  // s + 0 is not s for s = -0: an addition
template <typename V> INLINE void inc(typename Lanes<V>::T* p, V x) { st<V>(p, ld<V>(p) + x); }

// horizontal sums, as a tree
#ifdef __AVX__
INLINE float hsum(V8f x) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}
INLINE double hsum(V4d x) {
  __m128d s = _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
  return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}
#else
template <typename V> INLINE typename Lanes<V>::T hsum(V x) {
  constexpr int N = Lanes<V>::N;
  typename Lanes<V>::T s[N];
  for (int k = 0; k < N; ++k) s[k] = x[k];
  for (int m = N / 2; m > 0; m /= 2)
    for (int k = 0; k < m; ++k) s[k] += s[k + m];
  return s[0];
}
#endif
#ifdef __AVX512F__
INLINE V8f fold(V16f x) {
  return _mm256_add_ps(_mm512_castps512_ps256(x), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(x), 1)));
}
INLINE V4d fold(V8d x) { return _mm256_add_pd(_mm512_castpd512_pd256(x), _mm512_extractf64x4_pd(x, 1)); }
INLINE float hsum(V16f x) { return hsum(fold(x)); }
INLINE double hsum(V8d x) { return hsum(fold(x)); }
#endif
// out[k] = the sum of x[k], k < n
#ifdef __AVX__
INLINE V8f fold(V8f x) { return x; }
INLINE V4d fold(V4d x) { return x; }
INLINE void hsum4(V8f a, V8f b, V8f c, V8f d, float* out) {
  const __m256 s = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d));
  _mm_storeu_ps(out, _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1)));
}
INLINE void hsum4(V4d a, V4d b, V4d c, V4d d, double* out) {
  const __m256d x = _mm256_hadd_pd(a, b), y = _mm256_hadd_pd(c, d);
  _mm256_storeu_pd(out, _mm256_add_pd(_mm256_permute2f128_pd(x, y, 0x20), _mm256_permute2f128_pd(x, y, 0x31)));
}
template <typename V> INLINE void hsums(const V* x, int n, typename Lanes<V>::T* out) {
  int k = 0;
  for (; k + 4 <= n; k += 4) hsum4(fold(x[k]), fold(x[k + 1]), fold(x[k + 2]), fold(x[k + 3]), out + k);
  for (; k < n; ++k) out[k] = hsum(x[k]);
}
#else
template <typename V> INLINE void hsums(const V* x, int n, typename Lanes<V>::T* out) {
  for (int k = 0; k < n; ++k) out[k] = hsum(x[k]);
}
#endif

template <typename V> INLINE V vsqrt(V x) {
  for (int k = 0; k < Lanes<V>::N; ++k) x[k] = std::sqrt(x[k]);
  return x;
}
#ifdef __AVX__
template <> INLINE V8f vsqrt(V8f x) { return _mm256_sqrt_ps(x); }
template <> INLINE V4d vsqrt(V4d x) { return _mm256_sqrt_pd(x); }
#endif
#ifdef __AVX512F__
template <> INLINE V16f vsqrt(V16f x) { return _mm512_sqrt_ps(x); }
template <> INLINE V8d vsqrt(V8d x) { return _mm512_sqrt_pd(x); }
#endif

inline int64_t round_up(int64_t n, int64_t m) { return (n + m - 1) / m * m; }

// exp, float: Cephes' expf (range reduction by ln 2, degree-6 polynomial), < 2 ulp
template <typename V, typename VI> INLINE V vexpf(V x) {
  const V hi = splat<V>(88.3762626647949f), lo = splat<V>(-87.3365447504f);
  x = x < hi ? x : hi;
  x = x > lo ? x : lo;
  const float magic = 12582912.0f;                 // 1.5 * 2^23: rounds to an integer
  V t = x * 1.44269504088896341f + magic;
  V n = t - magic;
  V r = x - n * 0.693359375f;
  r = r - n * -2.12194440e-4f;
  V p = splat<V>(1.9875691500E-4f);
  p = p * r + 1.3981999507E-3f;
  p = p * r + 8.3334519073E-3f;
  p = p * r + 4.1665795894E-2f;
  p = p * r + 1.6666665459E-1f;
  p = p * r + 5.0000001201E-1f;
  V y = p * (r * r) + r + 1.0f;
  VI bits = ((VI)t - 0x4B400000 + 127) << 23;      // 2^n
  return y * (V)bits;
}
typedef int32_t V8i __attribute__((vector_size(32)));
INLINE V8f vexp(V8f x) { return vexpf<V8f, V8i>(x); }
#ifdef __AVX512F__
typedef int32_t V16i __attribute__((vector_size(64)));
INLINE V16f vexp(V16f x) { return vexpf<V16f, V16i>(x); }
#endif
template <typename V> INLINE V vexpd(V x) {
  for (int k = 0; k < Lanes<V>::N; ++k) x[k] = std::exp(x[k]);
  return x;
}
INLINE V4d vexp(V4d x) { return vexpd(x); }
#ifdef __AVX512F__
INLINE V8d vexp(V8d x) { return vexpd(x); }
#endif

// the sum of a[k] b[k] in double precision (n: a multiple of 4 or 8 is fastest)
inline double dot(const float* a, const float* b, size_t n) {
  double s = 0.0;
  size_t k = 0;
#ifdef __AVX512F__
  __m512d x = _mm512_setzero_pd(), y = x;
  for (; k + 16 <= n; k += 16) {
    x = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(a + k)), _mm512_cvtps_pd(_mm256_loadu_ps(b + k)), x);
    y = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(a + k + 8)), _mm512_cvtps_pd(_mm256_loadu_ps(b + k + 8)), y);
  }
  s = hsum(V8d(_mm512_add_pd(x, y)));
#elif defined(__AVX__)
  __m256d x = _mm256_setzero_pd(), y = x;
  for (; k + 8 <= n; k += 8) {
    x = _mm256_add_pd(x, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + k)), _mm256_cvtps_pd(_mm_loadu_ps(b + k))));
    y = _mm256_add_pd(y, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + k + 4)), _mm256_cvtps_pd(_mm_loadu_ps(b + k + 4))));
  }
  s = hsum(V4d(_mm256_add_pd(x, y)));
#endif
  for (; k < n; ++k) s += double(a[k]) * double(b[k]);
  return s;
}
inline double dot(const double* a, const double* b, size_t n) {
  constexpr int N = Lanes<Simd<double>::v>::N;
  using V = Simd<double>::v;
  V x{}, y{};
  size_t k = 0;
  for (; k + 2 * N <= n; k += 2 * N) {
    x += ld<V>(a + k) * ld<V>(b + k);
    y += ld<V>(a + k + N) * ld<V>(b + k + N);
  }
  double s = hsum(V(x + y));
  for (; k < n; ++k) s += a[k] * b[k];
  return s;
}

// Small matrix products, C[m][:] (+)= sum_k a_m[k] B[k][:], C and B rows of NV vectors, the sums in registers.
// The rows of A are given one by one (ROWS) or are neighbours in memory, a_m[k] = a[k as + m] (COLS).
// Few sums are split into U parts, added up at the end (the latency of an addition).
enum Mode { ROWS, COLS };
template <typename V, int M, int NV, Mode MD>
void small_kernel(int K, const typename Lanes<V>::T* const* ar, int64_t as, const typename Lanes<V>::T* B, int64_t bs,
                  typename Lanes<V>::T* const* cr, bool add) {
  using T = typename Lanes<V>::T;
  constexpr int N = Lanes<V>::N, U = M * NV <= 2 ? 4 : M * NV <= 4 ? 2 : 1;
  V acc[U][M][NV];
#pragma GCC unroll 4
  for (int u = 0; u < U; ++u)
#pragma GCC unroll 16
    for (int m = 0; m < M; ++m)
#pragma GCC unroll 4
      for (int n = 0; n < NV; ++n) acc[u][m][n] = V{};
  const T* a[M];
#pragma GCC unroll 16
  for (int m = 0; m < M; ++m) a[m] = MD == ROWS ? ar[m] : nullptr;
  const T* a0 = ar[0];
  auto step = [&](int u) __attribute__((always_inline)) {
    V b[NV];
#pragma GCC unroll 4
    for (int n = 0; n < NV; ++n) b[n] = ld<V>(B + n * N);
#pragma GCC unroll 16
    for (int m = 0; m < M; ++m) {
      const V s = splat<V>(MD == ROWS ? *a[m]++ : a0[m]);
#pragma GCC unroll 4
      for (int n = 0; n < NV; ++n) acc[u][m][n] += s * b[n];
    }
    B += bs;
    a0 += as;
  };
  int k = 0;
  for (; k + U <= K; k += U) {
#pragma GCC unroll 4
    for (int u = 0; u < U; ++u) step(u);
  }
  if (U > 1)
    for (; k < K; ++k) step(0);
#pragma GCC unroll 16
  for (int m = 0; m < M; ++m)
#pragma GCC unroll 4
    for (int n = 0; n < NV; ++n) {
      V s = acc[0][m][n];
      if (U == 2) s += acc[1 % U][m][n];
      if (U == 4) s = (s + acc[1 % U][m][n]) + (acc[2 % U][m][n] + acc[3 % U][m][n]);
      if (add) s += ld<V>(cr[m] + n * N);
      st<V>(cr[m] + n * N, s);
    }
}
constexpr int MAXM = VREGS == 32 ? 12 : VREGS == 16 ? 8 : 4;         // rows per call
constexpr int max_rows(int nv) {
  return VREGS == 32 ? (nv == 1 ? 12 : nv == 2 ? 8 : nv == 3 ? 7 : 6)
                     : VREGS == 16 ? (nv == 1 ? 8 : nv == 2 ? 5 : nv == 3 ? 4 : 3) : (nv == 1 ? 4 : nv == 2 ? 2 : 1);
}
template <typename V> struct Small {
  using T = typename Lanes<V>::T;
  typedef void (*Fn)(int, const T* const*, int64_t, const T*, int64_t, T* const*, bool);
  template <Mode MD> static Fn pick(int m, int nv) {
    switch (nv) {
      case 1: return rows<1, MD, 1>(m);
      case 2: return rows<2, MD, 1>(m);
      case 3: return rows<3, MD, 1>(m);
      default: return rows<4, MD, 1>(m);
    }
  }
  template <int NV, Mode MD, int M> static Fn rows(int m) {
    if constexpr (M < max_rows(NV))
      return m == M ? &small_kernel<V, M, NV, MD> : rows<NV, MD, M + 1>(m);
    else
      return &small_kernel<V, M, NV, MD>;
  }
  // M rows of nv vectors: a tile at a time.  COLS: ar[0] is the first row, the others follow in memory
  template <Mode MD>
  static void run(int M, int nv, int K, const T* const* ar, int64_t as, const T* B, int64_t bs, T* const* cr, bool add) {
    constexpr int N = Lanes<V>::N;
    for (int n0 = 0; n0 < nv; n0 += 4) {
      const int nn = std::min(4, nv - n0), mx = max_rows(nn), parts = (M + mx - 1) / mx;
      T* c[MAXM];
      for (int p = 0, m0 = 0; p < parts; ++p) {
        const int mm = (M - m0 + parts - p - 1) / (parts - p);
        for (int m = 0; m < mm; ++m) c[m] = cr[m0 + m] + n0 * N;
        const T* first = ar[0] + m0;
        pick<MD>(mm, nn)(K, MD == ROWS ? ar + m0 : &first, as, B + n0 * N, bs, c, add);
        m0 += mm;
      }
    }
  }
};

// compile-time vector counts: f(integral_constant<int, n>) for common n, 0 = any n
template <typename F> inline void dispatch(int n, F&& f) {
  switch (n) {
    case 1: f(std::integral_constant<int, 1>()); return;
    case 2: f(std::integral_constant<int, 2>()); return;
    case 3: f(std::integral_constant<int, 3>()); return;
    case 4: f(std::integral_constant<int, 4>()); return;
    case 5: f(std::integral_constant<int, 5>()); return;
    case 6: f(std::integral_constant<int, 6>()); return;
    default: f(std::integral_constant<int, 0>()); return;
  }
}
// f(integral_constant<int, i>) for 0 <= i < N
template <int N, int K = 0, typename F> INLINE void with_const(int i, F&& f) {
  if constexpr (K < N) {
    if (i == K)
      f(std::integral_constant<int, K>());
    else
      with_const<N, K + 1>(i, f);
  }
}
constexpr int LMAX_SH = 6;                         // largest degree of the harmonics
constexpr int MAXNV = 16;                          // vectors per channel row, any-size path
constexpr int MAXNL = LMAX_SH + 1;                 // radial degrees
constexpr int MAXG = 8;                            // reduction rows per weight group

// 64-byte aligned buffer
template <typename T> struct Buf {
  T* p = nullptr;
  size_t n = 0;
  Buf() = default;
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  Buf(Buf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
  Buf& operator=(Buf&& o) noexcept {
    std::swap(p, o.p);
    std::swap(n, o.n);
    return *this;
  }
  ~Buf() { std::free(p); }
  // at least m elements; the contents are not kept when it grows
  void reserve(size_t m) {
    if (m <= n && p) return;
    std::free(p);
    p = nullptr;
    n = 0;
    void* q = nullptr;
    if (posix_memalign(&q, 64, round_up(std::max<size_t>(m, 1) * sizeof(T), 64))) throw std::bad_alloc();
    p = static_cast<T*>(q);
    n = m;
  }
  void zeros(size_t m) {
    reserve(m);
    std::memset(p, 0, m * sizeof(T));
  }
  T* data() { return p; }
  const T* data() const { return p; }
  T& operator[](size_t i) { return p[i]; }
  const T& operator[](size_t i) const { return p[i]; }
};

// the packed model: an int64 stream and a float64 stream
struct Reader {
  const int64_t* I;
  int64_t nI, pi = 0;
  const double* D;
  int64_t nD, pd = 0;
  int64_t i() {
    if (pi >= nI) throw std::runtime_error("model: integer stream too short");
    return I[pi++];
  }
  int ii() { return static_cast<int>(i()); }
  double d() {
    if (pd >= nD) throw std::runtime_error("model: float stream too short");
    return D[pd++];
  }
  void tag(int64_t t) {
    if (i() != t) throw std::runtime_error("model: integer stream out of step at tag " + std::to_string(t));
  }
};

constexpr int64_t MAGIC = 0x67686370;              // "ghcp"
constexpr int64_t VERSION = 5;

// Load-time code, not vectorised: GCC 8's vectoriser hits an internal compiler error here.
#pragma GCC push_options
#pragma GCC optimize("no-tree-vectorize")
template <typename N> inline N cst(double v);
template <> inline double cst<double>(double v) { return v; }


// The real harmonics of model.angular for the unit vector (X, Y, Z), with any number type N
// that has +, - and * (here: polynomials, below): F_lm P_l^(|m|)(Z) Re/Im (X + iY)^|m|.
template <typename N>
inline void harmonics(int L, N X, N Yc, N Z, N* out) {
  N re[LMAX_SH + 1], im[LMAX_SH + 1];                 // (X + iY)^k
  re[0] = cst<N>(1.0);
  im[0] = cst<N>(0.0);
  for (int k = 1; k <= L; ++k) {
    re[k] = X * re[k - 1] - Yc * im[k - 1];
    im[k] = Yc * re[k - 1] + X * im[k - 1];
  }
  N d[LMAX_SH + 1][LMAX_SH + 1];                      // d[l][k]: k-th derivative of P_l at Z
  double odd = 1.0;                                    // (2k - 1)!!
  for (int k = 0; k <= L; ++k) {
    if (k > 0) odd *= 2.0 * k - 1.0;
    d[k][k] = cst<N>(odd);
    if (k < L) d[k + 1][k] = (2.0 * k + 1.0) * (Z * d[k][k]);
    for (int l = k + 2; l <= L; ++l)
      d[l][k] = (1.0 / (l - k)) * ((2.0 * l - 1.0) * (Z * d[l - 1][k]) - (l + k - 1.0) * d[l - 2][k]);
  }
  int lm = 0;
  for (int l = 0; l <= L; ++l)
    for (int m = -l; m <= l; ++m, ++lm) {
      const int k = m < 0 ? -m : m;
      double f = (2.0 * l + 1.0) * (m == 0 ? 1.0 : 2.0);
      for (int j = l - k + 1; j <= l + k; ++j) f /= j;    // (l - k)! / (l + k)!
      out[lm] = std::sqrt(f) * (d[l][k] * (m < 0 ? im[k] : re[k]));
    }
}

// The harmonics as polynomials in (x, y, z): the recurrences above run once on polynomials
// (dense over the monomials of degree <= LMAX_SH), at load time.
constexpr int NMONO = (LMAX_SH + 1) * (LMAX_SH + 2) * (LMAX_SH + 3) / 6;
struct Monomials {
  int n = 0;                                       // monomials of degree <= L, by degree
  int a[NMONO], b[NMONO], c[NMONO], parent[NMONO], axis[NMONO];
  int index[LMAX_SH + 1][LMAX_SH + 1][LMAX_SH + 1];
  explicit Monomials(int L) {
    for (int d = 0; d <= L; ++d)
      for (int i = d; i >= 0; --i)
        for (int j = d - i; j >= 0; --j) {
          const int k = d - i - j;
          a[n] = i;
          b[n] = j;
          c[n] = k;
          index[i][j][k] = n;
          // one power fewer of the first variable present: x, else y, else z
          if (d == 0) {
            parent[n] = -1;
            axis[n] = -1;
          } else if (i > 0) {
            parent[n] = index[i - 1][j][k];
            axis[n] = 0;
          } else if (j > 0) {
            parent[n] = index[i][j - 1][k];
            axis[n] = 1;
          } else {
            parent[n] = index[i][j][k - 1];
            axis[n] = 2;
          }
          ++n;
        }
  }
};
struct Poly {
  static const Monomials* M;                       // set while the tables are built
  double c[NMONO];
};
const Monomials* Poly::M = nullptr;
inline Poly poly_zero() {
  Poly p;
  std::fill(p.c, p.c + NMONO, 0.0);
  return p;
}
inline Poly operator*(Poly x, Poly y) {
  const Monomials& M = *Poly::M;
  Poly r = poly_zero();
  for (int i = 0; i < M.n; ++i) {
    if (x.c[i] == 0.0) continue;
    for (int j = 0; j < M.n; ++j) {
      if (y.c[j] == 0.0) continue;
      const int A = M.a[i] + M.a[j], B = M.b[i] + M.b[j], C = M.c[i] + M.c[j];
      if (A + B + C > LMAX_SH) throw std::runtime_error("harmonics: degree beyond the table");
      r.c[M.index[A][B][C]] += x.c[i] * y.c[j];
    }
  }
  return r;
}
inline Poly operator*(double s, Poly x) {
  for (double& v : x.c) v *= s;
  return x;
}
inline Poly operator+(Poly x, Poly y) {
  for (int i = 0; i < NMONO; ++i) x.c[i] += y.c[i];
  return x;
}
inline Poly operator-(Poly x, Poly y) {
  for (int i = 0; i < NMONO; ++i) x.c[i] -= y.c[i];
  return x;
}
template <> inline Poly cst<Poly>(double v) {
  Poly p = poly_zero();
  p.c[0] = v;
  return p;
}

#pragma GCC pop_options

// ZBL screened nuclear repulsion of a pair, taken to zero at rmax (model.repulsion)
inline void repulsion(double r, double zi, double zj, double rmax, double* e, double* de) {
  const double KE = 14.399645, A0 = 0.46850;
  const double C[4] = {0.18175, 0.50986, 0.28022, 0.02817};
  const double Dd[4] = {3.19980, 0.94229, 0.40290, 0.20162};
  const double u = r / rmax;
  if (u >= 1.0) {
    *e = *de = 0.0;
    return;
  }
  const double a = A0 / (std::pow(zi, 0.23) + std::pow(zj, 0.23));
  const double x = r / a;
  double phi = 0.0, dphi = 0.0;
  for (int k = 0; k < 4; ++k) {
    const double ex = C[k] * std::exp(-Dd[k] * x);
    phi += ex;
    dphi -= Dd[k] * ex;
  }
  dphi /= a;
  const double w = 1.0 - u;
  const double poly = 1.0 + u * (3.0 + u * (6.0 + u * (10.0 + u * (15.0 + 21.0 * u))));
  const double dpoly = 3.0 + u * (12.0 + u * (30.0 + u * (60.0 + u * 105.0)));
  const double env = w * w * w * poly;
  const double denv = (-3.0 * w * w * poly + w * w * w * dpoly) / rmax;
  const double k = KE * zi * zj;
  *e = k / r * phi * env;
  *de = k * (-phi * env / (r * r) + (dphi * env + phi * denv) / r);
}

template <typename T> struct Engine {
  using V = typename Simd<T>::v;                   // a vector, and half of one with AVX-512 (else the same)
  using H = typename Simd<T>::h;
  static constexpr int W = Lanes<V>::N, HN = Lanes<H>::N;
  static constexpr int MR = 6;                     // GEMM register block: MR rows x NR columns; WebAssembly has
  static constexpr int NR = VREGS == 8 ? W : 2 * W;  // 16 registers of 16 bytes: 12 sums + 2 more fit

  struct Term {                                    // P[o] += cg P[a] P[b]
    int a, b, o;
    T cg;
  };
  struct Use {                                     // row x is an input: gP[x] += cg gP[o] P[other]
    int o, other;
    T cg;
  };
  struct YTerm {                                   // A[o] += cg Y[lm] R[deg lm] I_j[r]
    int lm, r, o, deg;
    T cg;
  };
  // a product basis on C channels, with the radial weights of its density
  struct Block {
    int C = 0, Cp = 0, NV = 0, lo = 0;             // channels, padded, vectors per row, first channel
    bool half = false;                             // rows of one half vector
    int nbase = 0, nrows = 0, nl = 0;              // rows of A, rows of P, radial degrees
    std::vector<Term> terms;                       // sorted by output row
    std::vector<int> grp;                          // terms of one output row: [grp[g], grp[g + 1])
    std::vector<int> use_off;                      // per row: its uses [use_off[x], use_off[x + 1])
    std::vector<Use> uses;
    std::vector<int> frows;                        // rows of P read out
    int foff = 0;                                  // column of the first feature
    size_t aoff = 0, goff = 0;                     // its A and feature gradients, per-atom rows
  };
  struct Layer {
    std::vector<Block> B;                          // layer 0: one per channel group; later: one
    size_t asz = 0, gsz = 0;                       // per atom: A of every block, feature gradients
    // messages (t >= 1)
    int nI = 0;
    bool bf = false;                               // without the reverse bond's order-1 object
    // the reduction I[to[m]][:] = sum over sources and channels of P[from[m]][c] W[c][:], every source of the same
    // message rows in one product: their channels side by side as K columns
    struct Source {
      int blk, col, from[MAXG];                    // block of layer t-1, first column, its row for every m
    };
    struct Reduce {
      int M = 0, K = 0, Kp = 0, to[MAXG];          // message rows, columns, padded; the rows
      size_t cat = 0;                              // its columns' place in the scratch, [M][Kp + W]
      std::vector<Source> src;                     // by block
      Buf<T> Wf, Wb;                               // [K][Cp], [C][Kp]
    };
    std::vector<Reduce> red;
    size_t catsz = 0;
    std::vector<YTerm> yt;                         // sorted by output row
  };
  // the last layer read out by its scalars, Gram matrices and a low-rank bispectrum
  struct Gram {
    int r = 0, rb = 0, rp = 0, npair = 0;
    bool half = false;                             // rows of rp: a half vector
    std::vector<std::vector<int>> rows;            // per degree: rows of A, [function][m]
    int wp = 0;                                    // r + rb, padded
    std::vector<Buf<T>> Wf, Wb;                    // per degree, both projections: [f][c][wp], [k][f][Cp], k < r + rb
    std::vector<size_t> poff;                      // per degree: its rows of projections
    size_t psz = 0;
    Block bis;                                     // products of the rank-rb projections
    int foff = 0;
  };
  struct Dense {
    int nin = 0, nout = 0, nout_p = 0, nin_p = 0;
    Buf<T> Wf;                                     // forward panels: [nout_p/NR][nin][NR]
    Buf<T> Wb;                                     // backward panels: [nin_p/NR][nout][NR]
    Buf<T> bias;                                   // [species][nout_p] for layer 0, else [nout_p]
  };

  // model
  int S = 0, L = 0, lmax = 0, lmax_feat = 0, n_lm = 0, n_lm_feat = 0, nb = 0, nbp = 0, cheb_p = 5;
  double rcut = 0, scale = 1, zbl_factor = 0;
  bool zbl = false, nb_half = false;               // nb_half: rows of nbp are half vectors
  // bounds: B1 gate of every layer's bond sum by one factor per atom, B2 squash of the whitened features,
  // B3 core switch of the learned energy by the atom's ZBL energy
  bool gate = false, squash = false, core = false;
  double tau = 0, zc = 0;
  std::vector<double> gate_c, gate_s2, gate_n;     // per layer: a0 / sigma, (sigma kappa)^2, size of the bond sum
  double gate_k2 = 0;                              // (a0 kappa)^2
  std::vector<T> fmean, fstd;                      // the features' mean and spread, in the engine's order
  std::vector<double> e0, zbl_z, zbl_rcov, zbl_rmax;  // zbl_rmax: per pair of species
  std::vector<double> vc_scale, vc_rc2;
  std::vector<int> deg;
  // harmonics as polynomials: monomial recipe, then per lm (and per lm and axis) its terms
  int n_mono = 0;
  std::vector<int> mono_parent, mono_axis;
  std::vector<int> sh_off, sh_idx, dsh_off, dsh_idx;
  std::vector<double> sh_c, dsh_c;
  std::vector<Layer> lay;
  Gram gram;
  std::vector<Dense> mlp;
  Buf<T> head;                                     // [species][H_p]
  int F = 0, F_ld = 0;                             // features, row stride of x
  int Hlast = 0;
  // radial weights per ordered pair (key centre * S + neighbour), built when a structure first
  // has the pair: F_l = (W_l (1 + gamma) + W^beta_l beta) chem0[neighbour]; layer 0's blocks and
  // the message layers take channels of F_l, the back-flow F_l M_l
  int nbf = 0;                                     // degrees of the back-flow
  std::vector<int> chan, chan_off;                 // layer 0's channels per degree, offsets in a film row
  std::vector<std::vector<double>> pW, pWb, pMix;  // W_l [q][c], W^beta_l [q][c], M_l [c][n]
  std::vector<double> pchem0, pfilm;               // [S][chan_0], [S * S][2 sum chan]
  size_t psz = 0;                                  // a pair table's size
  // its parts: layer 0, per degree all channels, [q][chanp[l]] at p0C[l] and [c][nbp] at p0Q[l]; the message layers,
  // [q][nl + nbf][Cp] at pM: R_l[:] = sum_q g_q tab[q][l][:] and behind it the back-flow of the reverse pair,
  // Q_l[:] = sum_q g_q tab[q][nl + l][:]
  std::vector<int> chanp;
  std::vector<size_t> p0C, p0Q;
  size_t pM = 0;
  std::vector<Buf<T>> ptabs;

  // per-call storage (kept between calls)
  struct Chunk {                                   // atoms i0 .. i1: the unit of the schedule and of the readout
    int i0 = 0, i1 = 0;
    int64_t geo = 0, ld = 0;                       // its bonds' rows (chunk_geometry): start, row stride
    int64_t halo = 0;                              // its first halo row
    std::vector<int32_t> atoms;                    // the halo: the neighbours of its atoms, by their chunk,
    std::vector<std::array<int, 3>> to;            // (that chunk, first row, rows)
  };
  std::vector<Chunk> chunks;
  std::vector<std::vector<std::array<int, 3>>> from;  // per chunk, the halo rows of its atoms: (chunk, first, rows)
  std::vector<Buf<T>> Abuf, Ibuf, gfeat;           // per layer, per atom
  Buf<int32_t> nact, boff, nseg;                   // per atom: bonds, the first one in its chunk, neighbour species
  Buf<int32_t> act, nbr, bslot;                    // per bond (at the atom's candidates): candidate, neighbour, halo row
  Buf<int32_t> seg_sp, seg_end;                    // per atom's neighbour species (there too): species, end of its bonds
  Buf<T> dvec;                                     // dE/d(bond vector), 3 per candidate
  Buf<double> eat;
  Buf<T> fgate;                                    // gate factor of every layer and atom, [layer][atom]
  Buf<double> core_c, core_dc;                     // the core switch of an atom's ZBL energy and its derivative
  Buf<T> geo;                                      // the chunks' bonds
  // halo rows: dE/d(message) of a chunk's neighbours by its bonds, and in the column after it dE/d(their layer 0
  // gate factor) at fixed bond sums (the back-flow)
  Buf<T> hal[2];
  size_t hstride = 0;
  struct Work {                                    // one thread's scratch
    Buf<T> x, gx, P, gP, gI, gAt, blockA;
    Buf<T> dx, gA0;                                // d(squash)/d(feature); layer 0's gA before its gate
    std::vector<Buf<T>> z, a, s, g;
    Buf<T> ga, G, dG, er;                          // layer 0: g per bond; per neighbour species; dE/dr and dE/dY
    Buf<T> R, dR, Ie, M, der, tq, sy, fj, gf;      // a message layer's bonds (density, density_back)
    Buf<T> cat, Al;                                // columns of the reductions; layer 0's channels of a degree
    Buf<T> Pg, Gs, Pb, gPb, tri, gin, gout;        // Gram readout
    std::vector<T*> rows, hp;
    std::vector<const T*> msg;
    std::vector<double> r2;                        // FILTER: distances, candidates, counts; the halo's numbering
    std::vector<int32_t> tmp, count, stamp, slot, list;
    int32_t epoch = 0;
  };
  std::vector<Work> work;
  std::vector<std::atomic<int>> taken;             // next chunk of each thread's share, per stage, a cache line each
  int MB = 48;                                     // atoms per readout block (multiple of MR)
  int mb_max = 48;
  // seconds per stage, summed over calls (thread 0's view): PRE MID LAST BACK FORCE, readout
  double timers[6] = {0, 0, 0, 0, 0, 0};

  void read_block(Reader& rd, Block& K) {
    K.C = rd.ii();
    K.lo = rd.ii();
    K.nbase = rd.ii();
    K.nrows = rd.ii();
    K.nl = rd.ii();
    const int nterms = rd.ii(), nfrows = rd.ii();
    K.half = K.C <= HN && HN < W;
    K.Cp = int(round_up(K.C, K.half ? HN : W));
    K.NV = K.half ? 1 : K.Cp / W;
    if (K.C < 1 || K.lo < 0 || K.nbase < 1 || K.nrows < K.nbase || K.nl < 0 || nterms < 0 || nfrows < 0)
      throw std::runtime_error("model: bad block sizes");
    if (K.NV > MAXNV || K.nl > MAXNL) throw std::runtime_error("model: too many channels");
    K.terms.resize(nterms);
    for (auto& tm : K.terms) {
      tm.a = rd.ii();
      tm.b = rd.ii();
      tm.o = rd.ii();
      tm.cg = T(rd.d());
      if (tm.a < 0 || tm.b < 0 || tm.a >= tm.o || tm.b >= tm.o || tm.o >= K.nrows || tm.o < K.nbase)
        throw std::runtime_error("model: bad product term");
    }
    std::stable_sort(K.terms.begin(), K.terms.end(), [](const Term& x, const Term& y) { return x.o < y.o; });
    for (int k = 0; k < nterms; ++k)
      if (k == 0 || K.terms[k].o != K.terms[k - 1].o) K.grp.push_back(k);
    K.grp.push_back(nterms);
    // uses of each row as an input, for the backward (a symmetric term twice)
    std::vector<std::vector<Use>> by(K.nrows);
    for (const Term& tm : K.terms) {
      by[tm.a].push_back({tm.o, tm.b, tm.cg});
      by[tm.b].push_back({tm.o, tm.a, tm.cg});
    }
    K.use_off.push_back(0);
    for (auto& u : by) {
      K.uses.insert(K.uses.end(), u.begin(), u.end());
      K.use_off.push_back(int(K.uses.size()));
    }
    K.frows.resize(nfrows);
    for (auto& f : K.frows) {
      f = rd.ii();
      if (f < 0 || f >= K.nrows) throw std::runtime_error("model: bad feature row");
    }
  }

  void read_messages(Reader& rd, Layer& Ly, const Layer& Pv) {
    const Block& K = Ly.B[0];
    Ly.nI = rd.ii();
    const int nred = rd.ii(), nyt = rd.ii();
    if (Ly.nI < 1 || nred < 0 || nyt < 0) throw std::runtime_error("model: bad message sizes");
    struct Row {
      int b, from, to;
      size_t w;
    };
    std::vector<Row> rows(nred);
    std::vector<double> wts;
    for (int f = 0; f < nred; ++f) {
      Row& r = rows[f];
      r.b = rd.ii();
      r.from = rd.ii();
      r.to = rd.ii();
      r.w = wts.size();
      if (r.b < 0 || r.b >= int(Pv.B.size()) || (f && r.b < rows[f - 1].b) || r.from < 0 || r.from >= Pv.B[r.b].nrows ||
          r.to < 0 || r.to >= Ly.nI)
        throw std::runtime_error("model: bad reduction row");
      for (int k = 0; k < Pv.B[r.b].C * K.C; ++k) wts.push_back(rd.d());
    }
    // rows of one source block with the same weights (parity, l, path; M differs) form a source
    std::vector<std::vector<Row>> groups;
    for (const Row& r : rows) {
      const size_t wsz = size_t(Pv.B[r.b].C) * K.C;
      auto same = [&](const std::vector<Row>& g) {
        return g[0].b == r.b && g.size() < size_t(MAXG) &&
               std::equal(wts.begin() + r.w, wts.begin() + r.w + wsz, wts.begin() + g[0].w) &&
               std::none_of(g.begin(), g.end(), [&](const Row& x) { return x.to == r.to; });
      };
      auto g = std::find_if(groups.begin(), groups.end(), same);
      if (g == groups.end())
        groups.push_back({r});
      else
        g->push_back(r);
    }
    std::vector<std::vector<size_t>> cols;         // per product, where each source's weights are
    for (auto& g : groups) {
      std::sort(g.begin(), g.end(), [](const Row& x, const Row& y) { return x.to < y.to; });
      auto fits = [&](const typename Layer::Reduce& R) {
        if (R.M != int(g.size())) return false;
        for (int m = 0; m < R.M; ++m)
          if (R.to[m] != g[m].to) return false;
        return true;
      };
      size_t k = 0;
      while (k < Ly.red.size() && !fits(Ly.red[k])) ++k;
      if (k == Ly.red.size()) {
        Ly.red.emplace_back();
        cols.emplace_back();
        Ly.red[k].M = int(g.size());
        for (size_t m = 0; m < g.size(); ++m) Ly.red[k].to[m] = g[m].to;
      }
      typename Layer::Source src;
      src.blk = g[0].b;
      src.col = Ly.red[k].K;
      for (size_t m = 0; m < g.size(); ++m) src.from[m] = g[m].from;
      Ly.red[k].K += Pv.B[src.blk].C;
      Ly.red[k].src.push_back(src);
      cols[k].push_back(g[0].w);
    }
    for (size_t k = 0; k < Ly.red.size(); ++k) {
      typename Layer::Reduce& R = Ly.red[k];
      R.Kp = int(round_up(R.K, W));
      R.cat = Ly.catsz;
      Ly.catsz += size_t(R.M) * (R.Kp + W);
      R.Wf.zeros(size_t(R.K) * K.Cp);
      R.Wb.zeros(size_t(K.C) * R.Kp);
      for (size_t q = 0; q < R.src.size(); ++q)
        for (int c = 0; c < Pv.B[R.src[q].blk].C; ++c)
          for (int n = 0; n < K.C; ++n)
            R.Wf[size_t(R.src[q].col + c) * K.Cp + n] = R.Wb[size_t(n) * R.Kp + R.src[q].col + c] =
                T(wts[cols[k][q] + size_t(c) * K.C + n]);
    }
    Ly.yt.resize(nyt);
    for (auto& y : Ly.yt) {
      y.lm = rd.ii();
      y.r = rd.ii();
      y.o = rd.ii();
      y.cg = T(rd.d());
      if (y.lm < 0 || y.lm >= n_lm_feat || y.r < 0 || y.r >= Ly.nI || y.o < 0 || y.o >= K.nbase)
        throw std::runtime_error("model: bad edge coupling term");
      y.deg = deg[y.lm];
    }
    std::stable_sort(Ly.yt.begin(), Ly.yt.end(), [](const YTerm& x, const YTerm& y) { return x.o < y.o; });
  }

  void read_gram(Reader& rd) {
    rd.tag(1400);
    const Block& K = lay[L - 1].B[0];
    Gram& g = gram;
    g.r = rd.ii();
    g.rb = rd.ii();
    if (g.r < 1 || g.rb < 1 || K.nrows != K.nbase) throw std::runtime_error("model: bad Gram readout");
    g.half = g.r <= HN && HN < W;
    g.wp = int(round_up(g.r + g.rb, W));
    g.rp = int(round_up(g.r, g.half ? HN : W));
    if (g.rp > K.Cp) throw std::runtime_error("model: Gram rank above the channels");
    std::vector<std::vector<double>> Gd(lmax_feat + 1), Bd(lmax_feat + 1);
    for (int l = 0; l <= lmax_feat; ++l) {
      const int nf = rd.ii();
      g.rows.emplace_back(size_t(nf) * (2 * l + 1));
      for (auto& x : g.rows.back()) {
        x = rd.ii();
        if (x < 0 || x >= K.nbase) throw std::runtime_error("model: bad Gram row");
      }
      for (int k = 0; k < nf * K.C * g.r; ++k) Gd[l].push_back(rd.d());
      for (int k = 0; k < nf * K.C * g.rb; ++k) Bd[l].push_back(rd.d());
    }
    read_block(rd, g.bis);
    const Block& Bk = g.bis;
    if (Bk.C != g.rb || Bk.nbase != n_lm_feat || Bk.nl) throw std::runtime_error("model: bad bispectrum");
    for (int l = 0; l <= lmax_feat; ++l) {
      const int nf = int(g.rows[l].size()) / (2 * l + 1);
      g.Wf.emplace_back();
      g.Wb.emplace_back();
      g.Wf[l].zeros(std::max<size_t>(size_t(nf) * K.C * g.wp, 1));
      g.Wb[l].zeros(std::max<size_t>(size_t(nf) * (g.r + g.rb) * K.Cp, 1));
      for (int f = 0; f < nf; ++f)
        for (int c = 0; c < K.C; ++c) {
          auto put = [&](int k, double w) {
            g.Wf[l][(size_t(f) * K.C + c) * g.wp + k] = g.Wb[l][(size_t(k) * nf + f) * K.Cp + c] = T(w);
          };
          for (int k = 0; k < g.r; ++k) put(k, Gd[l][(size_t(f) * K.C + c) * g.r + k]);
          for (int k = 0; k < g.rb; ++k) put(g.r + k, Bd[l][(size_t(f) * K.C + c) * g.rb + k]);
        }
      g.poff.push_back(g.psz);
      g.psz += size_t(2 * l + 1) * g.rp;
    }
    g.npair = g.r * (g.r + 1) / 2;
  }

  void read_pairs(Reader& rd) {
    rd.tag(1500);
    nbf = rd.ii();
    const int Cm = lay[1].B[0].C;
    if (nbf < 1 || nbf > lmax_feat + 1 || lay[1].nI != nbf * nbf) throw std::runtime_error("model: bad back-flow");
    int tot = 0;
    for (int l = 0; l <= lmax; ++l) {
      chan.push_back(rd.ii());
      chan_off.push_back(tot);
      tot += chan.back();
      if (chan.back() < 1 || chan.back() > chan[0]) throw std::runtime_error("model: bad channels");
    }
    for (int l = 0; l <= lmax; ++l) {
      pW.emplace_back(size_t(nb) * chan[l]);
      for (auto& x : pW.back()) x = rd.d();
    }
    pchem0.resize(size_t(S) * chan[0]);
    for (auto& x : pchem0) x = rd.d();
    for (int l = 0; l <= lmax; ++l) {
      pWb.emplace_back(size_t(nb) * chan[l]);
      for (auto& x : pWb.back()) x = rd.d();
    }
    pfilm.resize(size_t(S) * S * 2 * tot);
    for (auto& x : pfilm) x = rd.d();
    for (int l = 0; l < nbf; ++l) {
      pMix.emplace_back(size_t(chan[l]) * Cm);
      for (auto& x : pMix.back()) x = rd.d();
    }
    // the parts of a pair table
    psz = 0;
    auto part = [&](size_t n) {                    // every part starts on a whole vector
      const size_t at = psz;
      psz = size_t(round_up(int64_t(psz + n), W));
      return at;
    };
    for (Block& K : lay[0].B)
      for (int l = 0; l < K.nl; ++l)
        if (K.lo + K.C > chan[l]) throw std::runtime_error("model: bad pair block");
    for (int l = 0; l <= lmax; ++l) {
      chanp.push_back(int(round_up(chan[l], chan[l] <= HN ? HN : W)));
      p0C.push_back(part(size_t(nb) * chanp[l]));
      p0Q.push_back(part(size_t(chan[l]) * nbp));
    }
    for (int t = 1; t < L; ++t) {
      const Block& K = lay[t].B[0];
      for (int l = 0; l < K.nl; ++l)
        if (K.C != Cm || K.C > chan[l] || K.nl != lay[1].B[0].nl) throw std::runtime_error("model: bad pair block");
    }
    lay[1].bf = true;
    pM = part(size_t(nb) * (lay[1].B[0].nl + nbf) * lay[1].B[0].Cp);
    ptabs.resize(size_t(S) * S);
  }

  void load(Reader& rd) {
    rd.tag(MAGIC);
    if (rd.i() != VERSION) throw std::runtime_error("model: stream version mismatch");
    S = rd.ii();
    L = rd.ii();
    lmax = rd.ii();
    lmax_feat = rd.ii();
    nb = rd.ii();
    cheb_p = rd.ii();
    zbl = rd.i() != 0;
    const int n_hidden = rd.ii();
    if (L < 2 || lmax > LMAX_SH || lmax_feat > lmax || nb < 1 || nb > 64 || n_hidden < 1 || cheb_p < 1)
      throw std::runtime_error("model: unsupported sizes");
    n_lm = (lmax + 1) * (lmax + 1);
    n_lm_feat = (lmax_feat + 1) * (lmax_feat + 1);
    nb_half = nb <= HN && HN < W;
    nbp = int(round_up(nb, nb_half ? HN : W));
    for (int l = 0; l <= lmax; ++l)
      for (int m = -l; m <= l; ++m) deg.push_back(l);
    rcut = rd.d();
    zbl_factor = rd.d();
    scale = rd.d();
    build_harmonics();

    lay.resize(L);
    for (int t = 0; t < L; ++t) {
      Layer& Ly = lay[t];
      rd.tag(1000 + t);
      const int nblk = rd.ii();
      if (nblk < 1 || nblk > LMAX_SH + 1 || (t > 0 && nblk != 1)) throw std::runtime_error("model: bad blocks");
      Ly.B.resize(nblk);
      int covered = -1;
      for (Block& K : Ly.B) {
        read_block(rd, K);
        K.aoff = Ly.asz;
        Ly.asz += size_t(K.nbase) * K.Cp;
        if (t == 0) Ly.asz = size_t(round_up(int64_t(Ly.asz), W));
        K.goff = Ly.gsz;
        Ly.gsz += K.frows.size() * K.Cp;
        if (t == 0) {
          if (K.nbase != K.nl * K.nl)
            throw std::runtime_error("model: layer 0 must have one row per harmonic");
          covered = std::max(covered, K.nl - 1);
        }
      }
      if (t == 0 && covered != lmax) throw std::runtime_error("model: radial channels of layer 0");
      if (t > 0) {
        if (Ly.B[0].nl != lmax_feat + 1) throw std::runtime_error("model: radial channels of a later layer");
        read_messages(rd, Ly, lay[t - 1]);
      }
    }
    read_gram(rd);
    read_pairs(rd);

    // readout
    rd.tag(2000);
    F = rd.ii();
    int at = 0;
    for (int t = 0; t < L; ++t)
      for (Block& K : lay[t].B) {
        K.foff = at;
        at += int(K.frows.size()) * K.C;
      }
    gram.foff = at;
    at += (lmax_feat + 1) * gram.npair;
    gram.bis.foff = at;
    at += int(gram.bis.frows.size()) * gram.bis.C;
    if (at != F) throw std::runtime_error("model: feature count mismatch");
    F_ld = int(round_up(F, W));
    mlp.resize(n_hidden);
    for (int h = 0; h < n_hidden; ++h) {
      Dense& D = mlp[h];
      D.nin = rd.ii();
      D.nout = rd.ii();
      if (D.nin != (h ? mlp[h - 1].nout : F)) throw std::runtime_error("model: readout sizes");
      D.nout_p = int(round_up(D.nout, NR));
      D.nin_p = int(round_up(D.nin, NR));
      std::vector<double> Wt(size_t(D.nout) * D.nin);
      for (auto& w : Wt) w = rd.d();
      D.Wf.zeros(size_t(D.nout_p) * D.nin);
      for (int n = 0; n < D.nout; ++n)
        for (int k = 0; k < D.nin; ++k)
          D.Wf[(size_t(n / NR) * D.nin + k) * NR + n % NR] = T(Wt[size_t(n) * D.nin + k]);
      D.Wb.zeros(size_t(D.nin_p) * D.nout);
      for (int k = 0; k < D.nout; ++k)
        for (int n = 0; n < D.nin; ++n)
          D.Wb[(size_t(n / NR) * D.nout + k) * NR + n % NR] = T(Wt[size_t(k) * D.nin + n]);
      const int nb_rows = h == 0 ? S : 1;
      D.bias.zeros(size_t(nb_rows) * D.nout_p);
      for (int s = 0; s < nb_rows; ++s)
        for (int n = 0; n < D.nout; ++n) D.bias[size_t(s) * D.nout_p + n] = T(rd.d());
    }
    Hlast = mlp.back().nout;
    head.zeros(size_t(S) * mlp.back().nout_p);
    for (int s = 0; s < S; ++s)
      for (int n = 0; n < Hlast; ++n) head[size_t(s) * mlp.back().nout_p + n] = T(rd.d());
    for (int s = 0; s < S; ++s) e0.push_back(rd.d());
    for (int s = 0; s < S; ++s) zbl_z.push_back(rd.d());
    for (int s = 0; s < S; ++s) zbl_rcov.push_back(rd.d());
    for (int s = 0; s < S * S; ++s) zbl_rmax.push_back(std::min(zbl_factor * (zbl_rcov[s / S] + zbl_rcov[s % S]), rcut));
    rd.tag(2500);
    gate = rd.i() != 0;
    squash = rd.i() != 0;
    core = rd.i() != 0;
    const double a0 = rd.d(), kappa = rd.d();
    tau = rd.d();
    zc = rd.d();
    if ((gate && !(a0 > 0 && kappa > 0)) || (squash && !(tau > 0)) || (core && !(zc > 0)) || (core && !zbl))
      throw std::runtime_error("model: bad bounds");
    for (int t = 0; gate && t < L; ++t) {
      const double sigma = rd.d();
      int64_t n = 0;
      for (const Block& K : lay[t].B) n += int64_t(K.nbase) * K.C;
      if (!(sigma > 0)) throw std::runtime_error("model: bad bounds");
      gate_c.push_back(a0 / sigma);
      gate_s2.push_back(sigma * kappa * sigma * kappa);
      gate_n.push_back(double(n));
    }
    gate_k2 = a0 * a0 * kappa * kappa;
    for (int c = 0; squash && c < 2 * F; ++c) (c < F ? fmean : fstd).push_back(T(rd.d()));
    if (rd.pi < rd.nI && rd.I[rd.pi] == 3000) {
      rd.tag(3000);
      for (int k = 0; k < S * S; ++k) vc_scale.push_back(rd.d());
      for (int k = 0; k < S * S; ++k) vc_rc2.push_back(rd.d());
    }
    rd.tag(MAGIC);
    if (rd.pi != rd.nI || rd.pd != rd.nD) throw std::runtime_error("model: streams longer than the model");
    if (mlp[0].nout >= 512) mb_max = 96;           // wide layers: fewer passes over their weights
    if (const char* e = std::getenv("ILMLIP_CPU_BLOCK"))
      mb_max = std::min(504, std::max(MR, int(round_up(std::atoi(e), MR))));
  }

  struct Input {
    int n;
    const double* pos;
    const int32_t* mu;
    const int64_t* off;                            // n + 1 candidate offsets (sorted by atom)
    const int32_t* cj;                             // neighbour of each candidate
    const double* csh;                             // its shift (3 per candidate)
    const int32_t* rev;                            // the reverse candidate
  };
  // the pair tables of every pair of species in the structure
  void build_pairs(const Input& in) {
    std::vector<char> seen(S, 0);
    for (int i = 0; i < in.n; ++i) seen[in.mu[i]] = 1;
    for (int a = 0; a < S; ++a)
      for (int b = 0; b < S && seen[a]; ++b)
        if (seen[b] && !ptabs[size_t(a) * S + b].p) build_pair(a, b);
  }
  // F_l [q][c] of the ordered pair (a, b)
  std::vector<std::vector<double>> pair_weights(int a, int b) const {
    const size_t key = size_t(a) * S + b;
    const int tot = chan_off.back() + chan.back(), C0 = chan[0];
    std::vector<std::vector<double>> Fl(lmax + 1);
    for (int l = 0; l <= lmax; ++l) {
      const int ch = chan[l];
      Fl[l].resize(size_t(nb) * ch);
      for (int q = 0; q < nb; ++q)
        for (int c = 0; c < ch; ++c) {
          const double* fr = pfilm.data() + key * 2 * tot + chan_off[l] + c;
          const double w = pW[l][size_t(q) * ch + c] * (1.0 + fr[0]) + pWb[l][size_t(q) * ch + c] * fr[tot];
          Fl[l][size_t(q) * ch + c] = w * pchem0[size_t(b) * C0 + c];
        }
    }
    return Fl;
  }
  void build_pair(int a, int b) {
    const auto Fl = pair_weights(a, b), Fr = a == b ? Fl : pair_weights(b, a);
    Buf<T> tab;
    tab.zeros(psz);
    for (int l = 0; l <= lmax; ++l)
      for (int q = 0; q < nb; ++q)
        for (int c = 0; c < chan[l]; ++c)
          tab[p0C[l] + size_t(q) * chanp[l] + c] = tab[p0Q[l] + size_t(c) * nbp + q] = T(Fl[l][size_t(q) * chan[l] + c]);
    const Block& K = lay[1].B[0];
    const size_t row = size_t(K.nl + nbf) * K.Cp;
    for (int q = 0; q < nb; ++q)
      for (int n = 0; n < K.C; ++n) {
        for (int l = 0; l < K.nl; ++l) tab[pM + q * row + size_t(l) * K.Cp + n] = T(Fl[l][size_t(q) * chan[l] + n]);
        for (int l = 0; l < nbf; ++l) {
          double v = 0.0;
          for (int c = 0; c < chan[l]; ++c) v += Fr[l][size_t(q) * chan[l] + c] * mix(l, c, n);
          tab[pM + q * row + size_t(K.nl + l) * K.Cp + n] = T(v);
        }
      }
    ptabs[size_t(a) * S + b] = std::move(tab);
  }
  double mix(int l, int c, int n) const { return pMix[l][size_t(c) * lay[1].B[0].C + n]; }
  const T* ptab(int a, int b) const { return ptabs[size_t(a) * S + b].data(); }

  template <typename F> static void dispatch_v(bool half, F&& f) {
    if constexpr (!std::is_same<V, H>::value)
      if (half) {
        f(H{});
        return;
      }
    f(V{});
  }

  // rows nbase.. of P from its base rows, one register accumulator per output row
  template <typename X, int NV_> static void products_forward(const Block& Ly, T* P) {
    constexpr int NM = NV_ ? NV_ : MAXNV, N = Lanes<X>::N;
    const int nv = NV_ ? NV_ : Ly.NV, Cp = Ly.Cp;
    for (size_t g = 0; g + 1 < Ly.grp.size(); ++g) {
      X acc[NM];
      for (int k = 0; k < nv; ++k) acc[k] = X{};
      for (int t = Ly.grp[g]; t < Ly.grp[g + 1]; ++t) {
        const Term& tm = Ly.terms[t];
        const T* pa = P + size_t(tm.a) * Cp;
        const T* pb = P + size_t(tm.b) * Cp;
        const X c = splat<X>(tm.cg);
        for (int k = 0; k < nv; ++k) acc[k] += c * (ld<X>(pa + k * N) * ld<X>(pb + k * N));
      }
      T* po = P + size_t(Ly.terms[Ly.grp[g]].o) * Cp;
      for (int k = 0; k < nv; ++k) st<X>(po + k * N, acc[k]);
    }
  }
  // gP of every row (each row's own gradient on entry) -> gP of the base rows; rows from
  // the top, each gathering what its uses send back
  template <typename X, int NV_> static void products_backward(const Block& Ly, const T* P, T* gP) {
    constexpr int NM = NV_ ? NV_ : MAXNV, N = Lanes<X>::N;
    const int nv = NV_ ? NV_ : Ly.NV, Cp = Ly.Cp;
    for (int x = Ly.nrows - 1; x >= 0; --x) {
      const int u0 = Ly.use_off[x], u1 = Ly.use_off[x + 1];
      if (u0 == u1) continue;
      T* gx = gP + size_t(x) * Cp;
      X acc[NM];
      for (int k = 0; k < nv; ++k) acc[k] = ld<X>(gx + k * N);
      for (int u = u0; u < u1; ++u) {
        const Use& us = Ly.uses[u];
        const T* go = gP + size_t(us.o) * Cp;
        const T* po = P + size_t(us.other) * Cp;
        const X c = splat<X>(us.cg);
        for (int k = 0; k < nv; ++k) acc[k] += c * (ld<X>(go + k * N) * ld<X>(po + k * N));
      }
      for (int k = 0; k < nv; ++k) st<X>(gx + k * N, acc[k]);
    }
  }
  void products_forward(const Block& Ly, T* P) const {
    if (Ly.terms.empty()) return;
    dispatch_v(Ly.half, [&](auto x) {
      dispatch(Ly.NV, [&](auto nv) { products_forward<decltype(x), decltype(nv)::value>(Ly, P); });
    });
  }
  void products_backward(const Block& Ly, const T* P, T* gP) const {
    if (Ly.terms.empty()) return;
    dispatch_v(Ly.half, [&](auto x) {
      dispatch(Ly.NV, [&](auto nv) { products_backward<decltype(x), decltype(nv)::value>(Ly, P, gP); });
    });
  }
  // C[m] (+)= sum_k a_m[k] B[k], rows of C and B padded to ldb (half: half vectors)
  template <Mode MD = ROWS>
  static void small(bool half, int M, int ldb, int K, const T* const* ar, int64_t as, const T* B, int64_t bs, T* const* cr,
                    bool add) {
    dispatch_v(half, [&](auto x) {
      Small<decltype(x)>::template run<MD>(M, ldb / Lanes<decltype(x)>::N, K, ar, as, B, bs, cr, add);
    });
  }
  // vectors of C lanes, whole half vectors (d: up to HN - 1 lanes more)
  static INLINE void copy_lanes(T* d, const T* s, int C) {
    for (int k = 0; k < C; k += HN) st<H>(d + k, ld<H>(s + k));
  }
  static INLINE void add_lanes(T* d, const T* s, int C) {
    int k = 0;
    for (; k + HN <= C; k += HN) inc<H>(d + k, ld<H>(s + k));
    for (; k < C; ++k) d[k] += s[k];
  }
  // the message I of layer t (>= 1): the rows P of each block of layer t-1 into the products' columns, then the products
  void reduce_put(int t, int b, const T* P, T* cat) const {
    const Block& K = lay[t - 1].B[b];
    for (const auto& R : lay[t].red)
      for (const auto& s : R.src)
        if (s.blk == b)
          for (int m = 0; m < R.M; ++m)            // ascending columns: the next source covers the spare lanes
            copy_lanes(cat + R.cat + size_t(m) * (R.Kp + W) + s.col, P + size_t(s.from[m]) * K.Cp, K.C);
  }
  void reduce_fwd(int t, const T* cat, T* I) const {
    const Block& K = lay[t].B[0];
    for (const auto& R : lay[t].red) {
      const T* a[MAXG];
      T* c[MAXG];
      for (int m = 0; m < R.M; ++m) {
        a[m] = cat + R.cat + size_t(m) * (R.Kp + W);
        c[m] = I + size_t(R.to[m]) * K.Cp;
      }
      small(K.half, R.M, K.Cp, R.K, a, 1, R.Wf.data(), K.Cp, c, true);
    }
  }
  // backward: the message's gradient gI into the columns, then added to the rows gP of each block
  void reduce_bwd(int t, const T* gI, T* cat) const {
    const Block& K = lay[t].B[0];
    for (const auto& R : lay[t].red) {
      const T* a[MAXG];
      T* c[MAXG];
      for (int m = 0; m < R.M; ++m) {
        a[m] = gI + size_t(R.to[m]) * K.Cp;
        c[m] = cat + R.cat + size_t(m) * (R.Kp + W);
      }
      small(false, R.M, R.Kp, K.C, a, 1, R.Wb.data(), R.Kp, c, false);
    }
  }
  void reduce_get(int t, int b, const T* cat, T* gP) const {
    const Block& K = lay[t - 1].B[b];
    for (const auto& R : lay[t].red)
      for (const auto& s : R.src)
        if (s.blk == b)
          for (int m = 0; m < R.M; ++m)
            add_lanes(gP + size_t(s.from[m]) * K.Cp, cat + R.cat + size_t(m) * (R.Kp + W) + s.col, K.C);
  }
  // load-time, not vectorised, like the polynomial code above
  __attribute__((optimize("no-tree-vectorize"))) void build_harmonics() {
    static Monomials Mfull(LMAX_SH);
    Poly::M = &Mfull;
    Poly X = poly_zero(), Yp = poly_zero(), Z = poly_zero();
    X.c[Mfull.index[1][0][0]] = 1.0;
    Yp.c[Mfull.index[0][1][0]] = 1.0;
    Z.c[Mfull.index[0][0][1]] = 1.0;
    std::vector<Poly> out((LMAX_SH + 1) * (LMAX_SH + 1));
    harmonics<Poly>(lmax, X, Yp, Z, out.data());
    const Monomials M(lmax);                       // the monomials evaluated per bond
    n_mono = M.n;
    mono_parent.assign(M.parent, M.parent + M.n);
    mono_axis.assign(M.axis, M.axis + M.n);
    auto local = [&](int A, int B, int C) { return M.index[A][B][C]; };
    sh_off.assign(1, 0);
    dsh_off.assign(1, 0);
    for (int lm = 0; lm < n_lm; ++lm) {
      double big = 0.0;
      for (int i = 0; i < Mfull.n; ++i) big = std::max(big, std::fabs(out[lm].c[i]));
      for (int i = 0; i < Mfull.n; ++i) {
        const double cf = out[lm].c[i];
        if (std::fabs(cf) <= 1e-14 * big) continue;
        if (Mfull.a[i] + Mfull.b[i] + Mfull.c[i] > lmax) throw std::runtime_error("harmonics: degree");
        sh_idx.push_back(local(Mfull.a[i], Mfull.b[i], Mfull.c[i]));
        sh_c.push_back(cf);
      }
      sh_off.push_back(int(sh_idx.size()));
      for (int ax = 0; ax < 3; ++ax) {
        for (int i = 0; i < Mfull.n; ++i) {
          const double cf = out[lm].c[i];
          if (std::fabs(cf) <= 1e-14 * big) continue;
          int p[3] = {Mfull.a[i], Mfull.b[i], Mfull.c[i]};
          if (p[ax] == 0) continue;
          const double f = cf * p[ax];
          --p[ax];
          dsh_idx.push_back(local(p[0], p[1], p[2]));
          dsh_c.push_back(f);
        }
        dsh_off.push_back(int(dsh_idx.size()));
      }
    }
    Poly::M = nullptr;
  }

  // The bonds of a chunk of atoms, atom after atom, as rows over the bonds (row stride: Chunk::ld):
  // r, u_x, u_y, u_z, g[q], dg/dr[q], Y[lm], then dE/dr and dE/dY[lm] of the message layers.
  int R_G() const { return 4; }
  int R_DG() const { return 4 + nb; }
  int R_Y() const { return 4 + 2 * nb; }
  int R_ER() const { return R_Y() + n_lm; }
  int R_EY() const { return R_ER() + 1; }
  int geo_rows() const { return R_EY() + n_lm_feat; }

  // W bonds at once: from the bond vectors in rows 1..3 (scaled with vcut, the factors in row R_ER) the rows at out
  void geometry_lanes(T* out, int64_t ldb) const {
    const T rc = T(rcut), eps = T(1e-8), one = T(1);
    const V vx = ld<V>(out + ldb), vy = ld<V>(out + 2 * ldb), vz = ld<V>(out + 3 * ldb);
    const V rr = vsqrt<V>(vx * vx + vy * vy + vz * vz);
    const V r = rr > eps ? rr : splat<V>(eps);
    const V ux = vx / r, uy = vy / r, uz = vz / r;
    // u = min(r / rc, 1): from rc on the envelope and its slope are zero, and so is every g
    const V uu = r / rc;
    const V u = uu < one ? uu : splat<V>(one);
    const V xi = T(2) * u - one;
    const V dxi = splat<V>(T(2) / rc);
    // envelope (1 - u)^3 sum_k (k+1)(k+2)/2 u^k (k < p), in Horner's form (DimeNet's polynomial
    // envelope, Gasteiger et al. 2020, factored)
    const int p = cheb_p;
    V qv = splat<V>(T(0.5 * p * (p + 1))), dq{};
    for (int c = p - 2; c >= 0; --c) {
      dq = dq * u + qv;
      qv = qv * u + T(0.5 * (c + 1) * (c + 2));
    }
    const V wv = one - u;
    const V f = wv * wv * wv * qv;
    V df = (wv * wv * (wv * dq - T(3) * qv)) / rc, dxf = dxi * f;
    if (vc_scale.empty()) {
      st<V>(out, r);
    } else {                                       // r of the bond itself; d/dr with the factor
      const V sc = ld<V>(out + R_ER() * ldb);
      st<V>(out, r / sc);
      df *= sc;
      dxf *= sc;
    }
    st<V>(out + ldb, ux);
    st<V>(out + 2 * ldb, uy);
    st<V>(out + 3 * ldb, uz);
    // g_q = f T_q(xi), q = 1..nb, by the three-term recurrence, with dg_q/dr
    V t0 = splat<V>(one), t1 = xi, d0{}, d1 = splat<V>(one);
    for (int q = 0; q < nb; ++q) {
      st<V>(out + (R_G() + q) * ldb, t1 * f);
      st<V>(out + (R_DG() + q) * ldb, d1 * dxf + t1 * df);
      const V t2 = T(2) * xi * t1 - t0, d2 = T(2) * t1 + T(2) * xi * d1 - d0;
      t0 = t1;
      t1 = t2;
      d0 = d1;
      d1 = d2;
    }
    V m[NMONO];
    monomials(ux, uy, uz, m);
    for (int lm = 0; lm < n_lm; ++lm) {
      V acc{};
      for (int t = sh_off[lm]; t < sh_off[lm + 1]; ++t) acc += T(sh_c[t]) * m[sh_idx[t]];
      st<V>(out + (R_Y() + lm) * ldb, acc);
    }
  }
  // harmonics: the monomials of (u_x, u_y, u_z), then the polynomials and their derivatives
  INLINE void monomials(V ux, V uy, V uz, V* m) const {
    m[0] = splat<V>(T(1));
    for (int i = 1; i < n_mono; ++i) m[i] = m[mono_parent[i]] * (mono_axis[i] == 0 ? ux : mono_axis[i] == 1 ? uy : uz);
  }
  // the rows of the bonds of atoms i0 .. i1
  void chunk_geometry(const Input& in, const Chunk& ck, T* blk) const {
    const int64_t ldb = ck.ld;
    T *x = blk + ldb, *y = blk + 2 * ldb, *z = blk + 3 * ldb, *sc = blk + R_ER() * ldb;
    const bool vc = !vc_scale.empty();
    int at = 0;
    for (int i = ck.i0; i < ck.i1; ++i) {
      const int32_t *bonds = act.data() + in.off[i], *nj = nbr.data() + in.off[i];
      const double px = in.pos[3 * i], py = in.pos[3 * i + 1], pz = in.pos[3 * i + 2];
      const double* scale_i = vc ? vc_scale.data() + size_t(in.mu[i]) * S : nullptr;
      for (int b = 0; b < nact[i]; ++b, ++at) {
        const double *pj = in.pos + 3 * size_t(nj[b]), *sh = in.csh + 3 * size_t(bonds[b]);
        T vx = T(pj[0] - px + sh[0]), vy = T(pj[1] - py + sh[1]), vz = T(pj[2] - pz + sh[2]);
        if (vc) {
          const T s = T(scale_i[in.mu[nj[b]]]);
          vx *= s;
          vy *= s;
          vz *= s;
          sc[at] = s;
        }
        x[at] = vx;
        y[at] = vy;
        z[at] = vz;
      }
    }
    for (; at % W; ++at) {                         // spare lanes: any bond inside rcut
      x[at] = T(0.5 * rcut);
      y[at] = z[at] = T(0);
      sc[at] = T(1);
    }
    for (int b = 0; b < at; b += W) geometry_lanes(blk + b, ldb);
    std::memset(blk + R_ER() * ldb, 0, sizeof(T) * size_t(1 + n_lm_feat) * ldb);
  }

  // out[b][:nq] = rows[q][b], b < n (writes whole vectors, up to 7 bonds too many)
  static void transpose(const T* rows, int64_t ldb, int nq, int n, T* out, int ldo) {
    int q = 0;
#ifdef __AVX__
    if constexpr (std::is_same<T, float>::value)
      for (; q + 8 <= ldo; q += 8)
        for (int b = 0; b < n; b += 8) {
          __m256 r[8], t[8];
#pragma GCC unroll 8
          for (int k = 0; k < 8; ++k) r[k] = q + k < nq ? _mm256_loadu_ps(rows + (q + k) * ldb + b) : _mm256_setzero_ps();
#pragma GCC unroll 4
          for (int k = 0; k < 4; ++k) {
            t[2 * k] = _mm256_unpacklo_ps(r[2 * k], r[2 * k + 1]);
            t[2 * k + 1] = _mm256_unpackhi_ps(r[2 * k], r[2 * k + 1]);
          }
#pragma GCC unroll 2
          for (int k = 0; k < 2; ++k) {
            r[4 * k] = _mm256_shuffle_ps(t[4 * k], t[4 * k + 2], 0x44);
            r[4 * k + 1] = _mm256_shuffle_ps(t[4 * k], t[4 * k + 2], 0xEE);
            r[4 * k + 2] = _mm256_shuffle_ps(t[4 * k + 1], t[4 * k + 3], 0x44);
            r[4 * k + 3] = _mm256_shuffle_ps(t[4 * k + 1], t[4 * k + 3], 0xEE);
          }
          T* o = out + size_t(b) * ldo + q;
#pragma GCC unroll 4
          for (int k = 0; k < 4; ++k) {
            _mm256_storeu_ps(o + k * ldo, _mm256_permute2f128_ps(r[k], r[k + 4], 0x20));
            _mm256_storeu_ps(o + (k + 4) * ldo, _mm256_permute2f128_ps(r[k], r[k + 4], 0x31));
          }
        }
#endif
    for (; q < ldo; ++q)
      for (int b = 0; b < n; ++b) out[size_t(b) * ldo + q] = q < nq ? rows[q * ldb + b] : T(0);
  }

  // layer 0's bond sums, per neighbour species s first: G_s[lm][q] = sum over s's bonds of Y[lm] g[q]
  void layer0_density(Work& w, const Input& in, int i, const T* blk, int64_t ldb, T* A) const {
    const int n = nact[i], ns = nseg[i], mu = in.mu[i];
    const int32_t *sp = seg_sp.data() + in.off[i], *end = seg_end.data() + in.off[i];
    const size_t gsz = size_t(n_lm) * nbp;
    T *G = w.G.data(), *ga = w.ga.data();
    if (n == 0) {
      std::memset(A, 0, sizeof(T) * lay[0].asz);
      return;
    }
    transpose(blk + R_G() * ldb, ldb, nb, n, ga, nbp);
    const T* a[(LMAX_SH + 1) * (LMAX_SH + 1)];
    T* c[(LMAX_SH + 1) * (LMAX_SH + 1)];
    for (int s = 0, b0 = 0; s < ns; b0 = end[s++]) {
      for (int lm = 0; lm < n_lm; ++lm) {
        a[lm] = blk + (R_Y() + lm) * ldb + b0;
        c[lm] = G + s * gsz + size_t(lm) * nbp;
      }
      small(nb_half, n_lm, nbp, end[s] - b0, a, 1, ga + size_t(b0) * nbp, nbp, c, false);
    }
    // A[lm][:] = sum_s sum_q G_s[lm][q] tab(mu, s)[l][q][:], a degree's channels over all blocks, then by block
    T* Al = w.Al.data();
    for (int l = 0; l <= lmax; ++l) {
      for (int m = 0; m <= 2 * l; ++m) c[m] = Al + size_t(m) * chanp[l];
      for (int s = 0; s < ns; ++s) {
        for (int m = 0; m <= 2 * l; ++m) a[m] = G + s * gsz + size_t(l * l + m) * nbp;
        small(chanp[l] < W, 2 * l + 1, chanp[l], nb, a, 1, ptab(mu, sp[s]) + p0C[l], chanp[l], c, s > 0);
      }
      for (const Block& K : lay[0].B)
        for (int m = 0; m <= 2 * l && l < K.nl; ++m) {
          T* d = A + K.aoff + size_t(l * l + m) * K.Cp;
          copy_lanes(d, c[m] + K.lo, K.C);
          for (int k = K.C; k < K.Cp; ++k) d[k] = T(0);
        }
    }
    for (const Block& K : lay[0].B)                // spare columns before the next block
      for (size_t k = K.aoff + size_t(K.nbase) * K.Cp; k % W; ++k) A[k] = T(0);
  }
  // gA of layer 0 -> per species dG_s[lm][:] = sum_c gA[lm][c] tab(mu, s)[l][c][:]
  void layer0_dG(Work& w, const Input& in, int i, const T* gA) const {
    const size_t gsz = size_t(n_lm) * nbp;
    const int32_t* sp = seg_sp.data() + in.off[i];
    const T* a[2 * LMAX_SH + 1];
    T *c[2 * LMAX_SH + 1], *Al = w.Al.data();
    for (int l = 0; l <= lmax; ++l) {
      std::memset(Al, 0, sizeof(T) * size_t(2 * l + 1) * chanp[l]);
      for (const Block& K : lay[0].B)
        for (int m = 0; m <= 2 * l && l < K.nl; ++m)
          std::memcpy(Al + size_t(m) * chanp[l] + K.lo, gA + K.aoff + size_t(l * l + m) * K.Cp, sizeof(T) * K.C);
      for (int m = 0; m <= 2 * l; ++m) a[m] = Al + size_t(m) * chanp[l];
      for (int s = 0; s < nseg[i]; ++s) {
        for (int m = 0; m <= 2 * l; ++m) c[m] = w.dG.data() + s * gsz + size_t(l * l + m) * nbp;
        small(nb_half, 2 * l + 1, nbp, chan[l], a, 1, ptab(in.mu[i], sp[s]) + p0Q[l], nbp, c, false);
      }
    }
  }
  // lanes of bonds of one species: dE/dr and dE/dY[lm] of the bonds from b on: the message layers' (rows R_ER on)
  // plus layer 0's, dE/dr += sum_lm Y[lm] sum_q dg[q] dG[lm][q], dE/dY[lm] += sum_q g[q] dG[lm][q]
  template <typename X> void layer0_lanes(const T* dG, const T* blk, int64_t ldb, T* er, T* ey, int64_t lde) const {
    X e = ld<X>(blk + R_ER() * ldb);
    const T *g = blk + R_G() * ldb, *dg = blk + R_DG() * ldb, *Y = blk + R_Y() * ldb, *EY = blk + R_EY() * ldb;
    for (int lm = 0; lm < n_lm; ++lm) {
      const T* d = dG + size_t(lm) * nbp;
      X h0{}, h1{}, d0{}, d1{};
      int q = 0;
      for (; q + 2 <= nb; q += 2) {
        const X s0 = splat<X>(d[q]), s1 = splat<X>(d[q + 1]);
        h0 += s0 * ld<X>(g + q * ldb);
        h1 += s1 * ld<X>(g + (q + 1) * ldb);
        d0 += s0 * ld<X>(dg + q * ldb);
        d1 += s1 * ld<X>(dg + (q + 1) * ldb);
      }
      if (q < nb) {
        h0 += splat<X>(d[q]) * ld<X>(g + q * ldb);
        d0 += splat<X>(d[q]) * ld<X>(dg + q * ldb);
      }
      h0 += h1;
      e += ld<X>(Y + lm * ldb) * (d0 + d1);
      st<X>(ey + lm * lde, lm < n_lm_feat ? h0 + ld<X>(EY + lm * ldb) : h0);
    }
    st<X>(er, e);
  }
  // dE/d(bond vector) of atom i's bonds, added to dvec
  void finish_bonds(Work& w, const Input& in, int i, const T* blk, int64_t ldb) {
    const int n = nact[i];
    const int32_t *bonds = act.data() + in.off[i], *end = seg_end.data() + in.off[i];
    const int64_t lde = round_up(n, W) + W;
    T *er = w.er.data(), *ey = w.er.data() + lde;
    // the species one after the other: lanes past the end of one are written again by the next
    for (int s = 0, b = 0; s < nseg[i]; ++s) {
      const T* dG = w.dG.data() + size_t(s) * n_lm * nbp;
      while (b < end[s]) {
        if (end[s] - b <= Lanes<H>::N) {
          layer0_lanes<H>(dG, blk + b, ldb, er + b, ey + b, lde);
          b = std::min<int>(end[s], b + Lanes<H>::N);
        } else {
          layer0_lanes<V>(dG, blk + b, ldb, er + b, ey + b, lde);
          b = std::min<int>(end[s], b + W);
        }
      }
    }
    for (int b = 0; b < n; b += W) {
      const V r = ld<V>(blk + b), ux = ld<V>(blk + ldb + b), uy = ld<V>(blk + 2 * ldb + b), uz = ld<V>(blk + 3 * ldb + b);
      V m[NMONO];
      monomials(ux, uy, uz, m);
      V du[3] = {V{}, V{}, V{}};
      for (int lm = 1; lm < n_lm; ++lm) {
        const V e = ld<V>(ey + lm * lde + b);
        for (int ax = 0; ax < 3; ++ax) {
          V acc{};
          for (int t = dsh_off[3 * lm + ax]; t < dsh_off[3 * lm + ax + 1]; ++t) acc += T(dsh_c[t]) * m[dsh_idx[t]];
          du[ax] += e * acc;
        }
      }
      const V pr = du[0] * ux + du[1] * uy + du[2] * uz, e = ld<V>(er + b), ri = T(1) / r;
      T out[3][W];
      st<V>(out[0], e * ux + (du[0] - pr * ux) * ri);
      st<V>(out[1], e * uy + (du[1] - pr * uy) * ri);
      st<V>(out[2], e * uz + (du[2] - pr * uz) * ri);
      for (int k = 0; k < W && b + k < n; ++k) {
        T* d = dvec.data() + 3 * size_t(bonds[b + k]);
        d[0] += out[0][k];
        d[1] += out[1][k];
        d[2] += out[2][k];
      }
    }
  }

  // B1: the bond sums A of layer t (all blocks, rows of Cp) times f = a0 / sigma (1 + m / (sigma kappa)^2)^(-1/2),
  // m = mean of A^2; returns f
  T gate_apply(int t, T* A) const {
    const size_t n = lay[t].asz;
    const T f = T(gate_c[t] / std::sqrt(1.0 + dot(A, A, n) / gate_n[t] / gate_s2[t]));
    for (size_t k = 0; k < n; k += HN) st<H>(A + k, f * ld<H>(A + k));
    return f;
  }
  // its backward: g = dE/dA' (A' = f A the gated sums, Ag) becomes dE/dA = f (g - h A'),
  // h = (g . A' + f gf) / (a0^2 kappa^2 N), gf = dE/df at fixed A
  void gate_back(int t, T f, const T* Ag, T* g, double gf) const {
    const size_t n = lay[t].asz;
    const T h = T((dot(g, Ag, n) + double(f) * gf) / (gate_k2 * gate_n[t]));
    for (size_t k = 0; k < n; k += HN) st<H>(g + k, f * (ld<H>(g + k) - h * ld<H>(Ag + k)));
  }

  static void prefetch(const T* p, size_t n) {
    for (size_t k = 0; k < n; k += 64 / sizeof(T)) __builtin_prefetch(p + k);
  }
  // row length of a per-bond scratch array: not a multiple of 512 bytes (cache sets)
  static size_t bond_stride(size_t n) { return (n * sizeof(T)) % 512 ? n : n + W; }

  // The bond sums of a message layer.  With X_l[r] = R_l I[r] (R_l the radial weights of degree l, I the message
  // on the bond, products over channels) the sums over the bonds run over the pairs (r, lm) alone,
  //   M[r][lm] = sum_b Y_lm X_l[r],     A[o] = sum over the coupling terms of cg M[r][lm]:
  // the coupling is contracted once per atom, not per bond.  Backward, gM[r][lm] = sum of cg gA[o], and per bond
  //   T_l[r] = sum_m Y_lm gM[r][lm],    dE/dI[r] = sum_l R_l T_l[r],   dE/dr = sum_{l, r, c} R'_l T_l[r] I[r],
  //   dE/dY_lm = sum_{r, c} gM[r][lm] X_l[r].
  // An atom's own bonds give the gradient of its neighbours' messages: it goes to the chunk's halo rows.

  // a bond's radial rows: R_l, then with back-flow Q_l = sum_q g_q bf[(mu_j, mu_i)][l][q][:]
  size_t radial_stride() const { return bond_stride(size_t(lay[1].B[0].nl + nbf) * lay[1].B[0].Cp); }

  // the radial rows of every bond of atom i, with DR their derivatives too
  template <bool DR> void bond_radial(const Layer& Ly, Work& w, const Input& in, int i, const T* blk, int64_t ldb) const {
    const Block& K = Ly.B[0];
    const int32_t *sp = seg_sp.data() + in.off[i], *end = seg_end.data() + in.off[i];
    const size_t rs = radial_stride();
    const int row = (K.nl + nbf) * K.Cp, use = Ly.bf ? row : K.nl * K.Cp;
    T** c = w.rows.data();
    for (int s = 0, b0 = 0; s < nseg[i]; b0 = end[s++])
      for (int d = 0; d <= int(DR); ++d) {
        const T* g = blk + (d ? R_DG() : R_G()) * ldb + b0;
        for (int b = b0; b < end[s]; ++b) c[b - b0] = (d ? w.dR : w.R).data() + b * rs;
        small<COLS>(K.half, end[s] - b0, use, nb, &g, ldb, ptab(in.mu[i], sp[s]) + pM, row, c, false);
      }
  }
  // the messages of atom i's bonds, w.msg[b]: rows of the neighbour's; without back-flow
  // Ie[r] = I_j[r] + s_r Q_l, s_r = -f_j (-1)^l Y_r(u) (kept in w.sy), f_j: j's layer 0 gate factor
  void bond_messages(const Layer& Ly, Work& w, const Input& in, int i, const T* blk, int64_t ldb, const T* Ib) const {
    const Block& K = Ly.B[0];
    const int n = nact[i], Cp = K.Cp;
    const int32_t* nj = nbr.data() + in.off[i];
    const size_t isz = size_t(Ly.nI) * Cp, is = bond_stride(isz), rs = radial_stride();
    if (!Ly.bf) {
      for (int b = 0; b < n; ++b) w.msg[b] = Ib + size_t(nj[b]) * isz;
      return;
    }
    const int lds = int(round_up(n, W));
    for (int b = 0; b < n; ++b) w.fj[b] = gate ? fgate[nj[b]] : T(1);
    for (int b = n; b < lds; ++b) w.fj[b] = T(0);
    for (int r = 0; r < Ly.nI; ++r)
      for (int b = 0; b < n; b += W) {
        const V y = ld<V>(w.fj.data() + b) * ld<V>(blk + (R_Y() + r) * ldb + b);
        st<V>(w.sy.data() + size_t(r) * lds + b, (deg[r] & 1) ? y : -y);
      }
    dispatch_v(K.half, [&](auto x) {
      dispatch(K.NV, [&](auto nvc) {
        using X = decltype(x);
        constexpr int N = Lanes<X>::N, NV_ = decltype(nvc)::value;
        const int nv = NV_ ? NV_ : K.NV;
        for (int b = 0; b < n; ++b) {
          const T *Ij = Ib + size_t(nj[b]) * isz, *Q = w.R.data() + b * rs + size_t(K.nl) * Cp;
          if (b + 3 < n) prefetch(Ib + size_t(nj[b + 3]) * isz, isz);
          T* Ie = w.Ie.data() + b * is;
          for (int r = 0; r < Ly.nI; ++r) {
            const X s = splat<X>(w.sy[size_t(r) * lds + b]);
            const T* q = Q + size_t(deg[r]) * Cp;
            for (int k = 0; k < nv; ++k)
              st<X>(Ie + size_t(r) * Cp + k * N, ld<X>(Ij + size_t(r) * Cp + k * N) + s * ld<X>(q + k * N));
          }
          w.msg[b] = Ie;
        }
      });
    });
  }

  // M[r][lm] of the degrees L0 <= l < L1
  template <typename X, int L0, int L1> void bond_sum(const Layer& Ly, Work& w, int n, const T* Y, int64_t ldb) const {
    const Block& K = Ly.B[0];
    constexpr int N = Lanes<X>::N, LM0 = L0 * L0, NM = L1 * L1 - LM0;
    const int Cp = K.Cp;
    const size_t rs = radial_stride(), msz = size_t(n_lm_feat) * Cp;
    const T *R = w.R.data(), *const* msg = w.msg.data();
    for (int r = 0; r < Ly.nI; ++r)
      for (int k = 0; k < Cp; k += N) {
        X acc[NM];
#pragma GCC unroll 16
        for (int m = 0; m < NM; ++m) acc[m] = X{};
        const size_t at = size_t(r) * Cp + k;
        const T *Rb = R + k, *Yb = Y;
        for (int b = 0; b < n; ++b, Rb += rs, ++Yb) {
          const X I = ld<X>(msg[b] + at);
#pragma GCC unroll 4
          for (int l = L0; l < L1; ++l) {
            const X xl = ld<X>(Rb + size_t(l) * Cp) * I;
#pragma GCC unroll 16
            for (int lm = l * l; lm < (l + 1) * (l + 1); ++lm) acc[lm - LM0] += splat<X>(Yb[lm * ldb]) * xl;
          }
        }
        T* M = w.M.data() + r * msz + k;
#pragma GCC unroll 16
        for (int m = 0; m < NM; ++m) st<X>(M + size_t(LM0 + m) * Cp, acc[m]);
      }
  }
  // the sums of the vectors v[b W], b < n, added to d(b, sum)
  template <typename X, typename F> static INLINE void sums_over_bonds(const T* v, int n, F&& d) {
    T s[4];
    int b = 0;
    for (; b + 4 <= n; b += 4) {
      const X x[4] = {ld<X>(v + b * W), ld<X>(v + (b + 1) * W), ld<X>(v + (b + 2) * W), ld<X>(v + (b + 3) * W)};
      hsums<X>(x, 4, s);
#pragma GCC unroll 4
      for (int e = 0; e < 4; ++e) d(b + e, s[e]);
    }
    for (; b < n; ++b) d(b, hsum(ld<X>(v + b * W)));
  }
  // through the messages, for the degrees L0 <= l < L1: dE/dI = e into the halo rows (w.hp), dE/dr = d . I into
  // w.der (a vector per bond); with back-flow, I = I_j + s_r Q_l, also dE/dr += s_r e . Q'_l, dE/dY_r and dE/df_j
  // (both s_r e . Q_l over Y_r or f_j)
  template <typename X, int L0, int L1>
  void bond_back(const Layer& Ly, Work& w, int n, const T* Y, int64_t ldb, T* EY) const {
    const Block& K = Ly.B[0];
    constexpr int N = Lanes<X>::N, LM0 = L0 * L0, NM = L1 * L1 - LM0;
    const int Cp = K.Cp, lds = int(round_up(n, W));
    const size_t rs = radial_stride(), msz = size_t(n_lm_feat) * Cp;
    const T *R = w.R.data(), *dR = w.dR.data(), *const* msg = w.msg.data();
    T *der = w.der.data(), *tq = w.tq.data(), *const* hp = w.hp.data();
    for (int r = 0; r < Ly.nI; ++r) {
      const T* sy = w.sy.data() + size_t(r) * lds;
      const size_t lq = size_t(K.nl + deg[r]) * Cp;
      for (int k = 0; k < Cp; k += N) {
        const T* M = w.M.data() + r * msz + k;
        X g[NM];
#pragma GCC unroll 16
        for (int m = 0; m < NM; ++m) g[m] = ld<X>(M + size_t(LM0 + m) * Cp);
        const size_t at = size_t(r) * Cp + k;
        auto bonds = [&](auto bfc) __attribute__((always_inline)) {
          constexpr bool BF = decltype(bfc)::value;
          for (int b = 0; b < n; ++b) {
            const T *Yb = Y + b, *Rb = R + b * rs + k, *dRb = dR + b * rs + k;
            X e{}, d{};
#pragma GCC unroll 4
            for (int l = L0; l < L1; ++l) {
              X t = splat<X>(Yb[l * l * ldb]) * g[l * l - LM0];
#pragma GCC unroll 16
              for (int lm = l * l + 1; lm < (l + 1) * (l + 1); ++lm) t += splat<X>(Yb[lm * ldb]) * g[lm - LM0];
              e += ld<X>(Rb + size_t(l) * Cp) * t;
              d += ld<X>(dRb + size_t(l) * Cp) * t;
            }
            d = d * ld<X>(msg[b] + at);
            if (BF) {
              d += splat<X>(sy[b]) * (e * ld<X>(dRb + lq));
              const X q = e * ld<X>(Rb + lq);
              st<X>(tq + size_t(b) * W, k ? q + ld<X>(tq + size_t(b) * W) : q);
            }
            inc<X>(der + size_t(b) * W, d);
            inc<X>(hp[b] + at, e);
          }
        };
        if (Ly.bf)
          bonds(std::true_type());
        else
          bonds(std::false_type());
      }
      if (Ly.bf) {
        const T sg = (deg[r] & 1) ? T(1) : T(-1), *Yr = Y + r * ldb;
        T *ey = EY + r * ldb, *gf = w.gf.data();
        const T* fj = w.fj.data();
        sums_over_bonds<X>(tq, n, [&](int b, T v) __attribute__((always_inline)) {
          ey[b] += sg * fj[b] * v;
          gf[b] += sg * Yr[b] * v;
        });
      }
    }
  }
  // dE/dY_lm of degree l_ at fixed message, of BN bonds from b on, added to their rows EY
  template <typename X, int l_, int BN> void bond_dY(const Layer& Ly, Work& w, int b, T* EY, int64_t ldb) const {
    const Block& K = Ly.B[0];
    constexpr int N = Lanes<X>::N, NM = 2 * l_ + 1;
    const int Cp = K.Cp;
    const size_t rs = radial_stride(), msz = size_t(n_lm_feat) * Cp;
    X acc[NM][BN];
#pragma GCC unroll 16
    for (int m = 0; m < NM; ++m)
#pragma GCC unroll 4
      for (int e = 0; e < BN; ++e) acc[m][e] = X{};
    const T *R = w.R.data() + b * rs + size_t(l_) * Cp, *I[BN];
#pragma GCC unroll 4
    for (int e = 0; e < BN; ++e) I[e] = w.msg[b + e];
    for (int r = 0; r < Ly.nI; ++r) {
      const T* M = w.M.data() + r * msz + size_t(l_ * l_) * Cp;
      for (int k = 0; k < Cp; k += N) {
        X x[BN];
#pragma GCC unroll 4
        for (int e = 0; e < BN; ++e) x[e] = ld<X>(R + e * rs + k) * ld<X>(I[e] + size_t(r) * Cp + k);
#pragma GCC unroll 16
        for (int m = 0; m < NM; ++m) {
          const X g = ld<X>(M + size_t(m) * Cp + k);
#pragma GCC unroll 4
          for (int e = 0; e < BN; ++e) acc[m][e] += g * x[e];
        }
      }
    }
#pragma GCC unroll 16
    for (int m = 0; m < NM; ++m) {
      T s[4], *d = EY + (l_ * l_ + m) * ldb + b;
      hsums<X>(acc[m], BN, s);
#pragma GCC unroll 4
      for (int e = 0; e < BN; ++e) d[e] += s[e];
    }
  }
  template <typename X, int l_> void bonds_dY(const Layer& Ly, Work& w, int n, T* EY, int64_t ldb) const {
    constexpr int NM = 2 * l_ + 1, BN = 4 * NM + 6 <= VREGS ? 4 : 2 * NM + 4 <= VREGS ? 2 : 1;
    int b = 0;
    for (; b + BN <= n; b += BN) bond_dY<X, l_, BN>(Ly, w, b, EY, ldb);
    if (BN > 2 && b + 2 <= n) {
      bond_dY<X, l_, (BN > 2 ? 2 : 1)>(Ly, w, b, EY, ldb);
      b += 2;
    }
    for (; b < n; ++b) bond_dY<X, l_, 1>(Ly, w, b, EY, ldb);
  }
  // f(integral_constant L0, L1) over ranges of degrees whose sums fit the registers
  template <typename F> static void degree_ranges(int nl, F&& f) {
    using std::integral_constant;
    constexpr int TOP = VREGS == 32 ? 4 : VREGS == 16 ? 3 : 2;
    with_const<TOP>(std::min(nl, TOP) - 1, [&](auto l) { f(integral_constant<int, 0>(), integral_constant<int, l + 1>()); });
    for (int l = TOP; l < nl; ++l)
      with_const<LMAX_SH + 1>(l, [&](auto k) { f(integral_constant<int, k>(), integral_constant<int, k + 1>()); });
  }

  // A[o][:] = sum over atom i's bonds and terms of cg Y[lm] R[deg lm][:] I[r][:]
  void density(const Layer& Ly, Work& w, const Input& in, int i, const T* blk, int64_t ldb, const T* Ib, T* A) const {
    const Block& K = Ly.B[0];
    const int n = nact[i], Cp = K.Cp;
    std::memset(A, 0, sizeof(T) * size_t(K.nbase) * Cp);
    if (n == 0) return;
    bond_radial<false>(Ly, w, in, i, blk, ldb);
    bond_messages(Ly, w, in, i, blk, ldb, Ib);
    dispatch_v(K.half, [&](auto x) {
      using X = decltype(x);
      constexpr int N = Lanes<X>::N;
      degree_ranges(K.nl, [&](auto l0, auto l1) {
        this->template bond_sum<X, decltype(l0)::value, decltype(l1)::value>(Ly, w, n, blk + R_Y() * ldb, ldb);
      });
      for (const YTerm& y : Ly.yt) {
        const X c = splat<X>(y.cg);
        const T* M = w.M.data() + (size_t(y.r) * n_lm_feat + y.lm) * Cp;
        for (int k = 0; k < Cp; k += N) inc<X>(A + size_t(y.o) * Cp + k, c * ld<X>(M + k));
      }
    });
  }
  // the backward of density: dE/dA of atom i -> dE/dr and dE/dY of its bonds (rows R_ER on, added), and the
  // gradient of the neighbours' messages (and of their layer 0 gate factors) into the chunk's halo rows
  void density_back(const Layer& Ly, Work& w, const Input& in, int i, T* blk, int64_t ldb, const T* Ib, const T* gA,
                    T* halo) const {
    const Block& K = Ly.B[0];
    const int n = nact[i], Cp = K.Cp;
    if (n == 0) return;
    const int32_t* slot = bslot.data() + in.off[i];
    const size_t isz = size_t(Ly.nI) * Cp;
    bond_radial<true>(Ly, w, in, i, blk, ldb);
    bond_messages(Ly, w, in, i, blk, ldb, Ib);
    std::memset(w.der.data(), 0, sizeof(T) * size_t(n) * W);
    for (int b = 0; b < n; ++b) {
      w.hp[b] = halo + size_t(slot[b]) * hstride;
      w.gf[b] = T(0);
    }
    T *EY = blk + R_EY() * ldb, *ER = blk + R_ER() * ldb;
    dispatch_v(K.half, [&](auto x) {
      using X = decltype(x);
      constexpr int N = Lanes<X>::N;
      std::memset(w.M.data(), 0, sizeof(T) * isz * n_lm_feat);
      for (const YTerm& y : Ly.yt) {
        const X c = splat<X>(y.cg);
        T* M = w.M.data() + (size_t(y.r) * n_lm_feat + y.lm) * Cp;
        for (int k = 0; k < Cp; k += N) inc<X>(M + k, c * ld<X>(gA + size_t(y.o) * Cp + k));
      }
      degree_ranges(K.nl, [&](auto l0, auto l1) {
        this->template bond_back<X, decltype(l0)::value, decltype(l1)::value>(Ly, w, n, blk + R_Y() * ldb, ldb, EY);
      });
      for (int l = 0; l < K.nl; ++l)
        with_const<LMAX_SH + 1>(l, [&](auto lc) { this->template bonds_dY<X, decltype(lc)::value>(Ly, w, n, EY, ldb); });
      sums_over_bonds<X>(w.der.data(), n, [&](int b, T v) __attribute__((always_inline)) { ER[b] += v; });
    });
    if (Ly.bf && gate)
      for (int b = 0; b < n; ++b) w.hp[b][isz] += w.gf[b];
  }

  // C[:m][:Np] = A @ B: A by rows, B in panels of NR columns
  template <int M> static void kernel(int kc, const T* __restrict A, int lda, const T* __restrict B, T* __restrict Cm, int ldc) {
    constexpr int NV = NR / W;
    V c[M][NV];
#pragma GCC unroll 8
    for (int r = 0; r < M; ++r)
#pragma GCC unroll 2
      for (int n = 0; n < NV; ++n) c[r][n] = V{};
    const T* a[M];
#pragma GCC unroll 8
    for (int r = 0; r < M; ++r) a[r] = A + size_t(r) * lda;
    for (int k = 0; k < kc; ++k) {
      V b[NV];
#pragma GCC unroll 2
      for (int n = 0; n < NV; ++n) b[n] = ld<V>(B + n * W);
      B += NR;
#pragma GCC unroll 8
      for (int r = 0; r < M; ++r) {
        const V x = splat<V>(a[r][k]);
#pragma GCC unroll 2
        for (int n = 0; n < NV; ++n) c[r][n] += x * b[n];
      }
    }
#pragma GCC unroll 8
    for (int r = 0; r < M; ++r)
#pragma GCC unroll 2
      for (int n = 0; n < NV; ++n) st<V>(Cm + size_t(r) * ldc + n * W, c[r][n]);
  }
  static void gemm(int m, int K, int Np, const T* A, int lda, const T* Bp, T* Cm, int ldc) {
    static_assert(MR == 6, "kernels of 1 to 6 rows");
    const int parts = (m + MR - 1) / MR;
    for (int p = 0; p < Np / NR; ++p) {
      const T* B = Bp + size_t(p) * K * NR;
      for (int q = 0, i = 0; q < parts; ++q) {
        const int r = (m - i + parts - q - 1) / (parts - q);
        const T* a = A + size_t(i) * lda;
        T* c = Cm + size_t(i) * ldc + size_t(p) * NR;
        switch (r) {
          case 1: kernel<1>(K, a, lda, B, c, ldc); break;
          case 2: kernel<2>(K, a, lda, B, c, ldc); break;
          case 3: kernel<3>(K, a, lda, B, c, ldc); break;
          case 4: kernel<4>(K, a, lda, B, c, ldc); break;
          case 5: kernel<5>(K, a, lda, B, c, ldc); break;
          default: kernel<6>(K, a, lda, B, c, ldc);
        }
        i += r;
      }
    }
  }

  // site energies of the m rows of x (species mu[]), and gx = dE/dx
  // with the core switch: cw the switch of each row; hs the readout's sum over the head, before scale
  void readout(Work& w, int m, const int32_t* mu, double* e, const double* cw, double* hs) const {
    const int H = int(mlp.size());
    for (int h = 0; h < H; ++h) {
      const Dense& D = mlp[h];
      const T* in = h ? w.a[h - 1].data() : w.x.data();
      const int lda = h ? mlp[h - 1].nout_p : F_ld;
      T* z = w.z[h].data();
      gemm(m, D.nin, D.nout_p, in, lda, D.Wf.data(), z, D.nout_p);
      T* a = w.a[h].data();
      T* s = w.s[h].data();
      for (int i = 0; i < m; ++i) {
        const T* b = D.bias.data() + (h == 0 ? size_t(mu[i]) * D.nout_p : 0);
        const size_t at = size_t(i) * D.nout_p;
        for (int n = 0; n < D.nout_p; n += W) {    // a = z sigmoid(z), s = da/dz
          const V zz = ld<V>(z + at + n) + ld<V>(b + n);
          const V sg = splat<V>(T(1)) / (splat<V>(T(1)) + vexp(-zz));
          st<V>(a + at + n, zz * sg);
          st<V>(s + at + n, sg * (splat<V>(T(1)) + zz * (splat<V>(T(1)) - sg)));
        }
      }
    }
    // energies and the gradient at the last layer's pre-activation
    const Dense& DL = mlp.back();
    for (int i = 0; i < m; ++i) {
      const size_t at = size_t(i) * DL.nout_p;
      const T *hd = head.data() + size_t(mu[i]) * DL.nout_p, *a = w.a[H - 1].data() + at, *s = w.s[H - 1].data() + at;
      T* g = w.g[H - 1].data() + at;
      const V sc = splat<V>(T(cw ? scale * cw[i] : scale));
      V acc{};
      for (int n = 0; n < DL.nout_p; n += W) {
        const V hv = ld<V>(hd + n);
        acc += hv * ld<V>(a + n);
        st<V>(g + n, (sc * hv) * ld<V>(s + n));
      }
      hs[i] = double(hsum(acc));
      e[i] = hs[i] * scale + e0[mu[i]];
    }
    for (int h = H - 1; h >= 0; --h) {
      const Dense& D = mlp[h];
      T* gin = h ? w.g[h - 1].data() : w.gx.data();
      const int ldg = h ? mlp[h - 1].nout_p : mlp[0].nin_p;
      gemm(m, D.nout, D.nin_p, w.g[h].data(), D.nout_p, D.Wb.data(), gin, ldg);
      if (h) {                                       // through the previous activation
        const T* s = w.s[h - 1].data();
        for (size_t n = 0; n < size_t(m) * ldg; n += W) st<V>(gin + n, ld<V>(gin + n) * ld<V>(s + n));
      }
    }
  }

  // the last layer's projections: per degree Pg (2l+1 rows of rp), the bispectrum's base rows in Pb:
  // out[m][:] = sum_f sum_c A[rows[f][m]][c] W[f][c][:], both side by side in one product
  void gram_project(const Block& K, Work& w, const T* A, T* Pg, T* Pb) const {
    const Gram& g = gram;
    const Block& Bk = g.bis;
    const T* a[2 * LMAX_SH + 1];
    T *c[2 * LMAX_SH + 1], *in = w.gin.data(), *out = w.gout.data();
    for (int l = 0; l <= lmax_feat; ++l) {
      const int nm = 2 * l + 1, nf = int(g.rows[l].size()) / nm, ldi = int(round_up(nf * K.C, W)) + W;
      for (int m = 0; m < nm; ++m) {
        for (int f = 0; f < nf; ++f)               // ascending columns: the next one covers the spare lanes
          copy_lanes(in + size_t(m) * ldi + f * K.C, A + size_t(g.rows[l][size_t(f) * nm + m]) * K.Cp, K.C);
        a[m] = in + size_t(m) * ldi;
        c[m] = out + size_t(m) * g.wp;
      }
      small(false, nm, g.wp, nf * K.C, a, 1, g.Wf[l].data(), g.wp, c, false);
      for (int m = 0; m < nm; ++m) {
        std::memcpy(Pg + g.poff[l] + size_t(m) * g.rp, c[m], sizeof(T) * g.r);
        std::memcpy(Pb + size_t(l * l + m) * Bk.Cp, c[m] + g.r, sizeof(T) * g.rb);
      }
    }
  }
  // the last layer's features from its A: its scalars, the Gram matrices, the bispectrum.  Pg and Pb (all its
  // rows) are kept for gram_back
  void gram_forward(const Block& K, Work& w, const T* A, T* Pg, T* Pb, T* x) const {
    const Gram& g = gram;
    copy_features(K, A, x);
    std::memset(Pb, 0, sizeof(T) * size_t(g.bis.nbase) * g.bis.Cp);
    gram_project(K, w, A, Pg, Pb);
    for (int l = 0; l <= lmax_feat; ++l) {
      const T* P = Pg + g.poff[l];
      T* out = w.tri.data();                       // the upper triangle; whole vectors, the next row over the spare lanes
      for (int i = 0; i < g.r; out += g.r - i, ++i)
        for (int j = i; j < g.r; j += W) {
          V acc{};
          for (int m = 0; m <= 2 * l; ++m) acc += splat<V>(P[size_t(m) * g.rp + i]) * ld<V>(P + size_t(m) * g.rp + j);
          st<V>(out + (j - i), acc);
        }
      std::memcpy(x + g.foff + l * g.npair, w.tri.data(), sizeof(T) * g.npair);
    }
    products_forward(g.bis, Pb);
    copy_features(g.bis, Pb, x);
  }
  // gx (the features' gradient) -> gA of the last layer (nbase rows)
  void gram_back(const Block& K, Work& w, const T* Pg, const T* Pb, const T* gx, T* gA) const {
    const Gram& g = gram;
    const Block& Bk = g.bis;
    T *in = w.gin.data(), *out = w.gout.data(), *gPb = w.gPb.data(), *Gs = w.Gs.data();
    std::memset(gPb, 0, sizeof(T) * size_t(Bk.nrows) * Bk.Cp);
    add_features(Bk, gx, gPb);
    products_backward(Bk, Pb, gPb);
    std::memset(gA, 0, sizeof(T) * size_t(K.nbase) * K.Cp);
    add_features(K, gx, gA);
    const int r = g.r;
    const T* a[2 * LMAX_SH + 1];
    T* d[2 * LMAX_SH + 1];
    for (int l = 0; l <= lmax_feat; ++l) {
      const T* gg = gx + g.foff + l * g.npair;
      for (int i = 0; i < r; ++i) {
        Gs[size_t(i) * g.rp + i] = 2 * *gg++;
        for (int j = i + 1; j < r; ++j, ++gg) {
          Gs[size_t(i) * g.rp + j] = *gg;
          Gs[size_t(j) * g.rp + i] = *gg;
        }
      }
      const int nm = 2 * l + 1, nf = int(g.rows[l].size()) / nm, ldi = int(round_up(g.r + g.rb, W)) + W, ldo = nf * K.Cp;
      for (int m = 0; m < nm; ++m) {
        a[m] = Pg + g.poff[l] + size_t(m) * g.rp;
        d[m] = in + size_t(m) * ldi;
      }
      small(g.half, nm, g.rp, r, a, 1, Gs, g.rp, d, false);
      for (int m = 0; m < nm; ++m) {
        std::memcpy(d[m] + r, gPb + size_t(l * l + m) * Bk.Cp, sizeof(T) * g.rb);
        a[m] = d[m];
        d[m] = out + size_t(m) * ldo;
      }
      small(K.half, nm, ldo, r + g.rb, a, 1, g.Wb[l].data(), ldo, d, false);
      for (int f = 0; f < nf; ++f)
        for (int m = 0; m < nm; ++m) {
          T *t = gA + size_t(g.rows[l][size_t(f) * nm + m]) * K.Cp, *o = d[m] + f * K.Cp;
          for (int k = 0; k < K.Cp; k += HN) inc<H>(t + k, ld<H>(o + k));
        }
    }
  }

  void prepare(int n, int64_t n_cand, int nthreads) {
    Abuf.resize(L);
    Ibuf.resize(L);
    gfeat.resize(L);
    for (int t = 0; t < L; ++t) {
      const Layer& Ly = lay[t];
      if (t < L - 1) {
        Abuf[t].reserve(size_t(n) * Ly.asz);
        gfeat[t].reserve(size_t(n) * Ly.gsz);
      }
      if (t >= 1) Ibuf[t].reserve(size_t(n) * Ly.nI * Ly.B[0].Cp);
    }
    nact.reserve(size_t(n));
    nseg.reserve(size_t(n));
    boff.reserve(size_t(n));
    const size_t nc = size_t(std::max<int64_t>(n_cand, 1));
    act.reserve(nc);
    nbr.reserve(nc);
    bslot.reserve(nc);
    seg_sp.reserve(nc);
    seg_end.reserve(nc);
    dvec.reserve(3 * nc);
    eat.reserve(size_t(n));
    if (gate) fgate.reserve(size_t(L) * n);
    if (core) {
      core_c.reserve(size_t(n));
      core_dc.reserve(size_t(n));
    }
    if (int(work.size()) < nthreads) work.resize(nthreads);
  }
  void prepare_work(Work& w, int n, int nchunk, int maxdeg) const {
    const int d = int(round_up(std::max(maxdeg, 1), W)) + W;
    w.x.reserve(size_t(MB) * F_ld);
    w.gx.reserve(size_t(MB) * mlp[0].nin_p);
    const int H_ = int(mlp.size());
    if (int(w.z.size()) < H_) {
      w.z.resize(H_);
      w.a.resize(H_);
      w.s.resize(H_);
      w.g.resize(H_);
    }
    for (int h = 0; h < H_; ++h)
      for (auto* v : {&w.z[h], &w.a[h], &w.s[h], &w.g[h]}) v->reserve(size_t(MB) * mlp[h].nout_p);
    size_t rows = 0;
    for (const Layer& Ly : lay)
      for (const Block& K : Ly.B) rows = std::max(rows, size_t(K.nrows) * K.Cp);
    w.P.reserve(rows);
    w.gP.reserve(rows);
    w.gI.reserve(size_t(MB) * hstride);
    w.blockA.reserve(size_t(MB) * lay[L - 1].asz);
    if (!w.gA0.p) w.gA0.zeros(lay[0].asz);        // the spare columns between layer 0's blocks stay zero
    for (int t = 1; t < L; ++t) {
      const Layer& Ly = lay[t];
      const Block& K = Ly.B[0];
      w.cat.reserve(Ly.catsz);
      const size_t is = d * bond_stride(size_t(Ly.nI) * K.Cp);
      w.R.reserve(d * radial_stride());
      w.dR.reserve(d * radial_stride());
      w.Ie.reserve(is);
      w.M.reserve(size_t(Ly.nI) * n_lm_feat * K.Cp);
      w.gAt.reserve(Ly.asz);
    }
    w.der.reserve(size_t(d) * W);
    w.tq.reserve(size_t(d) * W);
    w.sy.reserve(size_t(nbf * nbf) * d);
    w.fj.reserve(d);
    w.gf.reserve(d);
    if (squash) w.dx.reserve(size_t(MB) * F_ld);
    w.ga.reserve(size_t(d) * nbp);
    w.Al.reserve(size_t(2 * lmax + 1) * round_up(chan[0], W) + W);
    w.G.reserve(size_t(std::min(d, S)) * n_lm * nbp);
    w.dG.reserve(size_t(std::min(d, S)) * n_lm * nbp);
    w.er.reserve(size_t(1 + n_lm) * (d + W));
    if (!w.Pg.p || w.Pg.n < MB * gram.psz + W) w.Pg.zeros(MB * gram.psz + W);  // the triangle's vectors read past a row's end
    {
      size_t in = 0, out = 0;
      const Block& K = lay[L - 1].B[0];
      for (int l = 0; l <= lmax_feat; ++l) {
        const size_t nm = 2 * l + 1, nf = gram.rows[l].size() / nm;
        in = std::max(in, nm * (std::max<size_t>(nf * K.C, gram.r + gram.rb) + 2 * W));
        out = std::max(out, nm * std::max<size_t>(gram.wp, nf * K.Cp));
      }
      w.gin.reserve(in);
      w.gout.reserve(out);
    }
    if (!w.Gs.p) w.Gs.zeros(size_t(gram.r) * gram.rp);
    w.tri.reserve(size_t(gram.npair) + 2 * W);
    w.Pb.reserve(size_t(MB) * gram.bis.nrows * gram.bis.Cp);
    w.gPb.reserve(size_t(gram.bis.nrows) * gram.bis.Cp);
    if (int(w.rows.size()) < d) {
      w.rows.resize(d);
      w.msg.resize(d);
      w.hp.resize(d);
      w.r2.resize(d);
      w.tmp.resize(d);
    }
    w.count.assign(std::max(nchunk, S), 0);
    if (int(w.stamp.size()) < n) {
      w.stamp.assign(n, 0);
      w.slot.resize(n);
      w.epoch = 0;
    }
  }
  void copy_features(const Block& Ly, const T* P, T* x) const {
    for (size_t f = 0; f < Ly.frows.size(); ++f)
      std::memcpy(x + Ly.foff + f * Ly.C, P + size_t(Ly.frows[f]) * Ly.Cp, sizeof(T) * Ly.C);
  }
  void add_features(const Block& Ly, const T* gx, T* gP) const {
    for (size_t f = 0; f < Ly.frows.size(); ++f)
      add_lanes(gP + size_t(Ly.frows[f]) * Ly.Cp, gx + Ly.foff + f * Ly.C, Ly.C);
  }

  // FILTER: the candidates of atom i inside rcut, by species; ZBL
  void filter_atom(Work& w, const Input& in, int i) {
    const int64_t o0 = in.off[i];
    const int nc = int(in.off[i + 1] - o0), mi = in.mu[i];
    const double rc2 = rcut * rcut, px = in.pos[3 * i], py = in.pos[3 * i + 1], pz = in.pos[3 * i + 2];
    const double* pair_rc2 = vc_rc2.empty() ? nullptr : vc_rc2.data() + size_t(mi) * S;
    int32_t *bonds = act.data() + o0, *nj = nbr.data() + o0, *tmp = w.tmp.data();
    const int32_t* cj = in.cj + o0;
    const double* sh = in.csh + 3 * o0;
    double* r2s = w.r2.data();
    for (int c = 0; c < nc; ++c) {
      const double* pj = in.pos + 3 * size_t(cj[c]);
      const double vx = pj[0] - px + sh[3 * c], vy = pj[1] - py + sh[3 * c + 1], vz = pj[2] - pz + sh[3 * c + 2];
      r2s[c] = vx * vx + vy * vy + vz * vz;
    }
    int n = 0;
    if (pair_rc2) {
      for (int c = 0; c < nc; ++c) {
        tmp[n] = c;
        n += int(r2s[c] < rc2) & int(r2s[c] < pair_rc2[in.mu[cj[c]]]);
      }
    } else {
      for (int c = 0; c < nc; ++c) {
        tmp[n] = c;
        n += int(r2s[c] < rc2);
      }
    }
    // species in the order they appear, their bonds in the order of the list
    int32_t *sp = seg_sp.data() + o0, *end = seg_end.data() + o0;
    int ns = 0;
    int32_t* count = w.count.data();
    for (int b = 0; b < n; ++b) {
      const int mu = in.mu[cj[tmp[b]]];
      if (count[mu]++ == 0) sp[ns++] = mu;
    }
    for (int s = 0, at = 0; s < ns; ++s) {
      const int m = count[sp[s]];
      count[sp[s]] = at;
      at += m;
      end[s] = at;
    }
    for (int b = 0; b < n; ++b) {
      const int c = tmp[b], j = cj[c], at = count[in.mu[j]]++;
      bonds[at] = int32_t(o0 + c);
      nj[at] = j;
    }
    for (int s = 0; s < ns; ++s) count[sp[s]] = 0;
    nact[i] = n;
    nseg[i] = ns;
    double ez = 0.0;
    for (int b = 0; b < n; ++b) {
      const int64_t c = bonds[b];
      T* dv = dvec.data() + 3 * c;
      dv[0] = dv[1] = dv[2] = T(0);
      if (!zbl) continue;
      const double r2 = r2s[c - o0], rmax = zbl_rmax[size_t(mi) * S + in.mu[nj[b]]];
      if (r2 >= rmax * rmax) continue;
      const double r = std::max(std::sqrt(r2), 1e-8);
      double e, de;
      repulsion(r, zbl_z[mi], zbl_z[in.mu[nj[b]]], rmax, &e, &de);
      ez += 0.5 * e;
      const double *pj = in.pos + 3 * size_t(nj[b]), *s = in.csh + 3 * c;
      dv[0] = T(0.5 * de * (pj[0] - px + s[0]) / r);
      dv[1] = T(0.5 * de * (pj[1] - py + s[1]) / r);
      dv[2] = T(0.5 * de * (pj[2] - pz + s[2]) / r);
    }
    eat[i] = ez;
    if (core) {
      const double u = std::min(std::max(ez / zc, 0.0), 1.0), v = 1.0 - u;
      core_c[i] = 1.0 - u * u * u * (10.0 - 15.0 * u + 6.0 * u * u);
      core_dc[i] = -30.0 * u * u * v * v / zc;
    }
  }
  // the neighbours of a chunk, a halo row each, ordered by their own chunk; every bond's row
  void chunk_halo(Work& w, const Input& in, Chunk& ck) {
    ck.atoms.clear();
    ck.to.clear();
    if (++w.epoch == INT32_MAX) {
      std::fill(w.stamp.begin(), w.stamp.end(), 0);
      w.epoch = 1;
    }
    std::vector<int32_t>& seen = w.list;
    seen.clear();
    int nb_ = 0;
    for (int i = ck.i0; i < ck.i1; ++i) {
      const int32_t* nj = nbr.data() + in.off[i];
      boff[i] = nb_;
      nb_ += nact[i];
      for (int b = 0; b < nact[i]; ++b) {
        const int j = nj[b];
        if (w.stamp[j] == w.epoch) continue;
        w.stamp[j] = w.epoch;
        seen.push_back(j);
        const int tc = j / MB;
        if (w.count[tc]++ == 0) ck.to.push_back({tc, 0, 0});
      }
    }
    ck.ld = round_up(nb_, W) + W;
    while (ck.ld * int64_t(sizeof(T)) % 512 == 0) ck.ld += W;
    std::sort(ck.to.begin(), ck.to.end());
    int at = 0;
    for (auto& e : ck.to) {
      e[1] = at;
      e[2] = w.count[e[0]];
      w.count[e[0]] = at;
      at += e[2];
    }
    ck.atoms.resize(seen.size());
    for (int j : seen) {
      const int k = w.count[j / MB]++;
      w.slot[j] = k;
      ck.atoms[k] = j;
    }
    for (auto& e : ck.to) w.count[e[0]] = 0;
    for (int i = ck.i0; i < ck.i1; ++i) {
      const int32_t* nj = nbr.data() + in.off[i];
      int32_t* s = bslot.data() + in.off[i];
      for (int b = 0; b < nact[i]; ++b) s[b] = w.slot[nj[b]];
    }
  }

  // the gradient of the messages of a chunk's atoms, gathered from the halo rows of every chunk that has them
  void gather_messages(Work& w, int c, const T* hal) const {
    const Chunk& ck = chunks[c];
    std::memset(w.gI.data(), 0, sizeof(T) * size_t(ck.i1 - ck.i0) * hstride);
    for (const auto& e : from[c]) {
      const Chunk& src = chunks[e[0]];
      for (int s = e[1]; s < e[1] + e[2]; ++s) {
        T* d = w.gI.data() + size_t(src.atoms[s] - ck.i0) * hstride;
        const T* h = hal + (src.halo + s) * hstride;
        for (size_t k = 0; k < hstride; k += W) inc<V>(d + k, ld<V>(h + k));
      }
    }
  }
  // atom k's dE/dA of layer t from its message's gradient (of layer t+1) and its features': into gA
  void back_atom(Work& w, const Input& in, int t, int k, const T* gI, T* gA) const {
    const Layer &Ly = lay[t], &Ln = lay[t + 1];
    const T* A = Abuf[t].data() + size_t(k) * Ly.asz;
    T *gP = w.gP.data(), *P = w.P.data();
    reduce_bwd(t + 1, gI, w.cat.data());
    for (size_t bi = 0; bi < Ly.B.size(); ++bi) {
      const Block& K = Ly.B[bi];
      std::memset(gP, 0, sizeof(T) * size_t(K.nrows) * K.Cp);
      const T* gf = gfeat[t].data() + size_t(k) * Ly.gsz + K.goff;
      for (size_t f = 0; f < K.frows.size(); ++f) {
        T* d = gP + size_t(K.frows[f]) * K.Cp;
        for (int q = 0; q < K.Cp; q += HN) inc<H>(d + q, ld<H>(gf + f * K.Cp + q));
      }
      reduce_get(t + 1, int(bi), w.cat.data(), gP);
      std::memcpy(P, A + K.aoff, sizeof(T) * size_t(K.nbase) * K.Cp);
      products_forward(K, P);
      products_backward(K, P, gP);
      std::memcpy(gA + K.aoff, gP, sizeof(T) * size_t(K.nbase) * K.Cp);
    }
    if (gate) gate_back(t, fgate[size_t(t) * in.n + k], A, gA, t == 0 ? double(gI[size_t(Ln.nI) * Ln.B[0].Cp]) : 0.0);
  }
  // atom i's message to layer t+1 from its bond sums A of layer t
  void message(Work& w, int t, int i, const T* A) {
    const Layer &Ly = lay[t], &Ln = lay[t + 1];
    const size_t isz = size_t(Ln.nI) * Ln.B[0].Cp;
    T* I = Ibuf[t + 1].data() + size_t(i) * isz;
    std::memset(I, 0, sizeof(T) * isz);
    for (size_t bi = 0; bi < Ly.B.size(); ++bi) {
      const Block& K = Ly.B[bi];
      std::memcpy(w.P.data(), A + K.aoff, sizeof(T) * size_t(K.nbase) * K.Cp);
      products_forward(K, w.P.data());
      reduce_put(t + 1, int(bi), w.P.data(), w.cat.data());
    }
    reduce_fwd(t + 1, w.cat.data(), I);
  }

  // f(c) for every chunk c, called by every thread of the team: its own share first (the same in every stage: the
  // data stay in its caches), then what is left of the others'
  template <typename F> void each_chunk(int stage, int tid, int nthreads, int nchunk, F&& f) {
    for (int k = 0; k < nthreads; ++k) {
      const int t = (tid + k) % nthreads, end = int(int64_t(nchunk) * (t + 1) / nthreads);
      std::atomic<int>& next = taken[(size_t(stage) * nthreads + t) * 16];
      for (int c; next.load(std::memory_order_relaxed) < end && (c = next.fetch_add(1)) < end;) f(c);
    }
  }

  // mode 0: everything. Split for an external readout: mode 1 stops after the features (xio, float [n][F]),
  // mode 2 resumes from the state mode 1 left with the readout's head sums hs_in[n] and scale * dE/dx gx_in[n][F]
  // (the same input and thread count). The last layer's forward is run again in mode 2.
  int compute(const Input& in, double* energy, double* e_atoms, double* forces, double* virial, int64_t* nbonds,
              int nthreads, int mode = 0, float* xio = nullptr, const float* hs_in = nullptr,
              const float* gx_in = nullptr) {
    const bool resume = mode == 2;
    const int n = in.n;
    const int64_t n_cand = in.off[n];
    if (nthreads <= 0) {
#ifdef _OPENMP
      nthreads = omp_get_max_threads();
#else
      nthreads = 1;
#endif
    }
    nthreads = std::max(1, std::min(nthreads, (n + 7) / 8));     // at least 8 atoms per thread
    // chunks of atoms, the unit of the schedule and of the readout: a whole number of register blocks, enough
    // chunks for every thread (above 48 rows at least eight each, for the dynamic schedule)
    MB = int(std::min<int64_t>(mb_max, round_up((n + nthreads - 1) / nthreads, MR)));
    MB = std::max({std::min<int>(MB, 48), std::min<int>(MB, int(round_up(n / (8 * nthreads), MR))), MR});
    const int per = (n + MB * nthreads - 1) / (MB * nthreads);    // chunks per thread: equal shares
    MB = int(round_up((n + per * nthreads - 1) / (per * nthreads), MR));
    const int nchunk = (n + MB - 1) / MB;
    if (!resume) {
      hstride = 0;
      for (int t = 1; t < L; ++t) hstride = std::max(hstride, size_t(lay[t].nI) * lay[t].B[0].Cp + 1);
      hstride = size_t(round_up(int64_t(hstride), W));
      prepare(n, n_cand, nthreads);
      build_pairs(in);
      int maxdeg = 0;
      for (int i = 0; i < n; ++i) maxdeg = std::max<int>(maxdeg, int(in.off[i + 1] - in.off[i]));
      for (int t = 0; t < nthreads; ++t) prepare_work(work[t], n, nchunk, maxdeg);
      chunks.resize(nchunk);
      from.resize(nchunk);
    }
    std::string err;
    double clk[6];
    auto now = []() {
#ifdef _OPENMP
      return omp_get_wtime();
#else
      return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
    };
    clk[0] = now();
    if (resume) clk[1] = clk[2] = clk[0];
    else {
#pragma omp parallel for num_threads(nthreads) schedule(static)
      for (int c = 0; c < nchunk; ++c) {
        try {
#ifdef _OPENMP
          Work& w = work[omp_get_thread_num()];
#else
          Work& w = work[0];
#endif
          Chunk& ck = chunks[c];
          ck.i0 = c * MB;
          ck.i1 = std::min(n, ck.i0 + MB);
          for (int i = ck.i0; i < ck.i1; ++i) filter_atom(w, in, i);
          chunk_halo(w, in, ck);
        } catch (const std::exception& e) {
#pragma omp critical
          err = e.what();
        }
      }
      if (!err.empty()) throw std::runtime_error(err);
      // where each chunk's rows start (outside OpenMP: an allocation failure must reach the caller)
      int64_t g = 0, h = 0;
      for (auto& f : from) f.clear();
      for (int c = 0; c < nchunk; ++c) {
        Chunk& ck = chunks[c];
        ck.geo = g;
        ck.halo = h;
        g += geo_rows() * ck.ld;
        h += int64_t(ck.atoms.size());
        for (const auto& e : ck.to) from[e[0]].push_back({c, e[1], e[2]});
      }
      geo.reserve(size_t(std::max<int64_t>(g, 1)));
      for (int k = 0; k < (L > 2 ? 2 : 1); ++k) hal[k].reserve(size_t(std::max<int64_t>(h, 1)) * hstride);
    }
    // the halo rows of layer t: two sets where a stage reads one layer's and writes another's
    auto halo_of = [&](int t) { return hal[L > 2 ? t & 1 : 0].data(); };
    std::vector<double> virs(size_t(nthreads) * 16, 0.0);        // per thread, on cache lines of its own
    taken = std::vector<std::atomic<int>>(size_t(2 * L) * nthreads * 16);
    for (int k = 0; k < 2 * L * nthreads; ++k) taken[size_t(k) * 16] = int(int64_t(nchunk) * (k % nthreads) / nthreads);
#pragma omp parallel num_threads(nthreads)
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      Work& w = work[tid];
      const bool t0 = tid == 0;
      try {
        if (!resume) {
          // PRE: geometry; layer 0 and the first message
          each_chunk(0, tid, nthreads, nchunk, [&](int c) {
            const Chunk& ck = chunks[c];
            T* blk = geo.data() + ck.geo;
            chunk_geometry(in, ck, blk);
            for (int i = ck.i0; i < ck.i1; ++i) {
              T* A = Abuf[0].data() + size_t(i) * lay[0].asz;
              layer0_density(w, in, i, blk + boff[i], ck.ld, A);
              if (gate) fgate[i] = gate_apply(0, A);
              message(w, 0, i, A);
            }
          });
#pragma omp barrier
          if (t0) clk[1] = now();
          // MID: layers 1 .. L-2
          for (int t = 1; t < L - 1; ++t) {
            each_chunk(t, tid, nthreads, nchunk, [&](int c) {
              const Chunk& ck = chunks[c];
              for (int i = ck.i0; i < ck.i1; ++i) {
                T* A = Abuf[t].data() + size_t(i) * lay[t].asz;
                density(lay[t], w, in, i, geo.data() + ck.geo + boff[i], ck.ld, Ibuf[t].data(), A);
                if (gate) fgate[size_t(t) * n + i] = gate_apply(t, A);
                message(w, t, i, A);
              }
            });
#pragma omp barrier
          }
          if (t0) clk[2] = now();
        }
        // LAST: the last layer, the features, the readout, back through the last layer's bonds
        // mode 3 (prepare) stops before it: finish() computes the last layer anyway
        if (mode != 3) {
        const int tl = L - 1;
        const Layer& LL = lay[tl];
        each_chunk(L - 1, tid, nthreads, nchunk, [&](int c) {
          const Chunk& ck = chunks[c];
          const int i0 = ck.i0, m = ck.i1 - i0;
          T* blk = geo.data() + ck.geo;
          T* x = w.x.data();
          T* P = w.P.data();
          const size_t pbs = size_t(gram.bis.nrows) * gram.bis.Cp;
          for (int r = 0; r < m; ++r) {
            const int i = i0 + r;
            T* A = w.blockA.data() + size_t(r) * LL.asz;
            T* xr = x + size_t(r) * F_ld;
            density(LL, w, in, i, blk + boff[i], ck.ld, Ibuf[tl].data(), A);
            if (gate) fgate[size_t(tl) * n + i] = gate_apply(tl, A);
            gram_forward(LL.B[0], w, A, w.Pg.data() + r * gram.psz, w.Pb.data() + r * pbs, xr);
            for (int k = F; k < F_ld; ++k) xr[k] = T(0);
            for (int t = 0; t < tl && !resume; ++t)
              for (const Block& K : lay[t].B) {
                std::memcpy(P, Abuf[t].data() + size_t(i) * lay[t].asz + K.aoff, sizeof(T) * size_t(K.nbase) * K.Cp);
                products_forward(K, P);
                copy_features(K, P, xr);
              }
          }
          if (squash)
            for (int r = 0; r < m; ++r) {
              T* xr = x + size_t(r) * F_ld;
              T* dxr = w.dx.data() + size_t(r) * F_ld;
              for (int k = 0; k < F; ++k) {
                const T v = (xr[k] - fmean[k]) / fstd[k], u = v / T(tau), q = T(1) + u * u, s = T(1) / std::sqrt(q);
                xr[k] = v * s;
                dxr[k] = s / q / fstd[k];
              }
            }
          if (mode == 1) {
            for (int r = 0; r < m; ++r)
              for (int k = 0; k < F; ++k) xio[size_t(i0 + r) * F + k] = float(x[size_t(r) * F_ld + k]);
            return;
          }
          double eb[512], hs[512];
          if (resume) {
            for (int r = 0; r < m; ++r) {
              const int i = i0 + r;
              hs[r] = double(hs_in[i]);
              eb[r] = hs[r] * scale + e0[in.mu[i]];
              T* g = w.gx.data() + size_t(r) * mlp[0].nin_p;
              const T cwi = T(core ? core_c[i] : 1.0);
              for (int k = 0; k < F; ++k) g[k] = T(gx_in[size_t(i) * F + k]) * cwi;
            }
          } else {
            const double tr = t0 ? now() : 0.0;
            readout(w, m, in.mu + i0, eb, core ? core_c.data() + i0 : nullptr, hs);
            if (t0) timers[5] += now() - tr;
          }
          T* halo = halo_of(tl) + ck.halo * hstride;
          std::memset(halo, 0, sizeof(T) * ck.atoms.size() * hstride);
          for (int r = 0; r < m; ++r) {
            const int i = i0 + r;
            const double el = core ? hs[r] * scale : 0.0;      // the learned energy, which the core switch scales
            if (core) eb[r] = el * core_c[i] + e0[in.mu[i]];
            eat[i] += eb[r];
            T* gx = w.gx.data() + size_t(r) * mlp[0].nin_p;
            if (squash)
              for (int k = 0; k < F; ++k) gx[k] *= w.dx[size_t(r) * F_ld + k];
            if (core && core_dc[i] != 0.0) {         // the ZBL energy of the atom also scales the learned one
              const T wz = T(1.0 + el * core_dc[i]);
              for (int b = 0; b < nact[i]; ++b) {
                T* dv = dvec.data() + 3 * size_t(act[in.off[i] + b]);
                dv[0] *= wz;
                dv[1] *= wz;
                dv[2] *= wz;
              }
            }
            for (int t = 0; t < tl; ++t)          // the earlier layers' feature gradients, as rows
              for (const Block& K : lay[t].B) {
                T* gf = gfeat[t].data() + size_t(i) * lay[t].gsz + K.goff;
                std::memset(gf, 0, sizeof(T) * K.frows.size() * K.Cp);
                for (size_t f = 0; f < K.frows.size(); ++f)
                  std::memcpy(gf + f * K.Cp, gx + K.foff + f * K.C, sizeof(T) * K.C);
              }
            T* gA = w.gAt.data();
            gram_back(LL.B[0], w, w.Pg.data() + r * gram.psz, w.Pb.data() + r * pbs, gx, gA);
            if (gate) gate_back(tl, fgate[size_t(tl) * n + i], w.blockA.data() + size_t(r) * LL.asz, gA, 0.0);
            density_back(LL, w, in, i, blk + boff[i], ck.ld, Ibuf[tl].data(), gA, halo);
          }
        });
        }  // mode != 3
#pragma omp barrier
        if (t0) clk[3] = now();
        if (mode != 1 && mode != 3) {
          // BACK: layers L-2 .. 0, each through its products, then its bonds
          for (int t = L - 2; t >= 0; --t) {
            each_chunk(L + (L - 2 - t), tid, nthreads, nchunk, [&](int c) {
              const Chunk& ck = chunks[c];
              T* blk = geo.data() + ck.geo;
              gather_messages(w, c, halo_of(t + 1));
              T* halo = t ? halo_of(t) + ck.halo * hstride : nullptr;
              if (t) std::memset(halo, 0, sizeof(T) * ck.atoms.size() * hstride);
              T* gA = t ? w.gAt.data() : w.gA0.data();
              for (int k = ck.i0; k < ck.i1; ++k) {
                if (nact[k] == 0) continue;          // no bonds: no forces
                back_atom(w, in, t, k, w.gI.data() + size_t(k - ck.i0) * hstride, gA);
                if (t) {
                  density_back(lay[t], w, in, k, blk + boff[k], ck.ld, Ibuf[t].data(), gA, halo);
                } else {
                  layer0_dG(w, in, k, gA);
                  finish_bonds(w, in, k, blk + boff[k], ck.ld);
                }
              }
            });
#pragma omp barrier
          }
          if (t0) clk[4] = now();
          // FORCE: dE/d(bond) of the atom's bonds minus that of their reverses; virial
          double lv[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
#pragma omp for schedule(static)
          for (int k = 0; k < n; ++k) {
            const int nbond = nact[k];
            const int32_t *bonds = act.data() + in.off[k], *nj = nbr.data() + in.off[k];
            double fx = 0, fy = 0, fz = 0;
            for (int b = 0; b < nbond; ++b) {
              const int c = bonds[b], j = nj[b];
              const T* d = dvec.data() + 3 * size_t(c);
              const T* dr = dvec.data() + 3 * size_t(in.rev[c]);
              fx += double(d[0]) - double(dr[0]);
              fy += double(d[1]) - double(dr[1]);
              fz += double(d[2]) - double(dr[2]);
              const double* sh = in.csh + 3 * size_t(c);
              const double v[3] = {in.pos[3 * j] - in.pos[3 * k] + sh[0], in.pos[3 * j + 1] - in.pos[3 * k + 1] + sh[1],
                                   in.pos[3 * j + 2] - in.pos[3 * k + 2] + sh[2]};
              for (int a = 0; a < 3; ++a)
                for (int bb = 0; bb < 3; ++bb) lv[3 * a + bb] += v[a] * double(d[bb]);
            }
            forces[3 * k] = fx;
            forces[3 * k + 1] = fy;
            forces[3 * k + 2] = fz;
          }
          for (int a = 0; a < 9; ++a) virs[size_t(tid) * 16 + a] = lv[a];
        }
      } catch (const std::exception& e) {
#pragma omp critical
        err = e.what();
      }
    }
    if (!err.empty()) throw std::runtime_error(err);
    if (mode == 1 || mode == 3) return 0;
    clk[5] = now();
    for (int k = 0; k < 5; ++k) timers[k] += clk[k + 1] - clk[k];
    double E = 0.0, vir[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    int64_t nbt = 0;
    for (int i = 0; i < n; ++i) {
      E += eat[i];
      nbt += nact[i];
    }
    for (int t = 0; t < nthreads; ++t)
      for (int a = 0; a < 9; ++a) vir[a] += virs[size_t(t) * 16 + a];
    *energy = E;
    *nbonds = nbt;
    if (e_atoms) std::memcpy(e_atoms, eat.data(), sizeof(double) * n);
    std::memcpy(virial, vir, sizeof vir);
    return 0;
  }
};

template <typename T> struct Handle {
  Engine<T> eng;
};

void set_err(char* err, int len, const char* msg) {
  if (err && len > 0) {
    std::strncpy(err, msg, size_t(len) - 1);
    err[len - 1] = '\0';
  }
}

template <typename T>
void* create(const int64_t* I, int64_t nI, const double* D, int64_t nD, char* err, int len) {
  try {
    std::unique_ptr<Handle<T>> h(new Handle<T>());
    Reader rd{I, nI, 0, D, nD, 0};
    h->eng.load(rd);
    return h.release();
  } catch (const std::exception& e) {
    set_err(err, len, e.what());
    return nullptr;
  }
}

template <typename T>
int compute(void* hp, int n, const double* pos, const int32_t* mu, const int64_t* off, const int32_t* cj,
            const double* csh, const int32_t* rev, double* energy, double* e_atoms, double* forces, double* virial,
            int64_t* nbonds, int nthreads, char* err, int len) {
  try {
    auto* h = static_cast<Handle<T>*>(hp);
    typename Engine<T>::Input in{n, pos, mu, off, cj, csh, rev};
    return h->eng.compute(in, energy, e_atoms, forces, virial, nbonds, nthreads);
  } catch (const std::exception& e) {
    set_err(err, len, e.what());
    return 1;
  }
}

template <typename T>
int split(void* hp, int mode, int n, const double* pos, const int32_t* mu, const int64_t* off, const int32_t* cj,
          const double* csh, const int32_t* rev, float* x, const float* hs, const float* gx, double* energy,
          double* e_atoms, double* forces, double* virial, int64_t* nbonds, int nthreads, char* err, int len) {
  try {
    auto* h = static_cast<Handle<T>*>(hp);
    typename Engine<T>::Input in{n, pos, mu, off, cj, csh, rev};
    return h->eng.compute(in, energy, e_atoms, forces, virial, nbonds, nthreads, mode, x, hs, gx);
  } catch (const std::exception& e) {
    set_err(err, len, e.what());
    return 1;
  }
}

}  // namespace

extern "C" {
void* vv_create_f32(const int64_t* I, int64_t nI, const double* D, int64_t nD, char* err, int len) {
  return create<float>(I, nI, D, nD, err, len);
}
void* vv_create_f64(const int64_t* I, int64_t nI, const double* D, int64_t nD, char* err, int len) {
  return create<double>(I, nI, D, nD, err, len);
}
void vv_free_f32(void* h) { delete static_cast<Handle<float>*>(h); }
void vv_free_f64(void* h) { delete static_cast<Handle<double>*>(h); }
int vv_compute_f32(void* h, int n, const double* pos, const int32_t* mu, const int64_t* off, const int32_t* cj,
                   const double* csh, const int32_t* rev, double* energy, double* e_atoms, double* forces,
                   double* virial, int64_t* nbonds, int nthreads, char* err, int len) {
  return compute<float>(h, n, pos, mu, off, cj, csh, rev, energy, e_atoms, forces, virial, nbonds, nthreads, err, len);
}
int vv_compute_f64(void* h, int n, const double* pos, const int32_t* mu, const int64_t* off, const int32_t* cj,
                   const double* csh, const int32_t* rev, double* energy, double* e_atoms, double* forces,
                   double* virial, int64_t* nbonds, int nthreads, char* err, int len) {
  return compute<double>(h, n, pos, mu, off, cj, csh, rev, energy, e_atoms, forces, virial, nbonds, nthreads, err, len);
}
int vv_nfeat_f32(void* h) { return static_cast<Handle<float>*>(h)->eng.F; }
int vv_nfeat_f64(void* h) { return static_cast<Handle<double>*>(h)->eng.F; }
int vv_features_f32(void* h, int n, const double* pos, const int32_t* mu, const int64_t* off, const int32_t* cj,
                    const double* csh, const int32_t* rev, float* x, int nthreads, char* err, int len) {
  double e, v[9];
  int64_t nb;
  return split<float>(h, 1, n, pos, mu, off, cj, csh, rev, x, nullptr, nullptr, &e, nullptr, nullptr, v, &nb, nthreads,
                      err, len);
}
int vv_features_f64(void* h, int n, const double* pos, const int32_t* mu, const int64_t* off, const int32_t* cj,
                    const double* csh, const int32_t* rev, float* x, int nthreads, char* err, int len) {
  double e, v[9];
  int64_t nb;
  return split<double>(h, 1, n, pos, mu, off, cj, csh, rev, x, nullptr, nullptr, &e, nullptr, nullptr, v, &nb, nthreads,
                       err, len);
}
// features() without x and the last layer, for an external readout; finish() computes that layer anyway
int vv_prepare_f32(void* h, int n, const double* pos, const int32_t* mu, const int64_t* off, const int32_t* cj,
                   const double* csh, const int32_t* rev, int nthreads, char* err, int len) {
  double e, v[9];
  int64_t nb;
  return split<float>(h, 3, n, pos, mu, off, cj, csh, rev, nullptr, nullptr, nullptr, &e, nullptr, nullptr, v, &nb,
                      nthreads, err, len);
}
int vv_prepare_f64(void* h, int n, const double* pos, const int32_t* mu, const int64_t* off, const int32_t* cj,
                   const double* csh, const int32_t* rev, int nthreads, char* err, int len) {
  double e, v[9];
  int64_t nb;
  return split<double>(h, 3, n, pos, mu, off, cj, csh, rev, nullptr, nullptr, nullptr, &e, nullptr, nullptr, v, &nb,
                       nthreads, err, len);
}
int vv_finish_f32(void* h, int n, const double* pos, const int32_t* mu, const int64_t* off, const int32_t* cj,
                  const double* csh, const int32_t* rev, const float* hs, const float* gx, double* energy,
                  double* e_atoms, double* forces, double* virial, int64_t* nbonds, int nthreads, char* err, int len) {
  return split<float>(h, 2, n, pos, mu, off, cj, csh, rev, nullptr, hs, gx, energy, e_atoms, forces, virial, nbonds,
                      nthreads, err, len);
}
int vv_finish_f64(void* h, int n, const double* pos, const int32_t* mu, const int64_t* off, const int32_t* cj,
                  const double* csh, const int32_t* rev, const float* hs, const float* gx, double* energy,
                  double* e_atoms, double* forces, double* virial, int64_t* nbonds, int nthreads, char* err, int len) {
  return split<double>(h, 2, n, pos, mu, off, cj, csh, rev, nullptr, hs, gx, energy, e_atoms, forces, virial, nbonds,
                       nthreads, err, len);
}
void vv_timers_f32(void* h, double* out) {
  std::memcpy(out, static_cast<Handle<float>*>(h)->eng.timers, 6 * sizeof(double));
}
void vv_timers_f64(void* h, double* out) {
  std::memcpy(out, static_cast<Handle<double>*>(h)->eng.timers, 6 * sizeof(double));
}
// rev[c]: the pair (j, i, -S) of every pair c = (i, j, S), or -1; those of atom i are off[i] .. off[i + 1]
void vv_reverse_pairs(int n, const int64_t* off, const int32_t* j, const int32_t* S, int64_t* rev) {
  std::fill(rev, rev + off[n], -1);
  for (int i = 0; i < n; ++i)
    for (int64_t c = off[i]; c < off[i + 1]; ++c)
      for (int64_t k = off[j[c]]; rev[c] < 0 && k < off[j[c] + 1]; ++k)
        if (j[k] == i && S[3 * k] == -S[3 * c] && S[3 * k + 1] == -S[3 * c + 1] && S[3 * k + 2] == -S[3 * c + 2]) {
          rev[c] = k;
          rev[k] = c;
        }
}
int vv_max_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}
int vv_version() { return 1; }
}
