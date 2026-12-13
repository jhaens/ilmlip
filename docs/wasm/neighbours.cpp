// Neighbour list for the browser engine: cell bins in the cell's own frame, triclinic and any mix of periodic
// directions. Pairs (i, j, S) with |pos[j] - pos[i] + S.cell| < reach, sorted by i, then j, then S, with the index of
// the reverse pair (j, i, -S). Pairs without a reverse (asymmetric cutoffs) are dropped.
// The output stays in this module's memory (nl_* getters); the caller copies it into the engine.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using i3 = std::array<int32_t, 3>;

struct List {
  std::vector<int32_t> off, cj, rev;
  std::vector<i3> shift;
  std::vector<double> csh;
  double min_d = 0;
} L;

long floor_div(long a, long b) {
  long q = a / b;
  return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
}

void fill_csh(const double* cell) {
  L.csh.resize(3 * L.cj.size());
  for (size_t p = 0; p < L.cj.size(); p++)
    for (int c = 0; c < 3; c++) {
      const i3& s = L.shift[p];
      L.csh[3 * p + c] = s[0] * cell[c] + s[1] * cell[3 + c] + s[2] * cell[6 + c];
    }
}

}  // namespace

extern "C" {

// pbc: 3 flags. rc: nsp x nsp pair cutoffs (null: only reach), kept when d < rc + skin. Returns the pair count, < 0 on error.
int nl_build(int n, const double* pos, const double* cell, const int32_t* pbc, double reach, const int32_t* mu,
             const double* rc, int nsp, double skin) {
  L = List();
  L.off.assign(n + 1, 0);
  if (n <= 0 || !(reach > 0)) return n < 0 ? -1 : 0;

  // frame: periodic axes are the cell vectors, the others unit vectors orthogonal to them
  double B[3][3];
  bool have[3] = {false, false, false};
  for (int k = 0; k < 3; k++)
    if (pbc[k]) for (int c = 0; c < 3; c++) B[k][c] = cell[3 * k + c], have[k] = true;
  for (int k = 0; k < 3; k++) {
    if (have[k]) continue;
    double best = -1, u[3] = {0, 0, 0};
    for (int e = 0; e < 3; e++) {
      double v[3] = {0, 0, 0};
      v[e] = 1;
      for (int j = 0; j < 3; j++) {
        if (!have[j]) continue;
        double nn = 0, dot = 0;
        for (int c = 0; c < 3; c++) nn += B[j][c] * B[j][c], dot += B[j][c] * v[c];
        if (nn <= 0) continue;
        for (int c = 0; c < 3; c++) v[c] -= dot / nn * B[j][c];
      }
      double r = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
      if (r > best) best = r, u[0] = v[0] / r, u[1] = v[1] / r, u[2] = v[2] / r;
    }
    for (int c = 0; c < 3; c++) B[k][c] = u[c];
    have[k] = true;
  }
  // inverse of B: pos = f . B, f = pos . Binv
  double det = B[0][0] * (B[1][1] * B[2][2] - B[1][2] * B[2][1]) - B[0][1] * (B[1][0] * B[2][2] - B[1][2] * B[2][0]) +
               B[0][2] * (B[1][0] * B[2][1] - B[1][1] * B[2][0]);
  if (!(std::fabs(det) > 1e-300)) return -2;
  double I[3][3];
  I[0][0] = (B[1][1] * B[2][2] - B[1][2] * B[2][1]) / det;
  I[0][1] = (B[0][2] * B[2][1] - B[0][1] * B[2][2]) / det;
  I[0][2] = (B[0][1] * B[1][2] - B[0][2] * B[1][1]) / det;
  I[1][0] = (B[1][2] * B[2][0] - B[1][0] * B[2][2]) / det;
  I[1][1] = (B[0][0] * B[2][2] - B[0][2] * B[2][0]) / det;
  I[1][2] = (B[0][2] * B[1][0] - B[0][0] * B[1][2]) / det;
  I[2][0] = (B[1][0] * B[2][1] - B[1][1] * B[2][0]) / det;
  I[2][1] = (B[0][1] * B[2][0] - B[0][0] * B[2][1]) / det;
  I[2][2] = (B[0][0] * B[1][1] - B[0][1] * B[1][0]) / det;

  std::vector<double> f(3 * (size_t)n);
  double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
  for (int i = 0; i < n; i++)
    for (int k = 0; k < 3; k++) {
      double v = pos[3 * i] * I[0][k] + pos[3 * i + 1] * I[1][k] + pos[3 * i + 2] * I[2][k];
      if (!std::isfinite(v)) return -3;
      f[3 * (size_t)i + k] = v;
      lo[k] = std::min(lo[k], v), hi[k] = std::max(hi[k], v);
    }

  // bins: at least reach wide perpendicular to the faces; the bin count is capped by the atom count
  long nb[3], s[3];
  double width[3];  // bin width in fractional units of the axis
  for (int k = 0; k < 3; k++) {
    double col = std::sqrt(I[0][k] * I[0][k] + I[1][k] * I[1][k] + I[2][k] * I[2][k]);
    double face = col > 0 ? 1.0 / col : 1.0;
    if (pbc[k]) {
      nb[k] = std::max(1L, (long)(face / reach));
    } else {
      nb[k] = std::max(1L, (long)((hi[k] - lo[k]) / reach));
    }
    width[k] = 0;
  }
  const long cap = std::max(64L, 2L * n);
  while (nb[0] * nb[1] * nb[2] > cap)
    for (int k = 0; k < 3; k++) nb[k] = std::max(1L, nb[k] / 2);
  for (int k = 0; k < 3; k++) {
    double col = std::sqrt(I[0][k] * I[0][k] + I[1][k] * I[1][k] + I[2][k] * I[2][k]);
    double face = col > 0 ? 1.0 / col : 1.0;
    if (pbc[k]) {
      s[k] = (long)std::ceil(reach * nb[k] / face);
    } else {
      width[k] = std::max((hi[k] - lo[k]) / nb[k], 1e-12) * (1 + 1e-12);
      s[k] = nb[k] == 1 ? 0 : (long)std::ceil(reach / width[k]);
    }
  }

  std::vector<int32_t> bin(n), wrap(3 * (size_t)n, 0);
  for (int i = 0; i < n; i++) {
    long b[3];
    for (int k = 0; k < 3; k++) {
      double v = f[3 * (size_t)i + k];
      if (pbc[k]) {
        long raw = (long)std::floor(v * nb[k]);
        long w = floor_div(raw, nb[k]);
        wrap[3 * (size_t)i + k] = (int32_t)w;
        b[k] = raw - w * nb[k];
      } else {
        b[k] = std::min(nb[k] - 1, std::max(0L, (long)std::floor((v - lo[k]) / width[k])));
      }
    }
    bin[i] = (int32_t)(b[0] + nb[0] * (b[1] + nb[1] * b[2]));
  }
  const long nbins = nb[0] * nb[1] * nb[2];
  std::vector<int32_t> start(nbins + 1, 0), members(n);
  for (int i = 0; i < n; i++) start[bin[i] + 1]++;
  for (long b = 0; b < nbins; b++) start[b + 1] += start[b];
  {
    std::vector<int32_t> at(start.begin(), start.end() - 1);
    for (int i = 0; i < n; i++) members[at[bin[i]]++] = i;
  }

  // positions folded into the cell: pw[j] - pw[i] + t.cell is the separation of image t, S = t + wrap[i] - wrap[j]
  std::vector<double> pw(3 * (size_t)n);
  for (int i = 0; i < n; i++)
    for (int c = 0; c < 3; c++)
      pw[3 * (size_t)i + c] = pos[3 * (size_t)i + c] - (wrap[3 * (size_t)i] * cell[c] + wrap[3 * (size_t)i + 1] * cell[3 + c] +
                                                         wrap[3 * (size_t)i + 2] * cell[6 + c]);
  const double reach2 = reach * reach;
  std::vector<double> lim2;
  if (rc) {
    lim2.resize((size_t)nsp * nsp);
    for (size_t q = 0; q < lim2.size(); q++) lim2[q] = std::min(reach, rc[q] + skin) * std::min(reach, rc[q] + skin);
  }
  struct Cand { int32_t j; i3 S; };
  std::vector<Cand> row;
  double min_d2 = 1e300;
  for (int i = 0; i < n; i++) {
    row.clear();
    long bi = bin[i], bx = bi % nb[0], by = (bi / nb[0]) % nb[1], bz = bi / (nb[0] * nb[1]);
    const double* pi = pw.data() + 3 * (size_t)i;
    const int32_t* wi = wrap.data() + 3 * (size_t)i;
    const double* lim = rc ? lim2.data() + (size_t)(mu ? mu[i] : 0) * nsp : nullptr;
    for (long dz = -s[2]; dz <= s[2]; dz++)
      for (long dy = -s[1]; dy <= s[1]; dy++)
        for (long dx = -s[0]; dx <= s[0]; dx++) {
          long raw[3] = {bx + dx, by + dy, bz + dz}, t[3], tb[3];
          bool ok = true;
          for (int k = 0; k < 3; k++) {
            if (pbc[k]) {
              t[k] = floor_div(raw[k], nb[k]);
              tb[k] = raw[k] - t[k] * nb[k];
            } else {
              t[k] = 0;
              tb[k] = raw[k];
              if (raw[k] < 0 || raw[k] >= nb[k]) ok = false;
            }
          }
          if (!ok) continue;
          long nbin = tb[0] + nb[0] * (tb[1] + nb[1] * tb[2]);
          double o[3];
          for (int c = 0; c < 3; c++) o[c] = t[0] * cell[c] + t[1] * cell[3 + c] + t[2] * cell[6 + c] - pi[c];
          for (int q = start[nbin]; q < start[nbin + 1]; q++) {
            int j = members[q];
            const double* pj = pw.data() + 3 * (size_t)j;
            double v0 = pj[0] + o[0], v1 = pj[1] + o[1], v2 = pj[2] + o[2];
            double d2 = v0 * v0 + v1 * v1 + v2 * v2;
            if (!(d2 < reach2)) continue;
            const int32_t* wj = wrap.data() + 3 * (size_t)j;
            i3 S = {(int32_t)(t[0] + wi[0] - wj[0]), (int32_t)(t[1] + wi[1] - wj[1]), (int32_t)(t[2] + wi[2] - wj[2])};
            if (j == i && S[0] == 0 && S[1] == 0 && S[2] == 0) continue;
            if (lim && !(d2 < lim[mu[j]])) continue;
            row.push_back({(int32_t)j, S});
            min_d2 = std::min(min_d2, d2);
          }
        }
    std::sort(row.begin(), row.end(), [](const Cand& a, const Cand& b) {
      return a.j != b.j ? a.j < b.j : a.S < b.S;
    });
    for (const Cand& c : row) L.cj.push_back(c.j), L.shift.push_back(c.S);
    L.off[i + 1] = (int32_t)L.cj.size();
  }
  size_t total = L.cj.size();
  L.rev.assign(total, -1);

  bool all = true;
  for (int i = 0; i < n; i++)
    for (int p = L.off[i]; p < L.off[i + 1]; p++) {
      int j = L.cj[p];
      const i3& S = L.shift[p];
      i3 m = {-S[0], -S[1], -S[2]};
      int a = L.off[j], b = L.off[j + 1];
      while (a < b) {
        int c = (a + b) / 2;
        if (L.cj[c] < i || (L.cj[c] == i && L.shift[c] < m)) a = c + 1; else b = c;
      }
      if (a < L.off[j + 1] && L.cj[a] == i && L.shift[a] == m) L.rev[p] = a; else all = false;
    }
  if (!all) {
    std::vector<int32_t> map(total, -1), noff(n + 1, 0);
    size_t k = 0;
    for (int i = 0; i < n; i++) {
      for (int p = L.off[i]; p < L.off[i + 1]; p++) if (L.rev[p] >= 0) map[p] = (int32_t)k++;
      noff[i + 1] = (int32_t)k;
    }
    for (size_t p = 0; p < total; p++)
      if (map[p] >= 0) {
        L.cj[map[p]] = L.cj[p], L.shift[map[p]] = L.shift[p], L.rev[map[p]] = map[L.rev[p]];
      }
    total = k;
    L.cj.resize(k), L.shift.resize(k), L.rev.resize(k);
    L.off = noff;
  }
  fill_csh(cell);
  L.min_d = total ? std::sqrt(min_d2) : 1e300;
  return (int)total;
}

// shifts times a new cell, for a changed cell with the same pairs
void nl_set_cell(const double* cell) { fill_csh(cell); }

const int32_t* nl_off() { return L.off.data(); }
const int32_t* nl_cj() { return L.cj.data(); }
const int32_t* nl_rev() { return L.rev.data(); }
const double* nl_csh() { return L.csh.data(); }
double nl_min_distance() { return L.min_d; }

}
