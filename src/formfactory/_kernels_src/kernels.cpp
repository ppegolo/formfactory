// Compiled CPU kernels for formfactory.formfactors.partition.grid_density and
// formfactory.formfactors.partition.atoms: the local auxiliary density evaluator and the Hirshfeld
// free-atom sums, parallelised over points with OpenMP where available, with the GIL released. Both
// reproduce the torch/numpy reference to float64 precision; see
// tests/formfactors/partition/test_kernels.py.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace nb = nanobind;

namespace {

/// Exponent triples ``(i, j, k)`` of the degree-``ell`` monomials, in PySCF's cartesian order --
/// matches ``formfactory.model.basis.cartesian_powers``.
std::vector<std::array<int, 3>> cartesian_powers(int ell) {
  std::vector<std::array<int, 3>> powers;
  powers.reserve((ell + 1) * (ell + 2) / 2);
  for (int i = ell; i >= 0; --i) {
    for (int j = ell - i; j >= 0; --j) {
      powers.push_back({i, j, ell - i - j});
    }
  }
  return powers;
}

double monomial(double dx, double dy, double dz, const std::array<int, 3>& power) {
  double value = 1.0;
  for (int n = 0; n < power[0]; ++n) value *= dx;
  for (int n = 0; n < power[1]; ++n) value *= dy;
  for (int n = 0; n < power[2]; ++n) value *= dz;
  return value;
}

/// Interval ``k`` of ``formfactory.formfactors.partition.atoms.RADII`` that holds ``x`` (``r_first < x <
/// r_last``). The grid is 2000 intervals of 1/2000 Bohr up to 1 Bohr and 7600 of 1/400 Bohr from
/// there to 20 Bohr, so the interval follows from ``x`` without a search.
inline size_t grid_interval(double x) {
  if (x < 1.0) return static_cast<size_t>(x * 2000.0);
  return 2000 + std::min(static_cast<size_t>((x - 1.0) * 400.0), static_cast<size_t>(7599));
}

/// Refuse a radial grid of another length than the one ``grid_interval`` assumes.
inline void check_grid(size_t n_r) {
  if (n_r != 9601)
    throw std::invalid_argument(
        "radii must be formfactory.formfactors.partition.atoms.RADII: 9601 points, 2000 "
        "intervals to 1 Bohr and 7600 to 20 Bohr; got " + std::to_string(n_r) + " points");
}

}  // namespace

using Points = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Mat = nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>;
using IVec = nb::ndarray<const int64_t, nb::shape<-1>, nb::c_contig, nb::device::cpu>;
using DVec = nb::ndarray<const double, nb::shape<-1>, nb::c_contig, nb::device::cpu>;

/// Local auxiliary density at a block of points, from a set of shells.
///
/// Reproduces ``formfactory.formfactors.partition.grid_density.LocalDensity.__call__``'s inner loop: shell ``s``
/// contributes ``R_s(|r - centre_s|) * sum_c poly[s, c] * monomial_c(r - centre_s)``, ``R_s`` the
/// contracted radial function of ``exps``/``ctr`` (zero-padded columns contribute exactly zero).
nb::ndarray<nb::numpy, double, nb::shape<-1>> local_density(
    Points points, Points centres, IVec ell, Mat exps, Mat ctr, Mat poly) {
  const size_t n_points = points.shape(0);
  const size_t n_shells = centres.shape(0);
  const size_t n_prim = exps.shape(1);

  std::vector<std::vector<std::array<int, 3>>> powers_cache;
  int max_ell = 0;
  for (size_t s = 0; s < n_shells; ++s) max_ell = std::max(max_ell, static_cast<int>(ell(s)));
  powers_cache.resize(max_ell + 1);
  for (int l = 0; l <= max_ell; ++l) powers_cache[l] = cartesian_powers(l);

  std::unique_ptr<double[]> rho(new double[n_points]);

  {
    nb::gil_scoped_release release;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long long i = 0; i < static_cast<long long>(n_points); ++i) {
      const double px = points(i, 0), py = points(i, 1), pz = points(i, 2);
      double acc = 0.0;
      for (size_t s = 0; s < n_shells; ++s) {
        const double dx = px - centres(s, 0);
        const double dy = py - centres(s, 1);
        const double dz = pz - centres(s, 2);
        const double r2 = dx * dx + dy * dy + dz * dz;
        double radial = 0.0;
        for (size_t p = 0; p < n_prim; ++p) {
          const double c = ctr(s, p);
          if (c != 0.0) radial += c * std::exp(-exps(s, p) * r2);
        }
        if (radial == 0.0) continue;
        const auto& powers = powers_cache[ell(s)];
        double angular = 0.0;
        for (size_t c = 0; c < powers.size(); ++c) {
          const double coeff = poly(s, c);
          if (coeff != 0.0) angular += coeff * monomial(dx, dy, dz, powers[c]);
        }
        acc += radial * angular;
      }
      rho[i] = acc;
    }
  }

  nb::capsule owner(rho.get(), [](void* p) noexcept { delete[] static_cast<double*>(p); });
  return nb::ndarray<nb::numpy, double, nb::shape<-1>>(rho.release(), {n_points}, owner);
}

/// Hirshfeld denominator and numerator at a block of points: the free-atom density summed over
/// every centre but the last, and that of the last centre, shape ``(n_points, 2)``. The caller
/// lists the atom being partitioned among the other centres too, so the sum is the whole
/// denominator.
///
/// Each free-atom density is the linear interpolation of its element's row of ``table``, tabulated
/// on ``radii`` (which must be ``formfactory.formfactors.partition.atoms.RADII``: see
/// ``grid_interval``), with ``np.interp`` semantics: clamped to the first value below the grid, zero
/// above it, as ``formfactory.formfactors.partition.atoms.free_atom_density``; the sums are taken
/// without the ``(n_points, n_centres)`` intermediates.
nb::ndarray<nb::numpy, double, nb::shape<-1, 2>> free_atom_total_own(
    Points points, Points centres, DVec radii, Mat table, IVec row) {
  const size_t n = points.shape(0);
  const size_t m = centres.shape(0);
  const size_t n_r = radii.shape(0);
  check_grid(n_r);
  const double r_first = radii(0);
  const double r_last = radii(n_r - 1);

  std::unique_ptr<double[]> out(new double[n * 2]);

  {
    nb::gil_scoped_release release;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long long i = 0; i < static_cast<long long>(n); ++i) {
      const double px = points(i, 0), py = points(i, 1), pz = points(i, 2);
      double total = 0.0, own = 0.0;
      for (size_t j = 0; j < m; ++j) {
        const double dx = px - centres(j, 0);
        const double dy = py - centres(j, 1);
        const double dz = pz - centres(j, 2);
        const double x = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (x >= r_last) continue;
        const double* trow = table.data() + static_cast<size_t>(row(j)) * n_r;
        double value;
        if (x <= r_first) {
          value = trow[0];
        } else {
          const size_t k = grid_interval(x);
          const double r0 = radii(k), r1 = radii(k + 1);
          const double t = (x - r0) / (r1 - r0);
          value = trow[k] + t * (trow[k + 1] - trow[k]);
        }
        if (j + 1 < m) {
          total += value;
        } else {
          own = value;
        }
      }
      out[2 * i] = total;
      out[2 * i + 1] = own;
    }
  }

  nb::capsule owner(out.get(), [](void* p) noexcept { delete[] static_cast<double*>(p); });
  return nb::ndarray<nb::numpy, double, nb::shape<-1, 2>>(out.release(), {n, 2}, owner);
}

NB_MODULE(_kernels, m) {
  m.doc() = "Compiled CPU kernels for formfactory.formfactors.partition.grid_density and formfactory.formfactors.partition.atoms.";
  m.def("local_density", &local_density, nb::arg("points"), nb::arg("centres"), nb::arg("ell"),
        nb::arg("exps"), nb::arg("ctr"), nb::arg("poly"));
  m.def("free_atom_total_own", &free_atom_total_own, nb::arg("points"), nb::arg("centres"),
        nb::arg("radii"), nb::arg("table"), nb::arg("row"));
}
