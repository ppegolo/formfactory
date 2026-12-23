"""Merged reflections and the reflection bookkeeping of a SHELX model.

Covers merging in the Laue or point group.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from formfactory.core.errors import InputError
from formfactory.structure.symmetry import SymOps, hkl_from_code

log = logging.getLogger(__name__)


def given_hkl(hkl: np.ndarray, source: str = "hkl", /, **columns: np.ndarray) -> np.ndarray:
    """The Miller indices a public function was given, with the arrays of one value per index.

    Args:
        hkl: The ``hkl`` argument.
        source: The input named in index errors.
        **columns: The arguments that hold one value per reflection, by name.

    Returns:
        ``hkl`` as integers, ``(n, 3)``.

    Raises:
        InputError: ``hkl`` is not of shape ``(n, 3)``, holds a value that cannot be represented
            as a signed integer, or a column is not of length ``n``.
    """
    indices = np.asarray(hkl)
    if indices.ndim != 2 or indices.shape[1] != 3:
        raise InputError(f"{source}: expected integers of shape (n, 3), got {indices.shape}")
    if indices.dtype.kind not in "iu" and not (
        np.issubdtype(indices.dtype, np.floating)
        and np.isfinite(indices).all()
        and np.array_equal(indices, np.rint(indices))
    ):
        raise InputError(
            f"{source}: expected integers of shape (n, 3), got {indices.dtype} values "
            "that are not integers"
        )
    bounds = np.iinfo(int)
    # The exclusive upper bound is exactly representable even when the largest integer is not.
    if (
        indices.min(initial=0).item() < bounds.min
        or indices.max(initial=0).item() >= bounds.max + 1
    ):
        raise InputError(f"{source}: values outside the supported integer range")
    for name, values in columns.items():
        if len(values) != len(indices):
            raise InputError(
                f"{name}: expected {len(indices)} values, one per row of hkl, got {len(values)}"
            )
    return indices.astype(int)


@dataclass(frozen=True, eq=False)
class Reflections:
    """Miller indices, observed intensities and standard uncertainties.

    Each read-only array has one row per reflection. :func:`formfactory.load`
    preserves the input observations without further merging.

    Attributes:
        hkl: Integer Miller indices, ``(n, 3)``.
        fo2: Observed ``F_o^2`` on the input scale, ``(n,)``.
        sigma: Standard uncertainties of ``fo2``, ``(n,)``.
        fc2: Calculated ``F_c^2``, ``(n,)``, if available.
        batch: Optional ``HKLF 4`` batch numbers, ``(n,)``. With ``L.S. n -1``,
            SHELXL reserves batch ``-1`` for the free set.
        sigma_estimated: Whether missing uncertainties were estimated at 5 %.
        r_int: R(int) after merging, or ``None`` without equivalent observations
            or before merging.
        r_sigma: R(sigma) for the same merge, if available.
    """

    hkl: np.ndarray
    fo2: np.ndarray
    sigma: np.ndarray
    fc2: np.ndarray | None = None
    batch: np.ndarray | None = None
    sigma_estimated: bool = False
    r_int: float | None = None
    r_sigma: float | None = None

    def __post_init__(self) -> None:
        """Keep read-only copies of the arrays, one row per reflection each.

        Raises:
            InputError: An array has another number of rows than ``hkl``.
        """
        for name in ("hkl", "fo2", "sigma", "fc2", "batch"):
            if getattr(self, name) is None:
                continue
            array = np.array(getattr(self, name))
            if len(array) != len(self.hkl):
                raise InputError(f"{len(array)} values of {name} for {len(self.hkl)} reflections")
            array.flags.writeable = False
            object.__setattr__(self, name, array)

    def __repr__(self) -> str:
        """One line: the number of reflections and the columns beside ``F_o^2`` and sigma.

        Returns:
            E.g. ``Reflections(617, with batches)``.
        """
        extra = [
            name
            for name, value in (("F_c^2", self.fc2), ("batches", self.batch))
            if value is not None
        ]
        merged = "" if self.r_int is None else f", merged, R(int) {self.r_int:.4f}"
        return (
            f"Reflections({len(self.hkl)}"
            + (f", with {' and '.join(extra)}" if extra else "")
            + merged
            + ")"
        )

    def select(self, mask: np.ndarray) -> Reflections:
        """The reflections where ``mask`` is true.

        Args:
            mask: Boolean mask or index array over the reflections.

        Returns:
            The selected reflections.
        """
        return Reflections(
            self.hkl[mask],
            self.fo2[mask],
            self.sigma[mask],
            None if self.fc2 is None else self.fc2[mask],
            None if self.batch is None else self.batch[mask],
            self.sigma_estimated,
            self.r_int,
            self.r_sigma,
        )


def merge_reflections(
    hkl: np.ndarray, fo2: np.ndarray, sigma: np.ndarray, operations: SymOps
) -> Reflections:
    """Merge symmetry-equivalent reflections with the engine's own rule.

    The merged intensity of a group of observations is
    ``I = sum(w_i I_i) / sum(w_i)`` with ``w_i = max(I_i, 3 sigma_i) / sigma_i^2``, which is
    SHELXL's. Its uncertainty is ``max(1 / sqrt(sum(1 / sigma_i^2)), s)``, the propagated one
    unless the scatter is larger, with ``s = sqrt(sum((I_i - m)^2) / (n (n - 1)))`` the standard
    error of the unweighted mean ``m`` of the ``n`` observations. For two observations ``s`` is
    ``|I_1 - I_2| / 2``, as in SHELXL; for three or more that disagree, SHELXL's rule is not
    known. A single observation keeps its ``I`` and ``sigma``, and no intensity is clamped.

    ``r_int`` of the result is ``sum|I_i - I| / sum(I_i)`` over the observations of the groups
    with more than one member (``None`` when there is none), and ``r_sigma`` is
    ``sum(sigma) / sum(I)`` over the merged list, both as SHELXL prints them.

    Rows with ``sigma <= 0`` are dropped. Equivalence is under the point group of the operations
    given (Friedel mates stay apart unless the group contains the inversion); each merged
    reflection takes the index SHELXL lists it under (``SymOps.representative``).

    Args:
        hkl: Miller indices of the observations, ``(n, 3)``.
        fo2: Observed squared structure factors, ``(n,)``.
        sigma: Standard uncertainties of ``fo2``, ``(n,)``.
        operations: The group to merge under.

    Returns:
        The merged reflections, with ``r_int`` and ``r_sigma``.
    """
    hkl = np.asarray(hkl, dtype=int)
    fo2, sigma = np.asarray(fo2, dtype=float), np.asarray(sigma, dtype=float)
    bad = ~(sigma > 0)
    if bad.any():  # no weight can be given (SHELXL substitutes some sigma; R(int) shows it)
        log.warning(f"{int(bad.sum())} reflection(s) with sigma <= 0 dropped")
        hkl, fo2, sigma = hkl[~bad], fo2[~bad], sigma[~bad]
    unique, inverse = np.unique(operations.orbit_key(hkl), return_inverse=True)
    count = np.bincount(inverse).astype(float)
    weight = np.maximum(fo2, 3 * sigma) / sigma**2
    mean = np.bincount(inverse, weight * fo2) / np.bincount(inverse, weight)
    propagated = 1.0 / np.sqrt(np.bincount(inverse, 1.0 / sigma**2))
    plain_mean = np.bincount(inverse, fo2) / count
    spread = np.bincount(inverse, (fo2 - plain_mean[inverse]) ** 2)
    scatter = np.sqrt(spread / np.maximum(count * (count - 1), 1.0))
    merged_sigma = np.maximum(propagated, scatter)
    alone = count == 1
    mean[alone] = plain_mean[alone]
    merged_sigma[alone] = np.bincount(inverse, sigma)[alone]
    repeated = count[inverse] > 1
    r_int = None
    if repeated.any() and fo2[repeated].sum() != 0:
        r_int = float(np.abs(fo2 - mean[inverse])[repeated].sum() / fo2[repeated].sum())
    r_sigma = float(merged_sigma.sum() / mean.sum()) if mean.sum() != 0 else None
    listed = operations.representative(hkl_from_code(unique))
    return Reflections(listed, mean, merged_sigma, r_int=r_int, r_sigma=r_sigma)
