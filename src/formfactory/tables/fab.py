"""The SHELXL ``.fab`` file: ``h k l A B`` per line, the ``ABIN`` term ``A + iB``.

:func:`aspherical_term` computes the term, :func:`write_fab` and :func:`read_fab` store it and
:func:`fab_lookup` finds it at any index.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from formfactory.core.errors import InputError
from formfactory.core.settings import Settings, given_settings
from formfactory.core.textfile import replacing
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.structure.reflections import given_hkl
from formfactory.structure.structure import Structure, given_structure
from formfactory.tables import factory
from formfactory.tables.lookup import IndexRows

if TYPE_CHECKING:
    from formfactory.core.device import Comm
    from formfactory.model.model import DensityModel


def fab_text(hkl: np.ndarray, delta: np.ndarray) -> str:
    """The text of the ``.fab`` file ``ABIN`` reads: ``h k l A B``, free format.

    An ``hkl`` that is not of shape ``(n, 3)``, or a ``delta`` of another length, is an
    ``InputError``.

    Args:
        hkl: Miller indices, ``(n, 3)``.
        delta: Complex ``ABIN`` contribution of each reflection, ``(n,)``: what
            :func:`formfactory.aspherical_term` returns for ``hkl``.

    Returns:
        The text, one line per reflection.
    """
    return "".join(
        f"{h[0]:.0f} {h[1]:.0f} {h[2]:.0f} {value.real:.5f} {value.imag:.5f}\n"
        for h, value in zip(given_hkl(hkl, delta=delta), delta, strict=True)
    )


def write_fab(path: str | Path, hkl: np.ndarray, delta: np.ndarray) -> None:
    """Write a SHELXL ``.fab`` file with one ``h k l A B`` row per reflection.

    ``A`` and ``B`` are the real and imaginary parts of the correction. Invalid Miller
    indices or mismatched array lengths raise ``InputError``.

    Args:
        path: Output path.
        hkl: Miller indices, ``(n, 3)``.
        delta: Complex ``ABIN`` contribution of each reflection, ``(n,)``: what
            :func:`formfactory.aspherical_term` returns for ``hkl``.
    """
    text = fab_text(hkl, delta)
    with replacing(path) as part:
        part.write_text(text)


def read_fab(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the ``.fab`` file of SHELXL's ``ABIN``.

    Args:
        path: Path to the file.

    Returns:
        ``(hkl, F)``: the indices and the complex contributions ``F = A + iB``.
    """
    a = np.loadtxt(path, ndmin=2)
    return a[:, :3].astype(int), a[:, 3] + 1j * a[:, 4]


def fab_lookup(
    structure: Structure,
    hkl: np.ndarray,
    fab: tuple[np.ndarray, np.ndarray],
    component: int = 0,
) -> np.ndarray:
    """The ``.fab`` contribution of every index, taken from a symmetry mate when it is not listed.

    A symmetric term obeys ``F(h R_s) = exp(-2 pi i h.t_s) F(h)`` and ``F(-h) = conj F(h)``, so an
    index SHELXL's merge represents differently from the engine's still finds its value.
    ``component`` (0: the first, ``k``: the one of the ``k``-th twin law) only names the twin
    component in the error.

    Args:
        structure: Provides the symmetry operations.
        hkl: Indices wanted, ``(n, 3)``.
        fab: ``(hkl, F)`` as read by :func:`read_fab`.
        component: Twin component, only named in the error.

    Returns:
        Complex contributions, ``(n,)``.

    Raises:
        InputError: An index and all its mates are missing.
    """
    hkl = np.asarray(hkl, dtype=int)
    values = np.asarray(fab[1])
    rows = IndexRows(fab[0])
    out = np.empty(len(hkl), dtype=complex)
    listed = rows(hkl)
    out[listed >= 0] = values[listed[listed >= 0]]
    todo = np.flatnonzero(listed < 0)
    for rot, trans in structure.operations:
        h = hkl[todo]
        mate = np.rint(h @ rot).astype(int)
        phase = np.exp(2j * np.pi * (h @ trans))
        same, flipped = rows(mate), rows(-mate)
        direct = same >= 0
        friedel = ~direct & (flipped >= 0)
        out[todo[direct]] = phase[direct] * values[same[direct]]
        out[todo[friedel]] = phase[friedel] * np.conj(values[flipped[friedel]])
        todo = todo[~(direct | friedel)]
    if len(todo):
        where = f" (twin component {component})" if component else ""
        raise InputError(
            f"{len(todo)} reflections are not in the .fab, e.g. "
            f"{tuple(hkl[todo[0]].tolist())}{where}"
        )
    return out


def aspherical_term(
    structure: Structure,
    hkl: np.ndarray,
    model: DensityModel,
    settings: Settings | None = None,
    *,
    dist: Comm | None = None,
) -> np.ndarray:
    """Calculate the SHELXL correction ``F_ML - F_IAM`` for each reflection.

    The spherical form factor is subtracted from the ML one for each atom before the sum
    over symmetry images, in double precision. Both terms exclude dispersion.
    SHELXL applies dispersion separately.

    For disordered structures, each atom contributes a form factor from one configuration
    containing it, weighted by its occupancy in the sum. To include a solvent mask when
    writing the correction, use :func:`formfactory.make_fab`.

    Invalid inputs raise ``InputError`` as in :func:`formfactory.expansion_form_factors`.

    Args:
        structure: Model at the current geometry.
        hkl: Miller indices, ``(n, 3)``.
        model: Loaded density model.
        settings: Prediction settings, radiation and device for the sum. With ``"auto"``,
            the radiation depends on the ``CELL`` wavelength. The default,
            ``Settings.resolve()``, excludes structure-specific YAML settings.
        dist: Process group for a distributed calculation, or ``None`` for one process.

    Returns:
        Complex corrections, ``(n,)``, in electrons for X-rays or Å for electron diffraction.
        Only rank 0 returns the data. Other ranks return an empty array.
    """
    import torch

    from formfactory.formfactors.structurefactor.kernel import StructureFactors
    from formfactory.model.model import given_model

    structure, hkl, model = given_structure(structure), given_hkl(hkl), given_model(model)
    settings = given_settings(settings).at(structure.wavelength)
    iam_provider = iam_form_factors(structure, anomalous=False, radiation=settings.radiation)
    sf = StructureFactors(structure, hkl, device=settings.device)
    ml = cast(
        "Callable[[np.ndarray], torch.Tensor]",
        factory.form_factors(factory.FormFactorBuild(settings), structure, hkl, model, dist=dist),
    )
    if dist is not None and dist.rank:
        return np.empty(0, dtype=complex)

    def delta(q: np.ndarray) -> torch.Tensor:
        f = ml(q)
        return f - torch.as_tensor(iam_provider(q), device=f.device)

    return sf.complex_fc(delta, table_dtype="float64", stream_bytes=2**30)
