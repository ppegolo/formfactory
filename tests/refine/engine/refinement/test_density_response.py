"""The engine's opt-in density-response term: cotangent, conventions, chunked gradient."""

import numpy as np
import pytest
import torch
from _alanine import INS as ALANINE
from _alanine import hkl as _hkl
from _alanine import unit
from helpers import DATA, assert_central_differences

from formfactory.core.settings import Settings
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.dynamical.model import with_coordinates
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.engine.refinement.specs import SolventSpec
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import read_hkl, read_shelx

INS = ALANINE.replace(
    "FVAR 1.0", "DISP $O 0.0106 0.0060 0\nDISP $N 0.0061 0.0033 0\nFVAR 1.0"
).replace(
    "C1    1    0.570000  0.200000  0.380000  11.00000  0.02000\nAFIX 43\n"
    "H1    2    0.480000  0.270000  0.380000  11.00000 -1.20000\nAFIX 0\n",
    "",
)


@pytest.fixture
def structure(tmp_path):
    path = tmp_path / "s.ins"
    path.write_text(INS)
    return read_shelx(path)


def test_cotangent_is_the_derivative_of_the_data_term(structure):
    hkl = _hkl(0.8)
    ff = iam_form_factors(structure)
    truth = Engine(
        RefinementProblem.of(structure),
        Reflections(hkl, np.ones(len(hkl)), np.ones(len(hkl))),
        ff,
        device="cpu",
    )
    fc2 = truth.fc2()
    rng = np.random.default_rng(3)
    fo2 = 1.7 * fc2 * (1 + 0.05 * rng.normal(size=len(fc2)))
    eng = Engine(
        RefinementProblem.of(structure),
        Reflections(hkl, fo2, 0.02 * fo2 + 0.1),
        ff,
        device="cpu",
        weight=(0.05, 0.3),
    )
    eng.loss.refresh_weights()
    cot = eng.kernel.fc_cotangent(eng.loss.weights)
    delta = rng.normal(size=len(hkl)) + 1j * rng.normal(size=len(hkl))
    eps = 1e-6 * np.abs(np.sqrt(fc2)).mean()

    def s(t):
        with eng.kernel.probe(torch.as_tensor(t * delta.real), torch.as_tensor(t * delta.imag)):
            return eng.loss.objective(backward=False)

    numeric = (s(eps) - s(-eps)) / (2 * eps)
    assert numeric == pytest.approx(float((cot * delta).real.sum()), rel=1e-6)


def test_cotangent_and_normal_columns_take_the_change_before_the_solvent_factor():
    """A density change enters F_c where the ``.fab`` term does, before ``1 - g e``: the cotangent
    and the ``d kF_c^2/dF`` of the normal matrix are derivatives with respect to that slot."""
    structure = read_shelx(DATA / "swat.ins")
    eng = Engine(
        RefinementProblem.of(structure, swat=True),
        read_hkl(DATA / "m08.hkl"),
        iam_form_factors(structure),
        device="cpu",
        precision="double",
        solvent=SolventSpec(),
    )
    eng.loss.refresh_weights(damp=False)
    kern = eng.kernel
    cot = kern.fc_cotangent(eng.loss.weights)
    dre, dim = (d.numpy() for d in eng.uncertainties._kfc2_dfc())
    rng = np.random.default_rng(0)
    delta = rng.normal(size=kern.n_refl) + 1j * rng.normal(size=kern.n_refl)
    eps = 1e-6 * np.abs(eng.fc()).mean()

    def s():
        return eng.loss.objective(backward=False)

    def kfc2_sum():
        with torch.no_grad():
            return float(kern.kfc2(eng.parameters.unpack(), slice(None)).sum())

    def at(t, value):
        kern.components[0].fab = (torch.as_tensor(t * delta.real), torch.as_tensor(t * delta.imag))
        return value()

    for value, linear in (
        (s, (cot * delta).real.sum()),
        (kfc2_sum, (dre * delta.real + dim * delta.imag).sum()),
    ):
        numeric = (at(eps, value) - at(-eps, value)) / (2 * eps)
        assert numeric == pytest.approx(float(linear), rel=1e-6)


def _disordered_glycine(tmp_path):
    """Glycine with O1 split over two PARTs and a water deposited without hydrogens."""
    text = (DATA / "m.ins").read_text()
    lines = text.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.startswith("O1 "))
    o1 = lines[start] + lines[start + 1]  # with its anisotropic continuation line
    o1b = o1.replace("O1 ", "O1B").replace("-0.168980", "-0.120000").replace("11.00000", "10.40000")
    water = "O11 1    0.300000    0.766667    0.233333    11.00000    0.02000\n"
    text = text.replace(
        o1, "PART 1\n" + o1.replace("11.00000", "10.60000") + "PART 2\n" + o1b + "PART 0\n" + water
    )
    path = tmp_path / "disordered.ins"
    path.write_text(text)
    return read_shelx(path)


def _finite_difference_check(
    structure, model, every, pairs=((0, 0), (1, 1), (2, 2), (6, 0)), **kwargs
):
    """Check ``DensityResponse.gradient`` against central differences of ``Re sum cot F_c``
    with the form factors re-predicted at the displaced geometry
    (``helpers.assert_central_differences``), along a random displacement of the atoms other than
    the hydrogens and, with ``every``, along the coordinates of ``pairs`` and a random displacement
    of the hydrogens alone; return the response, its gradient and the ``(x, U, cotangent)`` it was
    evaluated at. Along the first direction, the RI response put in place of the Hirshfeld one is
    off by more than 0.1 of its norm, a hundred times the bound."""

    from formfactory.formfactors.scattering.ml import expansion_form_factors
    from formfactory.model.model import load_density_model
    from formfactory.refine.parameters import u_matrix
    from formfactory.structure.shelx import read_hkl

    hkl = read_hkl(DATA / "m08.hkl").hkl[:40]
    dm = load_density_model(str(model), "cpu")
    q_max = float(np.linalg.norm(structure.cell.q(hkl), axis=1).max()) + 0.05
    inv_cell = np.linalg.inv(structure.cell)
    settings = Settings.resolve(**kwargs)

    def provider(x):
        moved = with_coordinates(structure, x @ inv_cell)
        return expansion_form_factors(moved, dm, q_max, settings=settings)

    eng = Engine(
        RefinementProblem.of(structure),
        Reflections(hkl, np.ones(len(hkl)), np.ones(len(hkl))),
        iam_form_factors(structure),
        device="cpu",
        precision="double",
    )
    with torch.no_grad():
        x0 = eng.parameters.positions().numpy()
        u = u_matrix(eng.parameters.u6()).numpy()
    rng = np.random.default_rng(7)
    cot = rng.normal(size=len(hkl)) + 1j * rng.normal(size=len(hkl))
    resp = _response(settings.partition)(structure, hkl, dm, settings=settings, chunk=16)
    analytic = resp.gradient(x0, u, cot)

    def s(x):
        sums = eng.kernel.structure_factors.complex_fc(provider(x), table_dtype="float64")
        return float((cot * sums).real.sum())

    hydrogen = np.array([a.atomic_number == 1 for a in structure.atoms])[:, None]
    steps = []
    for keep in (hydrogen, ~hydrogen):
        d = rng.normal(size=x0.shape) * keep
        steps.append(d / np.linalg.norm(d))
    directions = [steps[1]]
    if every:
        directions += [np.eye(x0.size)[3 * i + j].reshape(x0.shape) for i, j in pairs] + steps[:1]
    assert_central_differences(
        s, x0, directions, [(analytic * d).sum() for d in directions], np.linalg.norm(analytic)
    )
    return resp, analytic, (x0, u, cot)


#: ``every`` of a finite-difference check: one direction, and every direction in the exhaustive
#: tier (each direction predicts the Hirshfeld form factors of the cell twice).
EVERY = [
    pytest.param(False, id="one-direction"),
    pytest.param(True, id="every-direction", marks=pytest.mark.exhaustive),
]


@pytest.mark.parametrize("radiation", ["xray", "electron"])
@pytest.mark.parametrize(
    ("partition", "unit", "every"),
    [
        ("ri", "cell", True),
        ("ri", "molecule", True),
        ("hirshfeld", "molecule", False),
        pytest.param("hirshfeld", "molecule", True, marks=pytest.mark.exhaustive),
        pytest.param("hirshfeld", "cell", False, marks=pytest.mark.full),
        pytest.param("hirshfeld", "cell", True, marks=pytest.mark.exhaustive),
    ],
)
def test_response_is_the_derivative_of_the_ml_structure_factors(
    partition, unit, every, radiation, tiny_model
):
    _finite_difference_check(
        read_shelx(DATA / "m.ins"),
        tiny_model,
        every,
        partition=partition,
        radiation=radiation,
        unit=unit,
    )


@pytest.mark.full
@pytest.mark.parametrize("every", EVERY)
def test_response_follows_an_atom_on_a_special_position(tmp_path, tiny_model, every):
    """An N on the inversion centre at (1/2, 1/2, 1/2) has two copies in the cell, not four."""
    path = tmp_path / "special.ins"
    path.write_text(
        (DATA / "m.ins")
        .read_text()
        .replace("HKLF", "N11 2    0.500000    0.500000    0.500000    10.50000    0.02000\nHKLF")
    )
    structure = read_shelx(path)
    n11 = [a.label for a in structure.atoms].index("N11")
    resp, _, _ = _finite_difference_check(structure, tiny_model, every, pairs=((n11, 0), (n11, 2)))
    (system,) = resp.systems
    assert (system.owner == n11).sum() == 2


@pytest.mark.full
@pytest.mark.parametrize("every", EVERY)
def test_response_follows_disorder_configurations_and_bare_waters(tmp_path, tiny_model, every):
    structure = _disordered_glycine(tmp_path)
    labels = [a.label for a in structure.atoms]
    o1, o1b, water = labels.index("O1"), labels.index("O1B"), labels.index("O11")
    resp, analytic, _ = _finite_difference_check(
        structure, tiny_model, every, pairs=((o1b, 1), (water, 2))
    )
    assert len(resp.systems) == 2
    for system in resp.systems:
        assert water not in system.owner
        assert not (o1 in system.owner and o1b in system.owner)
    tabulated = np.concatenate([s.owner[s.tabulated] for s in resp.systems])
    assert sorted(tabulated) == [i for i in range(len(labels)) if i != water]


def test_response_systems_are_the_systems_the_form_factors_are_predicted_from(tmp_path, tiny_model):
    from formfactory.formfactors.scattering.ml import expansion_form_factors
    from formfactory.model.model import load_density_model
    from formfactory.refine.engine.refinement.density_response import HirshfeldDensityResponse

    structure = _disordered_glycine(tmp_path)
    model = load_density_model(str(tiny_model), "cpu")
    predicted = []
    predict = model.predict_systems

    def record(system, **kwargs):
        predicted.append(system)
        return predict(system, **kwargs)

    model.predict_systems = record
    expansion_form_factors(structure, model, 2.0, settings=Settings.resolve(partition="ri"))
    resp = HirshfeldDensityResponse(structure, _hkl(0.8)[:50], model)
    assert len(predicted) == len(resp.systems) == 2
    cell = np.asarray(structure.cell)
    frac_asu = np.array([a.frac for a in structure.atoms])
    numbers = np.array([a.atomic_number for a in structure.atoms])
    for system, response in zip(predicted, resp.systems, strict=True):
        np.testing.assert_array_equal(system.types.numpy(), numbers[response.owner])
        np.testing.assert_allclose(system.cell.numpy(), cell, rtol=1e-6)
        frac = (
            np.einsum("nij,nj->ni", response.rotations, frac_asu[response.owner])
            + response.translations
        )
        offset = frac - system.positions.numpy() @ np.linalg.inv(cell)
        np.testing.assert_allclose(offset - np.round(offset), 0, atol=1e-5)


@pytest.mark.parametrize("every", EVERY)
def test_response_takes_the_molecule_charge_and_multiplicity(tiny_model, every):
    structure = read_shelx(DATA / "m.ins")
    resp, analytic, point = _finite_difference_check(
        structure, tiny_model, every, unit="molecule", charge=1, multiplicity=2
    )
    assert [(s.charge, s.spin, s.periodic) for s in resp.systems] == [(1, 1, False)]
    neutral = type(resp)(
        structure, resp.hkl, resp.density_model, settings=Settings.resolve(unit="molecule")
    )
    assert np.abs(neutral.gradient(*point) - analytic).max() > 5e-2 * np.abs(analytic).max()


def test_out_of_memory_switches_to_host_graph():
    """A device OOM, which TorchScript re-raises as a plain RuntimeError, retries offloaded."""
    from formfactory.refine.engine.refinement.density_response import RIDensityResponse

    resp = RIDensityResponse.__new__(RIDensityResponse)
    resp.device, resp.offload = torch.device("cuda"), None
    calls = []

    def fn():
        calls.append(resp.offload)
        if not resp.offload:
            raise RuntimeError("The following operation failed ... CUDA out of memory.")
        return 1

    assert resp._run(fn) == 1 and calls == [None, True]

    def other():
        raise RuntimeError("other")

    resp.offload = None
    with pytest.raises(RuntimeError, match=r"^other$"):
        resp._run(other)


@pytest.mark.full
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_offloaded_graph_gives_the_same_gradient(monkeypatch, tiny_model):
    from formfactory.model.model import load_density_model
    from formfactory.refine.engine.refinement.density_response import HirshfeldDensityResponse
    from formfactory.structure.shelx import read_hkl

    structure = read_shelx(DATA / "m.ins")
    hkl = read_hkl(DATA / "m08.hkl").hkl[:50]
    dm = load_density_model(str(tiny_model), "cuda")
    x = np.array([a.frac for a in structure.atoms]) @ structure.cell
    u = np.repeat(0.01 * np.eye(3)[None], len(structure.atoms), axis=0)
    cot = np.random.default_rng(8).normal(size=len(hkl)) + 0j
    device = HirshfeldDensityResponse(structure, hkl, dm, offload=False).gradient(x, u, cot)
    packed = []
    hooks = torch.autograd.graph.saved_tensors_hooks

    def spy(pack, unpack):
        return hooks(lambda t: packed.append(pack(t)) or packed[-1], unpack)

    # no free device memory: every saved tensor of the graph goes to the host
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (0, 1))
    monkeypatch.setattr(torch.autograd.graph, "saved_tensors_hooks", spy)
    host = HirshfeldDensityResponse(structure, hkl, dm, offload=True).gradient(x, u, cot)
    assert packed and all(isinstance(p, tuple) for p in packed if p is not None)
    # the float32 model on a GPU is not bit-reproducible between two identical calls
    assert np.abs(host - device).max() < 1e-5 * np.abs(device).max()


@pytest.mark.full
def test_chunked_response_matches_a_single_chunk(tiny_model):
    """The chunking of the reflection sum does not change the answer."""
    structure, data, dm = _glycine_response(tiny_model)
    response = _response("hirshfeld")
    hkl = np.asarray(data.hkl)[:100]
    x, u = _positions_and_u(structure)
    rng = np.random.default_rng(4)
    cot = rng.normal(size=len(hkl)) + 1j * rng.normal(size=len(hkl))
    chunked = response(structure, hkl, dm, chunk=16).gradient(x, u, cot)
    dense = response(structure, hkl, dm, chunk=len(hkl)).gradient(x, u, cot)
    assert np.abs(chunked - dense).max() < 1e-6 * np.abs(dense).max()


def _positions_and_u(structure):
    from formfactory.refine.parameters import u_matrix

    eng = Engine(
        RefinementProblem.of(structure),
        unit(_hkl(0.8)),
        iam_form_factors(structure),
        device="cpu",
        precision="double",
    )
    with torch.no_grad():
        return eng.parameters.positions().numpy(), u_matrix(eng.parameters.u6()).numpy()


def _glycine_response(model):
    from formfactory.model.model import DensityModel
    from formfactory.structure.shelx import read_hkl

    structure = read_shelx(DATA / "m.ins")
    data = read_hkl(DATA / "m08.hkl").select(slice(0, 200))
    return structure, data, DensityModel(str(model), device="cpu")


def _response(partition):
    """The density-response class of ``partition``."""
    from formfactory.refine.engine.refinement.density_response import (
        HirshfeldDensityResponse,
        RIDensityResponse,
    )

    return {"hirshfeld": HirshfeldDensityResponse, "ri": RIDensityResponse}[partition]


@pytest.mark.parametrize("partition", [pytest.param("hirshfeld", marks=pytest.mark.full), "ri"])
def test_density_jvp_is_the_adjoint_of_the_gradient(partition, tiny_model):
    structure, data, dm = _glycine_response(tiny_model)
    resp = _response(partition)(
        structure,
        np.asarray(data.hkl),
        dm,
        chunk=64,
        settings=Settings.resolve(partition=partition),
    )
    x, u = _positions_and_u(structure)
    rng = np.random.default_rng(5)
    cot = rng.normal(size=len(data.hkl)) + 1j * rng.normal(size=len(data.hkl))
    dx = rng.normal(size=x.shape)
    lhs = float((cot * resp.jvp(x, u, dx)).real.sum())
    rhs = float((resp.gradient(x, u, cot) * dx).sum())
    assert lhs == pytest.approx(rhs, rel=1e-5)


@pytest.mark.full
def test_density_jacobian_columns_are_unit_jvps(tiny_model):
    structure, data, dm = _glycine_response(tiny_model)
    resp = _response("hirshfeld")(structure, np.asarray(data.hkl), dm, chunk=64)
    x, u = _positions_and_u(structure)
    jac = resp.jacobian(x, u)
    picked = [0, x.size // 2, x.size - 1]
    columns = np.stack([resp.jvp(x, u, np.eye(x.size)[k].reshape(x.shape)) for k in picked], axis=1)
    # the density model runs in float32
    np.testing.assert_allclose(jac[:, picked], columns, rtol=0, atol=1e-6 * np.abs(columns).max())


def test_exact_normal_matrix_is_symmetric(tiny_model):
    structure, data, dm = _glycine_response(tiny_model)
    eng = Engine(
        RefinementProblem.of(structure),
        data,
        iam_form_factors(structure),
        device="cpu",
        weight=(0.05, 0.0),
    )
    eng.loss.refresh_weights()
    eng.preconditioner.update()
    eng.loss.density_response = _response("ri")(
        structure, np.asarray(data.hkl), dm, chunk=64, settings=Settings.resolve(partition="ri")
    )
    rng = np.random.default_rng(6)
    v = torch.as_tensor(rng.normal(size=eng.parameters.layout.n))
    w = torch.as_tensor(rng.normal(size=eng.parameters.layout.n))
    av, aw = eng.uncertainties.normal_matvec(v), eng.uncertainties.normal_matvec(w)
    assert float(w @ av) == pytest.approx(float(v @ aw), rel=1e-5)
    eng.loss.density_response = None
    assert abs(float(w @ eng.uncertainties.normal_matvec(v)) - float(w @ av)) > 1e-6 * abs(
        float(w @ av)
    )


def test_covariance_reuses_the_density_jacobian(tiny_model):
    """A precomputed ``dV/dx`` gives the normal matrix of the per-product JVPs."""
    from formfactory.refine.parameters import u_matrix

    structure, data, dm = _glycine_response(tiny_model)
    eng = Engine(
        RefinementProblem.of(structure),
        data,
        iam_form_factors(structure),
        device="cpu",
        weight=(0.05, 0.0),
    )
    eng.loss.refresh_weights()
    eng.preconditioner.update()
    eng.loss.density_response = resp = _response("ri")(
        structure, np.asarray(data.hkl), dm, chunk=64, settings=Settings.resolve(partition="ri")
    )
    rng = np.random.default_rng(9)
    v = torch.as_tensor(rng.normal(size=eng.parameters.layout.n))
    direct = eng.uncertainties.normal_matvec(v)
    unc, p = eng.uncertainties, eng.parameters
    with torch.no_grad():
        unc._density_jacobian = torch.as_tensor(
            resp.jacobian(p.positions().numpy(), u_matrix(p.u6()).numpy(), p.occupancies().numpy())
        )
    cached = eng.uncertainties.normal_matvec(v).numpy()
    direct = direct.numpy()
    np.testing.assert_allclose(cached, direct, rtol=1e-5, atol=1e-8 * np.abs(direct).max())


def test_element_fourier_is_the_whole_basis_transform(structure):
    """The per-element tables, gathered to every image's aux functions, are the transform of the
    whole cell's basis at the origin."""
    from _fourier import fourier

    from formfactory.model.basis import AuxBasis
    from formfactory.refine.engine.refinement.density_response import ElementFourier
    from formfactory.structure.symmetry import expand_cell

    frac = np.array([a.frac for a in structure.atoms])
    _, owner, _, _ = expand_cell(structure.cell, structure.operations, frac)
    numbers = np.array([structure.atoms[o].atomic_number for o in owner])
    q = structure.cell.q(_hkl(0.8))[:300]
    shapes = ElementFourier(numbers, q, block=128)
    gathered = np.concatenate([shapes.tables[e].numpy() for e in shapes.element], axis=1)
    full = fourier(AuxBasis.build(numbers), np.zeros((len(numbers), 3)), q)
    np.testing.assert_allclose(gathered, full, rtol=1e-12)
