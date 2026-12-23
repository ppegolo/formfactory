"""The forward pass of a system too large for the device, in slices of centre atoms.

The density model is PET with the feed-forward featurizer: each GNN layer is a transformer over the
tokens of one centre (the centre and its edges), and consecutive layers are joined by combining
every edge with its reverse. A layer is therefore evaluated on slices of centres, the reverse edges
read from the whole layer's output, and the result is the prediction of the whole system to float32
rounding. The functions drive the scripted submodules of the exported model and redo the rest of
its forward pass, that of metatrain's model wrapper: the output assembly, the scaler, the additive
models and the conversion of every target to its layout.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from formfactory.core.errors import InputError

if TYPE_CHECKING:
    from metatensor.torch import TensorMap
    from metatomic.torch import AtomisticModel, ModelEvaluationOptions, System

# TODO: delete this module once metatrain predicts in slices of atoms itself. It follows the forward
# pass of PET and of MetatrainModel in the metatrain release of pyproject.toml, and a model exported
# with another forward pass under the same attribute names gives wrong coefficients here without an
# error; run the equivalence tests of tests/model/test_density_model.py on any new checkpoint and
# before allowing another release.
#: The per-layer modules of the PET backend, one entry per GNN layer
_LAYERS = (
    "gnn_layers",
    "combination_norms",
    "combination_mlps",
    "gnn_layers_post_mp_node",
    "gnn_layers_post_mp_edge",
)
#: The per-centre inputs of a GNN layer, after the node and edge embeddings
_ROWS = (
    "element_indices_neighbors",
    "edge_vectors",
    "padding_mask",
    "edge_distances",
    "cutoff_factors",
)
#: TorchScript methods giving the layout of a target of a module and the targets it predicts
_LAYOUT = """
def _formfactory_layout(self, name: str):
    return self.dataset_info.targets[name].layout
"""
_TARGETS = """
def _formfactory_targets(self) -> List[str]:
    return list(self.supported_outputs().keys())
"""


def _layout_problem(model: AtomisticModel) -> str | None:
    """What keeps ``model`` from the forward pass of this module, ``None`` if nothing does."""
    wrapper = model.module
    try:
        pet = wrapper.core if wrapper.original_name == "MetatrainModel" else wrapper
        if pet.original_name != "PET":
            return f"the model is {pet.original_name}, not PET"
        backend = pet.backend
        if backend.featurizer_type != "feedforward":
            return f"the PET featurizer is {backend.featurizer_type!r}, not 'feedforward'"
        if pet.long_range:
            return "the model has a long-range featurizer"
        if wrapper is pet:
            return "the model is not in metatrain's model wrapper"
        if len(list(wrapper.extenders.children())) != 0:
            return "the model has extenders"
        for name in _LAYERS:
            if len(list(getattr(backend, name).children())) != backend.num_gnn_layers:
                return f"{name} does not have one entry per GNN layer"
        if model.capabilities().length_unit != "angstrom":
            return "the model's length unit is not angstrom"
        for module in _post_processing(wrapper):
            if not hasattr(module, "_formfactory_layout"):
                module.define(_LAYOUT)
        for additive in wrapper.additive_models.children():
            if not hasattr(additive, "_formfactory_targets"):
                additive.define(_TARGETS)
    except RuntimeError:
        return "the model has no target layouts in its dataset_info"
    except AttributeError as err:
        return f"the model has no {err.args[0].split()[-1]}"
    return None


def _post_processing(wrapper: Any) -> list[Any]:
    """The modules whose target layouts the wrapper converts to: scaler, additive models, itself."""
    scaler = [] if wrapper.scaler is None else [wrapper.scaler]
    return [*scaler, *wrapper.additive_models.children(), wrapper]


def check_layout(model: AtomisticModel) -> None:
    """Fail unless ``model`` is laid out as :func:`chunked_forward` expects.

    Args:
        model: The loaded metatomic model.

    Raises:
        InputError: The model is not the feed-forward PET of the density checkpoint; the message
            names what differs.
    """
    problem = _layout_problem(model)
    if problem is not None:
        raise InputError(
            f"the system is too large for the device, and the layout of this model "
            f"is not supported for prediction in slices of atoms: {problem}"
        )


def _features(
    backend: Any, data: dict[str, torch.Tensor], chunk: int
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """The node and edge features of the last GNN layer, every layer run on ``chunk`` centres."""
    n_atoms = len(data["element_indices_nodes"])
    node = getattr(backend.node_embedders, "0")(data["element_indices_nodes"])
    edge = backend.edge_embedder(data["element_indices_neighbors"])
    conditioning = backend.system_conditioning(
        data["charge"], data["spin_multiplicity"], data["system_indices"]
    )
    reverse = data["reverse_neighbor_index"]
    for layer in range(backend.num_gnn_layers):
        gnn, norm, mlp, post_node, post_edge = (
            getattr(getattr(backend, name), str(layer)) for name in _LAYERS
        )
        out_node, out_edge = torch.empty_like(node), torch.empty_like(edge)
        for start in range(0, n_atoms, chunk):
            rows = slice(start, start + chunk)
            node_rows, edge_rows = gnn(
                node[rows], edge[rows], *(data[k][rows] for k in _ROWS), False
            )
            out_node[rows] = node_rows + conditioning[rows]
            out_edge[rows] = edge_rows
        flat = out_edge.reshape(-1, out_edge.shape[-1])
        for start in range(0, n_atoms, chunk):
            rows = slice(start, start + chunk)
            out = out_edge[rows]
            reversed_out = flat[reverse[rows].reshape(-1)].reshape(out.shape)
            edge[rows] = post_edge(edge[rows] + out + mlp(norm(torch.cat([out, reversed_out], -1))))
        del flat, out_edge
        node = post_node(out_node)
    return [node], [edge]


def _match(result: dict[str, TensorMap], names: list[str], module: Any, system: System) -> None:
    """Convert the targets ``names`` of ``result`` to the layout that ``module`` holds for them."""
    from metatrain.utils.data.match_tmaps import match_layout

    for name in names:
        if name in result:
            layout = module._formfactory_layout(name)
            result[name] = match_layout(
                result[name], layout, target_info_layout=layout, systems=[system]
            )


def chunked_forward(
    model: AtomisticModel, system: System, options: ModelEvaluationOptions, chunk: int
) -> dict[str, TensorMap]:
    """The outputs of ``model`` for ``system``, its GNN layers run on ``chunk`` centres at a time.

    Equal to ``model([system], options, False)`` to float32 rounding, and bit for bit when
    ``chunk`` is at least the number of atoms. The charge and spin multiplicity attached to
    ``system`` condition every slice.

    Args:
        model: The loaded density model (:func:`check_layout`), on the device of ``system``.
        system: One system with its neighbour list, charge and spin multiplicity, in Å.
        options: The evaluation options: per-atom outputs in Å, no selected atoms.
        chunk: Centre atoms per slice.

    Returns:
        The requested outputs, as the model's own forward pass returns them.

    Raises:
        InputError: The model's layout is not the one this function drives, or the positions
            of ``system`` require a gradient, which the slices do not save memory for.
    """
    from metatensor.torch import TensorBlock, TensorMap

    if torch.is_grad_enabled() and system.positions.requires_grad:
        raise InputError(
            "the system is too large for the device, and the prediction in slices "
            "of atoms is not differentiable in the positions"
        )
    check_layout(model)
    from metatrain.pet.modules.structures import concatenate_structures

    wrapper = model.module
    pet = wrapper.core
    backend = pet.backend
    (
        positions,
        centers,
        neighbors,
        species,
        cells,
        cell_shifts,
        cell_contributions,
        system_indices,
        samples,
    ) = concatenate_structures([system], pet.requested_neighbor_lists()[0])
    n_atoms = len(system)
    device = system.positions.device
    data = backend.preprocess(
        positions,
        centers,
        neighbors,
        species,
        cell_contributions,
        cell_shifts,
        system_indices,
        1,
    )
    for name in ("charge", "spin_multiplicity"):
        data[name] = system.get_data(name).block().values.reshape(1).to(torch.long)
    pet.system_conditioning.validate(data["charge"], data["spin_multiplicity"])
    data["system_indices"] = system_indices
    nodes, edges = _features(backend, data, chunk)

    outputs = dict(options.outputs)
    names = [name for name in pet.target_names if name in outputs]
    predictions: dict[str, list[list[torch.Tensor]]] = {name: [] for name in names}
    for start in range(0, n_atoms, chunk):
        rows = slice(start, start + chunk)
        part = {
            k: data[k][rows] for k in ("padding_mask", "cutoff_factors", "element_indices_nodes")
        }
        atomic = backend.predict(
            [x[rows] for x in nodes],
            [x[rows] for x in edges],
            part,
            cells,
            system_indices[rows],
            names,
            False,
        )[0]
        for name in names:
            predictions[name].append(atomic[name])
    joined = {
        name: [torch.cat(blocks) for blocks in zip(*parts, strict=True)]
        for name, parts in predictions.items()
    }

    result = pet._get_output_atomic_predictions(joined, samples, outputs, None)
    transforms = wrapper._eval_transforms
    if wrapper.scaler is not None:
        _match(result, transforms["pre_scaler"], wrapper.scaler, system)
        result = wrapper.scaler.apply_scales([system], result, False, None, True, True)
    for i, additive in enumerate(wrapper.additive_models.children()):
        _match(result, transforms[f"pre_additive_{i}"], additive, system)
        targets = additive._formfactory_targets()
        wanted = {name: output for name, output in outputs.items() if name in targets}
        for name, contribution in additive([system], wanted, None).items():
            blocks = []
            for key, block in result[name].items():
                values = block.values
                if key in contribution.keys:
                    values = (
                        values
                        + contribution.block(key).to(dtype=values.dtype, device=device).values
                    )
                blocks.append(
                    TensorBlock(values, block.samples, block.components, block.properties)
                )
            result[name] = TensorMap(result[name].keys, blocks)
    _match(result, transforms["pre_return"], wrapper, system)
    return result
