"""Build ``tests/data/tiny-pet.ckpt``, the random-weight PET checkpoint of the tests.

The checkpoint has the layout of the released density model: PET with one head per block and one
readout per atomic type inside metatrain's model wrapper, the same target, atomic types and
conditioning on charge and spin. Its scaler and composition model are those of the released
checkpoint; PET itself is a few thousand times smaller and has seeded random weights. Its readouts
are scaled down so that the composition model dominates the prediction, those of the
``o3_lambda = 0`` blocks, which hold the charge, the most: the electron count is that of the
composition model, a few electrons off the formula of a molecule, and formfactory projects it as
for any model. Nothing about its densities is physical. The tests export it through
:func:`formfactory.model.export.exported` (the ``tiny_pet`` fixture) to check the export, the
prediction in slices of atoms and the stored outputs of the model.

    python tools/make_tiny_pet.py /path/to/pet-rho-omol-nospin-l-v1.0.0.ckpt

The stored outputs made with the checkpoint (``tools/make_glycine_goldens.py``,
``FORMFACTORY_REGENERATE_GOLDEN=1``) and its hash in ``tests/data/golden.sha256`` change with it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "tiny-pet.ckpt"

#: Sizes of the tiny PET; every other hyperparameter is that of the released model
SIZES = {
    "d_pet": 8,
    "d_node": 16,
    "d_feedforward": 16,
    "d_head": {"node": 4, "edge": 4},
    "num_heads": 2,
    "num_attention_layers": 1,
    "num_gnn_layers": 2,
}

#: Factors on the random readout weights: of the blocks that hold the charge, and of the others
CHARGE_SCALE, READOUT_SCALE = 0.001, 0.5


def main() -> None:
    """Write the checkpoint from the scaler, composition model and target of the released one."""
    import metatomic.torch  # noqa: F401  (registers the classes pickled in the checkpoint)
    import torch
    from metatrain.pet import PET

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("released", help="the released checkpoint of the density model")
    args = parser.parse_args()

    checkpoint = torch.load(args.released, weights_only=False, map_location="cpu")
    released = checkpoint["core"]["model_data"]
    torch.manual_seed(0)
    pet = PET({**released["model_hypers"], **SIZES}, released["dataset_info"])
    with torch.no_grad():
        for name, parameter in pet.named_parameters():
            if "last_layers" in name:
                parameter.mul_(CHARGE_SCALE if "o3_lambda_0" in name else READOUT_SCALE)
    checkpoint["core"] = pet.get_checkpoint()
    torch.save(checkpoint, OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
