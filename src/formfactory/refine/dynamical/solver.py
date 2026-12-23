"""``BlochSolver``: the Bloch-wave intensities of the integration blocks of a frame-wise data set.

The blocks (``formfactory.refine.dynamical.model.DynamicalModel.blocks``) are the beams of a short
range of goniometer angles of one frame. The solver groups them by beam count into buckets, pads
each block to the count of its bucket and solves a bucket as one batch of Bloch matrices
(``formfactory.refine.dynamical.bloch.bloch_amplitudes``), averaged over the thickness profile and
the beam spread.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.utils.checkpoint

from formfactory.refine.dynamical.bloch import bloch_amplitudes

if TYPE_CHECKING:
    from formfactory.refine.dynamical.settings import DynamicalSettings

#: diagonal of the first padded beam and the step between padded beams, in Gershgorin radii
_PAD_START = 1.25
_PAD_STEP = 0.05

#: smallest radius the padding is scaled by, Å^-1 (a beam set with neither coupling nor excitation
#: error would otherwise pad onto its own spectrum)
_RADIUS_FLOOR = 1e-3

#: share of the free device memory a batch of Bloch matrices may take by default
_FREE_SHARE = 0.125

#: batch memory on a CPU, bytes
_CPU_BUDGET = 2 * 10**9


def _keep_eigh(ctx: object, op: object, *args: object, **kwargs: object) -> object:
    """Keep the eigendecomposition of a checkpointed bucket and recompute the rest."""
    from torch.utils.checkpoint import CheckpointPolicy

    if op is torch.ops.aten._linalg_eigh.default:
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


@dataclass
class Bucket:
    """Integration blocks padded to one beam count ``n``, solved as one batch of Bloch matrices.

    A block of ``m < n`` beams gets ``n - m`` extra beams with no coupling to any other beam
    and a diagonal outside the spectrum of its real beams (``pad`` times the Gershgorin
    radius of the matrix, ``pad > 1``). The matrix is then block diagonal, the amplitudes of the
    real beams are those of the unpadded matrix and the extra amplitudes are zero.

    The shape comments give the counts per block (``B``), matrix (``M``) and refined reflection
    (``E``); ``flat`` indexes the potential with the padding mapped to its trailing zero.
    """

    flat: torch.Tensor  # (B, n, n)
    g: torch.Tensor  # (B, n, 3)
    q: torch.Tensor  # (B, n)
    pad: torch.Tensor  # (B, n)
    frame: torch.Tensor  # (B,)
    crystal: torch.Tensor  # (B,)
    n_steps: torch.Tensor  # (B,)
    directions: torch.Tensor  # (M, 3)
    block_of: torch.Tensor  # (M,)
    entry_block: torch.Tensor  # (E,)
    entry_beam: torch.Tensor  # (E,)
    entry_target: torch.Tensor  # (E,)


class BlochSolver:
    """The Bloch-wave intensity of every refined reflection, from the potential and the crystal.

    Args:
        blocks: The integration blocks
            (``formfactory.refine.dynamical.model.DynamicalModel.blocks``).
        settings: The thickness, beam-spread and solver settings; read at every call.
        wavelength: Electron wavelength, Å.
        grid_size: Number of points of the dense potential grid the blocks' ``flat`` indices
            address.
        mosaic_direction: Unit vector per frame, ``(n_frames, 3)``, along which the beam spread
            tilts the beam.
        frame_alpha: Goniometer angle of every frame, rad, ``(n_frames,)``.
        frame_crystal: The crystal of every frame, ``(n_frames,)``.
        real_dtype: Real dtype of the intensities.
        device: Torch device.
    """

    #: beam counts of the integration blocks are rounded up to a multiple of this, and the blocks
    #: of one rounded size are solved together
    BUCKET_WIDTH = 16

    def __init__(
        self,
        blocks: list[dict],
        settings: DynamicalSettings,
        *,
        wavelength: float,
        grid_size: int,
        mosaic_direction: torch.Tensor,
        frame_alpha: torch.Tensor,
        frame_crystal: torch.Tensor,
        real_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.blocks = blocks
        self.settings = settings
        self.wavelength = wavelength
        self.grid_size = grid_size
        self.mosaic_direction = mosaic_direction
        self.frame_alpha = frame_alpha
        self.frame_crystal = frame_crystal
        self.real_dtype = real_dtype
        self.device = device
        self._buckets: list[Bucket] | None = None

    @property
    def hermitian(self) -> bool:
        """Whether the matrices are solved by ``eigh``."""
        return not self.settings.absorption and self.settings.solver == "eigh"

    @property
    def budget(self) -> float:
        """Bytes one batch of Bloch matrices may take.

        ``gpu_memory`` if set, else a share of the free device memory, counting what the caching
        allocator holds unused as free.
        """
        if self.settings.gpu_memory is not None:
            return self.settings.gpu_memory * 1e9
        if self.device.type != "cuda":
            return _CPU_BUDGET
        free, _ = torch.cuda.mem_get_info(self.device)
        free += torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        return _FREE_SHARE * free

    def matrix_bytes(self, n: int) -> int:
        """Peak device memory of the solve (forward and backward) of one ``n``-beam matrix.

        The forward pass of ``eigh`` takes a workspace of ``4 n^2 + 768 n + 2^16`` elements per
        matrix in cuSOLVER's batched solver, beside the gathered potential
        and the matrix; the backward pass about ``6 n^2``. ``matrix_exp`` takes ``50 n^2`` in the
        backward pass beside one ``n^2`` kept per thickness.

        Args:
            n: Beam count of the matrix.

        Returns:
            The bytes.
        """
        itemsize = 2 * self.real_dtype.itemsize
        if self.hermitian:
            return itemsize * (7 * n * n + 768 * n + 2**16)
        n_thickness = self._thickness_samples(
            torch.zeros(1, dtype=self.real_dtype, device=self.device)
        ).shape[-1]
        return itemsize * (50 + n_thickness) * n * n

    @property
    def buckets(self) -> list[Bucket]:
        """The blocks grouped by beam count rounded up to ``BUCKET_WIDTH``, and padded."""
        if self._buckets is None:
            self._buckets = self._build_buckets()
        return self._buckets

    def intensities(
        self,
        potential: torch.Tensor,
        thickness: torch.Tensor,
        thickness_tilt: torch.Tensor,
        mosaic: torch.Tensor,
        n_used: int,
        checkpoint: bool,
    ) -> torch.Tensor:
        """``I_calc`` (Bloch, unscaled) for every refined reflection.

        The Gaussian beam-spread (mosaic) quadrature stands in for Jana2020's ``mosaicity``/
        ``EDMAve`` (Petříček et al., Z. Kristallogr. 238, 271 (2023)).

        Args:
            potential: ``U_g`` on the dense grid followed by one zero, the slot of the padding.
            thickness: Crystal thickness, Å, ``(n_crystals,)``.
            thickness_tilt: Per-crystal ``C`` of the ``"tilt"`` thickness model.
            mosaic: Per-crystal beam spread, rad.
            n_used: Number of refined reflections.
            checkpoint: Gradient checkpointing over each bucket (memory for compute): the
                eigendecompositions are kept and the rest of the bucket is recomputed for the
                backward pass; ignored when no gradient is tracked.

        Returns:
            Calculated intensities, shape ``(n_used,)``.
        """
        out = torch.zeros(n_used, dtype=self.real_dtype, device=self.device)
        for bucket in self.buckets:
            if checkpoint and torch.is_grad_enabled():
                value = torch.utils.checkpoint.checkpoint(
                    self._solve_bucket,
                    bucket,
                    potential,
                    thickness,
                    thickness_tilt,
                    mosaic,
                    use_reentrant=False,
                    context_fn=partial(
                        torch.utils.checkpoint.create_selective_checkpoint_contexts, _keep_eigh
                    ),
                )
            else:
                value = self._solve_bucket(bucket, potential, thickness, thickness_tilt, mosaic)
            out = out.index_add(
                0, bucket.entry_target, value[bucket.entry_block, bucket.entry_beam]
            )
        return out

    def _build_buckets(self) -> list[Bucket]:
        """Group ``blocks`` by rounded beam count within :attr:`budget`, largest solve first.

        The largest solve comes first so that the caching allocator serves the later ones from
        the memory it already holds.
        """
        sizes = [block["hkl"].shape[0] for block in self.blocks]
        budget = self.budget
        nodes = 2 if self.settings.mosaic > 0 else 1  # beam-spread nodes per direction
        groups: list[tuple[int, list[int]]] = []  # (padded beam count, block indices)
        matrices = 0
        for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
            n = -(-sizes[i] // self.BUCKET_WIDTH) * self.BUCKET_WIDTH
            n_matrices = nodes * self.blocks[i]["directions"].shape[0]
            if (
                groups
                and groups[-1][0] == n
                and ((matrices + n_matrices) * self.matrix_bytes(n) <= budget)
            ):
                groups[-1][1].append(i)
                matrices += n_matrices
            else:
                groups.append((n, [i]))
                matrices = n_matrices

        def memory(group: tuple[int, list[int]]) -> int:
            n, members = group
            n_matrices = sum(nodes * self.blocks[i]["directions"].shape[0] for i in members)
            return n_matrices * self.matrix_bytes(n)

        groups.sort(key=lambda group: -memory(group))
        return [self._bucket(n, [self.blocks[i] for i in members]) for n, members in groups]

    def _bucket(self, n: int, blocks: list[dict]) -> Bucket:
        """One :class:`Bucket` of ``blocks`` padded to ``n`` beams."""
        dt, dev = self.real_dtype, self.device
        size = len(blocks)
        flat = torch.full((size, n, n), self.grid_size, dtype=torch.long, device=self.device)
        g = torch.zeros(size, n, 3, dtype=dt, device=dev)
        q = torch.zeros(size, n, dtype=dt, device=dev)
        pad = torch.zeros(size, n, dtype=dt, device=dev)
        for b, block in enumerate(blocks):
            m = block["hkl"].shape[0]
            flat[b, :m, :m] = block["flat"]
            g[b, :m] = block["g"]
            q[b, :m] = block["q"]
            pad[b, m:] = _PAD_START + _PAD_STEP * torch.arange(n - m, dtype=dt, device=dev)

        def stacked(key: str) -> torch.Tensor:
            return torch.cat([block[key] for block in blocks])

        def owner(key: str) -> torch.Tensor:
            """The index of the block each element of ``key`` belongs to."""
            return torch.cat(
                [
                    torch.full((len(block[key]),), b, device=self.device)
                    for b, block in enumerate(blocks)
                ]
            )

        return Bucket(
            flat=flat,
            g=g,
            q=q,
            pad=pad,
            frame=torch.tensor([b["frame"] for b in blocks], device=self.device),
            crystal=torch.tensor([b["crystal"] for b in blocks], device=self.device),
            n_steps=torch.tensor([b["n_steps"] for b in blocks], dtype=dt, device=dev),
            directions=stacked("directions"),
            block_of=owner("directions"),
            entry_block=owner("row"),
            entry_beam=stacked("row"),
            entry_target=stacked("target"),
        )

    def bucket_matrices(
        self,
        bucket: Bucket,
        potential: torch.Tensor,
        mosaic: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """The padded Bloch matrices of a bucket, with the block of each and their weight.

        Args:
            bucket: One of ``buckets``.
            potential: ``U_g`` on the dense grid followed by one zero.
            mosaic: Per-crystal beam spread, rad.

        Returns:
            The matrices ``(M, n, n)``, the block of each matrix ``(M,)`` and the weight of each
            beam-spread node.
        """
        K = 1.0 / self.wavelength
        frame = bucket.frame
        block_of = bucket.block_of
        directions = bucket.directions
        weight = 1.0
        if self.settings.mosaic > 0:
            # Gauss-Hermite, two nodes: +-sigma, weights 1/2 each
            node = (mosaic[bucket.crystal].abs()[:, None] * self.mosaic_direction[frame])[block_of]
            directions = torch.cat([directions + node, directions - node])
            block_of = torch.cat([block_of, block_of])
            weight = 0.5
        directions = directions / torch.linalg.norm(directions, dim=1, keepdim=True)
        sg = torch.einsum("mng,mg->mn", bucket.g[block_of], directions) - bucket.q[block_of]
        u = (potential[bucket.flat] / (2 * K))[block_of]  # (M, n, n)
        # Gershgorin: every eigenvalue of the real beams lies within `radius` of zero
        radius = (sg.detach().abs() + u.detach().abs().sum(-1)).amax(-1, keepdim=True)
        padding = bucket.pad[block_of] * radius.clamp_min(_RADIUS_FLOOR)
        diagonal = (sg + padding).to(u.dtype)
        if self.settings.absorption:
            # U_0 (1 + i a) / 2K, whose imaginary part is the mean absorption
            diagonal = diagonal + u.diagonal(dim1=-2, dim2=-1)
        matrix = u.diagonal_scatter(diagonal, dim1=-2, dim2=-1)
        return matrix, block_of, weight

    def _solve_bucket(
        self,
        bucket: Bucket,
        potential: torch.Tensor,
        thickness: torch.Tensor,
        thickness_tilt: torch.Tensor,
        mosaic: torch.Tensor,
    ) -> torch.Tensor:
        """Intensities ``(B, n)`` of every (padded) beam of every block of ``bucket``."""
        matrix, block_of, weight = self.bucket_matrices(bucket, potential, mosaic)
        frame = bucket.frame
        factor = self.frame_thickness_factor(frame, thickness_tilt)
        t = self._thickness_samples(thickness[bucket.crystal] * factor)  # (B, T)
        psi = bloch_amplitudes(
            matrix,
            t[block_of],
            hermitian=self.hermitian,
        )
        intensity = psi.abs() ** 2  # (M, T, n)
        t_weights = self.thickness_weights()
        if t_weights is None:
            intensity = intensity.mean(-2)  # equal-weight thickness nodes
        else:
            intensity = (intensity * t_weights[:, None]).sum(-2)
        per_block = intensity.new_zeros(bucket.flat.shape[:2]).index_add(0, block_of, intensity)
        return weight * per_block / bucket.n_steps[:, None]

    def _thickness_samples(self, thickness: torch.Tensor) -> torch.Tensor:
        """Thicknesses to average the intensity over (one value for a parallel-sided plate).

        Ribbon profile: Palatinus, Petříček & Corrêa, Acta Cryst. A71, 235 (2015), section 2.5 and
        appendix A, eqs. 11 and 18. The samples of each thickness in ``thickness`` of shape
        ``(...)`` come out along a trailing axis, shape ``(..., T)``.
        """
        s = self.settings
        if s.thickness_profile == "flat" or s.thickness_points <= 1:
            return thickness[..., None]
        n = s.thickness_points
        mid = (torch.arange(n, dtype=self.real_dtype, device=self.device) + 0.5) / n
        return thickness[..., None] * mid

    def thickness_weights(self) -> torch.Tensor | None:
        """Interval weights ``F(tau_i + d/2) - F(tau_i - d/2)`` of the ribbon profile.

        Palatinus, Petříček & Corrêa, Acta Cryst. A71, 235 (2015), eq. 11 and appendix A.

        Returns:
            The weights, ``(thickness_points,)``, summing to one; ``None`` for the flat profile.
        """
        s = self.settings
        if s.thickness_profile != "ribbon" or s.thickness_points <= 1:
            return None
        n = s.thickness_points
        edges = torch.arange(n + 1, dtype=self.real_dtype, device=self.device) / n
        f = s.flatness
        # two discs of radius R (reduced units, t_max = 1, D = 1/f) displaced so that the
        # lens is 1 thick at the centre and 0 at lateral distance D/2: R = (D^2 + 1)/4
        radius = (1.0 / f**2 + 1.0) / 4.0
        x = torch.sqrt(torch.clamp(radius**2 - (edges / 2.0 + radius - 0.5) ** 2, min=0.0))
        cdf = 1.0 - 2.0 * x * f  # 1 - 2x / D
        weights = cdf[1:] - cdf[:-1]
        return weights / weights.sum()

    def frame_thickness_factor(self, frame: torch.Tensor, tilt: torch.Tensor) -> torch.Tensor:
        """Multiplier of the crystal thickness for frames (``settings.thickness_model``).

        The ``"tilt"`` law, ``t(alpha) = t0 [C / cos(alpha) + (1 - C)]``, is Jana2020's
        ``tiltcorr``/``EDTilt`` (Petříček et al., Z. Kristallogr. 238, 271 (2023)).

        Args:
            frame: Frame indices, integer tensor of shape ``(n,)``.
            tilt: Per-crystal ``C`` of the ``"tilt"`` law, shape ``(n_crystals,)``.

        Returns:
            The factor of every frame, shape ``(n,)``; all ones for the ``"crystal"`` model.
        """
        if self.settings.thickness_model == "crystal":
            return torch.ones(frame.shape, dtype=self.real_dtype, device=self.device)
        c = tilt[self.frame_crystal[frame]]
        return c / torch.cos(self.frame_alpha[frame]) + (1.0 - c)
