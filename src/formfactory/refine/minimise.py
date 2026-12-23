"""The L-BFGS call and the HAR loop of the engine and of the dynamical model."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from formfactory.core.device import Comm

log = logging.getLogger(__name__)


def lbfgs_minimise(
    parameters: Sequence[torch.Tensor],
    evaluate: Callable[[], torch.Tensor],
    *,
    iterations: int,
    comm: Comm | None = None,
    lr: float = 1.0,
    tolerance_grad: float = 1e-7,
    tolerance_change: float = 1e-9,
) -> int:
    """L-BFGS (strong-Wolfe line search, history 20) of a loss over ``parameters``.

    Args:
        parameters: The leaves ``evaluate`` differentiates with respect to; updated in place.
        evaluate: Computes the loss at the current ``parameters`` and backpropagates it into
            their gradients.
        iterations: Maximum number of L-BFGS iterations.
        comm: The ranks that hold disjoint parts of the loss: the gradients and the loss of every
            evaluation are summed across them, so that all ranks take the same steps. ``None``
            when ``evaluate`` has already summed them.
        lr: Step length of the first iteration, as in :class:`torch.optim.LBFGS`.
        tolerance_grad: Gradient size below which L-BFGS stops.
        tolerance_change: Change of the loss or the parameters below which L-BFGS stops.

    Returns:
        The number of evaluations.
    """
    optimiser = torch.optim.LBFGS(
        list(parameters),
        lr=lr,
        max_iter=iterations,
        history_size=20,
        line_search_fn="strong_wolfe",
        tolerance_grad=tolerance_grad,
        tolerance_change=tolerance_change,
    )
    evaluations = 0

    def closure() -> torch.Tensor:
        nonlocal evaluations
        optimiser.zero_grad(set_to_none=True)
        loss = evaluate()
        if comm is not None:
            for parameter in parameters:
                if parameter.grad is not None:
                    comm.sum_(parameter.grad)
            loss = loss.detach().clone()
            comm.sum_(loss)
        evaluations += 1
        if evaluations % 5 == 1 and log.isEnabledFor(logging.DEBUG):
            log.debug(f"    evaluation {evaluations:3d}  loss = {float(loss.detach()):.6g}")
        return loss

    optimiser.step(closure)
    return evaluations


def har_loop[T](
    iterations: int,
    refine: Callable[[int], T],
    advance: Callable[[int, T], None],
    converged: Callable[[T], bool] | None = None,
) -> list[T]:
    """Refine up to ``iterations`` times, each round starting from what the one before ended with.

    Args:
        iterations: Largest number of rounds, at least one.
        refine: ``refine(k)`` runs round ``k`` and returns its outcome.
        advance: ``advance(k, outcome)`` turns the outcome of round ``k`` into the start of the
            next one; not called after the last round.
        converged: ``converged(outcome)`` tells whether a round needs no successor; the loop ends
            after the first round for which it holds (default: every round runs).

    Returns:
        The outcome of every round.
    """
    outcomes: list[T] = []
    for k in range(iterations):
        outcomes.append(refine(k))
        if converged is not None and converged(outcomes[-1]):
            break
        if k + 1 < iterations:
            advance(k, outcomes[-1])
    return outcomes
