"""The L-BFGS call the engine and the dynamical model share."""

import pytest
import torch
from helpers import run_ranks

from formfactory.refine.minimise import lbfgs_minimise


def test_it_minimises_a_quadratic_and_counts_the_evaluations():
    x = torch.tensor([3.0, -2.0], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([1.0, 4.0], dtype=torch.float64)
    calls = []

    def evaluate():
        calls.append(1)
        loss = ((x - target) ** 2).sum()
        loss.backward()
        return loss

    n = lbfgs_minimise([x], evaluate, iterations=20)
    assert n == len(calls) > 1
    assert x.detach() == pytest.approx(target, abs=1e-6)


def test_ranks_holding_parts_of_the_loss_take_the_steps_of_the_sum():
    targets = torch.tensor([[1.0, 4.0], [3.0, 0.0]], dtype=torch.float64)

    def rank(comm):
        x = torch.tensor([0.5, 0.5], dtype=torch.float64, requires_grad=True)

        def evaluate():
            loss = ((x - targets[comm.rank]) ** 2).sum()
            loss.backward()
            return loss

        lbfgs_minimise([x], evaluate, iterations=20, comm=comm)
        return x.detach()

    for x in run_ranks(2, rank):
        assert x == pytest.approx(targets.mean(0), abs=1e-6)
