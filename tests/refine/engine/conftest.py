"""Run directories of ``formfactory refine kinematical`` on the glycine fixture, made once."""

import pytest
from helpers import engine_refine


@pytest.fixture(scope="session")
def iam_run(tmp_path_factory):
    return engine_refine(tmp_path_factory.mktemp("iam"), "--ff", "iam")


@pytest.fixture(scope="session")
def converged_run(tmp_path_factory):
    return engine_refine(
        tmp_path_factory.mktemp("converged"), "--ff", "iam", "--cycles", "4", "--iterations", "50"
    )
