"""The notice an experimental feature logs when it is used."""

import logging

import pytest

from formfactory._cli.cli import main
from formfactory.core.device import ranks
from formfactory.core.experimental import warn_experimental

NOTICE = "{} is experimental: it is tested for consistency with the rest of the package only"


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_the_notice_names_the_feature_and_is_one_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        warn_experimental("a thing")
    assert _warnings(caplog) == [NOTICE.format("a thing")]


@pytest.mark.parametrize("command", [["refine"], ["refine", "kinematical"]])
def test_the_help_calls_the_kinematical_engine_experimental(command, capsys):
    from formfactory._cli.cli import EPILOG

    line = next(line for line in EPILOG.splitlines() if "refine kinematical" in line)
    assert "experimental" in line
    with pytest.raises(SystemExit):
        main([*command, "--help"])
    assert "The engine is experimental: its commands and options may change." in " ".join(
        capsys.readouterr().out.split()
    )


def test_a_distributed_run_logs_the_notice_and_a_single_process_run_does_not(monkeypatch, caplog):
    import torch

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        ranks("cpu", False)
        assert not _warnings(caplog)
        ranks("cpu", True)
    assert _warnings(caplog) == [NOTICE.format("--distributed")]


def test_refine_dynamical_logs_the_notice_with_its_validation(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr("formfactory._cli.refine.refine_or_reuse", lambda *args, **kwargs: None)
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        main(["refine", "dynamical", "m.ins", "d.cif_pets", str(tmp_path)])
    assert _warnings(caplog) == [
        "formfactory refine dynamical is experimental: its commands and options may change; "
        "it is validated against deposited dynamical refinements on the cases the documentation "
        "lists"
    ]


def test_refine_kinematical_logs_the_notice_with_its_validation(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr("formfactory._cli.refine.refine_or_reuse", lambda *args, **kwargs: None)
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        main(["refine", "kinematical", "m.ins", "m.hkl", str(tmp_path)])
    assert _warnings(caplog) == [
        "formfactory refine kinematical is experimental: its commands and options may change; "
        "it is validated against SHELXL on the cases the documentation lists"
    ]


def test_refine_report_logs_the_notice(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr("formfactory._cli.refine.structure_report", lambda run: "report")
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        main(["refine", "report", str(tmp_path)])
    assert _warnings(caplog) == [NOTICE.format("formfactory refine report")]
