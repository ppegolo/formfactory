"""The handler a command attaches to the ``formfactory`` logger."""

import io
import logging

from formfactory.core.errors import to_stream

log = logging.getLogger("formfactory.shelxl.example")


def test_the_info_and_warning_lines_go_to_the_stream_after_the_prefix():
    stream = io.StringIO()
    with to_stream(stream, "prefix: "):
        log.debug("not shown")
        log.info("hello")
        log.warning("take care")
        log.error("failed")
    assert stream.getvalue() == "prefix: hello\nprefix: warning: take care\nprefix: failed\n"


def test_the_handler_and_the_level_are_gone_after_the_block():
    logger = logging.getLogger("formfactory")
    handlers, level = list(logger.handlers), logger.level
    with to_stream(io.StringIO()):
        assert len(logger.handlers) == len(handlers) + 1
    assert logger.handlers == handlers and logger.level == level


def test_the_debug_environment_adds_the_debug_lines(monkeypatch):
    monkeypatch.setenv("FORMFACTORY_DEBUG", "1")
    stream = io.StringIO()
    with to_stream(stream):
        log.debug("detail")
    assert stream.getvalue() == "detail\n"


def test_only_the_first_process_of_a_launch_reports(monkeypatch):
    monkeypatch.setenv("RANK", "1")
    stream = io.StringIO()
    with to_stream(stream):
        log.info("hello")
    assert stream.getvalue() == ""
