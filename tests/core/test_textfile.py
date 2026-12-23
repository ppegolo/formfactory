"""Text files written back with the bytes they were read with."""

from formfactory.core.textfile import read_text, write_text


def test_a_file_written_back_has_the_bytes_it_was_read_with(tmp_path):
    raw = b"TITL caf\xe9 \xc3\xa9\nCELL 0.71073 5 5 5 90 90 90\n\nEND\n"
    (tmp_path / "a.ins").write_bytes(raw)
    write_text(tmp_path / "b.ins", read_text(tmp_path / "a.ins"))
    assert (tmp_path / "b.ins").read_bytes() == raw
