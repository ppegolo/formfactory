"""The SHELX line scanner: logical lines, the state the cards set, and byte-exact rewriting."""

from __future__ import annotations

from formfactory.structure.scan import instruction_cards, lines, residue_key, rewrite

TEXT = """TITL t
REM a comment
CELL 0.71073 5 6 7 90 90 90
FVAR 1.5 0.6 =
  0.4
RESI 2 THR
PART -1
AFIX 23
C1 1 0.1 0.2 0.3 11.0 0.01 0.02 =
   0.03 0 0 0
FRAG 17 1 1 1 90 90 90
Q1 1 1.2 0 0
FEND
PART 0
HKLF 4
END
WGHT 0.1
"""


def test_a_card_joins_its_continuation_lines_and_keeps_its_physical_ones():
    cards = list(lines(TEXT))
    fvar = next(c for c in cards if c.key == "FVAR")
    assert fvar.tokens == ["FVAR", "1.5", "0.6", "0.4"]
    assert (fvar.first, fvar.last, fvar.raw) == (3, 4, ("FVAR 1.5 0.6 =", "  0.4"))


def test_a_continuation_mark_before_a_comment_continues_and_one_inside_it_does_not():
    text = "FVAR 1.5 = ! first\n  0.4\nFVAR 2 ! not a continuation =\nEND\n"
    joined, alone = list(lines(text))[:2]
    assert joined.tokens == ["FVAR", "1.5", "0.4"]
    assert alone.tokens == ["FVAR", "2"]


def test_the_state_in_force_comes_with_each_card():
    c1, q1 = [c for c in lines(TEXT) if c.is_atom and c.key != "FRAG"]
    assert (c1.residue, c1.part, c1.afix, c1.frag) == ("THR_2", 1, 23, False)
    assert (q1.part, q1.frag) == (1, True)  # a fragment's atom, inside FRAG ... FEND
    assert next(c for c in lines(TEXT) if c.key == "PART").part == 1  # the part a card opens


def test_reading_stops_after_hklf_unless_asked_to_go_on():
    assert [c.key for c in lines(TEXT)][-1] == "HKLF"
    assert [c.key for c in lines(TEXT, past_end=True)][-2:] == ["END", "WGHT"]


def test_a_card_with_atom_like_arguments_is_not_an_atom():
    text = (
        "TITL t\nHFIX 43 C1 C2 C3 C4\nC1 1 0.1 0.2 0.3 11.0 0.05\n"
        "SIMU_ALA 0.04 0.08 C1 C2 C3\nHKLF 4\nEND\n"
    )
    assert [c.key for c in instruction_cards(text)] == ["TITL", "HFIX", "SIMU", "HKLF"]
    assert next(c for c in lines(text) if c.key == "SIMU").scope == "ALA"


def test_blank_indented_and_shelxl_echo_lines_are_not_instructions():
    text = (
        "TITL t\n\n    created by SHELXL\nCONF\nACET 23K.res\ncreated by SHELXL-2018 at "
        "10:00:00 on 01-Jan-2020\nPLAN 20\nHKLF 4\n"
    )
    assert [c.key for c in instruction_cards(text)] == [
        "TITL",
        "CONF",
        "REM",
        "REM",
        "PLAN",
        "HKLF",
    ]
    assert [c.indented for c in lines(text)][:3] == [False, False, True]


def test_the_lines_after_conf_are_instructions_without_the_shelxl_echo():
    text = "CONF\nTEMP -250\nFVAR 1\nC1 1 0.1 0.2 0.3 11.0 0.05\nHKLF 4\n"
    assert [c.key for c in instruction_cards(text)] == ["CONF", "TEMP", "FVAR", "HKLF"]


def test_comments_after_an_exclamation_mark_are_cut():
    (card,) = lines("DFIX 1.5 C1 C2 ! the bond\n")
    assert card.tokens == ["DFIX", "1.5", "C1", "C2"]


def test_residue_key_is_independent_of_the_resi_field_order():
    assert residue_key(["201", "GLN"]) == residue_key(["GLN", "201"]) == "GLN_201"
    assert residue_key(["1", "THR", "A:1"]) == "THR_1_A:1"
    assert residue_key([]) == residue_key(["0"]) == ""


def test_rewrite_changes_only_the_cards_it_is_given():
    def edit(card):
        if card.key == "FVAR":
            return ["FVAR 1.0"]
        return [] if card.key == "REM" else None

    out = rewrite(TEXT, edit)
    expected = TEXT.replace("REM a comment\n", "").replace("FVAR 1.5 0.6 =\n  0.4", "FVAR 1.0")
    assert out == expected


def test_rewrite_keeps_what_follows_hklf_and_the_missing_final_newline():
    assert rewrite("A 1\nHKLF 4\nWGHT 1", lambda card: ["X"] if card.key == "WGHT" else None) == (
        "A 1\nHKLF 4\nWGHT 1"
    )
    assert rewrite("A 1\nB 2", lambda card: None) == "A 1\nB 2"


def test_a_line_that_names_no_instruction_is_an_atom_whatever_its_fields():
    text = (
        "TITL t\nFRAG 17 1 1 1 90 90 90\nFEND\nC10 3\nXXXX 1 2\n+missing.inc\n"
        "C1 1 0.1 0.2 0.3 11.0 0.05\nHKLF 4\n"
    )
    assert [c.tokens[0] for c in lines(text) if c.is_atom] == ["C10", "XXXX", "C1"]
