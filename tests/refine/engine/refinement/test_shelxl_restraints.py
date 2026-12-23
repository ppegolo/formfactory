"""Restraints against the restraint listing of SHELXL (2025/1, ``MORE 3``, ``L.S. 0``).

The model of the ``U`` restraints is a five-atom chain with two isotropic carbons, one isotropic
carbon after the chain and a riding hydrogen, in a monoclinic cell; that of the geometric ones,
``GEOMETRY``, a puckered ring of six carbons. Every line below is a line of the ``.lst`` of SHELXL
for the input of ``MODEL`` or ``GEOMETRY`` with the cards of the test: the error (``U`` or distance
difference), the esd and the restraint. SHELXL prints four decimals.
"""

import numpy as np
import pytest
import torch
from helpers import iam_engine, terms_of

from formfactory.core.errors import InputError
from formfactory.refine.engine.refinement.restraint_cards import parse_restraints
from formfactory.refine.engine.refinement.specs import RestraintSpec
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import read_shelx

MODEL = """TITL restraint check, P1, beta 105
CELL 0.71073 12.0 13.0 14.0 90 105 90
ZERR 1 0.001 0.001 0.001 0 0 0
LATT 1
SFAC C H N O S
UNIT 4 8 4 4 4
{cards}
FVAR 1.0
C4 1 0.19585 0.43462 0.20706 11.0 0.03
C3 1 0.25925 0.35000 0.25142 11.0 0.045
O1 4 0.27532 0.15385 0.22184 11.0 0.02669 0.04380 =
  0.04450 -0.00210 0.01772 0.00102
C1 1 0.38314 0.19231 0.24773 11.0 0.02291 0.03053 =
  0.05000 0.01605 -0.00159 -0.00201
N1 3 0.36707 0.28846 0.27731 11.0 0.14967 0.04082 =
  0.09672 -0.00579 0.07810 0.01684
S1 5 0.47943 0.34231 0.37344 11.0 0.02713 0.06232 =
  0.04918 0.01825 0.01612 0.01326
C5 1 0.58956 0.40385 0.46218 11.0 0.06
H1 2 0.59283 0.47308 0.41781 11.0 -1.2
HKLF 4
END
"""

# RIGU 0.05 0.08: no zz for the pairs with S, whose atomic number is 8 or more above N and C
RIGU = """
  0.0075  0.0813  RIGU zz O1 C1
  0.0015  0.1321  RIGU xz O1 C1
  0.0107  0.2148  RIGU yz O1 C1
 -0.0473  0.2244  RIGU zz O1 N1
 -0.0601  0.6297  RIGU xz O1 N1
 -0.0301  1.7665  RIGU yz O1 N1
 -0.0196  0.8676  RIGU xz C1 S1
 -0.0017  2.8569  RIGU yz C1 S1
  0.0139  0.0896  RIGU zz C1 N1
 -0.0282  0.1607  RIGU xz C1 N1
 -0.0028  0.2881  RIGU yz C1 N1
 -0.0168  0.2904  RIGU xz N1 S1
 -0.0705  0.7000  RIGU yz N1 S1
"""

# SIMU 0.05 0.1 2.2: C4, O1 and C5 are terminal; an isotropic atom before an anisotropic one has
# U_iso in all six components
SIMU = """
 -0.0150  0.1000  SIMU Uiso C4 C3
 -0.1047  0.0500  SIMU U11 C3 N1
  0.0042  0.0500  SIMU U22 C3 N1
 -0.0517  0.0500  SIMU U33 C3 N1
  0.0508  0.0500  SIMU U23 C3 N1
 -0.0331  0.0500  SIMU U13 C3 N1
  0.0282  0.0500  SIMU U12 C3 N1
  0.0038  0.1000  SIMU U11 O1 C1
  0.0133  0.1000  SIMU U22 O1 C1
 -0.0055  0.1000  SIMU U33 O1 C1
 -0.0182  0.1000  SIMU U23 O1 C1
  0.0193  0.1000  SIMU U13 O1 C1
  0.0030  0.1000  SIMU U12 O1 C1
 -0.1230  0.1000  SIMU U11 O1 N1
  0.0030  0.1000  SIMU U22 O1 N1
 -0.0522  0.1000  SIMU U33 O1 N1
  0.0037  0.1000  SIMU U23 O1 N1
 -0.0604  0.1000  SIMU U13 O1 N1
 -0.0158  0.1000  SIMU U12 O1 N1
 -0.1268  0.0500  SIMU U11 C1 N1
 -0.0103  0.0500  SIMU U22 C1 N1
 -0.0467  0.0500  SIMU U33 C1 N1
  0.0218  0.0500  SIMU U23 C1 N1
 -0.0797  0.0500  SIMU U13 C1 N1
 -0.0189  0.0500  SIMU U12 C1 N1
  0.1225  0.0500  SIMU U11 N1 S1
 -0.0215  0.0500  SIMU U22 N1 S1
  0.0475  0.0500  SIMU U33 N1 S1
 -0.0240  0.0500  SIMU U23 N1 S1
  0.0620  0.0500  SIMU U13 N1 S1
  0.0036  0.0500  SIMU U12 N1 S1
 -0.0329  0.1000  SIMU U11 S1 C5
  0.0023  0.1000  SIMU U22 S1 C5
 -0.0108  0.1000  SIMU U33 S1 C5
  0.0182  0.1000  SIMU U23 S1 C5
  0.0006  0.1000  SIMU U13 S1 C5
  0.0133  0.1000  SIMU U12 S1 C5
"""

# SIMU 0.05 0.1 2.2 S1 C5 H1
SIMU_NAMED = """
 -0.0329  0.1000  SIMU U11 S1 C5
  0.0023  0.1000  SIMU U22 S1 C5
 -0.0108  0.1000  SIMU U33 S1 C5
  0.0182  0.1000  SIMU U23 S1 C5
  0.0006  0.1000  SIMU U13 S1 C5
  0.0133  0.1000  SIMU U12 S1 C5
 -0.0449  0.0500  SIMU U11 S1 H1
 -0.0097  0.0500  SIMU U22 S1 H1
 -0.0228  0.0500  SIMU U33 S1 H1
  0.0182  0.0500  SIMU U23 S1 H1
 -0.0025  0.0500  SIMU U13 S1 H1
  0.0133  0.0500  SIMU U12 S1 H1
 -0.0120  0.1000  SIMU Uiso C5 H1
"""

# DELU 0.01 0.02: no component in the listing, zz is added; the cell is oblique
DELU = """
  0.0075  0.0100  DELU zz O1 C1
 -0.0473  0.0200  DELU zz O1 N1
 -0.0295  0.0200  DELU zz C1 S1
  0.0139  0.0100  DELU zz C1 N1
  0.0852  0.0100  DELU zz N1 S1
"""

# ISOR 0.05 0.1: S1 has the isotropic C5 as a neighbour and is not terminal
ISOR = """
  0.0136  0.0500  ISOR U11 C1
  0.0060  0.0500  ISOR U22 C1
 -0.0135  0.0500  ISOR U33 C1
 -0.0160  0.0500  ISOR U23 C1
  0.0110  0.0500  ISOR U13 C1
  0.0020  0.0500  ISOR U12 C1
 -0.0625  0.0500  ISOR U11 N1
  0.0464  0.0500  ISOR U22 N1
 -0.0095  0.0500  ISOR U33 N1
  0.0058  0.0500  ISOR U23 N1
 -0.0555  0.0500  ISOR U13 N1
 -0.0168  0.0500  ISOR U12 N1
  0.0179  0.0500  ISOR U11 S1
 -0.0173  0.0500  ISOR U22 S1
 -0.0041  0.0500  ISOR U33 S1
 -0.0182  0.0500  ISOR U23 S1
 -0.0045  0.0500  ISOR U13 S1
 -0.0133  0.0500  ISOR U12 S1
  0.0101  0.1000  ISOR U11 O1
 -0.0070  0.1000  ISOR U22 O1
 -0.0077  0.1000  ISOR U33 O1
  0.0021  0.1000  ISOR U23 O1
 -0.0082  0.1000  ISOR U13 O1
 -0.0010  0.1000  ISOR U12 O1
"""

# RIGU 0 0.08 and DELU 0 0.02: the esd of zero is 0.001 for both; the listing prints four decimals
ZERO_RIGU = """
  0.0075  0.0016  RIGU zz O1 C1
  0.0015  0.0026  RIGU xz O1 C1
  0.0107  0.0043  RIGU yz O1 C1
 -0.0473  0.2244  RIGU zz O1 N1
 -0.0601  0.6297  RIGU xz O1 N1
 -0.0301  1.7665  RIGU yz O1 N1
 -0.0196  0.8676  RIGU xz C1 S1
 -0.0017  2.8569  RIGU yz C1 S1
  0.0139  0.0018  RIGU zz C1 N1
 -0.0282  0.0032  RIGU xz C1 N1
 -0.0028  0.0058  RIGU yz C1 N1
 -0.0168  0.0058  RIGU xz N1 S1
 -0.0705  0.0140  RIGU yz N1 S1
"""
ZERO_DELU = """
  0.0075  0.0010  DELU zz O1 C1
 -0.0473  0.0200  DELU zz O1 N1
 -0.0295  0.0200  DELU zz C1 S1
  0.0139  0.0010  DELU zz C1 N1
  0.0852  0.0010  DELU zz N1 S1
"""

# SIMU 0 0.1 2.2 C1 N1: the esd of zero is 0.0001
ZERO_SIMU = """
 -0.1268  0.0001  SIMU U11 C1 N1
 -0.0103  0.0001  SIMU U22 C1 N1
 -0.0467  0.0001  SIMU U33 C1 N1
  0.0218  0.0001  SIMU U23 C1 N1
 -0.0797  0.0001  SIMU U13 C1 N1
 -0.0189  0.0001  SIMU U12 C1 N1
"""

# ISOR 0 0.1: the atoms with the esd of zero are left out
ZERO_ISOR = """
  0.0101  0.1000  ISOR U11 O1
 -0.0070  0.1000  ISOR U22 O1
 -0.0077  0.1000  ISOR U33 O1
  0.0021  0.1000  ISOR U23 O1
 -0.0082  0.1000  ISOR U13 O1
 -0.0010  0.1000  ISOR U12 O1
"""

GEOMETRY = """TITL geometry check, P1, beta 105
CELL 0.71073 12.0 13.0 14.0 90 105 90
ZERR 2 0.001 0.001 0.001 0 0 0
LATT -1
SFAC C H N O
UNIT 4 4 4 4
{cards}
FVAR 1.0
C1 1 0.10 0.10 0.10 11.0 0.03
C2 1 0.21 0.12 0.12 11.0 0.03
C3 1 0.27 0.22 0.10 11.0 0.03
C4 1 0.22 0.32 0.13 11.0 0.03
C5 1 0.11 0.30 0.12 11.0 0.03
C6 1 0.05 0.21 0.09 11.0 0.03
HKLF 4
END
"""

# C1 bonds to its image across the two-fold axis, O1 and N1 to no image; a cell of two carbons that
# bond along a, to each other and to the next cell
TWOFOLD = """TITL two-fold check, P2
CELL 0.71073 10.0 11.0 12.0 90 100 90
ZERR 2 0.001 0.001 0.001 0 0 0
LATT -1
SYMM -X, Y, -Z
SFAC C H N O
UNIT 4 4 4 4
{cards}
FVAR 1.0
C1 1 0.07 0.02 0.03 11.0 0.03 0.04 0.05 0.002 0.004 0.003
O1 4 0.15 0.10 0.10 11.0 0.04 0.06 0.05 -0.004 0.008 0.006
N1 3 0.25 0.17 0.17 11.0 0.05 0.04 0.06 0.001 0.002 0.003
HKLF 4
END
"""
CHAIN = """TITL chain check, P1
CELL 0.71073 2.6 11.0 12.0 90 90 90
ZERR 2 0.001 0.001 0.001 0 0 0
LATT -1
SFAC C H N O
UNIT 4 4 4 4
{cards}
FVAR 1.0
C1 1 0.00 0.00 0.00 11.0 0.03 0.04 0.05 0.002 0.004 0.003
C2 1 0.50 0.06 0.05 11.0 0.04 0.06 0.05 -0.004 0.008 0.006
HKLF 4
END
"""

# SIMU 0.04 0.08 2.0, ISOR 0.1 0.2 and RIGU 0.004 0.004 on TWOFOLD: SHELXL lists the bond C1 -
# C1_$1 (-x, y, -z) in its connectivity table, so C1 is not terminal (SIMU s with O1, ISOR s), but
# no restraint binds C1 to its image
TWOFOLD_SIMU = """
 -0.0100  0.0400  SIMU U11 C1 O1
 -0.0200  0.0400  SIMU U22 C1 O1
  0.0000  0.0400  SIMU U33 C1 O1
  0.0060  0.0400  SIMU U23 C1 O1
 -0.0040  0.0400  SIMU U13 C1 O1
 -0.0030  0.0400  SIMU U12 C1 O1
 -0.0100  0.0800  SIMU U11 O1 N1
  0.0200  0.0800  SIMU U22 O1 N1
 -0.0100  0.0800  SIMU U33 O1 N1
 -0.0050  0.0800  SIMU U23 O1 N1
  0.0060  0.0800  SIMU U13 O1 N1
  0.0030  0.0800  SIMU U12 O1 N1
"""
TWOFOLD_ISOR = """
  0.0104  0.1000  ISOR U11 C1
  0.0004  0.1000  ISOR U22 C1
 -0.0096  0.1000  ISOR U33 C1
 -0.0020  0.1000  ISOR U23 C1
  0.0030  0.1000  ISOR U13 C1
 -0.0030  0.1000  ISOR U12 C1
  0.0100  0.1000  ISOR U11 O1
 -0.0100  0.1000  ISOR U22 O1
  0.0000  0.1000  ISOR U33 O1
  0.0040  0.1000  ISOR U23 O1
  0.0007  0.1000  ISOR U13 O1
 -0.0060  0.1000  ISOR U12 O1
  0.0009  0.2000  ISOR U11 N1
  0.0109  0.2000  ISOR U22 N1
 -0.0091  0.2000  ISOR U33 N1
 -0.0010  0.2000  ISOR U23 N1
  0.0068  0.2000  ISOR U13 N1
 -0.0030  0.2000  ISOR U12 N1
"""
TWOFOLD_RIGU = """
 -0.0103  0.0069  RIGU zz C1 O1
  0.0042  0.0118  RIGU xz C1 O1
  0.0093  0.0203  RIGU yz C1 O1
 -0.0068  0.0139  RIGU zz C1 N1
 -0.0043  0.0486  RIGU xz C1 N1
  0.0060  0.1692  RIGU yz C1 N1
  0.0027  0.0072  RIGU zz O1 N1
 -0.0102  0.0131  RIGU xz O1 N1
  0.0027  0.0237  RIGU yz O1 N1
"""

# ISOR 0.1 0.2 on CHAIN: SHELXL lists C1 - C2 C2_$2 (x - 1, y, z), and neither carbon is terminal
CHAIN_ISOR = """
  0.0100  0.1000  ISOR U11 C1
  0.0000  0.1000  ISOR U22 C1
 -0.0100  0.1000  ISOR U33 C1
 -0.0020  0.1000  ISOR U23 C1
 -0.0040  0.1000  ISOR U13 C1
 -0.0030  0.1000  ISOR U12 C1
  0.0100  0.1000  ISOR U11 C2
 -0.0100  0.1000  ISOR U22 C2
  0.0000  0.1000  ISOR U33 C2
  0.0040  0.1000  ISOR U23 C2
 -0.0080  0.1000  ISOR U13 C2
 -0.0060  0.1000  ISOR U12 C2
"""

# the atoms of TWOFOLD in P1: a chain C1 - O1 - N1, C1 and N1 terminal
REPEATED = TWOFOLD.replace("SYMM -X, Y, -Z\n", "")

# RIGU 0.008 0.002, RIGU 0.004 0.004, ISOR 0.05 0.3, ISOR 0.1 0.2, DELU 0.02 0.005 and
# DELU 0.01 0.01 on REPEATED: each pair and atom once, with the smaller esd of the two cards
REPEATED_RIGU = """
 -0.0103  0.0069  RIGU zz C1 O1
  0.0042  0.0118  RIGU xz C1 O1
  0.0093  0.0203  RIGU yz C1 O1
 -0.0068  0.0070  RIGU zz C1 N1
 -0.0043  0.0243  RIGU xz C1 N1
  0.0060  0.0846  RIGU yz C1 N1
  0.0027  0.0072  RIGU zz O1 N1
 -0.0102  0.0131  RIGU xz O1 N1
  0.0027  0.0237  RIGU yz O1 N1
"""
REPEATED_DELU = """
 -0.0103  0.0100  DELU zz C1 O1
 -0.0068  0.0050  DELU zz C1 N1
  0.0027  0.0100  DELU zz O1 N1
"""
REPEATED_ISOR = """
  0.0100  0.0500  ISOR U11 O1
 -0.0100  0.0500  ISOR U22 O1
  0.0000  0.0500  ISOR U33 O1
  0.0040  0.0500  ISOR U23 O1
  0.0007  0.0500  ISOR U13 O1
 -0.0060  0.0500  ISOR U12 O1
  0.0104  0.2000  ISOR U11 C1
  0.0004  0.2000  ISOR U22 C1
 -0.0096  0.2000  ISOR U33 C1
 -0.0020  0.2000  ISOR U23 C1
  0.0030  0.2000  ISOR U13 C1
 -0.0030  0.2000  ISOR U12 C1
  0.0009  0.2000  ISOR U11 N1
  0.0109  0.2000  ISOR U22 N1
 -0.0091  0.2000  ISOR U33 N1
 -0.0010  0.2000  ISOR U23 N1
  0.0068  0.2000  ISOR U13 N1
 -0.0030  0.2000  ISOR U12 N1
"""

# ISOR 0 0.3, ISOR 0.1 0.2, SIMU 0.04 0.08 2.5 and SIMU 0.02 0.01 2.5 C1 O1 on REPEATED: the
# esd of zero leaves no atom out, the pair C1 O1 of both SIMU takes the smaller st
REPEATED_ZERO_ISOR = REPEATED_ISOR.replace("0.0500", "0.1000")
REPEATED_SIMU = """
 -0.0100  0.0100  SIMU U11 C1 O1
 -0.0200  0.0100  SIMU U22 C1 O1
  0.0000  0.0100  SIMU U33 C1 O1
  0.0060  0.0100  SIMU U23 C1 O1
 -0.0040  0.0100  SIMU U13 C1 O1
 -0.0030  0.0100  SIMU U12 C1 O1
 -0.0100  0.0800  SIMU U11 O1 N1
  0.0200  0.0800  SIMU U22 O1 N1
 -0.0100  0.0800  SIMU U33 O1 N1
 -0.0050  0.0800  SIMU U23 O1 N1
  0.0060  0.0800  SIMU U13 O1 N1
  0.0030  0.0800  SIMU U12 O1 N1
"""

# DFIX -3.5 0.05 C1 C4, DFIX -1.4 C1 C2 and DFIX -1.0 C2 C3: SHELXL lists the pairs closer than
# the target as BUMP and leaves out C2 C3, which are 1.5463 Å apart
# residue 1 A is C4, C3, O1 and C1, residue 2 B the rest; the listings label the atoms LABEL_n
RESIDUES = MODEL.replace("\nC4 ", "\nRESI 1 A\nC4 ").replace("\nN1 ", "\nRESI 2 B\nN1 ")

# ISOR 0.05 0.1 and ISOR_B 0.01 0.02: the atoms of B take the smaller esds
RESIDUE_ISOR = """
 -0.0625  0.0100  ISOR U11 N1_2
  0.0464  0.0100  ISOR U22 N1_2
 -0.0095  0.0100  ISOR U33 N1_2
  0.0058  0.0100  ISOR U23 N1_2
 -0.0555  0.0100  ISOR U13 N1_2
 -0.0168  0.0100  ISOR U12 N1_2
  0.0179  0.0100  ISOR U11 S1_2
 -0.0173  0.0100  ISOR U22 S1_2
 -0.0041  0.0100  ISOR U33 S1_2
 -0.0182  0.0100  ISOR U23 S1_2
 -0.0045  0.0100  ISOR U13 S1_2
 -0.0133  0.0100  ISOR U12 S1_2
  0.0136  0.0500  ISOR U11 C1_1
  0.0060  0.0500  ISOR U22 C1_1
 -0.0135  0.0500  ISOR U33 C1_1
 -0.0160  0.0500  ISOR U23 C1_1
  0.0110  0.0500  ISOR U13 C1_1
  0.0020  0.0500  ISOR U12 C1_1
  0.0101  0.1000  ISOR U11 O1_1
 -0.0070  0.1000  ISOR U22 O1_1
 -0.0077  0.1000  ISOR U33 O1_1
  0.0021  0.1000  ISOR U23 O1_1
 -0.0082  0.1000  ISOR U13 O1_1
 -0.0010  0.1000  ISOR U12 O1_1
"""

# RIGU 0.05 0.08 and RIGU_B 0.004 0.004: the pair of B takes the smaller esds
RESIDUE_RIGU = """
  0.0075  0.0813  RIGU zz O1_1 C1_1
  0.0015  0.1321  RIGU xz O1_1 C1_1
  0.0107  0.2148  RIGU yz O1_1 C1_1
 -0.0473  0.2244  RIGU zz O1_1 N1_2
 -0.0601  0.6297  RIGU xz O1_1 N1_2
 -0.0301  1.7665  RIGU yz O1_1 N1_2
 -0.0196  0.8676  RIGU xz C1_1 S1_2
 -0.0017  2.8569  RIGU yz C1_1 S1_2
  0.0139  0.0896  RIGU zz C1_1 N1_2
 -0.0282  0.1607  RIGU xz C1_1 N1_2
 -0.0028  0.2881  RIGU yz C1_1 N1_2
 -0.0168  0.0232  RIGU xz N1_2 S1_2
 -0.0705  0.0560  RIGU yz N1_2 S1_2
"""

BUMP = """
 -0.3194  0.0500  BUMP d C1 C4
 -0.0973  0.0200  BUMP d C1 C2
"""

COMPONENTS = {
    "DFIX": {1: ["d"]},
    "RIGU": {3: ["zz", "xz", "yz"], 2: ["xz", "yz"]},
    "SIMU": {6: ["U11", "U22", "U33", "U12", "U13", "U23"], 1: ["Uiso"]},
    "ISOR": {6: ["U11", "U22", "U33", "U12", "U13", "U23"]},
    "DELU": {1: ["zz"]},
}


def weighted(engine, kind):
    """``{(component, atoms): residual / esd}`` of the terms of ``kind`` in the engine."""
    parameters = engine.parameters
    model = parameters.unpack()
    atoms = parameters.structure.atoms
    rows = {}
    with torch.no_grad():
        for term in terms_of(engine, kind):
            r = (
                term.residual(
                    model.x[term.atoms], model.u[term.atoms], term.target, parameters.lattice_shift
                )
                / term.sigma[:, None]
            )
            for pair, row in zip(term.atoms.tolist(), r.tolist(), strict=True):
                for name, value in zip(COMPONENTS[kind][len(row)], row, strict=True):
                    rows[(name, frozenset(atoms[i].label for i in pair))] = value
    return rows


def engine_for(tmp_path, cards, model=MODEL):
    """An engine for ``model`` with ``cards``, with the geometric restraints of the cards."""
    path = tmp_path / "m.ins"
    path.write_text(model.format(cards=cards))
    structure = read_shelx(path)
    rng = np.arange(-3, 4)
    hkl = np.array(np.meshgrid(rng, rng, rng, indexing="ij")).reshape(3, -1).T
    hkl = hkl[np.any(hkl != 0, axis=1)]
    return iam_engine(
        path,
        Reflections(hkl, np.ones(len(hkl)), np.ones(len(hkl))),
        restraints=RestraintSpec(geometry=parse_restraints(structure)),
    )


def assert_matches(engine, kind, text, rtol=0.0):
    """The engine's weighted residuals are SHELXL's, to the four decimals it prints.

    The sign of ``U_xz`` and ``U_yz`` depends on the direction of the frame axes, so the sizes are
    compared, and the residue number of a ``LABEL_n`` is dropped. ``rtol`` is for the esds that
    SHELXL prints with a few digits only.
    """
    shelxl = {}
    for line in text.strip().splitlines():
        error, esd, _, component, *atoms = line.split()
        labels = frozenset(a.partition("_")[0] for a in atoms)
        shelxl[(component, labels)] = abs(float(error)) / float(esd), float(esd)
    ours = {key: abs(value) for key, value in weighted(engine, kind).items()}
    assert ours.keys() == shelxl.keys()
    actual = np.array([ours[k] for k in shelxl])
    desired, esd = np.array(list(shelxl.values())).T
    np.testing.assert_allclose(actual * esd, desired * esd, rtol=rtol, atol=0.6e-4)


def test_rigu_matches_the_shelxl_listing(tmp_path):
    assert_matches(engine_for(tmp_path, "RIGU 0.05 0.08"), "RIGU", RIGU)


def test_global_simu_matches_the_shelxl_listing_with_isotropic_atoms(tmp_path):
    assert_matches(engine_for(tmp_path, "SIMU 0.05 0.1 2.2"), "SIMU", SIMU)


def test_named_simu_matches_the_shelxl_listing_with_a_hydrogen(tmp_path):
    assert_matches(engine_for(tmp_path, "SIMU 0.05 0.1 2.2 S1 C5 H1"), "SIMU", SIMU_NAMED)


def test_delu_matches_the_shelxl_listing_in_an_oblique_cell(tmp_path):
    assert_matches(engine_for(tmp_path, "DELU 0.01 0.02"), "DELU", DELU)


def test_isor_counts_an_isotropic_neighbour_as_a_bond(tmp_path):
    assert_matches(engine_for(tmp_path, "ISOR 0.05 0.1"), "ISOR", ISOR)


def test_an_esd_of_zero_is_raised_to_the_smallest_one_of_shelxl(tmp_path):
    engine = engine_for(tmp_path, "RIGU 0 0.08\nDELU 0 0.02")
    assert_matches(engine, "RIGU", ZERO_RIGU, rtol=0.05)
    assert_matches(engine, "DELU", ZERO_DELU, rtol=0.05)
    assert_matches(engine_for(tmp_path, "SIMU 0 0.1 2.2 C1 N1"), "SIMU", ZERO_SIMU, rtol=5e-3)


def test_an_isor_esd_of_zero_leaves_the_atoms_out(tmp_path):
    assert_matches(engine_for(tmp_path, "ISOR 0 0.1"), "ISOR", ZERO_ISOR)


def test_a_negative_dfix_holds_a_pair_apart_as_the_bump_restraint_of_shelxl(tmp_path):
    cards = "DFIX -3.5 0.05 C1 C4\nDFIX -1.4 C1 C2\nDFIX -1.0 C2 C3"
    engine = engine_for(tmp_path, cards, GEOMETRY)
    assert_matches(engine, "DFIX", BUMP + "  0.0000  0.0200  BUMP d C2 C3")


def test_a_bond_to_a_symmetry_image_makes_an_atom_not_terminal_but_no_pair(tmp_path):
    engine = engine_for(tmp_path, "SIMU 0.04 0.08 2.0\nISOR 0.1 0.2\nRIGU 0.004 0.004", TWOFOLD)
    assert_matches(engine, "SIMU", TWOFOLD_SIMU)
    assert_matches(engine, "ISOR", TWOFOLD_ISOR)
    assert_matches(engine, "RIGU", TWOFOLD_RIGU, rtol=5e-3)


def test_a_bond_to_the_next_cell_makes_an_atom_not_terminal(tmp_path):
    assert_matches(engine_for(tmp_path, "ISOR 0.1 0.2", CHAIN), "ISOR", CHAIN_ISOR)


def test_repeated_cards_restrain_each_pair_once_with_the_smallest_esd(tmp_path):
    cards = (
        "RIGU 0.008 0.002\nRIGU 0.004 0.004\nISOR 0.05 0.3\nISOR 0.1 0.2\n"
        "DELU 0.02 0.005\nDELU 0.01 0.01"
    )
    engine = engine_for(tmp_path, cards, REPEATED)
    for kind, text, count in (
        ("RIGU", REPEATED_RIGU, 3),
        ("DELU", REPEATED_DELU, 3),
        ("ISOR", REPEATED_ISOR, 3),
    ):
        assert sum(len(t.atoms) for t in terms_of(engine, kind)) == count
        assert_matches(engine, kind, text, rtol=5e-3)
    cards = "ISOR 0 0.3\nISOR 0.1 0.2\nSIMU 0.04 0.08 2.5\nSIMU 0.02 0.01 2.5 C1 O1"
    engine = engine_for(tmp_path, cards, REPEATED)
    assert sum(len(t.atoms) for t in terms_of(engine, "SIMU")) == 2
    assert_matches(engine, "SIMU", REPEATED_SIMU)
    assert_matches(engine, "ISOR", REPEATED_ZERO_ISOR)


def test_a_residue_card_merges_with_the_global_one_on_the_atoms_of_its_residue(tmp_path):
    engine = engine_for(tmp_path, "ISOR 0.05 0.1\nISOR_B 0.01 0.02", RESIDUES)
    assert_matches(engine, "ISOR", RESIDUE_ISOR)
    engine = engine_for(tmp_path, "RIGU 0.05 0.08\nRIGU_B 0.004 0.004", RESIDUES)
    assert_matches(engine, "RIGU", RESIDUE_RIGU, rtol=5e-3)


@pytest.mark.parametrize(
    "cards", ["ISOR_C 0.05 0.1", "ISOR_3 0.05 0.1", "SIMU_C", "DFIX_C 1.5 C1 N1"]
)
def test_a_residue_qualifier_that_matches_no_residue_is_refused(tmp_path, cards):
    with pytest.raises(InputError, match=f"^{cards[:6]}: the model has no residue {cards[5]};"):
        engine_for(tmp_path, cards, RESIDUES)


@pytest.mark.parametrize(
    ("card", "number", "rms"),
    [
        ("SADI 0.02 C1 C2 C2 C3", 1, 0.2436),
        ("SADI 0.03 C3 C4 C4 C5 C5 C6", 3, 0.1587),
        ("FLAT 0.1 C1 C2 C3 C4", 1, 1.5906),
        ("FLAT 0.05 C1 C2 C3 C4 C5 C6", 3, 1.4673),
    ],
)
def test_sadi_and_flat_add_the_restraints_of_the_shelxl_summary(tmp_path, card, number, rms):
    """SHELXL's summary of the restraints applied: their number and rms deviation for one card.

    ``SADI`` of ``n`` distances is the ``n (n - 1) / 2`` differences of every two, ``FLAT`` of ``n``
    atoms the ``n - 3`` triple products, each with the esd of the card.
    """
    engine = engine_for(tmp_path, card, GEOMETRY)
    (term,) = terms_of(engine, card[:4])
    model = engine.parameters.unpack()
    with torch.no_grad():
        loss = term.loss(model.x, model.u, engine.parameters.lattice_shift)
    sigma = float(card.split()[1])
    assert float(loss) == pytest.approx(number * (rms / sigma) ** 2, rel=1e-3)


@pytest.mark.parametrize(
    ("model", "cards", "number"),
    [
        (MODEL, "RIGU 0.05 0.08", 13),
        (MODEL, "SIMU 0.05 0.1 2.2", 37),
        (MODEL, "DELU 0.01 0.02", 5),
        (MODEL, "ISOR 0.05 0.1", 24),
        (MODEL, "ISOR 0 0.1", 6),
        (GEOMETRY, "DFIX 1.5 C1 C2\nDANG 2.5 C1 C3", 2),
        (GEOMETRY, "DFIX -3.5 0.05 C1 C4\nDFIX -1.4 C1 C2\nDFIX -1.0 C2 C3", 2),
        (GEOMETRY, "SADI 0.02 C1 C2 C2 C3", 1),
        (GEOMETRY, "SADI 0.03 C3 C4 C4 C5 C5 C6", 3),
        (GEOMETRY, "FLAT 0.05 C1 C2 C3 C4 C5 C6", 3),
        (TWOFOLD, "SIMU 0.04 0.08 2.0\nISOR 0.1 0.2\nRIGU 0.004 0.004", 39),
        (RESIDUES, "ISOR_A 0.05 0.1", 12),
        (RESIDUES, "ISOR_2 0.05 0.1", 12),
        (RESIDUES, "ISOR_* 0.05 0.1", 24),
        (RESIDUES, "RIGU_A 0.05 0.08", 3),
        (RESIDUES, "RIGU_B 0.05 0.08", 2),
        (RESIDUES, "DELU_* 0.01 0.02", 2),
        (RESIDUES, "SIMU_A 0.05 0.1 2.2", 7),
        (RESIDUES, "SIMU_* 0.05 0.1 2.2", 19),
    ],
)
def test_the_number_of_restraints_is_the_one_shelxl_reports(tmp_path, model, cards, number):
    """``REM ... parameters refined using N restraints`` in the ``.res`` of SHELXL.

    One per component of a listing above; the third negative ``DFIX`` binds a pair farther apart
    than its target, which SHELXL does not count. A card with a residue qualifier restrains the
    atoms of each residue it names, and the pairs bonded within it.
    """
    assert engine_for(tmp_path, cards, model).snapshot().n_restraints == number
