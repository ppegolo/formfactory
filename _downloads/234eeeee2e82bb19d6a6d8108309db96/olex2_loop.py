"""Refine a structure in Olex2 without a GUI, with a NoSpherA2 table from ``formfactory tsc``.

    python olex2_loop.py OLEX2_DIR INS HKL WORK [--ml] [--neutron-xh] [--cycles 20] [--rounds 8]

OLEX2_DIR is the Olex2 installation that holds ``olex2c``. The spherical refinement is one
``olex2c`` run of ``--cycles`` cycles. With ``--ml`` the table is written, Olex2 refines, and the
table is written again from the refined model, until no atom moves by more than 1e-3 A or
``--rounds`` is reached. ``--neutron-xh`` first moves the riding hydrogens to the neutron
distances of ``etc/neutron.dist``. Writes ``result.json`` (R1, wR2 and shift of each round) and
leaves the last ``.res`` and ``.fcf`` in WORK.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import gemmi
import numpy as np

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def without_venvs(path: str) -> str:
    """``path`` without the folders of virtual environments.

    The Python of Olex2 takes the first ``python3`` on the path as its own; one of a virtual
    environment (a ``pyvenv.cfg`` next to its folder) replaces the packages of Olex2 with those
    of the environment, and Olex2 starts without cctbx.
    """
    return os.pathsep.join(
        folder
        for folder in path.split(os.pathsep)
        if folder and not (Path(folder).parent / "pyvenv.cfg").exists()
    )


def olex2c(olex2_dir: Path, commands: list[str], log: Path) -> str:
    """Run ``commands`` in ``olex2c``, write the output to ``log`` and return it without colours."""
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "4")
    env.update(
        {
            "LD_LIBRARY_PATH": f"{olex2_dir}/lib:{olex2_dir}/ilib:"
            f"{olex2_dir}/cctbx/cctbx_build/lib:" + env.get("LD_LIBRARY_PATH", ""),
            "PYTHONHOME": str(olex2_dir),
            "PATH": f"{olex2_dir}/bin{os.pathsep}" + without_venvs(env["PATH"]),
            "OLEX2_CCTBX_DIR": f"{olex2_dir}/cctbx",
            "BOOST_ADAPTBX_FPE_DEFAULT": "1",
            "BOOST_ADAPTBX_SIGNALS_DEFAULT": "1",
            "LOAD_HEADLESS_PLUGINS": "1",
        }
    )
    done = subprocess.run(
        [str(olex2_dir / "olex2c")],
        input="\n".join([*commands, "quit", ""]),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        cwd=olex2_dir,
        env=env,
        check=False,
    )
    log.write_text(done.stdout)
    return ANSI.sub("", done.stdout)


def atoms(path: Path) -> tuple[gemmi.UnitCell, list[np.ndarray]]:
    """Cell and fractional positions of the atoms of a SHELX file."""
    text = re.sub(r"=\s*\n\s*", " ", path.read_text())
    cell, positions, listing = None, [], False
    for line in text.splitlines():
        tokens = line.split("!")[0].split()
        if not tokens:
            continue
        key = tokens[0].upper()
        if key == "CELL":
            cell = gemmi.UnitCell(*map(float, tokens[2:8]))
        elif key == "FVAR":
            listing = True
        elif key == "HKLF":
            break
        elif listing and len(tokens) >= 5 and tokens[1].isdigit() and key not in ("AFIX", "PART"):
            positions.append(np.array(list(map(float, tokens[2:5]))))
    return cell, positions


def without_hklsrc(path: Path) -> str:
    """Text of a SHELX file without its ``HklSrc`` line."""
    return "\n".join(line for line in path.read_text().splitlines() if "HklSrc" not in line) + "\n"


def run(
    olex2_dir: Path,
    ins: Path,
    hkl: Path,
    work: Path,
    ml: bool,
    neutron_xh: bool,
    cycles: int,
    rounds: int,
) -> dict:
    """Refine ``ins`` against ``hkl`` in ``work`` and return the per-round results."""
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    shutil.copy(hkl, work / hkl.name)
    stem = ins.stem
    model = work / f"{stem}.ins"
    model.write_text(without_hklsrc(ins))
    if neutron_xh:
        moved = work / "neutron.ins"
        olex2c(
            olex2_dir,
            [f"reap {model}", f"UpdateAfix {olex2_dir}/etc/neutron.dist", f"file {moved}"],
            work / "neutron.log",
        )
        if not moved.is_file() or not moved.stat().st_size:
            raise RuntimeError(f"olex2c wrote no neutron.ins; see {work}/neutron.log")
        model.write_text(without_hklsrc(moved))
    table = work / f"{stem}.tsc"
    history = []
    for number in range(rounds if ml else 1):
        start = time.time()
        if ml:
            source = work / f"{stem}.res" if number else model
            with open(work / f"tsc{number}.log", "w") as log:
                subprocess.run(
                    ["formfactory", "tsc", str(source), str(work / hkl.name), str(table)],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=work,
                )
        written = time.time()
        (work / f"{stem}.res").unlink(missing_ok=True)
        commands = [
            f"reap {model}",
            "spy.SetParam(snum.refinement.program, olex2.refine)",
            "spy.SetParam(snum.refinement.method, Gauss-Newton)",
            f"spy.SetParam(snum.refinement.max_cycles, {cycles})",
            "spy.SetParam(snum.refinement.use_solvent_mask, False)",
            "spy.SetParam(snum.refinement.update_weight, False)",
        ]
        if ml:
            commands += [
                "spy.SetParam(snum.NoSpherA2.use_aspherical, True)",
                f"spy.SetParam(snum.NoSpherA2.source, {table})",
                f"spy.SetParam(snum.NoSpherA2.file, {table})",
                f"spy.SetParam(snum.NoSpherA2.dir, {work})",
                "spy.SetParam(snum.NoSpherA2.Max_HAR_Cycles, 1)",
                "spy.SetParam(snum.NoSpherA2.run_refine, True)",
            ]
        else:
            commands.append("spy.SetParam(snum.NoSpherA2.use_aspherical, False)")
        commands.append(f"refine {cycles}")
        output = olex2c(olex2_dir, commands, work / f"olex2_{number}.log")
        refined = work / f"{stem}.res"
        r1, wr2 = re.findall(r"R1:\s+([\d.]+) for", output), re.findall(r"wR2:\s+([\d.]+)", output)
        if not refined.exists() or not r1:
            raise RuntimeError(
                f"olex2c wrote no refined model in round {number}; see {work}/olex2_{number}.log"
            )
        cell, before = atoms(model)
        _, after = atoms(refined)
        shift = max(
            float(np.linalg.norm(cell.orthogonalize(gemmi.Fractional(*(d - np.round(d)))).tolist()))
            for d in (a - b for a, b in zip(before, after, strict=True))
        )
        history.append(
            {
                "round": number,
                "R1": float(r1[-1]),
                "wR2": float(wr2[-1]) if wr2 else None,
                "max_shift_A": shift,
                "t_tsc_s": written - start,
                "t_olex2_s": time.time() - written,
            }
        )
        model.write_text(without_hklsrc(refined))
        if shift < 1e-3:
            break
    result = {"rounds": len(history), "history": history}
    (work / "result.json").write_text(json.dumps(result, indent=1))
    return result


def main() -> None:
    """Command line of ``run``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("olex2_dir", type=Path)
    parser.add_argument("ins", type=Path)
    parser.add_argument("hkl", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--ml", action="store_true")
    parser.add_argument("--neutron-xh", action="store_true")
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=8)
    args = parser.parse_args()
    result = run(
        args.olex2_dir,
        args.ins.resolve(),
        args.hkl.resolve(),
        args.work.resolve(),
        args.ml,
        args.neutron_xh,
        args.cycles,
        args.rounds,
    )
    print(json.dumps(result["history"][-1]))
    sys.exit(0)


if __name__ == "__main__":
    main()
