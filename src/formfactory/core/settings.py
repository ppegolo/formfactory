"""The settings of a run: the density model and the hardware, and the settings of the structure.

``KEYS`` declares each setting once: its help text, default, type and test, and where else than
the command line or the Python call a value may come from. A machine key (``model``,
``device``, ``shelxl``) may come from the environment, ``FORMFACTORY_<KEY>``, or from the user
settings file that ``formfactory configure`` writes, one ``key = value`` line each; a structure
key from the structure's ``NAME.formfactory.yaml`` (:func:`read_settings`). The stand-alone
``tools/shelxl_remote.py`` reads and writes the same settings file with code of its own.

:meth:`Settings.resolve` takes each setting from the value given, then the structure's file for
a structure key, then the environment and then the settings file for a machine key, then the
default, and returns a frozen :class:`Settings` with the origin of every value.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
import tomllib
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, NamedTuple

import yaml

from formfactory.core.errors import InputError, wrong_argument

log = logging.getLogger(__name__)

#: Latest version of each named density model.
MODELS = {"pet-rho-omol-l": "1.0.0"}

#: The model every command uses without ``--model``.
DEFAULT_MODEL = "pet-rho-omol-l"

#: The refusal of a molecule predicted on its own in a model with disorder.
MOLECULE_PART = "unit=molecule does not handle disorder (PART); use unit=cell"
#: The refusal of a fragment with ``unit=molecule``.
FRAGMENT_CELL = "fragment needs unit=cell"

#: What a value of each type must be, as a refusal names it.
KINDS = {int: "an integer", float: "a number", bool: "true or false", str: "text"}

#: The keys of the settings file that ``tools/shelxl_remote.py`` reads and writes for itself.
REMOTE_KEYS = ("remote_host", "remote_dir", "remote_command", "remote_ssh_options")

#: The test of a count: at least 1.
AT_LEAST_ONE = (lambda value: value >= 1, "must be at least 1")

_NOT_KEY_VALUE = (
    "not key: value lines, a fragment given by its atoms (a list), charge and multiplicity"
)
_FRAGMENT_FORMAT = (
    "expected ATOMS:CHARGE:MULTIPLICITY, the multiplicity at least 1, for example FE_54~1:-1:6"
)
_FRAGMENT = re.compile(r"\w+(~\d+)?(,\w+(~\d+)?)*:[+-]?\d+:\+?0*[1-9]\d*")


def config_path() -> Path:
    """The settings file: ``$FORMFACTORY_CONFIG``, else ``formfactory/config.toml`` there.

    Returns:
        The path (the file need not exist).
    """
    if os.environ.get("FORMFACTORY_CONFIG"):
        return Path(os.environ["FORMFACTORY_CONFIG"])
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "formfactory" / "config.toml"


def read_config() -> dict:
    """The settings in the file (an empty dictionary if there is none).

    Returns:
        ``{key: value}``.

    Raises:
        InputError: The file is not TOML.
    """
    path = config_path()
    if not path.is_file():
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except ValueError as err:
        raise InputError(
            f"the settings file {path} cannot be read ({err}); correct it, or "
            "delete it and run formfactory configure again"
        ) from None


def write_config(given: dict) -> dict:
    """Merge ``given`` into the settings file and print where it is and what it holds.

    Args:
        given: The settings to set.

    Returns:
        All settings now in the file.
    """
    path = config_path()
    config = {**read_config(), **given}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in config.items()))
    print(f"settings in {path}: " + ", ".join(f"{k} = {v}" for k, v in config.items()))
    return config


def check_value(
    name: str,
    value: Any,
    *,
    type: Any,
    choices: Sequence[Any] | None = None,
    valid: tuple[Callable[[Any], bool], str] | None = None,
    several: bool = False,
    shown: str | None = None,
) -> None:
    """Refuse a value that is not of its type or one of its choices, or fails its test.

    Args:
        name: The name of the setting or option, as the refusal gives it.
        value: The value, a list of them where ``several``.
        type: The type of one value: ``str``, ``int``, ``float``, ``bool``, ``Path`` or an enum.
        choices: The accepted values.
        valid: ``(test, message)``: a value for which ``test`` fails is refused with ``message``.
        several: The value is a list or tuple of values, each checked.
        shown: How the refusal writes the value (default: the value itself).

    Raises:
        InputError: The value is refused.
    """
    expected: dict[Any, Any] = {int: int, float: (int, float), bool: bool, str: str}
    if several and not isinstance(value, list | tuple):
        raise InputError(f"{name}={value if shown is None else shown}: not a list")
    for item in value if several else [value]:
        text = item if shown is None else shown
        if type in expected and (
            not isinstance(item, expected[type]) or isinstance(item, bool) is not (type is bool)
        ):
            raise InputError(f"{name}={text}: not {KINDS[type]}")
        if choices is not None and item not in choices:
            raise InputError(f"{name}={text}: not one of {', '.join(str(c) for c in choices)}")
        if valid is not None and not valid[0](item):
            raise InputError(f"{name}={text}: {valid[1]}")


def parse_value(
    name: str,
    text: str,
    *,
    type: Any,
    choices: Sequence[Any] | None = None,
    valid: tuple[Callable[[Any], bool], str] | None = None,
) -> Any:
    """A value from the text of its flag.

    Args:
        name: The name of the setting or option, as a refusal gives it.
        text: Its text.
        type: The type of the value (:func:`check_value`).
        choices: The accepted values.
        valid: ``(test, message)``: a value for which ``test`` fails is refused with ``message``.

    Returns:
        The value, a lower-case choice, an integer or a number.

    Raises:
        InputError: The text is not accepted.
    """
    if choices is not None:
        if text.lower() not in [str(c) for c in choices]:
            check_value(name, text, type=type, choices=choices, valid=valid)
        value = type(text.lower())
    elif type is float:
        try:
            value = float(text)
        except ValueError:
            raise InputError(f"{name}={text}: not a number") from None
    elif type is int:
        try:
            value = int(text)
        except ValueError:
            raise InputError(f"{name}={text}: not an integer") from None
    else:
        value = type(text)
    check_value(name, value, type=type, choices=choices, valid=valid, shown=text)
    return value


class FragmentSpec(NamedTuple):
    """A fragment setting, ``ATOMS:CHARGE:MULTIPLICITY``, split into its parts.

    Attributes:
        atoms: ``(reference, shell)`` per item of ``ATOMS``: an atom label (``FE1``) or label and
            residue number (``FE_54``), and the number of bonds around it that join the fragment.
        charge: Net charge of the fragment with its hydrogen caps.
        multiplicity: ``2S + 1`` of the fragment.
    """

    atoms: tuple[tuple[str, int], ...]
    charge: int
    multiplicity: int


def parse_fragment(spec: str) -> FragmentSpec:
    """The parts of a fragment setting.

    Args:
        spec: ``ATOMS:CHARGE:MULTIPLICITY``, ``ATOMS`` a comma-separated list of atoms, each
            ``LABEL`` or ``LABEL_RESNUMBER`` (as SHELX names an atom of a residue), optionally
            followed by ``~N`` to add every atom within ``N`` bonds of it, and the multiplicity
            at least 1.

    Returns:
        The parts.

    Raises:
        InputError: The text does not have that form.
    """
    if not _FRAGMENT.fullmatch(spec):
        raise InputError(f"fragment={spec}: {_FRAGMENT_FORMAT}")
    atoms, charge, multiplicity = spec.split(":")
    shells = [item.partition("~") for item in atoms.split(",")]
    return FragmentSpec(
        tuple((reference, int(shell or 0)) for reference, _, shell in shells),
        int(charge),
        int(multiplicity),
    )


#: The ``CELL`` wavelength, Å, below which the radiation is electrons
ELECTRON_WAVELENGTH = 0.1


def radiation_at(radiation: str, wavelength: float | None) -> str:
    """The radiation of a setting at a wavelength: ``"auto"`` is electrons or X-rays.

    Electrons below ``ELECTRON_WAVELENGTH``, X-rays above it.

    Args:
        radiation: ``"auto"``, ``"xray"`` or ``"electron"``.
        wavelength: The ``CELL`` wavelength, Å.

    Returns:
        ``"xray"`` or ``"electron"``; ``radiation`` itself unless it is ``"auto"``.
    """
    if radiation != "auto":
        return radiation
    return "electron" if (wavelength or 1.0) < ELECTRON_WAVELENGTH else "xray"


def _model_location(value: str) -> str | None:
    """The model setting to store: a model name as it is, a checkpoint as its resolved path."""
    if value.lower().partition(":")[0] in MODELS:
        return value
    return str(Path(value).resolve()) if Path(value).is_file() else None


def _shelxl_location(value: str) -> str | None:
    """The SHELXL executable ``value`` names, found on the path if it is not a path."""
    path = shutil.which(value)
    return str(Path(path).resolve()) if path and Path(path).is_file() else None


@dataclass(frozen=True)
class Key:
    """One setting.

    Attributes:
        help: Help text of its flag.
        default: The value when no source gives one.
        type: The type of one value: ``str``, ``int``, ``float`` or ``bool`` (a switch).
        kind: ``"machine"`` for a setting the environment and the settings file may give,
            ``"structure"`` for one the structure's ``NAME.formfactory.yaml`` may give, ``None``
            for one given alone.
        choices: The accepted values.
        valid: ``(test, message)``: a value for which ``test`` fails is refused with ``message``.
        several: The setting is a list of values, its flag given once per value.
        metavar: Name of the flag's value in the usage line.
        locate: For a machine key, the value ``formfactory configure`` stores for what the user
            gave, or ``None`` if there is no such file.
    """

    help: str
    default: Any
    type: Any = str
    kind: Literal["machine", "structure"] | None = None
    choices: tuple[Any, ...] | None = None
    valid: tuple[Callable[[Any], bool], str] | None = None
    several: bool = False
    metavar: str | None = None
    locate: Callable[[str], str | None] | None = None

    def check(self, name: str, value: Any) -> None:
        """Refuse a value of the setting as :func:`check_value` does.

        A value that is refused raises the ``InputError`` of ``check_value``.

        Args:
            name: The name of the setting.
            value: The value, a list of them for a setting of several values.
        """
        check_value(
            name,
            value,
            type=self.type,
            choices=self.choices,
            valid=self.valid,
            several=self.several,
        )

    def parse(self, name: str, text: str) -> Any:
        """A value of the setting from its text, as :func:`parse_value` reads it.

        A text that is not accepted raises the ``InputError`` of ``parse_value``.

        Args:
            name: The name of the setting.
            text: The text.

        Returns:
            The value.
        """
        return parse_value(name, text, type=self.type, choices=self.choices, valid=self.valid)


#: Every setting.
KEYS: dict[str, Key] = {
    "model": Key(
        "density model: a name (pet-rho-omol-l, or pet-rho-omol-l:1.0.0 for a fixed version) or "
        "a checkpoint file (.ckpt, or an exported .pt)",
        DEFAULT_MODEL,
        kind="machine",
        locate=_model_location,
    ),
    "device": Key(
        "where the density is computed: cpu, cuda (the GPU), cuda:N for a given GPU, mps, or "
        "auto: cuda if a GPU is available, else cpu",
        "auto",
        kind="machine",
        valid=(
            lambda device: re.fullmatch(r"auto|cpu|mps|cuda(:\d+)?", device) is not None,
            "not auto, cpu, cuda, cuda:N or mps",
        ),
    ),
    "shelxl": Key("the real SHELXL executable", None, kind="machine", locate=_shelxl_location),
    "radiation": Key(
        "form factors for X-rays or electrons (Mott-Bethe potential form factors); auto: "
        "electrons for a CELL wavelength below 0.1 Å",
        "auto",
        kind="structure",
        choices=("auto", "xray", "electron"),
    ),
    "partition": Key(
        "atomic partition of the density: Hirshfeld stockholder split, or RI (every auxiliary "
        "function assigned to its own atom)",
        "hirshfeld",
        kind="structure",
        choices=("hirshfeld", "ri"),
    ),
    "unit": Key(
        "predict the periodic cell, or each molecule in isolation with the charge and "
        "multiplicity settings (open-shell metal crystals, where no single cell multiplicity "
        "applies)",
        "cell",
        kind="structure",
        choices=("cell", "molecule"),
    ),
    "charge": Key(
        "unit molecule: net charge of each molecule; ignored with unit cell, which predicts a "
        "neutral cell (a fragment carries its own charge)",
        0,
        int,
        "structure",
    ),
    "multiplicity": Key(
        "unit molecule: 2S + 1 of each molecule", 1, int, "structure", valid=AT_LEAST_ONE
    ),
    "fragment": Key(
        "unit cell: predict these atoms on their own as a molecule with this net charge and "
        "2S + 1, bonded H joining them and hydrogen caps on the bonds cut; the atoms are labels "
        "(FE1) or label and residue number (FE_54), each optionally with ~N to add the atoms "
        "within N bonds (FE_54~1); one or several fragments, none by default",
        (),
        kind="structure",
        metavar="ATOMS:CHARGE:MULTIPLICITY",
        several=True,
        valid=(lambda spec: _FRAGMENT.fullmatch(spec) is not None, _FRAGMENT_FORMAT),
    ),
    "damping": Key(
        "move the atoms only this fraction of the way between form-factor updates, to damp a "
        "limit cycle (default: 1, none)",
        1.0,
        float,
        "structure",
        valid=(lambda value: 0 < value <= 1, "must be in (0, 1]"),
    ),
    "deterministic": Key(
        "identical results on repeated GPU runs (deterministic arithmetic), slightly slower",
        False,
        bool,
    ),
}


def structure_keys() -> tuple[str, ...]:
    """The settings of a structure, as its ``NAME.formfactory.yaml`` names them.

    Returns:
        The structure keys of ``KEYS``.
    """
    return tuple(name for name, key in KEYS.items() if key.kind == "structure")


def _fragment_text(fragment: str | Mapping[str, Any]) -> str:
    """A fragment of the settings file as its ``ATOMS:CHARGE:MULTIPLICITY`` text."""
    if isinstance(fragment, str):
        return fragment
    if set(fragment) != {"atoms", "charge", "multiplicity"}:
        raise KeyError
    atoms = fragment["atoms"]
    return (
        f"{atoms if isinstance(atoms, str) else ','.join(atoms)}:"
        f"{fragment['charge']}:{fragment['multiplicity']}"
    )


def read_settings(structure: str | Path) -> dict[str, Any]:
    """The structure settings of a structure: those of ``NAME.formfactory.yaml`` beside its file.

    The extension may also be ``.yml``. Without the file, a settings file in the directory that
    is named after no structure file is logged as a warning, as it is probably meant for this one.

    The file holds ``key: value`` lines, the keys those of :func:`structure_keys` and every value
    read as the text of the setting's flag is (:meth:`Key.parse`). ``fragment`` is one fragment
    or a list of them, each with its ``atoms`` (a list, or one atom), ``charge`` and
    ``multiplicity``, or the ``ATOMS:CHARGE:MULTIPLICITY`` text of the flag.

    Args:
        structure: The structure file, ``NAME.ins``, ``NAME.res`` or ``NAME.cif``.

    Returns:
        ``{key: value}`` of the keys the file sets, a fragment as its
        ``ATOMS:CHARGE:MULTIPLICITY`` text; empty without the file.

    Raises:
        InputError: The file is not YAML ``key: value`` lines, names an unknown key or gives a
            value that is not accepted; or the structure has both a ``.yaml`` and a ``.yml``.
    """
    structure = Path(structure)
    files = [
        p
        for p in (
            structure.with_suffix(".formfactory.yaml"),
            structure.with_suffix(".formfactory.yml"),
        )
        if p.is_file()
    ]
    if len(files) > 1:
        raise InputError(
            f"{files[0].name} and {files[1].name} both give the settings of "
            f"{structure.name}; keep one"
        )
    if not files:
        structures = {
            p.stem
            for p in structure.parent.iterdir()
            if p.suffix.lower() in (".ins", ".res", ".cif")
        }
        stray = [
            other.name
            for other in sorted(structure.parent.glob("*.formfactory.y*ml"))
            if other.name.rsplit(".formfactory.", 1)[0] not in structures
        ]
        if stray:
            log.warning(
                f"{', '.join(stray)} not read, as no structure file has its name; the "
                f"settings file of {structure.name} would be "
                f"{structure.stem}.formfactory.yaml"
            )
        return {}
    path = files[0]
    keys = structure_keys()
    try:
        found = yaml.load(path.read_text(), Loader=yaml.BaseLoader) or {}
        if not isinstance(found, dict):
            raise InputError(_NOT_KEY_VALUE)
        if unknown := [key for key in found if key not in keys]:
            raise InputError(
                f"the settings are {', '.join(f'{k}:' for k in keys)}; "
                f"{', '.join(f'{k}:' for k in unknown)} is not one of them"
            )
        if "fragment" in found:
            given = found["fragment"]
            found["fragment"] = [
                _fragment_text(f) for f in (given if isinstance(given, list) else [given])
            ]
        found = {
            key: [KEYS[key].parse(key, item) for item in value]
            if KEYS[key].several
            else KEYS[key].parse(key, value)
            for key, value in found.items()
        }
    except yaml.MarkedYAMLError as err:
        assert err.problem_mark is not None
        raise InputError(
            f"{path.name}: not YAML, line {err.problem_mark.line + 1}: {err.problem}"
        ) from None
    except (yaml.YAMLError, AttributeError, TypeError, KeyError):
        raise InputError(f"{path.name}: {_NOT_KEY_VALUE}") from None
    except InputError as err:
        raise InputError(f"{path.name}: {err}") from None
    return found


def _pick(
    name: str,
    given: Any,
    found: Mapping[str, Any],
    config: Mapping[str, Any],
) -> tuple[Any, str]:
    """The value of a setting and its origin: the first source of its kind that gives one.

    Every key takes the value given, a switch only when it is not its default; then a structure
    key the structure's file (``found``), a machine key the environment (an empty variable is
    not set) and the settings file (``config``); then the default.
    """
    key = KEYS[name]
    sources = [(None if key.type is bool and given == key.default else given, "flag")]
    if key.kind == "structure":
        sources.append((found.get(name), "yaml"))
    if key.kind == "machine":
        sources += [
            (os.environ.get(f"FORMFACTORY_{name.upper()}") or None, "environment"),
            (config.get(name), "config"),
        ]
    return next(((v, s) for v, s in sources if v is not None), (key.default, "default"))


def _machine_config() -> dict[str, Any]:
    """The settings file, refused if it sets a key that no reader of the file takes."""
    config = read_config()
    known = [name for name, key in KEYS.items() if key.kind == "machine"]
    if unknown := [key for key in config if key not in known and key not in REMOTE_KEYS]:
        raise InputError(
            f"the settings file {config_path()} sets {', '.join(unknown)}, which is "
            f"not a setting ({', '.join(known)}); correct it, or delete it and run "
            "formfactory configure again"
        )
    return config


def machine_settings(given: Mapping[str, Any]) -> dict[str, tuple[Any, str]]:
    """Every machine key and where it came from.

    A settings file that cannot be read, or that sets a key that is not a setting, is an
    ``InputError``.

    Args:
        given: Values given to the command, ``None`` where not given.

    Returns:
        ``{key: (value, source)}``; the source is ``"flag"``, ``"environment"``, ``"config"``
        (the settings file) or ``"default"``.
    """
    config = _machine_config()
    return {
        name: _pick(name, given.get(name), {}, config)
        for name, key in KEYS.items()
        if key.kind == "machine"
    }


@dataclass(frozen=True)
class Settings:
    """Run settings and the source of each value.

    Use :meth:`resolve` to combine explicit values with settings from files and
    environment variables. Invalid values raise ``InputError``. Fragments are
    stored as a tuple.

    Attributes:
        model: The density model, a name or a checkpoint file.
        device: Where the density is computed.
        radiation: ``"auto"``, ``"xray"`` or ``"electron"``.
        partition: ``"hirshfeld"`` or ``"ri"``.
        unit: ``"cell"`` or ``"molecule"``.
        charge: Net charge of each molecule with ``unit="molecule"``.
        multiplicity: ``2S + 1`` of each molecule with ``unit="molecule"``.
        fragment: ``ATOMS:CHARGE:MULTIPLICITY`` of each fragment, e.g. ``FE_54~1:-1:6``.
        damping: Fraction of the coordinate shift applied between form-factor updates.
        deterministic: Identical results on repeated GPU runs.
        origins: ``{name: origin}``: ``"flag"`` (the command line, its ``--config`` file or the
            Python call), ``"yaml"`` (the structure's ``NAME.formfactory.yaml``),
            ``"environment"``, ``"config"`` (the settings file) or ``"default"``.
    """

    model: str
    device: str
    radiation: str
    partition: str
    unit: str
    charge: int
    multiplicity: int
    fragment: tuple[str, ...]
    damping: float
    deterministic: bool
    origins: Mapping[str, str]

    def __post_init__(self) -> None:
        """Check every value and keep a list of fragments as a tuple."""
        for name in self._names():
            KEYS[name].check(name, getattr(self, name))
        if isinstance(self.fragment, list):
            object.__setattr__(self, "fragment", tuple(self.fragment))

    @classmethod
    def _names(cls) -> tuple[str, ...]:
        """The settings, in the order a run records them."""
        return tuple(f.name for f in fields(cls) if f.name != "origins")

    @classmethod
    def resolve(
        cls,
        structure: str | Path | None = None,
        *,
        wavelength: float | None = None,
        keys: Collection[str] | None = None,
        **given: Any,
    ) -> Settings:
        """Resolve settings with explicit keyword arguments taking precedence.

        Structure settings come from ``NAME.formfactory.yaml`` beside the structure. For machine
        settings, environment variables override the configuration file. Unspecified
        values use the defaults. Set ``deterministic`` directly as a keyword.

        Args:
            structure: Path to the structure file. Omit it to skip ``NAME.formfactory.yaml``.
            wavelength: ``CELL`` wavelength in Å for ``radiation="auto"``. Without it,
                radiation stays automatic until the structure is available.
            keys: Structure settings to read from YAML. The default includes all keys.
            **given: Overrides by name. ``None`` and the default value of
                ``deterministic`` count as unspecified.

        Returns:
            Validated settings with the source of each value in ``origins``.

        Raises:
            InputError: An unknown key, invalid value or unreadable settings file.
        """
        names = cls._names()
        for name, value in given.items():
            if name not in names:
                raise InputError(f"no setting {name}; the settings are {', '.join(names)}")
            if value is not None:
                KEYS[name].check(name, value)
        found = (
            {}
            if structure is None
            else {
                name: value
                for name, value in read_settings(structure).items()
                if keys is None or name in keys
            }
        )
        config = _machine_config()
        resolved = {name: _pick(name, given.get(name), found, config) for name in names}
        settings = cls(
            **{name: resolved[name][0] for name in names},
            origins=MappingProxyType({name: resolved[name][1] for name in names}),
        )
        return settings if wavelength is None else settings.at(wavelength)

    def at(self, wavelength: float | None) -> Settings:
        """The settings for a structure with this ``CELL`` wavelength.

        ``radiation="auto"`` is decided (:func:`radiation_at`): electrons below
        ``ELECTRON_WAVELENGTH``, else X-rays. Every route takes this step where it enters, with
        the structure it reads; the functions it calls read ``radiation`` as ``"xray"`` or
        ``"electron"``.

        Args:
            wavelength: The ``CELL`` wavelength, Å; ``None`` is X-rays.

        Returns:
            The settings, with the origins they had.
        """
        return replace(self, radiation=radiation_at(self.radiation, wavelength))

    def record(self) -> dict[str, Any]:
        """Return the settings in the format used in ``result.json``.

        Returns:
            A dictionary of values with their origins under ``sources``.
        """
        values = {name: getattr(self, name) for name in self._names()}
        return {**values, "sources": {name: self.origins[name] for name in values}}

    def prediction(self) -> dict[str, Any]:
        """The settings that define the density prediction and its partition.

        Returns:
            ``{key: value}`` for ``partition``, ``unit``, ``charge`` and ``multiplicity``, and
            ``fragment`` (a list) when fragments are set.
        """
        out = {key: getattr(self, key) for key in ("partition", "unit", "charge", "multiplicity")}
        if self.fragment:
            out["fragment"] = list(self.fragment)
        return out


def given_settings(settings: Settings | None) -> Settings:
    """The settings a public function was given: ``None`` is ``Settings.resolve()``.

    Args:
        settings: The ``settings`` argument.

    Returns:
        The settings.

    Raises:
        InputError: ``settings`` is neither ``None`` nor a ``Settings``.
    """
    if settings is None:
        return Settings.resolve()
    if not isinstance(settings, Settings):
        raise InputError(
            wrong_argument("settings", "the Settings that Settings.resolve returns", settings)
        )
    return settings
