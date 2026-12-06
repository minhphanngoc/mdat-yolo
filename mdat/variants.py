"""Model variants = which of the three MDAT modules are switched on (torch-free)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Variant:
    od: bool = False  # ODConv++
    dw: bool = False  # DWConv_O
    tr: bool = False  # C3TR

    @property
    def key(self) -> str:
        return f"od{int(self.od)}dw{int(self.dw)}tr{int(self.tr)}"

    @property
    def label(self) -> str:
        on = [n for n, f in (("ODConv++", self.od), ("DWConv_O", self.dw), ("C3TR", self.tr)) if f]
        if not on:
            return "Baseline YOLOv5"
        if len(on) == 3:
            return "MDAT-YOLO (full)"
        return "+ " + " + ".join(on)

    @property
    def letters(self) -> str:
        """The paper's Table 8 naming: A = ODConv++, B = DWConv_O, C = C3TR."""
        s = "".join(c for c, f in (("A", self.od), ("B", self.dw), ("C", self.tr)) if f)
        return "+".join(s) if s else "-"

    @property
    def n_modules(self) -> int:
        return int(self.od) + int(self.dw) + int(self.tr)


ALIASES = {
    "baseline": Variant(False, False, False),
    "full": Variant(True, True, True),
    "no_od": Variant(False, True, True),
    "no_dw": Variant(True, False, True),
    "no_tr": Variant(True, True, False),
    "dw_tr": Variant(False, True, True),    # same as no_od
    "od_dw": Variant(True, True, False),    # same as no_tr
    "od": Variant(True, False, False),
    "dw": Variant(False, True, False),
    "tr": Variant(False, False, True),
}

# The paper's additive ablation (Table 8): baseline, +B, +B+C, +C, +A, +A+B, full (A+B+C).
PAPER_ABLATION = ["baseline", "dw", "no_od", "tr", "od", "no_tr", "full"]
# Leave-one-module-out ablation from the course proposal.
LOO_ABLATION = ["baseline", "full", "no_od", "no_dw", "no_tr"]
# Minimal pair for multi-seed replication of the headline claim.
CORE = ["baseline", "full"]
DEFAULT_ABLATION = PAPER_ABLATION
VARIANT_SETS = {"paper": PAPER_ABLATION, "loo": LOO_ABLATION, "core": CORE}

_KEY_RE = re.compile(r"^od([01])dw([01])tr([01])$")


def parse_variant(text: str) -> Variant:
    """Accept an alias ('full', 'no_tr', ...) or a raw key ('od1dw0tr1')."""
    t = text.strip().lower()
    if t in ALIASES:
        return ALIASES[t]
    m = _KEY_RE.match(t)
    if m:
        return Variant(*(bool(int(g)) for g in m.groups()))
    raise ValueError(f"Unknown variant {text!r}. Use one of {sorted(ALIASES)} or a key like 'od1dw1tr0'.")


def variant_from_modules(selected: list[str] | tuple[str, ...]) -> Variant:
    """Build a Variant from the demo's checkbox labels."""
    s = {x.lower() for x in selected}
    return Variant(od="odconv++" in s, dw="dwconv_o" in s, tr="c3tr" in s)


def discover_checkpoints(runs_dir: str | Path = "runs") -> dict[str, Path]:
    """Find trained checkpoints laid out as runs/<variant key>/weights/best.pt."""
    out: dict[str, Path] = {}
    runs = Path(runs_dir)
    if not runs.exists():
        return out
    for d in sorted(runs.iterdir()):
        best = d / "weights" / "best.pt"
        if d.is_dir() and _KEY_RE.match(d.name) and best.exists():
            out[d.name] = best
    return out
