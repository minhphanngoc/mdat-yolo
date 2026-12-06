"""Constants shared by the scripts."""

# Vehicle + pedestrian classes taken from Pascal VOC.
CLASS_NAMES = ["person", "car", "bus", "motorbike", "bicycle"]
VOC_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

# Fog severity levels used for training data, ablation and the demo.
# level -> density in [0, 1]  (0 = clear, 1 = densest fog)
SEVERITY_NAMES = ["clear", "light", "medium", "heavy", "dense"]          # fog (kept for backwards compatibility)
SEVERITY_DENSITY = [0.0, 0.25, 0.5, 0.75, 1.0]

# The same five levels exist for every condition; level 0 is always the unchanged image.
CONDITIONS = ("fog", "dark", "rain")
SEVERITY_NAMES_BY_CONDITION = {
    "fog": SEVERITY_NAMES,
    "dark": ["day", "dusk", "dim", "dark", "night"],
    "rain": ["dry", "drizzle", "rain", "heavy rain", "downpour"],
}
CONDITION_LABEL = {"fog": "fog density", "dark": "darkness", "rain": "rain intensity"}


def severity_names(condition: str = "fog") -> list[str]:
    return SEVERITY_NAMES_BY_CONDITION[condition]


def pick_device(requested: str = "auto") -> str:
    """Return an Ultralytics-style device string: '0' (CUDA), 'mps' or 'cpu'."""
    if requested and requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "0"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"
