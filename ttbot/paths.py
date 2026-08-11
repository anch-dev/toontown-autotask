"""Every filesystem anchor in the bot, in one place.

Modules used to each work out where the repo was with their own
``Path(__file__).resolve().parent``, which silently meant "wherever this
module happens to live" -- so moving a file changed which templates it
loaded, with no import error to say so.  They import from here instead.

Stdlib only, on purpose: ``task_reader`` and friends must stay torch-free,
and this is imported from all of them.
"""

from __future__ import annotations

from pathlib import Path

# ttbot/paths.py -> ttbot/ -> repo root
REPO_ROOT = Path(__file__).resolve().parent.parent

ASSETS = REPO_ROOT / "assets"
DATA = REPO_ROOT / "data"

# Calibration imagery and rendered-font templates.
REFERENCE_UI = ASSETS / "reference_ui"
FONTS = ASSETS / "fonts"
TASK_HEADER_TEMPLATES = ASSETS / "task_header_templates"
NAMETAG_TEMPLATES = ASSETS / "nametag_templates"
MODELS = ASSETS / "models"

# Hand-maintained world data.
GRAPHS_JSON = DATA / "graphs.json"
SPAWNS_JSON = DATA / "street_cog_spawns.json"
FILTERS_JSON = DATA / "filters.json"
AFFINE_TRANSFORMS_JSON = DATA / "affine_transforms.json"

# Extracted from the game's own DNA, offline, once per patch
# (``tools/extract_world.py``): one ``<graph key>.json`` per zone and interior.
# ``navigation.world_region`` spells this itself because it predates the anchor;
# any reader that must stay free of cv2/numpy -- ``task_missions`` reading an
# interior's ``door_origins`` -- imports it from here.
WORLD_DIR = DATA / "world"

# Local-only, gitignored, regenerated per run.
RECORDINGS = REPO_ROOT / "recordings"
