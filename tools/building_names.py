"""The game's own building names, keyed by interior zone.

    python -m tools.building_names --refresh     # re-derive from open-toontown
    python -m tools.building_names               # report what is on disk

OFFLINE ONLY, and the network is only touched by ``--refresh``.  The result is
committed as ``data/building_names.json``; ``tools/extract_world.py`` reads that
file and stamps the names onto ``data/world/<zone>.json``, so nothing on the
driving path ever reaches for a name at runtime.

**The sign is artwork; the task uses the building's NAME.**  ``extract_world``
used to reconstruct a door's name from the DNA ``<sign>``, and no amount of work
on that is right: the sign says "PAPER AIRPLANES CHEAP!" for the building *Paper
Airplanes*, "HOUSE OF PIES BAD SORRY, WE'RE OPEN!" for *House of Bad Pies*, and
nothing at all for the seven cinemas -- whose names are painted into the
texture, so a sign-derived name for the Toontown Playhouse does not exist.
Splitting title from slogan by geometry was measured and does not work either:
the sign draws ``CAST-IRON`` at height 1.0 above ``KITES`` at 1.5, so "the title
is the biggest line" deletes half of *Cast-Iron Kites*.

The name the task card prints is ``TTLocalizer.zone2TitleDict[interiorZone]`` --
the game's own text, versioned, one entry per building in every hood.

**The join is arithmetic, not a correlation.**  open-toontown computes a
building's interior zone as ``branch - branch % 100 + 500 + blockNumber``
(``DistributedBuildingAI.getExteriorAndInteriorZoneId``), and the block number
is the integer in the DNA element's own id -- ``tb1:toon_landmark_TT_A3`` is
block 1, ``sz18:toon_landmark_TT_library`` is block 18.  So Silly Street (branch
2100) block 1 is interior 2601, which ``zone2TitleDict`` calls "All Smiles Tooth
Repair", and its sign reads ALL SMILES / TOOTH REPAIR.  Nothing is matched by
position, by string similarity or by hand.

Two facts that came out of building it, so nobody re-derives them:

* **An unnamed building has nobody in it.**  15 of the 101 Toontown Central
  landmarks have an empty ``zone2TitleDict`` entry (the hand graph calls them
  "Nameless"/"nameless3"), and not one of those 15 interior zones appears in
  ``NPCToons.NPCToonDict``.  No NPC, so no VISIT, DELIVER or COMPLETE card can
  ever name one -- which is why the handoff's "fall back to the wiki for the
  buildings the code cannot name" turned out to have nothing to do.  ``npcs``
  is written into the table so that claim stays checkable rather than
  remembered.
* **A street's Toon HQ is empty in the table too**, and it is the one real
  fallback: those three buildings carry ``type="hq"`` in the DNA and the game
  fills their name in from the building TYPE (``QuestsHQBuildingNameFillin``).
  Hence :data:`TYPE_TITLES`, which is consulted only when the zone table is
  silent.

``overrides`` is the hand-edited slot the wiki would fill if a hood ever does
need it.  It is empty today and it wins over both of the above; anything put
there should say where it came from in ``source.override_note``.
"""

from __future__ import annotations

import argparse
import ast
import datetime as _dt
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ttbot.paths import DATA  # noqa: E402

NAMES_JSON = DATA / "building_names.json"

REPO = "https://github.com/open-toontown/open-toontown"
RAW = "https://raw.githubusercontent.com/open-toontown/open-toontown/master/"
LOCALIZER = "toontown/toonbase/TTLocalizerEnglish.py"
NPCTOONS = "toontown/toon/NPCToons.py"

# ``interiorZoneId = zoneId - zoneId % 100 + 500 + blockNumber``
# (open-toontown, DistributedBuildingAI.py:194 and DistributedBuildingMgrAI.py).
INTERIOR_ZONE_OFFSET = 500

# The name for a building whose zone the table leaves blank, by DNA type.  Only
# ``hq`` fires on the shipped Toontown Central data -- the playground's gag,
# clothing and pet shops all have proper zone entries -- but the others are the
# same game text and cost nothing to carry.
TYPE_TITLES = {
    "hq": "Toon HQ",              # TTLocalizer.lToonHQ / QuestsHQBuildingNameFillin
    "gagshop": "Gag Shop",        # TTLocalizer.zone2TitleDict[2519]
    "clotheshop": "Clothing Shop",  # zone2TitleDict[2521]
    "petshop": "Pet Shop",        # zone2TitleDict[2522]
}


def interior_zone(branch_zone: int, block: int) -> int | None:
    """The interior zone id of ``block`` in the zone ``branch_zone`` belongs to.

    ``branch_zone`` is the DNA file's own zone (2000 for the playground, 2100
    for Silly Street); the ``% 100`` is what turns a visgroup zone like 2132
    into its branch.  A block of -1 means the DNA element carried no ``tbN:``
    or ``szN:`` id, so there is nothing to key on.
    """
    if block is None or block < 0:
        return None
    return branch_zone - branch_zone % 100 + INTERIOR_ZONE_OFFSET + int(block)


# ---------------------------------------------------------------------------
# reading the table
# ---------------------------------------------------------------------------


class BuildingNames:
    """``data/building_names.json``, as the two questions the extractor asks."""

    def __init__(self, payload: dict):
        self.source = payload.get("source", {})
        self.titles = {int(k): v for k, v in payload.get("titles", {}).items()}
        self.overrides = {int(k): v for k, v in payload.get("overrides", {}).items()}
        self.npcs = {int(k): tuple(v) for k, v in payload.get("npcs", {}).items()}
        self.type_titles = dict(payload.get("type_titles", TYPE_TITLES))

    def title(self, zone: int | None, building_type: str = "") -> str | None:
        """The building's name, or None when the game does not give it one.

        None is a real answer and not a failure: the 15 nameless Toontown
        Central buildings have no NPC either, so no task card can name them.
        Do NOT fall back to the sign here -- that is the whole point.
        """
        if zone is not None:
            if zone in self.overrides:
                return self.overrides[zone] or None
            title = self.titles.get(zone)
            if title:
                return title
        return self.type_titles.get(building_type) or None

    def npc_names(self, zone: int | None) -> tuple[str, ...]:
        """Who lives in that interior.  Empty means nothing can be visited there."""
        return self.npcs.get(zone, ()) if zone is not None else ()

    def __repr__(self):
        return (f"<BuildingNames {len(self.titles)} titles, "
                f"{len(self.npcs)} peopled interiors, "
                f"{len(self.overrides)} overrides>")


_CACHE: dict[str, BuildingNames] = {}


def load(path: Path | str = NAMES_JSON) -> BuildingNames:
    """Cached read.  An absent table yields an EMPTY one, never an exception:
    a missing name leaves a door unnamed, which the extraction already reports,
    where a raised error would take the whole zone with it."""
    key = str(path)
    if key not in _CACHE:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
        _CACHE[key] = BuildingNames(payload)
    return _CACHE[key]


# ---------------------------------------------------------------------------
# building it
# ---------------------------------------------------------------------------


def _symbol_table(tree: ast.Module) -> dict[str, str]:
    """Top-level ``NAME = 'literal'`` bindings.

    ``zone2TitleDict`` and ``NPCToonNames`` both refer to module constants
    (``lToonHQ``, ``Flippy``, ``lHQOfficerM``) rather than spelling every string
    out, so the dict literals cannot be read with ``ast.literal_eval`` alone.
    """
    out: dict[str, str] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, str):
            out[target.id] = node.value.value
    return out


def _dict_literal(tree: ast.Module, name: str, symbols: dict[str, str]):
    """Evaluate one top-level dict assignment, resolving bare names."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id == name \
                and isinstance(node.value, ast.Dict):
            return {_value(k, symbols): _value(v, symbols)
                    for k, v in zip(node.value.keys, node.value.values)}
    raise KeyError(f"{name} is not a top-level dict assignment")


def _value(node, symbols: dict[str, str]):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        # An unresolved name is kept as its own identifier rather than dropped:
        # it shows up in the output as an obviously-wrong title instead of
        # silently becoming an unnamed building.
        return symbols.get(node.id, node.id)
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(_value(e, symbols) for e in node.elts)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_value(node.operand, symbols)
    raise ValueError(f"unsupported node {ast.dump(node)[:80]}")


def _dict_source(source: str, name: str) -> str:
    """The text of the ``name = { ... }`` literal, sliced by TOKENS.

    ``NPCToons.py`` is still Python 2 (``print 'error'``), so the file as a
    whole will not ``ast.parse`` -- but the one dict this needs is valid Python
    3 on its own.  Tokenising is what makes the slice exact: counting braces
    over raw text would be fooled by any string containing one, and the
    alternative of regexing 158 KB of nested literal is worse.
    """
    import io
    import tokenize
    depth, start, seen = 0, None, False
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if not seen:
            seen = token.type == tokenize.NAME and token.string == name
            continue
        if token.type != tokenize.OP:
            continue
        if token.string == "{":
            if depth == 0:
                start = token.start
            depth += 1
        elif token.string == "}":
            depth -= 1
            if depth == 0:
                lines = source.splitlines(keepends=True)
                first, last = start[0] - 1, token.end[0] - 1
                if first == last:
                    return lines[first][start[1]:token.end[1]]
                return ("".join([lines[first][start[1]:]]
                                + lines[first + 1:last]
                                + [lines[last][:token.end[1]]]))
    raise KeyError(f"{name} has no dict literal in this source")


def _npc_zones(npctoons_src: str, names: dict[int, str]) -> dict[int, list[str]]:
    """interior zone -> the NPCs standing in it.

    ``NPCToonDict`` maps ``npcId -> (zoneId, lnames[npcId], dna, ...)``.  Only
    the zone and the name are kept: this table exists to answer "can any task
    name this building at all", not to model NPCs.
    """
    node = ast.parse(_dict_source(npctoons_src, "NPCToonDict"), mode="eval").body
    out: dict[int, list[str]] = {}
    for key, value in zip(node.keys, node.values):
        if not (isinstance(key, ast.Constant) and isinstance(value, ast.Tuple)
                and value.elts):
            continue
        zone_node = value.elts[0]
        zone = (-zone_node.operand.value
                if isinstance(zone_node, ast.UnaryOp)
                else getattr(zone_node, "value", None))
        if not isinstance(zone, int) or zone < 0:
            continue
        name = names.get(key.value)
        if name and name not in out.setdefault(zone, []):
            out[zone].append(name)
    return out


def _fetch(url: str) -> str:
    import urllib.request
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8", "replace")


def refresh(out_path: Path | str = NAMES_JSON, source_dir: str | None = None,
            verbose: bool = True) -> dict:
    """Re-derive the table.  ``source_dir`` reads local copies instead of the net."""
    if source_dir:
        localizer = Path(source_dir, os.path.basename(LOCALIZER)).read_text(
            encoding="utf-8", errors="replace")
        npctoons = Path(source_dir, os.path.basename(NPCTOONS)).read_text(
            encoding="utf-8", errors="replace")
        origin = f"local copy in {source_dir}"
    else:
        localizer, npctoons = _fetch(RAW + LOCALIZER), _fetch(RAW + NPCTOONS)
        origin = RAW

    tree = ast.parse(localizer)
    symbols = _symbol_table(tree)
    titles = {int(zone): (value[0] if isinstance(value, tuple) else value)
              for zone, value in _dict_literal(tree, "zone2TitleDict", symbols).items()}
    npc_names = {int(k): v for k, v in
                 _dict_literal(tree, "NPCToonNames", symbols).items()
                 if isinstance(v, str)}
    npcs = _npc_zones(npctoons, npc_names)

    previous = {}
    try:
        previous = json.loads(Path(out_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass

    payload = {
        "source": {
            "repo": REPO,
            "origin": origin,
            "files": [LOCALIZER, NPCTOONS],
            "tables": ["zone2TitleDict", "NPCToonNames", "NPCToonDict"],
            "fetched": _dt.date.today().isoformat(),
            "tool": "tools/building_names.py",
            "join": "interior zone = branch - branch % 100 + 500 + block",
            "override_note": previous.get("source", {}).get("override_note", ""),
        },
        "type_titles": TYPE_TITLES,
        # Hand-edited, and it wins over everything: the slot for a name only the
        # wiki has.  Empty, because every Toontown Central building the code
        # cannot name has no NPC in it either.
        "overrides": previous.get("overrides", {}),
        "titles": {str(z): t for z, t in sorted(titles.items()) if t},
        "npcs": {str(z): sorted(names) for z, names in sorted(npcs.items())},
    }
    Path(out_path).write_text(
        json.dumps(payload, indent=1, sort_keys=False, ensure_ascii=False) + "\n",
        encoding="utf-8")
    _CACHE.pop(str(out_path), None)
    if verbose:
        blank = sum(1 for t in titles.values() if not t)
        print(f"{out_path}: {len(payload['titles'])} named zones "
              f"({blank} blank in the source), "
              f"{len(payload['npcs'])} peopled interiors, "
              f"{len(payload['overrides'])} override(s)")
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true",
                    help="re-derive from open-toontown (network, unless --from)")
    ap.add_argument("--from", dest="source_dir",
                    help="directory holding local copies of the two source files")
    ap.add_argument("--out", default=str(NAMES_JSON))
    ap.add_argument("--zone", type=int, action="append",
                    help="report one interior zone (repeatable)")
    args = ap.parse_args(argv)

    if args.refresh:
        refresh(args.out, args.source_dir)
    table = load(args.out)
    print(table, "from", table.source.get("origin", "?"),
          table.source.get("fetched", ""))
    for zone in args.zone or ():
        print(f"  {zone}: {table.title(zone)!r} npcs={list(table.npc_names(zone))}")


if __name__ == "__main__":
    main()
