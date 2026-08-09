"""Which cogs roam which street, from the game's own suit planner.

    python -m tools.street_cog_spawns --refresh     # re-derive from open-toontown
    python -m tools.street_cog_spawns               # report what is on disk

OFFLINE ONLY, and the network is only touched by ``--refresh``.  The result is
committed as ``data/street_cog_spawns.json``; ``task_resolver`` reads that file
to pick a street for a cog task and ``nametag_classifier`` reads the level band
to narrow its vocabulary.

**The table is the game's, not the wiki's.**  open-toontown's
``SuitPlannerBase.SuitHoodInfo`` is one row per street: the zone, the spawn
rates, the per-department RATIO the roaming cogs are drawn from, and the LEVELS
they are drawn at.  Three of those rows were already on disk, hand-collected
from the Toontown Rewritten wiki in July, and the derived table reproduces all
three exactly --

    Silly Street     25 / 25 / 25 / 25   levels 1-3
    Loopy Lane       Lawbot 70, rest 10  levels 1-3
    Punchline Place  Sellbot 40, Cashbot 40, Lawbot 10, Bossbot 10, levels 1-3

-- which is what makes this a derivation rather than a second opinion.  The
other fourteen streets, which the cross-hood walk now reaches
(docs/CROSS_TOONTOWN.md §5), had no data at all, so ``_best_street_for_dept``
picked one for no reason.

**The department order is ``c, l, m, s``** and it is not alphabetical by
display name: ``SuitDNA.suitDepts`` is Bossbot (corporate), Lawbot (legal),
Cashbot (money), Sellbot (sales).  Getting it wrong would swap Bossbot and
Sellbot silently, which is why the three overlapping rows are asserted rather
than eyeballed (``tests/test_street_cog_spawns.py``).

What is NOT in the table and is not invented here: a cog INVASION raises a
whole street to levels 1-8, and a Sellbot field office can push a stray
Sellbot above the band.  Both are transient events and neither belongs in
``level_range``.
"""

from __future__ import annotations

import argparse
import ast
import datetime as _dt
import io
import json
import os
import sys
import tokenize
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ttbot.paths import DATA, GRAPHS_JSON, SPAWNS_JSON  # noqa: E402

REPO = "https://github.com/open-toontown/open-toontown"
RAW = "https://raw.githubusercontent.com/open-toontown/open-toontown/master/"
PLANNER = "toontown/suit/SuitPlannerBase.py"

# ``SuitDNA.suitDepts`` in order, as ``SuitHoodInfo``'s ratio tuple is indexed.
DEPARTMENTS = ("Bossbot", "Lawbot", "Cashbot", "Sellbot")

# Which element of a ``SuitHoodInfo`` row is what.  Named because the row is
# eleven positional fields and only three of them are wanted.
ROW_ZONE = 0
ROW_DEPT_RATIO = 8
ROW_LEVELS = 9

# The three rows the hand-collected file already held, as it held them.  Kept
# as an assertion rather than as data: if the derivation ever stops
# reproducing them, the department order or the row layout has changed and the
# other fourteen streets are wrong in a way nothing else would notice.
KNOWN_ROWS = {
    2100: ({"Bossbot": 25, "Lawbot": 25, "Cashbot": 25, "Sellbot": 25}, [1, 3]),
    2200: ({"Bossbot": 10, "Lawbot": 70, "Cashbot": 10, "Sellbot": 10}, [1, 3]),
    2300: ({"Bossbot": 10, "Lawbot": 10, "Cashbot": 40, "Sellbot": 40}, [1, 3]),
}


def _list_source(source: str, name: str) -> str:
    """The text of the ``name = [ ... ]`` literal, sliced by TOKENS.

    ``building_names._dict_source``'s sibling, one bracket over, and it exists
    for the same reason: ``SuitPlannerBase.py`` is still Python 2 in places, so
    the file as a whole will not ``ast.parse`` -- but this one list is valid
    Python 3 on its own.
    """
    depth, start, seen = 0, None, False
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if not seen:
            seen = token.type == tokenize.NAME and token.string == name
            continue
        if token.type != tokenize.OP:
            continue
        if token.string == "[":
            if depth == 0:
                start = token.start
            depth += 1
        elif token.string == "]":
            depth -= 1
            if depth == 0:
                lines = source.splitlines(keepends=True)
                first, last = start[0] - 1, token.end[0] - 1
                if first == last:
                    return lines[first][start[1]:token.end[1]]
                return ("".join([lines[first][start[1]:]]
                                + lines[first + 1:last]
                                + [lines[last][:token.end[1]]]))
    raise KeyError(f"{name} has no list literal in this source")


def parse_hood_info(source: str) -> dict[int, tuple[dict[str, int], list[int]]]:
    """``{zone: ({department: percent}, [min level, max level])}``."""
    rows = ast.literal_eval(_list_source(source, "SuitHoodInfo"))
    out: dict[int, tuple[dict[str, int], list[int]]] = {}
    for row in rows:
        zone = int(row[ROW_ZONE])
        ratio = [int(v) for v in row[ROW_DEPT_RATIO]]
        levels = sorted(int(v) for v in row[ROW_LEVELS])
        out[zone] = (dict(zip(DEPARTMENTS, ratio)), [levels[0], levels[-1]])
    return out


def _fetch(url: str) -> str:
    import urllib.request
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8", "replace")


def _zone_table():
    """``{zone: (key, display name, kind)}`` -- the extractor's own ZONES.

    Read from ``data/world/`` rather than by importing ``tools.extract_world``,
    which pulls in panda3d and shapely: the payloads already carry the zone
    number, the key and the human name.
    """
    out = {}
    for path in sorted(Path(DATA, "world").glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if data.get("kind") == "interior" or not data.get("zone"):
            continue
        out[int(data["zone"])] = (data["key"], data.get("name") or data["key"],
                                  data.get("kind", ""))
    return out


def _connects_to(key: str) -> str | None:
    """The hood a street's FAR tunnel leads to, for the report line."""
    from ttbot import world_index

    place = world_index.zone(key)
    if place is None:
        return None
    home = world_index.parent_playgrounds().get(key)
    for tunnel in place.tunnels:
        if tunnel.dest_key and tunnel.dest_key != home:
            # The far side's HOOD where it has one, else the zone itself: Oak
            # Street, Polar Place and Pajama Place lead to a Cog HQ courtyard,
            # which belongs to no playground.
            far = world_index.playground_of(tunnel.dest_key) or tunnel.dest_key
            return world_index.display_name(far) or far
    return None


def refresh(out_path: Path | str = SPAWNS_JSON, source_file: str | None = None,
            verbose: bool = True) -> dict:
    """Re-derive the table.  ``source_file`` reads a local copy instead."""
    if source_file:
        source = Path(source_file).read_text(encoding="utf-8", errors="replace")
        origin = f"local copy at {source_file}"
    else:
        source = _fetch(RAW + PLANNER)
        origin = RAW + PLANNER

    info = parse_hood_info(source)
    for zone, (split, levels) in KNOWN_ROWS.items():
        got = info.get(zone)
        if got != (split, levels):
            raise ValueError(
                f"zone {zone}: the derived row {got} does not reproduce the "
                f"hand-collected {(split, levels)} -- the department order or "
                f"the SuitHoodInfo layout has changed, and every other street "
                f"is wrong in the same way")

    zones = _zone_table()
    try:
        graphed = set(json.loads(Path(GRAPHS_JSON).read_text()))
    except (OSError, ValueError):
        graphed = set()

    streets = {}
    for zone in sorted(info):
        if zone not in zones:
            # A zone nothing has extracted -- the four Cog HQ ratios are here
            # too, and they belong to a courtyard rather than to a street.
            continue
        key, name, kind = zones[zone]
        if kind != "street":
            continue
        split, levels = info[zone]
        streets[name] = {
            "graph": key if key in graphed else None,
            "zone": zone,
            "connects_to": _connects_to(key),
            "suit_split": split,
            "level_range": levels,
        }

    payload = {
        "source": (f"open-toontown {PLANNER} SuitHoodInfo -- the game's own "
                   f"suit planner table, one row per street"),
        "source_urls": [REPO, RAW + PLANNER],
        "origin": origin,
        "date": _dt.date.today().isoformat(),
        "tool": "tools/street_cog_spawns.py",
        "notes": [
            "suit_split values are percentages of roaming cogs by department "
            "and sum to 100 per street; they are SuitHoodInfo's own dept "
            "ratio, indexed by SuitDNA.suitDepts = c/l/m/s = Bossbot, Lawbot, "
            "Cashbot, Sellbot.",
            "level_range is the min and max of the row's own level tuple.",
            "A cog INVASION raises a whole street to levels 1-8 and a Sellbot "
            "field office can push a stray Sellbot above the band. Neither is "
            "in the table and neither is invented here.",
            "The three Toontown Central rows reproduce the hand-collected wiki "
            "values of 2026-07-24 exactly, which is what makes the other "
            "fourteen trustworthy (KNOWN_ROWS asserts it every refresh).",
            "'graph' is null for a street graphs.json does not cover. It is "
            "decorative: task_resolver decides graphed-ness from graphs.json "
            "itself, and a street with an extracted world is routable either "
            "way (docs/CROSS_TOONTOWN.md §3).",
        ],
        "streets": streets,
    }
    Path(out_path).write_text(
        json.dumps(payload, indent=4, ensure_ascii=False) + "\n",
        encoding="utf-8")
    if verbose:
        print(f"{out_path}: {len(streets)} streets")
        for name, row in sorted(streets.items(), key=lambda kv: kv[1]["zone"]):
            top = max(row["suit_split"], key=row["suit_split"].get)
            print(f"  {row['zone']:>5}  {name:<20} "
                  f"{top} {row['suit_split'][top]}%  "
                  f"levels {row['level_range'][0]}-{row['level_range'][1]}"
                  f"  -> {row['connects_to']}")
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true",
                    help="re-derive from open-toontown (network, unless --from)")
    ap.add_argument("--from", dest="source_file",
                    help="a local copy of SuitPlannerBase.py")
    ap.add_argument("--out", default=str(SPAWNS_JSON))
    args = ap.parse_args(argv)

    if args.refresh:
        refresh(args.out, args.source_file)
        return
    data = json.loads(Path(args.out).read_text(encoding="utf-8"))
    print(f"{args.out}: {len(data.get('streets', {}))} streets, "
          f"{data.get('date', '?')} from {data.get('origin', '?')}")


if __name__ == "__main__":
    main()
