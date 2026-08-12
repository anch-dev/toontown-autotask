"""Derive navigation data from the game's own collision geometry.

    python -m tools.extract_world [--plot] [--ttr <install>] [--zone <key>]

OFFLINE ONLY, run once per game patch.  Writes ``data/world/<key>.json``:
the walkable polygon, the doors, the tunnels and the point obstacles for a
zone, all in the coordinate frame the F1 panel reports -- no registration,
no affine fit.  The bot loads that JSON; panda3d never enters the driving
path (see ``tools/ttr_dna.py`` for why that matters).

**The walkable region is the game's answer, not an approximation of it.**
Every street module carries horizontal ``CollisionPolygon``s -- the road at
z=-0.5, the sidewalks at z=0 -- and those ARE the surface the client's
floor ray lands on.  So the region is: union of placed floor polygons,
minus the buildings' vertical barrier polygons buffered by the toon's
radius, keeping only the components something can actually stand in.

Two things about that pipeline are easy to get subtly wrong.

*A vertical collision quad projects to a LINE, not an area.*  Buildings are
sealed on three sides and open at the back, because the back is never
reachable, so they do not polygonise into footprints.  Synthesising a
"building box" instead means guessing a depth, and every faÃ§ade whose guess
is too deep eats the sidewalk in FRONT of it: a depth of 20 cost 6% of all
recorded Silly Street positions.  Buffering the real segments by the toon
radius costs 0.3% and is where the game actually stops the toon.

*The toon radius is measured, not chosen.*  Sweeping it against 56k recorded
positions, containment holds flat to ~1.2 and falls off a cliff by 1.5 --
that cliff is the toon's collision sphere, and TOON_RADIUS sits just under it.

*Geometry finer than the file's own resolution is arithmetic, not the game,
and it is DANGEROUS rather than merely useless.*  ``region_to_json`` rounds to
2 dp, and rounding pulls vertices across their own edges -- **29 of the 31
outdoor payloads shipped a self-intersecting ring**, and ``cv2.fillPoly`` is
EVEN-ODD, so a bowtie punched a hole in the mask the bot steers on (Daisy
Gardens 43,681 cells against 46,025 square units of polygon).  A hairline the
other way round is just as bad: a hole thinner than the raster's cell is drawn
as a 1-cell LINE.  So the region is snapped to the grid it is written at and
holes the mask cannot hold are dropped, before anything reads it --
:func:`snap_to_grid` and :func:`drop_subcell_holes`, both 2026-08-10, both
measured there and NEITHER DRIVEN LIVE.

*A floor is not automatically somewhere to walk.*  The ponds are floors like
any other and the toon wades straight into them.  **The game NAMES its water**
and since 2026-08-09 the extractor cuts it out of the region --
:data:`WATER_FLOORS` and :func:`water_surface`, which is what stopped the toon
drowning in Donald's Dock harbour.  ``low_ground`` below is the older
HEIGHT-based reading of the same question; it is kept because it still answers
the two ponds nobody named, and because its "the surface at a point is the
topmost floor over it" rule is what the name test reuses.
z is only ever read that
way: it says nothing about hazard PROPS (the fishing dock is raised, the
party gate sits at 2.6), which are named by the DNA instead.

**INTERIORS come from a MODEL, not from a DNA scene** (``INTERIORS`` and
``extract_interior`` below).  A building's inside is one shipped ``.bam`` in
its own local frame -- which is the frame the F1 panel reads indoors, with no
placement and no rotation -- carrying the same ``CollisionPolygon`` floors and
walls the streets do, plus the three things the indoor pipeline needs as NAMED
nodes: ``door_origin`` (the way out), ``npc_origin_*`` (where the NPC stands)
and, by a measured offset from the door, where the toon lands coming in.  So
the five hand-drawn interior graphs stop being the only source for any of it.
Read ``extract_interior`` before touching this: two of its rules are the
opposite of the street pipeline's.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys

from panda3d.core import loadPrcFileData

loadPrcFileData("", "window-type none\naudio-library-name null\nnotify-level-util fatal\n")

from panda3d.core import (  # noqa: E402
    CollisionCapsule, CollisionNode, CollisionPolygon, CollisionSphere,
    Filename, Loader, NodePath, VirtualFileSystem, get_model_path,
)
from shapely import make_valid, set_precision  # noqa: E402
from shapely.geometry import LineString, Point, Polygon  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import building_names, ttr_dna  # noqa: E402
from ttbot.navigation.graph_io import (  # noqa: E402
    INTERIOR_EXIT_LABEL,
    INTERIOR_NPC_LABEL,
    INTERIOR_SPAWN_LABEL,
)
from ttbot.paths import DATA, REPO_ROOT  # noqa: E402

WORLD_DIR = DATA / "world"
DNA_CACHE = REPO_ROOT / "build" / "dna"

# Measured: containment holds to ~1.2 and collapses by 1.5 (see module docstring).
TOON_RADIUS = 1.2
# A floor polygon points up; a barrier points sideways.  Between the two are
# ramps and stairs, which ARE walkable and are kept with the floors.
FLOOR_DOT = 0.90
WALL_DOT = 0.30
# How far in front of a door the approach point sits.  The cog's own
# FRONT_DOOR_POINT is ~4 units out and lands on the doormat.
DOOR_STANDOFF = 4.0

ZONES = [
    {"key": "ttc", "name": "Toontown Central", "dna": "toontown_central_sz.xml", "hood": "TT",
     "kind": "playground", "zone": 2000},
    {"key": "sillystreet", "name": "Silly Street", "dna": "toontown_central_2100.xml", "hood": "TT",
     "kind": "street", "zone": 2100},
    {"key": "loopylane", "name": "Loopy Lane", "dna": "toontown_central_2200.xml", "hood": "TT",
     "kind": "street", "zone": 2200},
    {"key": "punchlineplace", "name": "Punchline Place", "dna": "toontown_central_2300.xml", "hood": "TT",
     "kind": "street", "zone": 2300},
    # A SECOND HOOD, and it needed no code: ``HOOD_STORAGE`` already covers
    # TT/DD/MM/DG/BR/DL and the names come out of the same table, so this is a
    # list entry and a re-run.  Nothing routes here yet -- there is no
    # inter-playground router and no hand graph -- but the doors, the names and
    # the walkable region are all real, which is what makes the next
    # playground a data question rather than a code one.
    {"key": "donaldsdock", "name": "Donald's Dock", "dna": "donalds_dock_sz.xml", "hood": "DD",
     "kind": "playground", "zone": 1000},
    # The remaining four playgrounds, 2026-08-08, and they are here for the
    # POND: every one ships four to seven ``fishing_spot*`` boards and an
    # ``npc_fisherman_origin_0``, which is everything a fishing task needs, and
    # a fishing card names no place -- so the moment there is a way to travel
    # between hoods, the pond at the other end is already data.  The keys are
    # ``task_resolver.graph_key`` of the playground's own name, so a graph
    # authored later lands on the same key with nothing to reconcile
    # (Toontown Central is the one exception and it predates the convention).
    # Nothing routes here yet: ``street_playgrounds``/``supported_streets``
    # read graphs.json, and there is no inter-playground router
    # (docs/CROSS_TOONTOWN.md).
    {"key": "daisygardens", "name": "Daisy Gardens", "dna": "daisys_garden_sz.xml", "hood": "DG",
     "kind": "playground", "zone": 5000},
    {"key": "minniesmelodyland", "name": "Minnie's Melodyland", "dna": "minnies_melody_land_sz.xml", "hood": "MM",
     "kind": "playground", "zone": 4000},
    {"key": "thebrrrgh", "name": "The Brrrgh", "dna": "the_burrrgh_sz.xml", "hood": "BR",
     "kind": "playground", "zone": 3000},
    {"key": "donaldsdreamland", "name": "Donald's Dreamland", "dna": "donalds_dreamland_sz.xml", "hood": "DL",
     "kind": "playground", "zone": 9000},
    # THE OTHER FOURTEEN STREETS, 2026-08-08 (docs/CROSS_TOONTOWN.md §1).
    # Transport between hoods is WALKING -- every hood is reachable on foot
    # through the tunnels the DNA names -- so a cross-hood route is a sequence
    # of ordinary street legs and every street on it needs a region to plan in.
    # Four of these could not be parsed at all until ``ttr_dna._num`` (§0), and
    # one of those four, Tenor Terrace, is the ONLY way into Donald's Dreamland.
    # Keys are ``task_resolver.graph_key`` of the street's own name, so the two
    # already hand-graphed (``altoavenue``, ``seaweedstreet``) land on the key
    # their graph already uses.
    {"key": "barnacleboulevard", "name": "Barnacle Boulevard", "dna": "donalds_dock_1100.xml", "hood": "DD",
     "kind": "street", "zone": 1100},
    {"key": "seaweedstreet", "name": "Seaweed Street", "dna": "donalds_dock_1200.xml", "hood": "DD",
     "kind": "street", "zone": 1200},
    {"key": "lighthouselane", "name": "Lighthouse Lane", "dna": "donalds_dock_1300.xml", "hood": "DD",
     "kind": "street", "zone": 1300},
    {"key": "elmstreet", "name": "Elm Street", "dna": "daisys_garden_5100.xml", "hood": "DG",
     "kind": "street", "zone": 5100},
    {"key": "maplestreet", "name": "Maple Street", "dna": "daisys_garden_5200.xml", "hood": "DG",
     "kind": "street", "zone": 5200},
    {"key": "oakstreet", "name": "Oak Street", "dna": "daisys_garden_5300.xml", "hood": "DG",
     "kind": "street", "zone": 5300},
    {"key": "altoavenue", "name": "Alto Avenue", "dna": "minnies_melody_land_4100.xml", "hood": "MM",
     "kind": "street", "zone": 4100},
    {"key": "baritoneboulevard", "name": "Baritone Boulevard", "dna": "minnies_melody_land_4200.xml", "hood": "MM",
     "kind": "street", "zone": 4200},
    {"key": "tenorterrace", "name": "Tenor Terrace", "dna": "minnies_melody_land_4300.xml", "hood": "MM",
     "kind": "street", "zone": 4300},
    {"key": "walrusway", "name": "Walrus Way", "dna": "the_burrrgh_3100.xml", "hood": "BR",
     "kind": "street", "zone": 3100},
    {"key": "sleetstreet", "name": "Sleet Street", "dna": "the_burrrgh_3200.xml", "hood": "BR",
     "kind": "street", "zone": 3200},
    {"key": "polarplace", "name": "Polar Place", "dna": "the_burrrgh_3300.xml", "hood": "BR",
     "kind": "street", "zone": 3300},
    {"key": "lullabylane", "name": "Lullaby Lane", "dna": "donalds_dreamland_9100.xml", "hood": "DL",
     "kind": "street", "zone": 9100},
    {"key": "pajamaplace", "name": "Pajama Place", "dna": "donalds_dreamland_9200.xml", "hood": "DL",
     "kind": "street", "zone": 9200},
    # THE WALKABLE NON-HOOD ZONES.  A minigame is not a walkable area; the hub
    # attached to it is, and a toon can be standing in one -- FM-66 stranded a
    # toon in Goofy Speedway with nothing in the bot able to get it out.  So
    # these are extracted for the same reason a street is: to be a place a route
    # can pass through and, above all, leave.  ``goofyspeedway`` is the key the
    # Toontown Central graph already labels its own tunnel with.
    {"key": "goofyspeedway", "name": "Goofy Speedway", "dna": "goofy_speedway_sz.xml", "hood": "GS",
     "kind": "hub", "zone": 8000},
    # A PLAYGROUND, not a hub, and the vocabulary settled it rather than a
    # judgement: ``task_vocab.PLAYGROUNDS`` already lists Acorn Acres (with an
    # empty street list), so the book's "You are in:" box can name it and the
    # derived tables below must agree with what localization can read.  It also
    # ships a pond and an ``npc_fisherman_origin_0`` like every other
    # playground.  Goofy Speedway and the golf hub are NOT in that vocabulary
    # and stay hubs.
    {"key": "acornacres", "name": "Chip 'n Dale's Acorn Acres", "dna": "outdoor_zone_sz.xml", "hood": "OZ",
     "kind": "playground", "zone": 6000},
    {"key": "golfzone", "name": "Chip 'n Dale's MiniGolf", "dna": "golf_zone_sz.xml", "hood": "GZ",
     "kind": "hub", "zone": 17000},
    # THE COG HQ COURTYARDS, and they are a ONE-WAY DOOR: you enter from Oak
    # Street / Polar Place / Pajama Place / the golf hub, and not one of the
    # four ships an outbound ``linktunnel`` of its own (measured -- their DNA
    # holds props and nothing else).  So a route may end in one and may never
    # pass THROUGH one, which is a property of the extracted tunnel graph rather
    # than a rule anybody has to write down: :func:`tools.world_graph.route`
    # finds no edge out.  Extracted because a toon that gets in has to be able
    # to stand, plan and be recognised somewhere.
    {"key": "bossbothq", "name": "Bossbot HQ", "dna": "cog_hq_bossbot_sz.xml", "hood": "COG_BOSSBOT",
     "kind": "cog_hq", "zone": 10000},
    {"key": "sellbothq", "name": "Sellbot HQ", "dna": "cog_hq_sellbot_sz.xml", "hood": "COG_SELLBOT",
     "kind": "cog_hq", "zone": 11000},
    {"key": "cashbothq", "name": "Cashbot HQ", "dna": "cog_hq_cashbot_sz.xml", "hood": "COG_CASHBOT",
     "kind": "cog_hq", "zone": 12000},
    {"key": "lawbothq", "name": "Lawbot HQ", "dna": "cog_hq_lawbot_sz.xml", "hood": "COG_LAWBOT",
     "kind": "cog_hq", "zone": 13000},
    {"key": "sellbothq_factory", "name": "Sellbot Factory Exterior", "dna": "cog_hq_sellbot_11200.xml",
     "hood": "COG_SELLBOT", "kind": "cog_hq", "zone": 11200},
]

# Branch zone -> the key this extractor writes it under.  Declared rather than
# derived from the DNA filename, and cross-checked against ``scene.zone`` at
# extraction time, because it is what turns a tunnel's ``dest_zone`` into a
# destination the router can name (see ``label_tunnels``).
ZONE_KEYS = {spec["zone"]: spec["key"] for spec in ZONES}

# --------------------------------------------------------------------------
# Interiors
# --------------------------------------------------------------------------
#
# A building's inside is a whole shipped model rather than a DNA scene, so
# there is no ``place()``, no heading, no barriers-from-flats and no tunnels --
# just one ``.bam`` read in its own local frame.  ``key`` is the graphs.json
# key the bot already drives that layout under, because ``region_for_leg``
# keys the extracted world on ``leg.graph_name`` and nothing else has to change
# for the file to start being used.
#
# ``also`` names shells the game may serve in place of this one that NOTHING
# CAN TELL APART.  ``toon_interior`` and ``toon_interior_2`` are different
# rooms -- the wall loops differ and the walkable areas are 230.9 and 184.9
# square units -- but their ``door_origin`` and ``npc_origin_0`` are identical
# to the last decimal, so the toon lands on the same spawn in both and
# ``indoor_visit.match_interior`` (whose only evidence IS the spawn) can never
# separate them.  The region written for such a key is therefore the
# INTERSECTION of the shells, which is the only mask that is true whichever
# room the toon is really standing in: a union would let the field route
# through a wall of the other one.  Here it costs 46.3 square units at the
# edges (184.6 kept of 230.9) and nothing on the walk, which runs up the middle.
INTERIORS = [
    {"key": "indoor0", "model": "phase_3.5/models/modules/toon_interior",
     "also": ["phase_3.5/models/modules/toon_interior_2"]},
    {"key": "indoor1", "model": "phase_3.5/models/modules/toon_interior_L"},
    {"key": "indoor2", "model": "phase_3.5/models/modules/toon_interior_T"},
    # Toon HQ, and its desk is worth knowing about (FM-84).  ``HQ_interior``
    # models the officers' counter as a 19x19 hole in the floor ringed by
    # ``counter_collisions``, so this region says the desk is SOLID -- and the
    # recordings agree, once you look at how the toon gets in there.  The
    # walking poses stop dead at y ~ 19.1, which is the counter plane less the
    # toon radius; the 51,036 ticks INSIDE the ring arrive by a single-tick jump
    # of 5.6 to 11.1 units (7 such steps on disk, every one starting on the
    # counter face), i.e. the game PLACES the toon beside the officer when the
    # conversation starts.  So the region is right and the hand ``npc`` node at
    # (-11.17, 22.67) is a spot the toon only ever reaches by being put there.
    #
    # What that leaves is an ARRIVAL question, not a region one: the leg's
    # 2.5-unit radius against a goal on the counter face can complete the walk
    # about a unit before the toon presses into the desk, where today's goal
    # (the hand node, unreachable by walking) completes only once the placement
    # has happened.  Live-tested by the user, 2026-08-07.
    {"key": "toonhq", "model": "phase_3.5/models/modules/HQ_interior"},
    {"key": "gagshop", "model": "phase_4/models/modules/gagShop_interior"},
    # ROUTABLE as of 2026-08-09 with no graphs.json entry at all: the doors
    # that lead here are ``petshop``-typed, so ``SPECIAL_INTERIOR_SHELLS``
    # names this key, ``task_missions.extracted_interior_candidate`` offers it
    # when the graph pool is empty, and ``InteriorLabelTarget`` steers at the
    # ``npc`` / ``exit`` labels below by POINT.  See docs/NAVIGATION.md
    # "Interiors".
    {"key": "petshop", "model": "phase_4/models/modules/PetShopInterior"},
    # NOT extracted, and each is a deliberate None in SPECIAL_INTERIOR_SHELLS:
    #   kartshop   phase_6/models/karting/KartShop_Interior
    #   Toon Hall  phase_3.5/models/modules/tt_m_ara_int_toonhall (category
    #              TI_hall; the AI picks it on the ZONE, not the DNA type)
    # A CLOTHING SHOP needs no entry: the game has no clothing-shop interior
    # model and no DistributedClothshopInterior -- it is an ordinary
    # DistributedToonInterior, so it draws a TI_room like an NPC building.
]

# Where the toon LANDS coming through a street door, in the DOOR's own frame:
# ``inward`` units along the way the door faces reversed, ``right`` units
# across it.  MEASURED, not chosen -- fitted against the three
# ``expected-spawn`` nodes somebody recorded live off the F1 panel, one per
# layout:
#
#     indoor0   inward 4.8371   right 1.1849
#     indoor1   inward 4.7975   right 1.2170
#     indoor2   inward 4.8186   right 1.1727
#
# Three independent live reads in three different rooms agreeing to a worst
# residual of 0.033 units against the mean, which is the OCR noise on one
# frame and not a spread.  The lateral 1.19 is as real as the 4.82: the toon
# does not land on the door's centre line.
#
# Corroborated where it was NOT fitted: Toon HQ has no ``expected-spawn`` node,
# so ``graph_io.interior_spawn`` falls back to its ``exit`` doormat, and
# FM-67 records that a good HQ visit reads **8.5 units** from that fallback.
# The offset applied to ``door_origin_0`` predicts (-3.81, -8.18), which is
# 8.52 units from the same doormat.  So the number the hand graph is wrong by
# is the number this reproduces.
SPAWN_INWARD = 4.8177
SPAWN_RIGHT = 1.1915

# Wall-masked collision nodes that do NOT stop a walking toon.  Named, exactly
# as ``*trigger*`` is in ``collision_solids`` and for the same reason: the file
# says one thing and the running game does another, and only the recordings can
# settle it.
#
# ``counter_collisions`` is Toon HQ's sunken middle -- four polygons closing a
# 19x19 box around the four ``npc_origin`` nodes, floor to z=15, so the
# extraction walls the HQ officers off behind an unbroken ring.  The toon
# demonstrably walks in: **51,036 recorded ticks** sit inside that box, 73
# distinct positions clustered at x -12.7..-10.0, y 21.1..25.1, and the ones
# carrying a height read it as **z = -5.0**, which is the pit floor to the
# decimal.  That is also where somebody stood to place ``toonhq``'s hand ``npc``
# node, at (-11.17, 22.67).  Keeping the ring would leave the one place the
# whole building exists for outside the walkable region.
#
# This is the ONLY such node in the seven shipped shells: measured over every
# recorded indoor pose, every other wall-masked node holds (worst is 1.9% of
# poses within a buffer's width of one, which is the buffer's own edge).  A new
# one shows up as a recall hole in ``tools/validate_world``, which is why that
# is the check to run after adding a shell rather than a formality.
INTERIOR_OPEN_COLLISIONS = ("counter_collisions",)
# How far apart the closest two shipped spawns are, and therefore what
# ``indoor_visit.DEFAULT_SPAWN_MARGIN`` has to fit inside.  Reported by
# ``main`` so a new shell that lands on top of an old one is loud rather than a
# silent mis-identification.  Not a knob: it is a property of the game's doors.
SPAWN_REPORT_PAIRS = 3


# --------------------------------------------------------------------------
# panda3d plumbing
# --------------------------------------------------------------------------

_mounted = False


def mount(ttr: str | None = None) -> None:
    global _mounted
    if _mounted:
        return
    import glob
    vfs = VirtualFileSystem.get_global_ptr()
    for mf in sorted(glob.glob(os.path.join(ttr_dna.ttr_root(ttr), "phase_*.mf"))):
        vfs.mount(Filename.from_os_specific(mf), "/ttr", VirtualFileSystem.MFReadOnly)
    get_model_path().prepend_directory("/ttr")
    _mounted = True


_model_cache: dict[str, NodePath | None] = {}


def load_model(path: str) -> NodePath | None:
    if path not in _model_cache:
        node = Loader.get_global_ptr().load_sync(Filename("/ttr/" + path + ".bam"))
        _model_cache[path] = NodePath(node) if node is not None else None
    return _model_cache[path]


class CodeResolver:
    """DNA code -> the model subtree that carries its collision geometry."""

    def __init__(self, storage: ttr_dna.Storage):
        self.storage = storage
        self._cache: dict[str, NodePath | None] = {}

    def node(self, code: str) -> NodePath | None:
        if code in self._cache:
            return self._cache[code]
        hit = self.storage.model_of(code)
        result = None
        if hit is not None:
            path, node_name = hit
            model = load_model(path)
            if model is not None:
                if node_name == "":
                    result = model
                else:
                    found = model.find("**/" + (node_name or code))
                    result = None if (found is None or found.is_empty()) else found
        self._cache[code] = result
        return result


# Toontown's collide masks.  Reading geometry without them takes the
# CAMERA's collision for the toon's: every landmark ships a
# ``*_camera_collisions`` node whose only job is to stop the camera clipping
# into the building, and it is neither floor nor wall for anything that walks.
WALL_MASK = 0x01
FLOOR_MASK = 0x02
CAMERA_MASK = 0x04

# Words that exempt a camera-masked wall polygon from the drop, matched
# case-insensitively against ``<dna code>/<node name>``.  See
# :func:`is_camera_wall_kept` -- three words, and each of them is a whole set
# of barriers the art draws solid and the camera bit hides.
CAMERA_WALL_KEEP = ("fence", "maze", "outer_hedge")


def is_camera_wall_kept(code: str, node_name: str) -> bool:
    """Is this camera-masked wall node a real barrier the drop must not take?

    **A FENCE IS A FENCE, whatever bit it wears** (2026-08-09).  ``0x5`` on a
    *landmark* means a baffle drawn around a building nothing walks into, which
    is what the camera-bit rule was measured on and is still true.  It is false
    for the game's fence sets: a fence is a thin vertical thing the toon cannot
    pass and the camera cannot pass either, so TTR gives it both bits, and
    dropping it opens the ground behind it.

    Donald's Dock is the zone that found it.  Its ground is ONE node --
    ``donalds_dock/donalds_dock_floor_collisions``, 46 triangles, 37,663 sq
    units -- and it is the topmost floor at every corner of the map
    ((-120,150), (-100,190), (60,180), (60,-100), (-110,60), (80,60)), i.e. the
    DNA's floor for Donald's Dock is not the shape of the dock.  What bounds it
    in the game is the fence set, and the extractor was throwing all of it
    away: ``fence_collision_2/3/4`` are 443.7 units of barrier across 26
    polygons.  Live 2026-08-09
    (``recordings/20260809-114724-flight``, watch sheet 7) the toon spent **37
    seconds** pressed against ``fence_collision_3`` at (-81.4, 131.5) with the
    forward key held and the pose bit-identical, three missions replanned from
    that point and ``unstick_recovery`` spending all six rounds -- because the
    region agreed with the toon: ``clearance((-81.4, 131.5))`` was **15.79**,
    the nearest wall it kept being 17.1 units away.

    **The evidence is the same one-way test the camera rule itself rests on**
    and it is unanimous: distinct dry recorded poses inside the
    ``TOON_RADIUS``-buffered wall, per node, over the whole corpus.  Across all
    31 extracted zones there are **13 distinct fence-named camera-masked wall
    nodes** in 22 (zone, node) instances -- five pond fence sets
    (``street_TT_pond/collision_TTpd_fence`` and its DG / BR / DD / DL twins,
    3,248 units of it), Donald's Dock's three, Daisy Gardens' three,
    Donald's Dreamland's and Toontown Central's ``prop_wood_fence/coll`` --
    holding **0 recorded poses between them**, against 244,580 dry poses in the
    six zones the corpus covers.  Nothing the exemption restores has ever had a
    toon inside it.

    **And the sharper test says the same thing: nothing ever WALKED THROUGH
    one.**  A pose inside a buffer proves a wall covers ground the toon stood
    on; it cannot tell a wall from a doorway, and a doorway is the failure that
    matters, because sealing one severs a route.  So: consecutive real poses in
    a single recording, at most 6 units apart, crossing the segment.  Over
    **256,927** such steps in the six zones with recordings, the restored
    fences are crossed **0 times** -- 0 in 4,259 Donald's Dock steps, 0 in
    80,682 Toontown Central, 0 in 56,766 Loopy Lane, 0 in 68,514 Punchline
    Place, 0 in 46,647 Silly Street.  The control is the discrimination: the
    camera-masked walls that STAY dropped are crossed **82** times over the
    same steps -- ``DD_gag_shop/collision`` 26, ``donalds_dock_wall_collisions``
    16, ``toontown_central/collision_1`` 9, ``hqTT_cambarrier`` 2, and so on.
    A baffle gets walked through; a fence never does.

    Restoring a fence is not the last word on it: see the SHORELINE rule in
    :func:`build_region`, which drops the six Donald's Dock segments that run
    along the harbour lip, where the water's own cut has already answered.

    **Both fields are asked and each is load-bearing.**  The pond sets name the
    fence in the NODE (``street_TT_pond/collision_TTpd_fence``) and Toontown
    Central's names it in the CODE (``prop_wood_fence/coll``), so a node-only
    rule misses 20 units of real fence in the playground the whole bot was
    calibrated in and a code-only rule misses 2,700 units of pond railing.

    **A HEDGE MAZE IS A WALL TOO, and Daisy Gardens is mostly hedge**
    (2026-08-10).  ``daisys_garden/maze_collisions`` is 121 polygons and
    1,491.3 units of barrier, every one a full-height quad running z 0.00 to
    11.52, and it is the maze that fills the middle of that playground.  It
    wears ``0x5`` like a baffle, so the drop took all of it and the region came
    out as one unbroken 46,868 sq unit slab: ``boundary_margin((68.7, 95.2))``
    read **16.39** with the toon's nose in a hedge on camera, and the flow
    field routed straight through.  Live 2026-08-09 that is two wedges of 65
    and 68 seconds at (67.8, 94.7) and (30.5, 91.0), on ground the region
    called open by 12-16 units and calls solid once the maze is back.

    **The recorded poses do not merely permit it, they draw it.**  Of the 2,262
    distinct poses in the maze footprint **1,244 sit between 1.30 and 1.50
    units** of these lines and only **21** are nearer than ``TOON_RADIUS`` --
    the same cliff the radius was measured on, i.e. this node is where the game
    stops the toon.  All 21 exceptions are FM-76 ring-digit misreads of one
    digit, and two have the frame still on disk
    (``20260809-231632-flight/rec_30138640.jpg`` reads ``68.012`` against a
    recorded 88.012, ``rec_30139671.jpg`` reads ``62.476`` against 82.478);
    correcting the tens digit puts **21 of 21** back inside the restored region
    with 1.3-6.0 units of clearance and removes a 16-unit teleport from the raw
    sequence.  So the cut costs no pose anybody walked.

    ``maze`` matches ONE node in the whole game, so every other zone comes out
    byte-identical.  ``hedge`` was measured too and is deliberately NOT here:
    it would also restore ``toontown_central/coll_hedges``, which the BAFFLES
    table below rests on -- and that table's pose count for it is itself
    suspect (9 of its 11 poses read ``Zone: 695177``, the estate, mislabelled
    ``graph_name: "ttc"``), so the TTC hedge wants its own measurement rather
    than a word that sweeps it up.

    **AND THE HEDGE ROUND THE OUTSIDE IS THE EDGE OF THE PLAYGROUND**
    (2026-08-12).  ``daisys_garden/outer_hedges_collisions`` is 36 polygons and
    555.3 units, and it was held back here on the grounds that restoring it
    splits the playground's main body 46,868 -> 26,885 and that no recorded
    pose goes near the skirt outside it.  Both halves reproduce -- the body
    goes **40,601 -> 26,885** against the current extraction -- and they argue
    the other way round.  What settles it is not the pose count but three
    measurements of the node itself:

    * **Every polygon is 48.04 units tall.**  The maze's are 11.52 and a
      landmark's camera baffle is the height of its building.  Nothing in
      Toontown draws a 48-unit quad to keep a camera out of a hedge; that is
      the height of a wall the art means as the edge of the world.
    * **It CLOSES**, and its openings are exactly the ways out.  The 12,657
      square units it cuts off are two skirts (6,666 west, 5,991 east) outside
      a ring whose only gaps are the three tunnel throats and the north
      terrace.  Every door approach, every tunnel approach and all 89
      DNA-declared points stay inside, all 8 anchors stay in one body, and
      **56 of 56 anchor pairs still route** (they did before too).
    * **28 of those 56 planned routes CROSSED it** -- the corner-cut into the
      Oak Street tunnel throat worst of all, where the field ran diagonally
      through the hedge flanking the mouth.  A barrier no route crosses can
      wait for a frame; one that half the zone's routes drive through is the
      FM-91 shape again, and FM-91's cost was two unrecoverable wedges.

    So it is restored on the same test as the fence and the maze, and the
    skirt survives as its own component: unreachable from the body, which is
    what unreachable ground should look like.

    **What it deliberately does NOT restore is the wall next door.**
    ``donalds_dock/donalds_dock_wall_collisions`` is the largest dropped node
    in that zone (347.6 units, 10 polygons) and it holds **65** recorded poses,
    so it is a baffle by the same measurement that makes the fences barriers,
    and it goes on being dropped.  A name test is what separates them; the
    mask cannot, because both wear ``0x5``.
    """
    text = f"{code or ''}/{node_name or ''}".lower()
    return any(word in text for word in CAMERA_WALL_KEEP)


def collision_solids(root: NodePath, ignore=(), camera_walls=True, water=(),
                     code: str = ""):
    """[(kind, payload)] for every collision solid under ``root``, in its frame.

    ``kind`` is 'floor' | 'water' | 'wall' for polygons, 'capsule' | 'sphere'
    for the point obstacles props use (hydrants, trees, lamp posts).

    ``water`` is the set of node names this model draws its pond with
    (:data:`WATER_FLOORS`, keyed by the caller on the model code).  Such a node
    is reported 'water' instead of 'floor' -- it is still a floor and the
    surface logic still needs it, so the caller keeps it in ``floors`` AND cuts
    the exposed part out of the region.

    Classification is by COLLIDE MASK first and geometry second.  Orientation
    alone cannot tell a wall from a camera baffle, and the two are
    deliberately drawn in the same place.

    **``camera_walls=False``: a camera-masked POLYGON is a baffle, not a wall**
    (2026-08-08).  TTR sets the camera bit *beside* the wall bit rather than
    instead of it, so ``mask & WALL_MASK`` alone lets every
    ``*_camera_collisions`` node through and the extraction fences off the
    façade the baffle was drawn to protect.
    Toontown Central's Toon Hall is the case that found it: its porch came out
    as a 77 sq unit pocket nothing could reach, so a visit there resolved and
    could not be driven, and the door origin itself was solid ground.
    Measured across the five extracted zones, the camera-masked wall polygons
    enclose **221 distinct recorded poses** (180 of them in the Toontown
    Central playground), i.e. ground the toon demonstrably stood on, and every
    one of the fifteen such nodes belongs to a building the game's own art
    names a baffle for: ``hqTT_cambarrier``, ``camera_collision``,
    ``cambarrier``, ``collision``, ``school_house_camera_collide``,
    ``building_camera_collide``, ``bank2_camera_collide``, ``camera_collisions*``,
    and Donald's Dock's identically-shaped ``colthshop_wall_collision`` /
    ``wall_coll``.  The MASK is preferred to a name test for those last two and
    for ``cambarrier``, neither of which a ``"camera" in name`` rule would
    catch.  Not one of the 438 wall polygons on the other side of the test
    carries the camera bit.

    **The drop has one NAMED exemption and it is a whole fence set** --
    :func:`is_camera_wall_kept`, which is the only reason this function needs
    ``code``.  Read it before widening either rule: the mask cannot tell
    Donald's Dock's fences from the baffle 20 units away, because both wear
    ``0x5``, and the recorded poses can.

    **It is NOT what pinches the Toon HQ door**, which was the other suspect
    and did not survive being measured.  ``hqTT_cambarrier`` does cover the
    doorway, but underneath it sits ``hqTT_inner_sphere_collision`` -- radius
    9, centred (30.95, 31.28), mask ``0x1`` with no camera bit at all -- whose
    disc buffered by ``TOON_RADIUS`` reaches ~1.3 units PAST ``door_origin_0``.
    So dropping the baffle changes nothing there: the walkable throat in front
    of that door stays a ~1-unit sliver (the hand-graphed node in it has
    clearance exactly 1.00) while 88 distinct recorded poses sit one unit
    inside what the region calls solid.  The sphere is a real barrier over most
    of its extent -- no recorded pose has ever been in the courtyard it seals
    -- and only its curvature overshoots the doorway, so nothing is done about
    it here; it wants its own decision, not a mask test.

    **The rule stops at polygons, and that is measured too.**  Camera-masked
    CAPSULES and SPHERES are a different population: 74 of the 79 in these
    zones are ``prop_tree_*``, which block the toon as solidly as any wall (the
    trunk stops the camera as well, which is all the shared bit means), and
    they contain 34 recorded poses against the polygons' 221 while covering
    half the area.  Dropping them would make every tree in Toontown Central
    walkable, so they are kept.

    **And it stops at the DNA pipeline, which is why this is a FLAG and not
    just the rule.**  The camera bit is not a "baffle" marker in general -- it
    only means the solid stops the camera too -- and INDOORS that is what an
    ordinary wall does: every one of the seven shipped interior shells wears
    ``0x5`` on the node that traces its room (``walls``, ``walls_1``,
    ``collisions``, ``collisionWalls``, ``coll-walls``, ``walls_c``).  Applying
    the rule there deletes the room: ``toon_interior`` goes from 230.9 square
    units of room to 704 (the whole floor slab, walls and all), Toon HQ from
    3,136 to 4,124 and its derived ``exit`` label lands off the mask.  So
    ``extract_interior`` keeps every wall-masked solid, exactly as it did, and
    only :func:`build_region` passes ``camera_walls=False``.  What separates
    the two populations is not the bit, it is that a landmark's ``0x5``
    polygons sit OUTSIDE a building the toon cannot enter anyway while an
    interior's are the only thing between the room and the void -- which is a
    statement about the models, so it is asserted at the call site by whoever
    measured it rather than guessed at in here.

    ``*trigger*`` nodes are skipped by NAME, not by mask: the tunnel entry
    trigger ships with the wall bitmask set and the game re-masks it at
    runtime, so trusting the file makes a 15-unit sphere of solid rock out of
    the doorway the toon is supposed to walk through.  ``ignore`` is the same
    escape hatch for a caller that has MEASURED another one --
    ``INTERIOR_OPEN_COLLISIONS``.
    """
    out = []
    for cnp in root.find_all_matches("**/+CollisionNode"):
        if "trigger" in cnp.get_name().lower() or cnp.get_name() in ignore:
            continue
        node = cnp.node()
        mask = node.get_into_collide_mask().get_word()
        if not mask & (WALL_MASK | FLOOR_MASK):
            continue
        xform = cnp.get_mat(root)
        for i in range(node.get_num_solids()):
            solid = node.get_solid(i)
            if isinstance(solid, CollisionPolygon):
                pts = [xform.xform_point(solid.get_point(j))
                       for j in range(solid.get_num_points())]
                normal = xform.xform_vec(solid.get_normal())
                normal.normalize()
                horizontal = abs(normal[2]) >= FLOOR_DOT
                # Ramps and stairs read as neither; they are walked on, so
                # they go with the floors when the node is a floor node.
                if horizontal or abs(normal[2]) > WALL_DOT:
                    if mask & FLOOR_MASK:
                        kind = "water" if cnp.get_name() in water else "floor"
                        out.append((kind, [(p[0], p[1], p[2]) for p in pts]))
                elif mask & WALL_MASK:
                    exempt = (not camera_walls and mask & CAMERA_MASK
                              and is_camera_wall_kept(code, cnp.get_name()))
                    if camera_walls or not mask & CAMERA_MASK or exempt:
                        # 'fence' is a wall the EXEMPTION kept, reported apart
                        # so ``build_region`` can drop the ones the water has
                        # already answered.  Every other path is unchanged.
                        out.append(("fence" if exempt else "wall",
                                    [(p[0], p[1], p[2]) for p in pts]))
            elif isinstance(solid, CollisionCapsule):
                if not mask & WALL_MASK:
                    continue
                a = xform.xform_point(solid.get_point_a())
                b = xform.xform_point(solid.get_point_b())
                out.append(("capsule", ((a[0], a[1]), (b[0], b[1]), solid.get_radius())))
            elif isinstance(solid, CollisionSphere):
                if not mask & WALL_MASK:
                    continue
                c = xform.xform_point(solid.get_center())
                out.append(("sphere", ((c[0], c[1]), solid.get_radius())))
    return out


def _poly(points):
    if len(points) < 3:
        return None
    p = Polygon(points)
    if not p.is_valid:
        p = make_valid(p)
    return p if (p.geom_type in ("Polygon", "MultiPolygon") and p.area > 1e-9) else None


# --------------------------------------------------------------------------
# region assembly
# --------------------------------------------------------------------------


# How wide a hole to keep open at a landmark's own door origin.  A door IS a
# hole in a building -- the game lets the toon through it, which is the whole
# point of the node -- so no barrier of that building's may seal it.
#
# 2.0, which is a 4-unit-wide throat, and the number is bounded from both
# sides by measurement rather than chosen: the toon needs more than
# ``TOON_RADIUS`` 1.2 of half-width to pass (the region is already inset by it,
# so the free span has to be positive at all), and ``validate_world``'s
# solid-building probe starts at **3.0** units inside the façade, which a
# 2.0 disc cannot reach.  See :func:`door_throats`.
DOOR_THROAT_RADIUS = 2.0


def door_throats(doors, radius=DOOR_THROAT_RADIUS):
    """Discs at each door origin, to be subtracted from the barrier union.

    **A landmark's own barriers may not seal its own doorway** (2026-08-08,
    the Toon HQ door).  For nearly every building this changes nothing, because
    the DNA models the door gap in the façade geometry and no barrier crosses
    it.  ``hqTT`` is the exception and it is not a subtle one:
    ``hqTT_inner_sphere_collision`` is a radius-9 SPHERE approximating the
    building's inner courtyard, mask ``0x1`` with no camera bit, and a circle
    does not stop where a wall would -- buffered by ``TOON_RADIUS`` its edge
    overruns ``door_origin_0`` by ~1.3 units.

    Measured across the doorway at 0.25-unit steps, the free span in front of
    that door was **0.75 units at 1.0 out**, opening to 28 at 2.0 -- against
    the live-tested Toontown Central gag shop's 28 at every depth from 0.  A
    0.75-unit gap is narrower than the toon, so the region offered a CORNER and
    not a middle, and the recordings say the bot took it: over 99 recorded
    approaches to that door the median lateral offset is **+4.86 units** and the
    closest pose never crosses the door plane, where the gag shop's 33 sit at
    **+0.37** and do cross.  Pooled over the other doors the median is -1.55
    with the sign varying per door, so this is that building's geometry and not
    a steering bias.

    **A DISC, not a corridor along the normal**, and that is not a detail: at
    the time the region is built the outward direction is not known.
    ``door_origins`` gives every door of a landmark the building's single
    heading, and ``resolve_approaches`` only discovers later (by trying both)
    that Toon HQ's two doorways face opposite ways -- so a corridor carved
    "outward" would have been carved into the courtyard for exactly the door
    this exists for.  A disc is direction-free.

    It is deliberately SMALL and centred on the origin, so it cannot open a
    building: it reaches ``radius`` inward, and the precision test that says a
    building's inside is solid probes from 3.0 units in.
    """
    return [Point((d["x"], d["y"])).buffer(radius) for d in doors]


# --------------------------------------------------------------------------
# water
# --------------------------------------------------------------------------

# **The game names its water, so the waterline is a LOOKUP and not a height.**
#
# Live 2026-08-08 the toon walked off the Donald's Dock lip into the harbour
# and could not climb out -- an 11.7-unit drop, the run over
# (docs/CROSS_TOONTOWN.md "THE BLOCKER").  The obvious repair is to cut ground
# below some z out of the region, and it does not survive contact with the
# rest of the game: ``WATER_Z`` is a Toontown Central calibration, Minnie's
# Melodyland's whole PLAYGROUND sits at a modal z of -14.60 and Lawbot HQ's
# plaza at -68.40, so an absolute threshold calls those zones a lake and severs
# them.  A per-zone threshold is no better on its own -- measured over the
# surface height of every walkable square unit in all thirty zones, "more than
# 3 below this zone's own modal ground" takes 11,525 sq units of The Brrrgh,
# which is its FROZEN pond and the snowfield around it, both of which the toon
# walks on.
#
# What actually separates them is in the DNA.  Every pond and the harbour are
# their own ``CollisionNode``, and the names say so.  Keyed on (model code,
# node name) -- the pair, never the node alone, because ``prop_DD_street_water``
# calls its water simply ``floor``.
#
# Each entry was read off ``tools/floor_inventory.py``, which lists every floor
# collision node in the game with its area and z band.  The four rows worth
# knowing:
#
#   * ``donalds_dock/underwater_floor_coll`` is ONE polygon of 44,312 sq units
#     at z -12.33 and it runs UNDER the whole playground -- the dock, the piers
#     and the islands are separate floors stacked on top of it.  So water is
#     never subtracted raw; :func:`water_surface` takes the topmost-floor rule
#     off ``low_ground`` first, or cutting it would delete Donald's Dock.
#   * ``prop_DD_street_water`` is the one model whose names LIE, and a pure
#     "'water' in the node name" test gets it exactly backwards: the water is
#     the 957 sq basin called ``floor`` (z -2.00, bounds 9.5..40.5) and
#     ``DD_street_water_floor_collisions`` is the 1,600 sq BANK around it
#     (z 0.00, bounds 0..50, the two overlapping by 57 sq).
#   * The frozen ponds are NOT here.  ``the_burrrgh/col_M_frozenPondFloor_01``
#     and ``col_M_frozenPondFloorSlippery_01`` (640 and 11,966 sq) are ice the
#     toon walks across, which is why the test is a table and not "'pond' in
#     the name".
#   * A pond's BANK reads almost identically to its bed -- ``collision_DDpd_pond``
#     (-4.00) against ``collision_DDpd_floor`` (0.00), and the same pairing on
#     all five street ponds -- so the table names the bed and the bank stays
#     walkable, which is the ground the fishing dock sits on.
#
# **Two ponds are not in the DNA's vocabulary and are deliberately not here**:
# Toontown Central's (inside ``toontown_central/coll_mainFoolr``, sic) and
# Acorn Acres' (inside ``outdoor_zone/collision_ground``) are modelled straight
# into the terrain mesh with no node of their own, so only ``low_ground``'s
# height rule finds them.  TTC's is the one CLAUDE.md records the toon wading
# through and walking back out of -- cosmetic, where the harbour is fatal --
# and Acorn Acres has never been driven.  ``WATER_UNNAMED`` records both so
# the gap is a written-down measurement rather than an omission.
WATER_FLOORS = {
    # the harbour -- the one that drowns a toon
    ("donalds_dock", "underwater_floor_coll"),
    # playground ponds that are their own node
    ("minnies_melody_land", "mid_fishpond"),
    ("daisys_garden", "collision_pond"),
    ("donalds_dreamland", "collision_DLpd_pond"),
    # the five street pond tiles, one per hood
    ("street_TT_pond", "collisoin_TTpd_pond"),   # sic -- the game's own typo
    ("street_DD_pond", "collision_DDpd_pond"),
    ("street_DG_pond", "collision_DGpd_pond"),
    ("street_DL_pond", "collision_DLpd_pond"),
    ("street_MM_pond", "collision_MMpd_pond"),
    ("street_BR_pond", "col_M_streetPondFloorCamCollide_01"),
    # Lighthouse Lane's water tile; ``floor`` IS the basin, see above
    ("prop_DD_street_water", "floor"),
}

# Ponds the DNA does not name, with the model whose terrain mesh holds them.
# Reported by ``--water-report`` so the two numbers stay measured.
WATER_UNNAMED = {
    "ttc": ("toontown_central", "coll_mainFoolr"),
    "acornacres": ("outdoor_zone", "collision_ground"),
}

# Floor nodes that MENTION water and are walkable anyway.  Listed so the guard
# below can tell "the game added a pond" from "we already looked at this one".
WATER_NOT = {
    ("the_burrrgh", "col_M_frozenPondFloor_01"),
    ("the_burrrgh", "col_M_frozenPondFloorSlippery_01"),
    ("street_BR_pond", "col_M_snowfieldGroundFloor_01"),
    ("street_TT_pond", "cllision_TTpd_floor"),        # sic
    ("street_DD_pond", "collision_DDpd_floor"),
    ("street_DG_pond", "collision_floor_DGpd"),
    ("street_DL_pond", "collision_DLpd_floor"),
    ("street_MM_pond", "collision_MMpd_floor"),
    ("street_MM_pond", "collision_MMpd_drum"),
    ("prop_DD_street_water", "DD_street_water_floor_collisions"),
    ("donalds_dock", "water_camera_collision"),       # 0x4, never reaches here
    ("donalds_dreamland", "collision_DLpd_floor"),
    # The fishing boards.  33 sq units each, out OVER the water, and walkable
    # on purpose -- standing on them is how a fishing task starts.  They are
    # guarded at the other end, as ``HAZARD_PROPS`` keepouts, because the
    # hazard is the fishing UI covering the F1 panel rather than the drop.
    ("fishing_spot", "floor_collision"),
    ("fishing_spot_extra", "floor_collision"),
    ("fishing_spot_BR", "col_M_floor_01"),
    ("fishing_spot_extra_BR", "col_M_floor_01"),
    ("fishing_spot_DL", "col_M_floor_01"),
    ("fishing_spot_extra_DL", "col_M_floor_01"),
}

# How far back from the water's edge the region stops: the toon's own radius,
# so a shore is exactly as forbidding as a wall and the mask means the same
# thing at both -- the toon's whole footprint is on dry land.
#
# **A WIDER SHORE WAS THE OBVIOUS IDEA AND IT BUYS NOTHING**, which is only
# obvious once it is measured.  The reasoning for it was that a wall is
# enforced by the game and water is not, so the mask is the only thing between
# the follower's +/-15-20 unit wander (FM-72) and a drop it cannot climb out
# of.  True, and it is the FIELD that answers it rather than this number:
# ``field_planner`` prices clearance up to ``WALL_COMFORT`` (6.0), so the route
# already stands six units off any boundary, and the margin only says where
# clearance reaches zero.
#
# Swept over Donald's Dock against the 288 distinct poses the drowning run
# recorded there -- read wet or dry by the F1 panel's own third number, which
# is cleanly bimodal at -12.31 (harbour) and 5.69 (dock) with nothing between:
#
#     margin   poses kept, in/entering the water   poses kept, on the dock
#       0.0                 1 / 214                        74 / 74
#       1.2                 1 / 214                        70 / 74
#       2.5                 1 / 214                        61 / 74
#
# The cut it exists for is DONE at every margin, and past the toon's radius it
# only eats dock.  (The 214 counts 199 poses reading z < -5 plus the 15 on the
# ramp between -0.77 and 5.49, which are one continuous walk over the side at
# two spots -- the drowning itself, not ground anybody chose to stand on.)
# ``python -m tools.water_report`` is the sweep; docs/CROSS_TOONTOWN.md has the
# per-zone table.
WATER_MARGIN = TOON_RADIUS

# The smallest piece of exposed water that is really water.
#
# Subtracting the dry floors off the ponds leaves SLIVERS wherever a bank
# polygon and its bed almost coincide -- floating-point crumbs along a shared
# edge, not puddles.  Donald's Dock is where they matter: ``water_surface``
# returns **147** parts there, of which one is the harbour (14,287.73 sq units)
# and **146** are slivers totalling 0.0066 sq units, the biggest 0.00056.  They
# are invisible in the water report and expensive twice over -- buffered by
# ``WATER_MARGIN`` they paint thousands of square units of phantom keep-out
# through the playground, and the shoreline rule below drops any fence within
# ``water_margin`` of "water", which discarded 6 of Donald's Dock's 26 fence
# segments against crumbs 46 units from the harbour.
#
# Measured over every zone the extractor writes: the largest part below this
# line is **0.056** (Daisy Gardens) and the smallest genuine one above it is
# **0.81** (Maple Street), so 0.1 sits in open space with no water in the game
# anywhere near it.
WATER_MIN_PART = 0.1


def water_surface(waters, floors):
    """The named water that is actually EXPOSED: nothing is stacked over it.

    The same rule as :func:`low_ground` and for the same reason -- floors
    stack.  ``underwater_floor_coll`` is a single 44,312 sq unit rectangle
    under the whole of Donald's Dock, so subtracting it raw would take the
    dock, the piers and both islands with it; what a toon can fall into is the
    part with no floor over it.

    ``floors`` is every floor in the zone INCLUDING the water, so the water's
    own polygons are excluded by identity rather than by height (a pond whose
    rim rises above its neighbour's bank -- ``collision_MMpd_pond`` runs
    -2.50..1.50 -- must not subtract itself).

    Parts under :data:`WATER_MIN_PART` are dropped: what that subtraction
    leaves along a shared edge is arithmetic, not a pond.
    """
    if not waters:
        return None
    wet = unary_union([p for _z, p in waters])
    ids = {id(p) for _z, p in waters}
    dry = [p for _z, p in floors if id(p) not in ids]
    if dry:
        wet = wet.difference(unary_union(dry))
    whole = list(getattr(wet, "geoms", [wet]))
    parts = [p for p in whole if p.area >= WATER_MIN_PART]
    if not parts:
        return None
    # Re-unioned only when something was actually dropped: the union re-nodes
    # the coordinates, and a zone that loses no sliver must write the same
    # bytes it wrote before.
    return wet if len(parts) == len(whole) else unary_union(parts)


_WATER_WORDS = ("pond", "water", "lake", "river", "sea_", "harbour", "harbor")
_unclassified_cache: dict[str, tuple] = {}


def _unclassified_water(code, node):
    """(code, name) for every FLOOR node here that names water and is in
    neither :data:`WATER_FLOORS` nor :data:`WATER_NOT`.

    The tables are a measurement of one game patch.  A patch that adds a pond
    would otherwise change nothing visible until a toon walked into it, so the
    extractor says so on the way past.

    FLOOR nodes only, and the first run said why: Toontown Central's fountain
    ships ``collide_water_walls`` and Lighthouse Lane's water tile
    ``DD_street_water_wall_collisions``.  Both are walls, both already stop the
    toon, and neither is a decision anybody has to make -- reporting them would
    train the reader to skim the one line that matters.
    """
    hit = _unclassified_cache.get(code)
    if hit is None:
        named = set()
        for np_ in node.find_all_matches("**/+CollisionNode"):
            n = np_.get_name()
            if not any(w in n.lower() for w in _WATER_WORDS):
                continue
            if not np_.node().get_into_collide_mask().get_word() & FLOOR_MASK:
                continue
            if (code, n) not in WATER_FLOORS and (code, n) not in WATER_NOT:
                named.add((code, n))
        hit = tuple(sorted(named))
        _unclassified_cache[code] = hit
    return hit


def build_region(scene, spec, resolver, doors=(), toon_radius=TOON_RADIUS,
                 verbose=True, water_margin=WATER_MARGIN):
    floors, barriers, obstacles, waters = [], [], [], []
    # Walls the camera-bit drop would have taken and :func:`is_camera_wall_kept`
    # put back.  Held apart until the water is known -- see ``shoreline`` below.
    fences = []
    missing = set()
    # Floor nodes that name a pond and are in NEITHER table: a game patch that
    # adds water anywhere would otherwise be silent, and silent here means the
    # toon walks into it.  Reported, never guessed at.
    unclassified = set()
    # Landmarks whose camera-masked walls had to be put back; reported below.
    naked = []

    def add_solids(code, pos, heading, landmark=False):
        node = resolver.node(code) if code else None
        if node is None:
            if code:
                missing.add(code)
            return
        dz = float(pos[2]) if len(pos) > 2 else 0.0
        wet = {n for c, n in WATER_FLOORS if c == code}
        unclassified.update(_unclassified_water(code, node))
        # ``camera_walls=False`` is the outdoor half of the split
        # ``collision_solids`` documents: a landmark's camera-masked polygons
        # are baffles drawn around a building nothing walks into, where an
        # interior's are the room itself.
        #
        # **A BUILDING WITH NO BARRIER AT ALL IS NOT A BAFFLE, IT IS A HOLE**
        # (2026-08-09, the Donald's Dock playground).  The camera-bit rule was
        # measured on landmarks whose real barrier SURVIVES it: Toon Hall, the
        # Library and the Bank are banks of capsules, so all the drop takes is
        # the box the camera bounces off, and that is where the 221 recorded
        # poses came from.  It is false whenever the camera bit sits on the
        # model's ONLY collision node, which is how TTR ships
        # ``TT_gag_shop/collision``, ``*_pet_shop/cambarrier`` and every flat
        # landmark on Barnacle Boulevard -- there the drop leaves the building
        # with no wall, no capsule and no sphere and the region runs straight
        # through it.  Measured: 3 of Toontown Central's 8 landmarks, 2 of
        # Donald's Dock's 4 and 20 of Barnacle Boulevard's 20.
        #
        # Live 2026-08-09 (``recordings/20260809-011919`` sheets 0-1): a leg
        # across the Donald's Dock playground drove INTO the Pet Shop, wedged
        # against the façade at ``(48.8, -88.4)`` -- 10 units from that shop's
        # own door origin -- was freed by ``unstick_recovery`` after 10 s, and
        # the field, which still called the building walkable, steered it back
        # to the same point 7 s later.
        #
        # So the rule gains a floor and keeps its measured half: a LANDMARK the
        # drop leaves with no barrier of any kind keeps its camera-masked
        # walls.  Anything with a surviving capsule, sphere or wall is
        # untouched, which is every landmark the pose measurement was about.
        solids = collision_solids(node, camera_walls=False, water=wet, code=code)
        if landmark and not any(k in ("wall", "fence", "capsule", "sphere")
                                for k, _ in solids):
            restored = collision_solids(node, camera_walls=True, water=wet,
                                        code=code)
            if any(k in ("wall", "capsule", "sphere") for k, _ in restored):
                solids = restored
                naked.append(code)
        for kind, payload in solids:
            if kind in ("floor", "water"):
                p = _poly(ttr_dna.place(payload, pos, heading))
                if p is not None:
                    # ``place`` is a yaw and a translation, so z survives it
                    # unrotated: the world height of a floor is its local z
                    # plus the placement's own.  Kept per polygon because the
                    # WALKING surface at a point is the topmost floor over it
                    # and nothing else -- see ``low_ground``.
                    zs = [q[2] + dz for q in payload]
                    floors.append((sum(zs) / len(zs), p))
                    # Water is a floor AND a hole.  It stays in ``floors``
                    # because the surface rule needs it (and because the
                    # ground under a pier is the pier, not the pond), and it
                    # is remembered here so the exposed part can be cut.
                    if kind == "water":
                        waters.append((sum(zs) / len(zs), p))
            elif kind in ("wall", "fence"):
                world = ttr_dna.place(payload, pos, heading)
                distinct = sorted(set(world))
                if len(distinct) >= 2:
                    line = LineString([distinct[0], distinct[-1]])
                    (fences if kind == "fence" else barriers).append(line)
            elif kind == "capsule":
                (ax, ay), (bx, by), r = payload
                a, b = ttr_dna.place([(ax, ay, 0), (bx, by, 0)], pos, heading)
                obstacles.append({"kind": "capsule", "a": a, "b": b, "r": r})
            elif kind == "sphere":
                (cx, cy), r = payload
                (c,) = ttr_dna.place([(cx, cy, 0)], pos, heading)
                obstacles.append({"kind": "sphere", "c": c, "r": r})

    # NO SEPARATE TERRAIN LOAD.  The playground's terrain model is a PROP in
    # the DNA -- ``toontown_central`` at (0,0,0) heading -90 -- so the prop
    # loop below already places it, correctly rotated.  Loading it again by
    # path and adding its polygons unrotated (which is what this used to do)
    # stamped a second copy of the whole playground 90 degrees out: 14,122
    # square units of walkable ground, 18% of TTC's region, that not one of
    # 87,484 recorded poses ever stood on, while removing it costs 0.2.  It
    # also broke the height map, because the phantom has no floor under it and
    # a cell with no floor reads as "infinitely low" -- which is how the pond
    # test first came back claiming the toon lived in the water.
    for code, pos, heading, _zone in scene.streets:
        add_solids(code, pos, heading)
    for lm in scene.landmarks:
        add_solids(lm.code, lm.pos, lm.heading, landmark=True)
    for code, _name, pos, heading, _zone in scene.props:
        add_solids(code, pos, heading)
    # Tunnels carry their own floor.  Skipping them leaves a hole exactly at
    # the mouth -- which is a place the toon provably stands, since walking
    # through it is how it leaves the zone, and it is the LAST thing a leg
    # aims at.  Punchline's ttc mouth alone accounted for 194 positions the
    # region called unreachable.
    for tun in scene.tunnels:
        add_solids(tun.code, tun.pos, tun.heading)

    # A flat_building's collision is not in its model: DNA generates a wall
    # along the faÃ§ade, local (0,0) -> (width,0).
    for _block, width, pos, heading, _zone in scene.flats:
        if width > 0:
            barriers.append(LineString(ttr_dna.place([(0, 0, 0), (width, 0, 0)], pos, heading)))

    ground = unary_union([p for _z, p in floors])
    # Capsules and spheres are barriers too, and on the playground they are
    # the ONLY collision some buildings have -- the Library, the Bank and
    # Toon Hall are capsules, not walls, so a region built from wall polygons
    # alone runs straight through them.
    blockers = [b.buffer(toon_radius) for b in barriers]
    for ob in obstacles:
        pad = ob["r"] + toon_radius
        if ob["kind"] == "sphere":
            blockers.append(Point(ob["c"]).buffer(pad))
        else:
            blockers.append(LineString([ob["a"], ob["b"]]).buffer(pad))
    # WATER IS A BARRIER, and it goes in beside the walls rather than being
    # withheld from ``ground``, because the two questions are different: the
    # harbour IS floor (it is what the client's ray lands on, which is how the
    # drowned toon still read a z at all), and what makes it unwalkable is that
    # a toon in it cannot get out.  Cutting it here also means it passes
    # through ``keep_reachable``'s ordering unchanged -- connectivity judged on
    # raw ground first -- so a shore reachable only across the water is dropped
    # as the fragment it is, exactly as one behind a wall would be.
    wet = water_surface(waters, floors)
    if wet is not None:
        blockers.append(wet.buffer(water_margin))
    # A FENCE ON THE WATER'S EDGE IS THE SHORELINE TWICE (2026-08-09).  The
    # restored fences (:func:`is_camera_wall_kept`) are the game's perimeter
    # railing, and around a harbour the railing IS the lip: measured on
    # Donald's Dock, six of its 26 fence segments lie **0.00 to 0.69 units**
    # from the cut water.  Both get a ``TOON_RADIUS`` buffer and the water gets
    # ``WATER_MARGIN`` on top, so the shore is cut back roughly twice where the
    # game cuts it once -- and the south pier is only about that wide.
    #
    # What that cost, before the rule: Donald's Dock's south-east corner
    # CLOSED.  The pier carries 22 distinct recorded poses between (57.8,-86.6)
    # and (59.8,-82.7); the region kept them at 2.4 units of free width and the
    # fence buffer took it.  The barnacleboulevard -> lighthouselane geodesic
    # went 358.6 -> 718.0 units (the field detouring right round the north),
    # and with the fishing and party-gate discs cut out
    # (``navigate_mission.masked_region``) the lighthouselane tunnel became
    # UNREACHABLE -- one of Donald's Dock's four ways out, gone.
    #
    # The threshold is ``water_margin``, which is what makes it a statement and
    # not a fudge: inside it the water's own cut already stops the toon, so the
    # fence adds nothing but stolen shore; outside it the fence is bounding dry
    # land and is kept.  It drops **6 of 26** segments in Donald's Dock and
    # **0 of the other 20**, including the north-west run 11.21 units inland
    # that the live 37-second wedge was pressed against.  Nothing in any other
    # zone moves: no pond fence anywhere else comes within ``water_margin`` of
    # its own pond.
    kept_fences = fences
    if wet is not None and fences:
        kept_fences = [f for f in fences if f.distance(wet) > water_margin]
        if verbose and len(kept_fences) != len(fences):
            print(f"    fence: {len(fences) - len(kept_fences)}/{len(fences)} "
                  f"segment(s) dropped as shoreline the water already cuts")
    blockers += [f.buffer(toon_radius) for f in kept_fences]
    barrier = unary_union(blockers) if blockers else None
    # A door is a hole in the building; no barrier of that building's may seal
    # it.  See ``door_throats`` -- one building in the game needs this and it
    # is the one every finished task walks into.  Returned SEPARATELY, not
    # already subtracted, because the caller has to bound where the region is
    # allowed to grow (``keep_reachable``).
    throats = unary_union(door_throats(doors)) if len(doors) else None

    if verbose and missing:
        print(f"    unresolved codes: {sorted(missing)}")
    if verbose and naked:
        counted = sorted(collections.Counter(naked).items())
        print("    camera-masked walls RESTORED, no other barrier: "
              + ", ".join(f"{c} x{n}" if n > 1 else c for c, n in counted))
    if verbose and wet is not None:
        print(f"    water: {wet.area:,.0f} sq units exposed, cut with a "
              f"{water_margin:g}-unit shore "
              f"(deepest {min(z for z, _p in waters):.2f})")
    if unclassified:
        # Loud on purpose: see ``_unclassified_water``.
        print(f"    NOTE floor node(s) naming water in NEITHER water table -- "
              f"classify before trusting this zone: {sorted(unclassified)}")
    return ground, barrier, obstacles, floors, throats, wet


# A pocket smaller than this is not somewhere a toon can be: the toon's own
# footprint is ~4.5 sq units at TOON_RADIUS.
MIN_GROUND_AREA = 25.0
MIN_FRAGMENT_AREA = 4.0


def keep_reachable(ground, barrier, seeds, throats=None, verbose=True):
    """Drop pockets nothing can stand in, then apply the barriers.

    Two rules, and the ORDER is what matters.  Connectivity is judged on the
    raw GROUND: buffering the barriers first pinches every doorway by
    ``2 * toon_radius`` and severs genuinely reachable ground, which on the
    TTC playground orphaned 7.4k square units of bridge and lawn.

    The filter is AREA, not reachability from a seed.  Seeding looks more
    principled and is worse: the seeds are suit points, doors and tunnels,
    and a real place can have none of them -- Silly Street's pond is its own
    ground component with no door on it, so a seeded filter silently deleted
    4.5k square units that the hand graph routes a leg through.  Anything
    ground-sized is kept; only the slivers barrier subtraction leaves behind
    are dropped.

    ``throats`` unseals the doorways (:func:`door_throats`) and it is applied
    with an invariant: **the region may only GROW INSIDE a throat.**  The
    region is built both ways and the carved one contributes only where it
    overlaps the discs.  Without that bound the carve is not local -- it
    reconnects slivers the fragment filter had dropped, and at Donald's Dock
    that resurrected a scrap 10 units behind Toon HQ, which then won
    :func:`resolve_approaches`' nominal-first search and moved that door's
    approach 14 units onto the far side of the building.  A doorway being
    passable is a statement about the doorway; anything it implies further
    away is an accident of the fragment filter.
    """
    parts = [p for p in getattr(ground, "geoms", [ground]) if p.area >= MIN_GROUND_AREA]
    dropped = getattr(ground, "geoms", [ground])
    n_dropped = sum(1 for p in dropped if p.area < MIN_GROUND_AREA)
    if verbose and n_dropped:
        print(f"    dropped {n_dropped} sub-{MIN_GROUND_AREA:g} ground pocket(s)")
    ground = unary_union(parts) if parts else ground

    def apply(barrier):
        region = ground.difference(barrier) if barrier is not None else ground
        frags = [p for p in getattr(region, "geoms", [region])
                 if p.area >= MIN_FRAGMENT_AREA]
        return unary_union(frags) if frags else region, region

    region, raw = apply(barrier)
    if throats is not None and barrier is not None:
        opened, _raw = apply(barrier.difference(throats))
        gained = opened.intersection(throats).difference(region)
        if not gained.is_empty:
            region = make_valid(unary_union([region, gained]))
            if verbose:
                print(f"    door throats: +{gained.area:,.1f} sq units unsealed "
                      f"at {len(list(getattr(throats, 'geoms', [throats])))} "
                      f"doorway(s)")
    if verbose:
        print(f"    components: {len(list(getattr(raw, 'geoms', [raw])))} "
              f"-> {len(list(getattr(region, 'geoms', [region])))} "
              f"after dropping sub-{MIN_FRAGMENT_AREA:g} fragments")
    return region


# The resolution the region is SHIPPED at: ``region_to_json`` rounds every
# coordinate to 2 dp, and ``extract_zone`` already simplifies at 0.01.
REGION_GRID = 0.01

# The resolution the region is STEERED at: ``WalkableRegion.DEFAULT_CELL``.
# Kept as its own number rather than imported, because this is the extractor
# asserting what it believes the consumer's cell to be, and a silent change on
# the other side should show up as a stale comment here rather than as a
# quietly different payload.
RASTER_CELL = 1.0


def snap_to_grid(region, grid=REGION_GRID, verbose=True):
    """Snap the region to the grid it is WRITTEN at, before anything reads it.

    ``region_to_json`` rounds every coordinate to 2 dp and nothing checks what
    that does to the ring.  What it does is pull vertices across their own
    edges: measured 2026-08-10 over all 31 outdoor payloads, the region is
    VALID at full precision in every zone and **29 of the 31 shipped payloads
    carry at least one self-intersecting ring** once rounded -- Toontown
    Central 1 exterior and 135 holes, The Brrrgh 6 and 118, Daisy Gardens 2
    and 1.

    That is not cosmetic, because ``WalkableRegion.__init__`` fills those rings
    with ``cv2.fillPoly``, **which is EVEN-ODD**: a bowtie punches a HOLE in
    the mask the flow field and ``GapPlanner`` actually steer on.  Daisy
    Gardens rasterised **43,681 cells against 46,025 square units of polygon**,
    and the missing 2,504 of them are one blob spanning x -80.6..82.4,
    y 63.2..161.2 -- most of the middle of the playground.  Its cause is one
    pinch in part 11's exterior ring, where the rounding put two vertices on
    the same point and the ring runs out to (13.05, 201.51) and straight back
    along (1.42, 206.36): even-odd then reads everything enclosed by the
    returning lobe as outside.  Snapped, the same zone rasterises 46,002.

    ``set_precision`` and NOT a morphological close.  Snapping to the grid the
    file is written at is a statement about RESOLUTION and moves nothing that
    survives the write; ``buffer(+e).buffer(-e)`` moves every vertex in the
    zone to close one seam, and rounds every corner it passes on the way.

    It also dissolves the hairline SEAMS that ``ground.difference(barrier)``
    leaves where two barriers meet exactly -- ground either side joined by a
    coincident boundary and no area.  Shapely is right to call that two
    components and the follower never saw it (the 1-unit raster closes it), but
    everything that reads COMPONENTS believes shapely: :func:`main_body` picks
    one of them, :func:`resolve_approaches` prefers a standoff on it, and
    ``validate_world`` reports the rest as walled-off pockets a door cannot be
    reached through.  Daisy Gardens' Gag Shop was reported behind a pocket
    **0.000018 units wide**, against the 2.390-2.400 of every real severance in
    that zone -- which is ``2 * TOON_RADIUS``, i.e. a wall.  Components fall
    where seams were fake and nowhere else: Daisy Gardens 16 -> 12, The Brrrgh
    23 -> 10, Donald's Dreamland 36 -> 20.

    **What it does NOT fix is a hole thinner than the raster's own cell** --
    see :func:`drop_subcell_holes`, which is applied straight after this and is
    the other half of the same resolution argument.
    """
    snapped = set_precision(region, grid)
    if verbose:
        before = len(list(getattr(region, "geoms", [region])))
        after = len(list(getattr(snapped, "geoms", [snapped])))
        if after != before or abs(snapped.area - region.area) > 1e-9:
            print(f"    snapped to the {grid:g}-unit grid: {before} -> {after} "
                  f"components, {snapped.area - region.area:+,.2f} sq units")
    return snapped


def drop_subcell_holes(region, cell=RASTER_CELL, verbose=True):
    """Delete holes the mask cannot hold: they are drawn as LINES, not holes.

    A hole whose bounding box is thinner than one raster cell has every vertex
    rounded onto the same row by ``WalkableRegion._to_px``, so ``fillPoly``
    gets a degenerate ring and draws the LINE it collapses to -- filled with
    0, because it is a hole.  A 0.02-unit-tall crumb therefore blanks a
    1-cell-wide, 20-cell-long slit through open ground, which is not a
    coarser version of the hole, it is a shape that is not there at all.

    **This is what the loopylane slit at y=25, x -235..-216 is** (2026-08-10),
    and it is the reason this function exists rather than a footnote: with
    :func:`snap_to_grid` alone that slit appears in open ground 20 cells long,
    and a fix that opens a hole in the middle of a street by a mechanism
    nobody has named is the defect it is meant to remove.  Named: the region
    carries an outward SPIKE there, the ring running west along y=25.00099 to
    x=-235, out to y=25.01663, and straight back at y=25.0 -- 0.19 square
    units of hairline that ``ground.difference(barrier)`` left behind.  A
    zero-area spike in an EXTERIOR fills nothing and costs nothing; snapped,
    its two sides land on different grid rows (25.00 and 25.02) and it becomes
    a legal, valid HOLE, which costs 20 cells.  64 recorded Loopy Lane poses
    sit within a unit of that line.

    **The mechanism is PRE-EXISTING and the snap makes it 22x rarer.**
    Measured by rasterising every zone twice, once as written and once with
    the sub-cell holes dropped: today's shipped payloads lose **2,770 cells**
    across the game to this (Donald's Dreamland 634, loopylane 368, Bossbot HQ
    345), and after the snap the same measurement is **126**.  Sub-cell holes
    go 554 -> 10; sub-square-unit holes 1,117 -> 14.  So the slit is not a new
    class of defect, it is a survivor of an old one -- and dropping them takes
    the remaining 126 as well.

    **The threshold is REPRESENTABILITY, and the populations do not touch.**
    Over all 854 holes surviving the snap, every hole narrower than 2.0 units
    has an area of at most 1.53 square units and the next-thinnest hole is
    **2.39** with an area of 22.6 -- a 15x gap in both, with nothing in
    between.  That gap is not luck: ``barrier`` is built by buffering the
    game's collision segments by ``TOON_RADIUS``, so a real obstacle punches a
    hole at least ``2 * TOON_RADIUS`` = **2.40** wide, which is the number
    every real severance in Daisy Gardens measured.  A cell of 1.0 therefore
    sits deep inside the gap, and NOTHING the game draws is dropped by it.
    No recorded pose lies inside any of the 10 holes this removes.

    Two alternatives were considered and are wrong for stated reasons.
    **Snapping on a grid offset from the raster's row centres does not help**:
    the hole is thinner than the cell, so every offset still rounds both of
    its sides onto one row -- the problem is the hole's size, not its phase.
    **And it is not a fill-RULE problem**, so no other call fixes it: even-odd
    is what makes a bowtie a hole (:func:`snap_to_grid`), while here the ring
    is simple and valid and ``fillPoly`` is drawing exactly what it was given.

    NOT VERIFIED LIVE.  Every number here is offline geometry against the
    recordings on disk.
    """
    out, dropped = [], 0
    for g in getattr(region, "geoms", [region]):
        if g.geom_type != "Polygon":
            continue
        keep = []
        for r in g.interiors:
            x0, y0, x1, y1 = r.bounds
            if min(x1 - x0, y1 - y0) >= cell:
                keep.append(r)
            else:
                dropped += 1
        out.append(Polygon(g.exterior, keep) if len(keep) != len(g.interiors)
                   else g)
    if not out:
        return region
    filled = unary_union(out) if len(out) > 1 else out[0]
    if verbose and dropped:
        print(f"    dropped {dropped} hole(s) thinner than the {cell:g}-unit "
              f"raster cell, {filled.area - region.area:+,.2f} sq units")
    return filled


# The waterline, read off the toon rather than chosen.  The F1 panel's third
# number is the toon's own height, and over every recorded pose the extracted
# floors predict it to a median 0.03 (p10 -0.07, p90 +0.12).  On that evidence:
# the deepest DRY ground the toon has ever stood on is the road at -0.50, no
# street pose has ever read below -1.0 at all, and the TTC pond runs to -6.2.
# So -1.0 is not a guess, it is the gap between the two populations.
WATER_Z = -1.0
# Sliver floor.  Below this a "pond" is quantisation noise on a bank, not a
# place a route could meaningfully cross.
MIN_WATER_AREA = 16.0


def low_ground(floors, region, threshold=WATER_Z):
    """Walkable ground whose TOP surface is below ``threshold``: the ponds.

    Every pond in Toontown Central is a horizontal ``CollisionPolygon`` like
    any other floor, so the region derived from the game's own collision data
    includes the water and a field planned over it will happily route a leg
    straight through -- live, on an ordinary ``ttc -> loopylane`` drive, 828
    ticks below z=-3 with the toon waist-deep at (-68.6, 24.5, **-6.158**).
    The graph never had the problem because a drawn corridor simply did not go
    there; the field plans the whole zone, so it has to be told.

    Told, and then not listened to: the field COST built on this was removed on
    2026-08-06 because it did not keep the toon dry -- a cost bends the chosen
    route, and the walkable mask ``GapPlanner`` steers by never had the water
    cut out of it, so nothing pushes a displaced toon back onto land.  This
    output has no consumer today.  It is kept because it is measured and
    because the next attempt (water as a mask keepout) needs exactly it.

    **The surface at a point is the TOPMOST floor over it, never just "a floor
    below the threshold".**  Floors stack -- a bridge over the pond, the bank
    shelf under the lawn -- so testing polygons one at a time calls 29% of the
    TTC playground water, including the ground the toon walks to the tunnels.
    Subtracting the high floors from the low ones is what makes it the SURFACE,
    and it takes the count to the pond and nothing else.

    Returned as ``(depth, polygon)`` pairs; ``depth`` is the deepest
    contributing floor, so a caller can price a pond by how deep it is.
    """
    low = [(z, p) for z, p in floors if z < threshold]
    if not low:
        return []
    high = [p for z, p in floors if z >= threshold]
    water = unary_union([p for _z, p in low])
    if high:
        water = water.difference(unary_union(high))
    water = water.intersection(region)
    out = []
    for part in getattr(water, "geoms", [water]):
        if part.geom_type != "Polygon" or part.area < MIN_WATER_AREA:
            continue
        depths = [z for z, p in low if p.intersects(part)]
        out.append((min(depths) if depths else threshold, part))
    return out


# --------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------


# Which interior shell a building gets, in the DNA store's own catalog order
# for category ``TI_room`` (``storage_interior.xml``, registration order):
#
#     0  TI_room     toon_interior      -> indoor0
#     1  TI_room_2   toon_interior_2    -> indoor0   (same door and npc origins
#                                                     as TI_room; the extracted
#                                                     region is their intersection)
#     2  TI_room_L   toon_interior_L    -> indoor1
#     3  TI_room_T   toon_interior_T    -> indoor2
INTERIOR_SHELLS = ("indoor0", "indoor0", "indoor1", "indoor2")

# A SPECIAL building's interior is a fixed model, not a draw.  The DNA type is
# what says which, and open-toontown's ``DistributedBuildingMgrAI`` is where
# that is decided: it sorts a street's blocks by ``buildingType`` and hands
# ``hq`` / ``gagshop`` / ``petshop`` / ``kartshop`` to their own building AIs,
# each of which loads one model and never touches ``randomDNAItem('TI_room')``
# -- ``DistributedHQInterior`` ``phase_3.5/models/modules/HQ_interior``,
# ``DistributedGagshopInterior`` ``phase_4/models/modules/gagShop_interior``,
# ``DistributedPetshopInterior`` ``phase_4/models/modules/PetShopInterior``.
#
# ``kartshop`` is deliberately None: the model exists
# (``phase_6/models/karting/KartShop_Interior``) and nothing has extracted it,
# and None is the answer that leaves a caller in the "no interior for this
# door" path it was already in.  Naming a shell nobody extracted would be a
# route into a room the bot cannot see.
#
# **``clotheshop`` is NOT here, and that is the measured surprise.**  There is
# no ``DistributedClothshopInterior`` in open-toontown, the manager does not
# special-case the type, and TTR ships no clothing-shop interior model at all
# (``clothshopTT``/``clothshopDD``/... are FACADES, siblings of
# ``PetShopExterior_*``) -- so a clothing shop falls through to
# ``DistributedBuildingAI`` -> ``DistributedToonInterior`` and gets the
# ordinary ``TI_room`` draw, exactly like an NPC building.  The zone draw is
# right for it; do not "fix" it.
SPECIAL_INTERIOR_SHELLS = {
    "hq": "toonhq",
    "gagshop": "gagshop",
    "petshop": "petshop",
    "kartshop": None,
}

# Toon Hall is the one building whose interior is special without its DNA type
# saying so.  ``DistributedBuildingAI`` picks ``DistributedToonHallInteriorAI``
# on the ZONE (``ZoneUtil.getCanonicalZoneId(interior) == ToonHall``, and
# ``ToontownGlobals.ToonHall`` is 2513), and that interior draws from category
# ``TI_hall`` -- ``phase_3.5/models/modules/tt_m_ara_int_toonhall``, a room
# nobody has extracted.  So the answer is None rather than a TI_room the toon
# will never be standing in.  Canonical zone: every hood's Toon Hall maps to
# this one number, and Toontown Central's playground is the only place it is.
TOONHALL_INTERIOR_ZONE = 2513


def interior_shell_for_zone(zone: int | None) -> str | None:
    """Which layout is behind a door, from its interior ZONE alone.

    open-toontown's ``DistributedToonInterior`` seeds a generator on the
    interior's own ``zoneId`` and fills each ``random_*`` placeholder in the
    interior DNA with ``randomDNAItem(category)``, which is
    ``randint(0, codeCount - 1)`` over that category's catalog.  The room shell
    is one of those placeholders and category ``TI_room`` has four codes, so
    the layout is a pure function of the zone -- no server state, nothing to
    read off the screen.

    **The draw is Python 2's**, and that is not a detail: Python 2's
    ``randrange`` is ``int(self.random() * width)`` while Python 3's uses
    ``_randbelow``/``getrandbits``, so the two disagree from the same seed.
    Reproducing the game means writing the Python 2 expression out.

    MEASURED against the recordings before it was believed
    (``tools/evaluate_interior_shells.py``): over every recorded visit to an
    NPC building, the layout the toon was really in -- decided by which shell's
    region contains the pose cloud, NOT by ``match_interior``, which is the
    thing this would replace -- agrees on **8 of 8** distinct interior zones.
    The Python 3 spelling of the same draw scores 2 of 8, which is what makes
    the Python 2 expression evidence rather than a coincidence.

    **This is the ORDINARY building's rule and only that.**  The measurement
    above is over NPC buildings, and the function was then applied to every
    landmark -- so all 66 special doors in the game (46 Toon HQ, 6 gag shops,
    6 pet shops, 6 clothing shops, 2 kart shops) were given a random NPC room.
    Donald's Dock has five doors and every one of them is special, so all five
    said ``indoor0``.  Callers ask :func:`interior_shell_for_building`, which
    keys on the DNA type first and falls through to here.
    """
    if zone is None:
        return None
    return INTERIOR_SHELLS[int(random.Random(zone).random() * len(INTERIOR_SHELLS))]


def interior_shell_for_building(
    zone: int | None, building_type: str | None = None
) -> str | None:
    """Which layout is behind a door: the DNA TYPE first, then the zone draw.

    The type is asked first because it is the stronger fact -- a special
    building's interior is one fixed model the client loads by name
    (:data:`SPECIAL_INTERIOR_SHELLS`), where an ordinary building's is drawn
    from the zone (:func:`interior_shell_for_zone`).  Getting that order wrong
    is what put a random NPC room behind Donald's Dock's Pet Shop: live, four
    runs entered the right door and then stood in the real Pet Shop for 45 s
    on "no graphed interior for this door", with the shell on disk naming a
    room the toon was not in.

    None means "nothing here knows", which is the answer every caller already
    handles by not claiming an interior at all -- a kart shop, Toon Hall, or a
    door with no interior zone.
    """
    shell = SPECIAL_INTERIOR_SHELLS.get(building_type or "", "")
    if shell != "":
        return shell
    if zone is not None and zone == TOONHALL_INTERIOR_ZONE:
        return None
    return interior_shell_for_zone(zone)


def door_origins(scene, resolver, names=None):
    """Every landmark door: world position, outward normal, building name.

    A landmark's front faces local -Y, so the outward normal is that
    direction turned by the building's heading.  Geometry only -- no region
    needed -- because these double as reachability seeds.

    **``building`` is the game's own name for it, and ``sign`` is the artwork.**
    The name comes from the block number through
    ``building_names.interior_zone`` -- an arithmetic join, not a match -- and
    the reconstructed sign is kept beside it because it is what the player sees
    and it is how a suspicious name gets cross-checked.  ``task_resolver`` must
    match on ``building``: "PAPER AIRPLANES CHEAP!" is the sign of the building
    *Paper Airplanes*, and the seven cinemas have no sign text at all.

    ``building`` is None when the game gives the building no name.  That is a
    real answer, not a gap: every such building in Toontown Central is also
    empty of NPCs, so no task card can name one (see ``building_names``).
    """
    names = names if names is not None else building_names.load()
    branch = scene.zone - scene.zone % 100
    doors = []
    for lm in scene.landmarks:
        node = resolver.node(lm.code)
        if node is None:
            continue
        zone = building_names.interior_zone(branch, lm.block)
        title = names.title(zone, lm.building_type)
        for origin in node.find_all_matches("**/*door_origin*"):
            local = origin.get_pos(node)
            dx, dy = ttr_dna.rotate(local[0], local[1], lm.heading)
            nx, ny = ttr_dna.rotate(0.0, -1.0, lm.heading)
            doors.append({
                "building": title, "sign": lm.sign,
                "block": lm.block, "interior_zone": zone,
                # Which layout is behind this door, derived from the building's
                # DNA TYPE and then from its zone -- the answer
                # ``match_interior`` spends the toon's first indoor pose
                # working out.  See ``interior_shell_for_building``.
                "interior_shell": interior_shell_for_building(
                    zone, lm.building_type), "code": lm.code,
                "npcs": list(names.npc_names(zone)),
                "origin_node": origin.get_name(), "building_type": lm.building_type,
                "x": round(lm.pos[0] + dx, 2), "y": round(lm.pos[1] + dy, 2),
                "nx": round(nx, 4), "ny": round(ny, 4),
            })
    return doors


# Distances to try when stepping out of a doorway, nearest-to-DOOR_STANDOFF
# first.  A fixed standoff is wrong at both ends: the playground's Bank and
# Toon Hall sit back behind a step, so 4 units still lands on the building.
_STANDOFFS = (4.0, 5.0, 3.0, 6.0, 7.0, 2.5, 8.0, 9.0, 10.0)

# How far INSIDE the region an approach should sit, as a preference over a
# nearer one.  ``shapely.contains`` and the mask the bot steers on are not the
# same test: ``WalkableRegion`` rasterises at ``DEFAULT_CELL`` 1.0 and asks the
# CELL, so a point a hundredth of a unit inside a polygon edge is contained
# here and blocked there -- which is how The Brrrgh's Pet Shop shipped an
# approach that ``validate_world`` passed and ``FlowField`` called unreachable.
# One cell, because that is the resolution the answer will be re-asked at.
APPROACH_MARGIN = 1.0


# How far an anchor may be from a component and still be counted as ON it.
# A door origin sits on the façade and a tunnel mouth on the region's own edge,
# so neither is reliably INSIDE anything; ``DOOR_STANDOFF`` is the distance the
# pipeline already calls "in front of this doorway".
ANCHOR_SNAP = DOOR_STANDOFF


def main_body(region, anchors=()):
    """The walkable component the zone's own entrances are on.

    A region has dozens of components: the street, plus every scrap of pavement
    the barrier subtraction pinched off behind a wall.  A door whose approach
    lands in one of those scraps is walkable and unreachable at once, which is
    the worst of both -- ``FieldFollower`` builds a field that never reaches it
    and the leg silently falls back to the graph planner (or, with no graph
    node, fails).

    **AREA IS A PROXY FOR THAT AND IT HOLDS ONLY WHILE A ZONE'S GROUND IS ONE
    SLAB** (2026-08-09).  Donald's Dock's ground IS one slab --
    ``donalds_dock/donalds_dock_floor_collisions`` fans 46 triangles out to
    every corner of the map, and it is the topmost floor at all of them -- so
    the moment anything cuts it, the biggest piece is whichever lump of terrain
    happens to be biggest, and that need not be the playground.  Measured on
    the intermediate build where :func:`is_camera_wall_kept` was in and the
    shoreline rule was not: the largest component was **17,089** square units
    of terrain outside the fence holding **0** of that zone's 4,089 recorded
    poses, against the 4,124 square units of playground holding **2,142**.
    Area picked the phantom.

    So the pick is EVIDENCE: each anchor -- a tunnel approach, a door's own
    outward standoff -- votes for the component nearest it (within
    :data:`ANCHOR_SNAP`, because a door origin is on the façade and a tunnel
    mouth is on the region's edge, so neither is reliably inside anything), and
    the component with the most votes wins.  Ties, and a zone whose anchors
    reach nothing, fall back to area: the four Cog HQ courtyards and the golf
    hub ship no doors at all, and two of them ship no tunnel either, so there
    is nothing to vote with and largest is the only answer left.

    **As shipped it is a GUARD, not a fix, and that is the honest reading**:
    over all 31 extracted zones -- every street, every playground, both hubs
    and all five Cog HQ zones -- the vote picks the SAME polygon as
    ``max(area)``, both before the fences went back and after.  What it is for
    is the state in between, which was one bad interaction away and which area
    could not have survived.

    Note what this is NOT: shapely components are not the connectivity the bot
    steers by.  ``WalkableRegion`` rasterises at 1 unit and ``FlowField``
    floods that raster, so two components a hair apart are one place to the
    follower -- which is why Donald's Dock survives being shattered into 52
    components with ``evaluate_field_nav`` still at 32/32.  This function
    answers "which component is the zone about", for the approach preference
    and the pocket diagnostics, and nothing more.
    """
    parts = list(getattr(region, "geoms", [region]))
    if not parts:
        return region
    votes = collections.Counter()
    for point in anchors:
        p = Point(point)
        best, best_d = None, ANCHOR_SNAP
        for i, part in enumerate(parts):
            d = part.distance(p)
            if d < best_d:
                best, best_d = i, d
        if best is not None:
            votes[best] += 1
    if votes:
        top = max(votes.values())
        winners = [parts[i] for i, v in votes.items() if v == top]
        return max(winners, key=lambda g: g.area)
    return max(parts, key=lambda g: g.area)


def body_anchors(doors, tunnels):
    """Points that say where a zone's traffic is: see :func:`main_body`.

    A door contributes its NOMINAL outward standoff rather than its resolved
    approach, because the resolve is what this feeds and running it twice is
    not free of consequence -- ``resolve_approaches`` FLIPS ``nx``/``ny`` on a
    mirrored door, so a second pass over the same dicts flips it back.
    """
    out = [tuple(t["approach"]) for t in tunnels]
    out += [(d["x"] + d["nx"] * DOOR_STANDOFF, d["y"] + d["ny"] * DOOR_STANDOFF)
            for d in doors]
    return out


def resolve_approaches(doors, region, body=None, verbose=True):
    """Give each door a point in front of it that is actually walkable.

    Searches outward along the normal, then inward in case the building's local
    frame is mirrored.  A door with no walkable approach keeps its nominal
    point and is FLAGGED rather than dropped -- a door the region cannot reach
    is a finding about the region, and silently discarding it would hide
    exactly the buildings worth looking at.

    **Within a direction, a standoff on the zone's main body beats a nearer one
    in a pocket** -- and only within: preferring the main body across the sign
    flip would answer "the front of this building is walled off" with a point
    round the BACK.  Measured over all five extracted zones this moves exactly
    one door, Toon Hall's, from a 77-square-unit porch (unreachable from
    anywhere, so a visit there resolved and could not be driven) out to a
    10-unit standoff on the playground proper.  The two gag shops also sit in
    pockets and are deliberately left where they are: no OUTWARD standoff
    reaches the main body, their pockets are connected at raster resolution
    (which is what the follower actually uses), and the Toontown Central one is
    the live-tested gag-shop detour.

    **The inward search REPORTS itself** (2026-08-08).  Flipping the normal is
    the right answer for a mirrored model and the wrong one for a façade the
    region has fenced off by mistake -- there it answers "the front of this
    building is walled in" with a point BEHIND the door, four units the wrong
    side of the doorway -- and the two cases are indistinguishable from inside
    this function.  It used to do it in silence; ``approach_mirrored`` records
    it and the NOTE below prints it, exactly as the pocketed case already does.

    **And within a direction, a standoff clear of the edge beats a nearer one**
    -- see :data:`APPROACH_MARGIN`.  Also a preference and not a filter, for
    the same reason the main-body rule is.

    Every zone flips exactly one door and it is the same building each time:
    Toon HQ, ``door_origin_0``.  **That flip is CORRECT and the recordings say
    so**, which is worth knowing before anyone "fixes" it.  ``hqTT`` has two
    doorways 18 units apart on the same diagonal FACING OPPOSITE WAYS, while a
    landmark has one heading and :func:`door_origins` hands both doors the same
    outward normal -- so door 0's nominal normal points through the building at
    door 1.  Along that axis, distinct recorded Toontown Central poses run 191
    at the flipped standoff, 234 two units out and 88 one unit out, against
    **0 or 1 per unit** across the whole 20 units on the nominal-outward side.
    The obvious per-door discriminator is a trap: ``door_origin_0`` carries its
    own node heading of 180 degrees, which predicts the flip exactly -- and so
    does the Toontown Central GAG SHOP's single ``door_origin``, whose
    unflipped approach is the live-tested one.  Two data points, contradictory;
    not enough to change the rule on.
    """
    body = body if body is not None else main_body(region)
    pocketed = []
    mirrored = []
    for d in doors:
        # A doorway's own throat is not the neighbour's doormat.  ``_STANDOFFS``
        # reaches 10 units and Donald's Dock's two Toon HQ doorways are 10.3
        # apart, so door 0's furthest standoff landed **0.33 units from door
        # 1's origin** -- inside the hole ``door_throats`` had just opened for
        # door 1 -- and nominal-first duly took it, moving that approach 14
        # units onto the far side of the building.  Nothing about that is
        # specific to Donald's Dock: a standoff sitting in another doorway is
        # wrong wherever it happens, and it was only unreachable before
        # because the neighbour's doorway was sealed.
        others = [o for o in doors if o is not d]
        for sign in (1.0, -1.0):
            walkable = [
                (dist, (d["x"] + d["nx"] * dist * sign,
                        d["y"] + d["ny"] * dist * sign))
                for dist in _STANDOFFS
                if region.contains(Point((d["x"] + d["nx"] * dist * sign,
                                          d["y"] + d["ny"] * dist * sign)))
            ]
            walkable = [
                (dist, p) for dist, p in walkable
                if all(math.dist(p, (o["x"], o["y"])) > DOOR_THROAT_RADIUS
                       for o in others)
            ]
            if not walkable:
                continue
            # A PREFERENCE with a fallback, never a filter: a door whose only
            # standoff hugs an edge is still a door, and dropping it would
            # trade a bad approach for no approach.
            #
            # **And when NOTHING clears the margin, the fallback is ordered by
            # it rather than by distance** (2026-08-08).  The nearest-first
            # order is right among equals and arbitrary among a set that all
            # hug the edge: Pajama Place's Toon HQ ``door_origin_0`` took its
            # 3.0-unit standoff, which ``shapely.contains`` accepts and the
            # 1-unit raster the bot steers on refuses -- the exact disagreement
            # APPROACH_MARGIN exists for -- while the 2.5 in the same list sits
            # a whole cell inside.  Sorting the fallback by how far inside it
            # is picks that one.  Measured over all 561 doors in the thirty
            # extracted zones it moves **5**, every one from a 3.0 standoff to
            # the 2.5 beside it (0.5 units) and every one in a zone extracted
            # for the cross-hood walk: Donald's Dock and Donald's Dreamland's
            # Gag Shops, and the Toon HQs of Donald's Dreamland, Lullaby Lane
            # and Pajama Place.  Nothing in Toontown Central or on its three
            # streets moves at all, because every door there has at least one
            # standoff that clears the margin outright.
            clear = [pair for pair in walkable
                     if Point(pair[1]).distance(region.boundary) >= APPROACH_MARGIN]
            pool = clear or sorted(
                walkable,
                key=lambda pair: -Point(pair[1]).distance(region.boundary))
            on_body = [pair for pair in pool if body.contains(Point(pair[1]))]
            dist, cand = (on_body or pool)[0]
            # NOMINAL-FIRST, and it is not merely an ordering: it means
            # "prefer OUTWARD, always".  Tried and reverted 2026-08-08 --
            # picking the nearer standoff across the two directions moved **89**
            # doors, every street one of them, onto a 2.5-unit standoff INSIDE
            # the building.  A building is not solid in this region: its floor
            # polygons are walkable and only the façade line is subtracted, so
            # the first point past the wall's buffer is always closer than the
            # doormat.  The inward search is a LAST RESORT and the loop breaking
            # on the first direction that answers is what makes it one.
            found = (cand, sign, dist, bool(on_body))
            break
        if found:
            (cand, sign, dist, on_body) = found
            if sign < 0:
                d["nx"], d["ny"] = -d["nx"], -d["ny"]
            d["approach"] = [round(cand[0], 2), round(cand[1], 2)]
            d["standoff"] = dist
            d["approach_walkable"] = True
            d["approach_on_main_body"] = on_body
            d["approach_mirrored"] = sign < 0
            if not on_body:
                pocketed.append(d)
            if sign < 0:
                mirrored.append(d)
        else:
            d["approach"] = [round(d["x"] + d["nx"] * DOOR_STANDOFF, 2),
                             round(d["y"] + d["ny"] * DOOR_STANDOFF, 2)]
            d["standoff"] = DOOR_STANDOFF
            d["approach_walkable"] = False
            d["approach_on_main_body"] = False
            d["approach_mirrored"] = False
    if verbose and pocketed:
        print(f"    NOTE {len(pocketed)} door approach(es) in a walled-off "
              f"pocket rather than on the main walkable body: "
              f"{[(d['building'] or d['code'])[:24] for d in pocketed]}")
    if verbose and mirrored:
        print(f"    NOTE {len(mirrored)} door(s) had NO walkable outward "
              f"standoff, so the normal was FLIPPED and the approach sits on "
              f"the far side of the doorway -- right for a mirrored model, "
              f"wrong for a façade the region has fenced off by mistake: "
              f"{[((d['building'] or d['code'])[:24], d['origin_node']) for d in mirrored]}")
    return doors


# Props whose collision does something the bot cannot handle: walking onto one
# opens a UI or changes zone, and either way the F1 panel goes and the run is
# lost until a watchdog fires.  The DNA NAMES them, which is the whole point --
# the alternative is hand-placed circles that go stale and miss instances (the
# graph knew ONE TTC fishing spot; the DNA has four).
#
# Radius is generous on purpose: the trigger fires anywhere on the boards or
# the gate, and the cost is a few square metres of playground the toon has no
# other reason to occupy.  NOT a z question -- the dock is raised and the party
# gate sits at z 2.6; height identifies neither.
#
# Matched by PREFIX, and that is not tidiness (2026-08-08).  A dock board's
# code carries the hood: Toontown Central, Donald's Dock, Daisy Gardens and
# Minnie's Melodyland ship ``fishing_spot``, The Brrrgh ships
# ``fishing_spot_BR`` and Donald's Dreamland ``fishing_spot_DL``, and four of
# the six playgrounds add three or four ``fishing_spot_extra*`` boards on top.
# The exact-match table knew one spelling of six, so every ``_extra`` board and
# both hood-suffixed sets were unguarded -- including four already sitting in
# ``data/world/donaldsdock.json``, in a zone this repo has extracted since
# 2026-08-06.
HAZARD_PROPS = {
    "fishing_spot": ("fishing", 14.0),
    "prop_party_gate": ("party_gate", 16.0),
}


def hazard_spec(code):
    """``(kind, radius)`` for a prop code, or None.  Longest prefix wins."""
    if not code:
        return None
    for prefix in sorted(HAZARD_PROPS, key=len, reverse=True):
        if code.startswith(prefix):
            return HAZARD_PROPS[prefix]
    return None


def extract_hazards(scene):
    """Named props the router must treat as solid."""
    out = []
    for code, _name, pos, _hpr, _zone in scene.props:
        spec = hazard_spec(code)
        if spec is None:
            continue
        kind, radius = spec
        out.append({"kind": kind, "code": code,
                    "x": round(float(pos[0]), 2), "y": round(float(pos[1]), 2),
                    "r": radius})
    return out


# The fisherman's DCS node, by NAME.  One per playground, in all six, and it is
# the only thing in the scene that says where the toon has to stand to sell a
# bucket.  ``npc_fisherman_april_toons_origin`` (Donald's Dock) is a seasonal
# event NPC and is deliberately NOT matched: the key is the exact name.
FISHERMAN_ORIGIN = "npc_fisherman_origin_0"


def extract_fishing(scene, region=None):
    """The pond: where to cast from, and who buys the bucket.

    The docks are already extracted as HAZARDS -- things to steer around -- and
    that is a different question from where to STAND, which until now only the
    hand graph could answer, and only for Toontown Central.  Both come out of
    the same props, so this reads them a second time under the other question
    rather than inventing a source.

    **The prop's own origin IS the fished-from pose, and it needed no
    derivation.**  Toontown Central's hand-graphed ``fishing-pod-1`` sits at
    (-77.5, 47.0), its ``fishing_spot`` prop at (-77.52, 46.98), and FM-54
    records a live run fishing from exactly (-77.52, 46.98) for 948 and then
    7761 consecutive ticks.  So the board is the point, to 0.02 units, and the
    2.5-unit arrival radius the leg drives with is measured against it.

    **Determinism, not choice.**  Any board fishes the same pond, so which one
    does not matter -- but it must be the SAME one every run, or a re-extraction
    silently moves the destination.  Sorted by ``(x, y)``, which is a property
    of the world rather than of the file's element order.
    """
    docks = []
    fisherman = None
    for code, name, pos, heading, _zone in scene.props:
        point = [round(float(pos[0]), 2), round(float(pos[1]), 2)]
        if code and code.startswith("fishing_spot"):
            docks.append({"code": code, "x": point[0], "y": point[1]})
        elif name == FISHERMAN_ORIGIN:
            fisherman = {"node": name, "x": point[0], "y": point[1],
                         "heading": round(float(heading), 2)}
    docks.sort(key=lambda d: (d["x"], d["y"]))
    if region is not None:
        for spot in docks:
            spot["walkable"] = bool(region.contains(Point((spot["x"], spot["y"]))))
        if fisherman is not None:
            fisherman["walkable"] = bool(
                region.contains(Point((fisherman["x"], fisherman["y"]))))
    return {"docks": docks, "fisherman": fisherman}


def extract_tunnels(scene, resolver, region):
    """Tunnel mouths.

    ``linktunnel_<hood>_<zone>`` names the destination outright.  The prop's
    own ``pos`` is the MODEL origin, which for the playground tunnels sits
    ~110 units from anywhere a toon can stand; the mouth is the model's
    ``tunnel_origin`` node, and its transform lands within ~5 units of every
    hand-graphed tunnel node.  ``prop_GS_tunnel`` has no such node and falls
    back to the centre of its ``sign_front`` geometry.
    """
    out = []
    for tun in scene.tunnels:
        node = resolver.node(tun.code)
        local = None
        if node is not None:
            origin = node.find("**/tunnel_origin")
            if origin is not None and not origin.is_empty():
                p = origin.get_pos(node)
                local = (p[0], p[1])
            else:
                for cand in ("sign_front", "safe_zone_entrance_front",
                             "neighborhood_tunnel_front"):
                    found = node.find("**/" + cand)
                    if found is None or found.is_empty():
                        continue
                    bounds = found.get_tight_bounds(node)
                    if bounds:
                        local = ((bounds[0][0] + bounds[1][0]) / 2,
                                 (bounds[0][1] + bounds[1][1]) / 2)
                        break
        if local is None:
            print(f"    tunnel {tun.name}: no mouth node, using prop origin")
            local = (0.0, 0.0)
        dx, dy = ttr_dna.rotate(local[0], local[1], tun.heading)
        mx, my = tun.pos[0] + dx, tun.pos[1] + dy
        # ``tunnel_origin`` is the mouth PLANE -- the boundary between the
        # zone's ground and the tunnel's own -- so it lands on the region's
        # edge rather than inside it, and `contains` is false by a hair.  A
        # navigation target has to be somewhere the toon can stand, so step
        # back along the tunnel axis until it is.
        # ``APPROACH_MARGIN`` applies here for the reason it applies to a door
        # (:func:`resolve_approaches`), and Pajama Place's Cashbot HQ mouth is
        # the case that found it: the nearest contained step back was 4.0 units
        # and sat a hundredth of a unit inside the polygon edge, which
        # ``shapely`` accepts and the 1-unit raster ``WalkableRegion`` steers on
        # refuses -- so the extraction shipped a tunnel approach the field
        # could not be seeded at.  A preference with a fallback ordered by the
        # same measure, exactly as a door's is.  Measured over all 58 extracted
        # tunnels it moves **3**, by 0.5 to 1.0 units, and all three are the Cog
        # HQ mouths (Oak Street, Pajama Place, Polar Place) -- nothing in
        # Toontown Central, on its streets, or on any route between hoods.
        ax, ay = ttr_dna.rotate(0.0, -1.0, tun.heading)
        stand = (mx, my)
        if not region.contains(Point(stand)):
            for sign in (1.0, -1.0):
                walkable = [
                    (mx + ax * dist * sign, my + ay * dist * sign)
                    for dist in _STANDOFFS
                    if region.contains(
                        Point((mx + ax * dist * sign, my + ay * dist * sign)))
                ]
                if not walkable:
                    continue
                clear = [p for p in walkable
                         if Point(p).distance(region.boundary) >= APPROACH_MARGIN]
                stand = (clear or sorted(
                    walkable,
                    key=lambda p: -Point(p).distance(region.boundary)))[0]
                break
        out.append({
            "name": tun.name, "code": tun.code, "dest_hood": tun.dest_hood,
            "dest_zone": tun.dest_zone, "heading": round(tun.heading, 2),
            "x": round(mx, 2), "y": round(my, 2),
            "approach": [round(stand[0], 2), round(stand[1], 2)],
            "approach_walkable": bool(region.contains(Point(stand))),
        })
    return out


def destination_key(tunnel):
    """Where a tunnel goes, as a key -- derived, never inherited.

    ``linktunnel_tt_2226`` names hood ``tt`` and zone 2226, and 2226's branch
    is 2200, which this extractor writes as ``loopylane``.  A destination in a
    zone nothing has extracted has no such key and falls back to
    ``<hood>_<branch>`` -- ``dd_1100``.

    NOT the bare hood abbreviation, which is what the hand graphs happen to
    call those tunnels and was the first thing tried: Donald's Dock's
    playground has three street tunnels (1101, 1225, 1301) and they would all
    have come out ``dd``, which collapses three destinations into one the
    moment anything looks a tunnel up by name.  The branch keeps them apart and
    costs nothing, since a hand-graphed tunnel keeps its own label anyway.
    """
    zone = tunnel.get("dest_zone", -1)
    hood = (tunnel.get("dest_hood") or "").lower()
    if isinstance(zone, int) and zone >= 0:
        branch = zone - zone % 100
        return ZONE_KEYS.get(branch) or (f"{hood}_{branch}" if hood else None)
    return hood or None


def label_tunnels(tunnels, graph_key):
    """Give every tunnel a ``dest_key``, and a ``label`` the graphs still know.

    The destination has always been free -- ``linktunnel_tt_2226`` says so
    outright -- but the NAME downstream keys on (``street_playgrounds``,
    ``shuttle_labels``, ``_return_leg``, ``_target_point``) was inherited from
    the nearest hand-graphed tunnel node, so a zone with no hand graph got
    ``label=None`` and could not be routed to at all.

    Both are now written, and they are different questions:

    * ``dest_key`` is derived from the DNA and is always present.  It is what a
      newly extracted zone routes on.
    * ``label`` is what THIS repo's graphs call the tunnel, which is
      inconsistent by history -- Silly Street labels the way home ``ttc``,
      Loopy Lane labels the same tunnel ``ttc-tunnel`` -- so it is still
      inherited by position where a hand graph exists.  Renaming those is a
      graph migration, not this change; falling back to ``dest_key`` where no
      graph exists is what makes the migration unnecessary for new zones.
    """
    for tun in tunnels:
        tun["dest_key"] = destination_key(tun)
    try:
        graphs = json.loads((DATA / "graphs.json").read_text())
    except Exception:
        graphs = {}
    nodes = [n for n in graphs.get(graph_key, {}).get("nodes", [])
             if n.get("type") == "tunnel"]
    for tun in tunnels:
        best, best_d = None, 1e9
        for n in nodes:
            d = math.hypot(tun["x"] - n["x"], tun["y"] - n["y"])
            if d < best_d:
                best, best_d = n, d
        inherited = best.get("label") if (best and best_d <= 20.0) else None
        tun["label"] = inherited or tun["dest_key"]
        tun["graph_node_distance"] = round(best_d, 2) if best else None


# --------------------------------------------------------------------------
# serialisation
# --------------------------------------------------------------------------


def region_to_json(region, precision=2):
    polys = []
    for g in getattr(region, "geoms", [region]):
        if g.geom_type != "Polygon":
            continue
        polys.append({
            "exterior": [[round(x, precision), round(y, precision)]
                         for x, y in g.exterior.coords],
            "holes": [[[round(x, precision), round(y, precision)] for x, y in r.coords]
                      for r in g.interiors],
        })
    return polys


def extract_zone(spec, resolver, scene, verbose=True, names=None):
    # The declared zone is what ``ZONE_KEYS`` turns a tunnel's destination into,
    # so a wrong one silently mislabels every tunnel that points here.
    if spec.get("zone") is not None and spec["zone"] != scene.zone:
        raise ValueError(f"{spec['key']}: ZONES says zone {spec['zone']} but "
                         f"{os.path.basename(scene.path)} is zone {scene.zone}")
    if verbose:
        print(f"  {spec['key']}: {len(scene.streets)} street tiles, "
              f"{len(scene.landmarks)} landmarks, {len(scene.flats)} flats, "
              f"{len(scene.props)} props, {len(scene.tunnels)} tunnels")
    # Doors FIRST: the region has to know where the doorways are, because a
    # building's own barriers must not seal them (``door_throats``).  Nothing
    # in ``door_origins`` needs the region -- it is geometry and the names
    # table -- so this is a reordering and not a new dependency.
    doors = door_origins(scene, resolver, names)
    ground, barrier, obstacles, floors, throats, wet = build_region(
        scene, spec, resolver, doors=doors, verbose=verbose)

    seeds = [Point(x, y) for (kind, x, y, _z, _b) in scene.suit_points.values()
             if kind == "STREET_POINT"]
    seeds += [Point(t.pos[0], t.pos[1]) for t in scene.tunnels]
    seeds += [Point(d["x"], d["y"]) for d in doors]
    region = keep_reachable(ground, barrier, seeds, throats, verbose=verbose)
    region = region.simplify(0.01, preserve_topology=True)
    # BEFORE anything reads the region, and before it is written: everything
    # downstream -- the body, the approaches, the tunnel step-back, the mask
    # the bot steers on -- asks questions this file cannot answer at a finer
    # resolution than it ships at.
    region = snap_to_grid(region, verbose=verbose)
    region = drop_subcell_holes(region, verbose=verbose)

    # TUNNELS BEFORE THE BODY, and the body before the approaches.  A tunnel
    # approach is the one anchor already stepped onto walkable ground, so it is
    # the strongest vote :func:`main_body` has -- and ``extract_tunnels`` needs
    # only the region, so this is a reordering and not a new dependency.
    tunnels = extract_tunnels(scene, resolver, region)
    body = main_body(region, body_anchors(doors, tunnels))
    resolve_approaches(doors, region, body, verbose=verbose)
    hazards = extract_hazards(scene)
    fishing = extract_fishing(scene, region)
    water = low_ground(floors, region)
    label_tunnels(tunnels, spec["key"])

    payload = {
        "key": spec["key"],
        # The zone's HUMAN name, and it is not decoration: it is the one place
        # the key<->display-name join is written down, so ``ttbot.world_index``
        # can derive every "which playgrounds are there" table from committed
        # data instead of four hand-listed copies of ``{"Toontown Central":
        # "ttc"}`` (docs/CROSS_TOONTOWN.md §2).  For a playground or a street it
        # must be the string ``task_vocab`` uses VERBATIM, because that is the
        # closed vocabulary the Shticker book's "You are in:" box is read
        # against -- a test asserts it.
        "name": spec.get("name") or spec["key"],
        "zone": scene.zone,
        "kind": spec["kind"],
        "hood": spec["hood"],
        "source": {"dna": os.path.basename(scene.path), "tool": "tools/extract_world.py",
                   "toon_radius": TOON_RADIUS, "door_standoff": DOOR_STANDOFF,
                   "water_z": WATER_Z, "water_margin": WATER_MARGIN,
                   "names": (names or building_names.load()).source.get("fetched", "")},
        "bounds": [round(v, 2) for v in region.bounds],
        "area": round(region.area, 1),
        "walkable": region_to_json(region),
        # The named water this zone's region has been CUT AROUND -- the harbour
        # and the ponds, already absent from ``walkable``.  Emitted so a
        # validator, the map column and a human reading the file can see what
        # was removed and why the shore stops where it does; nothing on the
        # driving path needs it, because the hole IS the answer.
        "water": region_to_json(wet) if wet is not None else [],
        # Ground still IN the region whose top surface is below ``water_z``.
        # It used to be every pond; since the named cut it is the leftover --
        # Toontown Central's and Acorn Acres' terrain-baked ponds, which no
        # DNA node names (``WATER_UNNAMED``).  Still nothing consumes it.
        "low_ground": [dict(depth=round(depth, 2), **poly)
                       for depth, part in water
                       for poly in region_to_json(part)],
        "doors": doors,
        "tunnels": tunnels,
        "hazards": hazards,
        # The same boards again, under the other question: a dock is a hazard
        # to steer around AND the one place a fishing task can be done from.
        # ``task_resolver`` reads this when the hand graph has no ``fishing*``
        # label, which is every playground but Toontown Central.
        "fishing": fishing,
        "obstacles": [
            {"kind": o["kind"],
             **({"a": [round(o["a"][0], 2), round(o["a"][1], 2)],
                 "b": [round(o["b"][0], 2), round(o["b"][1], 2)]} if o["kind"] == "capsule"
                else {"c": [round(o["c"][0], 2), round(o["c"][1], 2)]}),
             "r": round(o["r"], 2)}
            for o in obstacles],
        "battle_cells": [{"x": round(x, 2), "y": round(y, 2), "w": w, "h": h}
                         for (x, y, w, h, _z) in scene.battle_cells],
    }
    if verbose:
        print(f"    walkable area {region.area:,.0f}  doors {len(doors)}  "
              f"tunnels {len(tunnels)}  obstacles {len(obstacles)}  "
              f"battle cells {len(scene.battle_cells)}")
        if fishing["docks"] or fishing["fisherman"]:
            fm = fishing["fisherman"]
            unwalkable = [d for d in fishing["docks"] if not d.get("walkable")]
            print(f"    fishing: {len(fishing['docks'])} dock board(s), "
                  f"first {fishing['docks'][0] if fishing['docks'] else None}; "
                  f"fisherman {fm and (fm['x'], fm['y'])}"
                  + (f"; {len(unwalkable)} board(s) off the walkable region"
                     if unwalkable else ""))
            if fishing["docks"] and not fm:
                print("    NOTE this zone has dock boards and no "
                      f"{FISHERMAN_ORIGIN!r} -- nothing can sell a bucket here")
        if water:
            print(f"    low ground (z < {WATER_Z}): {len(water)} pool(s), "
                  f"{sum(p.area for _d, p in water):,.0f} sq units, "
                  f"deepest {min(d for d, _p in water):.2f}")
        bad = [d for d in doors if not d["approach_walkable"]]
        if bad:
            print(f"    NOTE {len(bad)} door approach point(s) not on walkable ground: "
                  f"{[(d['building'] or d['code'])[:24] for d in bad]}")
        # An unnamed door is expected, not a failure -- but an unnamed door with
        # an NPC behind it would be a task the bot could never route, so the two
        # are counted apart.
        unnamed = [d for d in doors if not d["building"]]
        peopled = [d for d in unnamed if d["npcs"]]
        print(f"    named {len(doors) - len(unnamed)}/{len(doors)} doors"
              + (f"; {len(unnamed)} unnamed" if unnamed else "")
              + (f", of which {len(peopled)} HAVE an NPC -- these need a name "
                 f"from somewhere: {[d['block'] for d in peopled]}" if peopled else ""))
        off = [t for t in tunnels if not body.contains(Point(t["approach"]))]
        if off:
            print(f"    NOTE {len(off)} tunnel approach(es) off the main "
                  f"walkable body: {[t.get('label') or t['name'] for t in off]}")
        for t in tunnels:
            print(f"    tunnel -> {t['dest_hood']}/{t['dest_zone']} at "
                  f"({t['x']}, {t['y']}) dest_key={t.get('dest_key')} "
                  f"label={t.get('label')} "
                  f"graph_delta={t.get('graph_node_distance')}")
    return payload


# --------------------------------------------------------------------------
# Interiors
# --------------------------------------------------------------------------

# Step sizes tried when walking a named origin onto walkable ground, nearest
# first.  Half a unit, because the answers are small: a door origin sits ON the
# wall plane, so the toon radius alone puts the nearest standable point ~1.2
# units inside, and every shipped one lands at 1.5.
_INTERIOR_STEPS = tuple(x / 2.0 for x in range(1, 41))


def model_origins(node) -> dict:
    """``{name: ((x, y, z), heading)}`` for every ``*origin*`` node.

    ``find_all_matches`` returns the same node under more than one path, so the
    first hit for a name wins -- they are the same transform, and letting the
    duplicate through would make ``npc_origin_0`` look like two NPCs.
    """
    out: dict[str, tuple] = {}
    for match in node.find_all_matches("**/*origin*"):
        pos, hpr = match.get_pos(node), match.get_hpr(node)
        out.setdefault(match.get_name(),
                       ((pos[0], pos[1], pos[2]), float(hpr[0])))
    return out


def facing(heading: float) -> tuple[float, float]:
    """The direction a node with this heading points, as a unit vector.

    ``ttr_dna.rotate`` is the module's one rotation, and a Panda node's own
    forward is local +Y -- which is why ``door_origins`` above asks it for
    ``(0, -1)``: a landmark's FRONT is local -Y, the opposite end of the same
    axis.  An interior's ``door_origin`` faces the street the same way, so its
    facing is OUTWARD and the room is behind it.
    """
    return ttr_dna.rotate(0.0, 1.0, heading)


def interior_solids(node, toon_radius=TOON_RADIUS):
    """``(ground, blockers)`` for one interior model, in its own frame.

    No ``place()`` anywhere: the model's local frame IS the frame the F1 panel
    reads inside a building, so a placement would be inventing one.
    """
    floors, blockers = [], []
    for kind, payload in collision_solids(node, ignore=INTERIOR_OPEN_COLLISIONS):
        if kind == "floor":
            poly = _poly([(p[0], p[1]) for p in payload])
            if poly is not None:
                floors.append(poly)
        elif kind == "wall":
            distinct = sorted(set(payload))
            if len(distinct) >= 2:
                a, b = distinct[0], distinct[-1]
                blockers.append(LineString([(a[0], a[1]), (b[0], b[1])])
                                .buffer(toon_radius))
        elif kind == "sphere":
            centre, radius = payload
            blockers.append(Point(centre).buffer(radius + toon_radius))
        elif kind == "capsule":
            a, b, radius = payload
            blockers.append(LineString([a, b]).buffer(radius + toon_radius))
    if not floors:
        return None, None
    return unary_union(floors), (unary_union(blockers) if blockers else None)


def derived_spawn(door_pos, door_heading):
    """Where the toon lands coming through this door.  See ``SPAWN_INWARD``."""
    out = facing(door_heading)
    inward = (-out[0], -out[1])
    right = (inward[1], -inward[0])
    return (door_pos[0] + inward[0] * SPAWN_INWARD + right[0] * SPAWN_RIGHT,
            door_pos[1] + inward[1] * SPAWN_INWARD + right[1] * SPAWN_RIGHT)


def room_of(region, spawn):
    """The component the toon is standing in, seeded by its own spawn point.

    **NOT the largest component**, which is the street pipeline's rule
    (``main_body``) and is wrong here for five of the seven shipped shells.  An
    interior's walls trace the room's PERIMETER while its floor polygon runs on
    underneath and past them, so subtracting the walls leaves the room beside
    one or more slabs of floor from outside it -- and outside is bigger.
    ``toon_interior`` is 230.9 square units of room against a 268.1 offcut;
    Toon HQ is the only one where largest happens to be right.

    The spawn is the one point in an interior that is known to be standable
    without asking the geometry, because the game puts the toon there.
    """
    parts = list(getattr(region, "geoms", [region]))
    for part in parts:
        if part.contains(Point(spawn)):
            return part
    # Nothing contains it: fall back to the nearest component and let the
    # caller's own walkability report say so, rather than writing no region.
    return min(parts, key=lambda g: g.distance(Point(spawn))) if parts else region


def step_onto(room, start, direction):
    """``(point, distance)``: ``start``, or the first standable point along it.

    A named origin in an interior is where the ART is, which need not be
    somewhere the toon can be: a ``door_origin`` sits in the wall plane, and an
    ``npc_origin`` sits behind whatever the NPC serves from.  Walking forward
    along the node's own facing until the region accepts the point answers both
    with one rule, and its answers land within 1.2 units of the nodes somebody
    hand-placed by walking the toon there (0.47 / 1.02 / 0.42 / 1.23 for
    indoor0 / indoor1 / indoor2 / gagshop).

    **The NPC stand point is deliberately NOT offset from the NPC**, which was
    a decision and not an oversight -- ``distance`` comes out 0.0 whenever the
    toon can reach the origin itself, i.e. the target is the NPC.  That is how
    a toon talks to one, by walking into them, and the standoff that keeps it
    from trying to occupy the same square is the LEG's:
    ``INTERIOR_ARRIVAL_RADIUS`` is 2.5, which is where the hand-placed nodes
    sit anyway (Toon HQ's is 2.17 units off its officer).  So
    ``npc_interaction``'s timing sees the geometry it has always seen.
    """
    if room.contains(Point(start)):
        return (start[0], start[1]), 0.0
    for step in _INTERIOR_STEPS:
        cand = (start[0] + direction[0] * step, start[1] + direction[1] * step)
        if room.contains(Point(cand)):
            return cand, step
    return None, None


def extract_interior(spec, verbose=True):
    """One interior model -> the same payload shape a street writes.

    Same schema, so ``WalkableRegion.from_dict`` loads it with no special case
    and ``NavigationResources.region_for_leg`` starts using it the moment the
    file exists.  What is interior-specific rides in ``labels``.

    Two of the street pipeline's rules are deliberately NOT applied:

    * ``low_ground`` is not computed.  Toon HQ's floors run down to z = -5 in
      the sunken middle the officers stand in, and the waterline that separates
      a TTC pond from the road at -0.5 would call that whole room a lake.  The
      concept does not exist indoors: there is no water in any shipped shell.
    * ``main_body`` is not used -- see :func:`room_of`.
    """
    paths = [spec["model"]] + list(spec.get("also", ()))
    node = load_model(spec["model"])
    if node is None:
        raise ValueError(f"{spec['key']}: cannot load {spec['model']}")
    origins = model_origins(node)
    doors = sorted(n for n in origins if n.startswith("door_origin"))
    npcs = sorted(n for n in origins if n.startswith("npc_origin"))
    if not doors:
        raise ValueError(f"{spec['key']}: {spec['model']} has no door_origin")
    # A building with two doors (Toon HQ) is entered through the one the street
    # side of the visit walked into, which nothing offline knows -- but the
    # spawn is derived from a door, so the FIRST is used and the second is
    # recorded beside it.  Toon HQ's are 86 units apart inside; the hand graph's
    # exit doormat is 3.7 units from door_origin_0, which settles which.
    door_pos, door_heading = origins[doors[0]]
    spawn = derived_spawn(door_pos, door_heading)

    rooms, areas = [], []
    for path in paths:
        shell = load_model(path)
        if shell is None:
            raise ValueError(f"{spec['key']}: cannot load {path}")
        ground, blockers = interior_solids(shell)
        if ground is None:
            raise ValueError(f"{spec['key']}: {path} has no floor polygons")
        region = ground.difference(blockers) if blockers is not None else ground
        room = room_of(region, spawn)
        rooms.append(room)
        areas.append(room.area)
    room = rooms[0]
    for other in rooms[1:]:
        room = room.intersection(other)
    room = make_valid(room)
    # An intersection can leave slivers where two wall lines nearly coincide.
    parts = [p for p in getattr(room, "geoms", [room])
             if p.geom_type == "Polygon" and p.area >= MIN_FRAGMENT_AREA]
    if parts:
        room = max(parts, key=lambda g: g.area)
    room = room.simplify(0.01, preserve_topology=True)

    outward = facing(door_heading)
    inward = (-outward[0], -outward[1])
    exit_point, exit_step = step_onto(room, (door_pos[0], door_pos[1]), inward)
    stands = []
    for name in npcs:
        pos, heading = origins[name]
        stand, step = step_onto(room, (pos[0], pos[1]), facing(heading))
        stands.append({"node": name,
                       "origin": [round(pos[0], 2), round(pos[1], 2),
                                  round(pos[2], 2)],
                       "heading": round(heading, 2),
                       "stand": ([round(stand[0], 2), round(stand[1], 2)]
                                 if stand else None),
                       "standoff": step})

    labels = {}
    if exit_point is not None:
        labels[INTERIOR_EXIT_LABEL] = [round(exit_point[0], 2),
                                       round(exit_point[1], 2)]
    walkable_stands = [s for s in stands if s["stand"]]
    if walkable_stands:
        labels[INTERIOR_NPC_LABEL] = list(walkable_stands[0]["stand"])
    labels[INTERIOR_SPAWN_LABEL] = [round(spawn[0], 2), round(spawn[1], 2)]

    payload = {
        "key": spec["key"],
        "name": spec.get("name") or spec["key"],
        "zone": 0,          # an interior zone is per BUILDING, not per layout
        "kind": "interior",
        # Its own hood, so ``validate_world`` never forgives a pose for landing
        # in a sibling: every interior is drawn around the origin, so indoor0
        # and indoor1 overlap almost entirely and would explain each other's
        # every outlier.
        "hood": "interior:" + spec["key"],
        "source": {"model": spec["model"],
                   "shells": paths,
                   "tool": "tools/extract_world.py",
                   "toon_radius": TOON_RADIUS,
                   "spawn_inward": SPAWN_INWARD, "spawn_right": SPAWN_RIGHT},
        "bounds": [round(v, 2) for v in room.bounds],
        "area": round(room.area, 1),
        "walkable": region_to_json(room),
        # An interior has no pond, and its floors run to z -5 on purpose (Toon
        # HQ's sunken middle), which is why neither water reading is computed
        # here -- see the ``low_ground`` note in ``extract_interior``.
        "water": [],
        "low_ground": [],
        "doors": [],
        "tunnels": [],
        "hazards": [],
        "obstacles": [],
        "battle_cells": [],
        # What makes this an interior rather than an unusually small street.
        "labels": labels,
        "npcs": stands,
        "door_origins": [{"node": name,
                          "x": round(origins[name][0][0], 2),
                          "y": round(origins[name][0][1], 2),
                          "heading": round(origins[name][1], 2)}
                         for name in doors],
    }
    if verbose:
        shells = f" (intersected with {len(paths) - 1} sibling shell(s))" if len(paths) > 1 else ""
        print(f"  {spec['key']}: {os.path.basename(spec['model'])}{shells}")
        print(f"    room area {room.area:,.1f}"
              + (f" of {areas[0]:,.1f}" if len(paths) > 1 else "")
              + f"  bounds {payload['bounds']}")
        print(f"    exit  {labels.get(INTERIOR_EXIT_LABEL)} "
              f"({exit_step} units in from {doors[0]})")
        print(f"    npc   {labels.get(INTERIOR_NPC_LABEL)} "
              f"({len(walkable_stands)}/{len(stands)} NPC origin(s) reachable)")
        print(f"    spawn {labels[INTERIOR_SPAWN_LABEL]}")
        for missing in [s for s in stands if not s["stand"]]:
            print(f"    NOTE {missing['node']} has no standable point in front "
                  f"of it -- nothing can walk up to that NPC")
        if labels.get(INTERIOR_EXIT_LABEL) is None:
            print("    NOTE no standable point inside the door: the exit leg "
                  "cannot be driven on the field and will fall back")
    return payload


def claimed_interiors():
    """Interior keys some door NAMES, straight out of graphs.json.

    The same question ``graph_io.named_interiors`` answers for the bot, asked
    here so the spawn report can separate the pairs that MATTER from the pairs
    that cannot arise.  A named interior is never offered to the spawn matcher
    -- the door has already said which room it is -- so two named rooms sharing
    a spawn is a curiosity, while two UNNAMED ones sharing one is a layout the
    bot can never identify.
    """
    try:
        graphs = json.loads((DATA / "graphs.json").read_text())
    except (OSError, ValueError):
        return set()
    return {node["interior"]
            for entry in graphs.values() if isinstance(entry, dict)
            for node in entry.get("nodes", ()) if node.get("interior")}


def interior_spawn_report(payloads):
    """Print how far apart the derived spawns are -- the match_interior budget.

    ``indoor_visit.match_interior`` refuses a read whose runner-up is within
    ``DEFAULT_SPAWN_MARGIN`` (2.0), so the closest pair of spawns in the
    UNNAMED pool is what the whole identification has to fit inside.  It is a
    property of the game's doors rather than of this extractor, which is
    exactly why it is worth printing every run: a new shell that lands on top
    of an old one is a layout the bot can never identify, and that has to be
    loud rather than a silent mis-identification live.
    """
    spawns = {p["key"]: p["labels"][INTERIOR_SPAWN_LABEL] for p in payloads
              if p.get("labels", {}).get(INTERIOR_SPAWN_LABEL)}
    if len(spawns) < 2:
        return
    named = claimed_interiors()
    pairs = sorted(
        (math.dist(a, b), ka, kb)
        for ka, a in spawns.items() for kb, b in spawns.items() if ka < kb
    )
    unnamed = [row for row in pairs if row[1] not in named and row[2] not in named]
    print("  spawn separation (match_interior's margin has to fit inside this):")
    for gap, ka, kb in pairs[:SPAWN_REPORT_PAIRS]:
        tags = "".join(" (named)" if k in named else "" for k in (ka, kb))
        print(f"    {gap:6.2f} units  {ka} <-> {kb}{tags}")
    if unnamed:
        gap, ka, kb = unnamed[0]
        print(f"    closest UNNAMED pair -- the one that decides an NPC "
              f"building: {gap:.2f} units, {ka} <-> {kb}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ttr", help="Toontown Rewritten install directory")
    ap.add_argument("--zone", action="append", help="only this graph key (repeatable)")
    ap.add_argument("--plot", action="store_true", help="also write a PNG per zone")
    ap.add_argument("--out", default=str(WORLD_DIR))
    args = ap.parse_args(argv)

    mount(args.ttr)
    print(f"DNA cache: {DNA_CACHE}")
    ttr_dna.extract_dna(str(DNA_CACHE), args.ttr)

    os.makedirs(args.out, exist_ok=True)
    names = building_names.load()
    print(f"Building names: {names} ({names.source.get('origin', 'MISSING')})")
    resolvers: dict[str, CodeResolver] = {}
    written = []
    for spec in ZONES:
        if args.zone and spec["key"] not in args.zone:
            continue
        hood = spec["hood"]
        if hood not in resolvers:
            files = [str(DNA_CACHE / n) for n in ttr_dna.HOOD_STORAGE[hood]]
            resolvers[hood] = CodeResolver(ttr_dna.Storage(files))
        scene = ttr_dna.parse_scene(str(DNA_CACHE / spec["dna"]))
        payload = extract_zone(spec, resolvers[hood], scene, names=names)
        path = os.path.join(args.out, spec["key"] + ".json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        size = os.path.getsize(path) / 1024.0
        print(f"    -> {path} ({size:,.0f} KB)")
        written.append(path)

    # Interiors.  No DNA, no storage resolver and no names table -- a building's
    # inside is one model read in its own frame.
    interiors = []
    for spec in INTERIORS:
        if args.zone and spec["key"] not in args.zone:
            continue
        payload = extract_interior(spec)
        interiors.append(payload)
        if spec.get("hold"):
            # Extracted, reported, NOT written: the region disagrees with the
            # recordings, and a missing file is what keeps the leg on the hand
            # graph.  Removing any stale one matters as much as not writing --
            # a file left behind from before the hold would still be loaded.
            path = os.path.join(args.out, spec["key"] + ".json")
            if os.path.exists(path):
                os.remove(path)
                print(f"    removed stale {path}")
            print(f"    NOT WRITTEN -- {spec['hold']}")
            continue
        path = os.path.join(args.out, spec["key"] + ".json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        print(f"    -> {path} ({os.path.getsize(path) / 1024.0:,.1f} KB)")
        written.append(path)
    # Always over EVERY interior, not just the ones re-extracted this run: the
    # separation is a property of the set, and reporting it for a subset would
    # quietly stop covering the pair that matters.
    if interiors:
        for spec in INTERIORS:
            if any(p["key"] == spec["key"] for p in interiors):
                continue
            try:
                with open(os.path.join(args.out, spec["key"] + ".json"),
                          encoding="utf-8") as fh:
                    interiors.append(json.load(fh))
            except (OSError, ValueError):
                pass
        interior_spawn_report(interiors)

    if args.plot:
        from tools.plot_world import plot_all
        plot_all([spec["key"] for spec in ZONES + INTERIORS
                  if not args.zone or spec["key"] in args.zone], args.out)
    return written


if __name__ == "__main__":
    main()
