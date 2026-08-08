"""Read Toontown Rewritten's shipped world description: multifiles, DNA, storage.

OFFLINE ONLY.  Nothing under ``ttbot/`` may import this: it pulls in panda3d,
and the driving path's import order (torch before paddle, CLAUDE.md) is not
something to hand a third native library.  ``tools/extract_world.py`` runs
this once and commits plain JSON to ``data/world/``; the bot reads the JSON.

Three layers, and the middle one is the surprise:

* ``Multifile`` -- ``phase_*.mf`` is a Panda3D multifile.  Six-byte magic,
  little-endian index chain, subfile names XOR'd with 0xFF, payloads either
  stored or deflated.  Nothing is encrypted, so a ~40-line reader is enough
  and panda3d is not needed to LIST the archive.
* the DNA itself -- TTR ships it as **XML**, not the original compiled binary
  format, so a street is an ElementTree away.  Silly Street is
  ``phase_5/dna/toontown_central_2100.xml``.  Its coordinates are the same
  frame the F1 panel reports, so nothing here needs registering against a
  recording.
* ``Storage`` -- DNA refers to geometry by CODE (``street_40x40``,
  ``toon_landmark_TT_A3``); the ``storage*.xml`` files map code -> (model,
  node).  Reading that mapping wrong is quiet rather than loud, so see the
  ``Storage`` docstring before touching it.
"""

from __future__ import annotations

import glob
import math
import os
import struct
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field

DEFAULT_TTR = r"C:/Program Files (x86)/Toontown Rewritten"


def ttr_root(override: str | None = None) -> str:
    """Where the game is installed.  --ttr wins, then $TTR_ROOT, then the default."""
    return override or os.environ.get("TTR_ROOT") or DEFAULT_TTR


# --------------------------------------------------------------------------
# Multifile
# --------------------------------------------------------------------------


class Multifile:
    """Minimal reader for Panda3D ``.mf`` archives."""

    MAGIC = b"pmf\0\n\r"
    _COMPRESSED = 0x0008
    _ENCRYPTED = 0x0010

    def __init__(self, path: str):
        self.path = path
        self._f = open(path, "rb")
        if self._f.read(6) != self.MAGIC:
            raise ValueError(f"{path}: not a Panda3D multifile")
        self.major, self.minor, self.scale = struct.unpack("<HHI", self._f.read(8))
        if self.minor >= 1:
            (self.timestamp,) = struct.unpack("<I", self._f.read(4))
        self.subfiles: dict[str, tuple[int, int, int]] = {}
        self._read_index()

    def _read_index(self) -> None:
        f = self._f
        pos = f.tell()
        while True:
            f.seek(pos)
            (nxt,) = struct.unpack("<I", f.read(4))
            start, length, flags = struct.unpack("<IIH", f.read(10))
            if flags & (self._COMPRESSED | self._ENCRYPTED):
                f.read(4)  # uncompressed length; zlib does not need it
            if self.minor >= 1:
                f.read(4)  # timestamp
            (nlen,) = struct.unpack("<H", f.read(2))
            name = bytes(b ^ 0xFF for b in f.read(nlen)).decode("utf-8", "replace")
            self.subfiles[name] = (start * self.scale, length, flags)
            if nxt == 0:
                break
            pos = nxt * self.scale

    def read(self, name: str) -> bytes:
        start, length, flags = self.subfiles[name]
        if flags & self._ENCRYPTED:
            raise RuntimeError(f"{name}: encrypted subfile")
        self._f.seek(start)
        data = self._f.read(length)
        return zlib.decompress(data) if flags & self._COMPRESSED else data


def extract_dna(dest: str, ttr: str | None = None) -> list[str]:
    """Pull every ``dna/*.xml`` out of the phase multifiles into ``dest``."""
    os.makedirs(dest, exist_ok=True)
    written = []
    for mf_path in sorted(glob.glob(os.path.join(ttr_root(ttr), "phase_*.mf"))):
        mf = Multifile(mf_path)
        for name in mf.subfiles:
            if "/dna/" in name and name.endswith(".xml"):
                out = os.path.join(dest, os.path.basename(name))
                if not os.path.exists(out):
                    with open(out, "wb") as fh:
                        fh.write(mf.read(name))
                written.append(out)
    return written


# --------------------------------------------------------------------------
# Storage: DNA code -> model subtree
# --------------------------------------------------------------------------

# Which storage files apply to which neighbourhood.  Loading them all lets
# storage_BR clobber the TT entries for codes every hood shares
# (street_40x40 and friends), which silently swaps one hood's geometry for
# another's.
HOOD_STORAGE = {
    hood: [
        "storage.xml",
        "storage_town.xml",
        f"storage_{hood}.xml",
        f"storage_{hood}_town.xml",
        f"storage_{hood}_sz.xml",
    ]
    for hood in ("TT", "DD", "MM", "DG", "BR", "DL")
}


class Storage:
    """DNA code -> (model path, node name inside it).

    The ``node`` attribute is THREE-valued and the distinction is
    load-bearing: absent means "the node is named after the code itself", an
    explicit empty string means "the model root", and a name means that name.
    Collapsing absent and empty hands back the entire 66-module street
    library for every tile -- 277 collision polygons instead of 3 -- and the
    resulting walkable region still contains ~99% of recorded poses, so it
    reads as working right up until you look at the area.
    """

    def __init__(self, files):
        self.codes: dict[str, tuple[str, str | None]] = {}
        for path in files:
            if not os.path.exists(path):
                continue
            root = ET.parse(path).getroot()
            for model in root.iter("model"):
                mpath = model.get("path")
                for sn in model.iter("store_node"):
                    self.codes[sn.get("code")] = (mpath, sn.get("node"))

    def model_of(self, code: str) -> tuple[str, str | None] | None:
        return self.codes.get(code)


# --------------------------------------------------------------------------
# DNA scene
# --------------------------------------------------------------------------


def _xyz(elem, tag="pos"):
    child = elem.find(tag)
    if child is None:
        return (0.0, 0.0, 0.0)
    return (float(child.get("x", 0)), float(child.get("y", 0)), float(child.get("z", 0)))


def _heading(elem) -> float:
    """Heading degrees.  ``find`` returns a childless Element, which is FALSY --
    ``elem.find('nhpr') or elem.find('hpr')`` therefore silently reads every
    rotation as zero, which puts tunnels 110 units from where they are."""
    for tag in ("nhpr", "hpr"):
        child = elem.find(tag)
        if child is not None:
            return float(child.get("h", 0))
    return 0.0


def place(points, pos, heading):
    """Rotate module-local points by ``heading`` then translate by ``pos``."""
    a = math.radians(heading)
    ca, sa = math.cos(a), math.sin(a)
    return [(x * ca - y * sa + pos[0], x * sa + y * ca + pos[1]) for (x, y, *_z) in points]


def rotate(x, y, heading):
    a = math.radians(heading)
    ca, sa = math.cos(a), math.sin(a)
    return (x * ca - y * sa, x * sa + y * ca)


@dataclass
class Landmark:
    block: int
    code: str
    building_type: str
    pos: tuple
    heading: float
    # What the SIGN says -- artwork, slogan and all, and empty for the seven
    # cinemas whose name is painted into the texture.  It is NOT the building's
    # name; that comes from the block number via ``tools/building_names.py``.
    sign: str
    zone: int


@dataclass
class Tunnel:
    name: str            # linktunnel_tt_2132_DNARoot
    code: str            # prop_safe_zone_tunnel
    dest_hood: str       # tt / dg / mm / gs ...
    dest_zone: int       # 2132
    pos: tuple
    heading: float


@dataclass
class Scene:
    zone: int
    path: str
    suit_points: dict = field(default_factory=dict)
    suit_edges: list = field(default_factory=list)
    landmarks: list = field(default_factory=list)
    flats: list = field(default_factory=list)
    streets: list = field(default_factory=list)
    # ``(code, name, pos, heading, zone)`` -- see ``parse_scene`` for why the
    # name is carried.
    props: list = field(default_factory=list)
    tunnels: list = field(default_factory=list)
    battle_cells: list = field(default_factory=list)
    zones: set = field(default_factory=set)


def _block_of(dna_id):
    """The building BLOCK number out of a DNA element id, or -1.

    Any letter prefix, not just ``tb``: a street's buildings are
    ``tb1:toon_landmark_TT_A3`` but a playground's are
    ``sz18:toon_landmark_TT_library``, and the number means the same thing in
    both -- it is what ``DNAStorage.storeBlock`` is keyed on, and therefore the
    only join between a door and the building NAME the game prints on a task
    card (``tools/building_names.py``).  Reading ``sz`` as "no block" is why
    the whole Toontown Central playground -- Library, Bank, School House, Toon
    Hall, Clothing Shop, Pet Shop -- had no name and no route.
    """
    if not dna_id or ":" not in dna_id:
        return -1
    head = dna_id.split(":", 1)[0].lstrip("abcdefghijklmnopqrstuvwxyz")
    head = head.rstrip("abcdefghijklmnopqrstuvwxyz")
    return int(head) if head.isdigit() else -1


def _zone(value, default):
    """Zone attributes are sometimes decorated (``2000:safe_zone``)."""
    if value is None:
        return default
    head = str(value).split(":")[0]
    return int(head) if head.lstrip("-").isdigit() else default


def _sign_text(elem) -> str:
    """A landmark's sign, read top line first.

    Baselines carry their own vertical ``pos``, and the DNA does not store
    them in reading order -- taking them as they come turns "ALL SMILES /
    TOOTH REPAIR" into a shuffle.  Sorting by z descending recovers the sign
    a task card would quote.
    """
    sign = elem.find("sign")
    if sign is None:
        return ""
    lines = []
    for baseline in sign.iter("baseline"):
        text = baseline.find("text")
        if text is None or not (text.text or "").strip():
            continue
        lines.append((_xyz(baseline)[2], " ".join(text.text.split())))
    lines.sort(key=lambda item: -item[0])
    return " ".join(text for _z, text in lines)


def parse_scene(path: str) -> Scene:
    root = ET.parse(path).getroot()
    scene = Scene(zone=_zone(root.get("zone"), 0), path=path)

    for sp in root.iter("store_suit_point"):
        scene.suit_points[int(sp.get("id"))] = (
            sp.get("type"), float(sp.get("x")), float(sp.get("y")),
            float(sp.get("z")), int(sp.get("building", -1)),
        )

    def walk(node, zone):
        for child in node:
            tag = child.tag
            if tag == "visgroup":
                z = _zone(child.get("zone"), zone)
                scene.zones.add(z)
                walk(child, z)
            elif tag == "suit_edge":
                scene.suit_edges.append((int(child.get("a")), int(child.get("b"))))
            elif tag == "battle_cell":
                scene.battle_cells.append((
                    float(child.get("x")), float(child.get("y")),
                    float(child.get("width")), float(child.get("height")), zone))
            elif tag == "landmark_building":
                scene.landmarks.append(Landmark(
                    block=_block_of(child.get("id")), code=child.get("code"),
                    building_type=child.get("type", ""), pos=_xyz(child),
                    heading=_heading(child), sign=_sign_text(child), zone=zone))
            elif tag == "flat_building":
                scene.flats.append((_block_of(child.get("id")),
                                    float(child.get("width", 0)),
                                    _xyz(child), _heading(child), zone))
            elif tag == "street":
                scene.streets.append((child.get("code"), _xyz(child), _heading(child), zone))
            elif tag in ("prop", "anim_prop", "interactive_prop"):
                name = child.get("name") or ""
                if name.startswith("linktunnel"):
                    parts = name.split("_")
                    scene.tunnels.append(Tunnel(
                        name=name, code=child.get("code"), dest_hood=parts[1],
                        dest_zone=int(parts[2]) if parts[2].isdigit() else -1,
                        pos=_xyz(child), heading=_heading(child)))
                else:
                    # NAME as well as code.  Most props are identified by their
                    # code (``fishing_spot``, ``prop_party_gate``), but the one
                    # that says where a playground's fisherman STANDS is a bare
                    # ``DCS`` -- an empty transform node, no geometry, no code
                    # of its own -- and ``npc_fisherman_origin_0`` is the only
                    # thing that distinguishes it from every other DCS in the
                    # scene.  Dropping the name made that prop unfindable.
                    scene.props.append((child.get("code"), name, _xyz(child),
                                        _heading(child), zone))
            else:
                walk(child, zone)

    walk(root, scene.zone)
    scene.zones.add(scene.zone)
    return scene


def front_door_points(scene: Scene) -> dict[int, list[tuple[float, float]]]:
    """Building block -> the cog's FRONT_DOOR_POINT, a metre in front of the door."""
    out: dict[int, list[tuple[float, float]]] = {}
    for _pid, (kind, x, y, _z, block) in scene.suit_points.items():
        if kind == "FRONT_DOOR_POINT":
            out.setdefault(block, []).append((x, y))
    return out
