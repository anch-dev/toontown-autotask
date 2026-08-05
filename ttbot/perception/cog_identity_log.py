"""What the bot thinks each detected nametag *is*, and a log of the last few.

The YOLO nametag detector answers "there is a cog there"; it does not answer
"which cog". :class:`nametag_classifier.TTCNametagClassifier` answers the
second question by template-matching the rendered tag, and until now it only
ran when a NAMED homing target was armed — so the dashboard showed boxes and
threat numbers and never once said *Flunky*.

This module is the bookkeeping that lets the dashboard say it, without paying
the classifier's price every frame. Pure logic — no cv2 window, no game, no
model import — so it unit-tests with a fake ``classify`` callable.

Two jobs:

**Budgeting.** Classification costs ~2.3 ms per detection (measured
2026-07-27, CPU template match over the 10 TTC cogs), which at three visible
cogs is 7 ms of a ~33 ms tick — too much to spend every frame for a readout.
So detections are tracked frame to frame (same greedy IoU-then-distance
association the avoider uses on its own tracks) and a track is classified
only when the answer could actually change:

* it has never been classified, or
* the last attempt abstained and the tag has since grown by
  ``growth_reclassify`` (a bigger tag is a better read — the classifier's
  input is the tag scaled to a canonical height, so a distant 20 px tag is
  interpolated mush and a close 60 px one is not), or
* the read is older than ``reclassify_after`` seconds AND the tag grew.

At most ``max_classifications`` tracks are classified per update, largest
tag first, so the worst-case cost per tick is bounded no matter how many cogs
walk into frame. A steady scene settles to zero classifications per tick.

**Memory.** Each track's verdict is remembered while it is on screen and kept
in a rolling history afterwards, so the dashboard can show the last N cogs
with what the classifier made of them — including the abstentions, which are
the common case (see NAMETAG_YOLO.md: the name is reliable *by abstaining*,
and the level digits sit at the noise floor). An entry that improves — an
abstention that later resolves to a name, or a better-scoring read of the
same name — is updated in place rather than pushed as a second cog.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Sequence

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class RememberedIdentity:
    """A track's remembered verdict, in the shape ``CogAvoider`` duck-types.

    Deliberately NOT ``nametag_classifier.NametagIdentity``: this module stays
    import-light (that one drags in PIL and the nametag renderer), and the
    avoider only ever reads ``.name`` / ``.level``.
    """

    name: str | None
    dept: str | None
    level: int | None
    score: float
    margin: float


def _iou(a: Box, b: Box) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def _center_distance(a: Box, b: Box) -> float:
    ax, ay = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    bx, by = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _box_height(box: Box) -> float:
    return max(0.0, box[3] - box[1])


@dataclass(frozen=True)
class CogSighting:
    """One cog the detector saw, and what the classifier made of it.

    ``name is None`` means the classifier ABSTAINED — it never guesses past
    its score/margin gates — and ``score``/``margin`` are then the best
    rejected candidate's, which is exactly what makes an abstention
    diagnosable ("0.51, just under the 0.52 gate" reads very differently from
    "0.20, nothing like a nametag").

    ``level`` is the read level digit or None. Treat it as a hint, never as
    fact: level classification measures at the noise floor (NAMETAG_YOLO.md),
    which is why the dashboard renders it with a trailing "?".
    """

    track_id: int
    name: str | None
    dept: str | None
    level: int | None
    score: float
    margin: float
    first_seen: float
    last_seen: float
    frames: int          # ticks this track was detected
    reads: int           # classification attempts spent on it
    height_fraction: float   # tag height / frame height at the best read
    live: bool           # still detected as of the last update

    def age(self, now: float) -> float:
        """Seconds since this cog was last detected (0.0 while live)."""
        return max(0.0, now - self.last_seen)

    @property
    def label(self) -> str:
        """One-line identity: ``"Flunky L3?"`` / ``"unidentified"``."""
        if self.name is None:
            return "unidentified"
        return f"{self.name} L{self.level}?" if self.level is not None else self.name


@dataclass
class _Track:
    """Mutable per-detection-track state; frozen into a CogSighting on read."""

    track_id: int
    box: Box
    first_seen: float
    last_seen: float
    frames: int = 1
    reads: int = 0
    name: str | None = None
    dept: str | None = None
    level: int | None = None
    score: float = 0.0
    margin: float = 0.0
    # Tag height at the last classification attempt and at the best accepted
    # read: the first gates re-reads, the second is what the panel reports.
    classified_height: float = 0.0
    best_height_fraction: float = 0.0
    classified_at: float | None = None
    live: bool = True


class CogIdentityLog:
    """Track-scoped nametag classification with a bounded per-tick budget.

    Parameters
    ----------
    history:
        How many cogs the rolling log keeps (the dashboard shows 5).
    max_classifications:
        Hard cap on classify calls per :meth:`update`. Each costs ~2.3 ms,
        so the default 2 bounds the added tick cost at ~5 ms.
    reclassify_after:
        Seconds after which an already-identified track may be re-read — and
        only then if its tag also grew (see ``growth_reclassify``). Re-reading
        an unchanged tag can only produce the same answer at the same cost.
    growth_reclassify:
        Height ratio a tag must reach versus the height it was last read at
        before a re-read is worth spending. 1.25 = "25% closer".
    forget_after:
        Seconds a vanished track stays in the live set before it is dropped.
        It survives in ``recent`` regardless — that is the log's whole point.
    match_iou / match_distance_fraction:
        Association gates, matching :class:`cog_avoidance.CogAvoider`'s so a
        track means the same thing in both places.
    """

    def __init__(
        self,
        *,
        history: int = 5,
        max_classifications: int = 2,
        reclassify_after: float = 1.5,
        growth_reclassify: float = 1.25,
        forget_after: float = 1.5,
        match_iou: float = 0.1,
        match_distance_fraction: float = 0.15,
    ) -> None:
        if history < 1:
            raise ValueError("history must be at least 1")
        if max_classifications < 1:
            raise ValueError("max_classifications must be at least 1")
        if growth_reclassify < 1.0:
            raise ValueError("growth_reclassify must be >= 1.0")
        self.history = history
        self.max_classifications = max_classifications
        self.reclassify_after = reclassify_after
        self.growth_reclassify = growth_reclassify
        self.forget_after = forget_after
        self.match_iou = match_iou
        self.match_distance_fraction = match_distance_fraction
        # Wall-clock cost of the classify calls made in the last update, and
        # how many were made: both are shown on the dashboard so the price of
        # the readout is never invisible.
        self.last_classify_ms: float = 0.0
        self.last_classify_count: int = 0
        self.total_classifications: int = 0
        self.reset()

    def reset(self) -> None:
        """Drop tracks and history (zone transition, editor toggle, restart)."""
        self._tracks: list[_Track] = []
        self._next_track_id = 0
        self._log: deque[int] = deque()          # track ids, oldest first
        self._entries: dict[int, _Track] = {}    # id -> track (may be dead)
        self.last_classify_ms = 0.0
        self.last_classify_count = 0

    # -- reading ---------------------------------------------------------

    def recent(self, limit: int | None = None) -> tuple[CogSighting, ...]:
        """The last cogs seen, most recently seen FIRST.

        Live cogs naturally sort to the top (their ``last_seen`` is now), so
        the panel reads "who is in front of me, then who just was".
        """
        sightings = [self._sighting(self._entries[i]) for i in self._log]
        sightings.sort(key=lambda item: item.last_seen, reverse=True)
        return tuple(sightings[: limit if limit is not None else self.history])

    @staticmethod
    def _sighting(track: _Track) -> CogSighting:
        return CogSighting(
            track_id=track.track_id,
            name=track.name,
            dept=track.dept,
            level=track.level,
            score=track.score,
            margin=track.margin,
            first_seen=track.first_seen,
            last_seen=track.last_seen,
            frames=track.frames,
            reads=track.reads,
            height_fraction=track.best_height_fraction,
            live=track.live,
        )

    def live(self) -> tuple[CogSighting, ...]:
        """Sightings for the tracks detected on the most recent update."""
        return tuple(
            self._sighting(track) for track in self._tracks if track.live
        )

    # -- updating --------------------------------------------------------

    def update(
        self,
        frame,
        boxes: Sequence[Box],
        *,
        classify: Callable[[object, Box], object] | None,
        frame_size: tuple[int, int] | None = None,
        now: float | None = None,
    ) -> list[object | None]:
        """Fold one frame of detections in; return identities parallel to ``boxes``.

        ``classify`` is :meth:`nametag_classifier.TTCNametagClassifier.classify`
        (or any ``(frame, box) -> object with .name/.dept/.level/.score/.margin``).
        Pass ``None`` to track without ever classifying — the log then just
        counts sightings, which is what a ``--no-cog-classify`` run wants.

        The returned list holds the *remembered* identity for each detection,
        so a track keeps its name on the ticks it was too expensive to re-read.
        Entries are ``None`` where nothing has been read yet or the classifier
        abstained, which is exactly the shape ``CogAvoider.update`` wants for
        its ``identities=`` argument.
        """
        if now is None:
            now = time.monotonic()
        boxes = [tuple(float(v) for v in box) for box in boxes]
        if frame_size is None:
            frame_size = (
                (frame.shape[1], frame.shape[0])
                if frame is not None and hasattr(frame, "shape")
                else (1, 1)
            )
        frame_height = max(1.0, float(frame_size[1]))
        frame_width = max(1.0, float(frame_size[0]))

        matched = self._associate(boxes, frame_width)
        assigned: dict[int, _Track] = {}     # box index -> track
        for track_index, box_index in matched.items():
            track = self._tracks[track_index]
            track.box = boxes[box_index]
            track.last_seen = now
            track.frames += 1
            track.live = True
            assigned[box_index] = track
        for box_index, box in enumerate(boxes):
            if box_index in assigned:
                continue
            track = _Track(
                track_id=self._next_track_id,
                box=box,
                first_seen=now,
                last_seen=now,
            )
            self._next_track_id += 1
            self._tracks.append(track)
            assigned[box_index] = track

        # Vanished tracks: mark dead, then drop from the live set once the
        # grace window passes. The history keeps its reference either way.
        # Membership, not a ``last_seen == now`` comparison: replaying a
        # recording can legitimately hand the same timestamp to two updates.
        seen = {id(track) for track in assigned.values()}
        survivors = []
        for track in self._tracks:
            if id(track) in seen:
                survivors.append(track)
                continue
            track.live = False
            if now - track.last_seen < self.forget_after:
                survivors.append(track)
        self._tracks = survivors

        if classify is not None:
            self._spend_budget(frame, assigned, frame_height, now, classify)
        else:
            self.last_classify_ms = 0.0
            self.last_classify_count = 0

        return [
            self._identity(assigned[index]) if index in assigned else None
            for index in range(len(boxes))
        ]

    def _associate(self, boxes: Sequence[Box], width: float) -> dict[int, int]:
        """Greedy track<->detection matching: best IoU first, then distance."""
        gate = self.match_distance_fraction * width
        candidates: list[tuple[float, float, int, int]] = []
        for track_index, track in enumerate(self._tracks):
            for box_index, box in enumerate(boxes):
                overlap = _iou(track.box, box)
                distance = _center_distance(track.box, box)
                if overlap >= self.match_iou or distance <= gate:
                    candidates.append((-overlap, distance, track_index, box_index))
        candidates.sort()
        matches: dict[int, int] = {}
        taken: set[int] = set()
        for _, _, track_index, box_index in candidates:
            if track_index in matches or box_index in taken:
                continue
            matches[track_index] = box_index
            taken.add(box_index)
        return matches

    def _wants_read(self, track: _Track, now: float) -> bool:
        """Would classifying this track now plausibly change its verdict?"""
        if track.classified_at is None:
            return True
        height = _box_height(track.box)
        grew = height >= track.classified_height * self.growth_reclassify
        if track.name is None:
            # Abstained: only a materially bigger tag can do better.
            return grew
        return grew and (now - track.classified_at) >= self.reclassify_after

    def _spend_budget(
        self,
        frame,
        assigned: dict[int, _Track],
        frame_height: float,
        now: float,
        classify: Callable[[object, Box], object],
    ) -> None:
        """Classify up to ``max_classifications`` tracks, largest tag first.

        Largest first because tag height IS read quality (and proximity): if
        the budget only stretches to one cog, spend it on the one whose name
        is both most legible and most likely to matter.
        """
        wanted = [track for track in assigned.values() if self._wants_read(track, now)]
        wanted.sort(key=lambda track: _box_height(track.box), reverse=True)
        started = time.perf_counter()
        count = 0
        for track in wanted[: self.max_classifications]:
            identity = classify(frame, track.box)
            count += 1
            self._absorb(track, identity, frame_height, now)
        self.last_classify_ms = (
            (time.perf_counter() - started) * 1000.0 if count else 0.0
        )
        self.last_classify_count = count
        self.total_classifications += count

    def _absorb(self, track: _Track, identity, frame_height: float, now: float) -> None:
        """Fold one classification result into a track, keeping the BEST read.

        "Best" is: a name beats an abstention, and among same-verdict reads a
        higher score wins. Without that rule a close, clean read of *Flunky*
        would be overwritten the moment the cog turned away and the next read
        abstained — the panel would forget what it had correctly identified.
        """
        first = track.reads == 0
        track.reads += 1
        track.classified_at = now
        track.classified_height = _box_height(track.box)
        self._remember(track)          # abstentions are logged too, on purpose
        if identity is None:
            return
        name = getattr(identity, "name", None)
        score = float(getattr(identity, "score", 0.0) or 0.0)
        margin = float(getattr(identity, "margin", 0.0) or 0.0)
        upgrade = name is not None and track.name is None
        same_verdict = (name is not None) == (track.name is not None)
        if first or upgrade or (same_verdict and score > track.score):
            track.name = name
            track.dept = getattr(identity, "dept", None)
            track.score = score
            track.margin = margin
            track.best_height_fraction = track.classified_height / frame_height
        # The level digit is read independently of the name gate and is far
        # noisier, so take any non-None level from a read that agrees with the
        # remembered name rather than tying it to the "better read" rule.
        level = getattr(identity, "level", None)
        if level is not None and name == track.name:
            track.level = level

    def _remember(self, track: _Track) -> None:
        """Put a classified track in the rolling log (once; it updates in place).

        The log holds the track OBJECT, so every later read of the same cog
        refines the entry the panel is already showing instead of pushing a
        duplicate — one cog on screen for 200 ticks is one line, not 200.
        """
        if track.track_id in self._entries:
            return
        self._entries[track.track_id] = track
        self._log.append(track.track_id)
        while len(self._log) > self.history:
            self._entries.pop(self._log.popleft(), None)

    def _identity(self, track: _Track) -> "RememberedIdentity | None":
        """The remembered identity for a track, or None if nothing is known."""
        if track.name is None and track.level is None:
            return None
        return RememberedIdentity(
            name=track.name,
            dept=track.dept,
            level=track.level,
            score=track.score,
            margin=track.margin,
        )
