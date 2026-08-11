"""Indoor NPC UI: what is on the screen, and where every clickable thing is.

The overworld half of a building visit is already solved -- `indoor_visit.py`
parks the toon at the NPC and walks it back out, and it decides "the
conversation is over" from the F1 coordinate panel going away and coming back.
What it deliberately does NOT do is *touch* the UI in between; that was the
user's job.  This module is the other half: the panel that opens while the
coordinate readout is hidden, read into state the bot can act on, plus the
click points for every control on it.

Three UIs are covered, because three are what the reference captures show
(``reference_ui/indoor_ui/``, TTR, 800x600, this session):

  GAG SHOP      ``gag_selection_ui.png`` -- the 7x7 track-by-level grid, the
                jellybean jar, the info notepad, the confirm tick and the
                discard bin.
  TASK PANEL    ``task_selection_screen.png`` (an NPC offering ToonTasks) and
                ``return_task_screen.png`` (an NPC taking one back).  The panel
                CHROME of those two is identical -- same border, same card
                stack, same Choose/Cancel buttons -- so they are one detection
                with the choice/return distinction derived from the cards
                themselves (see :data:`TASK_CHOICE` below).
  DIALOGUE      ``dialogue_bubble_example.png``,
                ``dialogue_bubble_with_coord_bubble.png``,
                ``dialogue_bubble_dim_arrow.png``,
                ``dialogue_bubble_close_button.png``,
                ``dialogue_bubble_close_hover.png``,
                ``dialogue_bubble_three_lines.png``,
                ``dialogue_bubble_short_line.png`` and
                ``dialogue_bubble_one_word.png`` -- the NPC's speech
                balloon, which is what an ordinary VISIT or DELIVER task gets
                instead of a panel, and what follows every hand-in.  The last
                three are the smallest balloon, the smallest balloon but one,
                and the CLOSE cross in its rollover colour; between them they
                are FM-41.

A fourth reader answers a different question -- not *what is this* but *is
there a way out of it* -- and it exists because three live screens turned out
to be none of the above and to have no way out at all:

  CANCEL DISC   ``npc_panel_party_gate.png`` (Daisy Gardens' Party Planner
                gazebo, "Would you like to plan a new party right now?"),
                ``npc_panel_pet_shop_doodle.png`` / ``_2.png`` (the Pet Shop's
                "Adopt a Doodle" menu) and ``npc_panel_clothing_shop.png``
                (the Clothing Shop's dressing screen, which has NO disc and is
                the golden that must not match), plus
                ``cancel_impostor_red_letters.png`` / ``_2.png``, which are
                the letter **O** in the game's red display font and are the
                only thing on disk that clears the shape gates without being a
                button.  All three panels cover the HUD including the Shticker
                book's corner, which is FM-92 -- see
                :func:`detect_cancel_button` and the constants above it.

Why the dialogue balloon had to become a real detector
------------------------------------------------------
It replaces the signal `indoor_visit` used to end a conversation on: the F1
coordinate panel going away and coming back.  That signal was only ever true
for ONE of these three UIs.  ``dialogue_bubble_with_coord_bubble.png`` shows a
balloon up with the coordinate panel **fully readable beside it**, so a
dialogue-only NPC never produced the opening edge at all and the bot waited at
the counter forever; and the task panel is anchored at x 5..300, clear of the
coordinate ROI at x 411..537, so it did not produce one either.  Only the gag
shop's grid, which spans x 110..750, actually covers the readout.  The same
capture shows the converse hazard: the balloon itself landed ON the coordinate
ROI while the real panel had drifted to the top-left corner, so a balloon can
FAKE the opening edge as easily as it can miss it.

**The one thing that looks like a speech balloon is the coordinate panel.**
Both are white, both carry a black outline and dark text, and the coordinate
panel MOVES -- it is a thought bubble anchored over the toon's head, so it is
not excludable by position (``reference_ui/combat/ttr_waiting_for_other_toons``
has it low and centre).  Shape does not separate them either: solidity runs
0.83-0.92 for speech against 0.90-0.96 for thought.  What separates them
perfectly is the reader the bot already runs every tick -- point
`coordinate_detector` at the candidate's own box and a thought bubble scores
0.72-0.90 while all four speech balloons score exactly **0.000**.  So
:func:`detect_dialogue` rejects on that, and needs no template of its own.

**The page BUTTON is the difference between "click me" and "wait".**  A balloon
carrying a small saturated glyph low on its right is a click-to-continue line;
a balloon without one is waiting on something else -- in both task captures the
panel is up alongside a balloon reading "Choose a ToonTask." with no button.
So :attr:`DialogueState.has_button` gates the click rather than mere presence.

**There are THREE of those glyphs and only one was ever calibrated** (fixed in
two goes, 2026-07-29, and each go cost a live run its NPC visit).  A page that
has more text after it carries the blue-cyan forward ARROW; the LAST page of a
conversation carries a small red CLOSE cross instead, and clicking that is what
dismisses the balloon; and that same cross turns GOLD while the mouse rests on
it, which is its Panda3D rollover image and, awkwardly, the state the bot's own
pointer puts it in (FM-41 -- see
:data:`BALLOON_BUTTON_CLOSE_HOT_HUE`).  The original band was hue 95..125,
which is the arrow in its bright phase and nothing else, so two different
failures fell out of the same line of code:

  * the close cross (hue ~178) was never actionable at all, so the final line
    of every conversation sat on screen forever.  The bot then read three quiet
    seconds as "the conversation is over", walked off, and -- because the F1
    coordinate bubble is shoved into a clipped top-left corner for as long as a
    balloon is up -- the walk-out leg died on "no coordinate lock".
  * the forward arrow PULSES, and its dim phase reads hue ~94, one degree under
    the old floor.  Measured over the whole of ``recordings/20260729-111100``:
    1069 button glyphs passed the size-and-position gates, at hue 94 (221), 103
    (557) and 178 (291).  The old band accepted 557 of them -- **52%** -- so
    even the plain forward arrow was being missed on roughly every other tick.

Hence :data:`BALLOON_BUTTON_FORWARD_HUE` (86..130, covering both phases with
margin), :data:`BALLOON_BUTTON_CLOSE_HUE`, which wraps through red, and
:data:`BALLOON_BUTTON_CLOSE_HOT_HUE` for the rollover.  What keeps all three
widenings safe is that the search is already confined to a small compact blob,
low and right, INSIDE the filled balloon.  Two measurements say so.  Over 7622
recorded street and playground frames with no NPC in them, **0** of the 1776
balloon candidates carried anything the bands accept -- the only blobs that have
ever survived the geometry gates by mistake are green scenery (hue 60) caught in
a notch of the F1 thought bubble's outline, which no band admits.  And over 7150
recorded INDOOR frames, where the buttons are real, the accepted hues are
0/1/3/177/178 (the cross) and 93/101/102 (the arrow) and nothing else -- in
particular the gold band fires on no interior woodwork anywhere in them.  A
"sits on white paper" test was measured as a further gate and DROPPED -- the
real buttons score 0.62..0.71 and that green scrap scores 0.75, so it separates
nothing and would only have risked rejecting a real one.

``reference_ui/indoor_ui/dialogue_bubble_close_button.png``,
``dialogue_bubble_dim_arrow.png`` and ``dialogue_bubble_close_hover.png`` are
the captures behind the three.

**A short line makes a nametag-sized balloon**, which is the other half of the
same live failure and lives in :data:`BALLOON_MIN_AREA_FRAC` rather than in the
hue.  "Good luck!" (``dialogue_bubble_short_line.png``) measures 106x65 px and
fell under both size floors, so the balloon was never a candidate and its CLOSE
cross was never reachable.  **And a one-WORD line makes a balloon that is
TALLER THAN WIDE**: "Bye!" (``dialogue_bubble_one_word.png``) is 60x63, aspect
0.95, which failed the area floor, the width floor *and* the wider-than-tall
rule that the last fix had left alone.  See those constants for why lowering
all three costs nothing measurable.

**The second arrow on the screen belongs to the subtitle box.**
``dialogue_bubble_three_lines.png`` -- the tall balloon, 213x108, ratio 1.97 --
carries Toontown's low-centre subtitle repeat of the same line, and that box has
its own little blue page arrow.  Clicking it is not the same as clicking the
balloon's, and ``dialogue_bubble_short_line.png`` has the pair too.  What keeps
it out is that the box is **GREY, not paper**: median sat 49 / val 168 against
:data:`BALLOON_VAL_MIN` 215, so *none* of it passes the white mask and it never
becomes a candidate.  Note what does NOT keep it out any more -- at 110 px wide
it clears every size floor there is, and after FM-41 it clears them
comfortably.  Size is not the gate here; the value floor is, and it is the only
one.

Conventions this module follows
-------------------------------
* **Frames are BGR** (`dxcam_capture` creates its camera with
  ``output_color="BGR"``), so cv2's HSV conversion is used directly, as in
  `task_reader` / `combat_vision` / `gag_reader`.
* **Geometry is stored as fractions**, of the frame for the gag shop and of the
  detected panel for the task cards, so a window that is not 800x600 scales.
* **No torch, and `task_reader` is imported lazily.**  Card parsing runs
  through PaddleOCR, which cannot share a process with an already-imported
  torch (see TASK_READER.md); the discipline is `live_task_reader`'s, and the
  import sits inside :func:`parse_offers` rather than at module scope so that
  merely detecting a UI never drags OCR in.
* Reading and clicking are split the way `combat_vision` / `combat_actions`
  are: this module never clicks.  `indoor_ui_actions.py` is the click layer.

Two calibration facts are worth stating up front, because both are places
where the obvious implementation is wrong:

**A locked gag cell is not "not blue".**  An unlocked cell is a bright blue
tile (hue ~102) holding the gag icon, and a locked one is painted in its own
track bar's colour -- but the SOUND track's bar *is* blue (hue 117), so a fixed
blue band reports all seven SOUND cells unlocked on a toon who has no SOUND
gags at all (measured: 1.00 blue fraction across the whole locked SOUND row).
:func:`_cell_unlocked` therefore compares each cell against *its own row's bar
hue* and requires a difference, with the blue band only as corroboration.
`gag_reader` has the same latent bug on the book's gag page and never trips it
because it only ever reads THROW and SQUIRT.

**"Just for fun!" is not readable text.**  It is ~8 px of blue handwriting
rotated about 30 degrees across the card's top-left corner, well under any OCR
floor.  But it is the only saturated blue INK on a parchment card, and it sits
above and to the left of every icon a card can carry, so a blue-pixel count in
that corner separates it cleanly (measured over the four reference cards: 63
pixels on the just-for-fun card, 0 on all three others).  That matters more
than it looks: the header on that card reads "CATCH", which is in no header
vocabulary, and `task_reader` consequently parses it as a perfectly plausible
*supported* VISIT for "3 Balloon Fish".  The marker is what keeps the bot from
accepting a task it can never complete -- so it is checked BEFORE the parse,
not after it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np

from ttbot.paths import REFERENCE_UI

# The frame every fraction below was measured in.
REF_W, REF_H = 800, 600

# ---------------------------------------------------------------------------
# What is on screen
# ---------------------------------------------------------------------------

UI_NONE = "NONE"              # no indoor UI detected (the world is visible)
UI_GAG_SHOP = "GAG_SHOP"
UI_TASK_PANEL = "TASK_PANEL"  # an NPC's ToonTask panel (choice or return)
UI_DIALOGUE = "DIALOGUE"      # an NPC speech balloon
# A screen this module cannot NAME but can positively see a way OUT of: some
# panel is up and it is carrying the game's standard cancel disc.  See
# :func:`detect_cancel_button` -- the whole point is that it says nothing about
# which screen this is.
UI_DISMISSABLE = "DISMISSABLE"
UI_UNKNOWN = "UNKNOWN"        # something is up that this module cannot name

# What a task panel turned out to BE, once its cards have been looked at.  The
# chrome is identical either way; only the posters differ, so this is a
# property of the cards and never of the panel.
TASK_CHOICE = "CHOICE"        # cream posters: tasks on offer, pick one
TASK_RETURN = "RETURN"        # pale-green posters: a finished task to hand in
TASK_UNSURE = "UNSURE"        # cards found but not classifiable


# ---------------------------------------------------------------------------
# Gag shop geometry (fractions of the frame)
# ---------------------------------------------------------------------------

# Track rows top-to-bottom, exactly as the shop lists them.  Same names and
# same order as `gag_reader.TRACK_ROWS` / `combat_vision.TRACKS`, so a stock
# read, a battle roster and a shop order all speak one vocabulary.
GAG_TRACKS: Tuple[str, ...] = (
    "TOON-UP", "TRAP", "LURE", "SOUND", "THROW", "SQUIRT", "DROP",
)
GAG_LEVELS = 7                 # levels 1..7, cheapest to dearest

# Grid, measured off gag_selection_ui.png: row centres 180 + 35.17*row,
# column centres 299.5 + 47.17*(level-1), cells about 42x28.
ROW0_Y_FRAC = 180.0 / REF_H
ROW_PITCH_FRAC = 35.17 / REF_H
COL0_X_FRAC = 299.5 / REF_W
COL_PITCH_FRAC = 47.17 / REF_W
CELL_W_FRAC = 42.0 / REF_W
CELL_H_FRAC = 28.0 / REF_H

# The track bar's own colour is sampled just above the XP bar, left of the
# cells, where nothing but bar sits (verified identical to the inter-cell gap
# sample for all seven tracks).
BAR_X_FRAC = (0.245, 0.340)
BAR_DY_FRAC = (-11.0 / REF_H, -5.0 / REF_H)

# The cart badge: a small white digit low-right inside an unlocked cell,
# measured as an offset box from the cell centre.  Kept clear of the gag
# icon's own white pixels, and wide enough on the left for two digits.
BADGE_DX_FRAC = (7.0 / REF_W, 19.0 / REF_W)
BADGE_DY_FRAC = (1.0 / REF_H, 13.0 / REF_H)

# Controls.  The tick buys the cart; the bin empties it.
CONFIRM_FRAC = (687.0 / REF_W, 380.0 / REF_H)
DISCARD_FRAC = (112.0 / REF_W, 382.0 / REF_H)

# The tick's blue slab, which is also what tells the shop apart from the
# Shticker book -- see :func:`detect_gag_shop`.
CONFIRM_ROI_FRAC = (629.0 / REF_W, 350.0 / REF_H, 745.0 / REF_W, 410.0 / REF_H)
CONFIRM_HUE = (100, 115)
CONFIRM_MIN_SAT = 120
CONFIRM_MIN_VAL = 150
CONFIRM_MIN_FRAC = 0.35        # 0.72 on the shop, 0.00 on every book page

# The jellybean balance, painted in yellow inside the gumball jar.
JAR_ROI_FRAC = (70.0 / REF_W, 195.0 / REF_H, 150.0 / REF_W, 250.0 / REF_H)

# The info notepad (top right): the hovered gag's name, then "N / M" -- how
# many of it are in the cart over how many the toon may carry.
NOTEPAD_ROI_FRAC = (629.0 / REF_W, 125.0 / REF_H, 745.0 / REF_W, 262.0 / REF_H)
NOTEPAD_COUNT_ROI_FRAC = (712.0 / REF_W, 184.0 / REF_H,
                          750.0 / REF_W, 202.0 / REF_H)

# An unlocked cell's tile hue, and how far a cell must sit from its own bar's
# hue before it counts as a tile rather than as painted-over bar.
TILE_HUE = (95, 112)
TILE_MIN_SAT = 90
TILE_MIN_FRAC = 0.30           # of the cell that must be tile-coloured
BAR_HUE_TOLERANCE = 8          # degrees (OpenCV hue, 0..179)

# Presence: the shop is the only screen showing seven wide bars of seven
# distinct hues at these row centres.  Same shape of test as
# `gag_reader.is_gag_page`, which it deliberately mirrors.
MIN_TRACK_BARS = 5
BAR_MIN_SAT = 70
BAR_MIN_VAL = 70
BAR_HUE_DISTINCT = 8

# Digit reading abstains below this; see `gag_reader.MIN_DIGIT_CONFIDENCE`,
# which sits at the same noise floor for the same ~6 px glyphs.
MIN_DIGIT_CONFIDENCE = 0.46
BADGE_SAT_MAX = 90
BADGE_VAL_MIN = 170
BEAN_HUE = (20, 35)
BEAN_MIN_SAT = 140
BEAN_MIN_VAL = 170
BEAN_MIN_BLOB = 40             # px, before the height gate below
BEAN_HEIGHT_RATIO = 0.6        # blobs shorter than this * tallest are speckle


# ---------------------------------------------------------------------------
# Task panel geometry
# ---------------------------------------------------------------------------

# The panel is anchored to the LEFT edge and centred vertically; its height
# grows with the number of cards (measured: y 10..580 for three offers, y
# 144..457 for one).  So nothing about it can be a fixed fraction, and it is
# found from its buttons instead -- see :func:`find_task_buttons`.

# Every card carries exactly one "Choose" button; the panel carries exactly one
# "Cancel".  They separate cleanly on size alone (Choose ~55x16, Cancel ~86x25)
# and both live in the frame's left third.
CHOOSE_W_FRAC = (44.0 / REF_W, 70.0 / REF_W)
CHOOSE_H_FRAC = (11.0 / REF_H, 21.0 / REF_H)
CANCEL_W_FRAC = (72.0 / REF_W, 104.0 / REF_W)
CANCEL_H_FRAC = (20.0 / REF_H, 32.0 / REF_H)
BUTTON_MAX_X_FRAC = 0.45       # the panel is left-anchored; the toon is not
BUTTON_HUE = (26, 34)
BUTTON_MIN_SAT = 150           # see _button_yellow: this is the whole test
BUTTON_MIN_VAL = 170

# A card, as an offset box from ITS Choose button's centre (measured against
# both captures: the button sits just inside the card's top-right corner).
CARD_DX_FRAC = (-198.0 / REF_W, 33.0 / REF_W)
CARD_DY_FRAC = (-12.0 / REF_H, 154.0 / REF_H)

# "Just for fun!": blue ink in the card's top-left corner, as fractions OF THE
# CARD.  The window stops short of y 0.16, which is where the topmost icon any
# card can carry begins (measured across all four reference cards).
JFF_WINDOW = (0.02, 0.02, 0.32, 0.15)
JFF_HUE = (100, 130)
JFF_MIN_SAT = 110
JFF_MIN_VAL = 90
JFF_MIN_PIXELS = 15            # 63 on the marked card, 0 on every other

# A pale-green poster is a COMPLETE card -- the same signal `task_reader` uses
# to tell a finished task from an offered one, applied here to tell a return
# panel from a choice panel without paying for OCR.
GREEN_CARD_FRAC = 0.25


# ---------------------------------------------------------------------------
# Dialogue balloon geometry
# ---------------------------------------------------------------------------

# The balloon floats over the NPC's head, so NOTHING about it is a fixed
# position -- it is found as a white blob and then qualified.  Every bound
# below is a fraction of the frame, and the measured values from the four
# reference balloons are quoted beside each.

BALLOON_SAT_MAX = 40           # the balloon is paper white
BALLOON_VAL_MIN = 215
# Size was originally what separated a balloon from a NAMETAG, which is
# otherwise the same object: a white box with a black stroke and dark text, and
# there are a dozen on any street and several in any room.  That is no longer
# what these floors are for, and the reason is FM-36's fourth sample:
# **a short line makes a nametag-sized balloon**.  "Good luck!" measures
# 106 x 65 px -- 0.0098 of the frame and 0.133 of its width -- so it fell under
# BOTH old floors and the bot could not see it at all, let alone click the
# CLOSE cross sitting in it.
#
# **A one-WORD line makes a balloon that is taller than it is wide** (FM-41,
# and it is the same lesson a size smaller).  "Bye!" -- the line every
# conversation in ``recordings/20260729-142437`` ends on -- measures 60 x 63 px:
# 0.0055 of the frame, 0.075 of its width and an aspect of **0.95**, so it
# failed the post-FM-36 floors on all three counts.  The game wraps balloon
# text at a fixed width but does not pad it out to one, so there is no lower
# bound on a balloon's width other than the page button plus its margins, and
# the aspect rule -- "a balloon is wider than tall" -- is simply false for any
# balloon under two words.
#
# What makes lowering them safe is measurement rather than nerve.  Over 7622
# recorded street and playground frames (no NPC in any of them, so every
# button-bearing detection is a false positive) the candidate count runs
# 462 (post-FM-36 floors) -> 1776 (these), and the number of those candidates
# carrying a page button is **0 either way**.  The button is the whole
# discrimination; these floors are only a cheap first reject, which is worth
# having because every candidate past them costs a contour fill and a
# coordinate-panel read -- 3.4 -> 7.3 ms per `detect_dialogue` on nametag-heavy
# playground frames, paid at ~3 Hz and only while parked at an NPC.  Balloons
# measured so far: 2638 .. 21473 px, 60 .. 227 px wide, aspect 0.95 .. 3.21.
BALLOON_MIN_AREA_FRAC = 0.0040     # 1920 px at 800x600; smallest balloon 2638
BALLOON_MAX_AREA_FRAC = 0.30
BALLOON_MIN_W_FRAC = 0.060         # 48 px at 800x600; measured 0.075 .. 0.284
BALLOON_MIN_H_FRAC = 0.05          # measured 0.105 .. 0.20
BALLOON_MAX_W_FRAC = 0.80
BALLOON_MAX_H_FRAC = 0.70
BALLOON_MIN_FILL = 0.45            # white / bounding box; measured 0.67 .. 0.79
# Not "wider than tall" any more -- see the note above; "Bye!" is 0.95 and a
# one-word balloon can only be squarer still.  What is left is a cheap reject of
# the tall white slabs a room throws up (door frames, window panes, the gag
# shop's own notepad), and it should be understood as nearly INERT rather than
# as a gate: measured over 585 street and playground frames it drops 1128
# candidates to 1097, where the old 1.35 dropped them to 599.  Kept because it
# is free and it is the only bound on the tall direction; not kept because it
# discriminates.  Measured on real balloons: 0.95 .. 3.21.
BALLOON_MIN_ASPECT = 0.80
# A balloon floats over the NPC's head; it does not run off the screen.  The
# rule exists for one specific impostor: the F1 thought bubble CLIPPED by a
# frame edge, which loses the numeric rows that
# :func:`coordinate_panel_score` recognises it by and so passes that test at
# 0.000.  Every arrow-bearing false positive in the recorded sweep was one of
# these.
BALLOON_EDGE_MARGIN = 3

# The black outline, sampled in a band just outside the filled balloon.  This
# is what rejects the gag shop's own notepad (0.14) and any flat white surface
# in the room, both of which are white blobs with no stroke around them.
BALLOON_RING_PX = 7
# Measured 0.44 .. 0.55 on the big balloons but **0.314 on "Bye!"**, the
# smallest one seen: the stroke stays one pixel whatever the balloon's size, so
# a small balloon spends proportionally more of its ring band on the tail,
# whose flanks are the room rather than the outline.  0.014 of margin is
# uncomfortably thin and lowering the floor was tried; it is **measured and
# rejected**, and the numbers are here so nobody tries it again.  At 0.25 the
# 7622-frame street/playground sweep went from 0 button-bearing false positives
# to 5, and every one of them scored ring 0.29 -- the floor is the only thing
# holding them out.  Nor is the ring WIDTH a way round it: at
# ``BALLOON_RING_PX`` 5 the gap between "Bye!" (0.473) and the worst impostor
# (0.411) is 0.06, and at 3 it opens to 0.155 but collapses
# ``dialogue_bubble_with_coord_bubble`` to 0.284, below the same impostor.  So
# the thin margin stands, and it is a known coverage gap rather than an
# oversight.
BALLOON_MIN_RING_DARK = 0.30
BALLOON_RING_MAX_VAL = 80

# Dark text inside.  An empty white slab is not a balloon; a balloon that is
# mostly dark is something else entirely (a window, a picture frame).
BALLOON_MIN_INK = 0.015            # measured 0.062 .. 0.110
BALLOON_MAX_INK = 0.45

# The page button: a small saturated glyph low on the balloon's right, in one
# of THREE flavours -- two buttons, and one of them in two colours (see the
# module docstring; knowing about only one flavour was FM-36 and knowing about
# only two was FM-41).  Searched INSIDE the filled balloon only: the bounding
# box of a balloon with a tail catches a good deal of scenery, and in
# ``dialogue_bubble_with_coord_bubble.png`` that scenery is a bright blue wall
# that puts three much larger blue blobs in the box.
BUTTON_FORWARD = "FORWARD"         # blue-cyan arrow: another page follows
BUTTON_CLOSE = "CLOSE"             # the cross: last page, click to dismiss

# The arrow PULSES between a bright and a dim phase.  Measured hues 94 and 103
# across 778 glyphs; the band is set wide enough to hold both with margin,
# because a floor inside the pulse makes the reading a coin flip per tick.
BALLOON_BUTTON_FORWARD_HUE = (86, 130)
# The close cross, measured at hue 177..179 with an anti-aliased skirt that
# wraps past 180 to 1..5.  Stored (low, high) and read as "hue >= low OR
# hue <= high" -- it is the one band in this module that crosses the origin.
BALLOON_BUTTON_CLOSE_HUE = (170, 6)
# ...and the SAME cross with the mouse pointer resting on it, which turns the
# disc from red to gold (FM-41).  It is the button's ordinary Panda3D rollover
# image, and the reason it matters is that **the bot's own cursor is what puts
# it there**: the click layer leaves the pointer wherever it last pressed, the
# forward arrow of one page and the close cross of the next sit on the same
# row within a few pixels of each other, so dismissing a conversation the bot
# itself paged through is exactly the case that turns the cross gold.
#
# Two episodes in ``recordings/20260729-143306``, and between them they show
# both halves.  In the first, the bot clicked a forward arrow at (623, 151),
# the last page's cross came up 6 px away at (617, 151) -- under the resting
# pointer -- and stayed gold for **1533 consecutive frames**, the whole time
# the run sat stuck.  In the second the same balloon reads gold on one frame
# and red on the very next with an identical box and an identical button
# point, which is what rules out "a different NPC's artwork" and leaves a state
# the pointer switches.  Measured hue **23 exactly** across all 1534 samples of
# both episodes (sat 169..176, val 230..232, 10x9 px, area 69..71) -- it is a
# flat UI texture on white paper, so unlike the forward arrow it does not pulse
# and the band does not have to hold two phases.  The low edge is what is
# constrained: the interior woodwork these balloons hang against runs hue
# 10..18, so the band stops at 19 rather than matching the +-9 the CLOSE band
# gives red.
#
# Note what is NOT the fix: parking the cursor somewhere else after a click.
# The game would still hover it the moment the bot moved to press the cross,
# and a reader that can only see one of a button's two states is a reader that
# fails whenever the user's own mouse happens to be in the way.
BALLOON_BUTTON_CLOSE_HOT_HUE = (19, 30)
BALLOON_BUTTON_MIN_SAT = 120
BALLOON_BUTTON_MIN_VAL = 120
BALLOON_BUTTON_AREA = (10, 160)    # measured 24 (dim arrow) .. 71 (gold cross)
BALLOON_BUTTON_SIDE = (3, 18)      # measured 7x6 .. 10x9
# Of the balloon -- and note that this fraction is NOT scale-free, which is the
# trap.  The button is drawn at a fixed size a fixed distance in from the
# paper's corner, so on a 212 px balloon it lands at 0.93 and on the 60 px
# "Bye!" it lands at **0.583**; the game holds balloons to a minimum width, so
# that is close to the smallest fraction the game can produce.  0.55 left 0.03
# of margin on the case that had just cost a live run, hence 0.50.  Measured
# cost over the 7622-frame street/playground sweep: 0 button-bearing false
# positives either way.
BALLOON_BUTTON_MIN_X_FRAC = 0.50
# ...and LOW on it; measured 0.59 .. 0.75.  Toontown paints nametags in
# saturated blue too, and a balloon's filled outline swallows any that overlap
# it -- a "Mouse: hmm" tag high in the box was the only button-bearing false
# positive in the whole recorded sweep.
BALLOON_BUTTON_MIN_Y_FRAC = 0.45

# How hard `coordinate_detector` has to bite before a candidate is judged to be
# the F1 thought bubble rather than a speech balloon.  The gap it is placed in
# is the whole width of the measurement: 0.000 on all four speech balloons,
# 0.715 / 0.846 / 0.895 on the three thought bubbles.
COORD_PANEL_MIN_CONFIDENCE = 0.35


# ---------------------------------------------------------------------------
# The cancel disc -- the one control every one of these screens shares
# ---------------------------------------------------------------------------
#
# FM-92.  Three live screens this module cannot name -- Daisy Gardens' Party
# Planner gazebo dialog, the Pet Shop's "Adopt a Doodle" panel, the Clothing
# Shop's dressing screen -- each of which covers the HUD *including the
# Shticker book's corner*, so `book_reset.corner_serves_book` refuses (FM-43,
# correctly), the reset DEFERs (FM-58, correctly), and nothing ever clears the
# screen: `lag_hold.DeferralWatch` parks the run three minutes later reporting
# LAG, which it is not.  A connection stall ends by itself; a panel does not.
#
# **This does not name the screen and is not trying to.**  Naming three panels
# buys three detectors that go stale the next time TTR redraws one, and it does
# not generalise to the fourth.  What all of them have in common is the way
# OUT: Toontown draws one cancel control everywhere -- a red disc with a white
# X, the artwork on the party dialog's "No", on the doodle panel's close
# button, on `book_reset`'s reconnect modals and, ten times smaller, as the
# dialogue balloon's own CLOSE cross.  Finding it is finding the click, which
# is the only thing a stuck reset actually needs.
#
# It is a POSITIVE test, because FM-43's whole lesson is that the corner may
# only be clicked on positive evidence and a click made on the absence of
# evidence is how the Settings panel gets opened.  So the disc must be FOUND,
# and the click goes to the disc that was found -- never to a remembered
# fraction, since these panels are drawn wherever their owner puts them (the
# doodle panel's disc sits at (308, 337), the party dialog's at (433, 372)).
#
# Two stages, the same shape `_find_button` uses for the balloon's page button
# and `book_reset.book_icon_score` uses for the corner: a cheap SHAPE reject
# that leaves a handful of candidates, then a MASKED template match on each
# candidate at its own size.  The shape gates are what make the template
# affordable; the template is what makes the shape gates safe.
CANCEL_TEMPLATE_PATH = str(REFERENCE_UI / "indoor_ui" / "cancel_button.png")
# The disc's red, measured on both captures: hue 6 (median) at sat 161 (party,
# drawn over a dimmed world) and 210 (doodle panel), val 155-174.  The band
# wraps the origin, like BALLOON_BUTTON_CLOSE_HUE, and for the same reason --
# it is the same paint.
CANCEL_HUE = (168, 8)
CANCEL_MIN_SAT = 100
CANCEL_MIN_VAL = 70
# ...and then the blob's OWN MEDIAN hue must be that red, which is a different
# and much sharper question -- `_find_button`'s rule, for the same reason: the
# mask has to be wide enough to hold the disc's anti-aliased skirt, and a wide
# band admits neighbours of the colour it is centred on.  Measured as signed
# distance from pure red: every real cancel disc on disk sits at **0.0** (the
# party dialog's No, the doodle panel's close, the Sell Fish panel's Cancel,
# two more off unrelated recordings), and the only non-disc that has ever
# reached the template stage -- a magenta party balloon on Punchline Place,
# which scores 0.869 -- sits at **10.0**.
CANCEL_MEDIAN_HUE_TOLERANCE = 5
# Size, as a fraction of frame WIDTH.  Measured 24 px (party) and 29 px
# (doodle) at 800x600, i.e. 0.030 and 0.036.  **The ceiling is load-bearing and
# it is not about panels at all**: the toon's own LAFF METER, bottom left of
# every frame in the game, is a red circle with white in the middle of it and
# it passes every other gate here -- roundness 1.01-1.04, red share 0.76, pale
# fraction 0.17-0.19 against the doodle disc's 1.01 / 0.76 / 0.27.  Nothing in
# the shape separates them; the SIZE does, 51-60 px against 22-30, and it
# separates them by 1.7x.  A positional exclusion was the obvious alternative
# and is worse: the meter's slot moves with what else is stacked in the corner,
# and a rule that says "not in the bottom left" would refuse a real panel that
# happened to put its cancel there.
CANCEL_MIN_W_FRAC = 0.022      # 17.6 px at 800 wide
CANCEL_MAX_W_FRAC = 0.045      # 36 px -- the laff meter starts at 51
CANCEL_ASPECT = (0.78, 1.28)   # measured 1.00 and 1.04
# How much of its own bounding ellipse the filled blob covers: a disc is 1.0, a
# nametag arrow or a sliver of scenery is not.  Measured 1.01 / 0.94.
CANCEL_ROUNDNESS = (0.80, 1.25)
# How much of the filled disc is still red once the X is punched out of it.
# Measured 0.76 (doodle) and 0.93 (party -- its X is thinner and the dimmed
# render blurs it into the disc).
CANCEL_MIN_RED_SHARE = 0.55
# The X itself, as a share of the filled disc: pixels well below the disc's own
# median saturation.  RELATIVE, not an absolute white band, because the party
# dialog is drawn over a dimmed world and its X reads val ~174 grey where the
# doodle panel's is near-white.  Measured 0.267 (doodle) and 0.059 (party).
CANCEL_PALE_SAT_RATIO = 0.55
CANCEL_PALE_MIN_VAL = 110
CANCEL_PALE_FRAC = (0.03, 0.45)
# ...and it is an X, so it sits in the MIDDLE of the disc.  Measured centroids
# (0.51, 0.44) and (0.46, 0.49) of the box; 0.22 leaves room for the shadow the
# disc is drawn with.
CANCEL_PALE_CENTRE_TOLERANCE = 0.22
# Masked SQDIFF against ``cancel_button.png``, scored 1 - TM_SQDIFF_NORMED over
# a circular mask -- `book_reset.book_icon_score`'s measure, for the same
# reason: the disc is drawn on whatever the panel behind it is, so an unmasked
# correlation scores the backdrop as hard as the button.
#
# **The mask radius is the whole inscribed circle, and that is a MEASUREMENT
# rather than a default.**  The one thing on disk that clears the shape gates
# and is NOT a disc is the letter **O** in the game's red slab display font
# ("COME ON IN!", and every sign like it) -- a red ring with a pale hole in
# it, which is very nearly the description this detector starts from.  What an
# O does not have is the dark RIM the button is drawn with, so the mask has to
# be wide enough to include it.  Swept over the real discs on disk against the
# five recorded O's, (worst real - best O): 0.34 -> **-0.0001** (they cross),
# 0.42 -> 0.0120, 0.46 -> 0.0165, **0.50 -> 0.0340**, 0.54 -> 0.0266,
# 0.58 -> -0.0008, where the rim has begun to cost the real ones more than it
# costs the letters.
CANCEL_TEMPLATE_MASK_FRAC = 0.50
CANCEL_TEMPLATE_PAD = 3
# ...and the threshold splits that gap.  Measured over **43 716 recorded
# frames** -- every recording on disk, every fourth frame -- with each distinct
# claim CLUSTER read by eye:
#
#   accepted   11 clusters / 2 795 frames, scoring 0.8802 .. 0.9779, and all
#              eleven are genuine Toontown cancel discs: the doodle panel's
#              close, the party dialog's No, the Sell Fish panel's Cancel, the
#              "your bucket is full" Exit, the reconnect modal's Cancel and
#              five more.  They are not false positives -- the reader finds
#              exactly what it says it finds, and which of them may be CLICKED
#              is `book_reset.dismissable_screen`'s question, not this one's.
#   refused    6 clusters / 67 frames, 0.8088 .. 0.8461, every one a letter O.
#
# So the live separation is 0.8461 -> 0.8802 and 0.863 sits in the middle of
# it.  One real disc does fall through: a 2026-08-10 session draws its Cancel a
# shade smaller and blurrier and flickers 0.8292 .. 0.8825 over its own frames.
# That is the SAFE failure -- a missed disc waits, exactly as the corner guard
# has always waited, and the screen is re-read every tick until one frame
# clears -- which is why this is a threshold and not an argmax.
CANCEL_MATCH_THRESHOLD = 0.863


# ---------------------------------------------------------------------------
# Readings
# ---------------------------------------------------------------------------

@dataclass
class GagCell:
    """One cell of the shop's 7x7 grid."""

    track: str
    level: int                          # 1-based
    unlocked: bool                      # the toon may buy this gag at all
    centre: Tuple[int, int]             # frame pixels -- where to click
    box: Tuple[int, int, int, int]      # frame x0, y0, x1, y1
    cart: Optional[int] = None          # how many are in the cart, or None
    cart_confidence: float = 0.0        # when the badge could not be read

    @property
    def key(self) -> Tuple[str, int]:
        return self.track, self.level


@dataclass
class NotepadReading:
    """The info notepad's "N / M" for the gag last clicked or hovered.

    ``maximum`` is the per-gag carry cap, which is the only thing here worth
    acting on: it is why clicking a cell a sixth time can do nothing.  Both
    fields are None unless read confidently -- the notepad describes ONE gag
    and the module never knows for certain which, so it is corroboration, not
    a source of truth.
    """

    box: Tuple[int, int, int, int]
    selected: Optional[int] = None
    maximum: Optional[int] = None
    confidence: float = 0.0


@dataclass
class GagShopState:
    """Everything the shop screen says this frame."""

    present: bool
    score: float                        # distinct track bars found, 0..1
    cells: Dict[Tuple[str, int], GagCell] = field(default_factory=dict)
    jellybeans: Optional[int] = None
    jellybean_confidence: float = 0.0
    notepad: Optional[NotepadReading] = None
    confirm_point: Optional[Tuple[int, int]] = None
    discard_point: Optional[Tuple[int, int]] = None

    def cell(self, track: str, level: int) -> Optional[GagCell]:
        return self.cells.get((track, level))

    def unlocked(self) -> List[GagCell]:
        return [c for c in self.cells.values() if c.unlocked]

    def describe(self) -> str:
        if not self.present:
            return "gag shop: not open"
        have = ", ".join(
            f"{c.track[0]}{c.level}"
            + ("" if c.cart in (None, 0) else f"+{c.cart}")
            for c in sorted(self.unlocked(), key=lambda c: (c.track, c.level))
        )
        beans = "?" if self.jellybeans is None else self.jellybeans
        return f"gag shop: {beans} beans; {have or 'nothing unlocked'}"


@dataclass
class TaskOffer:
    """One card in an NPC's task panel."""

    index: int                          # top to bottom, 0-based
    choose_point: Tuple[int, int]       # frame pixels -- where to click
    card_box: Tuple[int, int, int, int]
    just_for_fun: bool = False
    blue_pixels: int = 0                # evidence behind ``just_for_fun``
    green_frac: float = 0.0             # pale-green poster => COMPLETE
    task: Optional[Any] = None          # task_reader.Task, once parsed

    @property
    def complete_card(self) -> bool:
        return self.green_frac >= GREEN_CARD_FRAC

    @property
    def selectable(self) -> bool:
        """False for anything the bot must not click Choose on.

        Only the just-for-fun marker rejects here.  Whether a *parsed* task is
        one the planner can route is `task_resolver`'s question, not this
        module's, and answering it here would mean refusing cards for reasons
        the caller cannot see.
        """
        return not self.just_for_fun

    def describe(self) -> str:
        bits = [f"[{self.index}]"]
        if self.just_for_fun:
            bits.append("JUST FOR FUN (skip)")
        if self.task is not None:
            kind = getattr(self.task, "kind", "?")
            bits.append(str(kind))
            for attr in ("cog", "item", "npc", "summary"):
                val = getattr(self.task, attr, None)
                if val:
                    bits.append(f"{attr}={val}")
                    break
            count = getattr(self.task, "count", None)
            if count:
                bits.append(f"x{count}")
        elif not self.just_for_fun:
            bits.append("unparsed")
        return " ".join(bits)


@dataclass
class TaskPanelState:
    """An NPC's ToonTask panel: the cards on it and the buttons around it."""

    present: bool
    kind: str = TASK_UNSURE             # TASK_CHOICE / TASK_RETURN / TASK_UNSURE
    panel_box: Optional[Tuple[int, int, int, int]] = None
    offers: List[TaskOffer] = field(default_factory=list)
    cancel_point: Optional[Tuple[int, int]] = None

    @property
    def selectable(self) -> List[TaskOffer]:
        """Cards the bot may click Choose on -- which depends on the SCREEN.

        The just-for-fun marker means "this task cannot advance the toon's
        story", and that is a reason not to ACCEPT one. It is not a reason to
        refuse to HAND ONE IN: on a RETURN panel the toon has already done the
        work and Choose collects the reward. The two screens get opposite
        leniencies everywhere else in this stack for exactly this reason, and
        this property was the one place that forgot.

        Live 2026-08-05: "COMPLETE / Return to: 4 Pencil Pushers / HQ Officer,
        Reward: 40 jellybeans" -- a finished, pale-green, just-for-fun card on
        a correctly-identified RETURN panel. Every trip to Toon HQ read it,
        refused the only card ("none of the 1 card(s) are selectable (all
        just-for-fun)"), walked back out, and the task list came back
        unchanged; `--auto` parked the run on its third identical lap.
        """
        if self.kind == TASK_RETURN:
            return list(self.offers)
        return [o for o in self.offers if o.selectable]

    def describe(self) -> str:
        if not self.present:
            return "task panel: not open"
        head = f"task panel ({self.kind}), {len(self.offers)} card(s)"
        return "; ".join([head] + [o.describe() for o in self.offers])


@dataclass
class DialogueState:
    """An NPC's speech balloon, and whether it is waiting to be clicked.

    ``has_button`` is the actionable half.  A balloon carrying a page button is
    a click-to-continue line and :attr:`click_point` says where; a balloon
    without one is the NPC talking *at* a panel that is either already up or
    about to be, and clicking it achieves nothing.  Both reference task screens
    show exactly that -- a panel plus a button-less balloon.

    ``button_kind`` is :data:`BUTTON_FORWARD` or :data:`BUTTON_CLOSE`.  Nothing
    decides on it -- both are "click here", and the conversation ends the same
    way either way, when the balloon stops coming back -- but a run watching its
    own console wants to know which of the two it just pressed, and the CLOSE
    cross is the one whose absence stranded a whole live visit.
    """

    present: bool
    box: Optional[Tuple[int, int, int, int]] = None   # x0, y0, x1, y1
    has_button: bool = False
    button_point: Optional[Tuple[int, int]] = None
    button_kind: Optional[str] = None
    confidence: float = 0.0
    ink: float = 0.0
    ring_dark: float = 0.0
    coord_confidence: float = 0.0     # why a rejected candidate was rejected

    @property
    def click_point(self) -> Optional[Tuple[int, int]]:
        """Where to click to advance -- the page button, or nothing."""
        return self.button_point if self.has_button else None

    @property
    def closes_conversation(self) -> bool:
        """True when the button on this balloon is the CLOSE cross."""
        return self.has_button and self.button_kind == BUTTON_CLOSE

    def describe(self) -> str:
        if not self.present:
            return "dialogue: none"
        where = f" at {self.box}" if self.box else ""
        if self.has_button:
            what = ("last line, click to close"
                    if self.button_kind == BUTTON_CLOSE else "click-to-continue")
            return f"dialogue: {what}{where}"
        return f"dialogue: balloon up, no page button{where}"


@dataclass
class CancelButtonState:
    """The game's standard cancel disc, and where to click it.

    ``point`` is the disc that was FOUND, in frame pixels -- never a
    remembered fraction.  These panels are drawn wherever their owner puts
    them, and a click aimed at yesterday's panel is exactly the unconfirmed
    click FM-43 is about.
    """

    present: bool
    point: Optional[Tuple[int, int]] = None
    box: Optional[Tuple[int, int, int, int]] = None   # x0, y0, x1, y1
    score: float = 0.0                                # masked template match
    pale: float = 0.0                                 # evidence, for the log

    def describe(self) -> str:
        if not self.present:
            return "cancel button: none"
        return f"cancel button at {self.point} ({self.score:.3f})"


@dataclass
class UiReading:
    """What :func:`identify` made of one frame.

    ``dialogue`` is only filled in when neither panel matched.  A balloon is
    routinely up ALONGSIDE a task panel, but the panel is what the caller must
    act on, so paying for the balloon scan in that case would buy nothing.
    """

    kind: str
    confidence: float = 0.0
    gag_shop: Optional[GagShopState] = None
    task_panel: Optional[TaskPanelState] = None
    dialogue: Optional[DialogueState] = None
    cancel: Optional[CancelButtonState] = None

    @property
    def click_point(self) -> Optional[Tuple[int, int]]:
        """Where a caller with a mouse should click, for the two kinds that
        are answered by ONE click: a page button, or a cancel disc."""
        if self.kind == UI_DIALOGUE and self.dialogue is not None:
            return self.dialogue.click_point
        if self.kind == UI_DISMISSABLE and self.cancel is not None:
            return self.cancel.point
        return None

    def describe(self) -> str:
        if self.kind == UI_GAG_SHOP and self.gag_shop is not None:
            return self.gag_shop.describe()
        if self.kind == UI_TASK_PANEL and self.task_panel is not None:
            return self.task_panel.describe()
        if self.kind == UI_DIALOGUE and self.dialogue is not None:
            return self.dialogue.describe()
        if self.kind == UI_DISMISSABLE and self.cancel is not None:
            return f"a screen I cannot name, with a {self.cancel.describe()}"
        return f"ui: {self.kind.lower()}"


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def _hsv(frame: np.ndarray) -> np.ndarray:
    return cv.cvtColor(frame, cv.COLOR_BGR2HSV)


def _point(frame: np.ndarray, frac: Sequence[float]) -> Tuple[int, int]:
    h, w = frame.shape[:2]
    return int(round(frac[0] * w)), int(round(frac[1] * h))


def _box(frame: np.ndarray, frac: Sequence[float]) -> Tuple[int, int, int, int]:
    """(x0, y0, x1, y1) fractions -> clipped frame pixels."""
    h, w = frame.shape[:2]
    x0 = int(round(frac[0] * w))
    y0 = int(round(frac[1] * h))
    x1 = int(round(frac[2] * w))
    y1 = int(round(frac[3] * h))
    x0, x1 = max(0, min(x0, w)), max(0, min(x1, w))
    y0, y1 = max(0, min(y0, h)), max(0, min(y1, h))
    return x0, y0, x1, y1


def _usable(frame: Optional[np.ndarray]) -> bool:
    return (frame is not None and getattr(frame, "size", 0) > 0
            and frame.ndim == 3 and frame.shape[2] >= 3)


def _hue_gap(a: float, b: float) -> float:
    """Circular distance between two OpenCV hues (0..179)."""
    d = abs(float(a) - float(b)) % 180.0
    return min(d, 180.0 - d)


def _match_digits(mask: np.ndarray, *, min_blob: int = 0,
                  height_ratio: float = 0.0) -> Tuple[Optional[int], float]:
    """Segment a binary mask into digit blobs and read them left to right.

    `laff_reader`'s glyph atlas only pre-renders whole numbers 0..199, so
    anything that can exceed that -- a jellybean balance -- has to be read a
    digit at a time.  ``height_ratio`` drops blobs far shorter than the tallest
    one, which is what keeps the jar's jellybean speckle out of its own
    balance.
    """
    from ttbot.perception.laff_reader import _Atlas

    m = mask.astype(np.uint8)
    n, _, stats, _ = cv.connectedComponentsWithStats(m)
    blobs = [
        (int(stats[i][0]), int(stats[i][1]), int(stats[i][2]), int(stats[i][3]))
        for i in range(1, n) if int(stats[i][4]) >= min_blob
    ]
    if not blobs:
        return None, 0.0
    if height_ratio > 0:
        tallest = max(b[3] for b in blobs)
        blobs = [b for b in blobs if b[3] >= height_ratio * tallest]
    blobs.sort(key=lambda b: b[0])
    atlas = _Atlas.get()
    digits, scores = [], []
    for x, y, w, h in blobs:
        ch, score = atlas.match_digit(m[y:y + h, x:x + w].astype(bool))
        if ch is None:
            return None, 0.0
        digits.append(ch)
        scores.append(float(score))
    try:
        value = int("".join(digits))
    except ValueError:
        return None, 0.0
    return value, float(min(scores))


# ---------------------------------------------------------------------------
# Gag shop
# ---------------------------------------------------------------------------

def _bar_hues(frame: np.ndarray) -> List[Optional[float]]:
    """Median hue of each track bar, or None where the row is not a bar."""
    h, w = frame.shape[:2]
    hsv = _hsv(frame)
    out: List[Optional[float]] = []
    x0, x1 = int(BAR_X_FRAC[0] * w), int(BAR_X_FRAC[1] * w)
    for row in range(len(GAG_TRACKS)):
        cy = (ROW0_Y_FRAC + ROW_PITCH_FRAC * row) * h
        y0 = int(round(cy + BAR_DY_FRAC[0] * h))
        y1 = int(round(cy + BAR_DY_FRAC[1] * h))
        y0, y1 = max(0, y0), min(h, y1)
        if y1 <= y0 or x1 <= x0:
            out.append(None)
            continue
        band = hsv[y0:y1, x0:x1].reshape(-1, 3)
        if band.size == 0:
            out.append(None)
            continue
        sat, val = float(np.median(band[:, 1])), float(np.median(band[:, 2]))
        if sat < BAR_MIN_SAT or val < BAR_MIN_VAL:
            out.append(None)
            continue
        out.append(float(np.median(band[:, 0])))
    return out


def confirm_tick_score(frame: np.ndarray) -> float:
    """Blue fraction where the shop's confirm tick sits."""
    x0, y0, x1, y1 = _box(frame, CONFIRM_ROI_FRAC)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    hsv = _hsv(frame[y0:y1, x0:x1])
    blue = ((hsv[:, :, 0] >= CONFIRM_HUE[0]) & (hsv[:, :, 0] <= CONFIRM_HUE[1])
            & (hsv[:, :, 1] > CONFIRM_MIN_SAT)
            & (hsv[:, :, 2] > CONFIRM_MIN_VAL))
    return float(blue.mean())


def detect_gag_shop(frame: Optional[np.ndarray]) -> float:
    """0..1 -- how much the frame looks like the gag shop counter.

    The score is the fraction of the seven track rows that are bars of
    mutually DISTINCT hues.  Distinctness is what rules out a wall, a floor or
    any other big flat expanse: those give seven rows of the same colour.

    **The bars alone are not enough, because the Shticker book's gag page has
    them too.**  That page is the same seven tracks in the same order, just at
    a different pitch, and it scored 0.71 here -- high enough to pass -- as did
    the book's MAP page, whose rails and picture happened to land five distinct
    hues on these row centres.  Confusing the two would be expensive in a
    specific way: the book is reachable at any moment (`book_reset` opens it
    for every reset and `gag_reader` for every stock read), and the shop's
    click points over a book page land on the page-turn arrows.  So the tick
    -- a big saturated blue slab the book has nothing like, measured 0.72 here
    against 0.00 on both book pages -- is a hard gate rather than a
    contributing term: it is evidence of the SHOP specifically, where the bars
    are only evidence of gags.
    """
    if not _usable(frame):
        return 0.0
    assert frame is not None
    if confirm_tick_score(frame) < CONFIRM_MIN_FRAC:
        return 0.0
    hues = [x for x in _bar_hues(frame) if x is not None]
    distinct: List[float] = []
    for hue in hues:
        if all(_hue_gap(hue, seen) > BAR_HUE_DISTINCT for seen in distinct):
            distinct.append(hue)
    return len(distinct) / float(len(GAG_TRACKS))


def _cell_box(frame: np.ndarray, row: int,
              level: int) -> Tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    cx = (COL0_X_FRAC + COL_PITCH_FRAC * (level - 1)) * w
    cy = (ROW0_Y_FRAC + ROW_PITCH_FRAC * row) * h
    hw, hh = CELL_W_FRAC * w / 2.0, CELL_H_FRAC * h / 2.0
    return (int(round(cx - hw)), int(round(cy - hh)),
            int(round(cx + hw)), int(round(cy + hh)))


def _cell_unlocked(hsv: np.ndarray, box: Tuple[int, int, int, int],
                   bar_hue: Optional[float]) -> bool:
    """True when the cell holds a gag tile rather than bare track bar.

    Two signals, and BOTH are needed (see the module docstring): enough of the
    cell in the tile's blue band, and that blue distinguishable from this
    row's own bar colour.  SOUND is why -- its bar is blue, so signal one
    alone reports a locked SOUND row as fully stocked; DROP is why signal two
    alone is not enough either, its cyan bar sitting only ten degrees off the
    tile.
    """
    x0, y0, x1, y1 = box
    sub = hsv[y0:y1, x0:x1]
    if sub.size == 0:
        return False
    tile = ((sub[:, :, 0] >= TILE_HUE[0]) & (sub[:, :, 0] <= TILE_HUE[1])
            & (sub[:, :, 1] > TILE_MIN_SAT))
    if float(tile.mean()) < TILE_MIN_FRAC:
        return False
    if bar_hue is None:
        return True
    hue = float(np.median(sub[:, :, 0][tile])) if tile.any() else 0.0
    return _hue_gap(hue, bar_hue) > BAR_HUE_TOLERANCE


def read_cart_badge(frame: np.ndarray, row: int,
                    level: int) -> Tuple[Optional[int], float]:
    """(count for one cell, confidence); (None, score) when unsure.

    **It is what the toon CARRIES, not what is in the cart** -- measured
    2026-08-07 on ``reference_ui/gag_shop_filled_example*.png``, where the
    badges read THROW 0/0/5/5 and SQUIRT 0/0/5/5 against that screen's own
    sticky note reading "Total gags **20** / 25", with a cart nobody had
    touched; the second capture sums to 24 against a note of 24.  The name is
    kept because every caller only ever uses the DIFFERENCE across a click,
    which is the same number either way -- but the distinction matters to
    anyone reaching for this to learn the toon's stock, because it means the
    counter itself knows it and the book survey is not the only source.

    Abstains rather than guessing, for the same reason `gag_reader` does: the
    glyph is about six pixels at 800x600, which is the recognition noise
    floor.  The asymmetry that makes abstention safe here lives in the caller
    -- `indoor_ui_actions.IndoorUiActions.buy` never re-clicks on an unread
    badge, because a jellybean spent twice cannot be un-spent.
    """
    h, w = frame.shape[:2]
    cx = (COL0_X_FRAC + COL_PITCH_FRAC * (level - 1)) * w
    cy = (ROW0_Y_FRAC + ROW_PITCH_FRAC * row) * h
    x0 = int(round(cx + BADGE_DX_FRAC[0] * w))
    x1 = int(round(cx + BADGE_DX_FRAC[1] * w))
    y0 = int(round(cy + BADGE_DY_FRAC[0] * h))
    y1 = int(round(cy + BADGE_DY_FRAC[1] * h))
    if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
        return None, 0.0
    hsv = _hsv(frame[y0:y1, x0:x1])
    mask = (hsv[:, :, 1] < BADGE_SAT_MAX) & (hsv[:, :, 2] > BADGE_VAL_MIN)
    if not mask.any():
        return None, 0.0
    ys, xs = np.nonzero(mask)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    big = cv.resize(crop.astype(np.uint8),
                    (crop.shape[1] * 8, crop.shape[0] * 8),
                    interpolation=cv.INTER_NEAREST).astype(bool)
    from ttbot.perception.laff_reader import _Atlas
    value, score = _Atlas.get().match_number(big, 0, 99)
    if value is None or score < MIN_DIGIT_CONFIDENCE:
        return None, float(score or 0.0)
    return int(value), float(score)


def read_jellybeans(frame: np.ndarray) -> Tuple[Optional[int], float]:
    """The balance painted in the gumball jar, or (None, 0.0)."""
    x0, y0, x1, y1 = _box(frame, JAR_ROI_FRAC)
    if x1 <= x0 or y1 <= y0:
        return None, 0.0
    hsv = _hsv(frame[y0:y1, x0:x1])
    mask = ((hsv[:, :, 0] >= BEAN_HUE[0]) & (hsv[:, :, 0] <= BEAN_HUE[1])
            & (hsv[:, :, 1] > BEAN_MIN_SAT) & (hsv[:, :, 2] > BEAN_MIN_VAL))
    return _match_digits(mask, min_blob=BEAN_MIN_BLOB,
                         height_ratio=BEAN_HEIGHT_RATIO)


def read_notepad(frame: np.ndarray) -> NotepadReading:
    """The notepad's "N / M" for whichever gag it is describing."""
    box = _box(frame, NOTEPAD_ROI_FRAC)
    cx0, cy0, cx1, cy1 = _box(frame, NOTEPAD_COUNT_ROI_FRAC)
    out = NotepadReading(box=box)
    if cx1 <= cx0 or cy1 <= cy0:
        return out
    sub = frame[cy0:cy1, cx0:cx1]
    gray = cv.cvtColor(sub, cv.COLOR_BGR2GRAY)
    mask = gray < 150                          # blue-grey text on cream
    n, _, stats, _ = cv.connectedComponentsWithStats(mask.astype(np.uint8))
    blobs = [(int(stats[i][0]), int(stats[i][1]), int(stats[i][2]),
              int(stats[i][3])) for i in range(1, n) if int(stats[i][4]) >= 8]
    if len(blobs) < 3:                         # want at least "N", "/", "M"
        return out
    blobs.sort(key=lambda b: b[0])
    tallest = max(b[3] for b in blobs)
    digits = [b for b in blobs if b[3] >= 0.7 * tallest]
    if len(digits) < 3:
        return out
    from ttbot.perception.laff_reader import _Atlas
    atlas = _Atlas.get()
    # The slash is the middle blob; the numbers are what flank it.
    left, right = digits[0], digits[-1]
    vals, scores = [], []
    for x, y, w, h in (left, right):
        ch, score = atlas.match_digit(mask[y:y + h, x:x + w])
        if ch is None or score < MIN_DIGIT_CONFIDENCE:
            return out
        vals.append(int(ch))
        scores.append(float(score))
    out.selected, out.maximum = vals[0], vals[1]
    out.confidence = float(min(scores))
    return out


def read_gag_shop(frame: Optional[np.ndarray], *,
                  read_counts: bool = True) -> GagShopState:
    """Parse a gag-shop frame into a :class:`GagShopState`.

    ``read_counts=False`` skips the per-cell badge and the jar, which is the
    cheap path for "is the shop still up?" polling between clicks.
    """
    score = detect_gag_shop(frame)
    if not _usable(frame) or score < MIN_TRACK_BARS / float(len(GAG_TRACKS)):
        return GagShopState(present=False, score=score)

    assert frame is not None
    hsv = _hsv(frame)
    bars = _bar_hues(frame)
    cells: Dict[Tuple[str, int], GagCell] = {}
    for row, track in enumerate(GAG_TRACKS):
        for level in range(1, GAG_LEVELS + 1):
            box = _cell_box(frame, row, level)
            unlocked = _cell_unlocked(hsv, box, bars[row])
            centre = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
            cell = GagCell(track=track, level=level, unlocked=unlocked,
                           centre=centre, box=box)
            if unlocked and read_counts:
                cell.cart, cell.cart_confidence = read_cart_badge(
                    frame, row, level)
            cells[(track, level)] = cell

    state = GagShopState(
        present=True,
        score=score,
        cells=cells,
        confirm_point=_point(frame, CONFIRM_FRAC),
        discard_point=_point(frame, DISCARD_FRAC),
    )
    if read_counts:
        state.jellybeans, state.jellybean_confidence = read_jellybeans(frame)
        state.notepad = read_notepad(frame)
    return state


# ---------------------------------------------------------------------------
# Task panel
# ---------------------------------------------------------------------------

def _button_yellow(frame: np.ndarray) -> np.ndarray:
    """The bright yellow of a Choose / Cancel button.

    SATURATION is what does the work here, not brightness.  The panel these
    buttons sit on is a warm tan and the cards on it are cream or pale green,
    all of which are bright and yellowish enough to pass a
    lightness-and-channel-order test like `book_reset._button_yellow_mask` --
    and when they do, the panel floods into one component that swallows the
    very buttons being looked for (measured: the return panel came back as a
    single 253x291 blob with no Choose button in it).  The buttons measure
    hue 30 at saturation ~219; the tan, the cream and the pale green all sit
    below saturation 75, and the dark brown border below hue 20.
    """
    hsv = _hsv(frame)
    return ((hsv[:, :, 0] >= BUTTON_HUE[0]) & (hsv[:, :, 0] <= BUTTON_HUE[1])
            & (hsv[:, :, 1] > BUTTON_MIN_SAT)
            & (hsv[:, :, 2] > BUTTON_MIN_VAL))


def find_task_buttons(
    frame: Optional[np.ndarray],
) -> Tuple[List[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]]]:
    """(Choose buttons top-to-bottom, Cancel button) in frame pixels.

    The panel itself is never segmented.  Its border is a thin dark-green
    stroke that merges with whatever green scenery is behind it, and its cards
    abut each other closely enough that a parchment mask closes them into one
    blob -- both were tried against the reference captures and both failed.
    The buttons do not have either problem: they are small, bright, uniform,
    and there is exactly one Choose per card.
    """
    if not _usable(frame):
        return [], None
    assert frame is not None
    h, w = frame.shape[:2]
    mask = _button_yellow(frame).astype(np.uint8) * 255
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv.connectedComponentsWithStats(mask)

    chooses: List[Tuple[int, int, int, int]] = []
    cancels: List[Tuple[int, int, int, int]] = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if x + bw > BUTTON_MAX_X_FRAC * w:
            continue                            # the panel is left-anchored
        if area < 0.35 * bw * bh:               # a button is a solid slab
            continue
        if (CHOOSE_W_FRAC[0] * w <= bw <= CHOOSE_W_FRAC[1] * w
                and CHOOSE_H_FRAC[0] * h <= bh <= CHOOSE_H_FRAC[1] * h):
            chooses.append((x, y, bw, bh))
        elif (CANCEL_W_FRAC[0] * w <= bw <= CANCEL_W_FRAC[1] * w
                and CANCEL_H_FRAC[0] * h <= bh <= CANCEL_H_FRAC[1] * h):
            cancels.append((x, y, bw, bh))

    chooses.sort(key=lambda b: b[1])
    # The Cancel button sits below every card; if more than one candidate
    # survived, the lowest is the real one.
    cancel = max(cancels, key=lambda b: b[1]) if cancels else None
    return chooses, cancel


def _card_box(frame: np.ndarray,
              choose: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    h, w = frame.shape[:2]
    cx = choose[0] + choose[2] / 2.0
    cy = choose[1] + choose[3] / 2.0
    x0 = int(round(cx + CARD_DX_FRAC[0] * w))
    x1 = int(round(cx + CARD_DX_FRAC[1] * w))
    y0 = int(round(cy + CARD_DY_FRAC[0] * h))
    y1 = int(round(cy + CARD_DY_FRAC[1] * h))
    return (max(0, x0), max(0, y0), min(w, x1), min(h, y1))


def is_just_for_fun(card_bgr: np.ndarray) -> Tuple[bool, int]:
    """(marked, blue pixel count) for one card crop.

    See the module docstring for why this is a pixel count and not OCR, and
    why it has to be asked before the card is parsed rather than after.
    """
    if not _usable(card_bgr):
        return False, 0
    ch, cw = card_bgr.shape[:2]
    x0 = int(JFF_WINDOW[0] * cw)
    y0 = int(JFF_WINDOW[1] * ch)
    x1 = int(JFF_WINDOW[2] * cw)
    y1 = int(JFF_WINDOW[3] * ch)
    if x1 <= x0 or y1 <= y0:
        return False, 0
    hsv = _hsv(card_bgr[y0:y1, x0:x1])
    blue = ((hsv[:, :, 0] >= JFF_HUE[0]) & (hsv[:, :, 0] <= JFF_HUE[1])
            & (hsv[:, :, 1] > JFF_MIN_SAT) & (hsv[:, :, 2] > JFF_MIN_VAL))
    count = int(blue.sum())
    return count >= JFF_MIN_PIXELS, count


def _green_frac(card_bgr: np.ndarray) -> float:
    """Pale-green fraction -- a COMPLETE poster against a cream one."""
    if not _usable(card_bgr):
        return 0.0
    hsv = _hsv(card_bgr)
    green = ((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] < 90)
             & (hsv[:, :, 1] > 40) & (hsv[:, :, 2] > 110))
    return float(green.mean())


def detect_task_panel(frame: Optional[np.ndarray]) -> TaskPanelState:
    """Find an NPC task panel and its cards, WITHOUT parsing them.

    Cheap: colour and geometry only, no OCR.  It still fills in
    ``just_for_fun`` and the choice/return ``kind``, because both come off the
    card's pixels -- so a caller that only needs "may I click Choose here?"
    never has to pay for a parse.
    """
    chooses, cancel = find_task_buttons(frame)
    if not chooses or not _usable(frame):
        return TaskPanelState(present=False)
    assert frame is not None

    offers: List[TaskOffer] = []
    for index, choose in enumerate(chooses):
        box = _card_box(frame, choose)
        crop = frame[box[1]:box[3], box[0]:box[2]]
        marked, blue = is_just_for_fun(crop)
        offers.append(TaskOffer(
            index=index,
            choose_point=(choose[0] + choose[2] // 2,
                          choose[1] + choose[3] // 2),
            card_box=box,
            just_for_fun=marked,
            blue_pixels=blue,
            green_frac=_green_frac(crop),
        ))

    xs = [o.card_box[0] for o in offers] + ([cancel[0]] if cancel else [])
    ys = [o.card_box[1] for o in offers]
    x1s = [o.card_box[2] for o in offers] + (
        [cancel[0] + cancel[2]] if cancel else [])
    y1s = [o.card_box[3] for o in offers] + (
        [cancel[1] + cancel[3]] if cancel else [])
    panel_box = (min(xs), min(ys), max(x1s), max(y1s))

    if offers and all(o.complete_card for o in offers):
        kind = TASK_RETURN
    elif offers and not any(o.complete_card for o in offers):
        kind = TASK_CHOICE
    else:
        kind = TASK_UNSURE

    return TaskPanelState(
        present=True,
        kind=kind,
        panel_box=panel_box,
        offers=offers,
        cancel_point=((cancel[0] + cancel[2] // 2, cancel[1] + cancel[3] // 2)
                      if cancel else None),
    )


def parse_offers(frame: np.ndarray, state: TaskPanelState, *,
                 reader: Any = None, skip_just_for_fun: bool = True,
                 ) -> TaskPanelState:
    """Fill in each offer's ``task`` by running `task_reader` over its card.

    Mutates and returns ``state``.  This is the expensive half -- it is OCR --
    which is why it is a separate call from :func:`detect_task_panel`.

    ``skip_just_for_fun`` leaves marked cards unparsed, which is both cheaper
    and safer: those cards carry headers ("CATCH") that are in no vocabulary,
    so parsing them produces a confident-looking reading of the wrong kind,
    and nothing downstream is allowed to act on them anyway.

    `task_reader` is imported HERE rather than at module scope to keep the
    PaddleOCR/torch cuDNN clash at arm's length -- see the module docstring.
    """
    from ttbot.tasks import task_reader
    if reader is None:
        reader = task_reader.default_reader()
    for offer in state.offers:
        if skip_just_for_fun and offer.just_for_fun:
            continue
        x0, y0, x1, y1 = offer.card_box
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        try:
            offer.task = task_reader.parse_card(crop, reader)
        except Exception:                      # a bad crop must not kill a tick
            offer.task = None
    return state


def read_task_panel(frame: Optional[np.ndarray], *, parse: bool = True,
                    reader: Any = None) -> TaskPanelState:
    """Detect the panel and (by default) parse every card on it."""
    state = detect_task_panel(frame)
    if state.present and parse and frame is not None:
        parse_offers(frame, state, reader=reader)
    return state


# ---------------------------------------------------------------------------
# Dialogue balloon
# ---------------------------------------------------------------------------

_COORD_DETECTOR: Any = None


def _coordinate_detector() -> Any:
    """The F1 panel reader, built once and cached.

    Imported lazily and never required: a machine with no font file still gets
    balloon detection, it just loses the thought-bubble rejection.  Which is
    the right way round -- the rejection is a refinement, and a caller that
    cannot load the font would otherwise lose the whole feature.
    """
    global _COORD_DETECTOR
    if _COORD_DETECTOR is None:
        try:
            from ttbot.perception.coordinate_detector import CoordinateDetector
            _COORD_DETECTOR = CoordinateDetector()
        except Exception:                      # pragma: no cover - font absent
            _COORD_DETECTOR = False
    return _COORD_DETECTOR or None


def coordinate_panel_score(frame: np.ndarray,
                           box: Tuple[int, int, int, int]) -> float:
    """How much the text inside ``box`` reads as the F1 coordinate panel.

    The one test that separates a thought bubble from a speech balloon, and it
    costs no new calibration because it is the reader the run already depends
    on.  Scored on the reference captures at 0.000 for every speech balloon and
    0.715 / 0.846 / 0.895 for every thought bubble.

    The glyph size gates inside `coordinate_detector` are absolute pixels
    calibrated at 800x600, so a frame captured at some other size is scaled to
    the reference before the box is offered to it -- exactly as
    `street_runtime.CoordinateReader` does for the live read.
    """
    detector = _coordinate_detector()
    if detector is None:
        return 0.0
    h, w = frame.shape[:2]
    image = frame
    x0, y0, x1, y1 = box
    if (w, h) != (REF_W, REF_H):
        sx, sy = REF_W / float(w), REF_H / float(h)
        image = cv.resize(frame, (REF_W, REF_H), interpolation=cv.INTER_AREA)
        x0, x1 = int(round(x0 * sx)), int(round(x1 * sx))
        y0, y1 = int(round(y0 * sy)), int(round(y1 * sy))
    pad = 6
    roi = (max(0, x0 - pad), max(0, y0 - pad),
           min(image.shape[1], x1 + pad), min(image.shape[0], y1 + pad))
    if roi[2] - roi[0] < 8 or roi[3] - roi[1] < 8:
        return 0.0
    try:
        return float(detector.detect(image, roi).confidence)
    except Exception:                          # pragma: no cover - defensive
        return 0.0


def _filled(component: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """A component's outer contour, filled -- the balloon including its text.

    The white mask has the balloon's own lettering punched out of it, and the
    arrow is a hole in it too.  Everything downstream (the ink fraction, the
    arrow search) wants the SOLID shape, and the solid shape is also what keeps
    the tail's surrounding scenery out: a bounding box does not.
    """
    contours, _ = cv.findContours(component, cv.RETR_EXTERNAL,
                                  cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return component, None
    outer = max(contours, key=cv.contourArea)
    solid = np.zeros_like(component)
    cv.drawContours(solid, [outer], -1, 255, thickness=cv.FILLED)
    return solid, outer


def button_kind_for_hue(hue: float) -> Optional[str]:
    """Which page button a glyph of this hue is, or None for "not one".

    Split out so the bands can be exercised directly, without a frame: the hue
    is the entire difference between "another page follows" and "this is the
    last one", and getting one of them wrong is invisible until a live
    conversation will not end.

    THREE bands, not two, and the third is the awkward one: the close cross has
    a red resting state and a gold rollover state, and the gold is what the bot
    sees whenever its own pointer is still sitting where it clicked the page
    before (see :data:`BALLOON_BUTTON_CLOSE_HOT_HUE`).  Both are reported as
    :data:`BUTTON_CLOSE`, because they are one button.
    """
    if BALLOON_BUTTON_FORWARD_HUE[0] <= hue <= BALLOON_BUTTON_FORWARD_HUE[1]:
        return BUTTON_FORWARD
    if (hue >= BALLOON_BUTTON_CLOSE_HUE[0]
            or hue <= BALLOON_BUTTON_CLOSE_HUE[1]):
        return BUTTON_CLOSE
    if (BALLOON_BUTTON_CLOSE_HOT_HUE[0] <= hue
            <= BALLOON_BUTTON_CLOSE_HOT_HUE[1]):
        return BUTTON_CLOSE
    return None


def _find_button(
    hsv: np.ndarray, solid: np.ndarray, box: Tuple[int, int, int, int],
) -> Tuple[Optional[Tuple[int, int]], Optional[str]]:
    """The page button inside a filled balloon: (point, kind), or (None, None).

    The mask is saturation-and-value only; the hue is asked afterwards, per
    BLOB, by :func:`button_kind_for_hue`.  That ordering is the point -- a
    per-pixel hue band cannot express "either of two colours" without either
    unioning them into one wide band that also holds every other colour in
    between, or running the whole component pass twice.
    """
    x0, y0, x1, y1 = box
    sub = hsv[y0:y1, x0:x1]
    inside = solid[y0:y1, x0:x1] > 0
    if sub.size == 0 or not inside.any():
        return None, None
    paint = ((sub[:, :, 1] > BALLOON_BUTTON_MIN_SAT)
             & (sub[:, :, 2] > BALLOON_BUTTON_MIN_VAL) & inside)
    if not paint.any():
        return None, None
    n, labels, stats, centroids = cv.connectedComponentsWithStats(
        paint.astype(np.uint8))
    width, height = max(1, x1 - x0), max(1, y1 - y0)
    best: Optional[Tuple[float, Tuple[int, int], str]] = None
    for i in range(1, n):
        ax, ay, aw, ah, area = (int(v) for v in stats[i])
        if not BALLOON_BUTTON_AREA[0] <= area <= BALLOON_BUTTON_AREA[1]:
            continue
        if not (BALLOON_BUTTON_SIDE[0] <= aw <= BALLOON_BUTTON_SIDE[1]
                and BALLOON_BUTTON_SIDE[0] <= ah <= BALLOON_BUTTON_SIDE[1]):
            continue
        cx, cy = centroids[i]
        if (cx < BALLOON_BUTTON_MIN_X_FRAC * width
                or cy < BALLOON_BUTTON_MIN_Y_FRAC * height):
            continue
        # The MEDIAN hue of the blob, not any one pixel: both glyphs are ~7 px
        # across with an anti-aliased skirt, and the skirt is whatever the
        # paper underneath it is.
        kind = button_kind_for_hue(float(np.median(sub[:, :, 0][labels == i])))
        if kind is None:
            continue
        # Furthest right wins: the button is the rightmost thing on the balloon.
        if best is None or cx > best[0]:
            best = (float(cx), (x0 + int(round(cx)), y0 + int(round(cy))), kind)
    return (None, None) if best is None else (best[1], best[2])


def detect_dialogue(frame: Optional[np.ndarray], *,
                    reject_coordinate_panel: bool = True) -> DialogueState:
    """Find an NPC speech balloon and say whether it wants a click.

    Colour and geometry only -- no OCR, no template, nothing that has to be
    re-calibrated when the dialogue text changes.  The balloon is a white blob
    with a black stroke around it and dark text in it; the whole difficulty is
    that the F1 coordinate panel is the same description, which is what
    ``reject_coordinate_panel`` answers (see :func:`coordinate_panel_score`).
    Pass it False only to see what the geometry alone would have accepted.
    """
    if not _usable(frame):
        return DialogueState(present=False)
    assert frame is not None
    h, w = frame.shape[:2]
    hsv = _hsv(frame)
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    white = ((hsv[:, :, 1] < BALLOON_SAT_MAX)
             & (hsv[:, :, 2] > BALLOON_VAL_MIN)).astype(np.uint8) * 255
    white = cv.morphologyEx(white, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv.connectedComponentsWithStats(white)

    frame_area = float(w * h)
    best: Optional[DialogueState] = None
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if not (BALLOON_MIN_AREA_FRAC * frame_area <= area
                <= BALLOON_MAX_AREA_FRAC * frame_area):
            continue
        if not (BALLOON_MIN_W_FRAC * w <= bw <= BALLOON_MAX_W_FRAC * w):
            continue
        if not (BALLOON_MIN_H_FRAC * h <= bh <= BALLOON_MAX_H_FRAC * h):
            continue
        if bw < BALLOON_MIN_ASPECT * bh:
            continue
        if (x <= BALLOON_EDGE_MARGIN or y <= BALLOON_EDGE_MARGIN
                or x + bw >= w - BALLOON_EDGE_MARGIN
                or y + bh >= h - BALLOON_EDGE_MARGIN):
            continue
        if area < BALLOON_MIN_FILL * bw * bh:
            continue
        component = (labels == i).astype(np.uint8) * 255
        solid, _outer = _filled(component)
        inside = solid > 0
        # The black stroke, in a band just outside the filled shape.
        ring = (cv.dilate(solid, np.ones((BALLOON_RING_PX,
                                          BALLOON_RING_PX), np.uint8)) > 0)
        ring &= ~inside
        ring_dark = (float((gray[ring] < BALLOON_RING_MAX_VAL).mean())
                     if ring.any() else 0.0)
        if ring_dark < BALLOON_MIN_RING_DARK:
            continue
        ink = float((gray[inside] < 110).mean()) if inside.any() else 0.0
        if not BALLOON_MIN_INK <= ink <= BALLOON_MAX_INK:
            continue
        box = (x, y, x + bw, y + bh)
        coord_score = (coordinate_panel_score(frame, box)
                       if reject_coordinate_panel else 0.0)
        if coord_score >= COORD_PANEL_MIN_CONFIDENCE:
            continue                           # the F1 thought bubble
        point, kind = _find_button(hsv, solid, box)
        candidate = DialogueState(
            present=True,
            box=box,
            has_button=point is not None,
            button_point=point,
            button_kind=kind,
            confidence=float(min(1.0, ring_dark)),
            ink=ink,
            ring_dark=ring_dark,
            coord_confidence=coord_score,
        )
        # A button is decisive; between two button-less candidates take the
        # bigger, which is the balloon rather than any white furniture that
        # happened to clear the gates.
        if best is None:
            best = candidate
        elif candidate.has_button and not best.has_button:
            best = candidate
        elif candidate.has_button == best.has_button:
            assert best.box is not None
            if area > (best.box[2] - best.box[0]) * (best.box[3] - best.box[1]):
                best = candidate
    return best if best is not None else DialogueState(present=False)


# ---------------------------------------------------------------------------
# The cancel disc
# ---------------------------------------------------------------------------

_cancel_template: Any = None


def _cancel_templates() -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(template, circular mask) for the cancel disc, loaded once.

    None when the asset is missing, which degrades the whole feature to "no
    dismissable screen was ever seen" -- i.e. exactly the behaviour before
    FM-92 -- rather than to a wrong answer.
    """
    global _cancel_template
    if _cancel_template is None:
        img = cv.imread(CANCEL_TEMPLATE_PATH)
        if img is None or not img.size:                # pragma: no cover
            _cancel_template = False
        else:
            th, tw = img.shape[:2]
            mask = np.zeros((th, tw), np.uint8)
            cv.circle(mask, (tw // 2, th // 2),
                      int(min(th, tw) * CANCEL_TEMPLATE_MASK_FRAC), 255, -1)
            _cancel_template = (img, mask)
    return _cancel_template or None


def _cancel_candidates(frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
    """Round red blobs of button size, with pale ink centred in them.

    (x, y, w, h, pale_fraction) each.  This is the cheap half: it exists to
    hand the template a handful of boxes instead of a whole frame, and every
    gate in it was measured against the real discs on disk AND against the two
    impostors that matter -- the toon's own laff meter (see CANCEL_MAX_W_FRAC)
    and the magenta party balloon (see CANCEL_MEDIAN_HUE_TOLERANCE).  The
    third, the letter O, deliberately survives to the template: nothing about
    its colour or its shape is wrong (see CANCEL_TEMPLATE_MASK_FRAC).
    """
    h, w = frame.shape[:2]
    hsv = _hsv(frame)
    hue = hsv[:, :, 0].astype(np.int16)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    red = (((hue >= CANCEL_HUE[0]) | (hue <= CANCEL_HUE[1]))
           & (sat > CANCEL_MIN_SAT) & (val > CANCEL_MIN_VAL)).astype(np.uint8)
    red = cv.morphologyEx(red, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv.connectedComponentsWithStats(red)
    lo, hi = CANCEL_MIN_W_FRAC * w, CANCEL_MAX_W_FRAC * w
    out: List[Tuple[int, int, int, int, float]] = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if not (lo <= bw <= hi and lo <= bh <= hi):
            continue
        if not CANCEL_ASPECT[0] <= bw / float(bh) <= CANCEL_ASPECT[1]:
            continue
        # The FILLED blob: the white X is a hole in the red, so the raw
        # component is a ring and its own area says nothing about the shape.
        blob = labels[y:y + bh, x:x + bw] == i
        solid, outer = _filled(blob.astype(np.uint8))
        if outer is None:
            continue
        inside = solid > 0
        filled_area = int(inside.sum())
        if filled_area <= 0:
            continue
        roundness = filled_area / (np.pi * (bw / 2.0) * (bh / 2.0))
        if not CANCEL_ROUNDNESS[0] <= roundness <= CANCEL_ROUNDNESS[1]:
            continue
        if area / float(filled_area) < CANCEL_MIN_RED_SHARE:
            continue
        # SIGNED before the median, because this band wraps the origin: a
        # disc's pixels sit at 176..179 and 0..6 at once, and the median of
        # that as raw 0..179 is meaningless.
        hues = hue[y:y + bh, x:x + bw][blob].astype(np.float64)
        hues = np.where(hues > 90, hues - 180, hues)
        if abs(float(np.median(hues))) > CANCEL_MEDIAN_HUE_TOLERANCE:
            continue                          # magenta, not the disc's red
        sat_in = sat[y:y + bh, x:x + bw][inside]
        val_in = val[y:y + bh, x:x + bw][inside]
        pale = ((sat_in < CANCEL_PALE_SAT_RATIO * float(np.median(sat_in)))
                & (val_in > CANCEL_PALE_MIN_VAL))
        pale_frac = float(pale.mean())
        if not CANCEL_PALE_FRAC[0] <= pale_frac <= CANCEL_PALE_FRAC[1]:
            continue
        where = np.zeros((bh, bw), bool)
        where[inside] = pale
        ys, xs = np.nonzero(where)
        cx, cy = float(xs.mean()) / bw, float(ys.mean()) / bh
        if (abs(cx - 0.5) > CANCEL_PALE_CENTRE_TOLERANCE
                or abs(cy - 0.5) > CANCEL_PALE_CENTRE_TOLERANCE):
            continue
        out.append((x, y, bw, bh, pale_frac))
    return out


def detect_cancel_button(frame: Optional[np.ndarray]) -> CancelButtonState:
    """Find Toontown's standard cancel disc, wherever a panel has put it.

    See the constants block above for what this is for (FM-92) and why it is
    deliberately not a detector for any particular screen.  The answer is a
    CLICK POINT and nothing else: which panel is up is a question this cannot
    answer and does not need to.
    """
    if not _usable(frame):
        return CancelButtonState(present=False)
    assert frame is not None
    pair = _cancel_templates()
    if pair is None:                                   # pragma: no cover
        return CancelButtonState(present=False)
    template, mask = pair
    h, w = frame.shape[:2]
    best: Optional[CancelButtonState] = None
    for x, y, bw, bh, pale_frac in _cancel_candidates(frame):
        tmpl = cv.resize(template, (bw, bh))
        msk = cv.resize(mask, (bw, bh), interpolation=cv.INTER_NEAREST)
        pad = CANCEL_TEMPLATE_PAD
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
        crop = frame[y0:y1, x0:x1]
        if crop.shape[0] < bh or crop.shape[1] < bw:
            continue
        res = cv.matchTemplate(crop, tmpl, cv.TM_SQDIFF_NORMED, mask=msk)
        res = np.nan_to_num(res, nan=1.0, posinf=1.0, neginf=1.0)
        score = float(1.0 - res.min())
        if score < CANCEL_MATCH_THRESHOLD:
            continue
        if best is None or score > best.score:
            best = CancelButtonState(
                present=True,
                point=(x + bw // 2, y + bh // 2),
                box=(x, y, x + bw, y + bh),
                score=score,
                pale=pale_frac,
            )
    return best if best is not None else CancelButtonState(present=False)


# ---------------------------------------------------------------------------
# "What am I looking at?"
# ---------------------------------------------------------------------------

# Above this share of track bars, the frame IS the gag shop.
GAG_SHOP_ACCEPT = MIN_TRACK_BARS / float(len(GAG_TRACKS))


def identify(frame: Optional[np.ndarray], *, expect: Optional[str] = None,
             parse_tasks: bool = False, reader: Any = None,
             want_dialogue: bool = True,
             want_cancel: bool = True) -> UiReading:
    """Name the UI on screen, cheaply.

    ``expect`` is what the caller believes is about to appear -- the bot knows
    which NPC it walked up to and what kind of task sent it there -- and it only
    reorders the tests, never decides the answer.  That is the point: a wrong
    expectation costs one extra detector call, where letting it decide would
    have the bot clicking a gag grid that is really a task panel.

    ``parse_tasks`` runs OCR over any task cards found.  Off by default because
    identification happens every tick while a UI is up and parsing does not
    need to.

    **The panels outrank the balloon.**  An NPC talks while its panel is up --
    both reference task screens show one -- so the balloon is not evidence
    against a panel, and it is only scanned for once neither panel matched.
    That also makes the ordering above cheap: the balloon scan is the one that
    walks every white blob in the frame.

    **And the cancel disc ranks below everything**, because it is the weakest
    claim this module makes: :data:`UI_DISMISSABLE` says a screen is up and
    there is a way out of it, and nothing at all about which screen (FM-92).
    Every reader that could name one has already refused by the time it is
    asked.  ``want_cancel=False`` turns it off.
    """
    if not _usable(frame):
        return UiReading(kind=UI_NONE)

    order = [UI_GAG_SHOP, UI_TASK_PANEL]
    if expect in order:
        order.remove(expect)
        order.insert(0, expect)

    for kind in order:
        if kind == UI_GAG_SHOP:
            score = detect_gag_shop(frame)
            if score >= GAG_SHOP_ACCEPT:
                return UiReading(kind=UI_GAG_SHOP, confidence=score,
                                 gag_shop=read_gag_shop(frame))
        else:
            panel = detect_task_panel(frame)
            if panel.present:
                if parse_tasks and frame is not None:
                    parse_offers(frame, panel, reader=reader)
                return UiReading(kind=UI_TASK_PANEL, confidence=1.0,
                                 task_panel=panel)

    # DIALOGUE is reported only for a balloon that WANTS A CLICK.  That is not
    # timidity, it is what the measurement supports: over 2806 recorded street
    # and playground frames the button-bearing detection was wrong 0 times,
    # while bare balloon presence also picks up cog taunts on the street, the
    # coordinate thought bubble occluded down to one line, and the odd nametag.
    # Nothing is lost by it -- a button-LESS balloon is the NPC talking at a
    # panel, and both reference task screens show exactly that, so the panel
    # above is already the answer on those frames.  ``reading.dialogue`` still
    # carries the bare detection for the dashboard and the logs.
    dialogue = detect_dialogue(frame) if want_dialogue else None
    if dialogue is not None and dialogue.present and dialogue.has_button:
        return UiReading(kind=UI_DIALOGUE, confidence=dialogue.confidence,
                         dialogue=dialogue)

    # LAST, and only for a frame nothing above claimed: some screen this module
    # cannot NAME is up, and it is carrying the game's cancel disc (FM-92).
    # Last because it is the weakest statement here -- it says a way out exists
    # and nothing whatever about what it is a way out OF -- and because the
    # three panels that motivated it are none of the three above, so a frame
    # that reached this line has already been refused by every reader that
    # could have identified the screen properly.
    cancel = detect_cancel_button(frame) if want_cancel else None
    if cancel is not None and cancel.present:
        return UiReading(kind=UI_DISMISSABLE, confidence=cancel.score,
                         dialogue=dialogue, cancel=cancel)
    return UiReading(kind=UI_NONE, dialogue=dialogue, cancel=cancel)


# ---------------------------------------------------------------------------
# CLI (repo-standard pattern)
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("image", nargs="+", help="screenshot(s) to identify")
    ap.add_argument("--parse", action="store_true",
                    help="OCR any task cards found (slow: loads PaddleOCR)")
    args = ap.parse_args()

    for path in args.image:
        frame = cv.imread(path)
        if frame is None:
            print(f"{path}: could not read")
            continue
        reading = identify(frame, parse_tasks=args.parse)
        print(f"{path}: {reading.kind} ({reading.confidence:.2f})")
        print(f"    {reading.describe()}")
        if reading.gag_shop is not None:
            for cell in sorted(reading.gag_shop.unlocked(),
                               key=lambda c: (c.track, c.level)):
                print(f"    {cell.track:8s} L{cell.level} cart={cell.cart} "
                      f"({cell.cart_confidence:.2f}) at {cell.centre}")
        if reading.task_panel is not None:
            for offer in reading.task_panel.offers:
                print(f"    {offer.describe()}  choose@{offer.choose_point} "
                      f"blue={offer.blue_pixels} green={offer.green_frac:.2f}")
        if reading.dialogue is not None and reading.dialogue.present:
            d = reading.dialogue
            print(f"    button={d.button_point} ({d.button_kind}) "
                  f"ink={d.ink:.3f} ring={d.ring_dark:.2f} "
                  f"coord={d.coord_confidence:.3f}")
        if reading.cancel is not None and reading.cancel.present:
            c = reading.cancel
            print(f"    cancel={c.point} box={c.box} score={c.score:.3f} "
                  f"pale={c.pale:.3f}")


if __name__ == "__main__":
    main()
