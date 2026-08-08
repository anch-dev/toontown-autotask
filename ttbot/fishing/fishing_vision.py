"""Read the Toontown fishing dock off the screen.

The perception half of the fishing module: pure ``cv2``/``numpy``/stdlib
readers over a BGR frame.  No torch, no paddle, no OCR engine -- the same
discipline as `task_reader`'s crops and `gag_reader`'s badges, and for the
same reason: this runs inside the live loop's tick.

Everything here is calibrated on the nine 800x600 captures in
``reference_ui/fishing/`` (``ui``, ``arrow0-2``, ``point0-2``, ``caught``,
``fisherman_dialogue``) and expressed in FRAME FRACTIONS, so a window at
another size scales.  Where a number below is a pixel count it is a count in
the 800x600 reference and is converted through :data:`REF_W` / :data:`REF_H`.

What each reader is, and what it refuses
----------------------------------------

**The Cast button** (:func:`detect_cast_button`) is the fishing UI's presence
test AND the point every cast is pressed at, and it is POSITIVE: a red,
near-circular, near-solid disc in a band around the toon's chest.  Measured
over the six captures that show it, the disc is 26-28 x 27-29 px, area 582-606,
bbox fill 0.77-0.83, centred within 0.8 px of (399.6, 440.1).  The three other
saturated-red things on a fishing frame are all outside the band or the wrong
shape -- the jellybean jar's lid (60x21 at (176, 508), fill 0.84 but aspect
2.9), the bucket's handle knob (14x18 at (681, 544)) and the exit X (18x19 at
(751, 567)).

**THE TOON IS THE FOURTH RED THING AND IT BROKE FISHING FOR THREE SESSIONS**
(2026-08-08).  Toons are dyed, and this one's arms, hat and shoes are salmon:
the arm crossing the disc merges with it into one 45x33 blob (aspect 1.25, fill
0.47) that the shape gates correctly reject, and the SHOE at (380, 500) is then
the only survivor -- round, solid, the right size and inside the old band.  So
`detect_cast_button` reported the foot on 157 of 178 and 94 of 104 recorded
dock frames, `ui_present` was True the whole time, and every cast was a drag
from the toon's shoe: 12 casts a lap, four laps, bucket 0/20, jar unmoved.
Nothing in the run says so, which is what made it survive a live session under
each input backend and get written up as a *backend* limitation.  The two fixes
are :data:`CAST_SEARCH_FRAC` (the disc does not move, so stop searching where
it has never been) and :data:`CAST_STRICT_SAT` (the disc's red is pure and a
toon's is not, so a first pass at saturation 180 severs the merge).  Both are
measured against the sessions that broke AND the one that worked.

**The disc has THREE states, not two, and the third one is PALE** (FM-56, live
2026-08-04).  While the cast animation plays -- rod swung back, lure in the
air -- the client draws it desaturated: the same disc in the same place, red
hue intact, but its red-hue pixels measure sat 82-114 (median 96) where a
settled disc measures 176-255 (median 255).  The old floor of 140 called that
NO DISC, and since ``ui_present`` is this one widget, a fade that outlived the
session's absence grace ended the bucket and walked the toon off a dock it was
still pinned to.  Normally the fade is a single frame; it was measured
latching for 4.1s of consecutive frames, which is what made it fatal.
:data:`CAST_MIN_SAT` is therefore 80, under the measured 82 -- see the
constant for the false-positive sweep that priced it.

**The button is GREEN while the mouse is held down.**  All three ``arrowN``
captures -- the only mid-drag frames we have -- show a bright green sphere
where the red disc is, so ``ui_present`` is **False** on a frame captured
between press and release.  That is deliberate and it is safe, because the bot
is the thing doing the dragging: a caller must not read "the fishing UI went
away" from a tick it spent holding the mouse down.  A green disc is not matched
because nothing else in the frame could be told from it -- the toon, the banks
and the water are all green -- and a false ``ui_present`` is worse than a
missing one.  ``caught.png`` keeps ``ui_present`` True: the catch card covers
the pond, not the chest, and the disc reads exactly as it does on ``ui.png``.

**Fish** (:func:`find_fish`) are dark elliptical shadows under the surface.
They are shallow -- the shadow at (599, 139) on ``ui.png`` sits 10-14 grey
levels below the water around it -- so the test is "darker than the LOCAL
background" (a median of the value channel over a window three times a fish
wide), never an absolute level.
False positives are the expensive failure here (a cast at a phantom costs a
jellybean and, repeated, loops), so a candidate must survive four filters,
each measured:

  * it must be in the **pond**: water hue 76-94, saturation >= 160, value
    80-215.  The banks (saturation ~42) and the dock (hue 17) fail this.
  * it must be **clear of the chrome**: every bright, low-saturation thing on
    screen -- nametag boxes, the street signs, the chat balloons, the catch
    card, the bucket, the jar -- is dilated by :data:`CHROME_DILATE_PX` and
    subtracted.  This is what the filter is FOR: a nametag's drop shadow and
    the dark green arrow under it are genuinely darker than the water and read
    as a 48x19 ellipse at (745, 197) on ``ui.png``.  14 px was measured: at 10
    the tag shadows survive, at 18 real fish start losing their tails.
  * it must be **clear of the toon**, who is always centred at a fishing dock
    (:data:`TOON_EXCLUDE_FRAC`), and whose head, gloves and boots are darker
    than the water behind them.
  * it must be **fish-shaped**.  Measured over the ten shadows the first three
    filters leave: area 416-1146 px, width 37-53, height 15-30, width over
    height 1.77-2.47, and bbox fill 0.69-0.83.  The two things that get this
    far and are not fish are the catch card's drop shadow (aspect 4.15, fill
    0.48) and the laff-meter smiley (fill 0.22).

Fish are returned largest-first, because a bigger shadow is a nearer one and
the aim model is least wrong close in.

**The bucket count** (:func:`read_bucket`) and **the jellybean balance**
(:func:`read_jar`) are both yellow digits, and they are read by two DIFFERENT
matchers because the game draws them in two different fonts:

  * the bucket's "N/M" is 13 px of Impress BT -- the same face `laff_reader`
    and `gag_reader` match -- so its glyphs are segmented and matched against
    font renders, with "/" in the alphabet.  All eight fishing captures read
    exactly (0/20, 0/20, 0/20, 1/20, 1/20, 2/20, 2/20, 3/20); the worst glyph
    scores 0.47 (a "1", which is a bare bar) and the worst margin over the
    runner-up is 0.07 (a "0" against a "6").
  * the jar's balance is 24 px of the game's heavy rounded MONEY font, which
    is **not** Impress BT and not the other face shipped in ``fonts/``.
    Matched against Impress BT it reads 47 and 46 correctly and gets 50, 49
    and 48 wrong, at 0.38-0.68 -- confident wrong answers on the channel that
    says whether a cast can be paid for.  So the money glyphs are HARVESTED
    from the captures themselves (:class:`_MoneyAtlas`), which is the same
    move `book_reset` makes for the Shticker book's icons.

**The jar therefore cannot read a 1, a 2 or a 3**, because no capture in the
repo shows one in that font: the six jar readings available are 50, 49, 48,
47, 46 and the gag shop's 40.  It abstains instead of guessing -- a glyph must
clear :data:`MIN_MONEY_IOU` with :data:`MIN_MONEY_MARGIN` to spare, and its
aspect must sit in the measured band :data:`MONEY_ASPECT`, which a "1" (a bare
bar) cannot.  Measured: a glyph matched against a template harvested from a
DIFFERENT capture scores 0.79-1.00 with a margin of 0.20 or better, while the
worst confusion between two different digits is 0.66.  What that costs is
real -- roughly two jar values in five contain a 1, 2 or 3 -- and it is the
right cost, because every caller treats ``None`` as "keep the last known
balance" and a wrong balance is spent money.  **Capture wanted**: any fishing
or gag-shop frame whose jellybean count contains a 1, a 2 or a 3 closes this.

**The catch card** (:func:`detect_catch_card`) is the cream, green-bordered
poster the game throws up over the pond when a fish is landed, and the click
that dismisses it is the blue tick at its bottom-right.  It is found as a
cream blob 194x248 px, fill 0.95, in the upper half -- the only capture with
one is ``caught.png``.  The fisherman's sell panel contains a card that looks
almost identical (same border, same tick, no red X), so the sell panel is
tested FIRST and a frame showing it never reports a catch card.  The tick
itself is then located inside the card's own bbox and only falls back to the
measured fraction (0.923, 0.964) if the disc cannot be found, so a card
stretched by a longer fish name still clicks right.

**The sell panel** (:func:`detect_sell_dialogue`) is the fisherman's
"do you want to sell them all?" screen and it appears in the PLAYGROUND, not
at the dock: a cream panel covering 596x439 px of the frame with the blue
"Sell All" tick at fraction (0.800, 0.900) of it.  It is None on all eight
dock captures.

**The exit X** is fixed chrome and is always reported.  Measured at
(751.1, 566.8) on every one of the eight dock captures -- identical to the
pixel, so a fraction of the frame is all it needs to be.

Cost
----
:func:`read_fishing` measures 13.2 ms on an 800x600 frame: 10.3 for the pond
(3.5 of which is the chrome dilation), 3.6 for the cream-slab census, and 1.0
between the Cast disc and the two counters.  The census is computed once and
handed to both panel readers, which is why they are 3.6 and not 10.  A toon at
a fishing dock is standing still, so this does not have to keep up with a
street leg -- but it is on the loop thread, and a caller polling at 30 Hz
should know what it is buying.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ttbot.paths import FONTS, REFERENCE_UI
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import cv2 as cv

# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

REF_W, REF_H = 800, 600

REFERENCE_DIR = REFERENCE_UI
FONT_PATH = FONTS / "impress-bt.ttf"

# --- the Cast button -------------------------------------------------------
# Search band around the toon's chest, as (x0, y0, x1, y1) fractions.
#
# **THE DISC DOES NOT MOVE, AND THE OLD BAND'S SLACK COST THE FEATURE**
# (2026-08-08).  It measures (399.6, 440.1) = (0.4995, 0.7335) on all six
# reference captures that show it, (399.8-400.7, 439.9-441.0) over 386 recorded
# dock frames of one live session, and the same place again over 282 frames of
# two later sessions with a DIFFERENT toon -- three sources, three toons, one
# point, because the button is drawn on the screen and not on the avatar.  The
# old band spanned x 0.35-0.65 / y 0.60-0.87 to allow for "a different toon
# height", which has never once been observed, and what it actually admitted
# was the toon's own SHOE at (380, 500) = (0.475, 0.833) -- round (aspect 1.04),
# solid (fill 0.75) and the right size, so it passed every shape test and won
# on area for six live sessions' worth of frames while the real disc was
# rejected (see CAST_STRICT_SAT).  Every cast pressed the toon's foot.
# 0.44-0.56 / 0.66-0.80 keeps 30 px of margin round the disc's own bbox
# (x 387-414, y 427-455) and puts the shoe 0.03 outside.
CAST_SEARCH_FRAC = (0.44, 0.66, 0.56, 0.80)
CAST_HUE_LOW = 8            # red wraps through 0
CAST_HUE_HIGH = 172
# THE DISC HAS A THIRD STATE AND IT IS PALE, NOT ABSENT (FM-56, live
# 2026-08-04).  While the cast animation plays -- the rod swung back, the lure
# in the air -- the client draws the disc DESATURATED: same place, same size,
# same red hue, but its red pixels run sat 82-114 (median 96) against 176-255
# on a settled one.  At the old floor of 140 that read as no disc at all, and
# `ui_present` is the disc alone, so a fade outliving the session's 2.5s
# absence grace ended the bucket and walked the toon off a dock it was still
# pinned to -- twice in one live run, each time into the blind-walk cascade.
# 80 sits under the measured 82, and the curve is flat from 110 down to 60 so
# the margin is free.  Swept over the 71 105 pre-fishing frames the floor on
# its own would cost 3 555 (5.00%) -> 4 537 (6.38%) false positives, all
# tunnel transitions whose red street-name text falls in the search band; the
# dialogue veto in `detect_cast_button` takes back slightly more than that,
# landing the shipped detector at 3 543 (4.98%) -- better than the rule it
# replaces AND able to see a pale disc.
# The GREEN held-mouse state is refused by HUE and is untouched by this.
CAST_MIN_SAT = 80
CAST_MIN_VAL = 90
# **A RED TOON MERGES WITH THE DISC, AND A MERGED DISC IS NO DISC AT ALL**
# (2026-08-08).  Everything below shapes ONE connected component, so anything
# red touching the disc is measured as part of it: on a toon with salmon arms
# the disc and the arm crossing it come back as one 45x33 blob, aspect 1.25 and
# fill 0.47, outside CAST_ASPECT and under CAST_MIN_FILL -- rejected, leaving
# the shoe above as the only candidate.  The disc's own red is PURE where a
# toon's is not: median saturation 254-255 on the disc against 135-140 for that
# toon's hat, arms and shoes, so a first pass at 180 severs the bridge and
# recovers the disc alone.  It is a LADDER and not a new floor, because the
# pale cast-animation state (FM-56) runs sat 82-114 and would fail it: the
# strict pass is tried first and CAST_MIN_SAT is what answers when it finds
# nothing.  Measured by `tools/ab_cast_button.py` over every dock frame in
# `recordings/` -- 13 sessions, two toons, 1 998 frames -- the reported centre
# goes 1 589 on-disc / 283 WRONG to **1 856 on-disc / 1 WRONG**, with the six
# sessions that always worked unchanged FRAME FOR FRAME and every recovered
# frame coming from the seven that never cast.  The extra abstentions
# (126 -> 141) are the mid-drag green disc, which is the right answer.  False
# positives over 2 000 frames of runs that never fished fall 5.80% -> 3.95%.
CAST_STRICT_SAT = 180
# **AND THE DISC IS GOLD WHILE THE LINE IS OUT** (live 2026-08-08).  FM-56
# found a third state and called it "pale"; this is a FOURTH, and it is not a
# faded red at all -- measured over the whole of one live cast, the disc in the
# same 28x28 place reads hue **30**, saturation 249-251, value 159-164, a solid
# gold ball, from the tick the lure lands until the fish bites.  It is the
# longest-lived state there is: a line sits in the water for `no_bite_s`, which
# is 10 s against a 2.5 s absence grace, so refusing it means `ui_present` goes
# False about three seconds after EVERY cast.  Live, that is exactly what
# happened -- the cast went out, the jar went 40 -> 39, the line was in the
# water, and the session announced "the fishing UI closed" and walked the toon
# off the dock; the fish it had already hooked surfaced as a catch card over
# the F1 panel while the toon was walking to the fisherman, which blinded the
# leg and reset the run.  The gold pass is LAST, after both red rungs, and it
# demands the strict saturation, so it can only answer a frame on which no red
# disc was found at all.
CAST_GOLD_HUE = (24, 36)
# Area as a fraction of the whole frame: measured 582-606 px of 480 000.
CAST_AREA_FRAC = (300.0 / (REF_W * REF_H), 1400.0 / (REF_W * REF_H))
CAST_ASPECT = (0.72, 1.40)  # measured 26/28 .. 28/27 = 0.93 .. 1.04
CAST_MIN_FILL = 0.62        # measured 0.77-0.83; the jar lid is 0.84 but 2.9 wide
# A candidate inside a panel this big is that panel's own button, not the disc
# (see `detect_cast_button`).  0.02 of the frame = 9 600 px at 800x600: the
# three dialogues that can cover the dock measure 48 100 (catch card), 61 800
# ("bucket is full") and 261 600 (sell), while the biggest speck the panel
# mask finds on a plain dock frame is ~2 000.
CAST_PANEL_MIN_AREA_FRAC = 0.02

# --- the pond --------------------------------------------------------------
WATER_HUE = (76, 94)
WATER_MIN_SAT = 160
WATER_VAL = (80, 215)
# Every bright, washed-out thing on screen is UI or shore.  Measured: the
# nametag boxes sit at value 182-201 / saturation 24-81, the grass banks at
# 195/42, the catch card at 230/40; the water is 148-164 at saturation
# 204-224 and cannot pass.
CHROME_MIN_VAL = 165
CHROME_MAX_SAT = 110
CHROME_DILATE_PX = 14       # see the module docstring: 10 keeps tag shadows,
                            # 18 starts eating fish

# The toon is always centred at a fishing dock and is darker than the water
# behind it.  (x0, y0, x1, y1) fractions; measured toon/rod/stump blobs span
# x 363-438, y 383-507.
TOON_EXCLUDE_FRAC = (0.40, 0.60, 0.60, 1.00)

# A shadow is "darker than the water around it" -- never an absolute level.
# The median that defines "around it" is taken at HALF scale and stretched
# back, which costs 5 of the 14 ms `find_fish` used to take and changes
# nothing: over the eight dock captures every shadow lands within 1 px of
# where the full-scale median put it and every area inside 1.5%.  It is a
# background model, and a background model of open water has no detail in it
# to lose.
FISH_BACKGROUND_BLUR = 31   # px, odd, AT HALF SCALE (61 px at full)
FISH_BACKGROUND_SHRINK = 2
FISH_MIN_DEPTH = 10         # grey levels below the local background

# Shape gates, measured over the ten real shadows (see the docstring).
FISH_AREA_FRAC = (300.0 / (REF_W * REF_H), 2500.0 / (REF_W * REF_H))
FISH_ASPECT = (1.30, 3.20)
FISH_MIN_FILL = 0.55
FISH_MIN_W_FRAC = 25.0 / REF_W
FISH_MIN_H_FRAC = 10.0 / REF_H

# --- the yellow counters ---------------------------------------------------
# The bucket's "N/M" plaque and the jar's balance, as (x0, y0, x1, y1)
# fractions.  Both boxes are generous: the digits measure y 555-568 inside a
# 550-574 band and y 542-567 inside a 534-574 one.
BUCKET_ROI_FRAC = (600.0 / REF_W, 550.0 / REF_H, 664.0 / REF_W, 574.0 / REF_H)
JAR_ROI_FRAC = (146.0 / REF_W, 534.0 / REF_H, 216.0 / REF_W, 574.0 / REF_H)

# Both counters are painted in the same yellow: hue 30, saturation 255, value
# 240 measured at the glyph cores.  The jar's band is the tighter of the two
# because it is painted over the jellybean speckle, where the beans run
# saturation 182-246 -- at 200 the only survivors are the two digits and one
# 6x9 bean, which the height rule then drops.
COUNTER_HUE = (25, 35)
COUNTER_MIN_SAT = 200
COUNTER_MIN_VAL = 150
BUCKET_MIN_BLOB = 10        # px; the "/" is the smallest real glyph, 14-20
JAR_MIN_BLOB = 25
JAR_HEIGHT_RATIO = 0.6      # of the tallest blob: digits are 23-25 px, the
                            # surviving bean 8-9

# Impress BT is the bucket's face.  Measured worst correct glyph 0.47 (a "1")
# and worst margin 0.07 (a "0" against a "6").
MIN_BUCKET_IOU = 0.40
MIN_BUCKET_MARGIN = 0.04
BUCKET_ALPHABET = "0123456789/"
MAX_BUCKET_GLYPHS = 6       # "20/20" is five

# The money font.  Measured: an independent sample scores 0.79-1.00 against
# its harvested template with a margin of 0.20+, and the worst confusion
# between two different digits is 0.66.
MIN_MONEY_IOU = 0.70
MIN_MONEY_MARGIN = 0.12
# Width over height of a money glyph: measured 0.67-0.93 across the twelve
# harvested samples.  A "1" -- which has no template -- is a bare bar and
# cannot land in this band, which is the point.
MONEY_ASPECT = (0.55, 1.05)
MAX_MONEY_GLYPHS = 4        # a Toontown purse tops out in the thousands

# Where the money glyphs are harvested from: (capture, ROI in 800x600 px,
# the value printed there).  Hand-read; the fishing five are the jar in
# ui/point0/point1/arrow2/point2 and the sixth is the gag shop's own jar,
# which is the same widget in a different scene and at a different size --
# it is what cross-validates the "0" and the "4".
_MONEY_SOURCES: Tuple[Tuple[str, Tuple[int, int, int, int], str], ...] = (
    ("fishing/ui.png", (146, 534, 216, 574), "50"),
    ("fishing/point0.png", (146, 534, 216, 574), "49"),
    ("fishing/point1.png", (146, 534, 216, 574), "48"),
    ("fishing/arrow2.png", (146, 534, 216, 574), "47"),
    ("fishing/point2.png", (146, 534, 216, 574), "46"),
    ("indoor_ui/gag_selection_ui.png", (70, 195, 150, 250), "40"),
)

# --- the cream panels ------------------------------------------------------
PANEL_HUE = (22, 40)
PANEL_SAT = (25, 120)
PANEL_MIN_VAL = 200

# Both panels are framed in the game's thick green rounded border, and that
# is what tells them from every other cream slab in the game.  Measured over
# a 10 px band round the cream blob's bbox: the catch card scores 0.384 and
# the sell panel 0.152, against 0.011 for the Settings page, 0.014 for an NPC
# task panel and 0.000 for a ToonTasks poster in the Shticker book.  Without
# it the Settings page IS a sell panel (same size, same cream) and a task
# poster IS a catch card.
BORDER_HUE = (45, 80)
BORDER_MIN_SAT = 120
BORDER_VAL = (60, 200)
BORDER_RING_PX = 8
PANEL_MIN_GREEN_RING = 0.06

# The catch card: measured 194x248 px at (303, 26), fill 0.95.
CARD_AREA_FRAC = (30000.0 / (REF_W * REF_H), 90000.0 / (REF_W * REF_H))
CARD_W_FRAC = (120.0 / REF_W, 340.0 / REF_W)
CARD_H_FRAC = (150.0 / REF_H, 400.0 / REF_H)
CARD_MIN_FILL = 0.85
# The card is a PORTRAIT poster -- measured 194/248 = 0.78.  A ToonTasks
# poster in the Shticker book is the same cream at 240x171 = 1.40, and it is
# the one thing in the game that otherwise passes every card test.
CARD_ASPECT = (0.55, 1.00)
CARD_MAX_TOP_FRAC = 0.35    # the card hangs from the top; measured y0 = 26

# The sell panel: measured 596x439 px at (102, 81), fill 0.74.
SELL_AREA_FRAC = (120000.0 / (REF_W * REF_H), 1.0)
SELL_MIN_W_FRAC = 0.55
SELL_MIN_H_FRAC = 0.50

# The blue tick, as a fraction of the panel it belongs to.  Measured:
# (482, 265) inside the card's (303, 26, 194, 248) and (579, 476) inside the
# sell panel's (102, 81, 596, 439).
CARD_TICK_FRAC = (0.923, 0.964)
SELL_TICK_FRAC = (0.800, 0.900)
TICK_HUE = (100, 130)
TICK_MIN_SAT = 90
TICK_MIN_VAL = 60
TICK_AREA_FRAC = (40.0 / (REF_W * REF_H), 700.0 / (REF_W * REF_H))
# Where inside the panel to look for the tick, as fractions of the panel bbox.
_TICK_SEARCH = (0.60, 0.80, 1.05, 1.10)

# --- the "your fish bucket is full" notice ---------------------------------
# The game's own modal, thrown up on the dock the instant the bucket hits its
# limit: "Your fish bucket is full. Go sell your fish to the Pet Shop Clerk and
# come back.", with a red Exit button and NOTHING else -- no Cast disc, no jar,
# no bucket plaque.  Measured on `reference_ui/fishing/bucket_full.png` (live
# capture 2026-08-04, the frame FM-53 was diagnosed from): a 303x204 cream card
# at (249, 222) -- area 0.126 of frame, green ring 0.510 -- with the Exit
# button at (399, 385), i.e. (0.496, 0.798) of the card.
#
# It matters because it COVERS THE F1 COORDINATE READOUT and nothing dismisses
# it: `detect_cast_button` returns None under it, so the session read it as the
# fishing UI closing and walked off blind (FM-53).
#
# Two existing gates already keep it out of `detect_catch_card` -- it is
# LANDSCAPE (303/204 = 1.49 against the card's 0.55-1.00) and it hangs too low
# (y 222 against `CARD_MAX_TOP_FRAC`'s 210) -- and the same landscape/size
# split is what tells it from the card here.  ONE capture, so the bands are
# generous around the measurement; what carries the identification is the
# positive evidence, not the size: the green ring AND a located red button.
NOTICE_AREA_FRAC = (0.05, 0.25)
NOTICE_W_FRAC = (0.25, 0.55)        # the sell panel is 0.745 and excluded here
NOTICE_H_FRAC = (0.22, 0.50)
NOTICE_ASPECT = (1.15, 2.20)        # measured 1.49; the catch card is 0.78
NOTICE_EXIT_FRAC = (0.496, 0.798)
# Where in the card to look for the button, as fractions of its bbox.
NOTICE_EXIT_SEARCH = (0.25, 0.60, 0.75, 1.00)
NOTICE_EXIT_AREA_FRAC = (80.0 / (REF_W * REF_H), 900.0 / (REF_W * REF_H))
NOTICE_EXIT_ASPECT = (0.6, 1.7)     # measured 22x21 = 1.05

# ...and the ring is what actually does the work, at its OWN threshold rather
# than the shared `PANEL_MIN_GREEN_RING`.  At 0.06 this detector fired on
# **2015 of 74 465** recorded frames: a cream Toontown building wall clips to a
# landscape slab of about this size (the Post Office at (439, 392) 361x196
# rings 0.083) and any red nametag arrow below it passes for an Exit button.
# Measured over 3 446 frames of the two runs and four negatives -- the modal
# rings **0.508-0.528** on all 446 frames it is up for, a band that tight
# because the game draws it at one fixed size, against **0.073-0.418** for 107
# accepted negatives.  Threshold mid-gap.  The other two panels sit far below
# it (catch card 0.384, sell panel 0.152) and are excluded here by design.
NOTICE_MIN_GREEN_RING = 0.46

# ...and even THAT is not enough, because the game reuses this widget exactly.
# `recordings/20260801-171020` is a session that spent 854 frames showing
# "The server appears to be temporarily unavailable, still trying..." -- the
# same card, the same green border, the same size, and a single red button.
# No geometry can tell it from the fishing notice; only the words differ, and
# clicking its button means Cancel-the-reconnect.
#
# What does separate them is that a fishing notice is a message ABOUT THE POND
# and is drawn over it, while a connect/disconnect dialog is drawn over a
# client that is not in the world at all.  Mean value outside the card:
# **150.9-152.7** on the live dock frames against a flat **40.2** on the server
# dialog.  Threshold mid-gap, and it states a rule worth having anyway -- the
# bot must not click buttons on a screen with no game behind them.
NOTICE_MIN_WORLD_VALUE = 90.0

# --- the exit X ------------------------------------------------------------
# Identical to the pixel on all eight dock captures: (751.1, 566.8).
EXIT_POINT_FRAC = (751.1 / REF_W, 566.8 / REF_H)


# ---------------------------------------------------------------------------
# Public shapes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FishBlob:
    """One dark shadow in the pond: where it is, how big, and its box."""

    center: Tuple[int, int]
    area: float
    bbox: Tuple[int, int, int, int]      # x, y, w, h


@dataclass(frozen=True)
class FishingReading:
    """Everything one frame of the fishing dock says.

    ``bucket`` and ``jar`` are ``None`` when the reader refused rather than
    guessed; every caller must treat that as "keep the last known value".
    ``exit_point`` is fixed chrome and is always filled.
    """

    ui_present: bool
    cast_center: Optional[Tuple[int, int]]
    fish: Tuple[FishBlob, ...]
    bucket: Optional[Tuple[int, int]]
    jar: Optional[int]
    catch_card: Optional[Tuple[int, int]]
    sell_dialogue: Optional[Tuple[int, int]]
    exit_point: Tuple[int, int]
    # The game's "your fish bucket is full" modal, and where to click to
    # dismiss it.  Additive and defaulted, so every hand-built reading in the
    # tests and every caller that predates FM-53 keeps working unchanged.
    bucket_full: Optional[Tuple[int, int]] = None


# ---------------------------------------------------------------------------
# Frame plumbing
# ---------------------------------------------------------------------------

def _usable(frame: Optional[np.ndarray]) -> bool:
    return (frame is not None and getattr(frame, "size", 0) > 0
            and frame.ndim == 3 and frame.shape[2] >= 3)


def _hsv(frame: np.ndarray) -> np.ndarray:
    return cv.cvtColor(frame[:, :, :3], cv.COLOR_BGR2HSV)


def _point(frame: np.ndarray, frac: Sequence[float]) -> Tuple[int, int]:
    h, w = frame.shape[:2]
    return int(round(frac[0] * w)), int(round(frac[1] * h))


def _box(frame: np.ndarray, frac: Sequence[float]) -> Tuple[int, int, int, int]:
    """(x0, y0, x1, y1) fractions -> clipped frame pixels."""
    h, w = frame.shape[:2]
    x0, x1 = int(round(frac[0] * w)), int(round(frac[2] * w))
    y0, y1 = int(round(frac[1] * h)), int(round(frac[3] * h))
    x0, x1 = max(0, min(x0, w)), max(0, min(x1, w))
    y0, y1 = max(0, min(y0, h)), max(0, min(y1, h))
    return x0, y0, x1, y1


def _odd(n: int) -> int:
    return n if n % 2 else n + 1


def _scaled(frame: np.ndarray, px: float) -> int:
    """A reference-frame pixel count scaled to this frame's width."""
    return max(1, int(round(px * frame.shape[1] / REF_W)))


# ---------------------------------------------------------------------------
# Glyph atlases
# ---------------------------------------------------------------------------

def _normalise(mask: np.ndarray, size: int = 24) -> Optional[np.ndarray]:
    """Tight-crop a glyph mask and centre it in a fixed square.

    The same normalisation `laff_reader._Atlas` uses, so an IoU between two
    normalised masks is scale-free -- which is what lets a 24 px jar digit be
    matched against a template harvested from a 29 px one.
    """
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    scale = (size - 4) / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    small = cv.resize(m.astype(np.uint8) * 255, (nw, nh),
                      interpolation=cv.INTER_AREA) >= 100
    canvas = np.zeros((size, size), bool)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = small
    return canvas


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def _best_two(mask: np.ndarray,
              templates: Dict[str, np.ndarray]
              ) -> Tuple[Optional[str], float, float]:
    """Best template, its IoU, and the gap to the runner-up.

    The margin is reported rather than swallowed because a near-tie is the
    matcher having no opinion -- `laff_reader` and `indoor_visit` both refuse
    one, and so do both callers here.
    """
    norm = _normalise(mask)
    if norm is None:
        return None, 0.0, 0.0
    scored = sorted(((_iou(norm, t), ch) for ch, t in templates.items()),
                    reverse=True)
    if not scored:
        return None, 0.0, 0.0
    margin = scored[0][0] - scored[1][0] if len(scored) > 1 else 1.0
    return scored[0][1], float(scored[0][0]), float(margin)


class _FontAtlas:
    """Impress BT glyph templates, rendered once on first use.

    The bucket's plaque only.  `laff_reader` owns the same font for the laff
    dial and `indoor_ui` borrows its atlas for the shop; this one is separate
    because it carries a "/" that neither of those has any use for, and
    because its calibration -- the floors below -- is the bucket's, not
    theirs.
    """

    _inst: "Optional[_FontAtlas]" = None

    def __init__(self) -> None:
        from PIL import Image, ImageDraw, ImageFont

        font = ImageFont.truetype(str(FONT_PATH), 64)
        self.templates: Dict[str, np.ndarray] = {}
        for ch in BUCKET_ALPHABET:
            img = Image.new("L", (140, 140), 255)
            ImageDraw.Draw(img).text((20, 20), ch, font=font, fill=0)
            a = np.array(img)
            ys, xs = np.where(a < 160)
            if len(xs) == 0:                              # pragma: no cover
                continue
            glyph = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1] < 128
            norm = _normalise(glyph)
            if norm is not None:
                self.templates[ch] = norm

    @classmethod
    def get(cls) -> "Optional[_FontAtlas]":
        if cls._inst is None:
            try:
                cls._inst = _FontAtlas()
            except Exception:                             # pragma: no cover
                # No PIL, or no font shipped: the bucket simply goes unread,
                # which every caller already handles.
                return None
        return cls._inst


class _MoneyAtlas:
    """Digit templates HARVESTED from the reference captures.

    The jellybean balance is drawn in a heavy rounded face that is not Impress
    BT and is not shipped with the repo, so there is nothing to render.  What
    there is instead is six captures whose balance is known by eye, and the
    reader's own segmentation applied to them yields one clean glyph per
    printed digit.  See the module docstring for what this buys and what it
    costs (no 1, no 2, no 3).

    Built lazily and never rebuilt.  If ``reference_ui`` is missing the atlas
    is empty and :func:`read_jar` returns None, which is the same refusal it
    makes for an unreadable frame.
    """

    _inst: "Optional[_MoneyAtlas]" = None

    def __init__(self) -> None:
        self.templates: Dict[str, np.ndarray] = {}
        self.provenance: Dict[str, str] = {}
        for rel, roi, printed in _MONEY_SOURCES:
            path = REFERENCE_DIR / rel
            frame = cv.imread(str(path))
            if frame is None:
                continue
            x0, y0, x1, y1 = roi
            h, w = frame.shape[:2]
            # The ROIs are 800x600 pixels; scale them if the capture is not.
            sx, sy = w / REF_W, h / REF_H
            crop = frame[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)]
            glyphs = _counter_glyphs(crop, JAR_MIN_BLOB, JAR_HEIGHT_RATIO)
            if len(glyphs) != len(printed):
                continue
            for (mask, _bbox), ch in zip(glyphs, printed):
                if ch in self.templates:
                    continue
                norm = _normalise(mask)
                if norm is not None:
                    self.templates[ch] = norm
                    self.provenance[ch] = rel

    @classmethod
    def get(cls) -> "_MoneyAtlas":
        if cls._inst is None:
            cls._inst = _MoneyAtlas()
        return cls._inst


# ---------------------------------------------------------------------------
# The Cast button
# ---------------------------------------------------------------------------

def _red_mask(hsv: np.ndarray, sat_min: int = CAST_MIN_SAT, *,
              gold: bool = False) -> np.ndarray:
    """The disc's own ink: red (the default) or the gold of a line in the water.

    One function rather than two because everything else about the two states
    is identical -- same widget, same place, same size, same saturation floor
    -- and the caller walks them as rungs of one ladder.
    """
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if gold:
        hued = (hue >= CAST_GOLD_HUE[0]) & (hue <= CAST_GOLD_HUE[1])
    else:
        hued = (hue <= CAST_HUE_LOW) | (hue >= CAST_HUE_HIGH)
    return (hued & (sat >= sat_min) & (val >= CAST_MIN_VAL)).astype(np.uint8)


def detect_cast_button(
    frame: np.ndarray, panels: Optional[Sequence[Tuple[int, int, int, int, int]]] = None
) -> Optional[Tuple[int, int]]:
    """The Cast disc's centre, or None.

    A positive match: colour, then shape, then position, then NOT INSIDE A
    DIALOGUE.  Returns None on a mid-drag frame (the disc is green then -- see
    the module docstring), on the fisherman's sell panel and on any ordinary
    street or playground frame.

    **The panel test is what pays for the pale state** (FM-56).  Admitting the
    desaturated disc means admitting saturations the cream dialogues' own red
    close buttons also reach: at :data:`CAST_MIN_SAT` 80 the sell panel offers
    one at (489, 473) and the "bucket is full" notice one at (399, 383), both
    the right size and roundness, and no saturation floor separates them from
    a disc measured at 82-114 -- the notice's button appears at 115 and the
    sell panel's at 110, above the pale disc's own 90.  Position does: on all
    seven captures that draw the disc it is inside NO panel (the catch card
    hangs at y 26-274, the disc sits at 440), and both false positives are
    inside the dialogue that drew them.  So a red blob inside a dialogue is
    that dialogue's button, not the Cast button.

    **The saturation ladder is what survives a RED TOON** (2026-08-08, see
    :data:`CAST_STRICT_SAT`).  A component is measured whole, so an arm or a
    glove touching the disc is measured as part of the disc and the shape gates
    then reject it.  The strict pass is tried FIRST, where the disc's pure red
    separates from a toon's, and the loose one answers only when it finds
    nothing -- which is the pale cast-animation state FM-56 is about, and where
    no colour separates anything.  The GOLD rung (:data:`CAST_GOLD_HUE`, the
    line in the water) is last, for the same reason and one more: it is the
    only rung whose hue is shared with the bucket and jar counters, so it may
    answer only a frame where no red disc exists.

    ``panels`` is :func:`_panels`' output, passed in by :func:`read_fishing`,
    which has already paid for it; omitted, it is computed here.  Only panels
    at least :data:`CAST_PANEL_MIN_AREA_FRAC` of the frame veto, because the
    mask finds dozens of 1-2 px specks on any frame and one landing on the
    disc would silently cost the reading.
    """
    if not _usable(frame):
        return None
    x0, y0, x1, y1 = _box(frame, CAST_SEARCH_FRAC)
    if x1 <= x0 or y1 <= y0:
        return None
    if panels is None:
        panels = _panels(frame)
    frame_area = float(frame.shape[0] * frame.shape[1])
    dialogues = [p for p in panels
                 if p[2] * p[3] >= CAST_PANEL_MIN_AREA_FRAC * frame_area]
    hsv = _hsv(frame[y0:y1, x0:x1])
    for sat_min, gold in ((CAST_STRICT_SAT, False), (CAST_MIN_SAT, False),
                          (CAST_STRICT_SAT, True)):
        n, _labels, stats, centroids = cv.connectedComponentsWithStats(
            _red_mask(hsv, sat_min, gold=gold))
        best: Optional[Tuple[float, Tuple[int, int]]] = None
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if not (CAST_AREA_FRAC[0] * frame_area <= area
                    <= CAST_AREA_FRAC[1] * frame_area):
                continue
            if h <= 0 or not CAST_ASPECT[0] <= w / h <= CAST_ASPECT[1]:
                continue
            fill = area / float(w * h)
            if fill < CAST_MIN_FILL:
                continue
            cx = int(round(centroids[i][0])) + x0
            cy = int(round(centroids[i][1])) + y0
            if any(px <= cx <= px + pw and py <= cy <= py + ph
                   for px, py, pw, ph, _ in dialogues):
                continue
            if best is None or area > best[0]:
                best = (float(area), (cx, cy))
        if best is not None:
            return best[1]
    return None


# ---------------------------------------------------------------------------
# Fish
# ---------------------------------------------------------------------------

def _water_mask(hsv: np.ndarray) -> np.ndarray:
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return ((hue >= WATER_HUE[0]) & (hue <= WATER_HUE[1])
            & (sat >= WATER_MIN_SAT)
            & (val >= WATER_VAL[0]) & (val <= WATER_VAL[1])).astype(np.uint8)


def pond_mask(frame: np.ndarray) -> np.ndarray:
    """Open water: the pond, less the chrome and less the toon.

    Exposed because it is the one piece of geometry a caller might want to
    reason about (is this target actually castable?) and because the tests
    check it directly.
    """
    hsv = _hsv(frame)
    water = _water_mask(hsv)
    chrome = ((hsv[:, :, 2] >= CHROME_MIN_VAL)
              & (hsv[:, :, 1] <= CHROME_MAX_SAT)).astype(np.uint8)
    k = _odd(2 * _scaled(frame, CHROME_DILATE_PX) + 1)
    chrome = cv.dilate(chrome, np.ones((k, k), np.uint8))
    pond = (water > 0) & (chrome == 0)
    x0, y0, x1, y1 = _box(frame, TOON_EXCLUDE_FRAC)
    pond[y0:y1, x0:x1] = False
    return pond


def find_fish(frame: np.ndarray) -> Tuple[FishBlob, ...]:
    """Dark elliptical shadows in open water, largest first.

    Largest first because a bigger shadow is a nearer fish, and the aim model
    is least wrong close in.  Faint distant shadows are missed by design: a
    missed fish costs a second, a phantom costs a jellybean every time the bot
    casts at it.
    """
    if not _usable(frame):
        return ()
    hsv = _hsv(frame)
    pond = pond_mask(frame)
    val = hsv[:, :, 2]
    height, width = val.shape
    small = cv.resize(val, (max(1, width // FISH_BACKGROUND_SHRINK),
                            max(1, height // FISH_BACKGROUND_SHRINK)),
                      interpolation=cv.INTER_AREA)
    blur = _odd(min(_scaled(frame, FISH_BACKGROUND_BLUR),
                    min(small.shape) - 2))
    blur = max(3, blur)
    background = cv.resize(cv.medianBlur(small, blur), (width, height),
                           interpolation=cv.INTER_LINEAR).astype(np.int16)
    depth = background - val.astype(np.int16)
    dark = ((depth >= FISH_MIN_DEPTH) & pond).astype(np.uint8)
    # One open sheds the surface ripple, which is a pixel wide and everywhere.
    dark = cv.morphologyEx(dark, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))

    frame_area = float(height * width)
    n, _labels, stats, centroids = cv.connectedComponentsWithStats(dark)
    found: List[FishBlob] = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if not (FISH_AREA_FRAC[0] * frame_area <= area
                <= FISH_AREA_FRAC[1] * frame_area):
            continue
        if w < FISH_MIN_W_FRAC * width or h < FISH_MIN_H_FRAC * height:
            continue
        if h <= 0 or not FISH_ASPECT[0] <= w / h <= FISH_ASPECT[1]:
            continue
        if area / float(w * h) < FISH_MIN_FILL:
            continue
        found.append(FishBlob(
            center=(int(round(centroids[i][0])), int(round(centroids[i][1]))),
            area=float(area), bbox=(x, y, w, h)))
    found.sort(key=lambda b: -b.area)
    return tuple(found)


# ---------------------------------------------------------------------------
# The yellow counters
# ---------------------------------------------------------------------------

def _counter_mask(crop: np.ndarray) -> np.ndarray:
    hsv = _hsv(crop)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return ((hue >= COUNTER_HUE[0]) & (hue <= COUNTER_HUE[1])
            & (sat >= COUNTER_MIN_SAT)
            & (val >= COUNTER_MIN_VAL)).astype(np.uint8)


def _counter_glyphs(crop: np.ndarray, min_blob: int, height_ratio: float
                    ) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """Segment a counter crop into glyph masks, left to right.

    ``height_ratio`` is what keeps the jellybean speckle out of the jar's own
    balance -- the same trick `indoor_ui._match_digits` uses, and it earns its
    keep here: the beans that survive the colour mask are 8-9 px tall against
    the digits' 23-25.
    """
    if crop.size == 0:
        return []
    mask = _counter_mask(crop)
    n, labels, stats, _c = cv.connectedComponentsWithStats(mask)
    blobs = [(int(stats[i][0]), int(stats[i][1]), int(stats[i][2]),
              int(stats[i][3])) for i in range(1, n)
             if int(stats[i][4]) >= min_blob]
    if not blobs:
        return []
    if height_ratio > 0:
        tallest = max(b[3] for b in blobs)
        blobs = [b for b in blobs if b[3] >= height_ratio * tallest]
    blobs.sort(key=lambda b: b[0])
    return [(mask[y:y + h, x:x + w].astype(bool), (x, y, w, h))
            for x, y, w, h in blobs]


def read_bucket(frame: np.ndarray) -> Optional[Tuple[int, int]]:
    """The bucket plaque's (caught, capacity), or None.

    Refuses when a glyph scores below :data:`MIN_BUCKET_IOU`, when it ties its
    runner-up inside :data:`MIN_BUCKET_MARGIN`, when the strip is not
    "digits / digits", or when the pair is impossible (more fish than the
    bucket holds) -- the same last rule `laff_reader` applies to
    ``current > maximum``, and for the same reason: whichever half is wrong,
    the pair is worthless.
    """
    if not _usable(frame):
        return None
    atlas = _FontAtlas.get()
    if atlas is None:                                     # pragma: no cover
        return None
    x0, y0, x1, y1 = _box(frame, BUCKET_ROI_FRAC)
    glyphs = _counter_glyphs(frame[y0:y1, x0:x1], BUCKET_MIN_BLOB, 0.0)
    if not glyphs or len(glyphs) > MAX_BUCKET_GLYPHS:
        return None
    chars: List[str] = []
    for mask, _bbox in glyphs:
        ch, score, margin = _best_two(mask, atlas.templates)
        if ch is None or score < MIN_BUCKET_IOU or margin < MIN_BUCKET_MARGIN:
            return None
        chars.append(ch)
    text = "".join(chars)
    if text.count("/") != 1:
        return None
    left, right = text.split("/")
    if not left.isdigit() or not right.isdigit():
        return None
    caught, capacity = int(left), int(right)
    if capacity <= 0 or caught > capacity:
        return None
    return caught, capacity


def read_jar(frame: np.ndarray) -> Optional[int]:
    """The jellybean balance painted in the jar, or None.

    Refuses on any glyph whose aspect is outside the measured money-font band,
    whose best template scores below :data:`MIN_MONEY_IOU`, or which ties its
    runner-up inside :data:`MIN_MONEY_MARGIN`.  A balance containing a 1, a 2
    or a 3 has no template to match and is EXPECTED to refuse; see the module
    docstring.  Refusing is the safe direction here -- callers keep their last
    known balance, and a cast made on a wrong balance spends money that cannot
    be refunded.
    """
    if not _usable(frame):
        return None
    atlas = _MoneyAtlas.get()
    if not atlas.templates:                               # pragma: no cover
        return None
    x0, y0, x1, y1 = _box(frame, JAR_ROI_FRAC)
    glyphs = _counter_glyphs(frame[y0:y1, x0:x1], JAR_MIN_BLOB,
                             JAR_HEIGHT_RATIO)
    if not glyphs or len(glyphs) > MAX_MONEY_GLYPHS:
        return None
    digits: List[str] = []
    for mask, (_x, _y, w, h) in glyphs:
        if h <= 0 or not MONEY_ASPECT[0] <= w / h <= MONEY_ASPECT[1]:
            return None
        ch, score, margin = _best_two(mask, atlas.templates)
        if ch is None or score < MIN_MONEY_IOU or margin < MIN_MONEY_MARGIN:
            return None
        digits.append(ch)
    try:
        return int("".join(digits))
    except ValueError:                                    # pragma: no cover
        return None


# ---------------------------------------------------------------------------
# The cream panels
# ---------------------------------------------------------------------------

def _panel_mask(hsv: np.ndarray) -> np.ndarray:
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = ((hue >= PANEL_HUE[0]) & (hue <= PANEL_HUE[1])
            & (sat >= PANEL_SAT[0]) & (sat <= PANEL_SAT[1])
            & (val >= PANEL_MIN_VAL)).astype(np.uint8)
    # Close over the printed text, which is holes in an otherwise solid slab.
    return cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def _panels(frame: np.ndarray) -> List[Tuple[int, int, int, int, int]]:
    """Every cream slab in the frame as (x, y, w, h, area), largest first."""
    n, _labels, stats, _c = cv.connectedComponentsWithStats(
        _panel_mask(_hsv(frame)))
    out = [(int(stats[i][0]), int(stats[i][1]), int(stats[i][2]),
            int(stats[i][3]), int(stats[i][4])) for i in range(1, n)]
    out.sort(key=lambda b: -b[4])
    return out


def _green_ring_fraction(frame: np.ndarray,
                         panel: Tuple[int, int, int, int]) -> float:
    """How much of the band round a cream slab is the game's green border."""
    x, y, w, h = panel
    height, width = frame.shape[:2]
    pad = _scaled(frame, BORDER_RING_PX)
    ox0, oy0 = max(0, x - pad), max(0, y - pad)
    ox1, oy1 = min(width, x + w + pad), min(height, y + h + pad)
    if ox1 <= ox0 or oy1 <= oy0:
        return 0.0
    hsv = _hsv(frame[oy0:oy1, ox0:ox1])
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green = ((hue >= BORDER_HUE[0]) & (hue <= BORDER_HUE[1])
             & (sat >= BORDER_MIN_SAT)
             & (val >= BORDER_VAL[0]) & (val <= BORDER_VAL[1]))
    ring = np.ones(green.shape, bool)
    ix0, iy0 = max(0, x + 2 - ox0), max(0, y + 2 - oy0)
    ix1, iy1 = min(green.shape[1], x + w - 2 - ox0), min(green.shape[0],
                                                         y + h - 2 - oy0)
    if ix1 > ix0 and iy1 > iy0:
        ring[iy0:iy1, ix0:ix1] = False
    if not ring.any():
        return 0.0
    return float(green[ring].mean())


def _tick_point(frame: np.ndarray, panel: Tuple[int, int, int, int],
                fallback: Tuple[float, float]) -> Tuple[int, int]:
    """The blue tick inside ``panel``, or the measured fraction of it.

    Located rather than assumed, so a card stretched by a longer fish name
    still clicks the button and not the paper beside it.  The fallback is not
    a guess about where the button is -- the panel IS up, so the measured
    fraction is where it was on the capture -- it is just less exact.
    """
    px, py, pw, ph = panel
    fx0, fy0, fx1, fy1 = _TICK_SEARCH
    h, w = frame.shape[:2]
    x0 = max(0, min(w, px + int(fx0 * pw)))
    y0 = max(0, min(h, py + int(fy0 * ph)))
    x1 = max(0, min(w, px + int(fx1 * pw)))
    y1 = max(0, min(h, py + int(fy1 * ph)))
    if x1 > x0 and y1 > y0:
        hsv = _hsv(frame[y0:y1, x0:x1])
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        mask = ((hue >= TICK_HUE[0]) & (hue <= TICK_HUE[1])
                & (sat >= TICK_MIN_SAT) & (val >= TICK_MIN_VAL)).astype(np.uint8)
        n, _labels, stats, centroids = cv.connectedComponentsWithStats(mask)
        frame_area = float(h * w)
        best = None
        for i in range(1, n):
            bw, bh, area = int(stats[i][2]), int(stats[i][3]), int(stats[i][4])
            if not (TICK_AREA_FRAC[0] * frame_area <= area
                    <= TICK_AREA_FRAC[1] * frame_area):
                continue
            if bh <= 0 or not 0.5 <= bw / bh <= 2.0:
                continue
            if best is None or area > best[0]:
                best = (area, (int(round(centroids[i][0])) + x0,
                               int(round(centroids[i][1])) + y0))
        if best is not None:
            return best[1]
    return px + int(round(fallback[0] * pw)), py + int(round(fallback[1] * ph))


def detect_sell_dialogue(frame: np.ndarray,
                         panels: Optional[List[Tuple[int, int, int, int, int]]]
                         = None) -> Optional[Tuple[int, int]]:
    """The fisherman's "Sell All" click point, or None.

    The panel appears in the PLAYGROUND, beside the fisherman -- not at the
    dock -- so it is None on every fishing capture.  It is also tested BEFORE
    the catch card, because the panel contains a fish card of its own that is
    the catch card in miniature.

    ``panels`` is the cream-slab census, passed in by :func:`read_fishing` so
    that one frame costs one scan instead of three.  It is an optimisation and
    nothing else: leaving it out re-derives exactly the same list.
    """
    if not _usable(frame):
        return None
    h, w = frame.shape[:2]
    frame_area = float(h * w)
    for x, y, pw, ph, area in (_panels(frame) if panels is None else panels):
        if area < SELL_AREA_FRAC[0] * frame_area:
            break                      # sorted largest-first: nothing left
        if pw < SELL_MIN_W_FRAC * w or ph < SELL_MIN_H_FRAC * h:
            continue
        if _green_ring_fraction(frame, (x, y, pw, ph)) < PANEL_MIN_GREEN_RING:
            # The Settings page is this size and this cream. It is not this.
            continue
        return _tick_point(frame, (x, y, pw, ph), SELL_TICK_FRAC)
    return None


def _notice_exit_point(
    frame: np.ndarray, panel: Tuple[int, int, int, int]
) -> Optional[Tuple[int, int]]:
    """The red Exit button inside a bucket-full notice, or None.

    LOCATED, never assumed, and the whole identification rests on it: a cream
    landscape slab with a green border is not rare enough to click on its own,
    and clicking the wrong thing on a dock the toon is pinned to is expensive.
    So no button, no notice -- the same miss-safe rule `detect_book_icon`
    follows, where a missed match costs a wait and a wrong one costs the run.
    """
    px, py, pw, ph = panel
    h, w = frame.shape[:2]
    fx0, fy0, fx1, fy1 = NOTICE_EXIT_SEARCH
    x0 = max(0, min(w, px + int(fx0 * pw)))
    y0 = max(0, min(h, py + int(fy0 * ph)))
    x1 = max(0, min(w, px + int(fx1 * pw)))
    y1 = max(0, min(h, py + int(fy1 * ph)))
    if x1 <= x0 or y1 <= y0:
        return None
    mask = _red_mask(_hsv(frame[y0:y1, x0:x1]))
    n, _labels, stats, centroids = cv.connectedComponentsWithStats(mask)
    frame_area = float(h * w)
    best = None
    for i in range(1, n):
        bw, bh, area = int(stats[i][2]), int(stats[i][3]), int(stats[i][4])
        if not (NOTICE_EXIT_AREA_FRAC[0] * frame_area <= area
                <= NOTICE_EXIT_AREA_FRAC[1] * frame_area):
            continue
        if bh <= 0 or not (NOTICE_EXIT_ASPECT[0] <= bw / bh
                           <= NOTICE_EXIT_ASPECT[1]):
            continue
        if best is None or area > best[0]:
            best = (area, (int(round(centroids[i][0])) + x0,
                           int(round(centroids[i][1])) + y0))
    return None if best is None else best[1]


def _world_value(frame: np.ndarray, panel: Tuple[int, int, int, int]) -> float:
    """Mean brightness of everything OUTSIDE this card.

    "Is there a game behind this dialog?"  A pond is bright; a client sitting
    on a connect/disconnect screen is near-black.
    """
    x, y, pw, ph = panel
    value = _hsv(frame)[:, :, 2]
    mask = np.ones(value.shape, bool)
    mask[max(0, y):y + ph, max(0, x):x + pw] = False
    return float(value[mask].mean()) if mask.any() else 0.0


def _has_blue_tick(frame: np.ndarray, panel: Tuple[int, int, int, int]) -> bool:
    """Does a blue confirm tick appear ANYWHERE inside this card?

    The whole card, not `_TICK_SEARCH`'s bottom-right corner: this asks a
    different question from "where do I click" -- it asks whether the card
    offers a choice at all -- and a two-button card centres its pair.
    """
    x, y, pw, ph = panel
    h, w = frame.shape[:2]
    hsv = _hsv(frame[max(0, y):y + ph, max(0, x):x + pw])
    if hsv.size == 0:
        return False
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = ((hue >= TICK_HUE[0]) & (hue <= TICK_HUE[1])
            & (sat >= TICK_MIN_SAT) & (val >= TICK_MIN_VAL)).astype(np.uint8)
    n, _labels, stats, _c = cv.connectedComponentsWithStats(mask)
    frame_area = float(h * w)
    for i in range(1, n):
        bw, bh, area = int(stats[i][2]), int(stats[i][3]), int(stats[i][4])
        if not (TICK_AREA_FRAC[0] * frame_area <= area
                <= TICK_AREA_FRAC[1] * frame_area):
            continue
        if bh > 0 and 0.5 <= bw / bh <= 2.0:
            return True
    return False


def detect_bucket_full(frame: np.ndarray,
                       panels: Optional[List[Tuple[int, int, int, int, int]]]
                       = None) -> Optional[Tuple[int, int]]:
    """The bucket-full notice's Exit click point, or None.

    The game's "go sell your fish" modal, which appears on the DOCK and hides
    the F1 coordinate readout behind it.  Returns where to click to dismiss it.

    ``panels`` is the same one-scan-per-frame optimisation the other two panel
    detectors take.
    """
    if not _usable(frame):
        return None
    h, w = frame.shape[:2]
    frame_area = float(h * w)
    for x, y, pw, ph, area in (_panels(frame) if panels is None else panels):
        if area < NOTICE_AREA_FRAC[0] * frame_area:
            break                      # sorted largest-first: nothing left
        if area > NOTICE_AREA_FRAC[1] * frame_area:
            continue
        if not (NOTICE_W_FRAC[0] * w <= pw <= NOTICE_W_FRAC[1] * w):
            continue
        if not (NOTICE_H_FRAC[0] * h <= ph <= NOTICE_H_FRAC[1] * h):
            continue
        if ph <= 0 or not (NOTICE_ASPECT[0] <= pw / ph <= NOTICE_ASPECT[1]):
            continue
        if _green_ring_fraction(frame, (x, y, pw, ph)) < NOTICE_MIN_GREEN_RING:
            continue
        if _world_value(frame, (x, y, pw, ph)) < NOTICE_MIN_WORLD_VALUE:
            continue                   # a dialog on a blank client, not a pond
        if _has_blue_tick(frame, (x, y, pw, ph)):
            # A QUESTION, not a notice.  The game reuses this exact widget --
            # same cream, same green border, same landscape shape, ring 0.474
            # against the notice's 0.510 -- for its yes/no dialogs, and the
            # Party Planner's "Would you like to plan a new party right now?"
            # is 855 of the 910 false positives the ring alone still let
            # through (`recordings/20260801-171020`).  The difference is the
            # BUTTONS: a notice has exactly one and it is red, a question has
            # a blue tick beside the red cross.  Clicking a question's red X
            # answers "no" to something nobody asked the bot about.
            continue
        point = _notice_exit_point(frame, (x, y, pw, ph))
        if point is not None:
            return point
    return None


def detect_catch_card(frame: np.ndarray,
                      panels: Optional[List[Tuple[int, int, int, int, int]]]
                      = None) -> Optional[Tuple[int, int]]:
    """The catch card's blue-tick click point, or None.

    None whenever the sell panel is up: that panel's own fish card carries the
    same border and the same tick, and clicking it there sells nothing.

    ``panels`` is the same optimisation as in :func:`detect_sell_dialogue`.
    """
    if not _usable(frame):
        return None
    if panels is None:
        panels = _panels(frame)
    if detect_sell_dialogue(frame, panels) is not None:
        return None
    h, w = frame.shape[:2]
    frame_area = float(h * w)
    for x, y, pw, ph, area in panels:
        if not (CARD_AREA_FRAC[0] * frame_area <= area
                <= CARD_AREA_FRAC[1] * frame_area):
            continue
        if not (CARD_W_FRAC[0] * w <= pw <= CARD_W_FRAC[1] * w):
            continue
        if not (CARD_H_FRAC[0] * h <= ph <= CARD_H_FRAC[1] * h):
            continue
        if area / float(pw * ph) < CARD_MIN_FILL:
            continue
        if ph <= 0 or not CARD_ASPECT[0] <= pw / ph <= CARD_ASPECT[1]:
            continue
        if y > CARD_MAX_TOP_FRAC * h:
            continue
        if _green_ring_fraction(frame, (x, y, pw, ph)) < PANEL_MIN_GREEN_RING:
            continue
        return _tick_point(frame, (x, y, pw, ph), CARD_TICK_FRAC)
    return None


# ---------------------------------------------------------------------------
# The whole frame
# ---------------------------------------------------------------------------

def exit_point(frame: np.ndarray) -> Tuple[int, int]:
    """The red X that leaves the fishing dock: fixed chrome, always filled."""
    return _point(frame, EXIT_POINT_FRAC)


def read_fishing(frame: np.ndarray) -> FishingReading:
    """Read one frame of the fishing dock.

    ``fish`` is only searched for when the Cast disc is up, because the pond
    mask is meaningless anywhere else and the shape gates were calibrated on
    open water: run over the 23 non-fishing captures in ``reference_ui`` the
    detector finds a spurious shadow on 8 of them, and 0 once gated.

    The two COUNTERS are not gated, because they read correctly on the
    mid-drag frames -- the ones where the Cast disc is green -- and they
    refuse on all 23 negatives anyway.
    """
    if not _usable(frame):
        raise ValueError("read_fishing needs a BGR frame")
    panels = _panels(frame)
    sell = detect_sell_dialogue(frame, panels)
    notice = None if sell is not None else detect_bucket_full(frame, panels)
    card = (None if sell is not None or notice is not None
            else detect_catch_card(frame, panels))
    cast = detect_cast_button(frame, panels)
    present = cast is not None
    fish = find_fish(frame) if present else ()
    return FishingReading(
        ui_present=present,
        cast_center=cast,
        fish=fish,
        bucket=read_bucket(frame),
        jar=read_jar(frame),
        catch_card=card,
        sell_dialogue=sell,
        exit_point=exit_point(frame),
        bucket_full=notice,
    )


# ---------------------------------------------------------------------------
# CLI -- single-frame calibration aid (offline only)
# ---------------------------------------------------------------------------

def main(argv=None) -> int:                               # pragma: no cover
    import argparse

    parser = argparse.ArgumentParser(
        description="Read a fishing frame and print every channel.")
    parser.add_argument("image", nargs="+", help="800x600-ish BGR captures")
    args = parser.parse_args(argv)
    atlas = _MoneyAtlas.get()
    print("money templates: "
          + ", ".join(f"{c}<-{Path(atlas.provenance[c]).name}"
                      for c in sorted(atlas.templates))
          + f"   (missing: {''.join(c for c in '0123456789' if c not in atlas.templates)})")
    for path in args.image:
        frame = cv.imread(path)
        if frame is None:
            print(f"{path}: unreadable")
            continue
        r = read_fishing(frame)
        print(f"\n{Path(path).name}  {frame.shape[1]}x{frame.shape[0]}")
        print(f"  ui_present   : {r.ui_present}  cast {r.cast_center}")
        print(f"  bucket       : {r.bucket}")
        print(f"  jar          : {r.jar}")
        print(f"  catch_card   : {r.catch_card}")
        print(f"  sell_dialogue: {r.sell_dialogue}")
        print(f"  exit_point   : {r.exit_point}")
        for b in r.fish:
            print(f"  fish         : c={b.center} area={b.area:.0f} "
                  f"bbox={b.bbox} aspect={b.bbox[2] / b.bbox[3]:.2f} "
                  f"fill={b.area / (b.bbox[2] * b.bbox[3]):.2f}")
    return 0


if __name__ == "__main__":                                # pragma: no cover
    raise SystemExit(main())
