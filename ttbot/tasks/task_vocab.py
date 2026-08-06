"""Closed-vocabulary registry for the task-panel reader.

Only the CLOSED part of the card language lives here: the five headers, the
32 cog names (+ plurals), playgrounds, streets, cog HQs, the literal
location strings, the progress-bar pattern words, and the generic/building
target phrases.  Building names are a partial, growing list harvested from
graphs.json door nodes -- OCR text is fuzzy-snapped onto them only when a
good match exists.

Deliberately NOT here: NPC names (~700+) and recover-item names (~100+).
Those fields keep raw OCR text and are marked non-actionable on the Task.

Sources:
  - cog names:      generate_nametags.COGS (the 32 suits)
  - buildings:      graphs.json door nodes via graph_io (placeholder names
                    such as "nameless3" / "HQdoor0" are filtered out)
  - streets:        the standard Toontown street lists per playground
"""

from __future__ import annotations

import re
from pathlib import Path

from ttbot.paths import GRAPHS_JSON

from ttbot.perception.generate_nametags import COGS

# --------------------------------------------------------------------- cogs
COG_DEPTS = list(COGS)                       # Sellbot, Cashbot, Lawbot, Bossbot
COG_NAMES = [name for names in COGS.values() for name in names]

# The game pluralises suit names on WANTED / RECOVER cards ("6 Bloodsuckers",
# "from: Legal Eagles").  Irregulars first, else just append s.
_IRREGULAR_PLURALS = {
    'Flunky': 'Flunkies',
    'Yesman': 'Yesmen',
    'Mover & Shaker': 'Movers & Shakers',
    'The Mingler': 'Minglers',
    'The Big Cheese': 'Big Cheeses',
    'Money Bags': 'Money Bags',
}


def plural_cog(name: str) -> str:
    return _IRREGULAR_PLURALS.get(name, name + 's')


COG_PLURALS = {plural_cog(n): n for n in COG_NAMES}

# Generic cog targets ("140 Level 10+ Cogs", "36 Level 10+ Skelecogs",
# "20 Sellbots", ...).  Level cap 12 covers every street task tier.
GENERIC_COG_WORDS = ['Cogs', 'Skelecogs', 'Version 2.0 Cogs']
DEPT_PLURALS = {d + 's': d for d in COG_DEPTS}
MAX_MIN_LEVEL = 12

# ---------------------------------------------------------------- locations
PLAYGROUNDS = [
    'Toontown Central', "Donald's Dock", 'Daisy Gardens',
    "Minnie's Melodyland", 'The Brrrgh', "Donald's Dreamland",
    "Chip 'n Dale's Acorn Acres",
]

STREETS = {
    'Toontown Central': ['Silly Street', 'Loopy Lane', 'Punchline Place'],
    "Donald's Dock": ['Barnacle Boulevard', 'Seaweed Street',
                      'Lighthouse Lane'],
    'Daisy Gardens': ['Elm Street', 'Maple Street', 'Oak Street'],
    "Minnie's Melodyland": ['Alto Avenue', 'Baritone Boulevard',
                            'Tenor Terrace'],
    'The Brrrgh': ['Walrus Way', 'Sleet Street', 'Polar Place'],
    "Donald's Dreamland": ['Lullaby Lane', 'Pajama Place'],
    "Chip 'n Dale's Acorn Acres": [],
}
ALL_STREETS = [s for streets in STREETS.values() for s in streets]

COG_HQS = ['Sellbot HQ', 'Cashbot HQ', 'Lawbot HQ', 'Bossbot HQ']

# Literal location strings the cards use verbatim.
ANYWHERE = 'Anywhere'
ANY_STREET = 'Any Street'
ANY_NEIGHBORHOOD = 'Any Neighborhood'
TOON_HQ = 'Toon HQ'
# What a card prints in its STREET slot when the building is in the playground
# itself rather than on a street:
#
#     VISIT / Professor Pete / Toontown School House / Playground /
#     Toontown Central
#
# Missing from this list, "Playground" is not a location, so the bottom-up
# location scan stops at it and `claim_building` swallows it as the last body
# line -- the card read `building='Toonfown School House Playground'`, which
# scores 75.5 against the real *Toontown School House* and misses the 78
# cutoff by two and a half points. Live, 2026-08-06: the bot walked to Toon HQ,
# was offered that card, refused it and stood down on the repeat guard, three
# runs running. Every card for a playground building has this shape, so this
# one word gates the School House, the Library, the Bank, the Clothing Shop,
# the Pet Shop and Toon Hall at once.
PLAYGROUND_SLOT = 'Playground'
LOCATION_LITERALS = [ANYWHERE, ANY_STREET, ANY_NEIGHBORHOOD, TOON_HQ,
                     PLAYGROUND_SLOT]

IN_PLAYGROUND = {f'In {p}': p for p in PLAYGROUNDS}


def location_line_candidates() -> list[str]:
    """Every string a location line can be, in one flat list."""
    return (LOCATION_LITERALS + list(IN_PLAYGROUND) + PLAYGROUNDS
            + ALL_STREETS + COG_HQS)


# ---------------------------------------------------------------- buildings
# nameless3, door0, HQdoor1 ... single-token editor placeholders; real
# building names contain spaces (or at least never end in a bare index).
# 'Nameless' (capitalised, no trailing index) slipped through and reached the
# vocabulary as a real building -- five Silly Street doors carry it. A short,
# generic entry like that is a magnet for fuzzy matching, so any garbled OCR
# snaps onto it instead of failing cleanly.
_PLACEHOLDER = re.compile(r'^(?:[a-z]+\d*|[A-Za-z]+\d+|[Nn]ameless)$')
_GRAPHS_JSON = GRAPHS_JSON


def building_names(graphs_path: Path | None = None) -> list[str]:
    """Human-readable building names harvested from graphs.json door nodes.

    A partial list that grows as streets get graphed; OCR building text is
    snapped onto it only when the fuzzy match is good, otherwise kept raw.
    """
    import json
    path = graphs_path or _GRAPHS_JSON
    names: set[str] = set()
    try:
        graphs = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return sorted(names)
    for graph in graphs.values():
        for node in graph.get('nodes', []):
            name = node.get('building')
            if name and not _PLACEHOLDER.match(name):
                names.add(name)
    return sorted(names)


# --------------------------------------------------------------- structural
FROM_LABEL = 'from:'
RETURN_TO_LABEL = 'Return to:'
TO_LABEL = 'to:'
BY_LABEL = 'by:'
HEADERS = ['WANTED', 'RECOVER', 'DEFEAT', 'VISIT', 'COMPLETE', 'DELIVER']

# What a RECOVER card names after "by:" -- an ACTIVITY, not a suit.  The card
# is headed RECOVER like any other, so this list is the only thing that
# distinguishes "recover 4 Goldfish by: Fishing" from a cog hunt.  Closed and
# tiny; grows as captures turn up.  Reading the activity is what lets the bot
# REFUSE the ones it cannot do instead of taking the word for a cog name and
# hunting the street for it.
ACTIVITIES = ['Fishing']

# ...and the ones it CAN do.  Fishing landed 2026-08-03 (`fishing_session.py`,
# FISHING.md): stand on the dock, cast at the shadows, sell the bucket to the
# fisherman, let the book decide when the item finally dropped.  Everything
# else in ACTIVITIES is still `supported=False`, which is the whole point of
# keeping the two lists apart -- a new activity word must be implemented before
# it is accepted, not merely recognised.
SUPPORTED_ACTIVITIES = ['Fishing']

# Verbs the progress bar uses: "3 of 6 defeated".
PROGRESS_VERBS = ['defeated', 'recovered', 'completed', 'rescued', 'visited']

STORY_WORDS = ['One', 'Two', 'Three', 'Four', 'Five']


def building_target_candidates() -> list[str]:
    """'Five+ Story Lawbot Buildings' style DEFEAT targets (no count)."""
    out = []
    for story in STORY_WORDS:
        for dept in [''] + COG_DEPTS:
            words = [f'{story}+', 'Story'] + ([dept] if dept else []) \
                + ['Buildings']
            out.append(' '.join(words))
            out.append(' '.join(words[:-1] + ['Building']))
    return out


def cog_target_candidates() -> list[str]:
    """Suffixes of a WANTED target line after the leading count."""
    out = list(COG_PLURALS) + list(COG_NAMES)        # "Bloodsuckers", ...
    out += list(DEPT_PLURALS) + GENERIC_COG_WORDS    # "Sellbots", "Cogs"
    for k in range(1, MAX_MIN_LEVEL + 1):
        for word in GENERIC_COG_WORDS:
            out.append(f'Level {k}+ {word}')
    return out


# The definite article the game prints on a RECOVER card's GENERIC and
# department sources ("The Cogs", "The Sellbots") and never on a specific suit
# ("Legal Eagles").
ARTICLE = 'The '


def cog_source_candidates() -> list[str]:
    """Every string a RECOVER card's "from:" caption can be.

    Same language as a WANTED target minus the leading count, plus the
    articled forms.  It needs a vocabulary of its own because the naive one --
    the 32 suit names and their plurals -- cannot express the commonest
    source of all: a "Recover <object> from: The Cogs" card, whose item drops
    from ANY cog.  Read against suit names only, "The Cogs" fuzzy-snapped onto
    "Big Wigs" and sent the hunt after one specific level-8 Bossbot.
    """
    bare = cog_target_candidates()
    return bare + [ARTICLE + b for b in bare]
