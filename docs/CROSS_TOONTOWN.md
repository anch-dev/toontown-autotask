# Getting out of Toontown Central

**Where we are.** The bot drives one hood: the Toontown Central playground and
its three streets. Everything else is refused, and it is refused correctly —
`task_missions._prefix` raises *"toon is in X but the task is in Y (no route
between playgrounds yet)"* rather than planning something it cannot drive.

This is the remaining work, in the order it wants doing. It is **two
independent halves** and confusing them wastes effort:

* **Transport** — put the toon in another playground at all. One task, §1.
* **Competence** — once there, know the ground, the doors, the cogs and the
  way home. Everything else.

Transport is the small half and unblocks nothing on its own; competence is
mostly data and re-runs. Neither is started.

---

## Already true, so nobody re-derives it

* **The hood topology is already extracted and correct.** Each Toontown Central
  street carries a tunnel to a neighbouring hood, and `dest_key` names it off
  the DNA: `sillystreet → dg_5100` (Daisy Gardens), `loopylane → mm_4100`
  (Minnie's Melodyland), `punchlineplace → dd_1100` (Donald's Dock). So a
  walking route between hoods exists in the data today; nothing consumes it.
* **The map teleport works, measured live** (FM-66): the Shticker book's map
  page is *clickable*, and one click on Toon Hall at client **(402, 252)** of
  an 800x600 frame — frac `(0.5025, 0.4200)` — teleported a toon from Goofy
  Speedway straight into Toontown Central.
* **Localization already spans every hood.** `book_reset.read_location_by_template`
  scores the "You are in:" box against `vocab.ALL_STREETS` + `vocab.PLAYGROUNDS`,
  which is all **7** playgrounds (the six street hoods plus Chip 'n Dale's
  Acorn Acres, which has none) and all **17** streets. Only the *calibration*
  is TTC-shaped (see §7).
* **Extraction is a list entry per zone, not code.** `ttr_dna.HOOD_STORAGE`
  covers TT/DD/MM/DG/BR/DL and `tools/building_names.py` covers 484 interior
  zones across every hood. `donaldsdock` was added that way and passes every
  zone-generic test. The DNA is already unpacked in `build/dna/`:
  `donalds_dock_{sz,1100,1200,1300}`, `daisys_garden_{sz,5100,5200,5300}`,
  `minnies_melody_land_{sz,4100,4200,4300}`, `the_burrrgh_{sz,3100,3200,3300}`,
  `donalds_dreamland_{sz,9100,9200}` (two streets, not three).
* **`task_vocab` already lists every hood and street**, and `graph_key()`
  normalises them (`"Barnacle Boulevard"` → `barnacleboulevard`).
* **A cross-hood tunnel's `dest_key` is `<hood>_<branch>`** (`dd_1100`) until
  that zone is extracted, at which point it becomes the zone's real key. So
  the naming does not have to change when a hood lands — see
  `extract_world.destination_key`.

---

## 1. The map teleport — the transport primitive

**This is the only task that is not data.** It is also the fix FM-66 is waiting
for, so it pays for itself before any of the rest lands.

Add a stage to `BookResetMachine`: open the book, go to the map page
(`goto_map_page` already exists and is used by every reset), click the target
playground, wait out the blackout, re-read "You are in:". `book_reset` already
owns the book-state care this needs — `corner_serves_book`, the Settings-panel
dismissal, the DEFER contract, the `panel_blocked` registration.

What it needs that does not exist:

* **A click target per playground.** Only Toontown Central's is measured
  (`(0.5025, 0.4200)`). The other five want the same treatment: open the map,
  screenshot, read off the fraction. That is six numbers and a live session.
* **A confirmation test.** The reset flow's rule applies: never report DONE off
  a click, only off a re-read that names where the toon now is.

Then point `_ask_the_book_for_a_way_home` at it instead of the ordinary reset,
which is the case it was written for and cannot currently solve — *Back to
Playground* from an ungraphed zone goes to the estate, whose own
*Back to Playground* returns to the zone it came from. The detour is a loop.

**The alternative is walking**, tunnel to tunnel, which the topology above
already supports. It is strictly worse for a first implementation: it crosses
two streets full of cogs to reach a place one click reaches, and it needs every
intervening street graphed or extracted. Worth revisiting only if the map click
turns out to be unreliable.

## 2. Un-hardcode "the playground is TTC"

Four tables say it, all currently `{"Toontown Central": "ttc"}` or its
projection, and all deliberately duplicated so the driving path adds no import:

| where | shape |
|---|---|
| `book_reset.PLAYGROUND_GRAPHS` | display name → key — **the source of truth** |
| `task_missions.PLAYGROUND_GRAPHS` | the set of keys |
| `task_resolver.PLAYGROUND_GRAPH_NAMES` | key → display name |
| `navigate_mission.PLAYGROUND_GRAPH_KEYS` | the set of keys, for `door_entry_applies` |

They should be derived from what is *available* (a graph or an extracted
world), not listed. Keep the duplication — it is load-bearing for import order
— but make each one a derivation of the same rule. Cheap, and it is the change
that makes §4 take effect without further edits.

## 3. `street_playgrounds` / `supported_streets` should read the extracted world

Both walk `graphs.json` only: a street is routable when a *graphed playground*
has a *tunnel node labelled with its key*. That is why `donaldsdock` resolves a
VISIT and then refuses to build a mission.

The extracted worlds now carry the same fact, derived rather than hand-labelled
(`tunnel.dest_key`), so this is a second source for the same lookup. Keep the
graph as the first answer — the hand labels are inconsistent by history and
`tunnel_by_label` already accepts either vocabulary.

**Blast radius: moderate.** `shuttle_labels` and `_return_leg` key on the same
labels, and `_return_leg` asks for `(playground, f"{playground}-tunnel")`
explicitly. A street reached only through extracted data has neither name in
any graph, so those two need the same treatment or they will refuse a street
§3 just made routable.

## 4. The inter-playground leg

`_prefix` has four cases and raises on the fifth (`home != playground`). With
§1 in hand the fifth becomes a leg: *teleport to the target playground*, then
the ordinary playground → street tunnel leg.

It is shaped like `_return_leg`, which already models "this leg is finished by
the book, not by walking" via `teleport_to` — the runner takes the shortcut in
RETURNING and drives the leg on foot when no handler is registered. A
cross-playground leg has no on-foot equivalent today, so it must refuse rather
than silently walk; that asymmetry is worth writing down in the leg itself.

## 5. Extract the remaining hoods

A `ZONES` entry each and a re-run. 18 more zones (Donald's Dreamland has two
streets). Expect ~30 minutes of extraction and no code.

**Do not treat it as free.** Donald's Dock is the warning: 5/5 doors named and
every zone-generic test green, but `tools/evaluate_field_nav` arrives on only
**16 of 28** simulated drives and the Gag Shop approach is unreachable
altogether. Every new zone needs `validate_world` (recall, approaches,
name comparison) and `evaluate_field_nav` (can you actually get between the
doors) before anything routes to it. Recall needs recordings, which a zone the
bot has never driven does not have — so the first visit to a new hood is a
`--record` run, and the recall number comes after.

## 6. Cog spawn data for the other 14 streets

`data/street_cog_spawns.json` holds suit splits for `Silly Street`,
`Loopy Lane`, `Punchline Place` and nothing else. `_best_street_for_dept`
degrades honestly (it prefers a graphed street and says so in `reason`), so a
cog task outside TTC picks a street for no reason. Hand data, from the wiki or
from counting live.

## 7. Localization calibration outside TTC

The vocabulary spans every hood (see "Already true"), but `whole_line_score`'s
calibration does not: FM-63 measured it over the **12 distinct location boxes
in `recordings/`**, all Toontown Central, and the accept threshold (0.60) and
the estate's must-refuse ceiling (0.453) sit in the gap those twelve leave.
A hood whose street names are longer or shorter than TTC's is untested. Capture
a location box per hood before trusting a reset there.

## 8. Interiors — a cheap experiment first, not a graphing job

`indoor0/1/2` are hand graphs with an `expected-spawn`, matched by the toon's
first indoor pose. **The interiors are shared models**, so the same handful of
layouts should appear in every hood at the same interior-frame coordinates — in
which case the existing three graphs already work everywhere and this task is
*zero*.

That is a hypothesis, not a finding. Test it the moment a toon is inside a
building in a second hood: `indoor_visit.match_interior` logs its candidate
table on the way in, so one visit answers it. If the spawns differ, each hood
needs its own graphs and this becomes the largest task on the list.

## 9. The long tail, each one line

* `task_resolver.DEFAULT_FISHING_PLAYGROUND = "ttc"` — the fallback when the
  toon's own playground has no graphed pond. A pond is graph data
  (`fishing*` + `fisherman` nodes), so each new playground needs two nodes or
  fishing there refuses **by name**, which is the honest failure.
* `laff_recovery` heals only in a playground and decides that on the **graph
  key**, never the display name; an unknown key counts as "not here" and costs
  one trip. It generalises for free once §2 lands.
* `bot_init.hq_pickup_option` refuses with *"current playground is unknown or
  ungraphed"* — same fix.
* `auto_pilot` stands down on that refusal, which is what turns a toon in the
  wrong hood into a parked run. §1 is what un-parks it.

---

## Deliberately not on this list

* **Cog HQs, Goofy Speedway, the estate, minigames.** `ttc` has a tunnel to
  Goofy Speedway and `street_playgrounds` skips it on purpose. Nothing should
  route into a zone the bot has no business in — FM-66 is what happens when a
  toon ends up in one by accident, and §1 is its escape, not its entrance.
* **Cog buildings.** Orthogonal, and already refused by `task_resolver`.
* **Trolley / racing / golf transport.** The map teleport is one click.

## Validation available

* `python -m tools.extract_world --zone <key>` then `python -m tools.validate_world --zone <key>`
  — recall, door and tunnel approach walkability, pocketed approaches,
  unlabelled tunnels, and the hand-graph door-name comparison.
* `python -m tools.evaluate_field_nav --zone <key>` — simulated drives between
  every door and tunnel. **This is the one that caught Donald's Dock**; a zone
  that passes `validate_world` can still be undrivable.
* `python -m tools.ab_nav_report <run>...` for anything that touches steering.
* The `task_panel` / `task_card` telemetry (docs/RECORDING.md) is what will say
  whether a card from a new hood READ correctly, which is a different question
  from whether it routed.
