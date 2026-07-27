# INTEGRATION.md — the wave-2 integration contract

This is the contract the nine wave-2 agents build against. Agent 1 (this
document's author) created the seams: the MissionRunner FSM states, the
detector/handler protocols, the TaskProvider, controls gating and BotStatus.
**No feature behavior was implemented — only stubs and contracts.** Read this
before writing code, then stay inside your ownership lane (see the map at the
bottom).

New/changed files created by agent 1:

- `mission_contracts.py` — all cross-boundary dataclasses/protocols (NEW).
- `task_provider.py` — TaskProvider protocol + trivial impls (NEW).
- `navigate_mission.py` — FSM extensions + the live-loop seam (OWNED by agent 1).
- `street_runtime.py` — one additive method `KeyController.set_enabled` (minimal).
- `test_mission_integration.py` — contract tests (NEW).

---

## 1. State machine

```
                         ┌─────────── start() ───────────┐
                         │                               ▼
   (start_idle=True) ── IDLE ◄─────────── RESET(done) ── (any recovery)
        │  ▲              │  ▲                 ▲
   stop()│  │ stop()      │  │                 │ ESCALATE from BATTLE/RECOVER_DOOR
        │  └──────────────┘  │                 │  (or STALLED/COORDS_LOST/LOW_LAFF)
        ▼                    │                 │
    ACQUIRING ──lock──► DRIVING ──arrive(normal)──► DRIVING (next leg)
        ▲   │                │  │
        │   └─timeout─► FAILED│  ├─arrive(drive_through)─► ENTERING_TUNNEL ─black─► TRANSITION
        │                    │  ├─black(drive_through)──► TRANSITION ──lock──► DRIVING
   BATTLE(done)              │  └─black(normal)─────────► FAILED
   RECOVER_DOOR(done)        │
        └── resume leg ◄─────┤   ─── per-tick anomaly hooks (DRIVING only) ───►
                             │        BATTLE_ENTERED  → BATTLE
   TRANSITION ──lock──► DRIVING       WRONG_INTERIOR  → RECOVER_DOOR
        └─timeout─► FAILED            STALLED         → RESET
                                     COORDS_LOST     → RESET
                                     LOW_LAFF        → RESET (→ IDLE, controls off)

   (ACQUIRING|TRANSITION|DRIVING) ─leg.teleport_to─► RETURNING ─done─► TRANSITION
                                   (+ a RESET handler)      └escalate─► RESET
```

### States (MissionRunner class constants)

| Constant | Value | Meaning |
|---|---|---|
| `IDLE` | `"IDLE"` | Parked; keys disabled; polls TaskProvider. **NEW** |
| `ACQUIRING` | `"ACQUIRING"` | Waiting for a 5-sample coordinate lock. |
| `DRIVING` | `"DRIVING"` | Following the route; **anomaly detectors polled here**. |
| `ENTERING_TUNNEL` | `"ENTERING TUNNEL"` | Holding forward into a tunnel mouth. |
| `TRANSITION` | `"TRANSITION"` | Zone loading; coordinates reset. |
| `BATTLE` | `"BATTLE"` | Cog battle. Handler-delegated (inline fallback). **NEW handler seam** |
| `RECOVER_DOOR` | `"RECOVER DOOR"` | Wrong interior recovery. Handler-delegated. **NEW** |
| `RESET` | `"RESET"` | Return-to-playground reset. Handler-delegated. **NEW** |
| `RETURNING` | `"RETURNING"` | **Planned** book teleport for a `teleport_to` leg. Borrows the RESET handler. **NEW** |
| `DONE` | `"DONE"` | Mission complete (terminal). |
| `FAILED` | `"FAILED"` | Terminal failure; `directive.failure` explains. |

`MissionRunner.HANDLER_STATES == (BATTLE, RECOVER_DOOR, RESET, RETURNING)`.

`RETURNING` is the odd one out: it is not a recovery state and no anomaly maps
to it. A mission leg whose only job is to get the toon off a street and back
into its playground carries `Leg.teleport_to = "<playground graph>"`, and the
runner finishes it with the Shticker book instead of walking the street — one
click and a load screen rather than the length of a street past every cog and
shop door on it. `teleport_to` is a HINT, never a leg kind: the leg's `target`
is still the tunnel home, and with no RESET handler registered the leg is
driven on foot exactly as before. It also takes **no stub**: `StopHandler`
reports DONE without touching the book, which here would advance the leg with
the toon still standing on the street, so `_active_handler(RETURNING)` returns
`handlers.get(RESET)` and nothing else.

### Legal transitions into the new states

- Into `BATTLE`: the built-in battle-signal preempt (unchanged) **or** an
  `AnomalyEvent(BATTLE_ENTERED)` from a detector.
- Into `RECOVER_DOOR`: `AnomalyEvent(WRONG_INTERIOR)`.
- Into `RESET`: `AnomalyEvent(STALLED | COORDS_LOST | LOW_LAFF)`, **or** an
  `ESCALATE` from the BATTLE/RECOVER_DOOR/RETURNING handler.
- Into `RETURNING`: the active leg carries `teleport_to` AND a RESET handler is
  registered (`_teleport_ready`). Checked before the ACQUIRING/DRIVING bodies,
  so the shortcut waits for neither a coordinate lock nor a route.
- Out of a handler state: `HandlerResult.done()` → resume leg via `ACQUIRING`
  (a RESET that reports `done()` parks in `IDLE` with controls off instead;
  if it carries `reset_graph`, the active leg is first switched onto that
  playground graph with graph/reset/replan edges raised — FM-10);
  `HandlerResult.escalate()` → `RESET` (or `FAILED` if already in `RESET`).
- Out of `RETURNING`: `done()` **advances** the leg via `_advance(via_transition=
  True)` → `TRANSITION` (a landed teleport is an arrival, not a recovery: the
  mission carries on at the next leg, which `Mission.__post_init__` requires to
  be on the `teleport_to` graph). A `reset_graph` the handler read off the book
  then overrides `CurrentArea`, so a teleport that lands somewhere the mission
  does not run parks cleanly in `IDLE` instead of planning in the wrong frame.
- `IDLE`: entered by `start_idle=True`, `stop()`, or a completed RESET; left
  only by `start()`.

**Backward-compatibility invariant:** with no detectors/handlers registered
and no snapshot passed, `update()` is byte-for-byte identical to the
pre-integration runner. BATTLE keeps its inline behavior; RECOVER_DOOR/RESET/
IDLE are unreachable. All pre-existing tests pass unmodified.

---

## 2. Contracts (in `mission_contracts.py`)

### `TickSnapshot` (dataclass, additive-extensible)
Per-tick perception bundle handed to detectors and handlers.
```
now: float; state: str; leg_index: int; leg_description: str
frame: np.ndarray | None      # RAW BGR capture (cog-detector input)
position: Point | None        # None while coordinates are lost
heading: float | None
coordinates_ready: bool; black_screen: bool; battle: bool
```
Append new fields with defaults; never reorder/remove.

### `AnomalyKind` (Enum)
`BATTLE_ENTERED, WRONG_INTERIOR, STALLED, COORDS_LOST, LOW_LAFF`.

### `AnomalyEvent` (frozen dataclass)
```
kind: AnomalyKind
detail: str = ""              # human-readable, shown in status/telemetry
data: dict[str, Any] = {}     # free-form bag (e.g. {"laff": 8, "cogs": 2})
.target_state -> str          # via ANOMALY_TARGET_STATE
```
`ANOMALY_TARGET_STATE`: BATTLE_ENTERED→BATTLE, WRONG_INTERIOR→RECOVER_DOOR,
STALLED/COORDS_LOST/LOW_LAFF→RESET.

### `AnomalyDetector` (runtime_checkable Protocol)
```python
def check(self, snapshot: TickSnapshot) -> AnomalyEvent | None: ...
```
Polled once per DRIVING tick, in registration order; first non-None wins.
Must be cheap and side-effect free. Example:
```python
class LowLaffWatchdog:
    def __init__(self, reader, floor=10): ...
    def check(self, snap):
        laff = self.reader.read(snap.frame)          # your laff reader
        if laff is not None and laff < self.floor:
            return AnomalyEvent(AnomalyKind.LOW_LAFF, f"laff {laff}", {"laff": laff})
        return None
```

### `HandlerResult` (frozen dataclass)
```
status: "BUSY" | "DONE" | "ESCALATE"    (class consts BUSY/DONE/ESCALATE)
release_keys: bool = True    # BUSY: release all movement keys this tick
hold_forward: bool = False   # BUSY: hold the forward key
command: ControlCommand | None = None   # BUSY: full steering override
detail: str = ""             # appended to the status string
reset_graph: str | None = None   # RESET->DONE only: graphs.json key to
                                 # localize against after a playground reset
```
Constructors: `HandlerResult.busy(release_keys=, hold_forward=, command=,
detail=)`, `HandlerResult.done(detail="", *, reset_graph=None)`,
`HandlerResult.escalate(detail="")`. `reset_graph` (additive, added 2026-07-24)
is consulted only on a RESET→DONE result: the return-to-playground handler sets
it to the graphs.json key of the playground the toon landed in, and
MissionRunner switches the active leg onto that graph before parking in IDLE so
a later resume localizes against the playground graph, not the stale street
graph (FM-10). None = park in IDLE without swapping (the safe fallback).
On BUSY the runner applies `command` if set, else honors `hold_forward` /
`release_keys`; `suppress_coordinate_loss` is set automatically whenever a
handler is steering so the loop won't fight it.

### `StateHandler` (runtime_checkable Protocol) + `BaseStateHandler`
```python
def step(self, snapshot: TickSnapshot) -> HandlerResult: ...   # required
def enter(self, snapshot) -> None: ...   # optional lifecycle
def exit(self, snapshot) -> None: ...    # optional lifecycle
```
Subclass `BaseStateHandler` (supplies no-op enter/exit). `enter` fires on the
tick the state is entered (before the first `step`); `exit` fires on done/
escalate.

#### Handler execution model (CANONICAL — read before writing a handler)

**One `step()` = one capture-analyze-act cycle. A handler MUST NOT block the
loop for the whole activity.** `MissionRunner.update()` calls the active
handler's `step()` exactly once per mission tick and applies its
`HandlerResult`; the live loop then renders, records, paces, and ticks again.
A handler that internally loops-to-completion (an inner `while` with `sleep`s)
freezes the *entire* loop — the dashboard goes "not responding", the Start/Stop
button dies, and every wall-clock baseline sampled before the tick (the
reacquire timer, watchdog accumulators) becomes a landmine on resume (this was
FM-12, and the whole `_ui_pump_sleep` pump existed only to paper over it).

So a long recovery is a **tick-based state machine**: keep the progress state
on the handler, do at most one capture + one decision + one click per `step()`,
and return `HandlerResult.busy(...)` until it resolves. Time-based waits use a
deadline read from an injected clock (`time_fn`) compared against the current
time — **never** a count of `step()` calls treated as seconds (ticks are not a
fixed duration). The two production recovery handlers follow this exactly:

* **BATTLE** — `BattleHandler.step` advances a `combat_controller.BattleMachine`
  one cycle per tick (read battle → policy picks one gag → click it → BUSY),
  looping over rounds across many ticks; `run_battle()` remains a thin wrapper
  that spins the same machine to completion for the CLI/tests.
* **RESET** — `BookResetHandler.step` advances a `book_reset.BookResetMachine`
  one stage-step per tick (open → click MAP tab → read location → Back to
  Playground), each stage with its own `time_fn` deadline; `run_book_reset()`
  is the equivalent blocking wrapper for the CLI/tests.

Example (correct) tick-based handler:
```python
class BattleHandler(BaseStateHandler):
    def enter(self, snap): self._machine = None
    def step(self, snap):
        if self._machine is None:
            self._machine = BattleMachine(self._capture, ...)   # tick-based
        outcome = self._machine.advance()          # ONE capture-analyze-act
        if outcome == "BUSY":
            return HandlerResult.busy(release_keys=True)
        if outcome == "exited":
            return HandlerResult.done("battle won")
        return HandlerResult.escalate(f"battle {outcome}")
```
A test proves the tick discipline: drive `step()` in a loop with the clock
advanced between calls, assert it returns BUSY more than once (it genuinely
spanned ticks) and that an early re-call before the machine's tick gate is a
BUSY no-op that captures nothing.

**Frame source.** `TickSnapshot.frame` is the frame captured at the *top* of
the tick — one tick stale by the time the handler acts, and irrelevant to a
handler that clicks and then needs to read the *result*. So the two production
machines **capture their own fresh frame each cycle** (`BattleMachine` via
`capture.get_screenshot()`, `BookResetMachine` via `BookResetActions.capture_fn`)
rather than reusing `snapshot.frame`. Cheap detectors (`check()`) do use
`snapshot.frame` — they must not capture. If a future handler only *inspects*
without acting, reusing `snapshot.frame` is fine; anything that clicks-then-reads
must re-capture.

### Default stub handlers
`EscalateHandler` (immediately ESCALATE — default for RECOVER_DOOR),
`StopHandler` (immediately DONE → IDLE — default for RESET), `NoOpHandler`
(BUSY forever). `DEFAULT_HANDLERS = {RECOVER_DOOR: EscalateHandler(), RESET:
StopHandler()}`. **BATTLE is intentionally absent** so it falls back to inline,
and so is **RETURNING** — a stub that reports DONE without driving the book
would advance a teleport leg with the toon still on the street, so no handler
means no shortcut and the leg is walked.

### `BotStatus` (dataclass) + `summarize_task(task) -> str | None`
Read-only dashboard snapshot from `MissionRunner.status()`:
```
state, controls_enabled, task_summary, target_description, battle_info,
laff (None for now), last_anomaly, leg_index, leg_count, leg_progress (None)
```

### `TaskProvider` (Protocol, in `task_provider.py`)
```python
def poll(self) -> Task | None: ...   # next task, NOT consumed (idempotent)
def ack(self, task) -> None: ...     # consume so it isn't re-delivered
```
Impls provided: `NullTaskProvider` (default), `StaticTaskProvider` (FIFO, for
tests). The runner polls in IDLE and stores the result on `current_task`; it
does **not** ack (Task→legs resolution is wave-1, which acks after resolving).
`task_reader` is imported lazily/TYPE_CHECKING-only — importing task_provider
never pulls cv2/PIL/paddle.

---

## 3. Tick order (live loop, `navigate_mission.main`)

Per tick, in order:
1. Escape poll (emergency stop).
2. `perception.read()` → capture frame + F1-OCR coordinate fix.
3. Compute `black` (black-screen) and `battle` (red gag panel, only when
   coordinates lost and not black).
4. Build `TickSnapshot` from the frame + fix + current runner state/leg.
5. `runner.update(Observation, snapshot)` — inside update():
   a. reset per-tick handler outputs;
   b. IDLE short-circuit (poll TaskProvider, keys off);
   c. battle-signal preempt (unchanged);
   d. BATTLE/RECOVER_DOOR/RESET/RETURNING → run the state handler;
   d2. a `teleport_to` leg with a RESET handler available → enter RETURNING
       (before ACQUIRING/DRIVING: the shortcut needs no lock and no route);
   e. **DRIVING → poll anomaly detectors first**, then the normal
      black/arrival/progress chain;
   f. build the `Directive`.
6. `controller.set_enabled(directive.controls_enabled and not dry_run)`.
7. Apply keys: `release_keys` → stop; coordinate-loss release (unless
   `suppress_coordinate_loss`); `wiggle_forward`; `handler_command`; else the
   DRIVING/ENTERING_TUNNEL steering.
8. Render dashboard, record telemetry, sleep to frame budget.

Detectors see the frame/pose for the tick that is *about to be steered*.
Handlers run before steering, so their `command` overrides everything else.

---

## 4. `Directive` additive fields (navigate_mission)
New, defaulted so old consumers are unaffected: `controls_enabled: bool =
True`, `handler_command: ControlCommand | None = None`, `wiggle_turn: int = 0`
(coord-loss cosine sweep direction: +1 LEFT / -1 RIGHT / 0 straight, non-zero
only while `wiggle_forward` is set — Part B2).

---

## 5. File-ownership map

**`navigate_mission.py` belongs to agent 1 (integration).** Later agents may
**only append registrations between the marked `wave-2 registrations: BEGIN/
END` lines** of the INTEGRATION SEAM block in `main()` — assigning into the
`detectors` list, the `handlers` dict, or `task_provider`. Do not edit
`MissionRunner`, `update()`, the tick loop, or anything else in this file. If
you think you need a new field on `TickSnapshot`/`Directive`/`BotStatus`,
request it from agent 1 (it will be added additively).

| Agent | Owns (edit/create) |
|---|---|
| combat-recalibration | `combat_vision.py`, `combat_actions.py`, `combat_policy.py`, `test_combat.py`, `COMBAT.md`, combat reference images |
| book-reset | new `book_reset.py` + `test_book_reset.py` |
| task-pipeline | new task-provider impls (e.g. `live_task_provider.py`, `scripted_task_provider.py`), new `task_resolver.py`, new TTC suit-split data file, their tests |
| door-targeting | `navigation.py` (door attach), `door_avoidance.py` (target whitelist), their tests |
| cog-eval-homing | `gap_planner.py`, `cog_avoidance.py`, a new eval script, their tests |
| battle-recovery | new `battle_handler.py` + registration + `test_battle_handler.py` |
| door-recovery | new `door_recovery.py` (detector + handler) + registration + its test |
| watchdogs | new watchdog module + overworld laff reader + tests |
| dashboard | `navigation_visualizer.py` (+ consume `BotStatus` / `runner.status()` / `start()`/`stop()`) |
| integration (agent 1) | `navigate_mission.py`, `mission_contracts.py`, `task_provider.py`, `test_mission_integration.py`, `KeyController.set_enabled` in `street_runtime.py`, this file |

Shared read-only files (contracts): `mission_contracts.py`, `task_provider.py`
— import from these, do not edit them (request changes from agent 1).

---

## 6. Registration recipe (for wave-2 handler/detector agents)

In `navigate_mission.main`, between the marked BEGIN/END lines:
```python
# battle-recovery
from battle_handler import BattleHandler
handlers[MissionRunner.BATTLE] = BattleHandler(...)

# door-recovery
from door_recovery import WrongInteriorDetector, DoorRecoveryHandler
detectors.append(WrongInteriorDetector(...))
handlers[MissionRunner.RECOVER_DOOR] = DoorRecoveryHandler(...)

# watchdogs
from watchdogs import StallWatchdog, CoordsLostWatchdog, LowLaffWatchdog
detectors += [StallWatchdog(...), CoordsLostWatchdog(...), LowLaffWatchdog(...)]
handlers[MissionRunner.RESET] = BookResetHandler(...)   # from book_reset

# task-pipeline
from live_task_provider import LiveTaskReaderProvider
task_provider = LiveTaskReaderProvider(...)
```

---

## 7. Deliberately left undecided (for wave-2 / later coordination)

- **Who registers the RESET handler.** `book_reset.py` supplies the
  return-to-playground primitive; whether the RESET handler wiring lives with
  book-reset or watchdogs is a coordination call. Default = `StopHandler`
  (parks in IDLE).
- **Resume-after-reset policy.** Every completed RESET currently parks in
  IDLE with controls off (safe). Whether STALLED/COORDS_LOST resets should
  instead re-resolve the task and resume is left to task-resolution (wave-1).
- **Task→legs resolution and ack timing.** The runner stores `current_task`
  but never acks and never builds legs from it — `task_resolver` owns that,
  and should ack once it has consumed the task.
- **`AnomalyEvent.data` keys.** Conventions (e.g. `"laff"`, `"cogs"`) are up
  to the producing detector / consuming handler pair; document new keys here.
- **`BotStatus.laff` / `battle_info` / `leg_progress`.** Placeholders (None):
  the watchdog laff reader and battle handler fill these once they exist —
  request the wiring from agent 1.

---

## 8. `CurrentArea` — ground-truth "where the toon IS" (2026-07-24)

`CurrentArea` (a small runtime dataclass in `navigate_mission.py`, **not** a
contract — it is mutable runtime state, owned by `MissionRunner`) decouples
"which graph is the toon in" from "which mission leg is active". Before it, the
current graph was read off `runner.leg.graph_name`, which silently went wrong
whenever mission structure diverged from reality (a book reset to the
playground when the mission has no playground leg; a MISSION FAILED
mid-transition; a street-only task). It carries `graph_key` (graphs.json key or
None when ungraphed/unknown), a human-readable `name`, the `source` that last
set it, and `since` (observation-clock time).

**Who updates it, in ground-truth priority order:**

| Source | Where | What it sets |
|---|---|---|
| Book reset (highest) | `_apply_handler_result` on RESET→DONE, from `HandlerResult.reset_graph` + `reset_area` | area = the playground the book read, **regardless of mission legs** |
| Tunnel transition | `_advance(via_transition=True)` | area = the next leg's graph (today's implicit behaviour, now explicit) |
| Mission start / START | `__init__`, `load_mission`, `start()` (the last only if area was never ground-truth-established) | area = the active leg's graph (best guess) |

**Two additive contract fields carry the reset ground truth** (both defaulted,
old consumers unaffected):

- `HandlerResult.reset_area: str | None` — the human-readable playground name
  the return-to-playground handler read (e.g. `"Toontown Central"`), reported
  even when `reset_graph` is None (an ungraphed playground still has a name).
- `BotStatus.area_name / area_graph / area_source / area_age` — mirror
  `CurrentArea` for the dashboard.

Per-tick telemetry also gains an additive `current_area` object
(`{graph, name, source}`) via `RunRecorder.record_tick(current_area=…)`.

**Planning consults it (ACQUIRING reconciliation).** When ACQUIRING/TRANSITION
locks coordinates, `_reconcile_leg_with_area` runs before DRIVING (gated on a
snapshot, so the pure state-machine tests are unaffected): if the active leg's
graph ≠ the area's graph, it moves the leg pointer onto the mission's leg for
the toon's actual graph (in-frame, keeping the fresh samples), or — if the
mission has no such leg — parks in IDLE with a clean stop instead of planning in
the wrong frame and failing off-graph. This is the **general mechanism**
`_localize_to_playground`'s FM-10 leg-search became; both now share
`_switch_active_leg_to`. `_localize_to_playground` still runs at RESET→DONE (its
FM-10 assertions unchanged) and additionally drops the stale frame
(`reset_frame=True`) because a playground teleport is a real zone change.

**The dashboard follows `CurrentArea`, not the leg** (`navigate_mission.main`'s
`sync_dashboard_graph`, decided by the pure `dashboard_graph_key`): the
displayed graph tracks where the toon IS — lazy-loading the graph if the
reset/task moved into one not yet loaded — so it shows the playground while the
mission's legs are street legs. An ungraphed/unknown area keeps the last graph
and the status panel's `AREA:` line flags it `(ungraphed)`.
