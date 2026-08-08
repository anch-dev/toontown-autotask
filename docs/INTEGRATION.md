# INTEGRATION.md — the wave-2 integration contract

This is the contract the nine wave-2 agents build against. Agent 1 (this
document's author) created the seams: the MissionRunner FSM states, the
detector/handler protocols, the TaskProvider, controls gating and BotStatus.
**No feature behavior was implemented — only stubs and contracts.** Read this
before writing code, then stay inside your ownership lane (see the map at the
bottom).

New/changed files created by agent 1:

- `ttbot/mission/mission_contracts.py` — all cross-boundary dataclasses/protocols (NEW).
- `ttbot/tasks/task_provider.py` — TaskProvider protocol + trivial impls (NEW).
- `ttbot/mission/navigate_mission.py` — FSM extensions + the live-loop seam (OWNED by agent 1).
- `ttbot/mission/street_runtime.py` — one additive method `KeyController.set_enabled` (minimal).
- `tests/test_mission_integration.py` — contract tests (NEW).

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
        └─timeout─► FAILED            STALLED         → RECOVER_STUCK (→ RESET)
                                     COORDS_LOST     → RESET
                                     LOW_LAFF        → RECOVER_LAFF (→ RESET)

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
| `RECOVER_LOCALIZATION` | `"RECOVER LOCALIZATION"` | Position refused by the planner as off-graph. Handler-delegated. **NEW 2026-07-27** |
| `RECOVER_LAFF` | `"RECOVER LAFF"` | Laff below the floor: stand still and heal. Handler-delegated. **NEW 2026-07-29** |
| `RECOVER_STUCK` | `"RECOVER STUCK"` | Stalled with the coordinates still reading: jump/turn out of the geometry. Handler-delegated. **NEW 2026-08-02** |
| `RESET` | `"RESET"` | Return-to-playground reset. Handler-delegated. **NEW** |
| `RETURNING` | `"RETURNING"` | **Planned** book teleport for a `teleport_to` leg. Borrows the RESET handler. **NEW** |
| `DONE` | `"DONE"` | Mission complete (terminal). |
| `FAILED` | `"FAILED"` | Terminal failure; `directive.failure` explains. |

`MissionRunner.HANDLER_STATES == (BATTLE, RECOVER_DOOR, RECOVER_LOCALIZATION,
RECOVER_LAFF, RECOVER_STUCK, RESET, RETURNING)`. **`update()` dispatches handler states off this tuple**, not
off a hand-written list — adding a state to it is what makes the state tick at
all. (Listing them by hand is how RECOVER_LOCALIZATION was first added and
silently never ticked; caught by a test, but only because one existed.)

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
- Into `RESET`: `AnomalyEvent(COORDS_LOST)`, **or** an `ESCALATE` from any other
  handler state (BATTLE/RECOVER_DOOR/RETURNING/RECOVER_LAFF/RECOVER_STUCK) —
  which is how STALLED and LOW_LAFF still get here, one handler later —
  **or** `MissionRunner.request_reset(reason, snapshot)` (2026-08-02): the
  TaskExecutor's escape hatch for the indoor recovery pipeline. Callable from
  any state *outside* a running handler — including the terminals `DONE` and
  `FAILED`, which is where the executor stands when it decides (a FAILED
  mission; the DONE an indoor approach parked on with no NPC UI ever seen).
  It clears `failure` (an unhandled failure tick exits the live loop),
  re-enables controls, enters `RESET` and fires the handler's `enter` hook
  with the caller's snapshot. A request made while any handler state is
  running is ignored rather than allowed to stomp it.
- Into `RECOVER_STUCK`: `AnomalyEvent(STALLED)`. The stub escalates on its first
  step, so an unregistered `RECOVER_STUCK` is the old `STALLED → RESET`.
- Into `RETURNING`: the active leg carries `teleport_to` AND a RESET handler is
  registered (`_teleport_ready`). Checked before the ACQUIRING/DRIVING bodies,
  so the shortcut waits for neither a coordinate lock nor a route.
- Out of a handler state: `HandlerResult.done()` → resume leg via `ACQUIRING`
  (a RESET that reports `done()` parks in `IDLE` with controls off instead;
  if it carries `reset_graph`, the active leg is first switched onto that
  playground graph with graph/reset/replan edges raised — FM-10);
  `HandlerResult.escalate()` → `RESET` (or `FAILED` if already in `RESET`);
  `HandlerResult.defer()` → **back to the state the anomaly fired from**, with
  that state's clocks restored rather than restamped, and no `handler_outcome`
  / `reset` event (see the `DEFER` note under `HandlerResult` below).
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

## 2. Contracts (in `ttbot/mission/mission_contracts.py`)

### `TickSnapshot` (dataclass, additive-extensible)
Per-tick perception bundle handed to detectors and handlers.
```
now: float; state: str; leg_index: int; leg_description: str
frame: np.ndarray | None      # RAW BGR capture (cog-detector input)
position: Point | None        # None while coordinates are lost
heading: float | None
coordinates_ready: bool; black_screen: bool; battle: bool
plan_failure: PlanFailure | None   # the planner's last refusal, or None
dead_reckoned: bool                # the pose is ESTIMATED, not read
```
Append new fields with defaults; never reorder/remove.

**`dead_reckoned` (2026-07-28).** `coordinates_ready` is True on those ticks on
purpose — `ttbot/perception/dead_reckoning.py` bridges a blind coordinate panel so the run keeps
driving — but the pose is the held keys played back, not the screen. A detector
that concludes anything from the pose *moving* must consult this flag: a toon
wedged on street geometry reckons forward at a full 20 units/s, which is why
`StallDetector` drops reckoned samples exactly as it drops a missing lock.
Steering consumers are meant to be fooled; watchdogs are not.

### `PlanFailure` (frozen dataclass, 2026-07-27)
The route planner's refusal, reified so it crosses the detector seam like any
other observation instead of being an exception that ends the run at the plan
site.
```
message: str; graph: str; leg_index: int
position: Point | None            # the pose the attempt used
distance / maximum: float | None  # set only by the off-graph guard
.off_graph -> bool                # distance and maximum are both present
.describe() -> str
```
The live loop sets it in `plan_leg` and clears it on the next runner tick, so
it is never more than one tick old. `navigation.OffGraphError` (a `ValueError`
subclass, so every existing `except ValueError` still catches it) is what
carries `distance`/`maximum` out of `GraphPlanner.plan`.

**`off_graph` is a GRAPH-planner concept** (2026-08-06). A field-planned leg has
no 45-unit limit to exceed — the field is defined on every walkable cell — so a
pose it cannot reach is snapped (`nearest_walkable`, 30 units) and only a failed
snap refuses, with `distance`/`maximum` unset. A `PlanFailure` from a field leg
therefore reads as "no route at all", never "too far from the graph", and
`RECOVER_LOCALIZATION`'s wiggle-then-escalate is correspondingly rarer. Do not
read an absent `off_graph` as "the pose was fine".

**If no detector claims a reported failure the runner fails the mission** with
the same message the escaping ValueError used to produce. That is the
pre-seam behaviour, and it is what `--no-localization-recovery` selects.

### `AnomalyKind` (Enum)
`BATTLE_ENTERED, WRONG_INTERIOR, STALLED, COORDS_LOST, LOW_LAFF, PLAN_FAILED`.

### `AnomalyEvent` (frozen dataclass)
```
kind: AnomalyKind
detail: str = ""              # human-readable, shown in status/telemetry
data: dict[str, Any] = {}     # free-form bag (e.g. {"laff": 8, "cogs": 2})
.target_state -> str          # via ANOMALY_TARGET_STATE
```
`ANOMALY_TARGET_STATE`: BATTLE_ENTERED→BATTLE, WRONG_INTERIOR→RECOVER_DOOR,
PLAN_FAILED→RECOVER_LOCALIZATION, LOW_LAFF→RECOVER_LAFF,
STALLED→RECOVER_STUCK, COORDS_LOST→RESET. (LOW_LAFF pointed at RESET until
FM-34: a book teleport heals nobody, so it just walked the toon home and
started the same run again with the same 5 laff. STALLED pointed at RESET until
2026-08-02, for the mirror-image reason: a book teleport is a *fine* answer to a
wedged toon and an absurdly expensive one — a minute of the run to fix something
a jump and a turn usually fix in three seconds. Both still END at RESET; they
just try the cheap thing first, and both stubs escalate immediately, so an
un-registered handler reproduces the old mapping exactly.)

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
status: "BUSY" | "DONE" | "ESCALATE" | "DEFER"   (class consts of those names)
release_keys: bool = True    # BUSY: release all movement keys this tick
hold_forward: bool = False   # BUSY: hold the forward key
command: ControlCommand | None = None   # BUSY: full steering override
detail: str = ""             # appended to the status string
reset_graph: str | None = None   # DONE: graphs.json key the toon landed in
reset_area: str | None = None    # DONE: its human-readable name
wiggle_forward: bool = False # BUSY: pulse forward (motor primitive below)
wiggle_turn: int = 0         # BUSY: +1 left / -1 right sweep
jump: bool = False           # BUSY: hold the JUMP key (Ctrl) this tick
```
Constructors: `HandlerResult.busy(release_keys=, hold_forward=, command=,
detail=, wiggle_forward=, wiggle_turn=, jump=)`, `HandlerResult.done(detail="",
*, reset_graph=None, reset_area=None)`, `HandlerResult.escalate(detail="")`,
`HandlerResult.defer(detail="")`.

`DEFER` (additive, 2026-08-05) is *"I cannot start and I have changed nothing —
give the tick back"*. It exists because **a recovery whose only tool is blocked
by its own trigger is not a recovery, it is a way of dropping out of the loop**.
The book reset forced it: the game hides the Shticker book icon exactly while a
battle is forming, a transition is running or the reward screen is up, so the
reset held at its OPEN stage — and it held in a state where `_poll_detectors`
never runs (detectors are polled only in `DRIVING`) and `BATTLE_ENTRY_STATES`
excludes `RESET`. A fight that started during that hold was therefore never
fought: the toon stood with its keys released until it went sad (FM-58). What
makes handing back safe is that the states hiding the icon are very nearly the
states where the game ignores movement input; the exception is the icon
template's own miss-safe false negatives, where the toon really can move and
really should keep driving.

Three rules, all load-bearing:
- **Only before the handler has touched anything.** `BookResetMachine.untouched`
  is the precondition: still at OPEN, book never opened, not even a corner click
  awaiting confirmation. Once the reset owns screen state — most sharply an open
  book over the F1 panel — it must HOLD, or the run drives blind.
- **Restore, don't re-enter.** The runner puts back `state_entered` /
  `_last_progress` / `_best_distance` as they were. Going through `_enter` would
  restamp them, a wedged toon would re-earn the stall window every lap, and the
  deferral would eat the very watchdog it came from.
- **A defer is not an attempt.** It emits `handler_defer` only — no
  `handler_outcome`, no `reset` — so `max_resets` and the executor's reset
  accounting are untouched. It also does not raise `replan`/`reset` pendings.

With no recorded origin (`RETURNING`, or a handler entered by a direct caller)
a DEFER degrades to the pre-DEFER hold. Repeat fires of the same anomaly while
an episode is open are logged once and then every ~30 s, and pinned once.

`jump` (additive, 2026-08-02) is deliberately **not** part of `ControlCommand`:
that dataclass is the follower/avoidance seam and its shape is read by the
recorder, replay and visualizer, while a jump is not steering at all. It rides
beside the command as `Directive.jump` → `KeyController.set_jump`, is set on
every tick (including the False ones, which is what releases the key), and is
kept out of `KeyController.motion` so dead reckoning never integrates it into a
pose. `unstick_recovery` is the only user.

`reset_graph`/`reset_area` say **where a DONE left the toon**, and are honoured
in every handler state (widened 2026-07-27; RESET-only before):
- **RESET** → switch the active leg onto that graph before parking in IDLE, so
  a later resume localizes against the playground graph, not the stale street
  graph (FM-10). None = park without swapping (the safe fallback).
- **RETURNING** → the planned teleport landed; the read beats the leg's guess.
- **any other** → recorded as ground-truth `CurrentArea`; ACQUIRING's
  leg/area reconciliation follows it on the next tick. This is how a recovery
  says *"recovered, but somewhere else"* instead of choosing between DONE
  (resume in a coordinate frame the toon has left) and ESCALATE (a full book
  reset to reach a place it may already be standing in — the FM-17 cost).

On BUSY the runner applies `command` if set, else honors `wiggle_forward` /
`hold_forward` / `release_keys`; `suppress_coordinate_loss` is set
automatically whenever a handler is steering so the loop won't fight it. A
handler that sets `wiggle_forward` also suppresses that tick's key release —
the ON phase must not be stopped the moment it starts, so a handler produces
the OFF phase by simply not setting the flag.

### Motor primitives (`mission_contracts`, 2026-07-27)
```python
wiggle_pulse(elapsed, *, on, off) -> bool   # ON phase of a duty cycle
wiggle_sweep(now, *, period) -> int         # +1 left / -1 right (cosine)
```
The forward-pulse-plus-sweep written for FM-3's camera settle. Pure functions
of a clock, shared by `MissionRunner._wiggle_forward/_wiggle_turn` and by any
handler emitting the same motion, so the duty cycle has exactly one definition
and a handler needs no wall-clock state of its own.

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
  Playground, detouring through Go Home + the estate when the toon is already in
  a playground and that button is not drawn — FM-31), each stage with its own
  `time_fn` deadline; `run_book_reset()` is the equivalent blocking wrapper for
  the CLI/tests.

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

### What a handler reports BESIDE its HandlerResult

`HandlerResult` says what the runner should do next; it is not a data channel.
When a recovery *observes* something the rest of the bot needs, publish it as an
attribute on the handler and let interested parties read it through
`runner.handlers[STATE]`. `BattleHandler` does both flavours:

* `debug_state` / `last_battle_summary` — per-tick and per-fight, for the
  dashboard only.
* `last_battle_report` (a `battle_report.BattleReport`) + `battles_resolved` —
  the structured result, published once per resolved fight.
  `TaskExecutor._defeat_counts` reads it to decide whether a won battle counts
  toward its cog hunt (FM-20), and `main()`'s loop reads it to fold the
  post-fight gag stock back into the INIT survey the START preflight gates on.
  `battles_resolved` is the monotonic counter callers diff against, so
  "a battle just ended" needs no second detector.

Two rules keep this from becoming a back door. **The handler reports, the
caller judges**: `BattleHandler` knows nothing about tasks or gag policy — it
publishes what its plates and panel read, and `battle_report.hunt_verdict` /
`preflight` decide what that means. And **every consumer reads with `getattr`
and tolerates None**, because a handler may not be registered at all
(`--no-battle`, a stub, a test fake) and the fields are additive.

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
`EscalateHandler` (immediately ESCALATE — default for RECOVER_DOOR,
RECOVER_LOCALIZATION, RECOVER_LAFF and RECOVER_STUCK), `StopHandler`
(immediately DONE → IDLE — default for RESET), `NoOpHandler` (BUSY forever).
`DEFAULT_HANDLERS = {RECOVER_DOOR: EscalateHandler(), RECOVER_LOCALIZATION:
EscalateHandler(), RECOVER_LAFF: EscalateHandler(), RECOVER_STUCK:
EscalateHandler(), RESET: StopHandler()}`. RECOVER_LAFF's stub
reproduces the pre-FM-34 straight-to-RESET behaviour, which is the right
fallback: a caller that wired no laff handler has no dial reader either, so it
cannot know when to resume. RECOVER_STUCK's does the same for the pre-unstick
`STALLED → RESET`, one tick later than it used to. **BATTLE is intentionally absent** so it falls back to inline,
and so is **RETURNING** — a stub that reports DONE without driving the book
would advance a teleport leg with the toon still on the street, so no handler
means no shortcut and the leg is walked.

### `BotStatus` (dataclass) + `summarize_task(task) -> str | None`
Read-only dashboard snapshot from `MissionRunner.status()`:
```
state, controls_enabled, task_summary, target_description, battle_info,
laff (None for now), last_anomaly, leg_index, leg_count, leg_progress (None)
```

### `TaskProvider` (Protocol, in `ttbot/tasks/task_provider.py`)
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
   d. any state in `HANDLER_STATES` (BATTLE first, then the rest) → run the
      state handler. A `DEFER` also calls `on_defer(kind, detail)` LAST, after
      the hand-back has written its state: that is the live loop's only view of
      a recovery that cannot start, and it is what bounds the LAG bounce
      (FM-87, `--lag-hold`; the callback may park the runner);
   d2. a `teleport_to` leg with a RESET handler available → enter RETURNING
       (before ACQUIRING/DRIVING: the shortcut needs no lock and no route);
   e. **DRIVING → poll anomaly detectors first**, then an unclaimed
      `plan_failure` (fail the mission), then the normal
      black/arrival/progress chain;
   f. build the `Directive`.
6. `drive.plan_failure = None` — consumed by the tick above.
7. `controller.set_enabled(directive.controls_enabled and not dry_run)`.
8. `apply_directive_keys(...)`: coordinate-loss release (unless
   `suppress_coordinate_loss`) → `wiggle_forward` → `handler_command` →
   copy a fresh fix onto `DrivingState.position/heading`.
9. State steering: DRIVING → `drive_tick(...)` (plan if needed, then steer);
   ENTERING_TUNNEL → `tunnel_tick(...)`. A tunnel is entered steering-while-
   walking at the mouth; a STREET door is entered squarely (2026-08-02, door
   triggers reject grazing approaches — `door_entry_applies` gates it to
   outdoor street doors: playground doors (graph key in
   `PLAYGROUND_GRAPH_KEYS`) and interior doors (the graph carries the
   contract's `exit` label) keep the old hold): walk to a standoff ~6 units
   out on the door's
   street-side perpendicular (`navigation.door_standoff` — the same corridor
   projection the virtual door attachment routes along, or the authored
   approach edge; it REFUSES a centreline door rather than guessing a side,
   falling back to the old arcing entry), rotate in place until facing the
   door, then hold forward only until the blackout. Phase state is
   `DrivingState.door_entry`, reset by `invalidate_route()`.
10. Render dashboard, record telemetry, sleep to frame budget.

Detectors see the frame/pose for the tick that is *about to be steered*.
Handlers run before steering, so their `command` overrides everything else.

**A plan refusal is one tick behind**, and deliberately so: the plan attempt
happens at step 9, after the runner has already ticked, so its outcome reaches
detectors at step 5 of the *next* tick. The success path keeps its exact
timing; only the failure path pays the tick, which it can afford.

### Live-loop state (`navigate_mission`, 2026-07-27)
The tick body's mutable state lives in two objects rather than a dozen loose
locals in `main()`, which is what lets steps 8–9 be module-level functions with
their inputs written down (and unit-tested — `tests/test_drive_tick.py`):
- **`NavigationResources`** — `graphs` / `planners` / `targets`. Grows lazily;
  `targets` is REPLACED wholesale on a mission swap (a stale one drives new
  legs against old destinations).
- **`DrivingState`** — the route (`follower`/`route`/`command`/
  `unbiased_command`), the pose (`position`/`heading`/`smoothed_coordinate`),
  the per-tick debug readout, and `plan_failure`. Three invalidation rules,
  each a method: `invalidate_route()` (replan), `clear_perception()` (zone
  change — the coordinate frame moved, so a cached pose is meaningless, not
  merely stale), `begin_tick()` (per-tick door readout).

---

## 4. `Directive` additive fields (navigate_mission)
New, defaulted so old consumers are unaffected: `controls_enabled: bool =
True`, `handler_command: ControlCommand | None = None`, `wiggle_turn: int = 0`
(coord-loss cosine sweep direction: +1 LEFT / -1 RIGHT / 0 straight, non-zero
only while `wiggle_forward` is set — Part B2), `jump: bool = False` (hold Ctrl;
mirrors `HandlerResult.jump`, applied by `apply_directive_keys` via
`KeyController.set_jump` — **a controller passed to `apply_directive_keys` must
now implement `set_jump`**, which is the one non-additive part of that field).

---

## 5. File-ownership map

**`ttbot/mission/navigate_mission.py` belongs to agent 1 (integration).** Later agents may
**only append registrations between the marked `wave-2 registrations: BEGIN/
END` lines** of the INTEGRATION SEAM block in `main()` — assigning into the
`detectors` list, the `handlers` dict, or `task_provider`. Do not edit
`MissionRunner`, `update()`, the tick loop, or anything else in this file. If
you think you need a new field on `TickSnapshot`/`Directive`/`BotStatus`,
request it from agent 1 (it will be added additively).

| Agent | Owns (edit/create) |
|---|---|
| combat-recalibration | `ttbot/combat/combat_vision.py`, `ttbot/combat/combat_actions.py`, `ttbot/combat/combat_policy.py`, `tests/test_combat.py`, `COMBAT.md`, combat reference images |
| book-reset | new `ttbot/recovery/book_reset.py` + `tests/test_book_reset.py` |
| task-pipeline | new task-provider impls (e.g. `live_task_provider.py`, `scripted_task_provider.py`), new `ttbot/tasks/task_resolver.py`, new TTC suit-split data file, their tests |
| door-targeting | `ttbot/navigation/navigation.py` (door attach), `ttbot/navigation/door_avoidance.py` (target whitelist), their tests |
| cog-eval-homing | `ttbot/navigation/gap_planner.py`, `ttbot/navigation/cog_avoidance.py`, a new eval script, their tests |
| battle-recovery | new `ttbot/combat/battle_handler.py` + registration + `tests/test_battle_handler.py` |
| door-recovery | new `ttbot/recovery/door_recovery.py` (detector + handler) + registration + its test |
| localization-recovery | `ttbot/recovery/localization_recovery.py` (detector + handler) + registration + `tests/test_localization_recovery.py` |
| watchdogs | new watchdog module + overworld laff reader + tests |
| dashboard | `ttbot/dashboard/navigation_visualizer.py` (+ consume `BotStatus` / `runner.status()` / `start()`/`stop()`) |
| integration (agent 1) | `ttbot/mission/navigate_mission.py`, `ttbot/mission/mission_contracts.py`, `ttbot/tasks/task_provider.py`, `tests/test_mission_integration.py`, `KeyController.set_enabled` in `ttbot/mission/street_runtime.py`, this file |
| model-nav (2026-08-06) | `ttbot/navigation/world_region.py`, `ttbot/navigation/field_planner.py`, `ttbot/navigation/field_follower.py`, `tools/extract_world.py`, `tools/validate_world.py`, `tools/evaluate_field_nav.py`, `tools/ab_nav_report.py`, `data/world/*.json`, docs/NAVIGATION.md |

Shared read-only files (contracts): `ttbot/mission/mission_contracts.py`, `ttbot/tasks/task_provider.py`
— import from these, do not edit them (request changes from agent 1).

**Two navigators share one contract (2026-08-06).** `plan_leg` builds either a
`PathFollower` over a `graphs.json` route or a `FieldFollower` over the zone's
extracted collision geometry — `--nav model` is the default and the fallback is
**per leg**, so an interior or an unextracted zone still plans on the graph
within an otherwise model-driven run. Nothing in this document changes either
way: both emit the same `ControlCommand` with the same sign convention, and
`build_steering_context` asks the follower for its walkable set rather than
reaching into corridors itself. Where the two genuinely differ is the off-graph
refusal — `PlanFailure.distance/maximum` (§2) is set only by `GraphPlanner`,
so `RECOVER_LOCALIZATION` is reachable on a graph-planned leg and not on a
field-planned one, where an unreachable pose is snapped instead. See
docs/NAVIGATION.md.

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
# ...and the low-laff answer that is not a reset (FM-34)
from laff_recovery import LaffRecovery, heals_at
handlers[MissionRunner.RECOVER_LAFF] = LaffRecovery(
    laff_floor=args.laff_floor,
    heals_here=lambda: heals_at(runner.current_area.graph_key),
)

# unstick (the stall answer that is not a reset either)
from unstick_recovery import UnstickRecovery
handlers[MissionRunner.RECOVER_STUCK] = UnstickRecovery()

# localization-recovery
from localization_recovery import PlanFailedDetector, LocalizationRecovery
detectors.append(PlanFailedDetector())
handlers[MissionRunner.RECOVER_LOCALIZATION] = LocalizationRecovery()

# task-pipeline
from live_task_provider import LiveTaskReaderProvider
task_provider = LiveTaskReaderProvider(...)
```

---

## 7. Deliberately left undecided (for wave-2 / later coordination)

- **Who registers the RESET handler.** `ttbot/recovery/book_reset.py` supplies the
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

`CurrentArea` (a small runtime dataclass in `ttbot/mission/navigate_mission.py`, **not** a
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
