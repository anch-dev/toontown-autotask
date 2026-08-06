# TTC playground traversal

> **Scope, as of 2026-08-06.** This is `ttbot/mission/navigate_ttc.py`, a
> standalone single-graph navigator kept for probing the TTC playground graph
> by hand. **It is not the driving path.** The bot drives
> `navigate_mission.py`, which plans a flow field over the game's own collision
> geometry — see **docs/NAVIGATION.md**. Nothing below describes how the bot
> navigates today; it describes a tool. The pre-vision minimap loop it used to
> be contrasted with now lives in `legacy/main.py` and nothing imports it.

The navigator:

1. presses F1 before every capture to refresh the coordinate panel;
2. waits for five stable coordinate samples;
3. projects the current position onto the nearest TTC graph edge;
4. plans a weighted shortest path on a temporary graph copy;
5. follows the route with an 18-unit look-ahead controller, stopping forward
   movement temporarily for turns sharper than 55 degrees;
6. releases every movement key on arrival, `x/y` coordinate loss, Escape, or
   an exception.

After the first valid heading is acquired, a missing `h` row does not stop
navigation. The last observed heading is reused for as long as `x/y` remain
valid, and the dashboard status changes to `HEADING CACHED`. Raw OCR still
shows `h` as missing so the fallback remains visible during testing.

The live graph window shows:

- the complete TTC graph in gray;
- the planned route in green;
- the active route segment in yellow;
- the destination as a red ring;
- the current position and heading in blue; and
- the current look-ahead point in orange.

The right-hand debug panel shows:

- the live coordinate crop with digit boxes, row baselines, and decimal anchors;
- the exact binary mask passed to the slot detector;
- raw OCR and five-frame-smoothed coordinates;
- parsed row strings and mean digit confidence;
- commanded Up/Left/Right key states; and
- processing time for the current loop.

## Safe dry run

Run:

```powershell
.\venv\Scripts\python.exe navigate_ttc.py --target loopylane --dry-run
```

Focus the game during the three-second countdown. Dry-run mode prints the
planned route and steering decisions but does not press movement keys. It
still presses F1 because coordinate refresh is required.

## Live traversal

```powershell
.\venv\Scripts\python.exe navigate_ttc.py --target loopylane
```

Available named targets in the TTC graph are:

- `hq`
- `gagshop`
- `punchline`
- `silly`
- `loopylane`

An integer graph node can also be selected:

```powershell
.\venv\Scripts\python.exe navigate_ttc.py --node 13
```

Press **Escape** at any point for the global emergency stop. The game must
remain focused for `pyautogui` movement input to reach it.

Automatic F1 refresh runs at the navigation loop rate (30 FPS by default) and
waits 10 ms for the refreshed panel to render before capture. The delay can be
adjusted with `--f1-settle`, or refresh can be disabled with
`--no-f1-refresh`.

Active movement keys are reasserted after every F1 refresh because the game can
clear its internal held-key state even though Windows has not received a key-up
event.

The graph window can be disabled with `--no-visualization`. It is created
before the countdown; refocus Toontown during the countdown so movement input
goes to the game.

## Offline tests

```powershell
.\venv\Scripts\python.exe -m unittest -v tests.test_navigation
```

(A path is not a module: `tests/test_navigation.py` fails to import. The whole
suite is `python -m unittest discover -s tests -t . -p "test_*.py"` from the
repo root.)
