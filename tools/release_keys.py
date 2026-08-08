"""Post key-UPs to the game after a bot process was killed.

    python -m tools.release_keys

A run that is TERMINATED rather than interrupted never reaches
``navigate_mission``'s ``finally: controller.stop()``, and the keys it was
holding are keys the game still thinks are down -- ``KeyController`` re-sends a
held key every tick precisely because the game keeps its own held-key state.
A stuck movement key is a toon that walks off on its own while the next agent
is trying to read the screen, which is the single most confusing state to hand
over (docs/LIVE_TESTING.md, "Handing over").

Key-UP only, and deliberately: a skipped key-DOWN is a key the game is already
holding, while a skipped key-UP is a toon that runs away. Sending extra ups is
harmless.

Takes no lock. It presses nothing the toon can act on, and the case it exists
for is exactly the one where the lock's owner has just gone away.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

KEYS = ("up", "down", "left", "right", "ctrl")


def main(argv=None) -> int:
    import win32gui                                        # noqa: PLC0415

    from ttbot.input.backends import create_input           # noqa: PLC0415

    hwnd = win32gui.FindWindow(None, "Toontown Rewritten")
    if not hwnd:
        print("no Toontown window; nothing to release")
        return 1
    backend = create_input("posted", hwnd)
    released = []
    for key in KEYS:
        try:
            backend.key_up(key)
            released.append(key)
        except Exception as error:                # pragma: no cover - live only
            print(f"  {key}: {error}")
    print(f"released {', '.join(released) or 'nothing'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
