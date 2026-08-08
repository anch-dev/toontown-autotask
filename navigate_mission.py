"""Entry point shim -- the driver itself is ttbot.mission.navigate_mission.

Kept in the repo root so the live workflow stays ``python navigate_mission.py [args]``.

Guarded by ``ttbot.live_lock``: several agents share one Toontown client and
two runs drive the same toon (docs/LIVE_TESTING.md).  The guard runs BEFORE
the driver is imported, so a refusal is instant instead of costing a torch
load, which is also why ``main`` is imported inside the block rather than at
module scope.
"""

if __name__ == "__main__":
    from ttbot.live_lock import guard

    guard("navigate_mission.py")

    from ttbot.mission.navigate_mission import main

    main()
