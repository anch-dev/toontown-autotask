"""Entry point shim -- the driver itself is ttbot.mission.navigate_ttc.

Kept in the repo root so the live workflow stays ``python navigate_ttc.py [args]``.

Guarded by ``ttbot.live_lock`` -- see navigate_mission.py and
docs/LIVE_TESTING.md.
"""

if __name__ == "__main__":
    from ttbot.live_lock import guard

    guard("navigate_ttc.py")

    from ttbot.mission.navigate_ttc import main

    main()
