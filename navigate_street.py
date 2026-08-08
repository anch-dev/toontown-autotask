"""Entry point shim -- the driver itself is ttbot.mission.navigate_street.

Kept in the repo root so the live workflow stays ``python navigate_street.py [args]``.

Guarded by ``ttbot.live_lock`` -- see navigate_mission.py and
docs/LIVE_TESTING.md.
"""

if __name__ == "__main__":
    from ttbot.live_lock import guard

    guard("navigate_street.py")

    from ttbot.mission.navigate_street import main

    main()
