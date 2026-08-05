"""Entry point shim -- the driver itself is ttbot.mission.navigate_mission.

Kept in the repo root so the live workflow stays ``python navigate_mission.py [args]``.
"""

from ttbot.mission.navigate_mission import main

if __name__ == "__main__":
    main()
