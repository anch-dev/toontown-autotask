"""Entry point shim -- the driver itself is ttbot.mission.navigate_ttc.

Kept in the repo root so the live workflow stays ``python navigate_ttc.py [args]``.
"""

from ttbot.mission.navigate_ttc import main

if __name__ == "__main__":
    main()
