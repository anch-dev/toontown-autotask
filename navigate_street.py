"""Entry point shim -- the driver itself is ttbot.mission.navigate_street.

Kept in the repo root so the live workflow stays ``python navigate_street.py [args]``.
"""

from ttbot.mission.navigate_street import main

if __name__ == "__main__":
    main()
