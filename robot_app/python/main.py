"""Settings for the real robot. Hold it in the air the first time you set LIVE = True."""
from run_on_robot import run

LIVE = False            # False: print the servo commands and move nothing
SPEED = 0.15            # m/s
SECONDS = 5

run(live=LIVE, speed=SPEED, seconds=SECONDS)
