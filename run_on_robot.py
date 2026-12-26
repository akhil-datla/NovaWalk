"""Run the policy on a real NovaQ. EXPERIMENTAL: written for the robot, but not yet tested on one.

    python run_on_robot.py                 dry run on your computer: prints the servo commands
    python tools/make_robot_app.py         packs robot_app/ for Arduino App Lab on the UNO Q

On the UNO Q this file runs on the Linux side. The servos and the IMU are wired to the
microcontroller, so every step goes through Arduino's Bridge to robot_app/sketch/sketch.ino.
The webcam is plugged into the USB hub, and OpenCV reads it here.
"""
import argparse
import threading
import time

import numpy as np

from novawalk.policy import Policy, Steer
from novawalk.robot import CAMERA_EVERY, CONTROL_DT, JOINTS, ROOT, STILL_STEPS, angle_to_ticks
from novawalk.vision import COLS, ROWS, Eyes, shrink

GRAVITY = 9.81
IMU_TO_BODY = np.eye(3)        # change this if your IMU is not mounted x forward, y left, z up
START_POSE = np.radians([45, 0] * 4)
MAX_TILT = 0.6                 # stop if the robot tips further than about 50 degrees


class TiltFilter:
    """Finds "down" from the gyro (fast, but drifts) and the accelerometer (noisy, but never drifts)."""

    def __init__(self):
        self.down = np.array([0.0, 0.0, -1.0])

    def update(self, accel, gyro):
        self.down = self.down - np.cross(gyro, self.down) * CONTROL_DT      # rotate with the body
        size = np.linalg.norm(accel)
        if 0.7 * GRAVITY < size < 1.3 * GRAVITY:                             # ignore bumps
            self.down = 0.98 * self.down - 0.02 * accel / size
        self.down = self.down / np.linalg.norm(self.down)
        return self.down


class DryRun:
    """Pretends to be a robot that stands perfectly still."""

    def step(self, ticks):
        print("  ".join(f"{j} {t:3d}" for j, t in zip(JOINTS, ticks)))
        return self.imu()

    def imu(self):
        return np.array([0.0, 0.0, GRAVITY]), np.zeros(3)

    def stop(self):
        pass


class Webcam:
    """Takes pictures in the background, so a slow camera never delays the legs."""

    def __init__(self, device=0):
        import cv2                                    # NovaQ's own software uses OpenCV too
        self.video = cv2.VideoCapture(device)
        self.video.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.video.isOpened():
            raise RuntimeError("No webcam found. Check the USB hub, or try another device number.")
        self.eyes, self.view, self.going = Eyes(), np.zeros((ROWS, COLS), np.float32), True
        threading.Thread(target=self.watch, daemon=True).start()

    def watch(self):
        while self.going:
            ok, photo = self.video.read()
            self.view = self.eyes(shrink(photo[:, :, ::-1])) if ok else np.zeros_like(self.view)      # OpenCV stores blue first. No picture = the policy walks blind
            time.sleep(0 if ok else 0.1)

    def stop(self):
        self.going = False


class NovaQ:
    def __init__(self):
        from arduino.app_utils import Bridge          # exists only on the UNO Q
        self.bridge = Bridge

    @staticmethod
    def parse(answer):
        if str(answer).startswith("error"):
            raise RuntimeError(f"The microcontroller says: {answer}. Check the IMU cable.")
        v = np.array([float(x) for x in answer.split(",")])
        return IMU_TO_BODY @ v[:3], IMU_TO_BODY @ v[3:]

    def step(self, ticks):
        return self.parse(self.bridge.call("step", ",".join(map(str, ticks))))

    def imu(self):
        return self.parse(self.bridge.call("read_imu"))

    def stop(self):
        self.bridge.call("stop")


def to_ticks(angles):
    return [angle_to_ticks(j, a) for j, a in zip(JOINTS, angles)]


def run(live=False, speed=0.15, seconds=5.0):
    robot = NovaQ() if live else DryRun()
    camera = Webcam() if live else None
    policy, tilt = Policy(ROOT / "policies" / "novawalk.npz"), TiltFilter()
    try:
        for _ in range(75 if live else 1):                                # stand up and settle
            robot.step(to_ticks(START_POSE))
            time.sleep(CONTROL_DT if live else 0)
        # Stand still for 5 seconds and measure the error of the gyro. Keep sending the pose, or the servos switch off.
        readings = []
        for _ in range(STILL_STEPS if live else 1):
            readings.append(robot.step(to_ticks(START_POSE))[1])
            time.sleep(CONTROL_DT if live else 0)
        gyro_offset = np.mean(readings, axis=0)
        accel, gyro = robot.imu()
        steer, heading, late, steps = Steer(), 0.0, 0, int(seconds / CONTROL_DT)
        tick = time.perf_counter()
        for k in range(steps):
            if k % CAMERA_EVERY == 0:                                          # 10 pictures per second, as in training
                view = camera.view.copy() if camera else np.zeros((ROWS, COLS))
            gyro = gyro - gyro_offset
            down = tilt.update(accel, gyro)
            if down[2] > -MAX_TILT:
                print("Tipped over. Stopping.")
                break
            heading += -float(down @ gyro) * CONTROL_DT                         # turning speed seen from above
            accel, gyro = robot.step(to_ticks(policy(down, gyro, steer(heading, speed), view)))
            tick += CONTROL_DT
            wait = tick - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            else:
                late, tick = late + 1, time.perf_counter()
        print(f"Done. {late} of {steps} steps were late.")
    finally:
        robot.stop()
        if camera:
            camera.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speed", type=float, default=0.15, help="forward speed in m/s")
    ap.add_argument("--seconds", type=float, default=5)
    args = ap.parse_args()
    run(speed=args.speed, seconds=args.seconds)
