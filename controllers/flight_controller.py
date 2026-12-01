import time
import threading
import queue
import numpy as np
from collections import deque
from enum import Enum, auto
from codrone_edu.drone import Drone, Note

class FlightState(Enum):
    LANDED = auto()
    TAKING_OFF = auto()
    HOVERING = auto()
    NAVIGATING = auto()
    LANDING = auto()
    FAULT = auto()
    EMERGENCY = auto()

# note sequences as (Note, duration_ms)
SOUNDS = {
    "ready": [(Note.C4, 100), (Note.G4, 150)],
    "takeoff": [(Note.C4, 120), (Note.E4, 120), (Note.G4, 200)],
    "land": [(Note.G4, 120), (Note.E4, 120), (Note.C4, 250)],
    "flip": [(Note.E4, 80), (Note.G4, 80), (Note.C5, 180)],
    "drive_mode": [(Note.A4, 80), (Note.C5, 120)],
    "shield": [(Note.C5, 250)],
    "emergency": [(Note.C3, 200), (Note.C3, 350)],
}

class PIDController:
    def __init__(self, kp, ki, kd, max_out=100, min_out=-100):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_out = max_out
        self.min_out = min_out
        self.integral = 0.0
        self.prev_error = 0.0
        self.last_time = time.time()

    def compute(self, error):
        # math magic for smooth flying
        now = time.time()
        dt = max(now - self.last_time, 1e-4)

        p = self.kp * error
        self.integral += error * dt
        i = self.ki * self.integral
        d = self.kd * (error - self.prev_error) / dt

        output = max(self.min_out, min(self.max_out, p + i + d))

        # stop integral windup
        if output in (self.max_out, self.min_out):
            self.integral -= error * dt

        self.prev_error = error
        self.last_time = now
        return int(output)

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.last_time = time.time()

class PredictiveSmoother:
    # guesses where your hand is going to fight lag
    def __init__(self, history_size=8, lookahead_frames=3):
        self.history_x = deque(maxlen=history_size)
        self.history_y = deque(maxlen=history_size)
        self.timestamps = deque(maxlen=history_size)
        self.lookahead = lookahead_frames

    def update(self, x, y):
        now = time.time()
        self.history_x.append(x)
        self.history_y.append(y)
        self.timestamps.append(now)

        if len(self.history_x) < 3:
            return x, y

        t = np.array(self.timestamps) - self.timestamps[0]
        m_x, b_x = np.polyfit(t, self.history_x, 1)
        m_y, b_y = np.polyfit(t, self.history_y, 1)

        avg_dt = (self.timestamps[-1] - self.timestamps[0]) / len(self.timestamps)
        future_t = t[-1] + (avg_dt * self.lookahead)

        return (m_x * future_t + b_x), (m_y * future_t + b_y)

    def reset(self):
        self.history_x.clear()
        self.history_y.clear()
        self.timestamps.clear()

class FlightController:
    def __init__(self, deadzone=0.08):
        self.drone = Drone()
        self.drone.pair()

        self.smoother = PredictiveSmoother()
        self.deadzone = deadzone
        self.state = FlightState.LANDED

        # pids for 1-hand camera tracking
        self.roll_pid = PIDController(150, 5, 15)
        self.throttle_pid = PIDController(150, 5, 15)

        # full keyboard steering states
        self.keyboard_pitch = 0
        self.keyboard_yaw = 0
        self.keyboard_roll = 0
        self.keyboard_throttle = 0
        self.battery = 100

        # shield tracker + bluetooth rate-limit cache
        self.is_braking = False
        self.cached_front_dist = 999
        self.last_sensor_check = 0

        # stop buzzer melodies from talking over each other
        self._buzzer_lock = threading.Lock()

        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._emergency = threading.Event()
        self._pending = deque()
        self._latest_move = None
        self._last_input = time.monotonic()
        self.input_timeout = 0.75
        self.fault = None
        self.running = True

        # boot up the background worker
        self.worker = threading.Thread(target=self._flight_loop, daemon=True)
        self.worker.start()

        # SDK communication stays on the worker; sounds are disabled in safety mode.
        self.watchdog = threading.Thread(target=self._watchdog_loop, daemon=True)
        self.watchdog.start()

    def play_sound(self, sound_name, force=False):
        # Nonessential SDK traffic disabled until thread safety is verified.
        return

    def _watchdog_loop(self):
        while self.running:
            with self._lock:
                if (self.state in (FlightState.TAKING_OFF, FlightState.HOVERING,
                                   FlightState.NAVIGATING)
                        and time.monotonic() - self._last_input > self.input_timeout):
                    self.land()
            time.sleep(0.05)

    def input_alive(self):
        with self._lock:
            self._last_input = time.monotonic()

    def _flight_loop(self):
        last_battery = 0.0
        emergency_attempted = False
        while self.running:
            self._wake.wait(0.05)
            self._wake.clear()
            with self._lock:
                if self._emergency.is_set():
                    if emergency_attempted:
                        continue
                    emergency_attempted = True
                    cmd = {"action": "emergency"}
                elif self._pending:
                    cmd = self._pending.popleft()
                else:
                    cmd, self._latest_move = self._latest_move, None
                state = self.state
            action = None
            try:
                if cmd is None:
                    if time.monotonic() - last_battery > 10:
                        self.battery = self.drone.get_battery()
                        last_battery = time.monotonic()
                    continue
                action = cmd["action"]
                if action == "emergency":
                    self.drone.emergency_stop()
                    continue
                if self._emergency.is_set():
                    continue
                if action == "takeoff" and state == FlightState.TAKING_OFF:
                    self.drone.takeoff()
                    with self._lock:
                        if self.state == FlightState.TAKING_OFF:
                            self.state = FlightState.HOVERING
                elif action == "land":
                    self.drone.land()
                    with self._lock:
                        if not self._emergency.is_set():
                            self.state = FlightState.LANDED
                elif action == "hover" and state == FlightState.HOVERING:
                    self.drone.hover()
                elif action == "move" and state == FlightState.NAVIGATING:
                    if time.monotonic() - cmd["created"] > self.input_timeout:
                        self.land()
                        continue
                    pitch = cmd["pitch"]
                    if pitch > 0:
                        # Unknown range is not evidence that the path is clear.
                        try:
                            dist = self.drone.get_front_range()
                            pitch = pitch if dist is not None and np.isfinite(dist) and dist >= 30 else 0
                        except Exception:
                            pitch = 0
                        self.is_braking = pitch == 0
                    else:
                        self.is_braking = False
                    with self._lock:
                        if self._emergency.is_set() or self.state != FlightState.NAVIGATING:
                            continue
                    self.drone.set_roll(cmd["roll"])
                    self.drone.set_pitch(pitch)
                    self.drone.set_yaw(cmd["yaw"])
                    self.drone.set_throttle(cmd["throttle"])
                    if not self._emergency.is_set():
                        self.drone.move()
            except Exception as exc:
                with self._lock:
                    self.fault = str(exc)
                    self._latest_move = None
                    self._pending.clear()
                    if not self._emergency.is_set():
                        self.state = FlightState.FAULT
                        # Best-effort landing after a hardware failure.
                        if action != "land":
                            self._pending.append({"action": "land"})
                            self._wake.set()

    def _send_command(self, cmd_dict):
        with self._lock:
            if self._emergency.is_set() or self.state not in (FlightState.HOVERING, FlightState.NAVIGATING):
                return
            if cmd_dict.get("action") != "move":
                return
            for axis in ("roll", "pitch", "yaw", "throttle"):
                value = cmd_dict.get(axis)
                if type(value) not in (int, float) or not np.isfinite(value) or not -100 <= value <= 100:
                    return
            self.state = FlightState.NAVIGATING
            self._latest_move = dict(cmd_dict, created=time.monotonic())
            self._last_input = time.monotonic()
            self._wake.set()

    @property
    def is_flying(self):
        return self.state in (FlightState.TAKING_OFF, FlightState.HOVERING, FlightState.NAVIGATING, FlightState.LANDING)

    def takeoff(self):
        with self._lock:
            if self.state != FlightState.LANDED or self._emergency.is_set():
                return
            self._last_input = time.monotonic()
            self.state = FlightState.TAKING_OFF
            self._pending.append({"action": "takeoff"})
            self._wake.set()

    def land(self):
        with self._lock:
            if self.state not in (FlightState.TAKING_OFF, FlightState.HOVERING, FlightState.NAVIGATING, FlightState.FAULT):
                return
            self.state = FlightState.LANDING
            self._latest_move = None
            self._pending.clear()
            self.keyboard_pitch = self.keyboard_yaw = self.keyboard_roll = self.keyboard_throttle = 0
            self._pending.append({"action": "land"})
            self._wake.set()

    def hover(self):
        with self._lock:
            if self.state != FlightState.NAVIGATING:
                return
            self.state = FlightState.HOVERING
            self._latest_move = None
            self._pending.append({"action": "hover"})
            self._wake.set()

    def emergency_stop(self):
        self._emergency.set()
        with self._lock:
            self.state = FlightState.EMERGENCY
            self._pending.clear()
            self._latest_move = None
            self.keyboard_pitch = self.keyboard_yaw = self.keyboard_roll = self.keyboard_throttle = 0
            self._wake.set()

    def flip(self, direction="l"):
        # Disabled pending a separate safety review of blocking maneuvers.
        return

    def update_keyboard_steering(self, pitch, yaw, roll=0, throttle=0):
        with self._lock:
            if self._emergency.is_set():
                return
            if any(type(v) not in (int, float) or not np.isfinite(v) or not -100 <= v <= 100 for v in (pitch, yaw, roll, throttle)):
                return
            self.keyboard_pitch, self.keyboard_yaw, self.keyboard_roll, self.keyboard_throttle = pitch, yaw, roll, throttle

    def navigate_by_coordinates(self, norm_x, norm_y):
        # 1-hand finger tracking
        if self.state not in [FlightState.HOVERING, FlightState.NAVIGATING]:
            return 0, 0, norm_x, norm_y

        pred_x, pred_y = self.smoother.update(norm_x, norm_y)

        err_x = pred_x - 0.5
        err_y = 0.5 - pred_y

        if abs(err_x) < self.deadzone: err_x = 0.0
        if abs(err_y) < self.deadzone: err_y = 0.0

        roll = self.roll_pid.compute(err_x)
        throttle = self.throttle_pid.compute(err_y)

        self._send_command({
            "action": "move",
            "roll": roll,
            "pitch": self.keyboard_pitch,
            "yaw": self.keyboard_yaw,
            "throttle": throttle
        })

        return roll, throttle, pred_x, pred_y

    def drive_vehicle(self, steering_angle, gas_input):
        # 2-hand virtual steering wheel
        if self.state not in [FlightState.HOVERING, FlightState.NAVIGATING]:
            return 0, 0

        # vertical wheel height -> gas / reverse
        pitch_power = int(gas_input * 250)
        if abs(pitch_power) < 15:
            pitch_power = 0
        pitch_power = max(-45, min(45, pitch_power))

        # wheel tilt -> turning
        yaw_power = int(steering_angle * 1.5)
        if abs(yaw_power) < 10:
            yaw_power = 0
        yaw_power = max(-60, min(60, yaw_power))

        self._send_command({
            "action": "move",
            "roll": 0,
            "pitch": pitch_power,
            "yaw": yaw_power,
            "throttle": 0
        })

        return yaw_power, pitch_power

    def safe_close(self):
        self.land()
        deadline = time.monotonic() + 5
        while self.state == FlightState.LANDING and time.monotonic() < deadline:
            time.sleep(0.05)
        self.running = False
        self._wake.set()
        self.worker.join(timeout=2.0)
        self.watchdog.join(timeout=1.0)
        if self.worker.is_alive():
            raise RuntimeError("Flight worker blocked; use hardware emergency control")
        self.drone.close()