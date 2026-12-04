import os
import cv2
import time
import asyncio
from contextlib import asynccontextmanager

# grab the real sleep before codrone breaks it
_original_asyncio_sleep = asyncio.sleep

import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from detectors.gesture_detector import GestureDetector, INDEX_TIP
from controllers.flight_controller import FlightController, FlightState

# put the real sleep back
asyncio.sleep = _original_asyncio_sleep

# block mac camera background effects
os.environ["MEDIAPIPE_DISABLE_GPU"] = "1"
os.environ["CMIO_DISABLE_PORTRAIT_EFFECTS"] = "1"

drone = FlightController(deadzone=0.08)
detector = GestureDetector()
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    drone.safe_close()
    cap.release()

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# what we send to react
telemetry_data = {
    "status": "LANDED",
    "roll": 0,
    "throttle": 0,
    "pitch": 0,
    "yaw": 0,
    "battery": 100,
    "shield_active": False
}

def process_video_frames():
    global telemetry_data
    last_gesture_time = 0.0

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1) # mirror it so it's not confusing
        h, w, _ = frame.shape
        now = time.time()

        telemetry_data["battery"] = drone.battery
        telemetry_data["status"] = drone.state.name
        telemetry_data["shield_active"] = drone.is_braking

        # mediapipe stuff
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = detector.process_frame(rgb_frame)
        rgb_frame.flags.writeable = True

        tracking = False
        gesture_label = "NONE"

        # filter out faces and random background objects
        hand_lms = detector.get_valid_hand(results)
        if hand_lms:
            detector.drawing_utils.draw_landmarks(
                frame, hand_lms, detector.connections,
                detector.drawing_styles.get_default_hand_landmarks_style(),
                detector.drawing_styles.get_default_hand_connections_style()
            )

            is_pointing = detector.is_index_pointing(hand_lms.landmark)
            is_pointing_down = detector.is_pointing_down(hand_lms.landmark)
            is_open = detector.is_whole_hand_open(hand_lms.landmark)
            is_peace = detector.is_peace_sign(hand_lms.landmark)

            if is_open:
                gesture_label = "OPEN PALM"
            elif is_peace:
                gesture_label = "PEACE (LAND)"
            elif is_pointing_down:
                gesture_label = "POINT DOWN (DESCEND)"
            elif is_pointing:
                gesture_label = "POINT (STEER)"

            # takeoff / land triggers
            if is_open and drone.state == FlightState.LANDED:
                if now - last_gesture_time > 2.0:
                    drone.takeoff()
                    last_gesture_time = now

            elif is_peace and drone.state in [FlightState.HOVERING, FlightState.NAVIGATING]:
                if now - last_gesture_time > 2.0:
                    drone.land()
                    last_gesture_time = now

            # point down to lower altitude
            elif is_pointing_down and drone.state in [FlightState.HOVERING, FlightState.NAVIGATING]:
                tracking = True
                throttle = drone.descend(speed=30)

                tip = hand_lms.landmark[INDEX_TIP]
                tip_px = (int(tip.x * w), int(tip.y * h))
                cv2.arrowedLine(frame, (tip_px[0], tip_px[1] - 40), tip_px, (0, 165, 255), 3)

                telemetry_data["roll"] = 0
                telemetry_data["throttle"] = throttle

            # single-finger tracking
            elif is_pointing and drone.state in [FlightState.HOVERING, FlightState.NAVIGATING]:
                tracking = True
                tip = hand_lms.landmark[INDEX_TIP]

                roll, throttle, pred_x, pred_y = drone.navigate_by_coordinates(tip.x, tip.y)

                # targeting visuals
                raw_px = (int(tip.x * w), int(tip.y * h))
                pred_px = (int(pred_x * w), int(pred_y * h))

                cv2.circle(frame, raw_px, 10, (255, 255, 0), cv2.FILLED)
                cv2.circle(frame, pred_px, 15, (0, 0, 255), 2)
                cv2.line(frame, raw_px, pred_px, (0, 255, 0), 2)

                telemetry_data["roll"] = roll
                telemetry_data["throttle"] = throttle

        cv2.putText(
            frame,
            f"Gesture: {gesture_label}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        is_keyboard_driving = (drone.keyboard_pitch != 0 or drone.keyboard_yaw != 0)

        # auto-hover when hand is gone and WASD isn't pressed
        if not tracking and not is_keyboard_driving and drone.state == FlightState.NAVIGATING:
            drone.hover()
            telemetry_data["roll"] = 0
            telemetry_data["throttle"] = 0
            telemetry_data["pitch"] = 0
            telemetry_data["yaw"] = 0

        # keyboard-only WASD driving
        elif not tracking and is_keyboard_driving and drone.state in [FlightState.HOVERING, FlightState.NAVIGATING]:
            if now >= drone.takeoff_grace_until:
                drone.state = FlightState.NAVIGATING
                drone._send_command({
                    "action": "move",
                    "roll": 0,
                    "pitch": drone.keyboard_pitch,
                    "yaw": drone.keyboard_yaw,
                    "throttle": 0
                })

        # zero out graphs when grounded
        if drone.state in [FlightState.LANDED, FlightState.EMERGENCY]:
            telemetry_data["roll"] = 0
            telemetry_data["throttle"] = 0
            telemetry_data["pitch"] = 0
            telemetry_data["yaw"] = 0

        # ship it to the web
        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(process_video_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.websocket("/ws/telemetry")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    async def listen_for_commands():
        try:
            while True:
                data = await websocket.receive_json()
                cmd = data.get("command")

                # react to keyboard stuff
                if cmd == "emergency_stop":
                    drone.emergency_stop()
                elif cmd == "flip":
                    drone.flip("l")
                elif cmd == "takeoff":
                    drone.takeoff()
                elif cmd == "land":
                    drone.land()
                elif cmd == "steer":
                    pitch = data.get("pitch", 0)
                    yaw = data.get("yaw", 0)
                    drone.update_keyboard_steering(pitch, yaw)
                    telemetry_data["pitch"] = pitch
                    telemetry_data["yaw"] = yaw
        except Exception:
            pass

    listen_task = asyncio.create_task(listen_for_commands())

    try:
        while True:
            await websocket.send_json(telemetry_data)
            await asyncio.sleep(0.1)
    except Exception as e:
        print(f"ws disconnected: {e}")
    finally:
        listen_task.cancel()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)