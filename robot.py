import math
import cv2
import mediapipe as mp
from lerobot.robots.so_follower import SOFollower, SO101FollowerConfig

USE_ROBOT = True
PORT = "COM6"
ROBOT_ID = "my_follower_arm"
MAX_STEP = 10.0
MAX_OFFSET = 40
ENABLED = {"shoulder_pan", "shoulder_lift", "gripper"}

MAP = {
    "shoulder_pan":  ("x",    0.20, 0.85, -80,  80),
    "shoulder_lift": ("y",    0.40, 0.95,  -80, 80),
    "elbow_flex":    ("size", 0.09, 0.27, 120,  -30),
    "wrist_roll":    ("tilt", -0.6, 0.6,  -30,  30),
}

PINCH_CLOSED, PINCH_OPEN = 0.15, 1.00
GRIP_CLOSED, GRIP_OPEN = 5, 50

ALPHA = {"shoulder_pan": 0.8, "shoulder_lift": 0.8, "elbow_flex": 0.85,
         "wrist_roll": 0.9, "gripper": 0.8}


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def remap(v, in_lo, in_hi, out_lo, out_hi):
    v = clamp(v, min(in_lo, in_hi), max(in_lo, in_hi))
    t = (v - in_lo) / (in_hi - in_lo)
    return out_lo + t * (out_hi - out_lo)


def get_features(lm, world):
    wrist, mid, thumb, index = lm[0], lm[9], lm[4], lm[8]
    size = math.hypot(mid.x - wrist.x, mid.y - wrist.y)
    f = {
        "x": wrist.x,
        "y": wrist.y,
        "size": size,
        "tilt": math.atan2(mid.x - wrist.x, -(mid.y - wrist.y)),
        "pinch": math.hypot(thumb.x - index.x, thumb.y - index.y) / size,
    }
    vx = world[9].x - world[0].x
    vy = world[9].y - world[0].y
    vz = world[9].z - world[0].z
    norm = math.sqrt(vx * vx + vy * vy + vz * vz)
    f["pitch"] = math.asin(clamp(vz / norm, -1, 1))
    return f


robot = None
start = {}
if USE_ROBOT:
    robot = SOFollower(SO101FollowerConfig(port=PORT, id=ROBOT_ID,
                                           max_relative_target=MAX_STEP))
    robot.connect()


def read_start():
    obs = robot.get_observation()
    return {k: v for k, v in obs.items() if k.endswith(".pos")}


mp_hands = mp.solutions.hands
draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

smooth = {}
base = {}
engaged = False

try:
    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7,
                        min_tracking_confidence=0.7) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if res.multi_hand_landmarks and res.multi_hand_world_landmarks:
                h = res.multi_hand_landmarks[0]
                draw.draw_landmarks(frame, h, mp_hands.HAND_CONNECTIONS)
                feats = get_features(h.landmark, res.multi_hand_world_landmarks[0].landmark)

                raw = {}
                for joint, (feat, a, b, c, d) in MAP.items():
                    raw[joint] = remap(feats[feat], a, b, c, d)
                raw["gripper"] = remap(feats["pinch"], PINCH_CLOSED, PINCH_OPEN,
                                       GRIP_CLOSED, GRIP_OPEN)

                for j, v in raw.items():
                    smooth[j] = v if j not in smooth else ALPHA[j] * smooth[j] + (1 - ALPHA[j]) * v

                if engaged and robot is not None:
                    action = dict(start)
                    for j in ENABLED:
                        if j == "gripper":
                            action["gripper.pos"] = smooth[j]
                        else:
                            off = clamp(smooth[j] - base[j], -MAX_OFFSET, MAX_OFFSET)
                            action[j + ".pos"] = start[j + ".pos"] + off
                    robot.send_action(action)

                print(" ".join(f"{j}={v:6.1f}" for j, v in smooth.items()),
                      f"| pitch={feats['pitch']:.2f}")

            status = "ENGAGED" if engaged else "idle (press e)"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 255, 0) if engaged else (0, 0, 255), 2)
            cv2.imshow("hand", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('e') and smooth:
                engaged = not engaged
                if engaged:
                    base = dict(smooth)
                    if robot is not None:
                        start = read_start()
                        print("start pose:", start)
finally:
    cap.release()
    cv2.destroyAllWindows()
    if robot is not None:
        robot.disconnect()