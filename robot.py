import cv2, math
import mediapipe as mp 


USE_ROBOT = False 
PORT = "COM6"
ROBOT_ID = "my_follower_arm"
MAX_STEP = 10 
MAX_OFFSET = 40 
ENABLED = {"shoulder_pan"}


MAP = {

    "shoulder_pan": ("x",  0.20, 0.85, -30, 30 ),
    "shoulder_lift": ("y",  0.40, 0.95, 30, -30 ),
    "elbow_flex": ("size",  0.09, 0.27, -30, 30 ), 
    "wrist_roll":  ("tilt", -0.6, 0.6, -30, 30)
}

PINCH_CLOSED, PINCH_OPENED =  0.15, 1.00
GRIP_CLOSED, GRIP_OPENED = 5, 50

ALPHA = {"shoulder_pan": 0.8,"shoulder_lift": 0.8, "elbow_flex": 0.85, "wrist_roll": 0.9, "gripper": 0.8 }

def clamp(v,lo,hi)
    return max (lo, min(hi, v))

def remap(v, in_lo, in_hi, out_lo, out_hi):
    v = clamp(v, min(in_lo, in_hi), max(in_lo, in_hi))
    t = (v-in_lo) / (in_hi - in_lo)
    return out_lo+ t * (out_hi - out_lo)
def get_features(lm, world)
    wrist, mid, thumb, index = 
