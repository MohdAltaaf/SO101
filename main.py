import cv2, math
import mediapipe as mp 
mp_hands = mp.solutions.hands
draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

with mp_hands.Hands(max_num_hands = 1,  min_detection_confidence = 0.7, min_tracking_confidence = 0.7) as hands: 

    while True:
        ok, frame = cap.read()
        if not ok: 
            break 

        frame = cv2.flip(frame, 1)
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.multi_hand_landmarks: 
            h= res.multi_hand_landmarks[0]
            draw.draw_landmarks(frame, h, mp_hands.HAND_CONNECTIONS)
            lm = h.landmark
            wrist, mid, thumb, index = lm[0], lm[9], lm[4], lm[8]
            x, y = wrist.x, wrist.y
    
            size = math.hypot(mid.x - wrist.x, mid.y - wrist.y)  #reach 
            tilt = math.atan2(mid.x - wrist.x, -(mid.y - wrist.y))
            pinch = math.hypot(thumb.x - index.x, thumb.y - index.y)/size
            print(f"x = {x: .2f} y = {y: .2f} size = {size: .2f} tilt = {tilt: .2f} pinch = {pinch: .2f}")

        cv2.imshow("hand", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
cap.release()


