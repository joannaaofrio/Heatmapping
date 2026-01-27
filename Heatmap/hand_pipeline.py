import socket, struct
import numpy as np
import cv2
import mediapipe as mp

HOST = "0.0.0.0"
PORT = 5001

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

def recv_exact(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf

def main():
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,              # more robust than 0
        min_detection_confidence=0.3,    # lower helps weak far signals
        min_tracking_confidence=0.3,
    )

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    print("Binding to:", HOST, PORT)
    s.bind((HOST, PORT))
    s.listen(1)
    print(f"[RECV] Listening on {HOST}:{PORT} ...")

    conn, addr = s.accept()
    print("[RECV] Connected from", addr)

    try:
        while True:
            # Header (14 bytes): x0,y0,w0,h0,scale (uint16) + jpg_len (uint32)
            hdr = recv_exact(conn, 14)
            if hdr is None:
                print("[RECV] Disconnected")
                break

            x0, y0, w0, h0, scale, jpg_len = struct.unpack("!HHHHHI", hdr)

            data = recv_exact(conn, jpg_len)
            if data is None:
                print("[RECV] Disconnected")
                break

            jpg = np.frombuffer(data, dtype=np.uint8)
            gray = cv2.imdecode(jpg, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue

            # MediaPipe expects RGB
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
            results = hands.process(rgb)

            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

            hand_yes = False
            if results.multi_hand_landmarks:
                hand_yes = True
                hand_lms = results.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(vis, hand_lms, mp_hands.HAND_CONNECTIONS)

                # Gesture heuristic (safe: only when hand exists)
                lms = hand_lms.landmark
                wrist = np.array([lms[0].x, lms[0].y])
                index_tip = np.array([lms[8].x, lms[8].y])
                d = float(np.linalg.norm(index_tip - wrist))
                gesture = "OPEN" if d > 0.25 else "CLOSE"

                cv2.putText(vis, "HAND: yes", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
                cv2.putText(vis, f"Gesture: {gesture}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            else:
                cv2.putText(vis, "HAND: no", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            # Show ROI window (this is the cropped area on the Pi)
            cv2.putText(vis, f"ROI @ ({x0},{y0}) {w0}x{h0} scale={scale}",
                        (10, vis.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)

            cv2.imshow("ROI stream + MediaPipe", vis)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        conn.close()
        s.close()
        hands.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()