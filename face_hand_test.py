
import cv2
import mediapipe as mp
import time
import os

MODEL_DIR = "models"

FACE_MODEL = os.path.join(
    MODEL_DIR, "face_landmarker.task"
)

HAND_MODEL = os.path.join(
    MODEL_DIR, "hand_landmarker.task"
)

if not os.path.exists(FACE_MODEL):
    raise FileNotFoundError(FACE_MODEL)

if not os.path.exists(HAND_MODEL):
    raise FileNotFoundError(HAND_MODEL)

# MediaPipe Tasks API
BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

face_options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=FACE_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1
)

hand_options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=HAND_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)

face_detector = mp.tasks.vision.FaceLandmarker.create_from_options(
    face_options
)

hand_detector = mp.tasks.vision.HandLandmarker.create_from_options(
    hand_options
)

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

frame_timestamp = 0
previous_time = time.time()

print("AI face and hand detection started.")
print("Press Q to exit.")

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Unable to read webcam.")
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        frame_timestamp += 33

        face_results = face_detector.detect_for_video(
            mp_image, frame_timestamp
        )

        hand_results = hand_detector.detect_for_video(
            mp_image, frame_timestamp
        )

        # Face landmarks
        if face_results.face_landmarks:
            for landmarks in face_results.face_landmarks:
                for point in landmarks:
                    x = int(point.x * frame.shape[1])
                    y = int(point.y * frame.shape[0])

                    cv2.circle(
                        frame, (x, y), 1, (0, 255, 0), -1
                    )

            cv2.putText(
                frame, "FACE DETECTED",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

        # Hand landmarks
        if hand_results.hand_landmarks:
            for landmarks in hand_results.hand_landmarks:
                for point in landmarks:
                    x = int(point.x * frame.shape[1])
                    y = int(point.y * frame.shape[0])

                    cv2.circle(
                        frame, (x, y), 4, (255, 0, 0), -1
                    )

            cv2.putText(
                frame, "HAND DETECTED",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 0, 0), 2
            )

        # FPS
        current_time = time.time()
        elapsed = current_time - previous_time
        fps = 1 / elapsed if elapsed > 0 else 0
        previous_time = current_time

        cv2.putText(
            frame, f"FPS: {fps:.1f}",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 255), 2
        )

        cv2.imshow("Thumb Monitor - AI Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    face_detector.close()
    hand_detector.close()
    cv2.destroyAllWindows()
    print("Detection stopped.")
