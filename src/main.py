
import cv2
import os
import csv
from datetime import datetime
from ultralytics import YOLO


# ==========================================
# 1. LOAD MODEL
# ==========================================

MODEL_PATH = "runs/detect/runs/detect/train_7class/weights/best.pt"
model = YOLO(MODEL_PATH)


# ==========================================
# 2. SELECT VIDEO INPUT
# ==========================================

print("\n========== WILDLIFE DETECTION ==========")
print("1. MP4 Video")
print("2. Live Mobile Camera")

choice = input("Select input (1 or 2): ").strip()

if choice == "1":
    VIDEO_SOURCE = "videos/elephant1.mp4"
    LIVE_MODE = False

elif choice == "2":
    VIDEO_SOURCE =  "http://10.12.21.11:8080/video"
    LIVE_MODE = True

else:
    print("Invalid selection!")
    raise SystemExit


cap = cv2.VideoCapture(VIDEO_SOURCE)

if not cap.isOpened():
    print("ERROR: Could not open video source.")
    raise SystemExit


# ==========================================
# 3. VIDEO INFORMATION
# ==========================================

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if width <= 0 or height <= 0:
    print("ERROR: Could not read video dimensions.")
    cap.release()
    raise SystemExit

if fps <= 0 or fps > 120:
    fps = 20.0

print("\nVideo opened successfully!")
print(f"Resolution: {width} x {height}")
print(f"FPS: {fps}")


# ==========================================
# 4. CREATE FOLDERS
# ==========================================

os.makedirs("outputs/alerts", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("runs/detect", exist_ok=True)


# ==========================================
# 5. CSV EVENT LOG
# ==========================================

CSV_PATH = "outputs/alerts.csv"

if not os.path.exists(CSV_PATH):
    with open(CSV_PATH, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Time",
            "Animal",
            "Track_ID",
            "Confidence",
            "Event"
        ])


# ==========================================
# 6. OUTPUT VIDEO
# ==========================================

if LIVE_MODE:
    OUTPUT_VIDEO = None
    out = None
else:
    OUTPUT_VIDEO = "runs/detect/final_output.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        OUTPUT_VIDEO,
        fourcc,
        fps,
        (width, height)
    )


# ==========================================
# 7. RESTRICTED ZONE
# ==========================================

zone_x1 = int(width * 0.55)
zone_y1 = int(height * 0.25)

zone_x2 = int(width * 0.95)
zone_y2 = int(height * 0.85)


# ==========================================
# 8. PREVENT DUPLICATE ALERTS
# ==========================================

alerted_ids = set()


# ==========================================
# 9. PROCESS VIDEO
# ==========================================

print("\nStarting wildlife detection...")
print("Press Q to stop.\n")

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            if LIVE_MODE:
                print("Camera frame unavailable. Retrying...")
                continue
            else:
                break

        # --------------------------------------
        # YOLO + BYTETRACK
        # --------------------------------------

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.25,
            verbose=False
        )

        # ======================================
        # DRAW RESTRICTED ZONE
        # ======================================

        cv2.rectangle(
            frame,
            (zone_x1, zone_y1),
            (zone_x2, zone_y2),
            (0, 0, 255),
            3
        )

        cv2.putText(
            frame,
            "RESTRICTED ZONE",
            (zone_x1, max(25, zone_y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

        # ======================================
        # PROCESS DETECTIONS
        # ======================================

        if results[0].boxes is not None:

            boxes = results[0].boxes

            for box in boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])

                if box.id is not None:
                    track_id = int(box.id[0])
                else:
                    track_id = -1

                animal_name = model.names[cls_id]

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                inside_zone = (
                    zone_x1 <= center_x <= zone_x2
                    and
                    zone_y1 <= center_y <= zone_y2
                )

                # Normal bounding box

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                label = (
                    f"{animal_name} "
                    f"{confidence:.2f} "
                    f"ID:{track_id}"
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                # =================================
                # ALERT
                # =================================

                if inside_zone:

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 0, 255),
                        3
                    )

                    cv2.putText(
                        frame,
                        "ALERT! ANIMAL IN ZONE",
                        (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        3
                    )

                    if (
                        track_id != -1
                        and track_id not in alerted_ids
                    ):

                        alerted_ids.add(track_id)

                        current_time = datetime.now()

                        time_string = current_time.strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )

                        filename = (
                            f"alert_{track_id}_"
                            f"{current_time.strftime('%Y%m%d_%H%M%S')}.jpg"
                        )

                        screenshot_path = os.path.join(
                            "outputs/alerts",
                            filename
                        )

                        cv2.imwrite(
                            screenshot_path,
                            frame
                        )

                        with open(
                            CSV_PATH,
                            "a",
                            newline=""
                        ) as file:

                            writer = csv.writer(file)

                            writer.writerow([
                                time_string,
                                animal_name,
                                track_id,
                                round(confidence, 2),
                                "Zone Entry"
                            ])

                        print("\n🚨 ALERT GENERATED")
                        print(f"Animal     : {animal_name}")
                        print(f"Track ID   : {track_id}")
                        print(f"Confidence : {confidence:.2f}")
                        print(f"Time       : {time_string}")
                        print(f"Screenshot : {screenshot_path}")

        # ======================================
        # DISPLAY VIDEO
        # ======================================

        cv2.imshow(
            "Wildlife Detection - Final System",
            frame
        )

        # ======================================
        # SAVE MP4 OUTPUT
        # ======================================

        if out is not None:
            out.write(frame)

        # ======================================
        # PRESS Q TO STOP
        # ======================================

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    # ==========================================
    # 10. CLEANUP
    # ==========================================

    cap.release()

    if out is not None:
        out.release()

    cv2.destroyAllWindows()


# ==========================================
# 11. FINAL MESSAGE
# ==========================================

print("\n================================")
print("WILDLIFE DETECTION STOPPED")
print("================================")

if OUTPUT_VIDEO:
    print(f"Output video : {OUTPUT_VIDEO}")

print("Alert images : outputs/alerts/")
print(f"Event log    : {CSV_PATH}")
print("================================")
