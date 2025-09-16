import cv2
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Open single camera feed (replace with your CCTV feed or video file)
cap = cv2.VideoCapture("Screen Recording 2025-09-15 222216.mp4")

# Lane ROIs (x1, y1, x2, y2) - adjust for your camera view
lanes = {
    "North": (100, 0, 300, 300),
    "East": (300, 100, 600, 300),
    "South": (100, 300, 300, 600),
    "West": (0, 100, 200, 300),
}

vehicle_classes = ["car", "bus", "truck", "motorbike"]

BASE_GREEN = 10   # base time
MAX_EXTRA = 10    # max extra time

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, stream=True)

    # Count vehicles in each lane
    lane_counts = {lane: 0 for lane in lanes}
    cropped_lanes = {}

    # Crop out each lane’s region from the full frame
    for lane, (x1, y1, x2, y2) in lanes.items():
        cropped_lanes[lane] = frame[y1:y2, x1:x2]

    # Detect vehicles and assign to lane
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            if label in vehicle_classes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2)//2, (y1 + y2)//2  # center point of vehicle

                for lane, (lx1, ly1, lx2, ly2) in lanes.items():
                    if lx1 <= cx <= lx2 and ly1 <= cy <= ly2:
                        lane_counts[lane] += 1
                        break

    # Decide which lane gets green
    max_lane = max(lane_counts, key=lane_counts.get)
    max_count = lane_counts[max_lane]
    green_time = BASE_GREEN + min(MAX_EXTRA, max_count // 2)

    # Show each lane in separate window
    for lane, crop in cropped_lanes.items():
        display = crop.copy()

        # Show vehicle count + signal status
        color = (0, 255, 0) if lane == max_lane else (0, 0, 255)
        status = "GREEN" if lane == max_lane else "RED"

        cv2.putText(display, f"{lane} | {status}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(display, f"Vehicles: {lane_counts[lane]}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        if lane == max_lane:
            cv2.putText(display, f"Green Duration: {green_time}s", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        # Open separate window for each lane
        cv2.imshow(f"Lane - {lane}", display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()