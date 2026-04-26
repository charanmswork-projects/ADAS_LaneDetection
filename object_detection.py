from ultralytics import YOLO #type: ignore
import cv2 #type: ignore
 
model = YOLO("yolov8n.pt")

ADAS_CLASSES = {
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
    "stop sign"
}

def detect_objects(frame):

    results = model(frame, verbose=False)

    detected_objects = []

    for result in results:
        boxes = result.boxes

        for box in boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]

            if class_name not in ADAS_CLASSES:
                continue

            if confidence < 0.40:
                continue

            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            detected_objects.append({
                "class_name": class_name,
                "confidence": round(confidence, 2),
                "bbox": [x1, y1, x2, y2]
            })

            label = f"{class_name} {confidence:.2f}"

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 255),
                2
            )

            cv2.rectangle(
                frame,
                (x1, y1 - 25),
                (x1 + 160, y1),
                (0, 255, 255),
                -1
            )

            cv2.putText(
                frame,
                label,
                (x1 + 5, y1 - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )

    return frame, detected_objects


def get_object_summary(detected_objects):

    total_objects = len(detected_objects)

    vehicles = [
        obj for obj in detected_objects
        if obj["class_name"] in ["car", "truck", "bus", "motorcycle"]
    ]

    pedestrians = [
        obj for obj in detected_objects
        if obj["class_name"] == "person"
    ]

    bicycles = [
        obj for obj in detected_objects
        if obj["class_name"] == "bicycle"
    ]

    traffic_lights = [
        obj for obj in detected_objects
        if obj["class_name"] == "traffic light"
    ]

    return {
        "total_objects": total_objects,
        "vehicle_count": len(vehicles),
        "pedestrian_count": len(pedestrians),
        "bicycle_count": len(bicycles),
        "traffic_light_count": len(traffic_lights),
        "objects_detected": ", ".join(
            sorted(set(obj["class_name"] for obj in detected_objects))
        ) if detected_objects else "None"
    }