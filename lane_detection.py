import cv2 #type: ignore
import numpy as np #type: ignore
import os

prev_left_lane = None
prev_right_lane = None

ALPHA = 0.2
INPUT_VIDEO = "ADAS-Lane Detection.mp4"
OUTPUT_VIDEO = "outputs/lane_output.mp4"

def region_of_interest(edges):
    height, width = edges.shape

    polygon = np.array([[
        (int(width * 0.05), height),
        (int(width * 0.35), int(height * 0.58)),
        (int(width * 0.65), int(height * 0.58)),
        (int(width * 0.95), height)
    ]], dtype=np.int32)

    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, polygon, 255)

    return cv2.bitwise_and(edges, mask)

def smooth_line(current_line, previous_line, alpha=0.2):
    if current_line is None:
        return previous_line

    if previous_line is None:
        return current_line

    current_line = np.array(current_line, dtype=np.float32)
    previous_line = np.array(previous_line, dtype=np.float32)

    smoothed = alpha * current_line + (1 - alpha) * previous_line

    return smoothed.astype(int).tolist()

def detect_lane_lines(frame):
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)

    white_mask = cv2.inRange(
        hls,
        np.array([0, 160, 0]),
        np.array([255, 255, 255])
    )

    yellow_mask = cv2.inRange(
        hls,
        np.array([15, 40, 80]),
        np.array([40, 255, 255])
    )

    lane_mask = cv2.bitwise_or(white_mask, yellow_mask)

    masked = cv2.bitwise_and(frame, frame, mask=lane_mask)
    gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)

    cropped_edges = region_of_interest(edges)

    lines = cv2.HoughLinesP(
        cropped_edges,
        rho=2,
        theta=np.pi / 180,
        threshold=35,
        minLineLength=30,
        maxLineGap=150
    )

    return lines

def average_lane_lines(frame, lines):
    height, width, _ = frame.shape

    left_lines = []
    right_lines = []

    if lines is None:
        return None, None

    for line in lines:
        x1, y1, x2, y2 = line[0]

        if x2 == x1:
            continue

        slope = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1

        if abs(slope) < 0.4:
            continue

        mid_x = (x1 + x2) / 2

        if width * 0.43 < mid_x < width * 0.57:
            continue

        if slope < 0 and mid_x < width * 0.50:
            left_lines.append((slope, intercept))

        elif slope > 0 and mid_x > width * 0.50:
            right_lines.append((slope, intercept))

    def make_line(line_group):
        if len(line_group) == 0:
            return None

        slope, intercept = np.mean(line_group, axis=0)

        y1 = height
        y2 = int(height * 0.58)

        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)

        return [x1, y1, x2, y2]
    
    global prev_left_lane, prev_right_lane

    left_lane = make_line(left_lines)
    right_lane = make_line(right_lines)

    left_lane = smooth_line(left_lane, prev_left_lane, ALPHA)
    right_lane = smooth_line(right_lane, prev_right_lane, ALPHA)

    prev_left_lane = left_lane
    prev_right_lane = right_lane

    return left_lane, right_lane

def draw_adas_overlay(frame, left_lane, right_lane):
    overlay = frame.copy()
    height, width, _ = frame.shape

    if left_lane is not None and right_lane is not None:
        lx1, ly1, lx2, ly2 = left_lane
        rx1, ry1, rx2, ry2 = right_lane

        lane_polygon = np.array([[
            (lx1, ly1),
            (lx2, ly2),
            (rx2, ry2),
            (rx1, ry1)
        ]], dtype=np.int32)

        cv2.fillPoly(overlay, lane_polygon, (0, 255, 0))
        frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

        cv2.line(frame, (lx1, ly1), (lx2, ly2), (0, 255, 0), 6)
        cv2.line(frame, (rx1, ry1), (rx2, ry2), (0, 255, 0), 6)

        lane_center = (lx1 + rx1) // 2
        vehicle_center = width // 2
        offset_pixels = vehicle_center - lane_center



    else:
        cv2.putText(frame, "Lane Not Detected", (30, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    return frame

def process_video():
    os.makedirs("outputs", exist_ok=True)

    cap = cv2.VideoCapture(INPUT_VIDEO)

    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        lines = detect_lane_lines(frame)
        left_lane, right_lane = average_lane_lines(frame, lines)
        result = draw_adas_overlay(frame, left_lane, right_lane)

        out.write(result)

        cv2.imshow("ADAS Lane Detection", result)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"Output saved at: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    process_video()