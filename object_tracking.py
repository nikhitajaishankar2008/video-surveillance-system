import cv2
from ultralytics import YOLO
from collections import defaultdict

# Load model
model = YOLO('yolov8n.pt')

# Open video source
cap = cv2.VideoCapture(0)

# Store tracking history
track_history = defaultdict(lambda: [])

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run tracking (YOLO can track automatically!)
    results = model.track(frame, persist=True)
    
    if results[0].boxes.id is not None:
        # Get boxes and track IDs
        boxes = results[0].boxes.xyxy.cpu()
        track_ids = results[0].boxes.id.int().cpu().tolist()
        clss = results[0].boxes.cls.cpu().tolist()
        
        # Draw tracks
        for box, track_id, cls in zip(boxes, track_ids, clss):
            x1, y1, x2, y2 = box
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Add tracking ID
            label = f'ID: {track_id} {model.names[int(cls)]}'
            cv2.putText(frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Store center point for track history
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            track = track_history[track_id]
            track.append((center_x, center_y))
            
            # Keep only last 30 points
            if len(track) > 30:
                track.pop(0)
            
            # Draw tracking line
            points = track
            for i in range(1, len(points)):
                cv2.line(frame, points[i - 1], points[i], (0, 0, 255), 2)
    
    cv2.imshow('Object Tracking', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()