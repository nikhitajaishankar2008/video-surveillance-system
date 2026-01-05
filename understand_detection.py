import cv2
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Get detection results
    results = model(frame)
    
    # Extract information from results
    for result in results:
        boxes = result.boxes  # Bounding boxes
        
        for box in boxes:
            # Get box coordinates
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Get confidence score
            confidence = float(box.conf[0])
            
            # Get class name
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            
            # Only show detections with confidence > 0.5
            if confidence > 0.5:
                # Draw rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Add label
                label = f'{class_name} {confidence:.2f}'
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Print to console
                print(f"Detected: {class_name} with confidence {confidence:.2f}")
    
    cv2.imshow('Detection with Details', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()