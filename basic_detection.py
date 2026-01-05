import cv2
from ultralytics import YOLO

# Load the pre-trained YOLOv8 model
# 'yolov8n.pt' is the nano version (fastest, smallest)
model = YOLO('yolov8n.pt')

# Open webcam (0 is usually the default camera)
cap = cv2.VideoCapture(0)

print("Press 'q' to quit")

while True:
    # Read a frame from the webcam
    ret, frame = cap.read()
    
    if not ret:
        break
    
    # Run detection on the frame
    results = model(frame)
    
    # Draw the results on the frame
    annotated_frame = results[0].plot()
    
    # Display the frame
    cv2.imshow('Object Detection', annotated_frame)
    
    # Break if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()