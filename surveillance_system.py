import cv2
from ultralytics import YOLO
from collections import defaultdict
import time
import numpy as np

class SurveillanceSystem:
    def __init__(self, source=0, model_name='yolov8n.pt'):
        """
        Initialize surveillance system
        
        Args:
            source: Video source (0 for webcam, or video file path)
            model_name: YOLO model to use
        """
        self.model = YOLO(model_name)
        self.cap = cv2.VideoCapture(source)
        self.track_history = defaultdict(lambda: [])
        self.object_counts = defaultdict(int)
        self.total_counts = defaultdict(int)
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        
        # Define a counting line (middle of frame)
        ret, frame = self.cap.read()
        if ret:
            self.frame_height, self.frame_width = frame.shape[:2]
            self.counting_line_y = self.frame_height // 2
            self.counted_ids = set()
    
    def draw_counting_line(self, frame):
        """Draw the counting line on frame"""
        cv2.line(frame, (0, self.counting_line_y), 
                (self.frame_width, self.counting_line_y), 
                (0, 255, 255), 2)
        cv2.putText(frame, "COUNTING LINE", (10, self.counting_line_y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    def check_crossing(self, track_id, center_y, class_name):
        """Check if object crossed the counting line"""
        if track_id not in self.counted_ids:
            track = self.track_history[track_id]
            if len(track) >= 2:
                prev_y = track[-2][1]
                curr_y = center_y
                
                # Check if crossed from top to bottom
                if prev_y < self.counting_line_y <= curr_y:
                    self.counted_ids.add(track_id)
                    self.total_counts[class_name] += 1
                    print(f"Object {track_id} ({class_name}) crossed the line!")
    
    def draw_info_panel(self, frame):
        """Draw information panel with stats"""
        panel_height = 150
        panel = np.zeros((panel_height, self.frame_width, 3), dtype=np.uint8)
        
        # Draw FPS
        cv2.putText(panel, f'FPS: {self.fps:.1f}', (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Draw current counts
        y_offset = 60
        cv2.putText(panel, 'Current Objects:', (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 25
        
        for class_name, count in self.object_counts.items():
            if count > 0:
                cv2.putText(panel, f'  {class_name}: {count}', (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                y_offset += 20
        
        # Draw total crossings
        if self.total_counts:
            cv2.putText(panel, 'Total Crossings:', (self.frame_width // 2, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_offset = 85
            for class_name, count in self.total_counts.items():
                cv2.putText(panel, f'  {class_name}: {count}', 
                           (self.frame_width // 2, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                y_offset += 20
        
        # Combine panel with frame
        return np.vstack([panel, frame])
    
    def process_frame(self, frame):
        """Process a single frame"""
        # Run tracking
        results = self.model.track(frame, persist=True, verbose=False)
        
        # Reset current object counts
        self.object_counts.clear()
        
        # Draw counting line
        self.draw_counting_line(frame)
        
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            clss = results[0].boxes.cls.cpu().tolist()
            
            for box, track_id, cls in zip(boxes, track_ids, clss):
                x1, y1, x2, y2 = box
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                class_name = self.model.names[int(cls)]
                self.object_counts[class_name] += 1
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label
                label = f'ID:{track_id} {class_name}'
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Track center point
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                
                # Check if crossed counting line
                self.check_crossing(track_id, center_y, class_name)
                
                # Update track history
                track = self.track_history[track_id]
                track.append((center_x, center_y))
                if len(track) > 30:
                    track.pop(0)
                
                # Draw track trail
                for i in range(1, len(track)):
                    cv2.line(frame, track[i - 1], track[i], (0, 0, 255), 2)
                
                # Draw center point
                cv2.circle(frame, (center_x, center_y), 4, (255, 0, 0), -1)
        
        return frame
    
    def update_fps(self):
        """Calculate FPS"""
        self.frame_count += 1
        if self.frame_count % 30 == 0:
            elapsed = time.time() - self.start_time
            self.fps = self.frame_count / elapsed
    
    def run(self):
        """Main loop"""
        print("Surveillance System Started!")
        print("Press 'q' to quit")
        print("Press 's' to save screenshot")
        
        screenshot_count = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Process frame
            processed_frame = self.process_frame(frame)
            
            # Update FPS
            self.update_fps()
            
            # Draw info panel
            display_frame = self.draw_info_panel(processed_frame)
            
            # Display
            cv2.imshow('Surveillance System', display_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                screenshot_count += 1
                filename = f'screenshot_{screenshot_count}.jpg'
                cv2.imwrite(filename, display_frame)
                print(f"Screenshot saved: {filename}")
        
        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        print("\nSurveillance System Stopped")
        print(f"Total objects counted: {sum(self.total_counts.values())}")

# Run the system
if __name__ == "__main__":
    # Use webcam (0) or provide video file path
    system = SurveillanceSystem(source=0)
    system.run()