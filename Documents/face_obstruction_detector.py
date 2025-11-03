import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

class FacialCoverageDetector:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_face_detection = mp.solutions.face_detection
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.face_detector = self.mp_face_detection.FaceDetection(min_detection_confidence=0.5)
        
        # Temporal smoothing buffer
        self.visibility_buffer = deque(maxlen=8)
        
        # Define key facial landmark indices for coverage detection
        # FOCUS ON LOWER FACE - eyes are optional (for eyeglasses compatibility)
        self.critical_landmarks = {
            'nose_tip': 1,
            'nose_bridge': 6,
            'nose_left': 98,
            'nose_right': 327,
            'mouth_left': 61,
            'mouth_right': 291,
            'mouth_center': 13,
            'upper_lip': 0,
            'lower_lip': 17,
            'chin': 152,
            'chin_left': 172,
            'chin_right': 397,
            'left_cheek': 234,
            'right_cheek': 454,
            'jaw_left': 136,
            'jaw_right': 365
        }
        
        # Optional landmarks (can be covered by eyeglasses)
        self.optional_landmarks = {
            'left_eye_outer': 33,
            'left_eye_inner': 133,
            'right_eye_outer': 362,
            'right_eye_inner': 263,
            'forehead': 10
        }

    def calculate_landmark_visibility(self, image, landmarks, landmark_indices, region_size=15):
        """
        Check if key landmarks are clearly visible by analyzing local regions
        """
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        visible_count = 0
        total_count = len(landmark_indices)
        
        for idx in landmark_indices.values():
            if idx >= len(landmarks):
                continue
                
            lm = landmarks[idx]
            x, y = int(lm.x * w), int(lm.y * h)
            
            # Define region around landmark
            x1 = max(0, x - region_size // 2)
            y1 = max(0, y - region_size // 2)
            x2 = min(w, x + region_size // 2)
            y2 = min(h, y + region_size // 2)
            
            if x2 <= x1 or y2 <= y1:
                continue
            
            region = gray[y1:y2, x1:x2]
            
            if region.size == 0:
                continue
            
            # Check if region has sufficient contrast and detail
            # Well-lit faces have good contrast and texture
            std_dev = np.std(region)
            mean_val = np.mean(region)
            
            # A visible facial feature should have:
            # 1. Reasonable brightness (not too dark)
            # 2. Good contrast/texture (std_dev > 8 - lowered for eyeglasses)
            if std_dev > 8 and 20 < mean_val < 250:
                visible_count += 1
        
        return visible_count / total_count if total_count > 0 else 0
    
    def check_lower_face_visibility(self, image, landmarks):
        """
        Specifically check the lower face region (nose down to chin)
        This is critical for face covering detection
        """
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Get nose tip and chin positions
        nose_tip = landmarks[1]
        chin = landmarks[152]
        mouth_center = landmarks[13]
        
        nose_y = int(nose_tip.y * h)
        chin_y = int(chin.y * h)
        
        # Define lower face region (from nose to chin)
        lower_face_region = gray[nose_y:chin_y, :]
        
        if lower_face_region.size == 0:
            return 0.5
        
        # Check for texture and detail in lower face
        std_dev = np.std(lower_face_region)
        mean_val = np.mean(lower_face_region)
        
        # Calculate edges (more edges = more visible features)
        edges = cv2.Canny(lower_face_region, 30, 100)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Lower face should have good texture and edge density
        texture_score = min(1.0, std_dev / 40.0)  # Normalize
        edge_score = min(1.0, edge_density * 20)  # Normalize
        brightness_score = 1.0 if 40 < mean_val < 220 else 0.5
        
        return (texture_score * 0.4 + edge_score * 0.4 + brightness_score * 0.2)

    def check_face_mesh_quality(self, landmarks):
        """
        Check if face mesh tracking is stable and complete
        High-quality mesh = face is clearly visible
        """
        if len(landmarks) < 468:  # MediaPipe provides 468 landmarks
            return 0.5
        
        # Check z-coordinates for depth consistency
        z_values = [lm.z for lm in landmarks[:100]]  # Sample first 100 landmarks
        z_std = np.std(z_values)
        
        # Low z-variance means face is flat/frontal (good)
        # High z-variance might indicate occlusion or extreme angle
        quality = 1.0 if z_std < 0.05 else max(0.7, 1.0 - (z_std * 5))
        
        return quality

    def detect_occlusions(self, image, landmarks):
        """
        Detect if there are objects covering the LOWER face using color analysis
        Focus on nose, mouth, and chin area
        """
        h, w = image.shape[:2]
        
        # Get lower face landmarks (nose tip to chin)
        nose_tip = landmarks[1]
        chin = landmarks[152]
        left_cheek = landmarks[234]
        right_cheek = landmarks[454]
        
        # Define lower face region landmarks
        lower_face_indices = [
            1, 2, 98, 327,  # nose
            13, 14, 17, 0,  # mouth area
            61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,  # mouth
            152, 172, 397, 136, 365,  # chin and jaw
            234, 454  # cheeks
        ]
        
        points = np.array([[int(landmarks[i].x * w), int(landmarks[i].y * h)] 
                          for i in lower_face_indices if i < len(landmarks)])
        
        if len(points) < 3:
            return 0.5
        
        hull = cv2.convexHull(points)
        
        # Create mask of lower face region only
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 255)
        
        # Extract face pixels
        face_pixels = image[mask > 0]
        
        if len(face_pixels) == 0:
            return 0.5
        
        # Analyze color distribution in HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        face_hsv = hsv[mask > 0]
        
        # Check for skin tone presence in lower face
        h_channel = face_hsv[:, 0]
        s_channel = face_hsv[:, 1]
        v_channel = face_hsv[:, 2]
        
        # Expanded skin tone detection (works with various skin tones)
        skin_mask = ((h_channel < 50) | (h_channel > 150)) & (s_channel > 15) & (s_channel < 200) & (v_channel > 30)
        skin_ratio = np.sum(skin_mask) / len(face_pixels)
        
        return min(1.0, skin_ratio * 1.3)  # Boost slightly for better sensitivity

    def analyze_face_coverage(self, image):
        """Analyze comprehensive face coverage with improved accuracy"""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detection_results = self.face_detector.process(rgb)
        mesh_results = self.face_mesh.process(rgb)

        if not detection_results.detections or not mesh_results.multi_face_landmarks:
            return {"face_detected": False, "coverage": 0, "visible": 0, "bbox": None}

        h, w, _ = image.shape
        detection = detection_results.detections[0]
        bbox = detection.location_data.relative_bounding_box
        x, y, w_box, h_box = int(bbox.xmin * w), int(bbox.ymin * h), int(bbox.width * w), int(bbox.height * h)

        # Get face landmarks
        face_landmarks = mesh_results.multi_face_landmarks[0].landmark
        
        # CRITICAL: Focus on lower face landmarks (nose, mouth, chin)
        # Eyes are optional to support eyeglasses
        critical_landmark_score = self.calculate_landmark_visibility(
            image, face_landmarks, self.critical_landmarks, region_size=18
        )
        
        # Optional landmarks (eyes/forehead) - given less weight
        optional_landmark_score = self.calculate_landmark_visibility(
            image, face_landmarks, self.optional_landmarks, region_size=15
        )
        
        # Lower face region check (most important)
        lower_face_score = self.check_lower_face_visibility(image, face_landmarks)
        
        # Mesh quality and skin detection
        mesh_quality = self.check_face_mesh_quality(face_landmarks)
        skin_score = self.detect_occlusions(image, face_landmarks)
        
        # Face detection confidence
        detection_conf = detection.score[0] if len(detection.score) > 0 else 0.5
        
        # WEIGHTED COMBINATION - heavily favor lower face
        combined_score = (
            critical_landmark_score * 0.30 +  # Critical lower face landmarks
            lower_face_score * 0.35 +          # Lower face region analysis (HIGHEST)
            skin_score * 0.20 +                # Skin tone in lower face
            mesh_quality * 0.10 +              # Mesh stability
            optional_landmark_score * 0.03 +   # Eyes (minimal weight)
            detection_conf * 0.02              # Detection confidence (minimal)
        )
        
        # Apply temporal smoothing
        self.visibility_buffer.append(combined_score)
        smoothed_visibility = np.mean(self.visibility_buffer)
        
        # Normalize to percentage (0-100)
        visible_percentage = np.clip(smoothed_visibility * 100, 0, 100)
        coverage_percentage = 100 - visible_percentage

        return {
            "face_detected": True,
            "visible": visible_percentage,
            "coverage": coverage_percentage,
            "bbox": (x, y, w_box, h_box),
            "landmarks": face_landmarks,
            "metrics": {
                "critical_landmarks": critical_landmark_score,
                "lower_face": lower_face_score,
                "mesh_quality": mesh_quality,
                "skin_score": skin_score,
                "detection_conf": detection_conf
            }
        }

    def get_status_message(self, visible_percentage):
        """Get appropriate message based on visibility"""
        if visible_percentage >= 80:
            return "✓ You are welcome", (0, 255, 0)
        else:
            return "⚠ Please remove any face coverings", (0, 0, 255)

    def draw_results(self, image, analysis):
        """Draw analysis results on image"""
        if not analysis["face_detected"]:
            cv2.putText(image, "No face detected", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return image

        visible = analysis["visible"]
        coverage = analysis["coverage"]
        x, y, w_box, h_box = analysis["bbox"]

        # Color based on visibility threshold
        color = (0, 255, 0) if visible >= 80 else (0, 0, 255)

        # Draw bounding box
        cv2.rectangle(image, (x, y), (x + w_box, y + h_box), color, 2)

        # Status message
        message, msg_color = self.get_status_message(visible)
        
        # Background for better readability
        text_y = max(35, y - 60)
        cv2.rectangle(image, (10, text_y - 30), (image.shape[1] - 10, text_y + 55), 
                     (0, 0, 0), -1)
        cv2.rectangle(image, (10, text_y - 30), (image.shape[1] - 10, text_y + 55), 
                     color, 2)
        
        # Display visibility percentage
        cv2.putText(image, f"Face Visible: {visible:.1f}%", 
                   (20, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        cv2.putText(image, f"Coverage: {coverage:.1f}%", 
                   (20, text_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Status message at bottom
        msg_y = image.shape[0] - 30
        cv2.rectangle(image, (10, msg_y - 35), (image.shape[1] - 10, msg_y + 10), 
                     (0, 0, 0), -1)
        cv2.rectangle(image, (10, msg_y - 35), (image.shape[1] - 10, msg_y + 10), 
                     msg_color, 2)
        cv2.putText(image, message, (20, msg_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, msg_color, 2)

        # Debug info (optional - comment out if not needed)
        if 'metrics' in analysis:
            metrics = analysis['metrics']
            debug_y = image.shape[0] - 80
            debug_text = f"CL:{metrics['critical_landmarks']:.2f} LF:{metrics['lower_face']:.2f} S:{metrics['skin_score']:.2f}"
            cv2.putText(image, debug_text, (20, debug_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        return image


def main():
    cap = cv2.VideoCapture(0)
    
    # Set camera properties for better quality
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    detector = FacialCoverageDetector()

    print("=" * 50)
    print("Enhanced Facial Coverage Detector")
    print("=" * 50)
    print("Threshold: 80% face visibility required")
    print("Press 'q' to quit | 's' to save frame | 'd' toggle debug")
    print("=" * 50)

    frame_count = 0
    start_time = time.time()
    show_debug = False

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break

        # Analyze face coverage
        analysis = detector.analyze_face_coverage(frame)
        annotated = detector.draw_results(frame, analysis)

        # Console output
        if analysis["face_detected"]:
            visible = analysis["visible"]
            status = "✓ PASS" if visible >= 80 else "✗ FAIL"
            if show_debug and 'metrics' in analysis:
                m = analysis['metrics']
                print(f"Frame {frame_count}: Visible={visible:.1f}% | Status: {status} | "
                      f"CL:{m['critical_landmarks']:.2f} LF:{m['lower_face']:.2f} S:{m['skin_score']:.2f}", end='\r')
            else:
                print(f"Frame {frame_count}: Visible={visible:.1f}% | Status: {status}", end='\r')
        else:
            print(f"Frame {frame_count}: No face detected", end='\r')

        frame_count += 1

        # Display
        cv2.imshow("Facial Coverage Detector", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"capture_{int(time.time())}.jpg"
            cv2.imwrite(filename, frame)
            print(f"\n✅ Saved frame as {filename}")
        elif key == ord('d'):
            show_debug = not show_debug
            print(f"\n{'Enabled' if show_debug else 'Disabled'} debug mode")

    # Cleanup
    elapsed = time.time() - start_time
    fps = frame_count / elapsed if elapsed > 0 else 0
    
    print(f"\n\n{'='*50}")
    print(f"Session Summary:")
    print(f"Total Frames: {frame_count}")
    print(f"Average FPS: {fps:.2f}")
    print(f"Duration: {elapsed:.2f}s")
    print(f"{'='*50}")
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()