from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors
import cv2
import numpy as np
import torch

# Load YOLO model
model = YOLO("yolov8n.pt")


def draw_boxes(frame, boxes, coordinates):
    """Draw detected bounding boxes on image frame"""
    
    # Coordinate array
    # coordinates = np.array()
    
    # Create annotator object
    annotator = Annotator(frame)
    
    if len(boxes) == 0:
        return annotator.result(), coordinates
        
    for box in boxes:
        class_id = box.cls
        class_name = model.names[int(class_id)]
        coordinator = box.xyxy[0]
        confidence = box.conf

        # print('xy_np: ', xy_coordinate_np)
        # coordinates_new = np.append(coordinates, [xy_coordinate_np], axis=0)
        # print('class_id: ', class_id)
        # print('coordinator: ', coordinator)

        # Draw bounding box
        if (class_name == 'cat'):
            xy_coordinate = np.array([int((coordinator[2] + coordinator[0]) / 2), int((coordinator[3] + coordinator[1]) / 2)], dtype=np.int32)
            coordinates = np.vstack([coordinates, xy_coordinate])
            annotator.box_label(
                box=coordinator, label=class_name, color=colors(60, True)
            )
        
    return annotator.result(), coordinates


def detect_object(frame, coordinates):
    """Detect object from image frame"""

    # Detect object from image frame
    results = model.predict(frame)

    for result in results:
        frame, coordinates = draw_boxes(frame, result.boxes, coordinates)
        

    return frame, coordinates


if __name__ == "__main__":
    video_path = "CatZoomies.mp4"
    cap = cv2.VideoCapture(video_path)
    coordinates = np.empty((0, 2), dtype=np.int32)

    # Define the codec and create VideoWriter object
    # video_writer = cv2.VideoWriter(
    #     video_path + "_demo.avi", cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720)
    # )

    while cap.isOpened():
        # Read image frame
        ret, frame = cap.read()

        if ret:
            # Detect motorcycle from image frame
            frame_result, coordinates = detect_object(frame, coordinates)

            # Write result to video
            # video_writer.write(frame_result)
            
            # Put text
            cv2.putText(frame, 'Chananut-Clicknext-Internship-2026', (450, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 0, 0), 3)
            
            # Tracking line
            coordinates_new = coordinates.reshape(-1, 1, 2)
            # print('coordinates_new: ', coordinates_new)
            cv2.polylines(frame, [coordinates_new], False, (0, 255, 0), 3)
            
            # Show result
            cv2.namedWindow("Video", cv2.WINDOW_NORMAL)
            cv2.imshow("Video", frame_result)
            cv2.waitKey(30)

        else:
            break

    # Release the VideoCapture object and close the window
    # video_writer.release()
    cap.release()
    cv2.destroyAllWindows()
