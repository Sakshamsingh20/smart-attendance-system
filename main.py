import argparse
import cv2
import os
import time
import face_recognition
import numpy as np
from datetime import datetime
from PIL import Image

FACES_DIR = "faces"


def register_student(name):
    """Opens the webcam, waits for it to warm up, captures a frame, and saves it."""
    print(f"Starting registration for {name}...")

    if not os.path.exists(FACES_DIR):
        os.makedirs(FACES_DIR)

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not access the webcam.")
        return

    print("Warming up camera sensor... please wait.")
    time.sleep(2)

    print("Look at the camera! Capturing...")
    ret, frame = cap.read()

    if ret and frame is not None:
        file_path = os.path.join(FACES_DIR, f"{name}.jpg")
        cv2.imwrite(file_path, frame)
        print(f"Success! {name}'s face has been registered and saved to {file_path}")
    else:
        print("Error: Failed to capture a valid image.")

    cap.release()
    cv2.destroyAllWindows()


def start_attendance():
    """Loads faces, opens webcam, and marks attendance when a match is found."""
    print("Loading known faces...")
    known_face_encodings = []
    known_face_names = []

    if not os.path.exists(FACES_DIR) or not os.listdir(FACES_DIR):
        print("No registered faces found. Please run the --register command first.")
        return

    for filename in os.listdir(FACES_DIR):
        if filename.endswith(".jpg") or filename.endswith(".png"):
            img_path = os.path.join(FACES_DIR, filename)

            try:
                # THE ULTIMATE FIX: Use PIL to force strict RGB loading
                pil_image = Image.open(img_path).convert("RGB")
                rgb_image = np.array(pil_image)

                encodings = face_recognition.face_encodings(rgb_image)

                if len(encodings) > 0:
                    known_face_encodings.append(encodings[0])
                    known_face_names.append(os.path.splitext(filename)[0])
                else:
                    print(f"Warning: No face found in {filename}. Please re-register this person.")
            except Exception as e:
                print(f"Could not process {filename}. It might be corrupted. Error: {e}")
                continue

    if not known_face_encodings:
        print("No valid faces could be loaded. Exiting.")
        return

    print("Faces loaded! Starting webcam. Press 'q' on your keyboard to quit.")

    csv_file = "attendance.csv"
    if not os.path.exists(csv_file):
        with open(csv_file, 'w') as f:
            f.write("Name,Time,Date\n")

    marked_today = set()
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        rgb_small_frame = np.ascontiguousarray(rgb_small_frame, dtype=np.uint8)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for face_encoding, face_location in zip(face_encodings, face_locations):
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"

            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]

            top, right, bottom, left = face_location
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.6, (255, 255, 255), 1)

            if name != "Unknown" and name not in marked_today:
                now = datetime.now()
                time_str = now.strftime("%H:%M:%S")
                date_str = now.strftime("%Y-%m-%d")

                with open(csv_file, 'a') as f:
                    f.write(f"{name},{time_str},{date_str}\n")

                print(f"Attendance successfully marked for {name} at {time_str}")
                marked_today.add(name)

        cv2.imshow('Smart Attendance System CLI', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Attendance session ended.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CLI Smart Attendance System using Face Recognition")
    parser.add_argument('--register', type=str, help="Register a new student by passing their name")
    parser.add_argument('--start', action='store_true', help="Start the webcam and take attendance")

    args = parser.parse_args()

    if args.register:
        register_student(args.register)
    elif args.start:
        start_attendance()
    else:
        print("Please provide a valid argument. Use 'python main.py --help' for options.")