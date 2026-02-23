import os
import cv2
import csv
import pickle
import numpy as np
import pandas as pd
import face_recognition
from datetime import datetime




with open("encodings.pkl", "rb") as f:
    data = pickle.load(f)

file_path = "attendance.csv"

if not os.path.exists(file_path):
    with open(file_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["name", "date", "time"])
        print("Done")

# load csv
attendance = pd.read_csv(file_path)

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    faces = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, faces)

    for encoding, face in zip(encodings, faces):
        matches = face_recognition.compare_faces(data["encodings"], encoding)
        face_dist = face_recognition.face_distance(data["encodings"], encoding)
        # print(face_dist)
        ind = np.argmin(face_dist)
        # print(ind)
        if matches[ind] == True:
            name = data["names"][ind]
            # print(name)
        else:
            name = "Unknown"
            
        top, right, bottom, left = face
        cv2.rectangle(frame, (left, top), (right, bottom), (0,255,0), 2)
        cv2.putText(frame, name, (left, top-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        now = datetime.now()
        date = now.strftime("%Y-%m-%d")
        time = now.strftime("%H:%M:%S")

    already_marked = False
    if name != "Unknown":
        with open(file_path, "r") as file:
            reader = csv.DictReader(file)
            for row in reader:
                if row["name"] == name and row["date"] == date:
                    already_marked = True
                    break

        # Add attendance only once
        if not already_marked:
            with open(file_path, "a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([name, date, time])
            print("Attendance marked for", name)
        else:
            print("Already marked today:", name)



    cv2.imshow("Attendance System", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

