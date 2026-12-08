# SignSense – Smart Sign Gesture Recognition System (Python)
Python + OpenCV + MediaPipe desktop app. Same pages as the web version: Home, Recognize, Train letters, Practice, Dashboard, Recordings.

## Run
    python -m venv venv
    venv\Scripts\activate        (Windows)   |   source venv/bin/activate   (Mac/Linux)
    pip install -r requirements.txt
    python main.py

Use Python 3.9 - 3.11 (MediaPipe 0.10.14 does not support newer versions). Data is saved in the `data/` folder.
The exported model JSON from the web app (Train page) can be imported here, and vice-versa.
