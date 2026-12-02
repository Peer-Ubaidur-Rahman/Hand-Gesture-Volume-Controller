# Hand Gesture Volume Controller

Control your Windows system volume with a hand gesture. The app tracks one hand
through your webcam and adjusts the volume based on the distance between your
thumb tip and index finger tip.

## Requirements

- Windows
- Python version supported by MediaPipe and Pycaw
- A webcam
- An available Windows audio output device

## Setup

Install the required Python packages:

```bash
python -m pip install opencv-python mediapipe numpy pycaw
```

## Run

From the project directory, start the controller:

```bash
python HGVC.py
```

Show your hand to the webcam and move your thumb and index finger apart to
increase the volume, or bring them together to decrease it. Press **Q** in the
video window to exit.

## How it works

OpenCV captures and displays the webcam feed, and MediaPipe detects hand
landmarks. The distance between the thumb tip and index fingertip is mapped to
the Windows audio output's volume range, while an on-screen bar shows the
current level.