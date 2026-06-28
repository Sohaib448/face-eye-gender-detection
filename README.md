## Demo

![Demo Screenshot](demo.png)

# Face, Eye & Gender Detection System

A real-time computer vision system that detects faces and eyes, and predicts gender, using a live webcam feed.

## Overview

This project uses OpenCV's deep learning module (`cv2.dnn`) along with pre-trained models to perform:
- **Face Detection** — using a deep learning-based face detector
- **Eye Detection** — using OpenCV's built-in Haar Cascade classifier
- **Gender Prediction** — using a pre-trained Caffe model

The system processes live webcam video, detects all faces in frame, draws bounding boxes around faces and eyes, and labels each detected face with a predicted gender.

## Tech Stack

- **Python**
- **OpenCV** (`cv2.dnn` module for deep learning inference)
- **NumPy**

## How It Works

1. Captures live video from the webcam
2. Runs each frame through a pre-trained face detection model to locate faces
3. For each detected face, extracts the face region and runs it through a pre-trained gender classification model
4. Runs Haar Cascade eye detection within each face region
5. Displays the live video with bounding boxes (green for faces, blue for eyes) and gender labels overlaid in real time

## Models Used

| Model | Purpose |
|---|---|
| `opencv_face_detector_uint8.pb` + `.pbtxt` | Face detection |
| `gender_net.caffemodel` + `gender_deploy.prototxt` | Gender classification |
| OpenCV Haar Cascade (`haarcascade_eye.xml`) | Eye detection |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

Press **'q'** or **'Esc'** to quit.

## Project Structure