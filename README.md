# SkinScan — AI Skin Analysis

Scan your face with your webcam and get your skin type + personalised skincare routine.

## What it does
- OpenCV face detection via Haar cascades
- Analyses brightness, texture variance, redness, and tone uniformity
- Classifies into: Oily / Dry / Combination / Sensitive / Normal
- Gives a full morning + evening routine with real product recommendations

## Stack
- Python + Flask
- OpenCV (opencv-python-headless)
- Vanilla JS webcam frontend

## Run locally
```bash
pip install -r requirements.txt
python3 app.py
```
Open http://localhost:5050
