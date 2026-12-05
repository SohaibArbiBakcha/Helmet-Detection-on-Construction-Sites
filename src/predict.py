"""Run a trained model on an image/folder/video/webcam.  Usage: python src/predict.py weights.pt source"""
import sys
from ultralytics import YOLO
YOLO(sys.argv[1]).predict(sys.argv[2], save=True, conf=0.4, project="results", name="predict")
