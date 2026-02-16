# Face Detection

This project implements face detection using OpenCV.

It compares two different approaches:

- Haar Cascade (Traditional computer vision method)
- DNN-based SSD Caffe model (Deep learning approach)

## Project Structure

- run_haar.py → Face detection using Haar Cascade
- run_dnn.py → Face detection using DNN (SSD model)
- compare_results.py → Performance comparison script
- models/ → Pretrained model files

## Dataset

The dataset is not included in this repository.
You can use your own images or any public dataset for testing.

## Technologies Used

- Python
- OpenCV
- Deep Neural Networks (SSD Caffe model)

## How to Run

Install dependencies:

pip install opencv-python

Run Haar detector:

python run_haar.py

Run DNN detector:

python run_dnn.py