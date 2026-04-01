# Lane Detection and Direction Prediction from Dashcam Footage

This project applies computer vision and deep learning techniques to dashcam footage in order to estimate road direction for a mini autopilot task. The goal is to detect lane markings from road images, infer road curvature and turn direction, and train a convolutional neural network to predict movement direction from short video sequences.

The implementation combines an algorithmic pipeline for lane extraction with a learning-based pipeline for direction classification.

## Overview

- **Task**: detect lane markings and predict driving direction from dashcam footage
- **Data**: road images and video frames captured from a forward-facing camera
- **Approach**:
  - image-based lane extraction
  - polynomial fitting for curvature estimation
  - direction vector estimation
  - CNN-based direction classification from short video clips

## Methods

### Lane Extraction

The first stage identifies lane markings from RGB road images through a sequence of image-processing steps:

- **Bright pixel detection**  
  Filters candidate lane pixels by selecting high-intensity regions.

- **Lane beginning estimation**  
  Locates the starting positions of the left and right lane markings near the bottom of the frame.

- **Lane tracing**  
  Uses iterative bounding-box search to follow lane markings upward through the image.

- **Lane edge extraction**  
  Applies morphological operations and convolution kernels to isolate lane edges for cleaner fitting.

### Curvature and Direction Estimation

After extracting lane edges, the project estimates road shape and turn direction:

- **Quadratic polynomial fitting**  
  Fits one quadratic curve to each lane edge.

- **Middle-lane approximation**  
  Computes an averaged polynomial between the left and right lane boundaries.

- **Curvature estimation**  
  Uses derivatives of the fitted polynomial to estimate road curvature.

- **Direction vector extraction**  
  Converts curvature and turn direction into a motion vector indicating the recommended steering direction.

### CNN-Based Direction Classification

A branching convolutional neural network is used to classify driving direction from short clips of dashcam footage.

The model is designed under the following constraints:

- includes **3D convolutional layers**
- uses a **branching architecture**
- has **fewer than 10 million parameters**

The network combines:

- a **3D convolution branch** to capture temporal patterns across consecutive frames
- a **2D convolution branch** focused on the most recent frame

Its final output predicts one of three classes:

- **left**
- **straight**
- **right**

## Skills / Tools

- NumPy
- OpenCV
- Keras
- Matplotlib

## Implementation Details

- Built using **NumPy** for array operations and numerical processing  
- Uses **OpenCV** for image processing and morphological operations  
- Uses **Keras** for CNN construction and training  
- Emphasis on:
  - vectorization and broadcasting where applicable
  - clear decomposition into image-processing and learning stages
  - combining classical computer vision with deep learning

## Dataset

The videos and images used in this project were provided as part of course materials and are not included in this repository.

To run the full pipeline, place the required video and image files in the appropriate local directory and update file paths in the script as needed.

## Key Takeaways

* Building a lane-detection pipeline from raw road images
* Applying image processing techniques to isolate relevant road features
* Fitting curves to geometric road structure for direction estimation
* Designing a branching CNN that combines temporal and spatial information
* Working with video-derived datasets for motion-aware classification

## Notes

This project was originally developed as part of a university-level programming assignment and later refined for clarity and presentation.
