# -*- coding: utf-8 -*-
"""
Mini AutoPilot: lane extraction, turn-direction estimation, and CNN-based prediction.

This file is a cleaned Python version of the original notebook-exported assignment code.
The implementation logic is preserved while notebook-only prose and formatting noise
have been removed for readability and publication.
"""

import os

import cv2 as cv
import keras
import matplotlib.pyplot as plt
import numpy as np
from keras import layers, models
from sklearn.model_selection import train_test_split


# ============================================================================
# Data / environment setup
# ============================================================================

if __name__ == "__main__":
    try:
        from google.colab import drive

        drive.mount("/content/drive")
    except Exception:
        pass


# ============================================================================
# Section 2: Extracting lane markings
# ============================================================================

def get_bright_pixels(img):
    """
    Find bright pixels in an RGB image.

    A pixel is considered bright if all RGB channels are strictly greater than 175.

    Args:
        img: NumPy array of shape (height, width, 3).

    Returns:
        Boolean NumPy array of shape (height, width).
    """
    bright_mask = (
        (img[:, :, 0] > 175)
        & (img[:, :, 1] > 175)
        & (img[:, :, 2] > 175)
    )
    return bright_mask


def get_lane_beginnings(mask):
    """
    Estimate the x-coordinates of the left and right lane beginnings.

    Args:
        mask: Boolean NumPy array of shape (height, width), where True indicates
            bright pixels.

    Returns:
        Tuple of two integers: (left_lane_x, right_lane_x).
    """
    height, width = mask.shape
    bottom_rows = mask[int(0.95 * height) :, :]
    bright_cnt = np.sum(bottom_rows, axis=0)

    threshold = np.max(bright_cnt) / 3.0
    tall_points = np.where(bright_cnt > threshold)[0]
    mean_tall_points = np.mean(tall_points, dtype=np.float64)

    left_bunch = int(np.median(tall_points[tall_points < mean_tall_points]))
    right_bunch = int(np.median(tall_points[tall_points > mean_tall_points]))

    return (left_bunch, right_bunch)


def get_whole_lanes(mask, left_lane, right_lane):
    """
    Refine the bright-pixel mask using lane beginnings to trace the whole lanes.

    Args:
        mask: Boolean NumPy array of shape (height, width).
        left_lane: Estimated x-coordinate of the left lane beginning.
        right_lane: Estimated x-coordinate of the right lane beginning.

    Returns:
        Tuple of two boolean NumPy arrays: (left_lane_mask, right_lane_mask).
    """
    height, width = mask.shape
    left = np.zeros_like(mask)
    right = np.zeros_like(mask)

    y = height
    x = left_lane
    y2 = height
    x2 = right_lane

    for _ in range(9):
        box = mask[y - 72 : y, x - 110 : x + 110]
        coord = np.where(box)
        if len(coord[0]) == 0:
            break
        left[y - 72 : y, x - 110 : x + 110][coord] = True
        x_mean = np.mean(coord[1], dtype=np.float64)

        y = y - 72
        x = x - 110 + int(x_mean)

        box2 = mask[y2 - 72 : y2, x2 - 110 : x2 + 110]
        coord2 = np.where(box2)
        if len(coord2[0]) == 0:
            break
        right[y2 - 72 : y2, x2 - 110 : x2 + 110][coord2] = True
        x_mean2 = np.mean(coord2[1], dtype=np.float64)

        y2 = y2 - 72
        x2 = x2 - 110 + int(x_mean2)

    return (left, right)


def get_lane_edges(left_lane, right_lane):
    """
    Extract the edges of the left and right lane markings.

    Args:
        left_lane: Boolean NumPy array of shape (height, width).
        right_lane: Boolean NumPy array of shape (height, width).

    Returns:
        Tuple of two boolean NumPy arrays: (left_lane_edges, right_lane_edges).
    """
    edge_left_kernel = np.array(
        [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]
    )
    edge_right_kernel = np.array(
        [[1, 0, -1], [1, 0, -1], [1, 0, -1]]
    )
    structuring_element = np.array(
        [[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8
    )

    left = left_lane.astype(np.uint8)
    right = right_lane.astype(np.uint8)

    left = cv.erode(left, structuring_element, iterations=3)
    left = cv.morphologyEx(
        left, cv.MORPH_CLOSE, structuring_element, iterations=10
    )
    left_edge_left = cv.filter2D(left, -1, edge_left_kernel)
    left_edge_right = cv.filter2D(left, -1, edge_right_kernel)

    right = cv.erode(right, structuring_element, iterations=3)
    right = cv.morphologyEx(
        right, cv.MORPH_CLOSE, structuring_element, iterations=10
    )
    right_edge_left = cv.filter2D(right, -1, edge_left_kernel)
    right_edge_right = cv.filter2D(right, -1, edge_right_kernel)

    # A pixel is treated as an edge only if the final value equals 1.
    mask_left = (left_edge_left | left_edge_right) == 1
    mask_right = (right_edge_left | right_edge_right) == 1

    return (mask_left, mask_right)


def extract_lane_edges(img):
    """
    Main lane-extraction pipeline.

    Args:
        img: RGB image as a NumPy array of shape (height, width, 3).

    Returns:
        Tuple of two boolean NumPy arrays: (left_lane_edges, right_lane_edges).
    """
    bright_mask = get_bright_pixels(img)
    left_bunch, right_bunch = get_lane_beginnings(bright_mask)
    left_lane, right_lane = get_whole_lanes(
        bright_mask, left_bunch, right_bunch
    )
    mask_left, mask_right = get_lane_edges(left_lane, right_lane)

    return (mask_left, mask_right)


# ============================================================================
# Section 3: Road curvature and turn direction
# ============================================================================

def get_quadratic_fit(left_lane_edge, right_lane_edge):
    """
    Fit quadratic polynomials to the left and right lane edges.

    Args:
        left_lane_edge: Boolean NumPy array of shape (height, width).
        right_lane_edge: Boolean NumPy array of shape (height, width).

    Returns:
        Tuple containing two fitted NumPy polynomials:
        (left_poly, right_poly).
    """
    grid = left_lane_edge.T
    grid2 = right_lane_edge.T

    left_y, left_x = np.nonzero(grid)
    right_y, right_x = np.nonzero(grid2)

    left_poly = np.polynomial.polynomial.Polynomial.fit(
        x=left_x, y=left_y, deg=2
    )
    right_poly = np.polynomial.polynomial.Polynomial.fit(
        x=right_x, y=right_y, deg=2
    )

    return left_poly, right_poly


def get_middle_quadratic(left_poly, right_poly):
    """
    Return the average of the left and right polynomial.
    """
    middle_poly = (
        left_poly.convert(domain=[0, 1439])
        + right_poly.convert(domain=[0, 1439])
    ) / 2
    a, b, c, d = (
        left_poly.domain[0],
        right_poly.domain[0],
        left_poly.domain[1],
        right_poly.domain[1],
    )
    middle_poly = middle_poly.convert(
        domain=[min(a, b, c, d), max(a, b, c, d)]
    )
    return middle_poly


def get_curvature_and_direction(poly):
    """
    Estimate curvature and turn direction from the middle polynomial.

    Args:
        poly: NumPy polynomial.

    Returns:
        Tuple (curvature, direction), where direction is "left" or "right".
    """
    pt = poly.domain.mean()
    k = (
        lambda poly: lambda x: np.abs(poly.deriv(m=2)(x))
        / ((1 + poly.deriv(m=1)(x) ** 2) ** 1.5)
    )

    twice_deriv = poly.deriv(m=2)(pt)
    direction = "right" if twice_deriv > 0 else "left"

    return k(poly)(pt), direction


def get_direction_vector(curv, direction):
    """
    Find the direction vector to move in.

    Args:
        curv: Curvature value.
        direction: "left" or "right".

    Returns:
        Tuple (dx, dy).
    """
    r = 1 / curv
    s = 350

    if direction == "left":
        dx = -r + r * np.cos(s / r)
        dy = -r * np.sin(s / r)
    elif direction == "right":
        dx = +r - r * np.cos(s / r)
        dy = -r * np.sin(s / r)

    return dx, dy


def extract_direction_vector(img):
    """
    Full direction-estimation pipeline.

    Args:
        img: RGB image as a NumPy array of shape (height, width, 3).

    Returns:
        Tuple (dx, dy).
    """
    left_lane_edge, right_lane_edge = extract_lane_edges(img)
    left_poly, right_poly = get_quadratic_fit(left_lane_edge, right_lane_edge)
    middle_poly = get_middle_quadratic(left_poly, right_poly)
    curv, direction = get_curvature_and_direction(middle_poly)
    dx, dy = get_direction_vector(curv, direction)
    return (dx, dy)


def show_polynomials_and_vector(img):
    """
    Plot fitted polynomials and the direction vector on top of an image.
    """
    h, _, _ = img.shape

    left_poly, right_poly = get_quadratic_fit(*extract_lane_edges(img))
    middle_poly = get_middle_quadratic(left_poly, right_poly)

    dx, dy = extract_direction_vector(img)
    direction = "left" if dx < 0 else "right"

    pt = middle_poly.domain.mean()

    left_y, left_x = left_poly.linspace(n=50)
    middle_y, middle_x = middle_poly.linspace(n=50)
    right_y, right_x = right_poly.linspace(n=50)

    plt.imshow(img)
    plt.scatter(x=left_x, y=left_y, color="green", s=7)
    plt.scatter(x=middle_x, y=middle_y, color="yellow", s=7)
    plt.scatter(x=right_x, y=right_y, color="blue", s=7)
    plt.scatter(x=[middle_poly(pt)], y=[pt], color="purple")
    plt.arrow(
        x=middle_poly(pt),
        y=pt,
        dx=dx,
        dy=dy,
        width=20,
        color=(1, 0, 0),
    )
    plt.text(
        x=20,
        y=h - 20,
        s=f"{direction} by {np.abs(dx)} px",
        fontsize="xx-large",
        color="white",
    )
    plt.show()


# ============================================================================
# Section 4: CNN dataset formatting and model
# ============================================================================

def video_to_np(filename):
    """
    Convert a video into frame and dx arrays.

    Every 30th frame is processed. For each selected frame:
    - dx is estimated from extract_direction_vector()
    - the frame is resized
    - the frame is converted to grayscale
    - the upper half is blackened

    Args:
        filename: Path to a video file.

    Returns:
        Tuple (x, y), where:
        - x is a list/array of frames with shape (num_frames, height, width, 1)
        - y is a list/array of dx values with shape (num_frames,)
    """
    cap = cv.VideoCapture(filename)
    counter = 0
    x = []
    y = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if counter % 30 == 0:
            try:
                dx, _ = extract_direction_vector(
                    cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                )
                y.append(dx)
            except Exception:
                y.append(y[-1] if len(y) > 0 else 0)

            frame = cv.resize(frame, (320, 240))
            frame = np.expand_dims(
                cv.cvtColor(frame, cv.COLOR_RGB2GRAY), axis=2
            )
            frame[:120] = 0
            x.append(frame)

        counter += 1

    return x, y


def format_dataset(filenames, video_to_np):
    """
    Pack every 5 consecutive seconds of footage into a sample and map dx into
    left / straight / right classes.

    Mapping:
        - 0 if dx < -10
        - 1 if -10 <= dx <= 10
        - 2 if dx > 10

    Args:
        filenames: List of video filenames.
        video_to_np: Video-loading function.

    Returns:
        Tuple (xs_array, ys_array), with shapes:
        - (num_samples, 5, height, width, 1)
        - (num_samples,)
    """
    xs = []
    ys = []

    for filename in filenames:
        if __name__ == "__main__":
            print(f"Processing {filename}")
        x, y = video_to_np(filename)

        frame_groups = np.lib.stride_tricks.sliding_window_view(
            x, window_shape=5, axis=0
        )
        frame_groups = np.moveaxis(frame_groups, -1, 1)

        last_dxx = np.array(y[4:])
        labels = np.zeros_like(last_dxx, dtype=np.int32)
        labels[last_dxx < -10] = 0
        labels[(last_dxx >= -10) & (last_dxx <= 10)] = 1
        labels[last_dxx > 10] = 2

        xs.append(frame_groups)
        ys.append(labels)

    xs_array = np.concatenate(xs, axis=0).astype(np.float32)
    ys_array = np.concatenate(ys, axis=0)

    return (xs_array, ys_array)


def get_model():
    """
    Build and compile a branching CNN for left / straight / right prediction.

    Returns:
        Compiled Keras model.
    """
    input_layer = layers.Input(shape=(5, 240, 320, 1))

    # Branch 1: last-frame 2D features
    branch1 = models.Sequential()
    branch1.add(input_layer)
    branch1.add(
        layers.Cropping3D(
            ((4, 0), (0, 0), (0, 0)),
            input_shape=(5, 240, 320, 1),
        )
    )
    branch1.add(layers.Reshape((240, 320, 1)))
    branch1.add(layers.Conv2D(8, (5, 5), strides=(2, 2), activation="relu"))
    branch1.add(layers.MaxPooling2D((2, 2)))
    branch1.add(layers.Conv2D(16, (3, 3), activation="relu"))
    branch1.add(layers.MaxPooling2D((2, 2)))
    branch1.add(layers.Conv2D(32, (3, 3), activation="relu"))
    branch1.add(layers.MaxPooling2D((2, 2)))
    branch1.add(layers.Flatten())

    # Branch 2: spatiotemporal 3D features
    branch2 = models.Sequential()
    branch2.add(input_layer)
    branch2.add(layers.Conv3D(8, (3, 3, 3), activation="relu"))
    branch2.add(layers.MaxPooling3D((1, 2, 2)))
    branch2.add(layers.Conv3D(16, (3, 3, 3), activation="relu"))
    branch2.add(layers.MaxPooling3D((1, 2, 2)))
    branch2.add(layers.Flatten())

    merged = layers.concatenate([branch1.outputs[0], branch2.outputs[0]])

    output = layers.Dense(64, activation="relu")(merged)
    output = layers.Dropout(0.5)(output)
    output = layers.Dense(3, activation="softmax")(output)

    model = models.Model(input_layer, output)

    optimizer = keras.optimizers.Adam(learning_rate=0.001)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    if __name__ == "__main__":
        model.summary()

    return model


# ============================================================================
# Example / training blocks
# ============================================================================

if __name__ == "__main__":
    if os.path.exists("img.png"):
        img = cv.imread("img.png")
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        show_polynomials_and_vector(img)
    else:
        print('"img.png" not found in Colab files!')


if __name__ == "__main__":
    filenames = [
        "/content/drive/MyDrive/comp2211pa2/video1.MOV",
        "/content/drive/MyDrive/comp2211pa2/video3.MOV",
    ]
    x, y = format_dataset(filenames, video_to_np)

    np.save("x.npy", x)
    np.save("y.npy", y)


if __name__ == "__main__":
    x = np.load("x.npy")
    y = np.load("y.npy")

    train_x, test_x, train_y, test_y = train_test_split(
        x, y, test_size=0.3, random_state=2211
    )

    if os.path.exists("COMP2211_PA2_Mini_AutoPilot.keras"):
        model = keras.saving.load_model("COMP2211_PA2_Mini_AutoPilot.keras")
    else:
        model = get_model()

    model.fit(
        x=train_x,
        y=train_y,
        epochs=15,
        batch_size=32,
        validation_data=(test_x, test_y),
    )

    loss, accuracy = model.evaluate(
        x=test_x, y=test_y, batch_size=32
    )
    print(f"loss: {loss}:.3f")
    print(f"accuracy: {accuracy}:.3f")

    model.save("COMP2211_PA2_Mini_AutoPilot.keras")


if __name__ == "__main__":
    model = models.load_model("COMP2211_PA2_Mini_AutoPilot.keras")
    instances = [1, 2, 3, 4]

    for i in instances:
        text = lambda label: (
            "left" if label == 0 else "straight" if label == 1 else "right"
        )
        predicted = text(np.argmax(model(test_x[i : i + 1]), axis=1))
        actual = text(int(test_y[i]))

        plt.imshow(test_x[i, 4])
        plt.show()
        print("predicted: ", predicted)
        print("actual:", actual)
        print("---")
