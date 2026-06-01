# Create the utils.py file with the necessary functions to load and prepare MNIST data

import numpy as np
import matplotlib.pyplot as plt
import os
import struct


def load_mnist_images(images_filename):
    """
    Load MNIST images from IDX file.
    """
    with open(images_filename, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))

        if magic != 2051:
            raise ValueError(f"Invalid image file magic number: {magic}")

        images = np.frombuffer(f.read(), dtype=np.uint8)
        images = images.reshape(num_images, rows, cols, 1).astype("float")

        return images


def load_mnist_labels(labels_filename):
    """
    Load MNIST labels from IDX file.
    """
    with open(labels_filename, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))

        if magic != 2049:
            raise ValueError(f"Invalid label file magic number: {magic}")

        labels = np.frombuffer(f.read(), dtype=np.uint8).astype("int")

        return labels


def load_training_data(data_dir):
    """
    Load MNIST training data.
    """
    images_filename = os.path.join(data_dir, "train-images.idx3-ubyte")
    labels_filename = os.path.join(data_dir, "train-labels.idx1-ubyte")

    X_train = load_mnist_images(images_filename)
    y_train = load_mnist_labels(labels_filename)

    X_train = X_train / 255.0

    return X_train, y_train


def load_testing_data(data_dir):
    """
    Load MNIST testing data.
    """
    images_filename = os.path.join(data_dir, "t10k-images.idx3-ubyte")
    labels_filename = os.path.join(data_dir, "t10k-labels.idx1-ubyte")

    X_test = load_mnist_images(images_filename)
    y_test = load_mnist_labels(labels_filename)

    X_test = X_test / 255.0

    return X_test, y_test


def show_binary_class_images(X, T, class_index, label_names, num_examples=5):
    """
    Display images with binary class labels for a specific class.

    Parameters:
    X: numpy array of images, normalized to [-1, 1] or [0, 1].
    T: numpy array of binary labels for all classes.
    class_index: int, index of the class to display images for.
    label_names: list of str, names of all classes.
    num_examples: int, number of positive and negative examples to display.
    """
    class_name = label_names[class_index]

    binary_labels = T[:, class_index]

    positive_indices = np.where(binary_labels == 1)[0][:num_examples]
    negative_indices = np.where(binary_labels == -1)[0][:num_examples]

    selected_indices = np.concatenate([positive_indices, negative_indices])

    plt.figure(figsize=(10, 4))

    for i, idx in enumerate(selected_indices):
        plt.subplot(2, num_examples, i + 1)

        img = X[idx].astype("float32")

        # If images are normalized to [-1, 1], rescale to [0, 1]
        if img.min() < 0:
            img = (img + 1) / 2

        img = img.squeeze()

        plt.imshow(img, cmap="gray")
        label = class_name if binary_labels[idx] == 1 else f"Not {class_name}"
        plt.title(label)
        plt.axis("off")

    plt.show()