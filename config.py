"""
Central configuration constants for the Rock-Paper-Scissors Computer Vision project.
"""

import os

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_PATH = os.path.join(PROJECT_ROOT, "Data_Vision")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")

# Dataset & Classes
CATEGORIES = ["paper", "rock", "scissors"]
DISPLAY_NAMES = {
    "paper": "Paper",
    "rock": "Rock",
    "scissors": "Scissors",
}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Image sizes
IMG_SIZE = (128, 128)           # used for LBP, HOG
KEYPOINT_IMG_SIZE = (256, 256)  # used for SIFT / ORB
CNN_IMG_SIZE = (64, 64)         # used for CNN (TensorFlow/Keras)

# LBP settings
RADIUS = 1
N_POINTS = 8 * RADIUS

# HOG settings
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)

# Enhanced SIFT settings (RootSIFT)
SIFT_CONTRAST_THRESHOLD = 0.03
SIFT_EDGE_THRESHOLD = 12
USE_ROOTSIFT = True

# CNN settings
CNN_EPOCHS = 8
CNN_CV_EPOCHS = 5
CNN_BATCH_SIZE = 64

# Split & Training defaults
TEST_SIZE = 0.20
RANDOM_STATE = 42
CV_FOLDS = 5

# Bag of Visual Words settings
VOCAB_SIZE = 100
MAX_DESCRIPTORS_FOR_KMEANS = 100_000
MAX_KEYPOINTS_PER_IMAGE = 500
DESCRIPTOR_DIM = {"SIFT": 128, "ORB": 32}

# Feature types that give a fixed-length vector directly (no BoVW required)
FIXED_LENGTH_FEATURES = ("LBP", "HOG")

# PCA defaults
DEFAULT_PCA_VARIANCE = 0.95
