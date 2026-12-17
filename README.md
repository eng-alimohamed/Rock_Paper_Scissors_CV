Rock Paper Scissors Classification using Computer Vision

A Computer Vision project that classifies hand gestures into three categories: Rock, Paper, and Scissors using image processing, feature extraction, and Machine Learning techniques.

Project Overview

This project explores multiple Computer Vision and Machine Learning approaches to recognize Rock-Paper-Scissors hand gestures.

It includes a graphical user interface (GUI) for exploring the dataset, processing images, extracting features, training models, comparing performance, and predicting hand gestures.

Dataset

The dataset contains 2,520 images divided into three classes:

- Rock
- Paper
- Scissors

Each class contains 840 images.

Techniques & Algorithms

Image Processing

- Grayscale Conversion
- Gaussian Blur
- Thresholding
- Edge Detection
- Contour Detection

Feature Extraction

- Local Binary Patterns (LBP)
- Histogram of Oriented Gradients (HOG)
- Scale-Invariant Feature Transform (SIFT)
- RootSIFT
- ORB
- Bag of Visual Words (BoVW)
- Principal Component Analysis (PCA)

Machine Learning Models

- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Random Forest
- Logistic Regression
- Convolutional Neural Network (CNN)

Project Structure

CV_Project/
│
├── Data_Vision/
├── gui/
├── outputs/
│   └── models/
│
├── app.py
├── augmentation.py
├── cnn_model.py
├── config.py
├── dataset_utils.py
├── evaluation.py
├── feature_extraction.py
├── image_processing.py
├── rps_classifier.py
├── requirements.txt
└── TEAM_DIVISION.md

Installation & Setup

1. Clone the repository:

git clone https://github.com/eng-alimohamed/Rock_Paper_Scissors_CV.git

2. Navigate to the project directory:

cd Rock_Paper_Scissors_CV

3. Create a virtual environment:

python -m venv .venv

4. Activate the environment:

.venv\Scripts\activate

5. Install dependencies:

pip install -r requirements.txt

6. Run the application:

python app.py

Results

The project includes model evaluation results, confusion matrices, comparison visualizations, and saved trained models in the "outputs/" directory.

Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-learn
- TensorFlow / Keras
- Matplotlib
- CustomTkinter

Contributors

See "TEAM_DIVISION.md" (TEAM_DIVISION.md) for team members and their responsibilities.

---

Computer Vision & Pattern Recognition Project