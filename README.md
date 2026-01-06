# Music Mood Classifier

A PyTorch-based neural network that classifies songs into four mood categories based on audio features from Spotify.

## Overview

This project explores the relationship between audio characteristics and emotional perception in music. Using the Moodify dataset from Kaggle with 278,000+ songs, I built a classification model that achieves **90.7% accuracy** in predicting mood categories.

## Features

- **Audio Feature Engineering**: Processes 9 key audio features (danceability, energy, valence, acousticness, speechiness, instrumentalness, liveness, tempo, loudness)
- **Deep Learning Architecture**: Custom PyTorch neural network with batch normalization and dropout regularization
- **Training Pipeline**: Implements Adam optimizer, cross-entropy loss, and training/validation split
- **Performance Evaluation**: Comprehensive metrics including accuracy, confusion matrix, and per-class performance

## Dataset

- **Source**: [Moodify Dataset on Kaggle](https://www.kaggle.com/datasets/abdullahorzan/moodify-dataset)
- **Size**: 278,000+ songs
- **Features Used**: 9 audio characteristics from Spotify's API
- **Target Classes**: 4 mood categories
  - Happy
  - Sad
  - Energetic
  - Calm

## Model Architecture

```
Input Layer (9 features)
    ↓
Hidden Layer 1 (256 neurons, ReLU, BatchNorm, Dropout 0.3)
    ↓
Hidden Layer 2 (128 neurons, ReLU, BatchNorm, Dropout 0.3)
    ↓
Hidden Layer 3 (64 neurons, ReLU, BatchNorm, Dropout 0.2)
    ↓
Output Layer (4 classes)
```

## Results

- **Test Accuracy**: 90.7%
- **Optimizer**: Adam (lr=0.001)
- **Loss Function**: Cross-Entropy
- **Training**: 50 epochs with 80/20 train-validation split

## Technologies

- **Python 3.x**
- **PyTorch** - Deep learning framework
- **Pandas & NumPy** - Data manipulation
- **scikit-learn** - Data preprocessing and evaluation


## Key Implementation Details

- **Feature Scaling**: StandardScaler normalization for improved convergence
- **Class Balancing**: Handled imbalanced dataset through proper train-test splitting
- **Regularization**: Batch normalization + dropout to prevent overfitting
- **Model Persistence**: Saved trained model weights as `.pth` file for inference



## Limitations & Deployment Considerations

- **Spotify API Restrictions**: As of 2024, Spotify has heavily restricted access to their audio features API. Real-time deployment would require one of these alternatives:
  - Using **Librosa** to extract similar features (tempo, spectral characteristics, MFCCs) from uploaded audio files
  - Training on a different dataset with accessible audio files (e.g., Free Music Archive)
  - Creating a demo interface with manual feature input for demonstration purposes
  
- Model trained on Spotify's derived audio features rather than raw audio waveforms
- Mood classification is subjective and dataset labels may not align with all listeners' perceptions

## Author

Brahmee Adhikari - [GitHub](https://github.com/brahmee07) | [Email](mailto:brahmee007@gmail.com)

## Acknowledgments

- Dataset: [Moodify Dataset by Abdullah Orzan on Kaggle](https://www.kaggle.com/datasets/abdullahorzan/moodify-dataset)
- Inspiration: Exploring the intersection of music psychology and machine learning
