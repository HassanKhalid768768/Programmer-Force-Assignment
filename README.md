# Programmer Force Assignment

This repository contains two machine learning projects developed as part of the Programmer Force Assignment.

## 📁 Project Structure

```
Programmer-Force-Assignment/
├── facial-feature-detector/     # AI-powered facial feature analysis system
├── stock-predictor/            # LSTM-based stock price prediction system
└── README.md                   # This file
```

## 🎯 Project Overview

### 1. Facial Feature Detector
An advanced computer vision system that performs multi-class classification on human faces to detect:
- **Gender Classification** (Male/Female)
- **Glasses Detection** (With/Without glasses)
- **Shirt Color Classification** (Black, Blue, Green, Red, White)

#### Key Features:
- **Deep Learning Architecture**: Built on ResNet18 pre-trained models
- **Multi-Modal Analysis**: Simultaneous prediction of multiple facial and clothing attributes
- **Real-time Processing**: Optimized for single image inference
- **Robust Pipeline**: End-to-end solution from image preprocessing to prediction output

#### Technical Stack:
- **Framework**: PyTorch
- **Architecture**: ResNet18 (modified for each classification task)
- **Image Processing**: PIL, torchvision transforms
- **Input Format**: RGB images (224x224 pixels)

#### Project Contents:
```
facial-feature-detector/
├── models/                     # Pre-trained model files (.pth)
│   ├── gender_classifier.pth
│   ├── glasses_classifier.pth
│   └── shirt_color_classifier.pth
├── notebooks/                  # Python scripts and Jupyter notebooks
│   ├── demo_one.py            # Single image prediction demo
│   ├── demo_all.py            # Batch processing demo
│   └── *.ipynb               # Training notebooks
├── test_images/               # Sample test images
├── scripts/                   # Utility scripts
├── presentation/             # Project presentation materials
└── README.md
```

### 2. Stock Predictor
A sophisticated financial forecasting system that predicts future stock prices using deep learning techniques, specifically designed for Lucky Cement (LUCK.KA) from the Pakistan Stock Exchange.

#### Key Features:
- **LSTM Neural Networks**: Time series forecasting using Long Short-Term Memory networks
- **Investment Simulation**: ROI calculation for PKR 10,000 investment scenarios
- **Multi-Horizon Predictions**: Forecasts for 3, 6, and 12 months ahead
- **Comprehensive Analysis**: OHLC data processing with technical indicators
- **Performance Metrics**: MAE, RMSE, and R² score evaluation

#### Technical Stack:
- **Framework**: PyTorch
- **Architecture**: LSTM (Long Short-Term Memory)
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, mplfinance (candlestick charts)
- **Data Source**: Yahoo Finance (yfinance)

#### Project Contents:
```
stock-predictor/
├── Model/                     # Trained LSTM model
│   └── stock_lstm.pth
├── data/                      # Historical stock data
│   └── luckycement_ohlc.csv
├── Presentation/              # Project presentation materials
├── psx_stock_prediction_luck.ipynb  # Main analysis notebook
└── README.txt
```

#### Model Performance:
- **Mean Absolute Error (MAE)**: 69.34
- **Root Mean Squared Error (RMSE)**: 174.06
- **R-squared Score**: 0.8545
- **Training Data**: 4+ years of historical stock data

## 🚀 Getting Started

### Prerequisites
- Python 3.7+ (3.8+ recommended for stock predictor)
- pip package manager

### Installation

1. **Clone/Download the repository**
   ```bash
   cd "C:\Users\hassa\Downloads\Programmer Force Assignment\Programmer-Force-Assignment"
   ```

2. **Install dependencies for Facial Feature Detector**
   ```bash
   pip install torch torchvision pillow
   ```

3. **Install dependencies for Stock Predictor**
   ```bash
   pip install pandas numpy matplotlib torch scikit-learn yfinance mplfinance jupyter
   ```

### Quick Start

#### Facial Feature Detector
```bash
# Navigate to the facial feature detector
cd facial-feature-detector/notebooks

# Run single image prediction
python demo_one.py

# Expected output:
# ✅ Prediction for 'test.jpg':
#    ➤ Gender       : Male
#    ➤ Glasses      : No Glasses
#    ➤ Shirt Color  : Blue
```

#### Stock Predictor
```bash
# Navigate to stock predictor
cd stock-predictor

# Launch Jupyter notebook
jupyter notebook psx_stock_prediction_luck.ipynb

# Run all cells to see:
# - Candlestick charts
# - LSTM training process
# - Price predictions for future dates
# - Investment return calculations
# - Error analysis plots
```

## 📊 Use Cases

### Facial Feature Detector
- **Security Systems**: Automated person identification and attribute logging
- **Retail Analytics**: Customer demographic analysis
- **Fashion Industry**: Automated clothing color detection and cataloging
- **Healthcare**: Patient attribute documentation
- **Social Media**: Automated photo tagging and content analysis

### Stock Predictor
- **Investment Planning**: Future price forecasting for investment decisions
- **Portfolio Management**: Risk assessment and return estimation
- **Financial Analysis**: Market trend analysis and prediction
- **Algorithmic Trading**: Automated trading signal generation
- **Research**: Academic studies on market behavior and prediction accuracy

## 🔧 Technical Details

### Facial Feature Detector Architecture
- **Base Model**: ResNet18 (pre-trained on ImageNet)
- **Modification**: Custom fully connected layers for each classification task
- **Input Processing**: 224x224 RGB images with normalization
- **Output**: Multi-class predictions with confidence scores

### Stock Predictor Architecture
- **Model Type**: LSTM (Long Short-Term Memory)
- **Input Features**: OHLC prices, volume, technical indicators
- **Sequence Length**: Configurable time window for prediction
- **Output**: Future price predictions with confidence intervals

## 📈 Results and Performance

### Facial Feature Detector
- **Real-time Performance**: < 100ms per image on CPU
- **Accuracy**: High accuracy across all three classification tasks
- **Robustness**: Works with various lighting conditions and image qualities

### Stock Predictor
- **Prediction Accuracy**: R² = 0.8545 (85.45% variance explained)
- **Investment Simulation**: ROI calculations for multiple time horizons
- **Target Dates**: 
  - September 1, 2025
  - December 1, 2025
  - June 1, 2026

## 🎥 Presentations

Both projects include comprehensive presentation materials:
- **PowerPoint Presentations**: Detailed technical explanations
- **Video Demonstrations**: Complete walkthrough of functionality
- **Located in**: `*/presentation/` folders

## 👨‍💻 Author

**Muhammad Hassan Khalid**
- Institution: FAST NUCES Lahore
- Email: hassanjack01@gmail.com

## 📝 License

This project is developed for educational purposes as part of the Programmer Force Assignment.