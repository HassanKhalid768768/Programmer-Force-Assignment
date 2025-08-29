PSX Stock Price Prediction - Lucky Cement (LUCK.KA)

This project predicts future stock prices of Lucky Cement (LUCK.KA) from the Pakistan Stock Exchange using LSTM (Long Short-Term Memory) networks. It also estimates the return on a PKR 10,000 investment made on 1st June 2025, predicting its value on 3 future dates.

Project Structure:

- notebooks/
  - lstm_stock_predictor.ipynb (Main notebook)
- data/
  - luckycement_ohlc.csv (Stock OHLC data)
- Model/
  - lstm_luckycement.pth (Trained model)
- README.txt

How to Run:

1. Open your terminal or command prompt.
2. Navigate to the folder where the project is located.
3. Make sure Python 3.8 or later is installed.
4. Manually install the required Python packages using the following command:

   pip install pandas numpy matplotlib torch scikit-learn yfinance mplfinance

5. Open the Jupyter Notebook:

   jupyter notebook notebooks/lstm_stock_predictor.ipynb

6. Run the notebook step-by-step. It will:
   - Display candlestick charts
   - Train the LSTM model
   - Predict prices for 1st September 2025, 1st December 2025, and 1st June 2026
   - Calculate potential returns on an investment of PKR 10,000 made on 1st June 2025
   - Plot the error graph
   - Save the model in the Model folder

Predictions Are Made For:
- 1st September 2025
- 1st December 2025
- 1st June 2026

Model Used:
- LSTM Neural Network trained on more than 4 years of stock data

Error Metrics (on test set):
- Mean Absolute Error (MAE): 69.34
- Root Mean Squared Error (RMSE): 174.06
- R-squared Score: 0.8545

Notes:
- Make sure the luckycement_ohlc.csv file in the data folder is cleaned and properly formatted.
- The LSTM model is saved as lstm_luckycement.pth in the Model folder.
- The project includes investment simulation and price prediction using deep learning.

Created by: Muhammad Hassan Khalid
FAST NUCES Lahore - Final Year Project
Email: hassanjack01@gmail.com
