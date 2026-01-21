# ================================
# IMPORT LIBRARIES
# ================================
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ================================
# CONFIGURATION
# ================================
COMPANY = "AAPL"          # Change company symbol here
DATA_PERIOD = "2y"        # Last 2 years
INTERVAL = "1d"           # Daily data


# ================================
# STEP 1: FETCH STOCK DATA
# ================================
print("Fetching stock data...")

data = yf.download(COMPANY, period=DATA_PERIOD, interval=INTERVAL)

if data.empty:
    raise ValueError("No data fetched. Check the stock symbol.")

print("Data fetched successfully.")


# ================================
# STEP 2: FEATURE ENGINEERING
# ================================
# Technical Indicators
data['Return'] = data['Close'].pct_change()

data['SMA_10'] = data['Close'].rolling(window=10).mean()
data['SMA_20'] = data['Close'].rolling(window=20).mean()

data['EMA_10'] = data['Close'].ewm(span=10, adjust=False).mean()

# RSI Calculation
delta = data['Close'].diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = -delta.clip(upper=0).rolling(14).mean()
rs = gain / loss
data['RSI'] = 100 - (100 / (1 + rs))

# Target: NEXT DAY closing price
data['Target'] = data['Close'].shift(-1)

data.dropna(inplace=True)


# ================================
# STEP 3: DEFINE FEATURES & TARGET
# ================================
FEATURES = [
    'Close',
    'Volume',
    'SMA_10',
    'SMA_20',
    'EMA_10',
    'RSI'
]

X = data[FEATURES]
y = data['Target']


# ================================
# STEP 4: TRAIN-TEST SPLIT
# Time-series split (NO SHUFFLING)
# ================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)


# ================================
# STEP 5: MODEL TRAINING
# ================================
# Linear Regression is used as a baseline model
# for interpretability and simplicity.

model = LinearRegression()
model.fit(X_train, y_train)

print("Model training completed.")


# ================================
# STEP 6: MODEL EVALUATION
# ================================
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("\nModel Evaluation:")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")


# ================================
# STEP 7: NEXT DAY PRICE PREDICTION
# ================================
# ================================
# STEP 7: NEXT DAY PRICE PREDICTION
# ================================
last_close = float(data['Close'].iloc[-1])

# Create latest feature set
latest_features = data[FEATURES].iloc[-1:].values

# Predict next day price
next_day_price = float(model.predict(latest_features)[0])

print("\n==============================")
print(f"Company: {COMPANY}")
print(f"Last Closing Price: {last_close:.2f}")
print(f"Predicted Next Day Price: {next_day_price:.2f}")
print("==============================\n")



# ================================
# STEP 8: VISUALIZATION
# ================================
plt.figure(figsize=(12, 5))
plt.plot(y_test.values, label="Actual Price")
plt.plot(predictions, label="Predicted Price")
plt.title(f"Next-Day Stock Price Prediction ({COMPANY})")
plt.xlabel("Days")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
