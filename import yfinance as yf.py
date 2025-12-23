import yfinance as yf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import datetime

# Function to fetch stock data
def fetch_stock_data(ticker, start_date, end_date):
    data = yf.download(ticker, start=start_date, end=end_date)
    return data

# Function to preprocess data
def preprocess_data(data):
    data = data[['Close']]  # Use closing prices
    data['Date'] = data.index
    data['Date'] = pd.to_datetime(data['Date'])
    data['Date'] = data['Date'].map(datetime.datetime.toordinal)  # Convert date to ordinal for regression
    return data

# Function to train and predict
def train_and_predict(data):
    X = data[['Date']]
    y = data['Close']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Evaluate
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    print(f"Mean Squared Error: {mse}")
    
    # Predict next day (assuming today + 1)
    next_date = datetime.datetime.now() + datetime.timedelta(days=1)
    next_ordinal = next_date.toordinal()
    next_price = model.predict([[next_ordinal]])[0]
    print(f"Predicted closing price for {next_date.strftime('%Y-%m-%d')}: ${next_price:.2f}")
    
    # Plot (optional)
    plt.scatter(X_test, y_test, color='blue', label='Actual')
    plt.scatter(X_test, predictions, color='red', label='Predicted')
    plt.xlabel('Date (Ordinal)')
    plt.ylabel('Closing Price')
    plt.legend()
    plt.show()

# Main function
def main():
    ticker = input("Enter stock ticker (e.g., AAPL): ").upper()
    start_date = "2020-01-01"
    end_date = datetime.datetime.now().strftime("%Y-%m-%d")
    
    data = fetch_stock_data(ticker, start_date, end_date)
    if data.empty:
        print("No data found for the ticker.")
        return
    
    processed_data = preprocess_data(data)
    train_and_predict(processed_data)

if __name__ == "__main__":
    main()