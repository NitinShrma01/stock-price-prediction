import yfinance as yf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import datetime
import sys
import warnings
warnings.filterwarnings('ignore')

# Function to fetch stock data
def fetch_stock_data(ticker, start_date, end_date):
    try:
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        return data
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None

# Function to preprocess data
def preprocess_data(data):
    data = data[['Close']].copy()
    data['Date'] = data.index
    data['Date'] = pd.to_datetime(data['Date'])
    data['Date'] = data['Date'].map(datetime.datetime.toordinal)
    return data

# Function to train and predict
def train_and_predict(ticker, data):
    try:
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
        rmse = mse ** 0.5
        
        # Predict next day
        next_date = datetime.datetime.now() + datetime.timedelta(days=1)
        next_ordinal = next_date.toordinal()
        next_price = float(model.predict([[next_ordinal]])[0])
        
        # Display results
        print(f"\n{'='*60}")
        print(f"Stock: {ticker}")
        print(f"{'='*60}")
        print(f"Mean Squared Error: {mse:.2f}")
        print(f"Root Mean Squared Error: {rmse:.2f}")
        print(f"Predicted closing price for {next_date.strftime('%Y-%m-%d')}: ${next_price:.2f}")
        print(f"{'='*60}\n")
        
        return True
    except Exception as e:
        print(f"Error in prediction: {e}")
        return False

# Main function
def main():
    print("\n" + "="*60)
    print("STOCK PRICE PREDICTION SYSTEM")
    print("="*60)
    print("Enter stock tickers to get predictions")
    print("Type 'quit' or 'exit' to stop\n")
    
    while True:
        try:
            ticker = input("Enter stock ticker (e.g., AAPL, MSFT, TATASTEEL.NS): ").strip().upper()
            
            if ticker in ['QUIT', 'EXIT', 'Q']:
                print("\nThank you for using Stock Predictor. Goodbye!")
                sys.exit(0)
            
            if not ticker:
                print("Please enter a valid ticker symbol.\n")
                continue
            
            print(f"\nFetching data for {ticker}...")
            sys.stdout.flush()
            
            start_date = "2020-01-01"
            end_date = datetime.datetime.now().strftime("%Y-%m-%d")
            
            data = fetch_stock_data(ticker, start_date, end_date)
            if data is None or data.empty:
                print(f"No data found for ticker: {ticker}\n")
                continue
            
            processed_data = preprocess_data(data)
            train_and_predict(ticker, processed_data)
            sys.stdout.flush()
            
        except KeyboardInterrupt:
            print("\n\nProgram interrupted. Goodbye!")
            sys.exit(0)
        except Exception as e:
            print(f"An error occurred: {e}\n")
            continue

if __name__ == "__main__":
    main()
