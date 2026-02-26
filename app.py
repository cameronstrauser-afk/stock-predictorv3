import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from textblob import TextBlob
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

st.set_page_config(page_title="AI Quant Trading System", layout="wide")

st.title("🚀 AI Quant Trading Platform")

# ------------------------
# SESSION STATE
# ------------------------
if "portfolio" not in st.session_state:
    st.session_state.portfolio = {}

# ------------------------
# INPUT
# ------------------------
ticker = st.sidebar.text_input("Ticker", "AAPL")
period = st.sidebar.selectbox("Period", ["6mo", "1y", "2y"])

df = yf.download(ticker, period=period)

if df.empty:
    st.stop()

# ------------------------
# FEATURE ENGINEERING
# ------------------------
df["Returns"] = df["Close"].pct_change()
df["MA20"] = df["Close"].rolling(20).mean()
df["Volatility"] = df["Returns"].rolling(20).std()
df = df.dropna()

# ------------------------
# MARKET REGIME DETECTION
# ------------------------
kmeans = KMeans(n_clusters=2)
df["Regime"] = kmeans.fit_predict(df[["Returns", "Volatility"]])

# ------------------------
# SENTIMENT ANALYSIS
# ------------------------
sentiment_score = 0
try:
    news = yf.Ticker(ticker).news
    for article in news[:5]:
        analysis = TextBlob(article["title"])
        sentiment_score += analysis.sentiment.polarity
    sentiment_score /= 5
except:
    sentiment_score = 0

df["Sentiment"] = sentiment_score

# ------------------------
# TARGET
# ------------------------
df["Target"] = np.where(df["Returns"].shift(-1) > 0, 1, 0)

features = ["MA20", "Volatility", "Regime", "Sentiment"]
X = df[features]
y = df["Target"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------
# LOGISTIC MODEL
# ------------------------
log_model = LogisticRegression()
log_model.fit(X_scaled[:-1], y[:-1])
log_pred = log_model.predict_proba(X_scaled[-1].reshape(1, -1))[0][1]

# ------------------------
# XGBOOST MODEL
# ------------------------
xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(X_scaled[:-1], y[:-1])
xgb_pred = xgb_model.predict_proba(X_scaled[-1].reshape(1, -1))[0][1]

# ------------------------
# LSTM MODEL
# ------------------------
def create_lstm(data):
    X_lstm, y_lstm = [], []
    for i in range(20, len(data)-1):
        X_lstm.append(data[i-20:i])
        y_lstm.append(y.iloc[i])
    return np.array(X_lstm), np.array(y_lstm)

X_lstm, y_lstm = create_lstm(X_scaled)

model = Sequential([
    LSTM(32, return_sequences=False, input_shape=(20, X_scaled.shape[1])),
    Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy")
model.fit(X_lstm, y_lstm, epochs=3, verbose=0)

lstm_pred = model.predict(X_lstm[-1].reshape(1,20,X_scaled.shape[1]))[0][0]

# ------------------------
# ENSEMBLE
# ------------------------
final_prob = (log_pred + xgb_pred + lstm_pred) / 3

if final_prob > 0.6:
    signal = "🟢 BUY"
elif final_prob < 0.4:
    signal = "🔴 SELL"
else:
    signal = "🟡 HOLD"

# ------------------------
# REAL-TIME PRICE
# ------------------------
live_price = yf.Ticker(ticker).history(period="1d", interval="1m")["Close"].iloc[-1]

# ------------------------
# AUTO PORTFOLIO ALLOCATION
# ------------------------
risk_level = st.sidebar.slider("Risk Level", 1, 10, 5)

position_size = final_prob * risk_level * 100

# ------------------------
# RISK MANAGEMENT
# ------------------------
stop_loss = live_price * (1 - 0.02)
take_profit = live_price * (1 + 0.04)

# ------------------------
# DISPLAY
# ------------------------
col1, col2, col3 = st.columns(3)

col1.metric("Live Price", f"${round(live_price,2)}")
col2.metric("Signal", signal)
col3.metric("Confidence", f"{round(final_prob*100,2)}%")

st.write(f"Suggested Position Size: ${round(position_size,2)}")
st.write(f"Stop Loss: ${round(stop_loss,2)}")
st.write(f"Take Profit: ${round(take_profit,2)}")

# ------------------------
# BACKTEST
# ------------------------
df["Strategy"] = df["Returns"] * np.where(
    (log_model.predict(X_scaled) +
     xgb_model.predict(X_scaled)) > 1, 1, -1
)

df["Cumulative Market"] = (1 + df["Returns"]).cumprod()
df["Cumulative Strategy"] = (1 + df["Strategy"]).cumprod()

fig = go.Figure()
fig.add_trace(go.Scatter(x=df.index, y=df["Cumulative Market"], name="Market"))
fig.add_trace(go.Scatter(x=df.index, y=df["Cumulative Strategy"], name="Strategy"))
fig.update_layout(template="plotly_dark")
st.plotly_chart(fig, use_container_width=True)
