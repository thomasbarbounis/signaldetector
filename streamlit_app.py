import streamlit as st
import yfinance as yf
import ta  # The alternative library
import pandas as pd
from xgboost import XGBClassifier
import plotly.graph_objects as go

# 1. Reliable Data Loader
@st.cache_data(ttl=3600)
def load_market_data():
    df = yf.download("SPY", period="60d", interval="5m", auto_adjust=True)
    df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    return df

# 2. Updated Model using 'ta' library
def run_informed_model(df):
    # 'ta' library syntax is slightly different
    df['RSI'] = ta.momentum.rsi(df.Close, window=14)
    df['ATR'] = ta.volatility.average_true_range(df.High, df.Low, df.Close, window=14)
    
    df['Target'] = (df['Close'].shift(-12) > df['Close']).astype(int)
    train_df = df.dropna().tail(500) 
    
    X = train_df[['RSI', 'ATR']]
    y = train_df['Target']
    
    model = XGBClassifier(n_estimators=50, max_depth=3)
    model.fit(X, y)
    
    latest_x = df[['RSI', 'ATR']].tail(1)
    prob = model.predict_proba(latest_x)[0][1]
    return prob, df['ATR'].iloc[-1]

# 3. Standard UI (Same as before)
st.title("🎯 SPY Informed Decision Map")
try:
    data = load_market_data()
    confidence, current_atr = run_informed_model(data)
    
    c1, c2 = st.columns(2)
    c1.metric("Model Confidence", f"{confidence:.1%}")
    if confidence > 0.70:
        c2.success("HIGH PROBABILITY SETUP")
    else:
        c2.warning("LOW PROBABILITY - STAND ASIDE")

    fig = go.Figure(data=[go.Candlestick(x=data.index[-50:], 
                    open=data['Open'][-50:], high=data['High'][-50:], 
                    low=data['Low'][-50:], close=data['Close'][-50:])])

    if confidence > 0.70:
        last_price = data['Close'].iloc[-1]
        fig.add_hline(y=last_price - (current_atr * 1.5), line_color="cyan", annotation_text="ENTRY")
        fig.add_hline(y=last_price + (current_atr * 2.5), line_color="green", annotation_text="TARGET")

    fig.update_layout(template="plotly_dark", xaxis_rangeslider_visible=False, height=600)
    st.plotly_chart(fig, use_container_width=True)
except Exception as e:
    st.error(f"Error: {e}")