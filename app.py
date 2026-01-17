import streamlit as st
import sklearn
from xgboost import XGBClassifier
import yfinance as yf
import ta
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timedelta

st.set_page_config(page_title="SPY Decision Map", layout="wide")

# --- SIDEBAR CONTROLS ---
st.sidebar.title("Model Settings")
# Date selector for backtesting
selected_date = st.sidebar.date_input("Select Analysis Date", datetime.now() - timedelta(days=1))
st.sidebar.info("Note: 5m data is limited to the last 60 days.")

@st.cache_data(ttl=3600)
def load_historical_data(date_obj):
    # Calculate a window around the selected date to ensure we have "Yesterday" for levels
    start_date = date_obj - timedelta(days=5)
    end_date = date_obj + timedelta(days=1)
    
    df = yf.download("SPY", start=start_date, end=end_date, interval="5m", auto_adjust=True)
    if not df.empty:
        df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
        df.index = df.index.tz_convert('US/Eastern')
    return df

def get_levels_for_date(df, target_date):
    # Filter for the day strictly BEFORE our target date
    all_days = df.index.normalize().unique()
    target_dt = pd.Timestamp(target_date).tz_localize('US/Eastern')
    
    # Find the last trading day before our target
    prev_days = [d for d in all_days if d < target_dt]
    if not prev_days: return None, None
    
    prev_day_data = df[df.index.normalize() == prev_days[-1]]
    return prev_day_data['High'].max(), prev_day_data['Low'].min()

# ... (Keep run_informed_model logic same)

def run_informed_model(df):
    df['RSI'] = ta.momentum.rsi(df.Close, window=14)
    df['ATR'] = ta.volatility.average_true_range(df.High, df.Low, df.Close, window=14)
    df['Target'] = (df['Close'].shift(-12) > df['Close']).astype(int)
    train_df = df.dropna()
    
    X = train_df[['RSI', 'ATR']]
    y = train_df['Target']
    model = XGBClassifier(n_estimators=50, max_depth=3, use_label_encoder=False, eval_metric='logloss')
    model.fit(X, y)
    
    # Return the last valid probability from the selected day
    latest_x = df[['RSI', 'ATR']].tail(1)
    prob = model.predict_proba(latest_x)[0][1]
    return prob, df['ATR'].iloc[-1]

st.title(f"🎯 SPY Analysis: {selected_date}")

try:
    full_data = load_historical_data(selected_date)
    # Filter to only show the selected day on the chart
    target_ts = pd.Timestamp(selected_date).tz_localize('US/Eastern')
    day_data = full_data[full_data.index.normalize() == target_ts]
    
    if day_data.empty:
        st.warning("No trading data found for this date (Weekend or Holiday).")
    else:
        y_high, y_low = get_levels_for_date(full_data, selected_date)
        confidence, current_atr = run_informed_model(day_data)
        
        c1, c2 = st.columns(2)
        c1.metric("End-of-Day Confidence", f"{confidence:.1%}")
        
        # Visualize the day
        fig = go.Figure(data=[go.Candlestick(
            x=day_data.index,
            open=day_data['Open'], high=day_data['High'],
            low=day_data['Low'], close=day_data['Close']
        )])

        if y_high and y_low:
            fig.add_hline(y=y_high, line_dash="dash", line_color="orange", annotation_text="Prev High")
            fig.add_hline(y=y_low, line_dash="dash", line_color="orange", annotation_text="Prev Low")
            # Force scale to show levels
            fig.update_yaxes(range=[min(day_data['Low'].min(), y_low) * 0.998, 
                                    max(day_data['High'].max(), y_high) * 1.002])

        fig.update_xaxes(rangebreaks=[dict(bounds=[16, 9.5], pattern="hour")])
        fig.update_layout(template="plotly_dark", xaxis_rangeslider_visible=False, height=750)
        st.plotly_chart(fig, use_container_width=True)

except Exception as e:
    st.error(f"Error loading date: {e}")