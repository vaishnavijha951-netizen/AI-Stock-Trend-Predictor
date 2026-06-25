import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page config
st.set_page_config(page_title="AI Stock Trend Predictor", layout="wide", page_icon=":material/trending_up:")

# =====================================================================
# UI / SETTINGS
# =====================================================================
st.title(":material/trending_up: AI Stock Trend Predictor")
st.markdown("""
Welcome! This app uses Artificial Intelligence to forecast the short-term direction of a stock. 
It acts like a smart assistant that looks at how the stock compares to the overall market, panic levels (fear index), past price trends, and trading volume to help you make more informed decisions.
""")

with st.expander(":material/school: New to stocks? Quick Guide for Beginners"):
    st.markdown("""
    **Think of this AI as a weather forecaster for stocks.** It looks at different clues to guess if the stock's price will be sunny (going up) or stormy (going down) over the next few days.

    **Here are the main clues the AI looks at:**
    *   **:material/speed: Stock Momentum (RSI):** Think of this like a car's speedometer. If it goes over 70, the stock is driving too fast ("Overbought") and might need to slow down (price drops). If it drops under 30, it's going too slow ("Oversold") and might speed up soon (price rises).
    *   **:material/mood_bad: Market Fear (VIX):** This measures how panicked all the investors in the world are. High fear usually means the overall stock market is dropping, while low fear means people are relaxed.
    *   **:material/timeline: Moving Averages (SMA):** This smooths out the stock's bumpy, jagged daily price changes to show the general direction it's heading, like looking at a long trail of footprints instead of every single step.
    *   **:material/waves: Trading Volume Surge:** This measures how many shares are being bought and sold. A sudden huge jump in volume is like a giant wave—it means something important is happening and a big price move might be starting!
    """)

st.sidebar.header(":material/settings: Your Settings")
STOCK_TICKER = st.sidebar.text_input("Stock Symbol (e.g. NVDA, AAPL)", value="NVDA").upper()
MARKET_TICKER = st.sidebar.text_input("General Market Symbol (e.g. SPY)", value="SPY").upper()
FEAR_TICKER = st.sidebar.text_input("Market Fear/Panic Symbol (e.g. ^VIX)", value="^VIX").upper()

col1, col2 = st.sidebar.columns(2)
with col1:
    START_DATE = st.date_input("Start Date", value=datetime.date(2019, 1, 1))
with col2:
    END_DATE = st.date_input("End Date", value=datetime.date.today())

HORIZON = st.sidebar.number_input("How many days to predict into the future?", value=5, min_value=1, max_value=60)
TOP_PERC = st.sidebar.slider("AI Strictness (Lower % = Picky AI, Safer trades)", min_value=1, max_value=100, value=15) / 100.0

# User friendly names for features
feature_names = {
    'Relative_Strength': 'Strength vs Overall Market',
    'VIX_Level': 'Current Market Fear (VIX)',
    'VIX_Return_5d': 'Change in Fear (Last 5 Days)',
    'Dist_SMA5': 'Distance from 5-Day Average',
    'Dist_SMA20': 'Distance from 20-Day Average',
    'Dist_SMA100': 'Distance from 100-Day Average',
    'Vol_Expansion_5d': 'Recent Trading Volume Surge',
    'RSI': 'Stock Momentum (RSI)',
    'MACD': 'Trend Direction (MACD)',
    'Ret_1d': '1-Day Price Momentum',
    'Ret_3d': '3-Day Price Momentum',
    'BB_Pos': 'Bollinger Band Position (Squeeze)',
    'RSI_Lag1': 'Yesterday\'s Momentum (RSI)',
    'MACD_Lag1': 'Yesterday\'s Trend (MACD)'
}

if st.sidebar.button("Analyze and Predict", icon=":material/rocket_launch:", type="primary"):
    with st.spinner(f"The AI is gathering data for {STOCK_TICKER} and studying past patterns..."):
        
        # =====================================================================
        # DATA RETRIEVAL
        # =====================================================================
        try:
            stock = yf.download(STOCK_TICKER, start=START_DATE, end=END_DATE, progress=False)
            market = yf.download(MARKET_TICKER, start=START_DATE, end=END_DATE, progress=False)
            vix = yf.download(FEAR_TICKER, start=START_DATE, end=END_DATE, progress=False)
            
            if stock.empty or market.empty or vix.empty:
                st.error("Error: Could not retrieve data. Please check the symbols or date range.")
                st.stop()
                
            # Flatten multi-index columns if present (yfinance latest versions behavior)
            for df_temp in [stock, market, vix]:
                if isinstance(df_temp.columns, pd.MultiIndex):
                    # We just take the first level
                    df_temp.columns = df_temp.columns.get_level_values(0)

            df = pd.DataFrame(index=stock.index)
            df['Stock_Close'] = stock['Close']
            df['Stock_Vol'] = stock['Volume']
            df['Market_Close'] = market['Close']
            df['VIX_Close'] = vix['Close']
            df = df.dropna()

            # =====================================================================
            # FEATURE ENGINEERING
            # =====================================================================
            df['Stock_Log_Ret_5d'] = np.log(df['Stock_Close'] / df['Stock_Close'].shift(5))
            df['Market_Log_Ret_5d'] = np.log(df['Market_Close'] / df['Market_Close'].shift(5))
            df['Relative_Strength'] = df['Stock_Log_Ret_5d'] - df['Market_Log_Ret_5d']

            df['VIX_Level'] = df['VIX_Close']
            df['VIX_Return_5d'] = np.log(df['VIX_Close'] / df['VIX_Close'].shift(5))

            df['Dist_SMA5'] = (df['Stock_Close'] / df['Stock_Close'].rolling(window=5).mean()) - 1
            df['Dist_SMA20'] = (df['Stock_Close'] / df['Stock_Close'].rolling(window=20).mean()) - 1
            df['Dist_SMA100'] = (df['Stock_Close'] / df['Stock_Close'].rolling(window=100).mean()) - 1

            df['Vol_Expansion_5d'] = df['Stock_Vol'] / df['Stock_Vol'].rolling(window=5).mean()

            # RSI
            delta = df['Stock_Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['RSI'] = 100 - (100 / (1 + rs))

            # MACD
            ema12 = df['Stock_Close'].ewm(span=12, adjust=False).mean()
            ema26 = df['Stock_Close'].ewm(span=26, adjust=False).mean()
            df['MACD'] = ema12 - ema26

            # Short term momentum (1-day and 3-day returns)
            df['Ret_1d'] = df['Stock_Close'].pct_change(1)
            df['Ret_3d'] = df['Stock_Close'].pct_change(3)

            # Bollinger Bands %B (Where price is relative to the bands)
            sma20 = df['Stock_Close'].rolling(window=20).mean()
            std20 = df['Stock_Close'].rolling(window=20).std()
            upper_band = sma20 + (std20 * 2)
            lower_band = sma20 - (std20 * 2)
            df['BB_Pos'] = (df['Stock_Close'] - lower_band) / (upper_band - lower_band)

            # Trajectory features (what happened yesterday)
            df['RSI_Lag1'] = df['RSI'].shift(1)
            df['MACD_Lag1'] = df['MACD'].shift(1)

            df = df.dropna()

            # =====================================================================
            # TARGET & TIME SPLIT
            # =====================================================================
            df['Target'] = (df['Stock_Close'].shift(-HORIZON) > df['Stock_Close']).astype(int)

            unseen_features_raw = df.tail(HORIZON)
            df_model = df.iloc[:-HORIZON].copy()

            features = [
                'Relative_Strength', 'VIX_Level', 'VIX_Return_5d',
                'Dist_SMA5', 'Dist_SMA20', 'Dist_SMA100', 'Vol_Expansion_5d', 'RSI',
                'MACD', 'Ret_1d', 'Ret_3d', 'BB_Pos', 'RSI_Lag1', 'MACD_Lag1'
            ]

            X = df_model[features]
            y = df_model['Target']

            split_idx = int(len(X) * 0.85)
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # =====================================================================
            # MODEL TRAINING (UPGRADED TO RANDOM FOREST)
            # =====================================================================
            model = RandomForestClassifier(
                n_estimators=300,      
                max_depth=15,           
                min_samples_split=4,  
                random_state=42,
                class_weight="balanced"
            )
            model.fit(X_train_scaled, y_train)

            # =====================================================================
            # EVALUATION
            # =====================================================================
            y_pred = model.predict(X_test_scaled)
            base_accuracy = accuracy_score(y_test, y_pred) * 100

            y_pred_proba = model.predict_proba(X_test_scaled)
            confidence_scores = np.max(y_pred_proba, axis=1)

            if len(confidence_scores) > 0:
                conviction_threshold = np.percentile(confidence_scores, 100 - (TOP_PERC * 100))
            else:
                conviction_threshold = 0.50

            high_conv_indices = np.where(confidence_scores >= conviction_threshold)[0]
            high_conv_preds = y_pred[high_conv_indices]
            high_conv_targets = y_test.iloc[high_conv_indices].values

            if len(high_conv_preds) > 0:
                high_confidence_accuracy = accuracy_score(high_conv_targets, high_conv_preds) * 100
            else:
                high_confidence_accuracy = 0.0

            # =====================================================================
            # DASHBOARD RENDERING
            # =====================================================================
            
            st.divider()
            
            # 1. LIVE WEEKLY TREND FORECAST
            st.header(f":material/online_prediction: AI's Prediction for the Next {HORIZON} Trading Days")
            latest_indicators = unseen_features_raw[features].tail(1)
            latest_indicators_scaled = scaler.transform(latest_indicators)

            predicted_class = model.predict(latest_indicators_scaled)[0]
            probabilities = model.predict_proba(latest_indicators_scaled)[0]

            up_probability = probabilities[1] * 100
            down_probability = probabilities[0] * 100
            model_confidence = max(up_probability, down_probability)
            
            col_bias, col_conf, col_status = st.columns(3)
            
            with col_bias:
                if predicted_class == 1:
                    st.metric(label="Expected Direction", value="UP", delta="Trend is likely going Up")
                else:
                    st.metric(label="Expected Direction", value="DOWN", delta="-Trend is likely going Down")
                    
            with col_conf:
                st.metric(label="AI Confidence Level", value=f"{model_confidence:.2f}%")
                
            with col_status:
                if model_confidence >= conviction_threshold * 100:
                    st.success("Strong Signal (The AI is very confident right now)", icon=":material/whatshot:")
                else:
                    st.warning("Weak Signal (The AI suggests being careful or waiting)", icon=":material/warning:")
            
            st.progress(model_confidence / 100, text=f"How confident the AI is: {model_confidence:.1f}%")

            st.divider()

            # 2. HISTORICAL PERFORMANCE
            st.header(":material/bar_chart: How Accurate is the AI?")
            
            pcol1, pcol2, pcol3 = st.columns(3)
            with pcol1:
                st.metric("General Accuracy", f"{base_accuracy:.2f}%", help="How often the AI was right on ALL days.")
            with pcol2:
                delta_val = f"{high_confidence_accuracy - base_accuracy:.2f}% better!"
                st.metric(f"Accuracy on Strong Signals", f"{high_confidence_accuracy:.2f}%", delta=delta_val, help="How often the AI was right when it was very confident.")
            with pcol3:
                st.metric("How Often Strong Signals Happen", f"{len(high_conv_preds)} out of {len(y_test)} days", help="How many times the AI felt 'very confident'.")
                
            # 3. STOCK VISUALIZATION
            st.header(f":material/monitoring: {STOCK_TICKER} Price & Momentum Chart")
            
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                                vertical_spacing=0.1, 
                                row_heights=[0.7, 0.3])

            fig.add_trace(go.Scatter(x=stock.index, y=stock['Close'], name=f"{STOCK_TICKER} Price", line=dict(color='#1f77b4')), row=1, col=1)
            
            # SMA Overlays
            fig.add_trace(go.Scatter(x=stock.index, y=stock['Close'].rolling(20).mean(), name="Short-Term Avg (20-day)", line=dict(color='#ff7f0e', dash='dot')), row=1, col=1)
            fig.add_trace(go.Scatter(x=stock.index, y=stock['Close'].rolling(100).mean(), name="Long-Term Avg (100-day)", line=dict(color='#9467bd', dash='dot')), row=1, col=1)

            # RSI subplot
            fig.add_trace(go.Scatter(x=df.index, y=df['RSI'], name='Momentum (RSI)', line=dict(color='#2ca02c')), row=2, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1, annotation_text="Overbought (Careful)", annotation_position="bottom right")
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1, annotation_text="Oversold (Possible Buy)", annotation_position="top right")

            fig.update_layout(height=600, title_text=f"Looking at {STOCK_TICKER}'s Price Trends", template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

            # 4. COEFFICIENT ANALYSIS
            st.header(":material/search: What is the AI paying attention to?")
            weights = model.feature_importances_
            
            # Map features to friendly names
            friendly_features = [feature_names.get(f, f) for f in features]
            
            feat_df = pd.DataFrame({
                'Feature': friendly_features,
                'Weight': weights
            }).sort_values(by='Weight', ascending=True)
            
            fig_coef = go.Figure(go.Bar(
                x=feat_df['Weight'],
                y=feat_df['Feature'],
                orientation='h',
                marker_color='#2ca02c'
            ))
            fig_coef.update_layout(title="Importance of Different Factors (Random Forest)", height=400, template="plotly_white")
            st.plotly_chart(fig_coef, use_container_width=True)
            
            st.info("**Note:** Unlike the previous model, Random Forest scores how much each factor helps the AI make a decision. A longer bar means the AI relies on that clue much more heavily.", icon=":material/lightbulb:")
            
            # 5. SIMPLE ENGLISH INSIGHTS
            st.divider()
            st.header(":material/psychology: AI's Simple English Insights")
            
            current_rsi = latest_indicators['RSI'].values[0]
            current_macd = latest_indicators['MACD'].values[0]
            current_vix = latest_indicators['VIX_Level'].values[0]
            
            insights = []
            
            if predicted_class == 1:
                insights.append(f"**Overall Stance:** The AI leans towards {STOCK_TICKER} going **UP** over the next {HORIZON} days (Confidence: {model_confidence:.1f}%).")
            else:
                insights.append(f"**Overall Stance:** The AI leans towards {STOCK_TICKER} going **DOWN** over the next {HORIZON} days (Confidence: {model_confidence:.1f}%).")
                
            if current_rsi > 70:
                insights.append("**:material/speed: Speedometer (RSI):** The stock is driving very fast right now (Overbought). Buyers might be getting exhausted, which can sometimes lead to a price drop.")
            elif current_rsi < 30:
                insights.append("**:material/hourglass_bottom: Speedometer (RSI):** The stock has been heavily sold off (Oversold). It might be considered 'on sale' right now, and buyers could step back in soon.")
            else:
                insights.append(f"**:material/directions_car: Speedometer (RSI):** The stock is cruising at a normal, healthy speed (RSI is {current_rsi:.1f} out of 100).")

            if current_macd > 0:
                insights.append("**:material/trending_up: Short-Term Trend (MACD):** The recent trend is stronger than the older trend, meaning the stock has positive upward energy right now.")
            else:
                insights.append("**:material/trending_down: Short-Term Trend (MACD):** The recent trend is weaker than the older trend, showing that downward pressure is currently in control.")

            if current_vix > 25:
                insights.append("**:material/mood_bad: Market Mood (VIX):** The overall stock market is highly fearful and volatile right now. Expect bigger, choppier price swings.")
            elif current_vix < 15:
                insights.append("**:material/mood: Market Mood (VIX):** The overall market is very calm and relaxed. Investors are not currently worried about sudden crashes.")
            else:
                insights.append("**:material/sentiment_neutral: Market Mood (VIX):** The overall market has average, normal levels of caution.")
                
            for insight in insights:
                st.markdown(f"- {insight}")
            
        except Exception as e:
            st.error(f"Oops! Something went wrong: {str(e)}")
            st.exception(e)
else:
    st.info("Please set your preferences in the sidebar and click **Analyze and Predict**.", icon=":material/arrow_back:")
