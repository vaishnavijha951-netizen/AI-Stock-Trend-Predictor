# 📈 AI Stock Trend Predictor

An AI-powered web application that forecasts the short-term directional trend of stocks using a Probability-Calibrated **Random Forest Classifier**. Built entirely with Python and Streamlit, this tool is designed to translate complex quantitative financial indicators into simple, actionable, and beginner-friendly insights.

---

## ✨ Features

- **Live Trend Forecast:** Predicts the directional bias (UP or DOWN) for the next user-defined trading days (e.g., a 5-day swing).
- **Beginner-Friendly Insights:** Translates complex technicals into simple English (e.g., comparing RSI to a car's speedometer).
- **Advanced AI Engine:** Uses a Random Forest ensemble model (`n_estimators=300`) to find robust, non-linear edges in the data while preventing overfitting.
- **Interactive Visualizations:** Beautiful, interactive Plotly charts showing stock price, Moving Averages (20-day & 100-day), and Momentum (RSI).
- **Feature Importance:** A dynamic bar chart showing exactly which clues (MACD, VIX, Volume) the AI relied on the most to make its current prediction.
- **Customizable Strategy:** Users can tweak the target stock, market proxy, fear index, and AI strictness (confidence thresholds) on the fly.

---

## 📸 Screenshot

> **Note to developer:** Please take a screenshot of your running Streamlit app and save it as `screenshot.png` in the root folder to replace this placeholder!

![App Screenshot](screenshot.png)

---

## 🧠 Under the Hood (The Math)

The AI doesn't just guess; it relies on established quantitative indicators engineered from daily price action:
1. **Trend Direction (MACD):** Measures the relationship between two exponential moving averages.
2. **Stock Momentum (RSI):** Measures the speed and change of price movements to identify overbought/oversold conditions.
3. **Market Fear (VIX):** Incorporates the overall volatility index to gauge macro market sentiment.
4. **Volume Expansion:** Identifies sudden surges in trading volume that often precede major moves.
5. **Bollinger Band Squeeze:** Calculates where the price sits relative to its historical volatility bands.

---

## 🚀 Installation & Usage

### 1. Prerequisites
Ensure you have Python 3.8+ installed on your machine. 

### 2. Install Dependencies
Clone this repository and install the required Python packages:

```bash
pip install streamlit yfinance plotly scikit-learn pandas numpy matplotlib
```

### 3. Run the App
Launch the Streamlit dashboard locally:

```bash
python -m streamlit run app.py
```

The app will automatically open in your default web browser at `http://localhost:8501`.

---

## ⚠️ Disclaimer
**This project is for educational purposes only.** 66% accuracy in quantitative finance is considered extremely high for out-of-sample data, but no model is perfect. Do not use this tool to risk real money in the stock market without proper risk management and professional financial advice.
