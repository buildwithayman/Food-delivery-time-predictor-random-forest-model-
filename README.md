# 🛵 Food Delivery Time Predictor

An AI-powered web app that predicts food delivery time using a **Random Forest Regressor** model, built with Streamlit.

## ✨ Features
- Predict delivery time based on distance, weather, traffic, vehicle type & more
- Chamkela (sparkling) animated UI with glassmorphism design
- Feature importance visualization

## 🚀 Live Demo
> Deploy on [Streamlit Cloud](https://streamlit.io/cloud) — see below

## 📁 Repository Structure
```
├── delivery_predictor_app.py   # Main Streamlit app
├── rf_model.pkl                # Trained RandomForest model
├── requirements.txt            # Python dependencies
└── README.md
```

## 🛠️ Run Locally
```bash
pip install -r requirements.txt
streamlit run delivery_predictor_app.py
```

## ☁️ Deploy on Streamlit Cloud
1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo
4. Set **Main file path** → `delivery_predictor_app.py`
5. Click **Deploy** 🎉
