---
title: Adult Income Predictor
emoji: 💼
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Predict whether income exceeds $50K (FastAPI + Streamlit)
---

# Adult Income Predictor

Streamlit interface + FastAPI model service for the UCI Adult Income dataset.
The Streamlit app (port 7860) sends the form values to the FastAPI `/predict`
endpoint running inside the same container (port 8000) and shows the prediction,
the model's test-set performance and its top-5 most important features.
