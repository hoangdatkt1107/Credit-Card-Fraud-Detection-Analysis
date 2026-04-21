# Credit-Card-Fraud-Detection-Analysis
An Adaptive Behavioral AI system using LightGBM to detect credit card fraud. The model achieves 86% recall and 75% precision by profiling "smash and grab" spending velocity and personalized monetary shocks, successfully eliminating the bank's "double loss" crisis.

# Credit Card Fraud Detection: An Adaptive Behavioral AI Approach

## 📌 Project Overview
The financial industry faces a critical threat from credit card fraud, characterized by sudden and aggressive "smash and grab" attacks where the average stolen amount skyrockets to $528 per transaction (compared to an everyday average of $68). 

Traditional fraud detection relies on rigid, static dollar limits (e.g., blocking all transactions >$500), which creates a costly "Double Loss" crisis: banks bleed millions to sophisticated fraud while destroying customer trust through mass False Positives. 

This project aims to maximize financial protection by replacing outdated static rules with **Adaptive Behavioral AI**. By learning each customer's unique spending "DNA" and evaluating 500,000+ transactions, this system actively profiles criminal behavior in real-time.

## 🚀 Key Features & Behavioral Engineering
Instead of artificial data distortion like oversampling, this project embraces the extreme class imbalance (~0.4% fraud) and applies Asymmetric Cost Weighting on a **LightGBM** algorithmic engine. 

The model relies on engineering six distinct criminal signatures:
* **Velocity ("Smash & Grab"):** 24-hour rolling windows to flag rapid-fire account draining.
* **Monetary Shocks ("Cash Out"):** Spend-to-average ratios detecting abnormal spikes against a user's personalized baseline.
* **Geospatial ("Teleportation"):** Haversine distance exposing impossible travel logic.
* **Temporal ("Graveyard Shift"):** Time extraction catching off-hours and timezone-shifted attacks.
* **Targeted Goods:** Target encoding to quantify the high liquidation risk of specific categories like electronics.
* **Demographic Vulnerability:** Age bucketing to dynamically adjust risk sensitivities.

## 📊 Business Impact & Results
The LightGBM model demonstrated exceptional generalizability, proving that over 80% of fraud detection decisions should be driven by 24-hour spending velocity (62.8%) and personalized monetary shocks (18.0%).

* **86% Recall:** Successfully intercepted 86.5% of all targeted fraudulent funds.
* **75% Precision:** 3 out of every 4 frozen cards were verified threats.
* **~0.6% False Positive Rate (FPR):** Protects the bank's assets without subjecting honest customers to unnecessary friction.
