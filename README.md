# Fraud Detection Optimization using TCGM

This repository demonstrates an applied experiment using the **TimeCost Gradient Machine (TCGM)** to optimize Fraud Detection models. 

## Overview
Traditional machine learning classifiers evaluate fraud detection using symmetric metrics like accuracy or F1-score. However, in financial systems, the cost of a False Negative (allowing a fraudulent transaction) is wildly asymmetrical to the cost of a False Positive (declining a legitimate transaction). 

This experiment replaces standard classifiers with TCGM to optimize directly for Expected Monetary Loss (EML) rather than abstract statistical metrics.

## Contents
- `EDA-FraudDetection.ipynb`: Exploratory Data Analysis of the financial transaction dataset, highlighting class imbalance and feature distributions.
- `Fraud_tcgm.ipynb`: The core experiment training a `TCGMClassifier` on the dataset, comparing its financial cost savings against standard GBDT algorithms.
- `TCGM_Diagnosis.ipynb`: Analytical breakdown of gradient convergence and cost-curve sweeps used by the TCGM algorithm.
