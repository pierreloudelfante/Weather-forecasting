# Weather Prediction – Machine Learning Project

This repository contains the code and report for our **S403011 Machine Learning Project** at the Geneva School of Economics and Management, University of Geneva.

The project focuses on predicting the air temperature in **Bern** at three forecast horizons:

- `+12h`
- `+24h`
- `+48h`

The main competition target is the **+24h forecast horizon**.

## Team

**Forecasting from home**

- Pierre-Lou Delfante
- Alessandro Casorella
- Daniel Pinilla Paredes

## Project Overview

The objective is to build a supervised machine learning pipeline able to forecast future air temperature in Bern using meteorological information from ten Swiss weather stations:

- Andermatt
- Basel
- Davos
- Geneva
- Interlaken
- La Dôle
- Lugano
- Sion
- St. Gallen
- Zermatt

The dataset contains meteorological predictors such as:

- air temperature at 2 meters
- relative humidity
- wind speed and wind gust
- global radiation
- sea-level and barometric pressure
- precipitation
- sunshine duration
- hour of the day
- season
- lagged Bern temperature

The task is a **multi-horizon regression problem**, where the same target variable is predicted at different future time horizons.

## Methodology

The workflow follows a leakage-safe machine learning protocol:

1. Exploratory Data Analysis
2. Missing-value handling
3. Outlier and physical plausibility checks
4. Cyclical encoding of the `hour` variable
5. One-hot encoding of `season`
6. Feature selection and feature engineering
7. Model fitting and hyperparameter tuning
8. Model comparison using Mean Absolute Error
9. Final model diagnostics on a held-out test set

All preprocessing steps used for modeling are implemented through `scikit-learn` pipelines in order to avoid data leakage between training, validation, and test data.

## Feature Engineering

Several engineered features are created to improve predictive performance and reduce redundancy:

### Station Aggregates

For station-specific variables, the code computes row-wise summaries across stations:

- mean
- standard deviation
- minimum
- maximum
- range

These features summarize the spatial weather state across Switzerland while reducing the impact of geographical multicollinearity.

### 24-hour Temperature Differences

When current and lagged temperature variables are available, the code computes:

```text
current temperature - temperature lagged by 24 hours
