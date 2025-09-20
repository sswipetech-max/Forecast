#!/usr/bin/env python3
"""
regression_forecast.py

Regression-based monthly forecast for meter_readings.csv.

- Reads meter_readings.csv from repo root (expects column 'month' in YYYY-MM and facility columns:
  municipal_hall, market, fishing_port, bagsakan)
- For each facility and the total (sum of facilities) fits a Ridge regression with:
  - time trend (t, t^2)
  - seasonal sin/cos (period=12)
  - lag features (up to 12 months)
- Produces forecast_regression.json in the working directory with structure:
  { meta: {...}, forecasts: { total: {...}, municipal_hall: {...}, ... } }

Usage:
  python regression_forecast.py
  python regression_forecast.py --csv meter_readings.csv --horizon 18
"""
from datetime import datetime
import os
import json
import argparse
import pandas as pd
import numpy as np
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.model_selection import TimeSeriesSplit

def load_csv(path):
    df = pd.read_csv(path)
    if 'month' not in df.columns:
        raise ValueError("CSV must include a 'month' column (format YYYY-MM)")
    df['month'] = df['month'].astype(str)
    df['ds'] = pd.to_datetime(df['month'] + '-01', format='%Y-%m-%d', errors='coerce')
    df = df.sort_values('ds').reset_index(drop=True)
    return df

def make_time_features(ds_series):
    t = np.arange(len(ds_series))
    sin12 = np.sin(2 * np.pi * t / 12)
    cos12 = np.cos(2 * np.pi * t / 12)
    return t, sin12, cos12

def prepare_lagged_matrix(y, max_lag=12):
    y = np.asarray(y, dtype=float)
    n = len(y)
    rows = []
    targets = []
    for i in range(max_lag, n):
        lags = y[i - max_lag:i][::-1]
        rows.append(lags)
        targets.append(y[i])
    if len(rows) == 0:
        return np.empty((0, max_lag)), np.empty((0,))
    return np.vstack(rows), np.array(targets)

def build_design_matrix(df_dates, y_series, max_lag=12):
    n = len(y_series)
    t, sin12, cos12 = make_time_features(df_dates)
    X_lags, y_targets = prepare_lagged_matrix(y_series, max_lag=max_lag)
    if X_lags.shape[0] == 0:
        return np.empty((0, 0)), np.empty((0,)), None, None
    idx = np.arange(max_lag, n)
    X_time = np.column_stack([t[idx], t[idx] ** 2, sin12[idx], cos12[idx]])
    X = np.hstack([X_lags, X_time])
    return X, y_targets, (t, sin12, cos12)

def fit_regression(X, y):
    if X.shape[0] < 3:
        return None
    n_splits = min(5, max(2, X.shape[0] - 1))
    tscv = TimeSeriesSplit(n_splits=n_splits)
    alphas = np.logspace(-3, 3, 13)
    model = RidgeCV(alphas=alphas, cv=tscv, scoring='neg_mean_absolute_error')
    model.fit(X, y)
    return model

def in_sample_residual_std(model, X, y):
    if model is None or X.shape[0] == 0:
        return 0.0
    preds = model.predict(X)
    resid = y - preds
    return float(np.std(resid, ddof=1))

def make_future_dates(last_date, periods):
    last = pd.to_datetime(last_date)
    future = pd.date_range(start=last + pd.offsets.MonthBegin(1), periods=periods, freq='MS')
    return future

def forecast_series(dates, y_series, horizon_months=None, max_lag=12):
    now = datetime.utcnow()
    current_month = now.month
    remaining = 12 - current_month
    if horizon_months is None:
        horizon_months = remaining + 12

    X, y_targets, time_feats = build_design_matrix(dates, y_series, max_lag=max_lag)
    model = None
    if X.shape[0] >= 3:
        model = fit_regression(X, y_targets)

    t_all, sin12_all, cos12_all = make_time_features(dates)
    X_simple = np.column_stack([t_all, t_all ** 2, sin12_all, cos12_all])
    if model is None:
        if len(y_series) >= 2:
            lr = LinearRegression()
            lr.fit(X_simple, y_series)
            model = lr
            preds_simple = lr.predict(X_simple)
            resid_std = float(np.std(y_series - preds_simple, ddof=1)) if len(y_series) > 1 else 0.0
        else:
            future = make_future_dates(dates.iloc[-1], horizon_months)
            labels = [d.strftime('%Y-%m') for d in future]
            return {'labels': labels, 'yhat': [None]*len(labels), 'yhat_lower_95': [None]*len(labels), 'yhat_upper_95': [None]*len(labels)}
    else:
        resid_std = in_sample_residual_std(model, X, y_targets)

    history = list(y_series.astype(float))
    last_date = dates.iloc[-1]
    future_dates = make_future_dates(last_date, horizon_months)
    labels = []
    yhat = []
    lower = []
    upper = []

    for i, fd in enumerate(future_dates):
        labels.append(fd.strftime('%Y-%m'))
        t_val = len(history)
        sin12 = np.sin(2 * np.pi * t_val / 12)
        cos12 = np.cos(2 * np.pi * t_val / 12)
        lags = []
        for lag in range(1, max_lag+1):
            if len(history) - lag >= 0:
                lags.append(history[-lag])
            else:
                lags.append(0.0)
        X_step = np.array(lags + [t_val, t_val**2, sin12, cos12]).reshape(1, -1)

        try:
            pred = float(model.predict(X_step))
        except Exception:
            X_step_simple = np.array([t_val, t_val**2, sin12, cos12]).reshape(1, -1)
            pred = float(model.predict(X_step_simple))

        history.append(pred)
        yhat.append(round(pred, 2))
        lo = pred - 1.96 * resid_std
        hi = pred + 1.96 * resid_std
        lower.append(round(lo, 2))
        upper.append(round(hi, 2))

    return {'labels': labels, 'yhat': yhat, 'yhat_lower_95': lower, 'yhat_upper_95': upper}

def run_all(df, horizon=None):
    facilities = [None, 'municipal_hall', 'market', 'fishing_port', 'bagsakan']
    result = {'meta': {'generated_at': datetime.utcnow().isoformat(), 'method': 'ridge_lag_season', 'horizon_months': horizon}, 'forecasts': {}}
    for f in facilities:
        key = 'total' if f is None else f
        print("Forecasting (regression):", key)
        if f is None:
            df['total'] = df[['municipal_hall','market','fishing_port','bagsakan']].fillna(0).sum(axis=1)
            series_col = 'total'
        else:
            if f not in df.columns:
                print(f"  skipping {f} (not in data)")
                continue
            series_col = f
        series = df[series_col].astype(float).fillna(0)
        fc = forecast_series(df['ds'], series, horizon_months=horizon, max_lag=12)
        result['forecasts'][key] = fc

    out_path = os.path.join(os.getcwd(), 'forecast_regression.json')
    with open(out_path, 'w') as fh:
        json.dump(result, fh, indent=2)
    print("Saved:", out_path)
    return result

def main():
    parser = argparse.ArgumentParser(description="Regression monthly forecast script")
    parser.add_argument('--csv', help="Path to meter_readings CSV (month,municipal_hall,market,fishing_port,bagsakan)", default='meter_readings.csv')
    parser.add_argument('--horizon', type=int, default=None, help="Optional horizon in months (overrides default remaining+12)")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        raise ValueError(f"CSV file not found: {args.csv}")
    df = load_csv(args.csv)
    run_all(df, horizon=args.horizon)

if __name__ == '__main__':
    main()