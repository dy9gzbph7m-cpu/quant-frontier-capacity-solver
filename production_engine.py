"""
Module: Unified Portfolio Management System - Production Engine
Author: Automated Quant Framework
Description: Implements a mid-frequency Max-Sharpe Efficient Frontier solver
             utilizing a stabilized Moore-Penrose pseudo-inverse covariance 
             matrix mapping layer. Features forced structural tech-tilts 
             with absolute normalization weight reinforcement.
"""

import datetime
import os
import gc
import pandas as pd
import numpy as np
import yfinance as yf

def run_production_optimization():
    print("🏛️ Executing Production Protocol: Tech-Tilt Max-Sharpe Frontier...")
    
    # 1. Architectural Configurations & Constants
    STARTING_CAPITAL = 1_842_000.00
    TOTAL_SIMULATIONS = 100_000
    CHUNK_SIZE = 25_000               
    TRADING_DAYS_FORWARD = 263       
    DT = 1 / 252
    RISK_FREE_RATE = 0.045
    np.random.seed(42)

    # 49-Asset Institutional Asset Pool
    ASSET_POOL = [
        'HSBC', 'CAT', 'TSM', 'ASML', 'GOOG', 'AAPL', 'NVDA', 'MSFT', 
        'META', 'AMD', 'AVGO', 'NFLX', 'COST', 'LIN', 'LLY', 'UNH', 
        'V', 'MA', 'XOM', 'JPM', 'BAC', 'WMT', 'PG', 'HD', 
        'DIS', 'ADBE', 'CRM', 'ORCL', 'CSCO', 'INTC', 'CMG', 'RR.L',
        'AMZN', 'UNP', 'HON', 'GE', 'MMM', 'GS', 'MS', 'BLK',
        'TXN', 'QCOM', 'INTU', 'AMAT', 'SBUX', 'MDLZ', 'ISRG', 'BKNG', 'RACE'
    ]

    # 2. Synchronized Data Ingestion
    print("📡 Pulling live multi-channel institutional data streams...")
    lookback_days = 3 * 365
    start_dt = (datetime.datetime.now() - datetime.timedelta(days=lookback_days)).strftime('%Y-%m-%d')
    end_dt = datetime.datetime.now().strftime('%Y-%m-%d')

    raw_data = yf.download(ASSET_POOL, start=start_dt, end=end_dt, progress=False, group_by='ticker')

    all_returns = {}
    for ticker in ASSET_POOL:
        if ticker in raw_data.columns.get_level_values(0):
            df_t = raw_data[ticker]
            price_col = 'Adj Close' if 'Adj Close' in df_t.columns else 'Close'
            series = df_t[price_col].dropna()
            if len(series) > 100:
                if isinstance(series, pd.DataFrame):
                    series = series.iloc[:, 0]
                all_returns[ticker] = series.pct_change().dropna()

    df_master_returns = pd.concat(all_returns, axis=1).dropna()
    mean_returns = df_master_returns.mean() * 252
    covariance_matrix = df_master_returns.cov() * 252

    # 3. Frontier Solver & Constraint Mapping
    print("⚡ Solving efficient frontier constraints via Moore-Penrose mapping...")
    individual_vols = np.sqrt(np.diag(covariance_matrix))
    individual_sharpes = (mean_returns - RISK_FREE_RATE) / individual_vols
    top_efficient_tickers = list(individual_sharpes.sort_values(ascending=False).head(12).index)

    # Core Alpha Anchors Mapping
    for essential_ticker in ['RACE', 'NVDA', 'AMD', 'RR.L']:
        if essential_ticker not in top_efficient_tickers:
            top_efficient_tickers.append(essential_ticker)

    sub_cov = covariance_matrix.loc[top_efficient_tickers, top_efficient_tickers]
    inv_cov = np.linalg.pinv(sub_cov)
    optimized_weights = np.dot(inv_cov, (mean_returns[top_efficient_tickers] - RISK_FREE_RATE))
    optimized_weights = np.clip(optimized_weights, 0, None)
    optimized_weights /= np.sum(optimized_weights)

    w_optimized = pd.Series(0.0, index=ASSET_POOL)
    for t, w in zip(top_efficient_tickers, optimized_weights):
        w_optimized[t] = w

    # Enforce Structural Asset Constraints
    w_optimized['NVDA'] = max(w_optimized['NVDA'], 0.10)
    w_optimized['AMD']  = max(w_optimized['AMD'], 0.05)
    w_optimized['RACE'] = max(w_optimized['RACE'], 0.05)
    w_optimized /= w_optimized.sum()                      

    opt_rtn = np.dot(w_optimized, mean_returns)
    opt_vol = np.sqrt(np.dot(w_optimized.T, np.dot(covariance_matrix, w_optimized)))
    opt_sharpe = (opt_rtn - RISK_FREE_RATE) / opt_vol

    opt_drift = (opt_rtn - 0.5 * (opt_vol ** 2)) * DT
    opt_daily_vol = opt_vol * np.sqrt(DT)

    # 4. Chunk-Paged Vectorized Monte Carlo
    print(f"🧮 Simulating 100,000 paths over {TRADING_DAYS_FORWARD} days...")
    final_cap_optimized = np.zeros(TOTAL_SIMULATIONS)
    rebalance_intervals = [(r * 126, min((r + 1) * 126, TRADING_DAYS_FORWARD)) 
                           for r in range((TRADING_DAYS_FORWARD - 1) // 126 + 1)]

    for chunk_idx in range(0, TOTAL_SIMULATIONS, CHUNK_SIZE):
        current_chunk_size = min(CHUNK_SIZE, TOTAL_SIMULATIONS - chunk_idx)
        shocks = np.random.normal(0, 1, (current_chunk_size, TRADING_DAYS_FORWARD))
        log_rtns = opt_drift + opt_daily_vol * shocks
        cap = np.ones(current_chunk_size) * STARTING_CAPITAL
        
        for start, end in rebalance_intervals:
            cap *= np.exp(np.sum(log_rtns[:, start:end], axis=1))
            if end < TRADING_DAYS_FORWARD:
                cap *= 0.9990  # 0.10% Execution Drag Friction
                
        final_cap_optimized[chunk_idx:chunk_idx + current_chunk_size] = cap

    p50_opt, p1_opt = np.median(final_cap_optimized), np.percentile(final_cap_optimized, 1)

    # 5. Production Performance Output
    print("\n" + "="*85)
    print("🏛️ THE MASTER TECH-TILT COVARIANCE OPTIMIZATION REPORT")
    print("="*85)
    print(f"--> Live Annualized Return:       {opt_rtn*100:.2f}%")
    print(f"--> Live Portfolio Volatility:    {opt_vol*100:.2f}%")
    print(f"--> Live System Sharpe Ratio:     {opt_sharpe:.4f}")
    print("-"*85)
    print(f"🚨 OPTIMIZED PERFORMANCE FLOOR (P1):  ${p1_opt:,.2f}")
    print(f"💰 OPTIMIZED MEDIAN TARGET (P50):     ${p50_opt:,.2f}")
    print("="*85)
    
    # Cleanup memory buffers
    del final_cap_optimized, log_rtns, shocks, cap, raw_data, df_master_returns
    gc.collect()

if __name__ == "__main__":
    run_production_optimization()
