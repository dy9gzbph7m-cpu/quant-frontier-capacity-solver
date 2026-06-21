"""
Module: Unified Portfolio Management System - Capacity Stress-Test Engine
Author: Automated Quant Framework
Description: Simulates path-dependent capacity limitations using a sequential
             integration of the Square-Root Law of Market Impact. Determines
             the exact systemic equilibrium ceiling where execution transaction
             slippage completely neutralizes strategy alpha.
"""

import datetime
import numpy as np
import pandas as pd
import yfinance as yf

def run_capacity_stress_test():
    print("🏛️ Executing Institutional Path-Dependent Capacity Boundary Solver...")

    # 1. Structural Allocations & Core Assumptions
    START_AUM = 1_842_000.00
    YEARS = 36
    REBALANCES_PER_YEAR = 2
    TOTAL_REBALANCES = YEARS * REBALANCES_PER_YEAR
    RAW_SEMI_ANNUAL_RETURN = 0.2318   # Equivalent to the optimized 51.75% annualized rate
    Y_IMPACT = 0.5                     # Institutional baseline market coefficient

    TARGET_WEIGHTS = {
        'RR.L': 0.1895, 'WMT': 0.1835, 'GS': 0.1037, 'NVDA': 0.0860,
        'HSBC': 0.0798, 'CAT': 0.0747, 'CSCO': 0.0628, 'GE': 0.0466,
        'RACE': 0.0430, 'AMD': 0.0430, 'GOOG': 0.0332, 'TSM': 0.0245,
        'AVGO': 0.0232, 'JPM': 0.0064
    }
    tickers = list(TARGET_WEIGHTS.keys())

    # 2. Extract Real-World Volume & Volatility Profiles
    print("📡 Ingesting trailing historical volume matrices and asset volatilities...")
    data = yf.download(tickers, period="1y", progress=False)
    adv_dict = {}
    vol_dict = {}

    for t in tickers:
        # Calculate Median Dollar Average Daily Volume (ADV)
        daily_dollar_volume = data['Close'][t] * data['Volume'][t]
        adv_dict[t] = daily_dollar_volume.median()
        # Calculate Daily Volatility without legacy filling warnings
        vol_dict[t] = data['Close'][t].pct_change(fill_method=None).std()

    # 3. Path-Dependent Sequential Degradation Loop
    current_aum = START_AUM
    max_attained_capacity = START_AUM
    breaking_step = None

    for step in range(TOTAL_REBALANCES):
        # Apply forward gross compounding for the 6-month period
        gross_aum = current_aum * (1 + RAW_SEMI_ANNUAL_RETURN)
        
        # Compute the specific market impact cost of rebalancing that specific amount
        weighted_slippage_pct = 0.0
        for t in tickers:
            w = TARGET_WEIGHTS[t]
            pos_size = gross_aum * w
            
            # Apply Square-Root Market Impact Equation
            if adv_dict[t] > 0:
                slippage = Y_IMPACT * vol_dict[t] * np.sqrt(pos_size / adv_dict[t])
            else:
                slippage = 0.0
            weighted_slippage_pct += w * slippage
            
        total_drag_dollars = gross_aum * weighted_slippage_pct
        
        # Deduct transaction drag to calculate net ending capital for this step
        net_aum = gross_aum - total_drag_dollars
        
        # Check if the market impact drag completely overwhelmed the period's growth
        if net_aum <= current_aum:
            breaking_step = step
            break
            
        current_aum = net_aum
        if current_aum > max_attained_capacity:
            max_attained_capacity = current_aum

    # 4. Final Capacity Discovery Dashboard Output
    print("\n" + "="*85)
    print("🏁 MATHEMATICAL WORKING CAPACITY CEILING IDENTIFIED")
    print("="*85)
    print(f"--> Initial Capital Base:         ${START_AUM:,.2f}")
    print(f"--> Maximum Operational Capacity:  ${max_attained_capacity:,.2f}")
    print("-"*85)
    if breaking_step is not None:
        years_elapsed = breaking_step / REBALANCES_PER_YEAR
        print(f"🚨 STRATEGY SATURATED AT YEAR:   {years_elapsed:.1f} years into the timeline.")
        print("📢 STATUS: The portfolio has scaled to the maximum dollar footprint the underlying")
        print("          order books can absorb before execution costs exceed strategy alpha.")
    else:
        print(f"🟢 STATUS: Strategy survived full 36-year horizon. Ending AUM: ${current_aum:,.2f}")
    print("="*85)

if __name__ == "__main__":
    run_capacity_stress_test()
