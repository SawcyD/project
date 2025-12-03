"""
Create visualizations for epidemiological modeling results.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def plot_forecast_comparison(y_true, forecasts_dict, dates=None, title="Forecast Comparison"):
    """
    Plot comparison of multiple forecast models.
    
    Parameters:
    -----------
    y_true : array-like
        True observed values
    forecasts_dict : dict
        Dictionary with model names as keys and forecast arrays as values
    dates : array-like, optional
        Date index for x-axis
    title : str
        Plot title
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    
    y_true = np.array(y_true)
    
    if dates is None:
        dates = np.arange(len(y_true))
    else:
        dates = pd.to_datetime(dates)
    
    # Plot true values
    ax.plot(dates, y_true, 'ko-', label='Observed', linewidth=2, markersize=4)
    
    # Plot forecasts
    colors = plt.cm.tab10(np.linspace(0, 1, len(forecasts_dict)))
    for i, (model_name, forecast) in enumerate(forecasts_dict.items()):
        forecast = np.array(forecast)
        if len(forecast) == len(y_true):
            ax.plot(dates, forecast, '--', label=model_name, 
                   color=colors[i], linewidth=2, alpha=0.8)
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Cases', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_cusum(cusum_results, dates=None, title="CUSUM Change Detection"):
    """
    Plot CUSUM statistics and detected change points.
    
    Parameters:
    -----------
    cusum_results : dict
        Dictionary from cusum_detection containing:
        - cusum_positive
        - cusum_negative
        - change_points
        - threshold
    dates : array-like, optional
        Date index for x-axis
    title : str
        Plot title
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    
    cusum_pos = cusum_results.get('cusum_positive', [])
    cusum_neg = cusum_results.get('cusum_negative', [])
    change_points = cusum_results.get('change_points', [])
    threshold = cusum_results.get('threshold', 3.0)
    
    if dates is None:
        dates = np.arange(len(cusum_pos))
    else:
        dates = pd.to_datetime(dates)
        if len(dates) != len(cusum_pos):
            dates = np.arange(len(cusum_pos))
    
    # Plot CUSUM statistics
    ax.plot(dates, cusum_pos, 'b-', label='CUSUM+', linewidth=2)
    ax.plot(dates, -cusum_neg, 'r-', label='CUSUM-', linewidth=2)
    
    # Plot threshold lines
    ax.axhline(y=threshold, color='g', linestyle='--', label=f'Threshold ({threshold})', linewidth=2)
    ax.axhline(y=-threshold, color='g', linestyle='--', linewidth=2)
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3, linewidth=1)
    
    # Mark change points
    if len(change_points) > 0:
        change_dates = dates[change_points] if isinstance(dates, pd.DatetimeIndex) else change_points
        ax.scatter(change_dates, [threshold] * len(change_points), 
                  color='red', marker='v', s=100, zorder=5, label='Change Points')
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('CUSUM Statistic', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_bocpd_heatmap(bocpd_results, dates=None, title="BOCPD Run Length Probabilities"):
    """
    Plot BOCPD heatmap of run length probabilities.
    
    Parameters:
    -----------
    bocpd_results : dict
        Dictionary from bocpd_detection containing:
        - R : matrix of run length probabilities
        - maxes : most likely run lengths
    dates : array-like, optional
        Date index for x-axis
    title : str
        Plot title
    """
    R = bocpd_results.get('R', None)
    maxes = bocpd_results.get('maxes', None)
    
    if R is None:
        raise ValueError("BOCPD results must contain 'R' matrix")
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot heatmap
    # Truncate R to reasonable size for visualization
    max_run_length = min(100, R.shape[1])
    R_vis = R[:, :max_run_length]
    
    im = ax1.imshow(R_vis.T, aspect='auto', origin='lower', cmap='YlOrRd', interpolation='nearest')
    ax1.set_xlabel('Time', fontsize=12)
    ax1.set_ylabel('Run Length', fontsize=12)
    ax1.set_title('Run Length Probability Heatmap', fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax1, label='Probability')
    
    # Plot most likely run lengths
    if maxes is not None:
        if dates is None:
            dates = np.arange(len(maxes))
        else:
            dates = pd.to_datetime(dates)
            if len(dates) != len(maxes):
                dates = np.arange(len(maxes))
        
        ax2.plot(dates, maxes, 'b-', linewidth=2)
        ax2.set_xlabel('Date', fontsize=12)
        ax2.set_ylabel('Most Likely Run Length', fontsize=12)
        ax2.set_title('Most Likely Run Length Over Time', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_counterfactual_curve(observed, counterfactual_df, dates=None, 
                              intervention_date=None, title="Counterfactual Analysis"):
    """
    Plot counterfactual forecast vs observed cases.
    
    Parameters:
    -----------
    observed : array-like
        Observed case counts
    counterfactual_df : DataFrame
        Counterfactual forecast with columns:
        - counterfactual_forecast
        - counterfactual_lower
        - counterfactual_upper
    dates : array-like, optional
        Date index
    intervention_date : str or datetime, optional
        Date of intervention
    title : str
        Plot title
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    
    observed = np.array(observed)
    counterfactual = np.array(counterfactual_df['counterfactual_forecast'])
    
    if dates is None:
        if 'date' in counterfactual_df.columns:
            dates = pd.to_datetime(counterfactual_df['date'])
        else:
            dates = np.arange(len(observed))
    else:
        dates = pd.to_datetime(dates)
    
    # Ensure same length
    min_len = min(len(observed), len(counterfactual), len(dates))
    observed = observed[:min_len]
    counterfactual = counterfactual[:min_len]
    dates = dates[:min_len]
    
    # Plot observed
    ax.plot(dates, observed, 'ko-', label='Observed', linewidth=2, markersize=4)
    
    # Plot counterfactual with confidence intervals
    ax.plot(dates, counterfactual, 'r--', label='Counterfactual Forecast', linewidth=2)
    
    if 'counterfactual_lower' in counterfactual_df.columns:
        lower = np.array(counterfactual_df['counterfactual_lower'])[:min_len]
        upper = np.array(counterfactual_df['counterfactual_upper'])[:min_len]
        ax.fill_between(dates, lower, upper, alpha=0.3, color='red', label='95% CI')
    
    # Mark intervention date
    if intervention_date is not None:
        intervention_date = pd.to_datetime(intervention_date)
        ax.axvline(x=intervention_date, color='green', linestyle=':', 
                  linewidth=2, label='Intervention')
    
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Cases', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_scenario_bar_chart(scenarios_dict, title="Scenario Comparison"):
    """
    Plot bar chart comparing different scenarios.
    
    Parameters:
    -----------
    scenarios_dict : dict
        Dictionary with scenario names as keys and values (e.g., total cases) as values
    title : str
        Plot title
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    scenarios = list(scenarios_dict.keys())
    values = list(scenarios_dict.values())
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(scenarios)))
    bars = ax.bar(scenarios, values, color=colors, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{value:.0f}',
               ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    return fig


def save_all_plots(output_dir="data/processed/plots"):
    """
    Create output directory for plots.
    
    Parameters:
    -----------
    output_dir : str
        Output directory path
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return output_dir


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=50, freq='W')
    y_true = np.random.poisson(100, size=50)
    
    # Forecast comparison
    forecasts = {
        'SARIMA': y_true + np.random.normal(0, 5, 50),
        'State-Space': y_true + np.random.normal(0, 8, 50)
    }
    fig1 = plot_forecast_comparison(y_true, forecasts, dates=dates)
    plt.savefig('forecast_comparison.png')
    plt.close()
    
    print("Visualization examples created")

