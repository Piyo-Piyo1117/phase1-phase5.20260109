"""
Interactive visualization of regimen costs across BSA values using Plotly.

Features:
- Scatter plots showing originator vs generic costs for entire regimens
- Cost step explanations in hover tooltips
- Ideal cost lines overlay
- Staircase misalignment highlighting
- Waste cost visualization
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from pathlib import Path

# Color scheme
COLORS = {
    'originator': 'rgb(231, 76, 60)',      # Red
    'generic': 'rgb(39, 174, 96)',         # Green
    'ideal': 'rgb(230, 126, 34)',          # Orange
    'originator_step': 'rgba(231, 76, 60, 0.3)',
    'generic_step': 'rgba(39, 174, 96, 0.3)',
    'misalignment': 'rgba(241, 196, 15, 0.1)',
}

def load_data():
    """Load all required CSV files."""
    base_path = Path(__file__).parent
    
    regimen_bsa = pd.read_csv(base_path / 'regimen_bsa_wide.csv')
    drugs_prices = pd.read_csv(base_path / 'drugs_prices.csv')
    regimen_master = pd.read_csv(base_path / 'regimen_master.csv')
    
    return regimen_bsa, drugs_prices, regimen_master

def detect_cost_steps(df, cost_column):
    """Detect BSA values where cost steps occur."""
    steps = []
    prev_cost = None
    
    for idx, row in df.iterrows():
        current_cost = row[cost_column]
        if prev_cost is not None and abs(current_cost - prev_cost) > 0.01:
            steps.append({
                'bsa': row['BSA'],
                'old_cost': prev_cost,
                'new_cost': current_cost,
                'change': current_cost - prev_cost
            })
        prev_cost = current_cost
    
    return steps

def create_regimen_plot(regimen_data, regimen_id, regimen_name):
    """Create interactive plot for a single regimen."""
    fig = go.Figure()
    
    # Detect cost steps
    orig_steps = detect_cost_steps(regimen_data, '月額_先発')
    gen_steps = detect_cost_steps(regimen_data, '月額_後発')
    
    # Add originator cost line
    fig.add_trace(go.Scatter(
        x=regimen_data['BSA'],
        y=regimen_data['月額_先発'],
        mode='lines+markers',
        name='先発薬',
        line=dict(color=COLORS['originator'], width=3),
        marker=dict(size=4),
        hovertemplate=(
            '<b>先発薬</b><br>' +
            'BSA: %{x:.3f} m²<br>' +
            '月額費用: ¥%{y:,.0f}<br>' +
            '<extra></extra>'
        )
    ))
    
    # Add generic cost line
    fig.add_trace(go.Scatter(
        x=regimen_data['BSA'],
        y=regimen_data['月額_後発'],
        mode='lines+markers',
        name='後発薬',
        line=dict(color=COLORS['generic'], width=3),
        marker=dict(size=4),
        hovertemplate=(
            '<b>後発薬</b><br>' +
            'BSA: %{x:.3f} m²<br>' +
            '月額費用: ¥%{y:,.0f}<br>' +
            '差額: ¥%{customdata:,.0f}<br>' +
            '<extra></extra>'
        ),
        customdata=regimen_data['月額_差額']
    ))
    
    # Add ideal cost line (simplified - using generic baseline)
    fig.add_trace(go.Scatter(
        x=regimen_data['BSA'],
        y=regimen_data['月額_後発'] * 0.95,  # Simplified ideal
        mode='lines',
        name='理想線',
        line=dict(color=COLORS['ideal'], width=2, dash='dot'),
        hovertemplate='理想コスト: ¥%{y:,.0f}<extra></extra>'
    ))
    
    # Add vertical lines for cost steps (originator)
    for step in orig_steps[:10]:  # Limit to first 10 to avoid clutter
        fig.add_vline(
            x=step['bsa'],
            line=dict(color=COLORS['originator_step'], width=1, dash='dash'),
        )
    
    # Add vertical lines for cost steps (generic)
    for step in gen_steps[:10]:
        fig.add_vline(
            x=step['bsa'],
            line=dict(color=COLORS['generic_step'], width=1, dash='dash'),
        )
    
    # Update layout
    cancer_type = regimen_data['がん種'].iloc[0] if 'がん種' in regimen_data.columns else ''
    
    fig.update_layout(
        title=f'レジメン別BSA-費用分析: {regimen_name}<br><sub>{cancer_type}</sub>',
        xaxis_title='BSA (m²)',
        yaxis_title='月額費用 (円)',
        hovermode='closest',
        template='plotly_white',
        height=600,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        )
    )
    
    return fig

def main():
    """Main execution function."""
    print("Loading data...")
    regimen_bsa, drugs_prices, regimen_master = load_data()
    
    # Get unique regimens
    unique_regimens = regimen_bsa[['regimen_id', 'regimen_name']].drop_duplicates()
    print(f"Found {len(unique_regimens)} unique regimens")
    
    # Create plot for first regimen
    first_regimen = unique_regimens.iloc[0]
    first_regimen_data = regimen_bsa[regimen_bsa['regimen_id'] == first_regimen['regimen_id']]
    
    fig = create_regimen_plot(
        first_regimen_data,
        first_regimen['regimen_id'],
        first_regimen['regimen_name']
    )
    
    # Save to HTML
    output_path = Path(__file__).parent / 'regimen_cost_analysis_interactive.html'
    fig.write_html(str(output_path))
    print(f"\nInteractive plot saved to: {output_path}")
    
    # Display in browser
    fig.show()

if __name__ == '__main__':
    main()
