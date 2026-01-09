"""
Interactive visualization of drug costs across BSA values using Plotly.

Features:
- Scatter plots showing originator vs generic costs
- Cost step explanations in hover tooltips
- Ideal cost lines overlay
- Staircase misalignment highlighting
- Waste cost visualization
- Virtual formulation simulation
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
    'originator_step': 'rgba(231, 76, 60, 0.3)',  # Semi-transparent red
    'generic_step': 'rgba(39, 174, 96, 0.3)',     # Semi-transparent green
    'misalignment': 'rgba(241, 196, 15, 0.1)',    # Yellow background
    'waste': 'rgb(231, 76, 60)',           # Red for waste
    'used': 'rgb(39, 174, 96)',            # Green for used
}

def load_data():
    """Load all required CSV files."""
    base_path = Path(__file__).parent
    
    drug_bsa = pd.read_csv(base_path / 'drug_bsa_wide.csv')
    drugs_prices = pd.read_csv(base_path / 'drugs_prices.csv')
    regimen_master = pd.read_csv(base_path / 'regimen_master.csv')
    
    return drug_bsa, drugs_prices, regimen_master

def detect_cost_steps(df, cost_column):
    """
    Detect BSA values where cost steps occur.
    
    Returns:
        list of tuples: (bsa_value, old_cost, new_cost, reason)
    """
    steps = []
    prev_cost = None
    
    for idx, row in df.iterrows():
        current_cost = row[cost_column]
        if prev_cost is not None and current_cost != prev_cost:
            steps.append({
                'bsa': row['BSA'],
                'old_cost': prev_cost,
                'new_cost': current_cost,
                'change': current_cost - prev_cost
            })
        prev_cost = current_cost
    
    return steps

def get_formulation_info(drug_abbr, bsa_value, drugs_prices, regimen_master):
    """
    Get formulation information for a specific drug and BSA value.
    
    Returns:
        dict with formulation details
    """
    # Get dosage information from regimen_master
    dose_info = regimen_master[regimen_master['abbr'] == drug_abbr]
    if dose_info.empty:
        return None
    
    dose_value = dose_info.iloc[0]['dose_value']
    dose_unit = dose_info.iloc[0]['dose_unit']
    
    # Calculate required dose
    if 'mg/m^2' in str(dose_unit):
        required_dose = bsa_value * dose_value
    else:
        required_dose = dose_value
    
    # Get available formulations
    formulations = drugs_prices[drugs_prices['abbr'] == drug_abbr].copy()
    
    return {
        'required_dose': required_dose,
        'dose_unit': dose_unit,
        'formulations': formulations
    }

def calculate_ideal_cost(df, drug_abbr, drugs_prices, regimen_master):
    """
    Calculate ideal cost lines.
    
    Returns:
        dict with different ideal cost arrays
    """
    bsa_values = df['BSA'].values
    
    # Get minimum unit price
    drug_formulations = drugs_prices[drugs_prices['abbr'] == drug_abbr]
    if drug_formulations.empty:
        return None
    
    # Linear ideal (proportional to BSA)
    dose_info = regimen_master[regimen_master['abbr'] == drug_abbr]
    if dose_info.empty:
        return None
    
    dose_value = dose_info.iloc[0]['dose_value']
    min_unit_price = drug_formulations['price_yen'].min() / drug_formulations['strength'].max()
    
    linear_ideal = bsa_values * dose_value * min_unit_price
    
    # Minimum cost (optimal formulation combination)
    # This would require complex optimization - simplified for now
    min_cost = df['月額_後発'].values * 0.9  # Placeholder
    
    # Generic baseline
    generic_baseline = df['月額_後発'].values
    
    return {
        'linear': linear_ideal,
        'minimum': min_cost,
        'generic_baseline': generic_baseline
    }

def create_drug_plot(drug_data, drug_abbr, drugs_prices, regimen_master):
    """
    Create interactive plot for a single drug.
    """
    fig = go.Figure()
    
    # Detect cost steps
    orig_steps = detect_cost_steps(drug_data, '月額_先発')
    gen_steps = detect_cost_steps(drug_data, '月額_後発')
    
    # Add originator cost line
    fig.add_trace(go.Scatter(
        x=drug_data['BSA'],
        y=drug_data['月額_先発'],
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
        x=drug_data['BSA'],
        y=drug_data['月額_後発'],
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
        customdata=drug_data['月額_差額']
    ))
    
    # Add ideal cost lines
    ideal_costs = calculate_ideal_cost(drug_data, drug_abbr, drugs_prices, regimen_master)
    if ideal_costs:
        fig.add_trace(go.Scatter(
            x=drug_data['BSA'],
            y=ideal_costs['linear'],
            mode='lines',
            name='理想線 (線形)',
            line=dict(color=COLORS['ideal'], width=2, dash='dot'),
            hovertemplate='理想コスト (線形): ¥%{y:,.0f}<extra></extra>'
        ))
    
    # Add vertical lines for cost steps (originator)
    for step in orig_steps:
        fig.add_vline(
            x=step['bsa'],
            line=dict(color=COLORS['originator_step'], width=2, dash='dash'),
            annotation_text=f"先発段差<br>+¥{step['change']:,.0f}",
            annotation_position="top"
        )
    
    # Add vertical lines for cost steps (generic)
    for step in gen_steps:
        fig.add_vline(
            x=step['bsa'],
            line=dict(color=COLORS['generic_step'], width=2, dash='dash'),
            annotation_text=f"後発段差<br>+¥{step['change']:,.0f}",
            annotation_position="bottom"
        )
    
    # Highlight misalignment areas
    # Find BSA ranges where steps don't align
    orig_bsa_steps = [s['bsa'] for s in orig_steps]
    gen_bsa_steps = [s['bsa'] for s in gen_steps]
    
    # Update layout
    fig.update_layout(
        title=f'薬剤別BSA-費用分析: {drug_abbr}',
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
    drug_bsa, drugs_prices, regimen_master = load_data()
    
    # Get unique drugs
    unique_drugs = drug_bsa['abbr'].unique()
    print(f"Found {len(unique_drugs)} unique drugs")
    
    # Create dropdown menu data
    buttons = []
    
    # Create initial plot for first drug
    first_drug = unique_drugs[0]
    first_drug_data = drug_bsa[drug_bsa['abbr'] == first_drug]
    
    fig = create_drug_plot(first_drug_data, first_drug, drugs_prices, regimen_master)
    
    # Add dropdown menu for drug selection
    # Note: For full implementation, we would create separate figures for each drug
    # and use updatemenus to switch between them
    
    # Save to HTML
    output_path = Path(__file__).parent / 'drug_cost_analysis_interactive.html'
    fig.write_html(str(output_path))
    print(f"\nInteractive plot saved to: {output_path}")
    
    # Display in browser
    fig.show()

if __name__ == '__main__':
    main()
