import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go
from data_generator import generate_synthetic_data
from ab_test import ABTestFramework

app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("A/B Testing Dashboard: Email Open Rates", style={'textAlign': 'center'}),
    html.Button("Run Simulated Test", id="run-btn", n_clicks=0),
    dcc.Graph(id="bar-chart"),
    html.Pre(id="results", style={'margin': '20px', 'padding': '15px', 'background': '#f4f4f4'})
])

@app.callback(
    [Output("bar-chart", "figure"), Output("results", "children")],
    Input("run-btn", "n_clicks")
)
def run_test(n_clicks):
    if n_clicks == 0:
        return go.Figure(), "Click 'Run Simulated Test' to begin."

    df = generate_synthetic_data()
    test = ABTestFramework(df)
    summary = test.summary()
    ttest = test.ttest()
    bayes = test.bayesian()

    fig = go.Figure(data=[
        go.Bar(x=['Control (A)', 'Treatment (B)'],
               y=[summary['A']['mean'], summary['B']['mean']],
               marker_color=['#95a5a6', '#27ae60'],
               text=[f"{summary['A']['mean']:.1%}", f"{summary['B']['mean']:.1%}"],
               textposition='auto')
    ])
    fig.update_layout(
        title=f"Open Rate Uplift: {summary['uplift_pct']:.2f}%",
        yaxis=dict(title="Open Rate", tickformat=".1%"),
        bargap=0.3
    )

    results = f"""
CONTROL (A):  {summary['A']['mean']:.3f} (±{summary['A']['std']:.3f}), n={summary['A']['n']}
TREATMENT (B): {summary['B']['mean']:.3f} (±{summary['B']['std']:.3f}), n={summary['B']['n']}
UPLIFT:       {summary['uplift_pct']:.2f}%

T-TEST:
  p-value:    {ttest['p_value']:.2e}
  Significant: {'YES' if ttest['significant'] else 'NO'} (p < 0.05)

BAYESIAN:
  P(B > A):   {bayes['prob_b_better']:.2%}
  Avg Effect: {bayes['avg_effect']:.4f}
    """
    return fig, results

if __name__ == '__main__':
    app.run_server(debug=True)
