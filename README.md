# Transformer Visualizer

An interactive educational tool built with Streamlit and Plotly that lets you 
explore the inner workings of a Transformer model step by step.

## What it covers
- Tokenization & Embeddings — see how text becomes vectors
- Positional Encoding — visualize sinusoidal position signals
- Self-Attention — explore Query, Key, Value mechanics and attention heatmaps
- Multi-Head Attention — compare what different heads focus on
- Feedforward Network — track how token representations transform
- Residual Connections & LayerNorm — visualize stabilization across stages
- Layer-wise Representations — follow a token as it evolves through depth

## Built with
- Python, Streamlit, Plotly, NumPy

## Run locally
pip install streamlit plotly numpy
streamlit run app.py
