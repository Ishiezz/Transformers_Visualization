import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import re

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Transformer Visualizer",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
}

.main { background: #0d0f1a; }

.hero-title {
    font-family: 'Sora', sans-serif;
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, #a78bfa, #38bdf8, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.2rem;
}
.hero-sub {
    color: #94a3b8;
    font-size: 1rem;
    margin-bottom: 1.5rem;
    font-weight: 300;
}

.concept-card {
    background: linear-gradient(135deg, #1e1b4b22, #0f172a);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
}
.concept-card h4 {
    color: #a78bfa;
    font-size: 0.95rem;
    margin-bottom: 0.3rem;
    font-family: 'JetBrains Mono', monospace;
}
.concept-card p {
    color: #cbd5e1;
    font-size: 0.85rem;
    margin: 0;
}

.takeaway {
    background: linear-gradient(90deg, #0f2027, #203a43, #2c5364);
    border-left: 3px solid #38bdf8;
    border-radius: 0 8px 8px 0;
    padding: 0.7rem 1rem;
    color: #e2e8f0;
    font-size: 0.88rem;
    margin-top: 0.8rem;
    margin-bottom: 1rem;
}
.takeaway strong { color: #38bdf8; }

.token-badge {
    display: inline-block;
    background: linear-gradient(135deg, #4f46e5, #7c3aed);
    color: white;
    border-radius: 6px;
    padding: 0.25rem 0.6rem;
    margin: 0.2rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    font-weight: 600;
}

section[data-testid="stSidebar"] {
    background: #0f172a;
    border-right: 1px solid #1e293b;
}
section[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MATH HELPERS
# ─────────────────────────────────────────────

def simple_tokenize(text):
    tokens = re.findall(r"\w+|[^\w\s]", text.lower())
    return tokens if tokens else ["<empty>"]


def build_vocab(tokens):
    special = ["<PAD>", "<UNK>", "<CLS>", "<SEP>"]
    unique = special + sorted(set(tokens))
    return {t: i for i, t in enumerate(unique)}


def get_embeddings(tokens, vocab, d_model, seed=42):
    rng = np.random.default_rng(seed)
    vocab_size = len(vocab)
    E = rng.standard_normal((vocab_size, d_model)) * 0.1
    indices = [vocab.get(t, vocab["<UNK>"]) for t in tokens]
    return E[indices]


def positional_encoding(seq_len, d_model):
    PE = np.zeros((seq_len, d_model))
    positions = np.arange(seq_len)[:, None]
    dims = np.arange(0, d_model, 2)
    div_term = np.exp(-dims * np.log(10000.0) / d_model)
    PE[:, 0::2] = np.sin(positions * div_term)
    if d_model % 2 == 1:
        PE[:, 1::2] = np.cos(positions * div_term[:-1])
    else:
        PE[:, 1::2] = np.cos(positions * div_term)
    return PE


def scaled_dot_product_attention(Q, K, V):
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)
    scores_shifted = scores - scores.max(axis=-1, keepdims=True)
    attn = np.exp(scores_shifted)
    attn /= attn.sum(axis=-1, keepdims=True)
    out = attn @ V
    return out, attn, scores


def multi_head_attention(X, n_heads, seed=42):
    seq_len, d_model = X.shape
    d_head = max(1, d_model // n_heads)
    rng = np.random.default_rng(seed)

    heads_attn = []
    heads_out = []
    raw_scores_list = []

    for h in range(n_heads):
        Wq = rng.standard_normal((d_model, d_head)) * 0.1
        Wk = rng.standard_normal((d_model, d_head)) * 0.1
        Wv = rng.standard_normal((d_model, d_head)) * 0.1
        Q = X @ Wq
        K = X @ Wk
        V = X @ Wv
        out, attn, raw = scaled_dot_product_attention(Q, K, V)
        heads_out.append(out)
        heads_attn.append(attn)
        raw_scores_list.append(raw)

    concat = np.concatenate(heads_out, axis=-1)
    Wo = rng.standard_normal((concat.shape[-1], d_model)) * 0.1
    mha_out = concat @ Wo
    return mha_out, heads_attn, raw_scores_list


def ffn(X, d_ff=None, seed=99):
    seq_len, d_model = X.shape
    if d_ff is None:
        d_ff = d_model * 4
    rng = np.random.default_rng(seed)
    W1 = rng.standard_normal((d_model, d_ff)) * 0.1
    b1 = rng.standard_normal((d_ff,)) * 0.01
    W2 = rng.standard_normal((d_ff, d_model)) * 0.1
    b2 = rng.standard_normal((d_model,)) * 0.01
    hidden = np.maximum(0, X @ W1 + b1)
    return hidden @ W2 + b2


def layer_norm(X, eps=1e-6):
    mean = X.mean(axis=-1, keepdims=True)
    std = X.std(axis=-1, keepdims=True) + eps
    return (X - mean) / std


def run_transformer_layers(X, n_layers, n_heads):
    history = []
    current = X.copy()
    for layer_idx in range(n_layers):
        mha_out, heads_attn, _ = multi_head_attention(current, n_heads, seed=layer_idx * 7)
        current = layer_norm(current + mha_out)
        ff_out = ffn(current, seed=layer_idx * 13)
        current = layer_norm(current + ff_out)
        history.append((current.copy(), heads_attn))
    return history


# ─────────────────────────────────────────────
# PLOTLY HELPERS
# ─────────────────────────────────────────────
DARK_BG = "#0d0f1a"
PAPER_BG = "#111827"
GRID_COLOR = "#1e293b"
FONT_COLOR = "#e2e8f0"

LAYOUT_DEFAULTS = dict(
    paper_bgcolor=PAPER_BG,
    plot_bgcolor=DARK_BG,
    font=dict(color=FONT_COLOR, family="Sora, sans-serif", size=11),
    margin=dict(l=40, r=20, t=40, b=40),
)


def heatmap_fig(z, x_labels, y_labels, title, colorscale="Viridis"):
    fig = go.Figure(go.Heatmap(
        z=z, x=x_labels, y=y_labels,
        colorscale=colorscale,
        showscale=True,
        hoverongaps=False,
    ))
    fig.update_layout(title=title, **LAYOUT_DEFAULTS)
    fig.update_xaxes(showgrid=False, tickfont=dict(family="JetBrains Mono"))
    fig.update_yaxes(showgrid=False, tickfont=dict(family="JetBrains Mono"), autorange="reversed")
    return fig


def line_fig(data_dict, title, xlabel="Dimension", ylabel="Value"):
    fig = go.Figure()
    colors = ["#a78bfa", "#38bdf8", "#34d399", "#fb923c", "#f472b6"]
    for i, (label, vals) in enumerate(data_dict.items()):
        fig.add_trace(go.Scatter(
            y=vals, mode="lines",
            name=label, line=dict(color=colors[i % len(colors)], width=2)
        ))
    fig.update_layout(
        title=title,
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        **LAYOUT_DEFAULTS
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID_COLOR)
    fig.update_yaxes(showgrid=True, gridcolor=GRID_COLOR)
    return fig


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Controls")
    input_text = st.text_area(
        "Input Sentence",
        value="the cat sat on the mat",
        height=90,
    )
    st.markdown("---")
    n_layers = st.slider("Number of Layers", 1, 6, 2)
    n_heads = st.slider("Attention Heads", 1, 8, 2)
    d_model = st.select_slider("Embedding Dimension", options=[8, 16, 32, 64, 128], value=16)
    st.markdown("---")
    show_attn = st.checkbox("Show Attention Maps", True)
    show_pe = st.checkbox("Show Positional Encoding", True)


# ─────────────────────────────────────────────
# COMPUTE
# ─────────────────────────────────────────────
@st.cache_data
def compute_all(text, n_layers, n_heads, d_model):
    tokens = simple_tokenize(text)
    vocab = build_vocab(tokens)
    emb = get_embeddings(tokens, vocab, d_model)
    PE = positional_encoding(len(tokens), d_model)
    emb_pe = emb + PE
    layer_history = run_transformer_layers(emb_pe, n_layers, n_heads)
    return tokens, vocab, emb, PE, emb_pe, layer_history

tokens, vocab, emb, PE, emb_pe, layer_history = compute_all(
    input_text, n_layers, n_heads, d_model
)
seq_len = len(tokens)

# ─────────────────────────────────────────────
# HERO HEADER
# ─────────────────────────────────────────────
st.markdown('<div class="hero-title">Transformer Visualizer</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Interactive exploration of Tokenization to Attention to Layer-wise Representations</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tabs = st.tabs([
    "1 - Tokenization",
    "2 - Positional Encoding",
    "3 - Self-Attention",
    "4 - Multi-Head Attention",
    "5 - Feedforward Network",
    "6 - Residual and LayerNorm",
    "7 - Layer-wise Repr.",
])

# ══════════════════════════════════════════════
# TAB 1 - TOKENIZATION
# ══════════════════════════════════════════════
with tabs[0]:
    st.markdown("### Tokenization and Input Representation")

    card_html = """
    <div class="concept-card">
        <h4>What happens here?</h4>
        <p>Raw text is split into tokens, each assigned a unique integer index,
        then mapped to a dense embedding vector that the model can process.</p>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

    st.markdown("**Tokens:**")
    badge_html = "".join('<span class="token-badge">{}</span>'.format(t) for t in tokens)
    st.markdown(badge_html, unsafe_allow_html=True)
    st.markdown("")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Token to Index mapping**")
        token_indices = [vocab.get(t, vocab["<UNK>"]) for t in tokens]
        mapping_data = {"Token": tokens, "Index": token_indices}
        st.dataframe(mapping_data, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("**Vocabulary size**")
        st.metric("Unique tokens", len(vocab))
        st.metric("Sequence length", seq_len)
        st.metric("Embedding dim (d_model)", d_model)

    st.markdown("**Embedding matrix heatmap** (each row = one token vector)")
    fig = heatmap_fig(emb, ["d{}".format(i) for i in range(d_model)], tokens,
                      "Token Embeddings", colorscale="Plasma")
    st.plotly_chart(fig, use_container_width=True)

    takeaway = """
    <div class="takeaway">
        <strong>Key Takeaway:</strong> Each token is a point in a high-dimensional space.
        Similar tokens tend to cluster together after training — here values are random (untrained).
    </div>
    """
    st.markdown(takeaway, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 2 - POSITIONAL ENCODING
# ══════════════════════════════════════════════
with tabs[1]:
    st.markdown("### Positional Encoding")

    card_html = """
    <div class="concept-card">
        <h4>What happens here?</h4>
        <p>Transformers have no recurrence, so they cannot inherently sense order.
        Sinusoidal positional encodings are added to embeddings to inject position information.</p>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

    if show_pe:
        col1, col2 = st.columns(2)
        with col1:
            fig = heatmap_fig(PE, ["d{}".format(i) for i in range(d_model)], tokens,
                              "Positional Encoding (PE)", colorscale="RdBu")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = heatmap_fig(emb_pe, ["d{}".format(i) for i in range(d_model)], tokens,
                              "Embedding + PE", colorscale="Plasma")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Sine/Cosine wave patterns across positions**")
        pe_dict = {"pos {} ({})".format(i, tokens[i]): PE[i] for i in range(min(seq_len, 5))}
        fig2 = line_fig(pe_dict, "Positional Encoding Values per Dimension",
                        xlabel="Dimension", ylabel="PE Value")
        st.plotly_chart(fig2, use_container_width=True)

    takeaway = """
    <div class="takeaway">
        <strong>Key Takeaway:</strong> Low-frequency waves encode global position;
        high-frequency waves encode local position. Every position has a unique signature.
    </div>
    """
    st.markdown(takeaway, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 3 - SELF-ATTENTION
# ══════════════════════════════════════════════
with tabs[2]:
    st.markdown("### Self-Attention Mechanism")

    card_html = """
    <div class="concept-card">
        <h4>What happens here?</h4>
        <p>Each token creates a Query (what it is looking for), Key (what it offers),
        and Value (what it gives). Attention = softmax(QK_transpose / sqrt(d_k)) times V.</p>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

    if show_attn:
        d_head = max(1, d_model // n_heads)
        rng = np.random.default_rng(0)
        Wq = rng.standard_normal((d_model, d_head)) * 0.1
        Wk = rng.standard_normal((d_model, d_head)) * 0.1
        Wv = rng.standard_normal((d_model, d_head)) * 0.1
        Q = emb_pe @ Wq
        K = emb_pe @ Wk
        V = emb_pe @ Wv
        out, attn, raw_scores = scaled_dot_product_attention(Q, K, V)

        col1, col2 = st.columns(2)
        with col1:
            fig = heatmap_fig(raw_scores, tokens, tokens,
                              "Raw QK Scores (before softmax)", colorscale="RdYlGn")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = heatmap_fig(attn, tokens, tokens,
                              "Attention Weights (after softmax)", colorscale="Blues")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Select a token to see its attention distribution:**")
        selected_token_idx = st.selectbox(
            "Token", range(seq_len), format_func=lambda i: "{}: {}".format(i, tokens[i])
        )
        attn_row = attn[selected_token_idx]
        fig_bar = go.Figure(go.Bar(
            x=tokens, y=attn_row,
            marker=dict(color=attn_row, colorscale="Blues", showscale=True),
        ))
        fig_bar.update_layout(
            title="Attention from '{}' to all tokens".format(tokens[selected_token_idx]),
            xaxis_title="Token", yaxis_title="Attention Weight",
            **LAYOUT_DEFAULTS
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    takeaway = """
    <div class="takeaway">
        <strong>Key Takeaway:</strong> High attention weight between two tokens means the model
        considers them strongly related. Uniform attention = no focus; peaked = strong focus.
    </div>
    """
    st.markdown(takeaway, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 4 - MULTI-HEAD ATTENTION
# ══════════════════════════════════════════════
with tabs[3]:
    st.markdown("### Multi-Head Attention")

    card_html = """
    <div class="concept-card">
        <h4>What happens here?</h4>
        <p>Instead of one attention computation, we run h heads in parallel.
        Each learns different relationships (syntax, coreference, semantics).
        Outputs are concatenated and projected.</p>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

    if show_attn:
        _, heads_attn, _ = multi_head_attention(emb_pe, n_heads, seed=42)

        cols = st.columns(min(n_heads, 4))
        for h in range(n_heads):
            col = cols[h % 4] if n_heads > 1 else cols[0]
            with col:
                fig = heatmap_fig(
                    heads_attn[h], tokens, tokens,
                    "Head {}".format(h + 1), colorscale="Turbo"
                )
                fig.update_layout(height=320)
                st.plotly_chart(fig, use_container_width=True)

        avg_attn = np.mean(heads_attn, axis=0)
        fig_avg = heatmap_fig(avg_attn, tokens, tokens,
                              "Average Attention Across All Heads", colorscale="Magma")
        st.plotly_chart(fig_avg, use_container_width=True)

    takeaway = """
    <div class="takeaway">
        <strong>Key Takeaway:</strong> Different heads focus on different relationships.
        Head 1 might track syntax; head 2 semantics. The average shows the combined picture.
    </div>
    """
    st.markdown(takeaway, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 5 - FEEDFORWARD NETWORK
# ══════════════════════════════════════════════
with tabs[4]:
    st.markdown("### Feedforward Network (FFN)")

    card_html = """
    <div class="concept-card">
        <h4>What happens here?</h4>
        <p>After attention, each token independently passes through two linear layers
        with a ReLU activation: FFN(x) = ReLU(xW1 + b1)W2 + b2.
        This adds non-linearity and capacity.</p>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

    mha_out, _, _ = multi_head_attention(emb_pe, n_heads, seed=42)
    X_ffn_in = layer_norm(emb_pe + mha_out)
    ffn_out = ffn(X_ffn_in, seed=99)

    col1, col2 = st.columns(2)
    with col1:
        fig = heatmap_fig(X_ffn_in, ["d{}".format(i) for i in range(d_model)], tokens,
                          "Input to FFN", colorscale="Cividis")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = heatmap_fig(ffn_out, ["d{}".format(i) for i in range(d_model)], tokens,
                          "Output of FFN", colorscale="Cividis")
        st.plotly_chart(fig, use_container_width=True)

    norms_in = np.linalg.norm(X_ffn_in, axis=1)
    norms_out = np.linalg.norm(ffn_out, axis=1)
    fig_norm = go.Figure()
    fig_norm.add_trace(go.Bar(name="Before FFN", x=tokens, y=norms_in, marker_color="#a78bfa"))
    fig_norm.add_trace(go.Bar(name="After FFN", x=tokens, y=norms_out, marker_color="#34d399"))
    fig_norm.update_layout(barmode="group", title="L2 Norm of Token Representations",
                           **LAYOUT_DEFAULTS)
    st.plotly_chart(fig_norm, use_container_width=True)

    takeaway = """
    <div class="takeaway">
        <strong>Key Takeaway:</strong> The FFN is where most memory of the model lives.
        It transforms each token representation independently,
        often dramatically changing magnitude.
    </div>
    """
    st.markdown(takeaway, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 6 - RESIDUAL AND LAYER NORM
# ══════════════════════════════════════════════
with tabs[5]:
    st.markdown("### Residual Connections and Layer Normalization")

    card_html = """
    <div class="concept-card">
        <h4>What happens here?</h4>
        <p>Residual: output = LayerNorm(x + sublayer(x)). The skip connection preserves
        original information and stabilizes gradients.
        LayerNorm normalizes across the embedding dimension.</p>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

    mha_out_r, _, _ = multi_head_attention(emb_pe, n_heads, seed=42)
    X_raw = emb_pe
    X_residual = emb_pe + mha_out_r
    X_normed = layer_norm(X_residual)

    col1, col2, col3 = st.columns(3)
    with col1:
        fig = heatmap_fig(X_raw, ["d{}".format(i) for i in range(d_model)], tokens,
                          "Input X (before)", colorscale="Blues")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = heatmap_fig(X_residual, ["d{}".format(i) for i in range(d_model)], tokens,
                          "X + Attention (residual)", colorscale="Oranges")
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        fig = heatmap_fig(X_normed, ["d{}".format(i) for i in range(d_model)], tokens,
                          "LayerNorm(X + Attention)", colorscale="Greens")
        st.plotly_chart(fig, use_container_width=True)

    stages = {"Input": X_raw, "After Residual": X_residual, "After LN": X_normed}
    means = {k: v.mean(axis=1) for k, v in stages.items()}
    stds  = {k: v.std(axis=1)  for k, v in stages.items()}

    col_a, col_b = st.columns(2)
    with col_a:
        fig_m = go.Figure()
        colors = ["#38bdf8", "#fb923c", "#34d399"]
        for c, (k, v) in zip(colors, means.items()):
            fig_m.add_trace(go.Bar(name=k, x=tokens, y=v, marker_color=c))
        fig_m.update_layout(barmode="group", title="Mean per Token (per stage)", **LAYOUT_DEFAULTS)
        st.plotly_chart(fig_m, use_container_width=True)

    with col_b:
        fig_s = go.Figure()
        for c, (k, v) in zip(colors, stds.items()):
            fig_s.add_trace(go.Bar(name=k, x=tokens, y=v, marker_color=c))
        fig_s.update_layout(barmode="group", title="Std per Token (per stage)", **LAYOUT_DEFAULTS)
        st.plotly_chart(fig_s, use_container_width=True)

    takeaway = """
    <div class="takeaway">
        <strong>Key Takeaway:</strong> LayerNorm forces mean near 0 and std near 1,
        preventing internal covariate shift. The residual ensures gradients flow
        smoothly even in very deep stacks.
    </div>
    """
    st.markdown(takeaway, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# TAB 7 - LAYER-WISE REPRESENTATION
# ══════════════════════════════════════════════
with tabs[6]:
    st.markdown("### Stacking Layers and Contextual Representation")

    card_html = """
    <div class="concept-card">
        <h4>What happens here?</h4>
        <p>Each Transformer layer refines token representations. Early layers capture
        local syntax; later layers build rich semantic, contextual understanding.</p>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

    all_reps = [emb_pe] + [h[0] for h in layer_history]
    layer_labels = ["Input"] + ["Layer {}".format(i + 1) for i in range(n_layers)]

    track_idx = st.selectbox(
        "Track token across layers",
        range(seq_len),
        format_func=lambda i: "{}: {}".format(i, tokens[i]),
        key="track"
    )

    token_evol = np.array([r[track_idx] for r in all_reps])
    fig_evol = heatmap_fig(
        token_evol,
        ["d{}".format(i) for i in range(d_model)],
        layer_labels,
        "Representation of '{}' across layers".format(tokens[track_idx]),
        colorscale="Spectral"
    )
    st.plotly_chart(fig_evol, use_container_width=True)

    st.markdown("**L2 norm trajectory per token across layers**")
    fig_traj = go.Figure()
    palette = px.colors.qualitative.Plotly
    for ti, tok in enumerate(tokens):
        norms = [np.linalg.norm(r[ti]) for r in all_reps]
        fig_traj.add_trace(go.Scatter(
            x=layer_labels, y=norms,
            mode="lines+markers",
            name=tok,
            line=dict(color=palette[ti % len(palette)], width=2),
            marker=dict(size=6),
        ))
    fig_traj.update_layout(
        title="L2 Norm of Each Token Representation vs Layer Depth",
        xaxis_title="Layer", yaxis_title="L2 Norm",
        **LAYOUT_DEFAULTS
    )
    st.plotly_chart(fig_traj, use_container_width=True)

    st.markdown("**Cosine similarity between all token pairs at each layer**")
    selected_layer_label = st.selectbox(
        "Select Layer", layer_labels, index=0, key="layer_select"
    )
    selected_layer_idx = layer_labels.index(selected_layer_label)
    rep = all_reps[selected_layer_idx]
    norms_rep = np.linalg.norm(rep, axis=1, keepdims=True) + 1e-9
    rep_norm = rep / norms_rep
    cos_sim = rep_norm @ rep_norm.T

    fig_cos = heatmap_fig(cos_sim, tokens, tokens,
                          "Cosine Similarity @ {}".format(layer_labels[selected_layer_idx]),
                          colorscale="RdBu")
    st.plotly_chart(fig_cos, use_container_width=True)

    takeaway = """
    <div class="takeaway">
        <strong>Key Takeaway:</strong> As layers deepen, identical or semantically related tokens
        become more similar in representation space — the model builds shared context
        across the sentence.
    </div>
    """
    st.markdown(takeaway, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#475569; font-size:0.8rem;'>"
    "Transformer Visualizer - Class Activity - Built with Streamlit and Plotly</p>",
    unsafe_allow_html=True
)