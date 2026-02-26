
import os

import plotly.express as px
from sklearn.decomposition import PCA
from transformers import GPT2Model

# ── Dossier de sortie (même répertoire que ce script) ────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Chargement du modèle ──────────────────────────────────────────────────────
print("Chargement du modèle GPT-2…")
model = GPT2Model.from_pretrained("gpt2")
model.eval()

# ═════════════════════════════════════════════════════════════════════════════
# Q3.a — Shape + infos de configuration
# ═════════════════════════════════════════════════════════════════════════════
# Dans GPT-2, les embeddings positionnels appris sont stockés dans wpe (word position embeddings)
position_embedding = model.wpe.weight   # Tensor (n_positions, n_embd)
print("Shape position embeddings :", position_embedding.size())
print("n_embd                    :", model.config.n_embd)
print("n_positions               :", model.config.n_positions)
print()


def make_pca_figure(n: int, title: str):
    """Extrait les n premières positions, applique une PCA 2D, retourne la figure Plotly."""
    pos_matrix = position_embedding[:n].detach().cpu().numpy()
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(pos_matrix)

    fig = px.scatter(
        x=reduced[:, 0],
        y=reduced[:, 1],
        text=[str(i) for i in range(n)],
        color=list(range(n)),
        color_continuous_scale="Viridis",
        title=title,
        labels={"x": "PCA 1", "y": "PCA 2", "color": "Position"},
    )
    fig.update_traces(textposition="top center", marker=dict(size=7))
    fig.update_layout(width=900, height=650)
    return fig, pca.explained_variance_ratio_


# ═════════════════════════════════════════════════════════════════════════════
# Q3.b — PCA positions 0–49
# ═════════════════════════════════════════════════════════════════════════════

fig_50, var_50 = make_pca_figure(
    50,
    "Encodages positionnels GPT-2 (PCA, positions 0–49)",
)
out_50 = os.path.join(SCRIPT_DIR, "positions_50.html")
fig_50.write_html(out_50)
print(f"Fichier sauvegardé : {out_50}")
print(
    f"Variance expliquée : PC1={var_50[0]:.2%}, PC2={var_50[1]:.2%} "
    f"(total={sum(var_50):.2%})"
)
print()

# ═════════════════════════════════════════════════════════════════════════════
# Q3.c — PCA positions 0–199
# ═════════════════════════════════════════════════════════════════════════════
fig_200, var_200 = make_pca_figure(
    200,
    "Encodages positionnels GPT-2 (PCA, positions 0–199)",
)
out_200 = os.path.join(SCRIPT_DIR, "positions_200.html")
fig_200.write_html(out_200)
print(f"Fichier sauvegardé : {out_200}")
print(
    f"Variance expliquée : PC1={var_200[0]:.2%}, PC2={var_200[1]:.2%} "
    f"(total={sum(var_200):.2%})"
)
