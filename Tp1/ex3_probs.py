
import math
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# ── Chargement du modèle ──────────────────────────────────────────────────────
model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model.eval()


# ── Fonctions utilitaires ─────────────────────────────────────────────────────

def compute_token_probs(phrase: str):
    """
    Retourne pour chaque token t >= 1 la probabilité conditionnelle
    P(token_t | token_0 ... token_{t-1}) telle qu'estimée par GPT-2.

    Alignement : les logits à la position (t-1) produisent la distribution
    sur le token à la position t, car le modèle est causal (chaque token
    prédit le suivant).
    """
    inputs = tokenizer(phrase, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits          # (1, seq_len, vocab_size)
    probs = torch.softmax(logits, dim=-1)
    input_ids = inputs["input_ids"][0]

    results = []
    for t in range(1, len(input_ids)):
        tok_id = input_ids[t].item()
        p = probs[0, t - 1, tok_id].item()
        tok_text = tokenizer.decode([tok_id])
        results.append((t, tok_text, tok_id, p))
    return results


def compute_perplexity(phrase: str):
    """
    Retourne (total_logp, avg_neg_logp, perplexity) pour une phrase.
    Utilise les log-softmax pour éviter tout sous-flux numérique.
    """
    inputs = tokenizer(phrase, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    log_probs = torch.log_softmax(outputs.logits, dim=-1)   # (1, seq_len, vocab)
    input_ids = inputs["input_ids"][0]

    total_logp = 0.0
    n = 0
    for t in range(1, len(input_ids)):
        tok_id = input_ids[t].item()
        lp = log_probs[0, t - 1, tok_id].item()
        total_logp += lp
        n += 1

    avg_neg_logp = -total_logp / n if n > 0 else float("inf")
    ppl = math.exp(avg_neg_logp)
    return total_logp, avg_neg_logp, ppl


# ═════════════════════════════════════════════════════════════════════════════
# Q4.a — Probabilités conditionnelles token par token
# ═════════════════════════════════════════════════════════════════════════════
phrase1 = "Artificial intelligence is fascinating."

print(f"Phrase : {phrase1!r}")
print()
print(f"{'t':>3}  {'Token décodé':25}  {'ID':>6}  {'P(t | contexte)':>16}")
print()
for t, tok_text, tok_id, p in compute_token_probs(phrase1):
    print(f"{t:>3}  {repr(tok_text):25}  {tok_id:>6}  {p:>16.4e}")
print()

# ═════════════════════════════════════════════════════════════════════════════
# Q4.b — Log-probabilité totale & perplexité
# ═════════════════════════════════════════════════════════════════════════════
total_logp, avg_neg_logp, ppl = compute_perplexity(phrase1)
print(f"Phrase           : {phrase1!r}")
print(f"total_logp       : {total_logp:.4f}")
print(f"avg_neg_logp     : {avg_neg_logp:.4f}")
print(f"perplexity       : {ppl:.2f}")
print()

# ═════════════════════════════════════════════════════════════════════════════
# Q4.c — Comparaison grammaticale vs. désordonnée
# ═════════════════════════════════════════════════════════════════════════════
phrase_disorder = "Artificial fascinating intelligence is."
_, _, ppl_disorder = compute_perplexity(phrase_disorder)
print(f"Phrase normale    ({phrase1!r})")
print(f"  → perplexity    : {ppl:.2f}")
print(f"Phrase désordonnée ({phrase_disorder!r})")
print(f"  → perplexity    : {ppl_disorder:.2f}")
print()

# ═════════════════════════════════════════════════════════════════════════════
# Q4.d — Phrase en français
# ═════════════════════════════════════════════════════════════════════════════
phrase_fr = "L'intelligence artificielle est fascinante."
_, _, ppl_fr = compute_perplexity(phrase_fr)
print(f"Phrase (FR)      : {phrase_fr!r}")
print(f"  → perplexity   : {ppl_fr:.2f}")
print()

# ═════════════════════════════════════════════════════════════════════════════
# Q4.e — Top-10 tokens suivants pour un préfixe
# ═════════════════════════════════════════════════════════════════════════════
prefix = "Artificial intelligence is"
inp = tokenizer(prefix, return_tensors="pt")
with torch.no_grad():
    out = model(**inp)
    logits2 = out.logits   # (1, seq_len, vocab_size)

# Dernier pas de temps → distribution sur le prochain token
last_logits = logits2[0, -1, :]
last_probs = torch.softmax(last_logits, dim=-1)

topk = 10
vals, idx = torch.topk(last_probs, k=topk)
print(f"{'Rang':>4}  {'Token':25}  {'P':>10}")
print()
for rank, (p, tid) in enumerate(zip(vals.tolist(), idx.tolist()), 1):
    print(f"{rank:>4}  {repr(tokenizer.decode([tid])):25}  {p:.4e}")
