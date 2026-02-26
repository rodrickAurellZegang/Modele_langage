from transformers import GPT2Tokenizer

# ── Chargement du tokenizer ───────────────────────────────────────────────────
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# ═════════════════════════════════════════════════════════════════════════════
# Q2.a — Tokens de la phrase 1
# ═════════════════════════════════════════════════════════════════════════════
phrase = "Artificial intelligence is metamorphosing the world!"
tokens = tokenizer.tokenize(phrase)
print(phrase)
print(tokens)
print()


# ═════════════════════════════════════════════════════════════════════════════
# Q2.b — Token IDs et décodage individuel
# ═════════════════════════════════════════════════════════════════════════════
token_ids = tokenizer.encode(phrase)
print("Token IDs :", token_ids)
print(f"{'ID':>8}  {'Token décodé (repr)':35}  Remarque")

for tok, tid in zip(tokens, token_ids):
    txt = tokenizer.decode([tid])
    if txt.startswith(" "):
        remarque = "espace initial (marqueur de mot)"
    elif txt in ("!", ".", ",", "?", ";", ":"):
        remarque = "ponctuation"
    elif txt == txt.upper() and txt.isalpha():
        remarque = "majuscules"
    else:
        remarque = ""
    print(f"  {tid:>6}  {repr(txt):35}  {remarque}")
print()

# ═════════════════════════════════════════════════════════════════════════════
# Q2.d — Mot long : antidisestablishmentarianism
# ═════════════════════════════════════════════════════════════════════════════
phrase2 = (
    "GPT models use BPE tokenization to process unusual words "
    "like antidisestablishmentarianism."
)
tokens2 = tokenizer.tokenize(phrase2)

print(f"Phrase : {phrase2!r}")
print(tokens2)
print()

# On ré-tokenise le mot seul (précédé d'un espace, comme il apparaîtrait en milieu de phrase)
long_word = "antidisestablishmentarianism"
long_word_tokens = tokenizer.tokenize(" " + long_word)
print(f"Sous-tokens du mot '{long_word}' :")
print(long_word_tokens)
print(f"Nombre de sous-tokens : {len(long_word_tokens)}")
