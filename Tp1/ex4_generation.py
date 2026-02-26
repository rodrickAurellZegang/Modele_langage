import time

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# ═════════════════════════════════════════════════════════════════════════════
# Q5.a — Configuration : seed, modèle, tokenizer
# ═════════════════════════════════════════════════════════════════════════════
SEED = 42           # Seed global pour la reproductibilité
MAX_LENGTH = 50     # Longueur maximale de la séquence générée
PROMPT = "The future of artificial intelligence is"

torch.manual_seed(SEED)
model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model.eval()

inputs = tokenizer(PROMPT, return_tensors="pt")

print()


def decode(output_ids) -> str:
    """Décode la sortie du modèle en texte lisible."""
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


# ═════════════════════════════════════════════════════════════════════════════
# Q5.b — Décodage glouton (greedy decoding)
# ═════════════════════════════════════════════════════════════════════════════
for run in range(1, 4):
    torch.manual_seed(SEED)
    outputs = model.generate(**inputs, max_length=MAX_LENGTH)
    print(f"[Run {run}] {decode(outputs)}")
print()

# ═════════════════════════════════════════════════════════════════════════════
# Q5.c — Sampling (T=0.7, top-k=50, top-p=0.95)
# ═════════════════════════════════════════════════════════════════════════════

def generate_sample(
    seed: int,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    max_length: int = MAX_LENGTH,
) -> str:
    """Génère du texte avec sampling et paramètres configurables."""
    torch.manual_seed(seed)
    out = model.generate(
        **inputs,
        max_length=max_length,
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
    return decode(out)

for s in [1, 2, 3, 4, 5]:
    print(f"[SEED {s}] {generate_sample(s)}")
print()

# ═════════════════════════════════════════════════════════════════════════════
# Q5.d — Pénalité de répétition
# ═════════════════════════════════════════════════════════════════════════════

text_no_penalty = generate_sample(1, repetition_penalty=1.0)
text_with_penalty = generate_sample(1, repetition_penalty=2.0)
print(f"Sans pénalité  (rp=1.0) : {text_no_penalty}")
print()
print(f"Avec pénalité  (rp=2.0) : {text_with_penalty}")
print()

# ═════════════════════════════════════════════════════════════════════════════
# Q5.e — Températures extrêmes
# ═════════════════════════════════════════════════════════════════════════════
text_low_t = generate_sample(SEED, temperature=0.1)
text_high_t = generate_sample(SEED, temperature=2.0)
print(f"T=0.1 : {text_low_t}")
print()
print(f"T=2.0 : {text_high_t}")
print()

# ═════════════════════════════════════════════════════════════════════════════
# Q5.f — Beam search (num_beams=5)
# ═════════════════════════════════════════════════════════════════════════════

torch.manual_seed(SEED)
out_beam5 = model.generate(
    **inputs,
    max_length=MAX_LENGTH,
    num_beams=5,
    early_stopping=True,
)
txt_beam5 = decode(out_beam5)
print(f"Beam-5 : {txt_beam5}")
print()

# ═════════════════════════════════════════════════════════════════════════════
# Q5.g — Impact du nombre de beams sur le temps de génération
# ═════════════════════════════════════════════════════════════════════════════

print(f"{'num_beams':>10}  {'temps (s)':>10}  Texte généré")
print("-" * 65)
for nb in [5, 10, 20]:
    torch.manual_seed(SEED)
    t0 = time.perf_counter()
    out_beam = model.generate(
        **inputs,
        max_length=MAX_LENGTH,
        num_beams=nb,
        early_stopping=True,
    )
    elapsed = time.perf_counter() - t0
    txt = decode(out_beam)
    print(f"{nb:>10}  {elapsed:>10.3f}  {txt}")
print()
