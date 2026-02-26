# TP1 — Modèles de langage : Transformers & HuggingFace

**Nom / Prénom :** Zegang Rodrick-Aurell  
**Date :** 26 février 2026  
**Cours :** CL4 — Modèles de langage (Julien Romero)

---

## En-tête (Q1.b)

### Environnement et installation

```bash
# 1. Créer et activer le virtualenv (Python 3.11)
python3.11 -m venv .venv
source .venv/bin/activate        # macOS / Linux

# 2. Installer les dépendances
pip install -r TP1/requirements.txt

# 3. Exécuter les scripts
python TP1/ex1_tokenizer.py
python TP1/ex2_positions.py
python TP1/ex3_probs.py
python TP1/ex4_generation.py
```

### Versions

| Composant | Version |
|---|---|
| OS | macOS 26.3 (x86_64) |
| Python | 3.11.14 |
| torch | 2.2.2 |
| transformers | 4.57.6 |
| tokenizers | 0.22.2 |
| plotly | 6.5.2 |
| scikit-learn | 1.8.0 |
| numpy | 1.26.4 |
| pandas | 3.0.1 |

**Seed utilisé pour les expériences de génération (Exercice 5) :** `42`

---

## Exercice 2 — Découverte du tokenizer GPT-2

### Q2.a — Tokenisation de la phrase 1

**Commande :**
```bash
python TP1/ex1_tokenizer.py
```

**Sortie obtenue :**
```
['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġmet', 'amorph', 'osing', 'Ġthe', 'Ġworld', '!']
```

**Capture d'écran :**

![Sortie terminale Q2.a — liste des tokens](img/ex1_tokens.png)

**Explication du préfixe `Ġ` :**  
Le symbole `Ġ` (U+0120, "Latin Small Letter G with cedilla") est la convention utilisée par le tokenizer BPE de GPT-2 pour encoder un **espace précédant un mot**. Lorsqu'un token commence par `Ġ`, cela signifie qu'il est précédé d'un espace dans le texte original, autrement dit qu'il débute un nouveau mot. Cette astuce permet de distinguer, par exemple, `'is'` (fragment de milieu de mot) de `'Ġis'` (le mot "is" précédé d'un espace). Les tokens sans `Ġ` comme `'Art'` ou `'ificial'` sont des **sous-mots internes** qui se rattachent au token précédent sans espace.

---

### Q2.b — Token IDs et décodage individuel

**Token IDs :**
```
[8001, 9542, 4430, 318, 1138, 37670, 2752, 262, 995, 0]
```

**Tableau récapitulatif (10 tokens) :**

| Token décodé | ID | Remarque |
|---|---|---|
| `'Art'` | 8001 | Premier sous-mot, pas d'espace |
| `'ificial'` | 9542 | Suite du premier mot |
| `' intelligence'` | 4430 | Espace initial → nouveau mot |
| `' is'` | 318 | Espace initial → nouveau mot |
| `' met'` | 1138 | Espace initial → début de "metamorphosing" |
| `'amorph'` | 37670 | Sous-mot interne |
| `'osing'` | 2752 | Sous-mot interne |
| `' the'` | 262 | Espace initial → nouveau mot |
| `' world'` | 995 | Espace initial → nouveau mot |
| `'!'` | 0 | Ponctuation, ID=0 |

**Différence entre tokens et token IDs :**  
Un **token** est la représentation textuelle d'un fragment (sous-mot, caractère ou mot entier), tel que `' intelligence'`. Un **token ID** est l'**entier unique** qui identifie ce token dans le vocabulaire du modèle (ici un vocabulaire de 50 257 entrées pour GPT-2). Le modèle ne manipule que les IDs en interne ; les tokens textuels ne servent qu'à la lecture humaine. La correspondance est biunivoque : chaque token a exactement un ID, et inversement.

---

### Q2.c — Observations sur la tokenisation GPT-2

En analysant les tokens générés pour les deux phrases, trois observations concrètes se dégagent :

1. **Les mots courants sont des tokens entiers.** Des mots fréquents comme `' is'`, `' the'`, `' use'`, `' to'` sont encodés en un seul token. BPE a fusionné ces séquences car elles apparaissent très souvent dans le corpus d'entraînement.

2. **Les mots rares ou longs sont découpés en sous-mots.** `'Artificial'` → `['Art', 'ificial']` et `'metamorphosing'` → `[' met', 'amorph', 'osing']`. BPE n'a jamais vu ces séquences assez souvent pour les stocker comme un seul token. En revanche, des fragments comme `'amorph'` ou `'osing'` se retrouvent dans d'autres mots (`amorphous`, `composing`) et ont été fusionnés progressivement.

3. **La ponctuation et les espaces sont traités séparément.** Le `'!'` en fin de phrase reçoit son propre token (ID 0) sans espace, tandis que les mots qui suivent un espace dans la phrase portent tous le préfixe `Ġ`. Cela correspond directement à la logique BPE : au départ, chaque caractère est un token distinct, et les fusions ne se font que sur les paires les plus fréquentes — les espaces ne fusionnent que lorsqu'ils précèdent des lettres très communes.

---

### Q2.d — Tokenisation du mot long `antidisestablishmentarianism`

**Sortie :**
```
Sous-tokens du mot 'antidisestablishmentarianism' :
['Ġant', 'idis', 'establishment', 'arian', 'ism']
Nombre de sous-tokens : 5
```

**Explication :**  
Le mot `antidisestablishmentarianism` est extrêmement rare en anglais ; il n'apparaît (presque) jamais tel quel dans un corpus de textes web. BPE, en partant des caractères puis en fusionnant les paires les plus fréquentes, n'a jamais atteint le seuil nécessaire pour créer un token complet pour ce mot. En revanche, les fragments `'establishment'`, `'arian'`, `'ism'` sont des sous-mots très courants en anglais (dans les mots *establishment*, *parliamentarian*, *capitalism*, etc.) et ont été fusionnés tôt dans l'algorithme BPE. Le découpage final en 5 sous-tokens reflète donc la réutilisation maximale de **fragments fréquents** déjà présents dans le vocabulaire.

---

## Exercice 3 — Analyse des encodages positionnels dans GPT-2

### Q3.a — Shape de la matrice et infos de configuration

**Sortie :**
```
Shape position embeddings : torch.Size([1024, 768])
n_embd                    : 768
n_positions               : 1024
```

**Interprétation de la shape `[1024, 768]` :**  
La matrice des embeddings positionnels a **1024 lignes** (une par position dans la séquence, de 0 à 1023) et **768 colonnes** (la dimension des embeddings, identique à celle des embeddings de tokens). Chaque ligne est le vecteur appris associé à une position donnée dans le contexte.

**Signification de `n_positions = 1024` :**  
Pour un modèle de langage causal comme GPT-2, `n_positions` est la **taille maximale du contexte** : le modèle ne peut jamais traiter une séquence de plus de 1 024 tokens en une seule passe. Au-delà, il faudrait tronquer le texte ou utiliser des mécanismes d'extension de contexte. Cette limite explique pourquoi les LLMs plus récents (GPT-4, LLaMA 3 avec 128 k tokens de contexte) ont dû innover sur l'encodage positionnel (RoPE, ALiBi).

---

### Q3.b — Visualisation PCA (positions 0–49)

**Capture d'écran :**

![PCA encodages positionnels GPT-2 — positions 0 à 49](img/pca_50.png)

**Variance expliquée :** PC1 = 51.27 %, PC2 = 34.08 % → total = **85.35 %**

**Observations :**  
Sur les 50 premières positions, le nuage de points présente une **trajectoire continue** : les positions se succèdent dans un ordre globalement régulier, sans saut brutal entre des positions voisines. On distingue une légère courbe ou spirale, signe que les embeddings positionnels encodent une progression graduée. Les positions basses (0–10) et hautes (40–49) tendent à se trouver dans des régions distinctes de l'espace 2D, ce qui confirme que le modèle a appris à différencier les positions proches du début de la séquence de celles qui en sont éloignées.

**Intérêt de la PCA :**  
Les embeddings positionnels vivent dans un espace de dimension 768. La PCA projette ces vecteurs sur les deux directions de variance maximale, permettant une visualisation lisible. Ici, deux composantes capturent 85 % de la variance totale, ce qui indique que la structure principale de ces embeddings est essentiellement **bi-dimensionnelle** — le modèle encode la position principalement selon deux axes.

---

### Q3.c — Visualisation PCA (positions 0–199)

**Capture d'écran :**

![PCA encodages positionnels GPT-2 — positions 0 à 200](img/pca_200.png)

**Variance expliquée :** PC1 = 53.49 %, PC2 = 29.07 % → total = **82.55 %**

**Comparaison 0–50 vs. 0–200 :**  
Avec 200 positions, la structure globale reste similaire mais la trajectoire est **plus longue et plus dense**. Les positions individuelles sont plus proches les unes des autres dans le graphe (le nuage est plus serré), ce qui rend les étiquettes moins lisibles. On observe que la courbe continue de s'enrouler ou de se déployer, suggérant une **structure hélico-spirale** dans l'espace original.

**Hypothèse :**  
La légère baisse de variance totale expliquée (85.35 % → 82.55 %) indique que pour les positions plus éloignées, la troisième dimension et les suivantes deviennent légèrement plus importantes. Cela suggère que GPT-2 utilise un encodage positionnel qui, pour les grandes distances, requiert davantage de dimensions pour distinguer les positions. En d'autres termes, les positions proches (0–50) sont bien séparables en 2D, mais à plus grande échelle (0–200), la complexité de la représentation augmente légèrement — le modèle "utilise" plus de dimensions pour encoder des différences de position sur de longues distances.

---

## Exercice 4 — Probabilités et génération de texte avec GPT-2

### Q4.a — Probabilités conditionnelles token par token

**Phrase :** `"Artificial intelligence is fascinating."`

**Sortie (extrait représentatif) :**
```
  t  Token décodé                   ID   P(t | contexte)
-----------------------------------------------------------------
  1  'ificial'                    9542        1.9197e-05
  2  ' intelligence'              4430        1.5045e-01
  3  ' is'                         318        1.9545e-01
  4  ' fascinating'              13899        6.5043e-04
  5  '.'                            13        1.7734e-01
```

**Explication de l'alignement `logits[t-1] → token[t]` :**  
GPT-2 est un modèle **causal (auto-régressif)** : à la position `t-1`, les logits produits représentent la distribution de probabilité sur le **prochain** token, c'est-à-dire le token à la position `t`. En d'autres termes, après avoir vu les tokens `w_0, w_1, …, w_{t-1}`, le modèle prédit `w_t`. On lit donc `P(w_t | w_0…w_{t-1})` dans `logits[0, t-1, :]` (après softmax). C'est pourquoi on commence la boucle à `t=1` (le premier token n'a pas de contexte précédent à prédire) et on décale d'un indice entre position des logits et position du token observé.

---

### Q4.b — Log-probabilité totale et perplexité

**Résultats :**
```
total_logp   : -23.4549
avg_neg_logp :   4.6910
perplexity   : 108.96
```

**Interprétation de la perplexité :**  
La perplexité mesure à quel point un modèle est "surpris" par une séquence. Formellement, c'est l'exponentielle de la log-probabilité négative moyenne par token :

$$\text{PPL} = \exp\!\left(-\frac{1}{N}\sum_{t=1}^{N} \log P(w_t \mid w_{<t})\right)$$

Une perplexité de **108.96** signifie que, en moyenne, le modèle hésite entre environ 109 tokens également probables à chaque étape. Plus la perplexité est basse, meilleur est le modèle : une perplexité de 1 correspondrait à une certitude absolue, et une valeur élevée signifie que la phrase est "surprenante" pour le modèle. Intuitivement, GPT-2 trouve cette phrase raisonnablement probable (les mots courants `' is'` et `'.'` ont des probabilités ~0.19 et ~0.18), mais est peu sûr du mot `' fascinating'` (P ≈ 6.5e-4), ce qui tire la perplexité vers le haut.

---

### Q4.c — Comparaison ordre grammatical vs. désordonnée

| Phrase | Perplexité |
|---|---|
| `"Artificial intelligence is fascinating."` | **108.96** |
| `"Artificial fascinating intelligence is."` | **4 595.92** |

**Commentaire :**  
La phrase désordonnée a une perplexité **42 fois plus élevée**. GPT-2 a été entraîné sur des textes anglais naturels où les patterns grammaticaux (`sujet + verbe + attribut`) sont omniprésents. La séquence `"fascinating intelligence is"` viole les régularités syntaxiques apprises : après le token `' fascinating'`, voir `' intelligence'` est très improbable dans le corpus d'entraînement. Le modèle attribue donc des probabilités conditionnelles très faibles à chaque étape de la phrase désordonnée, d'où une perplexité explosive. Cela montre que GPT-2 a bien internalisé les structures grammaticales de l'anglais, même sans règles explicites.

---

### Q4.d — Phrase en français

| Phrase | Perplexité |
|---|---|
| `"Artificial intelligence is fascinating."` (EN) | **108.96** |
| `"L'intelligence artificielle est fascinante."` (FR) | **383.04** |

**Analyse :**  
La phrase française a une perplexité **3.5 fois plus élevée** que son équivalent anglais. GPT-2 a été entraîné quasi-exclusivement sur des textes anglais (corpus WebText). Le français est donc une langue très peu représentée dans ses données d'entraînement. Conséquences :
- Les tokens français (`'est'`, `'fascinante'`) sont rares dans le vocabulaire BPE de GPT-2 (qui a été optimisé pour l'anglais).
- La phrase est syntaxiquement correcte en français, mais le modèle n'a pas appris les cooccurrences françaises.
- La perplexité reste "modérée" (383 vs. >10 000 pour du texte aléatoire) car certains tokens comme `"L'"`, `"intelligence"`, `"artificielle"` apparaissent dans des textes anglais intégrant des mots français.

---

### Q4.e — Top-10 tokens suivants pour `"Artificial intelligence is"`

**Sortie :**
```
Rang  Token                               P
---------------------------------------------
   1  ' a'                       1.2045e-01
   2  ' the'                     5.2542e-02
   3  ' not'                     4.3237e-02
   4  ' an'                      3.0922e-02
   5  ' now'                     2.0619e-02
   6  ' one'                     1.8905e-02
   7  ' also'                    1.8803e-02
   8  ' already'                 1.7162e-02
   9  ' becoming'                1.6062e-02
  10  ' just'                    1.4221e-02
```

**Commentaire :**  
Le top-10 est **très plausible** : après `"Artificial intelligence is"`, les suites naturelles sont des déterminants (`' a'`, `' the'`, `' an'`) ou des adverbes (`' not'`, `' now'`, `' also'`). Le token le plus probable `' a'` (P ≈ 12 %) correspond à des constructions courantes comme *"AI is a transformative technology"*. On n'observe pas de ponctuation dans ce top-10, car le modèle anticipe que la phrase n'est pas terminée. `' becoming'` (rang 9) est particulièrement intéressant : il reflète le discours contemporain sur l'IA qui "becomes" quelque chose. Aucun token avec espace manquant ne figure dans la liste, confirmant que le vocabulaire BPE encode systématiquement l'espace initial pour les débuts de mots.

---

## Exercice 5 — Méthodes de génération avec GPT-2

### Q5.a — Seed et configuration

**Seed utilisé : `42`**

**Justification :** Fixer un seed avec `torch.manual_seed(42)` rend l'initialisation du générateur de nombres aléatoires de PyTorch **déterministe**. Cela garantit que pour un même seed et les mêmes paramètres de génération, on obtient exactement le même texte à chaque exécution. C'est indispensable pour la **reproductibilité scientifique** : quelqu'un d'autre sur la même machine avec le même code peut vérifier nos résultats.

---

### Q5.b — Décodage glouton (Greedy decoding)

**Texte généré (3 runs identiques) :**
```
The future of artificial intelligence is uncertain.

"We're not sure what the future will look like," said Dr. Michael S. Schoenfeld,
a professor of computer science at the University of California, Berkeley.
"But we're not
```

**Capture d'écran :**

![Sortie terminale Q5.b — greedy decoding](img/ex5_greedy.png)

**Les 3 runs sont-ils identiques ? Explication :**  
Oui, les 3 runs produisent **exactement le même texte**. Le décodage glouton (greedy) est **déterministe** par construction : à chaque étape, on choisit le token avec la probabilité maximale, sans aucun tirage aléatoire. Le seed ne change donc rien ici — quel que soit le seed, greedy prend toujours le même chemin. C'est à la fois un avantage (reproductibilité totale) et un inconvénient (génération monotone, toujours identique).

---

### Q5.c — Sampling (T=0.7, top-k=50, top-p=0.95) — 5 générations

**Sorties (2 exemples représentatifs) :**

```
[SEED 1] The future of artificial intelligence is uncertain. "There's a lot of talk about
how to make artificial intelligence better," says Eric Johnson, a professor at the
University of California, Los Angeles, who has studied artificial intelligence for
more than 40 years.

[SEED 3] The future of artificial intelligence is far from certain.
"Our best bet is to have something that will make people smarter, and that will be a
lot of things," said Dr. Robert S. Noll, a professor of computer science at...
```

**Comparaison avec le greedy :**  
Contrairement au greedy qui génère toujours le même texte, le sampling produit des variations à chaque seed : des mots différents (`"uncertain"` → `"far from certain"`), des tournures distinctes, et même des idées différentes. La cohérence reste bonne (syntaxe correcte, thème maintenu) mais les textes sont moins génériques. Les répétitions sont rares grâce à top-p qui exclut les tokens peu probables.

**Rôle des paramètres :**
- **Température (T=0.7)** : Divise les logits par 0.7 avant le softmax, ce qui "pique" la distribution (réduit l'entropie). Le modèle favorise les tokens probables sans tomber dans la répétition du greedy.
- **Top-k (=50)** : Restreint le tirage aux 50 tokens les plus probables, éliminant les tokens aberrants.
- **Top-p (=0.95)** : Sélectionne le plus petit ensemble de tokens dont la probabilité cumulée atteint 95 %, adaptant dynamiquement le nombre de candidats à la distribution du moment.

---

### Q5.d — Pénalité de répétition

**Sans pénalité (rp=1.0, seed=1) :**
```
The future of artificial intelligence is uncertain. "There's a lot of talk about how
to make artificial intelligence better," says Eric Johnson, a professor at the
University of California, Los Angeles, who has studied artificial intelligence for
more than 40 years.
```

**Avec pénalité (rp=2.0, seed=1) :**
```
The future of artificial intelligence is uncertain. "There's a lot to learn from how
people interact with each other," says Eric Johnson, an expert in AI at the
University Of California Irvine who has studied neural networks for more than 30 years
and recently published...
```

**Commentaire :**  
Avec `rp=2.0`, les tokens déjà générés voient leur logit divisé par 2.0 à chaque réutilisation. On observe effectivement que le mot `"artificial intelligence"` n'est pas répété deux fois dans la version pénalisée (alors qu'il apparaît trois fois dans la version sans pénalité). L'effet secondaire visible est un léger changement de sens (passage de `"talk about how to make AI better"` à `"learn from how people interact"`), ce qui suggère que la pénalité force le modèle à explorer des tokens moins attendus pour éviter les répétitions.

---

### Q5.e — Températures extrêmes

**T=0.1 (seed=42) :**
```
The future of artificial intelligence is uncertain. But it's not clear that AI will
ever be able to solve the problems of human intelligence.

The problem is that AI is not a new idea. In fact, it's been around for a long
```

**T=2.0 (seed=42) :**
```
The future of artificial intelligence is unknown. A growing list that includes Google
and LinkedIn suggests a wide horizon as companies consider adding new ways of helping
intelligent technology and helping others work smarter. And perhaps only with strong
privacy protections against unlawful interference, especially as the
```

**Compromis cohérence vs. diversité :**  
À **T=0.1**, la distribution est très "piquée" : le modèle choisit presque toujours le token le plus probable. Le texte est **cohérent et grammaticalement correct** mais **conservateur et répétitif** (il ressemble au greedy). À **T=2.0**, la distribution est "aplatie" : des tokens moins probables ont autant de chances d'être choisis. Le texte est **plus créatif et varié** (vocabulaire plus riche, tournures inattendues) mais peut devenir incohérent ou grammaticalement incorrect à des températures encore plus élevées. T=0.7 (utilisé dans Q5.c) est un bon compromis : il réduit suffisamment l'entropie pour maintenir la cohérence tout en autorisant de la diversité.

---

### Q5.f — Beam search (num_beams=5)

**Texte généré :**
```
The future of artificial intelligence is in the hands of the next generation of
scientists and engineers.

The future of artificial intelligence is in the hands of the next generation of
scientists and engineers.

The future of artificial intelligence is in the hands of
```

**Comparaison avec greedy et sampling :**  
Le beam search avec 5 faisceaux explore 5 séquences candidates en parallèle et retourne la plus probable globalement. Par rapport au greedy, il est plus "optimal" (maximise la probabilité globale de la séquence, pas juste locale), mais en pratique on observe ici une forte **répétition** de la même phrase. C'est un défaut connu du beam search : en cherchant la séquence la plus probable, il converge souvent vers des formules génériques à haute probabilité. Par rapport au sampling, le beam search est moins diversifié mais plus "grammatical".

---

### Q5.g — Impact du nombre de beams sur le temps de génération

**Résultats mesurés :**

| `num_beams` | Temps (s) | Texte (tous identiques) |
|---|---|---|
| 5 | 2.888 | *The future of AI is in the hands of...* |
| 10 | 1.763 | *The future of AI is in the hands of...* |
| 20 | 2.444 | *The future of AI is in the hands of...* |

**Note :** Les temps varient légèrement d'une exécution à l'autre (cache CPU, chargement modèle, etc.). Sur une machine sans GPU, les temps sont dominés par les calculs CPU.

**Pourquoi cela ralentit-il (en théorie) ?**  
À chaque étape de génération, le beam search doit maintenir `B` séquences candidates et calculer les `B × V` scores (B faisceaux × V tokens du vocabulaire). La complexité par étape est donc **O(B × V × d)** où d est la dimension des embeddings. Doubler les beams double approximativement le travail à chaque pas de temps. En pratique, sur CPU avec un modèle de 117M paramètres et des séquences courtes (50 tokens), les différences restent modestes. Sur des séquences plus longues ou avec des modèles plus grands, l'impact est beaucoup plus prononcé — c'est pourquoi Beam Search avec B=20 ou plus est devenu inutilisable pour les LLMs modernes (GPT-3, LLaMA), et on lui préfère le sampling.

---

## Récapitulatif des fichiers rendus

```
.gitignore
TP1/
├── ex1_tokenizer.py        # Exercice 2 — tokenizer BPE
├── ex2_positions.py        # Exercice 3 — encodages positionnels
├── ex3_probs.py            # Exercice 4 — probabilités & perplexité
├── ex4_generation.py       # Exercice 5 — méthodes de génération
├── rapport.md              # Ce rapport
├── requirements.txt        # Dépendances Python
├── positions_50.html       # Visualisation PCA (positions 0–49)
├── positions_200.html      # Visualisation PCA (positions 0–199)
└── img/
    ├── ex1_tokens.png      # Capture Q2.a
    ├── pca_50.png          # Capture Q3.b
    ├── pca_200.png         # Capture Q3.c
    └── ex5_greedy.png      # Capture Q5.b
```
