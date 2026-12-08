# Le site « joue contre nos IA » (GitHub Pages)

Le site est dans `docs/` à la racine du dépôt : une page statique, sans serveur ni étape de compilation.
Tout tourne dans le navigateur.

```
docs/
 ├─ index.html          la page
 ├─ js/regles.js        règles de Gardner + encodage pgx (actions 25×49, observation 5×5×115, hash Zobrist)
 ├─ js/reseau.js        réseaux en JS pur : notre ActeurCritique (PPO) et l'AlphaZero de Pgx (BatchNorm figée)
 ├─ js/recherche.js     Gumbel MuZero, portage de mctx (mêmes réglages que le tournoi)
 ├─ js/moteur.js        Web Worker : charge les poids, calcule le coup de l'IA sans bloquer la page
 ├─ js/app.js           interface (échiquier, choix de l'adversaire et de la réflexion, analyse)
 ├─ js/zobrist.js       tables Zobrist de pgx (générées)
 ├─ agents.json         agents, Elo du tournoi, liste des tenseurs (généré)
 └─ poids/*.bin         poids : float16 pour nos réseaux (2 Mo), float32 pour Pgx (8 Mo) (générés)
experiences/web/
 ├─ exporter.py         experiences/jouer/agents/catalogue.json -> docs/agents.json, docs/poids, docs/js/zobrist.js
 └─ tests/
     ├─ generer_references.py   références pgx / jax / mctx -> references.json.gz
     └─ test.mjs                le JS doit retomber exactement sur ces références
```

## Mettre à jour les agents

Modifier `experiences/jouer/agents/catalogue.json` (et y déposer les poids), puis :

```bash
python3 experiences/web/exporter.py
```

## Vérifier le JS contre pgx, jax et mctx

```bash
node experiences/web/tests/test.mjs
```

Résultat actuel :

| Partie | Références | Résultat |
|---|---|---|
| Règles | 140 parties aléatoires, 10 681 positions (mats, répétitions, matériel insuffisant ou pat, 100 et 256 demi-coups, 44 promotions, 134 sous-promotions) | observation (CRC32 des 2 875 float32), coups légaux, fin et gain : **0 différence** |
| Réseau | 40 positions × A_s0, C_STAB_s2, Pgx | écart max $2 \cdot 10^{-5}$ sur logits et valeur (arrondi float32) |
| Recherche | 20 positions × A_s0, Pgx × (8,8), (16,8), (32,16), (32,8), avec `gumbel_scale = 0` | **même coup et mêmes visites 160/160**, écart max sur $\pi'$ $1{,}4 \cdot 10^{-6}$ |

Pour régénérer les références (pgx 2.6.0, jax, flax, mctx et dm-haiku nécessaires) :

```bash
python3 experiences/web/tests/generer_references.py
```

Une subtilité trouvée par les tests : sous `jit` (entraînement et tournoi), pgx calcule le plan « demi-coups sans
progrès » comme $h \times 0{,}01$ en float32, pas $h / 100$. Le JS fait pareil.

Différence avec le tournoi : les Gumbel sont tirés avec `Math.random` au lieu de `jax.random` ; la distribution
est la même, pas la suite de nombres.

## Tester en local

```bash
cd docs && python3 -m http.server 8000
```

puis ouvrir http://localhost:8000 (un module JS ne se charge pas en `file://`).

## Mise en ligne

Sur GitHub : *Settings → Pages → Build and deployment → Source : Deploy from a branch*, choisir la branche et le
dossier `/docs`. Le site est alors servi à https://mathisborie.github.io/AlphaZero_Gardner_MCTS_parameters/.
