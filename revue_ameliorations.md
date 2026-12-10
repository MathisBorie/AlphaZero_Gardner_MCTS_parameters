# Revue : améliorations du rapport (T1 à T6)

**Ce qui change dans le rapport (résumé)**
1. **B contre A est tranché : B n'est pas meilleur.** Sur 15 graines, B − A vaut **−5 [−27, +16] à 8 M (Welch p = 0,65)** et **−34 [−53, −13] à 4 M (p = 0,003)**. Les « +32 » du rapport actuel (+23 sur l'échelle unique) étaient du bruit. Les deux contrôles concordent : graines 5 à 14 seules, et score contre Pgx. La recommandation devient « self-play, puis recherche au moment de jouer ».
2. Une seule échelle Elo : les deux tournois sont fusionnés (ils partagent leurs 266 584 premières parties), soit 375 joueurs et 589 376 parties, sans calcul. A 533, B 556, C 222, C_STAB 495, Pgx 538.
3. Les intervalles bootstrap sur 5 graines sont trop étroits. Le gras du tableau 1 suit maintenant le test de Welch, et C_STAB comme PRINCN y perdent leur significativité.
4. Nouvelle figure Elo = f(ρ·B) : à données propres égales, C_STAB fait **+168 Elo** de plus que A, avec un biais de sélection d'au plus +46. La diversité améliore chaque demi-coup ; c'est ρ qui fait perdre à budget égal. Le retard de B à 4 M s'explique aussi par ρ.
5. L'inversion avec AlphaZero est réelle, mais son explication reste incertaine. Un facteur confondant est hérité de PPO : les mini-lots de 512 donnent 1,5× plus de pas de gradient, et 6× plus par transition. La phrase « π′ ≈ politique du réseau » est retirée, car les journaux la contredisent.
6. Ajouts liés au cours : PMD non stationnaire, PPO comme acteur-critique avec région de confiance et GAE, AlphaZero comme itération de politique approchée.
7. Aucun fichier existant du rapport n'est écrasé : les sorties de la revue portent le suffixe `_fusion`, et seul `rapport_propose.tex` les utilise. Le rapport proposé fait 12 pages, contre 10.

Légende : **[vérifié]** = recalculé ou lu dans les fichiers ; **[supposé]** = hypothèse non testée.

---

## T1 : A et B sur les graines 5 à 14

**Ce qui est fait.** 20 tâches ajoutées à `2_campagne_cpu/etat.json` : `A_b8M_s5_gpu` … `B_b8M_s14_gpu`, avec le format exact des tâches existantes (acc="modal", budget_x 2 M, points 1/2/4/8 M). **Lancées le 9 décembre 2026 à 15 h 28** depuis le Mac de Zakariya, sur son propre compte Modal (`boumenadz59`), car le volume d'origine n'était pas accessible. Les 20 runs sont « finie », en 8,2 à 10,8 min chacun (moyenne 9,4), soit 3,1 h de GPU T4. Ils sont rapatriés dans `3_versions_gpu/resultats/modal/`. **[vérifié]** Leurs scores contre Pgx à 8 M (0,42 à 0,58) concordent avec ceux des graines 0 à 4.

Adaptations nécessaires au lancement (le code d'entraînement n'a pas changé) : Python 3.9 limite le client Modal à la version 1.2.6, d'où `MODAL_IMAGE_BUILDER_VERSION=2025.06` ; sous zsh, il faut écrire `${=IDS}` ; le modèle Pgx a été téléchargé dans `baselines/` (7,9 Mo).

**Points à connaître (vérifiés en lisant le code) :**
- `tournoi_elo.liste_mcts` faisait `re.fullmatch(r"(.+)_s\d", base)[1]`. Avec `A_s10`, ce motif renvoie `None`, donc **`tournoi_complement` aurait planté**. Il aurait aussi créé 4 joueurs MCTS par nouvelle graine A ou B (80 joueurs chers et inutiles). Corrigé : graines à plusieurs chiffres acceptées, MCTS limité aux graines 0 à 4 (`MCTS_GRAINES`). Test : la liste MCTS reste identique aux 80 joueurs du tournoi existant.
- `cmd_lancer` ne passe pas le statut à « lancee » alors que `cmd_rapatrier` ne cherche que ce statut. Il faut donc rapatrier avec `--ids`.
- **Piège de chemin** : `gpu_modal.py` importe `outils.chemins`. Lancé depuis le clone sans `PYTHONPATH=$PWD`, il prendrait le paquet installé en mode éditable, c'est-à-dire ton dépôt, et y écrirait les résultats. Les commandes fixent `PYTHONPATH`.

## T2 : l'inversion avec AlphaZero est-elle réelle ?

**Verdict : la mesure est réelle, l'explication est incertaine.**

Preuves que la mesure est réelle **[vérifié]** :
| | PPO | AlphaZero |
|---|---|---|
| Elo à 8 M (échelle fusionnée), A | 533 | 352 |
| Elo à 8 M, C_STAB | 495 | 478 |
| Ancres hors tournoi (256 parties), score contre Pgx, A | 0,50 ± 0,06 | 0,33 ± 0,04 |
| Ancres hors tournoi, score contre Pgx, C_STAB | 0,47 ± 0,06 | 0,42 ± 0,09 |

Deux mesures indépendantes donnent le même classement : ce n'est pas un artefact du tournoi.

Pas de bug ni d'effondrement **[vérifié]** :
- Code relu, `outils/ligue.py` l. 119-175 (`rollout_az`) et l. 224-238 (`perte_az`). La récompense est prise du point de vue du joueur qui vient de jouer (`state.rewards[arange, cp]`), avec un discount de −1 et une valeur de 0 en fin de partie : c'est la convention de mctx pour deux joueurs. La recherche guide chaque nœud avec le réseau du joueur à la racine, et la cible `out.action_weights` est bien π′ (pas les visites). Je n'ai trouvé aucune erreur.
- A_AZ graine 0 contre le glouton, toutes les 1 M : 0,09 → 0,43 → 0,45 → 0,64 → … → 0,78 → 0,76. La progression est régulière, sans effondrement. L'entropie finale est comparable entre les versions (0,29 à 0,36 pour les AZ).

Le facteur confondant **[vérifié pour les chiffres]** :
| version AZ | mini-lot | pas de gradient / itér. (agent évalué) | transitions / itér. | pas par transition | pas au total | Elo 8 M |
|---|---|---|---|---|---|---|
| A_AZ | 2048 | 32 | 16 384 | 0,0020 | 15 648 | 352 |
| B_AZ | 2048 | 28 | 14 408 | 0,0019 | 13 692 | 346 |
| PRINC_SP_AZ | 2048 | 24 | 13 321 | 0,0018 | 11 736 | 380 |
| C_STAB_AZ | **512** | **48** | 4 023 | **0,0119** | **23 472** | **478** |

C_STAB hérite aussi de la moyenne douce des poids (τ = 0,05) et du PBT. Avec PPO, le clip neutralise l'effet de pas supplémentaires. Avec la perte AZ (une distillation sans clip), plus de pas rapprochent davantage le réseau de π′. **[supposé]**

Explications candidates :
1. La lecture du rapport et de la consigne : le self-play renforce les erreurs d'une recherche courte, la population les corrige. **[supposé, non testé]**
2. Plus de pas de gradient par donnée, et une moyenne des poids qui lisse des cibles π′ bruitées. **[supposé, compatible avec les chiffres]**

Sur π′ : le rapport dit que « π′ est proche de la politique du réseau ». La KL(π′‖π_θ) mesurée pendant les mises à jour vaut 0,26 à 0,30 au début de l'entraînement et 0,09 à 0,12 à la fin. Ce n'est pas négligeable : **cette phrase est retirée**.

Température 0,5 (évaluation sans recherche) : rien n'indique qu'elle désavantage les agents AZ. La recherche (n = 8) leur ajoute +49 à +75 Elo, contre +50 à +69 aux PPO (réglage (8, 8)).

**Test proposé (non lancé, environ 1,5 $)** : `A_AZ` avec `taille_mb=512`, et `C_STAB_AZ` avec `taille_mb=2048` et sans moyenne, sur 3 graines chacun. Les deux variantes s'ajoutent dans `VARIANTES` sans toucher aux runs existants : voir `commandes.md`, section « optionnel ». Lecture : si A_AZ_MB512 atteint ~450 ou plus, c'est l'optimisation ; si C_STAB_AZ_MB2048 reste vers 480, c'est la population.

**Impact sur le rapport** : §8 réécrit, avec un nouveau paragraphe « Pourquoi C_STAB fait-il exception ? ». La conclusion pratique (PPO puis recherche au moment de jouer) ne change pas.

## T3 : une seule échelle Elo

**Ce qui est fait [vérifié].**
- `resultats_sans_az.json` (185 joueurs, 266 584 parties) est **exactement le préfixe** de `resultats.json` (266 joueurs) et de `resultats_avec_az.json` (294 joueurs). Les deux branches n'ont aucun nouveau joueur en commun.
- `4_tournoi_elo/fusion_tournois.py` réunit les parties et réajuste un seul Bradley-Terry : même a priori, référence aléatoire = 0, bootstrap paramétrique à 200 tirages (vectorisé). Résultat dans `resultats/elo_fusion.json` : 375 joueurs, 589 376 parties, 20 s de CPU, **0 $**.
- C'est mieux que les deux options proposées dans la consigne. Prendre `resultats_avec_az.json` comme référence perdrait les 80 joueurs (n, m) ; recaler par des ancres ne serait qu'approché. Les « +MCTS8 » de la branche AZ (8 simulations, 16 candidats, valeur par défaut de mctx) restent des joueurs distincts des « +M8x8 » (8 candidats).
- Avant ce changement, toute la comparaison AZ/PPO du §8 était bien faite dans le second tournoi, à une exception près : le « +60 Elo » de la recherche pour les PPO venait du premier.

| | tournoi 1 | tournoi 2 | fusion |
|---|---|---|---|
| glouton | 232 | 221 | 216 |
| Pgx | 558 | 520 | 538 |
| minimax 2 | 612 | 569 | 612 |
| Pgx + 8 | 751 | 699 | 714 |
| Pgx + 32 | 840 | – | 815 |

Pour les 180 réseaux communs, l'écart (fusion − tournoi 1) vaut −11,5 en moyenne, avec un écart-type de 13 : ce n'est pas un simple décalage. Avec le tournoi 2, il vaut −5,2 ± 2,9. Les demi-intervalles des réseaux sont d'environ ±13 Elo.

**PPO + MCTS 8 sur 5 graines (gratuit)** : les joueurs (8, 8) existent pour 5 graines. Les nouvelles valeurs sont A 602, B 606, C_STAB 556 et PRINC_SP 597. L'ancienne colonne d'`analyse_az.md` ne reposait que sur 1 graine.

**Impact** : `ECHELLE=fusion python rapport/figures.py` produit des tables, figures et chiffres suffixés `_fusion`, utilisés par `rapport_propose.tex`. Sans cette option, le script reproduit exactement les fichiers actuels : rien de ce que les coéquipiers ont produit n'est écrasé.

## T4 : Elo en fonction de ρ × B

**Ce qui est fait** : `fig_rho()`, `donnees_propres()` et `biais_selection()` dans `rapport/figures.py`, qui produisent `rapport/fig/elo_rho.pdf`. ρ est mesuré dans les journaux (part des transitions de l'agent évalué) : A 100 %, B 88,0, C 25,0, C_STAB 24,9, PRINC 75,1, PRINCN 75,2, PRINC2 81,3, PRINC_SP 81,3, PRINC_AIDES 50,1. Ces valeurs concordent avec la figure 1.

Écart à la courbe de A, interpolée en log2 des données propres (sans extrapolation, donc seulement pour ρB ∈ [1, 8] M) **[vérifié]** :
| version | données propres | Elo − A au même volume |
|---|---|---|
| C_STAB @8 M | 2,0 M | **+168** |
| C @8 M | 2,0 M | −105 |
| B @8 M | 7,0 M | +40 |
| PRINC_SP @8 M | 6,5 M | +33 |
| PRINC2 @8 M | 6,5 M | +20 |
| PRINC @8 M | 6,0 M | −4 |
| PRINC_AIDES @8 M | 4,0 M | −67 |

**Biais de sélection** : le représentant de C et de C_STAB est le meilleur de 4 membres au round-robin interne. En appliquant Bradley-Terry à ce round-robin (128 parties par paire), il devance la moyenne des membres de **+46 ± 32 Elo pour C_STAB** et de +64 ± 26 pour C. Les mêmes parties servent à choisir et à mesurer, d'où une **borne haute** (malédiction du vainqueur). Même en retirant la totalité de ce biais, C_STAB reste à environ +120.

**Réponse à la question** : oui, à données propres égales, la diversité aide nettement si la population est stabilisée. Elle nuit si la population est naïve (C) ou si le principal ne fait plus de self-play (PRINC_AIDES). Réserve : la comparaison n'est pas à coût total égal. À 2 M de données propres, les adversaires de C_STAB ont été entraînés sur 6 M de demi-coups de plus.

**Impact** : le paragraphe « Ce que montrent les neuf versions » est réécrit. La phrase « le facteur dominant est la quantité de données » devient vraie seulement à budget égal.

## T5 : trancher B contre A

**Ce qui est fait.** Le volume d'origine (poids des 266 joueurs) n'était pas accessible, donc `tournoi_complement` était impossible. À la place, on a joué un **tournoi neuf** sur le compte de Zakariya, entre les 80 nouvelles sauvegardes et les 6 références, avec `tournoi_chef --parties-phase2 30000 --tours 2` : 86 joueurs et 59 088 parties. Ce tournoi est rapatrié dans `4_tournoi_elo/resultats/resultats_perso.json`. `fusion_tournois.py --t5` le relie aux 589 376 parties existantes par les 6 références (des programmes fixes), soit 455 joueurs et 648 464 parties, dans `elo_fusion_t5.json`. L'échelle de référence du rapport (`elo_fusion.json`, 375 joueurs) ne change pas.

**Résultats [vérifié]** (`b_contre_a.py`, même bootstrap que le rapport plus test de Welch) :
| mesure | point | A | B | B − A | IC 95 % | Welch |
|---|---|---|---|---|---|---|
| tournoi, 15 graines | 8 M | 561 ± 39 | 556 ± 22 | **−5,4** | [−27,2, +16,5] | p = 0,65 |
| tournoi, 15 graines | 4 M | 455 ± 30 | 421 ± 27 | **−33,8** | [−53,2, −13,3] | p = 0,003 |
| tournoi, graines 5 à 14 seules | 8 M | 579 ± 30 | 560 ± 22 | −19,6 | [−41,2, +2,2] | p = 0,11 |
| tournoi, graines 5 à 14 seules | 4 M | 466 ± 22 | 421 ± 30 | −44,7 | [−66,4, −22,3] | p = 0,002 |
| ancres (score contre Pgx, 256 parties), 15 graines | 8 M | 536 ± 45 | 531 ± 26 | −4,5 | [−29,3, +21,9] | p = 0,74 |
| ancres, 15 graines | 4 M | 421 ± 51 | 370 ± 43 | −51,0 | [−83,5, −18,0] | p = 0,006 |
| rappel : tournoi, graines 0 à 4 | 8 M | 525 | 548 | +22,9 | [−7,7, +53,1] | p = 0,23 |

**Verdict : B n'est pas meilleur que A à 8 M**, et il est significativement derrière à 4 M. Les trois mesures concordent. À 4 M, l'agent de B n'a reçu que 3,5 M demi-coups, et à données propres égales, il est au niveau de A (+9 Elo, figure ρ·B) : le retard vient donc de ρ = 88 %.

**Réserves.**
- Les nouvelles graines ne sont reliées aux anciennes que par les 6 références. Ajouter ce tournoi déplace l'Elo des joueurs existants de 7 Elo en médiane (21 au plus).
- Par rapport aux ancres, les nouvelles graines semblent placées environ 20 Elo plus haut que les anciennes. À 8 M, ce décalage est plus fort pour A (+53) que pour B (+1), ce qui pourrait **exagérer** le retard de B dans la mesure par tournoi. La mesure par les ancres ne dépend pas de ce raccord, et elle donne pourtant le même résultat (−4,5 à 8 M) : la conclusion « pas d'avantage de B » tient.
- Avec 15 graines, le plus petit écart détectable est d'environ 29 Elo. On ne peut donc pas exclure un effet de B de l'ordre de +15, mais l'intervalle exclut l'avantage de +32 annoncé.

**Coût.** Coût réel des runs et du tournoi : à relever sur la page de facturation de Modal (compte `boumenadz59`). L'estimation est d'environ 2 $ pour les runs (3,1 h de T4) et 0,3 à 0,6 $ pour le tournoi.

**Impact sur le rapport** : le résumé, §5.3, les limites et la conclusion sont réécrits. La recommandation ne mentionne plus le pool d'anciennes versions.

## T6 : rapport

Fichiers : `rapport/rapport_propose.tex`, `rapport/rapport_propose.pdf` (recompilé, 11 pages contre 10, sans erreur LaTeX) et `rapport/rapport.diff` (diff unifié, avec le titre de section en tête de chaque bloc).
- a) Le résumé, §5.2, §5.3, §6, la conclusion et les tableaux sont alignés sur l'échelle fusionnée, avec une formulation prudente pour B − A. Deux commentaires `% T5 :` marquent les deux phrases à ajuster après les 15 graines. Les tableaux, eux, se régénèrent via `figures.py`.
- b) T2 à T4 sont intégrés : nouvelle figure ρ·B (fig. 3), §6 sur la fusion et le test de Welch, §8 réécrit.
- c) Le rapport disait déjà que l'adversaire est l'environnement (§2) et donnait la formule de PPO avec GAE (§4), mais sans aucun lien avec le cours. Trois paragraphes sont ajoutés : PMD non stationnaire $\mathcal M_\mu$ (§2), PPO comme acteur-critique avec région de confiance et biais-variance de λ (§4, avec une référence TRPO ajoutée), AlphaZero comme itération de politique approchée ($T^{\pi'}Q\approx T^*Q$, notation du cours 3) (§8).

À relire par l'équipe : le rapport passe de 10 à 11 pages. Si une limite de pages existe, le plus simple est de raccourcir le paragraphe T4 ou de réduire la largeur de la figure ρ·B.
