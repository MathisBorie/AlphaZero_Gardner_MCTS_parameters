# Commandes git (à lancer depuis TON dépôt)

Hypothèses :
- ton dépôt est en `$DEPOT` ;
- le clone de travail est `$DEPOT/../travail_revue`, préparé comme décrit dans `commandes.md`, avec l'archive livrée décompressée dedans ;
- pas de ligne Co-Authored-By dans les messages, conformément à ta préférence notée dans PASSATION.md.

Je n'ai lancé aucune de ces commandes.

```bash
cd "$DEPOT"
git checkout refacto/arborescence
git status                                   # doit être propre avant de copier
R=../travail_revue
```

## Commit 1 : correctif du tournoi (à faire avant T5)
| source | destination |
|---|---|
| `$R/outils/tournoi_elo.py` | `outils/tournoi_elo.py` |
```bash
cp $R/outils/tournoi_elo.py outils/tournoi_elo.py
git add outils/tournoi_elo.py
git commit -m "Tournoi : graines à 2 chiffres acceptées, joueurs MCTS limités aux graines 0 à 4"
```
*Ce commit évite que `tournoi_complement` plante sur `A_s10` et qu'il crée 80 joueurs MCTS inutiles pour les graines
5 à 14. La liste des 80 joueurs MCTS existants ne change pas (vérifié).*

## Commit 2 : échelle Elo unique et analyse B − A (T3, T5 sur 5 graines)
| source | destination |
|---|---|
| `$R/4_tournoi_elo/fusion_tournois.py` | `4_tournoi_elo/fusion_tournois.py` |
| `$R/4_tournoi_elo/b_contre_a.py` | `4_tournoi_elo/b_contre_a.py` |
| `$R/4_tournoi_elo/resultats/elo_fusion.json` | `4_tournoi_elo/resultats/elo_fusion.json` |
```bash
cp $R/4_tournoi_elo/fusion_tournois.py $R/4_tournoi_elo/b_contre_a.py 4_tournoi_elo/
cp $R/4_tournoi_elo/resultats/elo_fusion.json 4_tournoi_elo/resultats/
git add 4_tournoi_elo/fusion_tournois.py 4_tournoi_elo/b_contre_a.py 4_tournoi_elo/resultats/elo_fusion.json
git commit -m "Échelle Elo unique : fusion des deux tournois (tronc commun de 266 584 parties) ; B − A avec bootstrap et Welch"
```
*Ce commit réunit les parties des deux tournois dans un seul classement de 375 joueurs, sans nouveau calcul, et
ajoute le script qui compare B et A.*

## Commit 3 : figures et tableaux de la revue, sur l'échelle unique (T3, T4)
Ce commit **n'écrase aucun fichier existant**. Lancé sans option, `figures.py` reproduit exactement les tableaux et
`chiffres.json` actuels (vérifié octet pour octet). Avec `ECHELLE=fusion`, il écrit des fichiers à part, suffixés
`_fusion`, que seul `rapport_propose.tex` utilise. Régénère-les sur ta machine plutôt que de copier mes PDF, qui
sont rendus avec une autre police.
```bash
cp $R/rapport/figures.py rapport/figures.py
ECHELLE=fusion PYTHONPATH=. python rapport/figures.py
rm -f rapport/fig/appariements_fusion.pdf rapport/fig/courbes_fusion.pdf      # données inchangées, non utilisés
git status                       # attendu : seulement figures.py modifié + fichiers *_fusion et fig/elo_rho.pdf nouveaux
git add rapport/figures.py rapport/chiffres_fusion.json rapport/tableau_elo_fusion.tex rapport/tableau_mcts_fusion.tex \
        rapport/fig/elo_rho.pdf rapport/fig/elo_budget_fusion.pdf rapport/fig/mcts_fusion.pdf rapport/fig/az_fusion.pdf
git commit -m "Figures et tableaux de la revue sur l'échelle Elo unique (fichiers _fusion), figure Elo en fonction de ρ·B"
```
*Ce commit ajoute, à côté des fichiers existants, les versions sur l'échelle unique et la figure ρ·B. Le rapport
actuel et ses figures restent inchangés.*

## Commit 4 : rapport proposé
| source | destination |
|---|---|
| `$R/rapport/rapport_propose.tex` | `rapport/rapport_propose.tex` |
| `$R/rapport/rapport.diff` | (à lire, pas à committer) |
```bash
cp $R/rapport/rapport_propose.tex rapport/
git add rapport/rapport_propose.tex
git commit -m "Rapport proposé : échelle unique, B − A avec Welch, figure ρ·B, inversion AlphaZero, liens avec le cours"
```
*Ce commit ajoute la version révisée à côté de l'original. Après relecture, si tu l'adoptes :*
```bash
git mv -f rapport/rapport_propose.tex rapport/rapport.tex      # à décider avec tes coéquipiers
cd rapport && latexmk -pdf rapport.tex && cd ..
git add rapport/rapport.tex rapport/rapport.pdf
git commit -m "Adopte la version révisée du rapport"
```

## Commit 5 : runs A et B, graines 5 à 14 (T1)
Ces 20 dossiers sont dans `~/travail_revue`, rapatriés depuis le compte Modal de Zakariya.
```bash
for v in A B; do for g in 5 6 7 8 9 10 11 12 13 14; do
  if [ -e 3_versions_gpu/resultats/modal/${v}_b8M_s${g}_gpu ]; then echo "EXISTE DÉJÀ, non copié : ${v}_s${g}"
  else cp -r $R/3_versions_gpu/resultats/modal/${v}_b8M_s${g}_gpu 3_versions_gpu/resultats/modal/; fi
done; done
cp $R/2_campagne_cpu/etat.json 2_campagne_cpu/etat.json
git add 2_campagne_cpu/etat.json 3_versions_gpu/resultats/modal/A_b8M_s{5,6,7,8,9,10,11,12,13,14}_gpu 3_versions_gpu/resultats/modal/B_b8M_s{5,6,7,8,9,10,11,12,13,14}_gpu
git commit -m "Runs A et B à 8 M, graines 5 à 14 (Modal, compte boumenadz59)"
```
*Ce commit ajoute les 20 nouveaux runs. La file ne change que par l'ajout des 20 tâches, qui sont passées à « faite ».*

## Commit 6 : tournoi complémentaire et B − A sur 15 graines (T5)
```bash
cp $R/4_tournoi_elo/resultats/{resultats_perso.json,elo_fusion_t5.json,b_contre_a_15.json} 4_tournoi_elo/resultats/
cp $R/4_tournoi_elo/fusion_tournois.py $R/4_tournoi_elo/b_contre_a.py 4_tournoi_elo/
cp $R/rapport/figures.py rapport/figures.py
ECHELLE=fusion PYTHONPATH=. python rapport/figures.py
rm -f rapport/fig/appariements_fusion.pdf rapport/fig/courbes_fusion.pdf
git add 4_tournoi_elo/resultats/resultats_perso.json 4_tournoi_elo/resultats/elo_fusion_t5.json \
        4_tournoi_elo/resultats/b_contre_a_15.json 4_tournoi_elo/fusion_tournois.py 4_tournoi_elo/b_contre_a.py \
        rapport/figures.py rapport/chiffres_fusion.json
git commit -m "Tournoi complémentaire (graines 5 à 14 de A et B, relié par les références) ; B − A sur 15 graines"
cp $R/rapport/rapport_propose.tex rapport/
git add rapport/rapport_propose.tex
git commit -m "Rapport proposé : B − A sur 15 graines (pas d'avantage de B à 8 M, retard à 4 M)"
```
*Le premier de ces commits ajoute les parties du tournoi complémentaire, l'échelle qui les contient et le calcul de
B − A sur 15 graines. L'échelle de référence `elo_fusion.json` ne change pas. Le second met à jour le rapport
proposé.*

## Pousser
```bash
git log --oneline -6
git push origin refacto/arborescence
```
