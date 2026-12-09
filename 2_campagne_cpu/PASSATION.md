> Note historique (passation de la campagne Kaggle). Les chemins cités sont ceux d'avant la réorganisation :
> `experiences/ligue.py` → `outils/ligue.py`, `experiences/kaggle/` → `2_campagne_cpu/`,
> `experiences/runs_kaggle/<noyau>/` → `2_campagne_cpu/resultats/<noyau>/` (voir `REORGANISATION.md`).

# Passation : campagne Kaggle « variantes de tournoi » (jusqu'à dimanche matin)

À lire avec `SITUATION_PROJET.md` (contexte, résultats A/B/C) s'il est disponible ; sinon les grandes lignes sont ici.

## Ta mission
Tu reprends seul la campagne d'expériences sur **Kaggle CPU** (sessions de 12 h, pas de quota CPU). Le compte Kaggle de
Mathis (`mathisborie`) est configuré dans ton environnement : la commande `kaggle` doit marcher (`kaggle kernels list --mine`).
Ne copie jamais les identifiants dans un fichier, un commit ou un message.
Tu ne fais pas de gros calculs toi-même. Tu **envoies des noyaux, récupères les sorties, réfléchis, relances** en fonction des
résultats, jusqu'à **dimanche matin** ou jusqu'à ce que Mathis demande un rapport. Le but : un maximum d'expériences
intéressantes sur différents types de tournois, comparées au self-play (A) et aux snapshots (B), **à budget total égal**
(6 M demi-coups simulés par run, comptés pour tous les joueurs, gelés compris).

## Le code (branche `claude/project-thread-kxcw86`)
- `experiences/ligue.py` : généralise `mini_tournoi.py`. 512 parties en 16 blocs de 32. Une banque = apprenants + pool de 16
  copies gelées + éventuellement le modèle AlphaZero de Pgx (2 derniers blocs). L'appariement est une fonction par variante.
  `python ligue.py liste` affiche les 18 variantes (A, B, B50, BPFSP, AZ, BAZ, C, CENT, HOF, HOF2, PFSP, STYLES, MIX, MIX2,
  SCHED, PRINC, PRINCN, LIGUE). Pour en ajouter une : une entrée dans `VARIANTES`, plus une fonction `apparier` si besoin.
  - Les aides de PRINC sont des exploiteurs du principal, recopiés du principal tous les 1 M coups ; l'ancien aide est gelé dans le pool.
  - Pour les populations, `train` désigne en fin de run un **représentant** : le principal, sinon le meilleur membre au
    round-robin interne. On ne sélectionne jamais sur les ancres.
  - `exploit` : un PPO neuf entraîné contre l'agent gelé. Robustesse = 1 − score de l'exploiteur.
  - `eval --runs ... --croise` : ancres (aléatoire, glouton, Pgx), puis tournoi croisé de tous les représentants.
- `experiences/kaggle/pilote.py` : file de tâches → noyaux Kaggle privés (script, CPU, internet, dataset
  `mathisborie/gardner-pgx-baseline` qui contient le modèle Pgx). Chaque tâche = train 6 M, puis exploiteur 2 M du
  représentant, puis ancres 256 parties. Les tâches sont regroupées en noyaux d'environ 10-11 h.
  - `python pilote.py ajouter --var HOF --graines 0 1 2 --prio 1`
  - `python pilote.py suivre --max 5` : boucle qui pousse, surveille, rapatrie dans `experiences/runs_kaggle/<noyau>/`.
    Lance-la en arrière-plan. Elle s'arrête quand la file est vide.
  - `python pilote.py etat`
  - L'état est dans `experiences/kaggle/etat.json` (commité). Les noyaux s'appellent `ligue-001`, `ligue-002`...
- `experiences/kaggle/bilan.py` : tableau par variante (moyenne ± écart-type sur les graines), à partir des sorties rapatriées.

## Où on en est (4 déc., ~23 h 30, heure de Montréal)
- Smoke-test local réussi pour A, B, BPFSP, BAZ, HOF, PRINC, AZ. Les autres variantes n'ont pas fini leur test local : surveille
  les erreurs sur la première vague.
- **Noyau sonde `ligue-001`** poussé : runs courts (0,33 M) de A, HOF, PRINC et AZ. Il sert à vérifier pip, le dataset et le
  modèle AZ, et à **mesurer le débit réel sur Kaggle**. Les tâches `sonde_*` ont le statut `sonde` et le pilote les ignore.
  Quand il a fini : `kaggle kernels output mathisborie/ligue-001 -p experiences/runs_kaggle/ligue-001`. Lis `bilan.json`,
  les `*/log.txt` et les `resume.json` (champ `debit`), puis corrige `MIN_6M` dans `pilote.py` si les estimations sont fausses.
- **La file est remplie mais rien de réel n'est lancé** (30 tâches) :
  1. prio 1, graine 0 : A, B, HOF, PRINC, LIGUE, MIX ;
  2. prio 2, graine 0 : PFSP, STYLES, SCHED, BPFSP, B50, AZ, BAZ, PRINCN, HOF2, MIX2, C, CENT ;
  3. prio 3 : graines 1 et 2 de A, B, HOF, PRINC, LIGUE, MIX.
- Nombre de noyaux simultanés autorisé par Kaggle : inconnu. `suivre --max 5` s'arrête de pousser au premier refus ;
  ajuste `--max` selon ce que tu observes.

## Idées pour la suite (à décider selon les résultats)
- Les 1 ou 2 meilleures variantes de tournoi : 3 graines, puis un run long (24 M) face à A en 24 M, pour voir si l'écart change
  avec le budget.
- Tournoi croisé final : télécharge tous les `final.pkl`, puis `ligue.py eval --runs 'experiences/runs_kaggle/*/*' --croise`.
  Ça peut aussi tourner dans un noyau Kaggle : mets les sorties en `kernel_sources`, ou dans un dataset.
- Exploiteurs plus longs ou avec plusieurs graines pour les finalistes. BayesElo, ou au moins des intervalles bootstrap sur les graines.
- Pièges connus : pas de conv dans un `lax.scan` de mises à jour sur CPU ; cumuler les récompenses en évaluation ; Kaggle CPU =
  4 cœurs, environ 2× plus lent que le Mac de Mathis.

## Préférences de Mathis
- Pas de ligne Co-Authored-By Claude dans les commits. Pousser sur GitHub est OK (branche ci-dessus).
- Tableaux : toutes les colonnes dans le même sens (plus haut = mieux). L'exploitabilité se présente en « contre son
  exploiteur » = 100 % − score de l'exploiteur. Les PNG joints ne s'affichent pas pour lui : utilise des graphiques en carte.
- Réponses en français, courtes.
