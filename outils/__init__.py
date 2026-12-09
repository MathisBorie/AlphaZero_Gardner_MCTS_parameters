"""Boîte à outils partagée par toutes les parties du projet (minichess de Gardner, PPO, ligues, MCTS).

    chemins      où se trouve chaque dossier du dépôt (plus de chemins relatifs ni de sys.path)
    jeu          environnement Pgx en lot, masques, arbres de paramètres, bilan matériel
    reseau       réseau acteur-critique (BlocResiduel, ActeurCritique) et sa politique
    adversaires  joueurs fixes : aléatoire, glouton
    matchs       parties entre deux politiques
    recherche    fonction récurrente de la recherche Gumbel MuZero (mctx)
    elo          lecture de elo.json, agrégation des résultats, Bradley-Terry
    pdf          palette, styles et éléments communs des rapports PDF intermédiaires
    ligue        moteur d'entraînement (variantes, PPO par siège, CLI : python -m outils.ligue)
    tournoi_elo  moteur du tournoi Elo (python -m outils.tournoi_elo)

Installation : pip install -e .   (depuis la racine du dépôt)
"""
