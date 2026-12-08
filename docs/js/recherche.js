// Recherche Gumbel MuZero : portage de mctx 0.0.71 (gumbel_muzero_policy) avec les réglages du tournoi :
// qtransform_completed_by_mix_value (value_scale 0.1, maxvisit_init 50, rescale, valeur mixte), max_depth = n,
// la même fonction récurrente que experiences/tournoi_elo.py (pgx env.step, valeur 0 et discount 0 en fin de partie).
// Vérifié contre mctx par experiences/web/tests (gumbel_scale 0 : mêmes visites, même π′).
import { NB_ACTIONS, jouer, observation } from "./regles.js";

const F32_MIN = -3.4028234663852886e38, F32_TINY = 1.1754943508222875e-38;
const NON_VISITE = -1;

function argmax(x) {
  let k = 0, best = -Infinity;
  for (let i = 0; i < x.length; i++) if (x[i] > best) { best = x[i]; k = i; }
  return k;
}
function softmax(x) {
  let m = -Infinity;
  for (const v of x) if (v > m) m = v;
  const e = x.map(v => Math.exp(v - m));
  let s = 0;
  for (const v of e) s += v;
  return e.map(v => v / s);
}
// logits - max, puis F32_MIN pour les coups interdits (mctx _mask_invalid_actions, et la fonction récurrente)
function masquer(logits, legaux) {
  let m = -Infinity;
  for (const v of logits) if (v > m) m = v;
  return Float64Array.from(logits, (v, i) => (legaux[i] ? v - m : F32_MIN));
}

// seq_halving.get_sequence_of_considered_visits
export function sequenceVisites(m, n) {
  if (m <= 1) return Array.from({ length: n }, (_, i) => i);
  const log2max = Math.ceil(Math.log2(m));
  const seq = [], visites = new Array(m).fill(0);
  let k = m;
  while (seq.length < n) {
    const extra = Math.max(1, Math.floor(n / (log2max * k)));
    for (let r = 0; r < extra; r++) {
      seq.push(...visites.slice(0, k));
      for (let i = 0; i < k; i++) visites[i]++;
    }
    k = Math.max(2, Math.floor(k / 2));
  }
  return seq.slice(0, n);
}

// tirage de Gumbel(0, 1) ; alea : () -> U(0, 1)
function gumbel(alea) {
  const g = new Float64Array(NB_ACTIONS);
  for (let i = 0; i < NB_ACTIONS; i++) {
    let u = alea();
    while (u <= 0) u = alea();
    g[i] = -Math.log(-Math.log(u));
  }
  return g;
}

class Arbre {
  constructor(n) {
    const N = n + 1;
    this.visites = new Int32Array(N); this.valeurBrute = new Float64Array(N); this.valeur = new Float64Array(N);
    this.parent = new Int32Array(N).fill(-1); this.actionDuParent = new Int32Array(N).fill(-1);
    this.enfant = []; this.priors = []; this.valEnfant = []; this.visEnfant = []; this.recEnfant = []; this.discEnfant = [];
    this.etats = new Array(N);
    for (let i = 0; i < N; i++) {
      this.enfant.push(new Int32Array(NB_ACTIONS).fill(NON_VISITE)); this.priors.push(new Float64Array(NB_ACTIONS));
      this.valEnfant.push(new Float64Array(NB_ACTIONS)); this.visEnfant.push(new Int32Array(NB_ACTIONS));
      this.recEnfant.push(new Float64Array(NB_ACTIONS)); this.discEnfant.push(new Float64Array(NB_ACTIONS));
    }
  }
  majNoeud(i, priors, valeur, etat) {
    this.priors[i] = priors; this.valeurBrute[i] = valeur; this.valeur[i] = valeur;
    this.visites[i] += 1; this.etats[i] = etat;
  }
  // qtransforms.qtransform_completed_by_mix_value
  qComplete(i) {
    const N = this.visEnfant[i], pr = softmax(this.priors[i]);
    const q = this.recEnfant[i].map((r, a) => r + this.discEnfant[i][a] * this.valEnfant[i][a]);
    let somN = 0, somP = 0, maxN = 0;
    for (let a = 0; a < NB_ACTIONS; a++) {
      somN += N[a]; if (N[a] > maxN) maxN = N[a];
      if (N[a] > 0) somP += Math.max(F32_TINY, pr[a]);
    }
    let qPond = 0;
    for (let a = 0; a < NB_ACTIONS; a++) if (N[a] > 0) qPond += Math.max(F32_TINY, pr[a]) * q[a] / somP;
    const mixte = (this.valeurBrute[i] + somN * qPond) / (somN + 1);
    const c = q.map((v, a) => (N[a] > 0 ? v : mixte));
    let lo = Infinity, hi = -Infinity;
    for (const v of c) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const echelle = (50 + maxN) * 0.1, d = Math.max(hi - lo, 1e-8);
    return c.map(v => echelle * ((v - lo) / d));
  }
}

function scoreConsideres(visiteConsideree, g, logits, q, N) {
  let m = -Infinity;
  for (const v of logits) if (v > m) m = v;
  return logits.map((l, a) => Math.max(-1e9, g[a] + (l - m) + q[a]) + (N[a] === visiteConsideree ? 0 : -Infinity));
}

// reseau : obs -> {logits, valeur} ; etat : état de regles.js (pas fini)
// options : n simulations, m coups considérés à la racine, echelleGumbel (1 = tournoi), alea
// renvoie { action, pi (politique améliorée π′), visites (par coup), valeur (réseau, racine) }
export function chercher(reseau, etat, { n, m, echelleGumbel = 1, alea = Math.random }) {
  const invalides = Uint8Array.from(etat.legaux, v => 1 - v);
  const racine = reseau(observation(etat));
  const priorsRacine = masquer(racine.logits, etat.legaux);
  const g = echelleGumbel === 0 ? new Float64Array(NB_ACTIONS) : gumbel(alea).map(v => echelleGumbel * v);
  const arbre = new Arbre(n);
  arbre.majNoeud(0, priorsRacine, racine.valeur, etat);

  let nbValides = 0;
  for (const v of etat.legaux) nbValides += v;
  const table = sequenceVisites(Math.min(m, nbValides), n);

  const choisir = (i, profondeur) => {
    const N = arbre.visEnfant[i], q = arbre.qComplete(i);
    if (profondeur === 0) {                                   // racine : Sequential Halving avec Gumbel
      let sim = 0;
      for (const v of N) sim += v;
      const s = scoreConsideres(table[sim], g, arbre.priors[i], q, N);
      return argmax(s.map((v, a) => (invalides[a] ? -Infinity : v)));
    }
    const pr = softmax(arbre.priors[i].map((l, a) => l + q[a]));   // nœud intérieur : sélection déterministe
    let somN = 0;
    for (const v of N) somN += v;
    return argmax(pr.map((p, a) => p - N[a] / (1 + somN)));
  };

  for (let sim = 0; sim < n; sim++) {
    // descente
    let noeud = -1, action = -1, suivant = 0, profondeur = 0, continuer = true;
    while (continuer) {
      noeud = suivant;
      action = choisir(noeud, profondeur);
      suivant = arbre.enfant[noeud][action];
      profondeur += 1;
      continuer = suivant !== NON_VISITE && profondeur < n;
    }
    // expansion (fonction récurrente du tournoi)
    let nouveau = arbre.enfant[noeud][action];
    if (nouveau === NON_VISITE) nouveau = sim + 1;
    const e = jouer(arbre.etats[noeud], action);
    const sortie = reseau(observation(e));
    arbre.majNoeud(nouveau, masquer(sortie.logits, e.legaux), e.fini ? 0 : sortie.valeur, e);
    arbre.enfant[noeud][action] = nouveau;
    arbre.recEnfant[noeud][action] = e.gainDernier;
    arbre.discEnfant[noeud][action] = e.fini ? 0 : -1;
    arbre.parent[nouveau] = noeud;
    arbre.actionDuParent[nouveau] = action;
    // remontée
    let v = arbre.valeur[nouveau], i = nouveau;
    while (i !== 0) {
      const p = arbre.parent[i], c = arbre.visites[p], a = arbre.actionDuParent[i];
      v = arbre.recEnfant[p][a] + arbre.discEnfant[p][a] * v;
      arbre.valeur[p] = (arbre.valeur[p] * c + v) / (c + 1);
      arbre.valEnfant[p][a] = arbre.valeur[i];
      arbre.visEnfant[p][a] += 1;
      arbre.visites[p] = c + 1;
      i = p;
    }
  }

  const N = arbre.visEnfant[0], q = arbre.qComplete(0);
  let maxN = 0;
  for (const v of N) if (v > maxN) maxN = v;
  const s = scoreConsideres(maxN, g, priorsRacine, q, N);
  const action = argmax(s.map((v, a) => (invalides[a] ? -Infinity : v)));
  const pi = softmax(masquer(priorsRacine.map((l, a) => l + q[a]), etat.legaux));
  return { action, pi, visites: Int32Array.from(N), valeur: racine.valeur };
}

// sans recherche : tirage avec température (0 = meilleur coup), comme l'appli locale
export function coupReseau(reseau, etat, temperature, alea = Math.random) {
  const { logits, valeur } = reseau(observation(etat));
  const masques = Float64Array.from(logits, (v, i) => (etat.legaux[i] ? v : -Infinity));
  const pr = softmax(masques);
  let action;
  if (temperature <= 0) action = argmax(masques);
  else {
    const p = softmax(masques.map(v => v / temperature));
    let u = alea(), k = 0;
    for (; k < NB_ACTIONS - 1; k++) { u -= p[k]; if (u <= 0 && etat.legaux[k]) break; }
    while (!etat.legaux[k]) k--;
    action = k;
  }
  return { action, pi: pr, valeur };
}
