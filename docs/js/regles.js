// Échecs de Gardner 5×5 : portage ligne à ligne de pgx 2.6.0 (pgx/gardner_chess.py), y compris l'encodage des
// actions (1225 = 25 cases × 49 plans), l'observation 5×5×115 et le hash Zobrist (pour les répétitions).
// Vérifié contre pgx par 7_jouer/export_web/tests (mêmes observations, coups légaux et fins de partie).
//
// Comme dans pgx, le plateau est toujours vu du joueur au trait : pièces > 0 à lui, < 0 à l'adversaire,
// case = colonne*5 + rangée (rangée 0 = sa première rangée). 1 pion, 2 cavalier, 3 fou, 4 tour, 5 dame, 6 roi.
import { ZOBRIST_BOARD, ZOBRIST_SIDE } from "./zobrist.js";

export const NB_ACTIONS = 25 * 49;
export const MAX_DEMI_COUPS = 256;
const PION = 1, CAVALIER = 2, FOU = 3, TOUR = 4, DAME = 5, ROI = 6;

// ------------------------------------------------------------------ tables (gardner_chess_utils.py)
export const TO_MAP = Array.from({ length: 25 }, () => new Int32Array(49).fill(-1));
export const PLANE_MAP = Array.from({ length: 25 }, () => new Int32Array(25).fill(-1));
for (let de = 0; de < 25; de++) {                    // sous-promotions (plans 0..8)
  if (de % 5 !== 3) continue;
  for (let plan = 0; plan < 9; plan++) {
    const vers = de + [1, 6, -4][plan % 3];
    if (vers >= 0 && vers < 25) TO_MAP[de][plan] = vers;
  }
}
const DR = [-4, -3, -2, -1, 1, 2, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, -4, -3, -2, -1, 1, 2, 3, 4, 4, 3, 2, 1, -1, -2, -3, -4, -1, 1, -2, 2, -1, 1, -2, 2];
const DC = [0, 0, 0, 0, 0, 0, 0, 0, -4, -3, -2, -1, 1, 2, 3, 4, -4, -3, -2, -1, 1, 2, 3, 4, -4, -3, -2, -1, 1, 2, 3, 4, -2, -2, -1, -1, 2, 2, 1, 1];
for (let de = 0; de < 25; de++) {
  for (let plan = 9; plan < 49; plan++) {
    const r = (de % 5) + DR[plan - 9], c = Math.floor(de / 5) + DC[plan - 9];
    if (r < 0 || r >= 5 || c < 0 || c >= 5) continue;
    TO_MAP[de][plan] = c * 5 + r;
    PLANE_MAP[de][c * 5 + r] = plan;
  }
}

// CAN_MOVE[pièce][case] : cases d'arrivée possibles sur plateau vide, dans l'ordre de pgx
const CAN_MOVE = Array.from({ length: 7 }, () => Array.from({ length: 25 }, () => []));
for (let de = 0; de < 25; de++) {
  const r0 = de % 5, c0 = Math.floor(de / 5);
  for (let vers = 0; vers < 25; vers++) {
    const r1 = vers % 5, c1 = Math.floor(vers / 5), ar = Math.abs(r1 - r0), ac = Math.abs(c1 - c0);
    if (r1 - r0 === 1 && ac <= 1) CAN_MOVE[PION][de].push(vers);
    if ((ar === 1 && ac === 2) || (ar === 2 && ac === 1)) CAN_MOVE[CAVALIER][de].push(vers);
    if (de === vers) continue;
    if (ar === ac) CAN_MOVE[FOU][de].push(vers);
    if (ar === 0 || ac === 0) CAN_MOVE[TOUR][de].push(vers);
    if (ar === 0 || ac === 0) CAN_MOVE[DAME][de].push(vers);
    if (ar === ac) CAN_MOVE[DAME][de].push(vers);
    if (ar <= 1 && ac <= 1) CAN_MOVE[ROI][de].push(vers);
  }
}
const CAN_MOVE_SET = CAN_MOVE.map(p => p.map(l => new Set(l)));
const CAN_MOVE_ANY = Array.from({ length: 25 }, (_, de) => [...CAN_MOVE[DAME][de], ...CAN_MOVE[CAVALIER][de]]);
// BETWEEN[de][vers] : cases strictement entre de et vers (lignes, colonnes, diagonales)
const BETWEEN = Array.from({ length: 25 }, () => Array.from({ length: 25 }, () => []));
for (let de = 0; de < 25; de++) {
  for (let vers = 0; vers < 25; vers++) {
    const r0 = de % 5, c0 = Math.floor(de / 5), r1 = vers % 5, c1 = Math.floor(vers / 5);
    if (!(r1 === r0 || c1 === c0 || Math.abs(r1 - r0) === Math.abs(c1 - c0))) continue;
    if (de === vers) continue;
    const dr = Math.sign(r1 - r0), dc = Math.sign(c1 - c0);
    let r = r0 + dr, c = c0 + dc;
    while (!(r === r1 && c === c1)) { BETWEEN[de][vers].push(c * 5 + r); r += dr; c += dc; }
  }
}

const PLATEAU_INITIAL = [4, 1, 0, -1, -4, 2, 1, 0, -1, -2, 3, 1, 0, -1, -3, 5, 1, 0, -1, -5, 6, 1, 0, -1, -6];
const HASH_INITIAL = [2025569903, 1172890342];

// ------------------------------------------------------------------ état
// { plateau: Int8Array(25), trait: 0 blancs / 1 noirs, demiCoupsSansProgres, nbCoups (_step_count),
//   hash: [h0, h1], histHash: Uint32Array(257*2), histPlateaux: Int8Array(8*25) (vus du joueur au trait),
//   legaux: Uint8Array(1225), fini, gainDernier : gain (+1 mat, 0 sinon) du joueur qui vient de jouer }
export function etatInitial() {
  const s = {
    plateau: Int8Array.from(PLATEAU_INITIAL), trait: 0, demiCoupsSansProgres: 0, nbCoups: 0,
    hash: [...HASH_INITIAL], histHash: new Uint32Array((MAX_DEMI_COUPS + 1) * 2),
    histPlateaux: new Int8Array(8 * 25), fini: false, gainDernier: 0,
  };
  s.histHash[0] = HASH_INITIAL[0]; s.histHash[1] = HASH_INITIAL[1];
  s.histPlateaux.set(PLATEAU_INITIAL, 0);
  s.legaux = masqueLegal(s.plateau);
  return s;
}

function copier(s) {
  return { ...s, plateau: s.plateau.slice(), hash: [...s.hash], histHash: s.histHash.slice(),
           histPlateaux: s.histPlateaux.slice(), legaux: s.legaux.slice() };
}

// plateau vu de l'autre joueur : -flip(reshape(5,5), axis=1)
function retourner(p) {
  const q = new Int8Array(p.length);
  for (let k = 0; k < p.length; k += 25)
    for (let c = 0; c < 5; c++) for (let r = 0; r < 5; r++) q[k + c * 5 + r] = -p[k + c * 5 + 4 - r];
  return q;
}
const retournerCase = x => (x === -1 ? -1 : Math.floor(x / 5) * 5 + (4 - (x % 5)));

function pseudoLegal(p, de, vers) {
  if (vers < 0) return false;
  const piece = p[de];
  if (!(piece >= 0 && p[vers] <= 0)) return false;
  if (!CAN_MOVE_SET[piece][de].has(vers)) return false;
  for (const b of BETWEEN[de][vers]) if (p[b] !== 0) return false;
  const memeColonne = Math.floor(vers / 5) === Math.floor(de / 5);
  if (piece === PION && memeColonne && p[vers] < 0) return false;      // un pion ne prend pas tout droit
  if (piece === PION && !memeColonne && p[vers] >= 0) return false;    // ni ne va en diagonale sans prendre
  return true;
}

// le joueur dont c'est la vue (p) peut-il prendre le roi adverse ?
function metEnEchec(p) {
  let roi = 0, best = Infinity;
  for (let i = 0; i < 25; i++) { const d = Math.abs(p[i] + ROI); if (d < best) { best = d; roi = i; } }   // argmin
  for (const de of CAN_MOVE_ANY[roi]) if (pseudoLegal(p, de, roi)) return true;
  return false;
}

function deplacerPieces(p, de, vers, sousPromo) {
  const q = p.slice();
  let piece = q[de];
  if (piece === PION && de % 5 === 3 && sousPromo < 0) piece = DAME;
  if (sousPromo >= 0) piece = [TOUR, FOU, CAVALIER][sousPromo];
  q[de] = 0; q[vers] = piece;
  return q;
}

function masqueLegal(p) {
  const m = new Uint8Array(NB_ACTIONS);
  for (let de = 0; de < 25; de++) {
    const piece = p[de];
    if (piece <= 0) continue;
    for (const vers of CAN_MOVE[piece][de]) {
      if (!pseudoLegal(p, de, vers)) continue;
      if (metEnEchec(retourner(deplacerPieces(p, de, vers, -1)))) continue;
      m[de * 49 + PLANE_MAP[de][vers]] = 1;
    }
  }
  for (const de of [3, 8, 13, 18, 23]) {            // sous-promotions : légales si la promotion en dame l'est
    for (let plan = 0; plan < 9; plan++) {
      const vers = TO_MAP[de][plan];
      if (p[de] === PION && vers >= 0 && m[de * 49 + PLANE_MAP[de][vers]]) m[de * 49 + plan] = 1;
    }
  }
  return m;
}

function materielInsuffisant(p) {
  let nb = 0, nbPTD = 0, nbFous = 0, nbFousNoirs = 0;
  for (let i = 0; i < 25; i++) {
    const a = Math.abs(p[i]);
    if (a !== 0) nb++;
    if (a >= TOUR || a === PION) nbPTD++;
    if (a === FOU) { nbFous++; if (i % 2 === 0) nbFousNoirs++; }
  }
  nbPTD -= 2;
  return nb <= 2 || (nb === 3 && nbPTD === 0) || (nb === nbFous + 2 && (nbFousNoirs === nbFous || nbFousNoirs === 0));
}

export function decoderAction(a) {
  const de = Math.floor(a / 49), plan = a % 49;
  return { de, vers: TO_MAP[de][plan], sousPromo: plan >= 9 ? -1 : Math.floor(plan / 3) };
}

// env.step de pgx (core.step + _step) ; ne modifie pas s
export function jouer(s, action) {
  if (s.fini) { const t = copier(s); t.gainDernier = 0; return t; }
  if (!s.legaux[action]) throw new Error(`coup illégal ${action}`);
  const t = copier(s);
  t.nbCoups = s.nbCoups + 1;
  const { de, vers, sousPromo } = decoderAction(action);
  // hash Zobrist (avant le coup, comme pgx) ; une promotion en dame y reste un pion, comme dans pgx
  let source = s.trait === 0 ? s.plateau[de] + 6 : -s.plateau[de] + 6;
  const dest = s.trait === 0 ? s.plateau[vers] + 6 : -s.plateau[vers] + 6;
  const deB = s.trait === 0 ? de : retournerCase(de), versB = s.trait === 0 ? vers : retournerCase(vers);
  const h = [...s.hash];
  const xor = (c, pc) => { h[0] ^= ZOBRIST_BOARD[c][pc][0]; h[1] ^= ZOBRIST_BOARD[c][pc][1]; };
  xor(deB, source); xor(deB, 6); xor(versB, dest);
  if (sousPromo >= 0) source = s.trait === 0 ? source + 3 - sousPromo : source - (3 - sousPromo);
  xor(versB, source);
  h[0] ^= ZOBRIST_SIDE[0]; h[1] ^= ZOBRIST_SIDE[1];
  t.hash = [h[0] >>> 0, h[1] >>> 0];
  // compteurs, puis le coup
  const prise = s.plateau[vers] < 0;
  t.demiCoupsSansProgres = (prise || s.plateau[de] === PION) ? 0 : s.demiCoupsSansProgres + 1;
  // on passe à l'autre joueur
  t.plateau = retourner(deplacerPieces(s.plateau, de, vers, sousPromo));
  t.trait = 1 - s.trait;
  const hist = retourner(s.histPlateaux);
  t.histPlateaux = new Int8Array(8 * 25);
  t.histPlateaux.set(t.plateau, 0); t.histPlateaux.set(hist.subarray(0, 7 * 25), 25);
  t.histHash = new Uint32Array(s.histHash.length);
  t.histHash[0] = t.hash[0]; t.histHash[1] = t.hash[1]; t.histHash.set(s.histHash.subarray(0, s.histHash.length - 2), 2);
  t.legaux = masqueLegal(t.plateau);
  // fin de partie
  let aUnCoup = false;
  for (let i = 0; i < NB_ACTIONS; i++) if (t.legaux[i]) { aUnCoup = true; break; }
  let rep = -1;
  for (let i = 0; i < t.histHash.length; i += 2) if (t.histHash[i] === t.hash[0] && t.histHash[i + 1] === t.hash[1]) rep++;
  t.fini = !aUnCoup || t.demiCoupsSansProgres >= 100 || materielInsuffisant(t.plateau) || rep >= 2;
  const mat = !aUnCoup && metEnEchec(retourner(t.plateau));
  t.gainDernier = mat ? 1 : 0;
  if (t.nbCoups >= MAX_DEMI_COUPS) t.fini = true;
  // pour l'affichage seulement
  t.raison = !t.fini ? "" : mat ? "échec et mat" : !aUnCoup ? "pat" : rep >= 2 ? "triple répétition"
    : t.demiCoupsSansProgres >= 100 ? "100 demi-coups sans prise ni coup de pion"
    : materielInsuffisant(t.plateau) ? "matériel insuffisant" : "limite de 256 demi-coups";
  if (t.fini) t.legaux = new Uint8Array(NB_ACTIONS).fill(1);
  return t;
}

// observation 5×5×115 (Float32Array, ordre [ligne][colonne][plan]) pour le joueur au trait
export function observation(s) {
  const obs = new Float32Array(5 * 5 * 115);
  const set = (i, j, k, v) => { obs[(i * 5 + j) * 115 + k] = v; };
  for (let t = 0; t < 8; t++) {
    const h0 = s.histHash[2 * t], h1 = s.histHash[2 * t + 1];
    let rep = -1;
    for (let i = 0; i < s.histHash.length; i += 2) if (s.histHash[i] === h0 && s.histHash[i + 1] === h1) rep++;
    if (h0 === 0 && h1 === 0) rep = 0;
    for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
      const v = s.histPlateaux[t * 25 + j * 5 + (4 - i)];             // rot90(k=1)
      for (let p = 1; p <= 6; p++) {
        if (v === p) set(i, j, t * 14 + p - 1, 1);
        if (v === -p) set(i, j, t * 14 + 6 + p - 1, 1);
      }
      set(i, j, t * 14 + 12, rep === 0 ? 1 : 0);
      set(i, j, t * 14 + 13, rep >= 1 ? 1 : 0);
    }
  }
  for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
    set(i, j, 112, s.trait);
    set(i, j, 113, Math.fround(s.nbCoups / MAX_DEMI_COUPS));
    set(i, j, 114, Math.fround(s.demiCoupsSansProgres * Math.fround(0.01)));   // pgx sous jit : h × 0,01 (float32), pas h / 100
  }
  return obs;
}

// ------------------------------------------------------------------ pour l'interface (cases vues des blancs)
export const caseBlanche = (x, trait) => (trait === 0 ? x : retournerCase(x));
export const nomCase = x => "abcde"[Math.floor(x / 5)] + (x % 5 + 1);

export function plateauBlanc(s) {
  return Array.from(s.trait === 0 ? s.plateau : retourner(s.plateau));
}

// [{action, de, vers, promo}] ; promo : 'D', 'T', 'F', 'C' ou ''
export function coupsLegaux(s) {
  if (s.fini) return [];
  const out = [];
  for (let a = 0; a < NB_ACTIONS; a++) {
    if (!s.legaux[a]) continue;
    const de = Math.floor(a / 49), plan = a % 49, vers = TO_MAP[de][plan];
    let promo = "";
    if (s.plateau[de] === PION && vers % 5 === 4) promo = plan < 9 ? "TFC"[Math.floor(plan / 3)] : "D";
    out.push({ action: a, de: caseBlanche(de, s.trait), vers: caseBlanche(vers, s.trait), promo });
  }
  return out;
}

export const texteCoup = c => nomCase(c.de) + "-" + nomCase(c.vers) + (c.promo ? "=" + c.promo : "");

// résultat d'une partie finie, du point de vue des blancs : +1, 0 ou -1
export function resultatBlancs(s) {
  if (!s.fini || !s.gainDernier) return 0;
  return s.trait === 1 ? 1 : -1;         // le joueur qui vient de mater est celui qui n'est pas au trait
}
