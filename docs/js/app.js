// Interface : échiquier, choix de l'adversaire et de la réflexion, analyse du dernier coup de l'IA.
import { etatInitial, jouer, coupsLegaux, texteCoup, plateauBlanc, resultatBlancs } from "./regles.js";

const SYMB = { 1: "♟", 2: "♞", 3: "♝", 4: "♜", 5: "♛", 6: "♚" };
const $ = id => document.getElementById(id);
const moteur = new Worker(new URL("./moteur.js", import.meta.url), { type: "module" });
let AGENTS = [], numero = 0;
const enAttente = new Map();
moteur.onmessage = ({ data }) => { enAttente.get(data.id)?.(data); enAttente.delete(data.id); };
const demander = msg => new Promise(ok => { const id = ++numero; enAttente.set(id, ok); moteur.postMessage({ ...msg, id }); });

// ------------------------------------------------------------------ partie
let P = null;                // { etat, humain, entree, journal, historique, analyse, generation }
let choisie = null, enAttentePromo = null, generation = 0, chargement = true;
const TEMPERATURE = 0.5;     // celle du tournoi : l'Elo affiché n'est valable qu'à cette température

function nouvelle(entree) {
  const c = $("couleur").value, humain = c === "hasard" ? (Math.random() < 0.5 ? 0 : 1) : +c;
  P = { etat: etatInitial(), humain, entree, journal: [], historique: [], analyse: null, generation: ++generation };
  choisie = null;
  dessiner();
  tourIA();
}

function appliquer(action, auteur) {
  const c = coupsLegaux(P.etat).find(c => c.action === action);
  P.historique.push({ etat: P.etat, journal: [...P.journal] });
  P.journal.push({ auteur, coup: texteCoup(c), de: c.de, vers: c.vers });
  P.etat = jouer(P.etat, action);
}

async function tourIA() {
  if (P.etat.fini || P.etat.trait === P.humain) { dessiner(); return; }
  const g = P.generation, etat = P.etat;
  $("statut").textContent = "L'IA réfléchit…";
  const r = await demander({ type: "jouer", agent: P.entree.agent, recherche: P.entree.recherche, temperature: TEMPERATURE, etat });
  if (g !== P.generation || etat !== P.etat) return;        // partie relancée ou coup annulé entre-temps
  if (r.erreur) { $("statut").textContent = "Erreur : " + r.erreur; return; }
  const legaux = coupsLegaux(etat);
  const top = legaux.map(c => ({ coup: texteCoup(c), p: r.pi[c.action], visites: r.visites ? r.visites[c.action] : undefined }))
    .sort((a, b) => b.p - a.p).slice(0, 5);
  P.analyse = { valeur: r.valeur, recherche: P.entree.recherche, top, ms: r.ms,
                simulations: r.visites ? r.visites.reduce((a, b) => a + b, 0) : 0 };
  appliquer(r.action, "ia");
  dessiner();
}

function annuler() {
  if (!P) return;
  P.generation = ++generation;                               // ignore une réponse de l'IA en cours
  while (P.historique.length) {
    ({ etat: P.etat, journal: P.journal } = P.historique.pop());
    if (P.etat.trait === P.humain) break;
  }
  P.analyse = null; choisie = null;
  dessiner();
  tourIA();
}

// ------------------------------------------------------------------ affichage
function dessiner() {
  const pl = $("plateau");
  pl.innerHTML = "";
  const plateau = plateauBlanc(P.etat), coups = P.etat.trait === P.humain ? coupsLegaux(P.etat) : [];
  const noirEnBas = P.humain === 1;
  const rangs = noirEnBas ? [0, 1, 2, 3, 4] : [4, 3, 2, 1, 0], cols = noirEnBas ? [4, 3, 2, 1, 0] : [0, 1, 2, 3, 4];
  const dernier = P.journal.at(-1);
  const cibles = choisie === null ? [] : coups.filter(c => c.de === choisie).map(c => c.vers);
  for (const r of rangs) {
    const lab = document.createElement("div"); lab.className = "coord"; lab.textContent = r + 1; pl.appendChild(lab);
    for (const c of cols) {
      const x = c * 5 + r, v = plateau[x], d = document.createElement("div");
      d.className = "case " + ((c + r) % 2 === 0 ? "fonce" : "clair");
      if (dernier && (x === dernier.de || x === dernier.vers)) d.classList.add("dernier");
      if (x === choisie) d.classList.add("sel");
      if (cibles.includes(x)) { d.classList.add("cible"); if (v !== 0) d.classList.add("prise"); }
      if (v !== 0) {
        const s = document.createElement("span");
        s.className = "piece " + (v > 0 ? "b" : "n"); s.textContent = SYMB[Math.abs(v)]; d.appendChild(s);
      }
      d.onclick = () => clic(x, coups);
      pl.appendChild(d);
    }
  }
  pl.appendChild(document.createElement("div"));
  for (const c of cols) { const l = document.createElement("div"); l.className = "coord"; l.textContent = "abcde"[c]; pl.appendChild(l); }

  const st = $("statut");
  if (P.etat.fini) {
    const res = resultatBlancs(P.etat);
    st.textContent = (res > 0 ? "Les blancs gagnent" : res < 0 ? "Les noirs gagnent" : "Partie nulle") + ` (${P.etat.raison})` +
      (res === 0 ? "" : (res > 0) === (P.humain === 0) ? " — tu gagnes !" : " — l'IA gagne");
  } else if (chargement) st.textContent = "Chargement de l'agent…";
  else st.textContent = (P.etat.trait === P.humain ? "À toi de jouer" : "L'IA réfléchit…") + (P.etat.trait === 0 ? " (blancs)" : " (noirs)");
  if (P.entree) $("adversaire").innerHTML = `Adversaire : <b>${P.entree.nom}</b>, ${P.entree.detail} — Elo ${P.entree.elo}` +
    ` · tu as les ${P.humain === 0 ? "blancs" : "noirs"}`;

  $("journal").innerHTML = P.journal.map((j, i) =>
    `<div>${Math.floor(i / 2) + 1}${i % 2 ? "…" : "."} ${j.coup} <span style="color:#888">(${j.auteur === "ia" ? "IA" : "toi"})</span></div>`).join("");
  $("journal").scrollTop = $("journal").scrollHeight;
  $("annuler").disabled = !P.historique.length;

  const an = $("analyse"), a = P.analyse;
  if (!a) an.textContent = "—";
  else {
    an.innerHTML = `<div style="margin-bottom:8px">Évaluation de la position (de son point de vue) :
      <b>${a.valeur >= 0 ? "+" : ""}${a.valeur.toFixed(2)}</b> <span style="color:#777">(−1 perdu, +1 gagné)</span></div>` +
      `<div class="petit" style="margin-bottom:4px">${a.recherche
        ? `Après réflexion (${a.simulations} positions regardées, ${(a.ms / 1000).toFixed(1)} s) : politique améliorée π′ et visites`
        : "Intuition du réseau (sans réflexion)"}</div>` +
      a.top.map(t => `<div class="ligne-top"><span>${t.coup}</span>
        <div class="barre" style="width:${Math.max(2, 100 * t.p)}%"></div><span>${Math.round(100 * t.p)} %${
        t.visites !== undefined ? ` · ${t.visites} v.` : ""}</span></div>`).join("");
  }
}

function clic(x, coups) {
  if (chargement || P.etat.fini || P.etat.trait !== P.humain) return;
  if (choisie !== null) {
    const possibles = coups.filter(c => c.de === choisie && c.vers === x);
    if (possibles.length === 1) { coupHumain(possibles[0].action); return; }
    if (possibles.length > 1) { enAttentePromo = possibles; $("promo").style.display = "flex"; return; }
  }
  choisie = coups.some(c => c.de === x) ? x : null;
  dessiner();
}

function coupHumain(action) {
  choisie = null; enAttentePromo = null; $("promo").style.display = "none";
  appliquer(action, "humain");
  dessiner();
  tourIA();
}

document.querySelectorAll("#promo button").forEach(b => b.onclick = () => {
  const c = enAttentePromo && enAttentePromo.find(c => c.promo === b.dataset.p);
  if (c) coupHumain(c.action);
});

// ------------------------------------------------------------------ classement : choix de l'adversaire
const DESCRIPTION = { A: "self-play", B: "self-play + anciennes versions", C: "population de 4",
  C_STAB: "population stabilisée", PRINC: "principal + aides", PRINCN: "principal + aides neufs",
  PRINC2: "principal + 2 aides", PRINC_SP: "principal + aides, self-play", PRINC_AIDES: "principal contre ses aides" };
let ENTREES = [], choix = null;

// une entrée par (version, budget, réflexion) dont l'Elo a été mesuré, avec la meilleure graine
function construireEntrees() {
  const meilleure = new Map();
  for (const a of AGENTS) {
    for (const [r, elo] of [["", a.elo], ...Object.entries(a.elo_mcts || {})]) {
      if (elo === undefined || elo === null) continue;
      const m = a.nom.match(/^(.*)_s\d+@(\d+M)$/), cle = (m ? m[1] + "@" + m[2] : a.nom) + "|" + r;
      if (!meilleure.has(cle) || elo > meilleure.get(cle).elo) meilleure.set(cle, { agent: a, recherche: r, elo, m });
    }
  }
  ENTREES = [...meilleure.values()].map(e => {
    const reflexion = e.recherche ? "réflexion " + e.recherche.replace("x", " / ") : "sans réflexion";
    const nom = e.m ? e.m[1] + (e.m[2] === "8M" ? "" : ` (${e.m[2].replace("M", " M")})`) : "AlphaZero de Pgx";
    const quoi = e.m ? DESCRIPTION[e.m[1]] || "" : "modèle de référence";
    return { ...e, nom, detail: reflexion, quoi };
  }).sort((x, y) => y.elo - x.elo);
}

function dessinerClassement() {
  const max = ENTREES[0].elo;
  $("liste").innerHTML = ENTREES.map((e, i) => `<button class="ent${e === choix ? " actif" : ""}" data-i="${i}"
      title="${e.quoi}"><span class="nom">${e.nom}</span><span class="elo">${e.elo}</span>
      <span class="det"><span>${e.detail}</span><span class="jauge"><i style="width:${100 * e.elo / max}%"></i></span></span></button>`).join("");
  $("liste").querySelectorAll(".ent").forEach(b => b.onclick = () => jouerContre(ENTREES[+b.dataset.i]));
}

async function jouerContre(entree) {
  if (chargement && P && P.entree) return;
  choix = entree; dessinerClassement();
  chargement = true; $("nouvelle").disabled = true;
  $("statut").textContent = "Chargement de l'agent…";
  const r = await demander({ type: "charger", agent: entree.agent });
  chargement = false; $("nouvelle").disabled = false;
  if (r.erreur) { $("statut").textContent = "Erreur : " + r.erreur; return; }
  nouvelle(entree);
}

$("nouvelle").onclick = () => jouerContre(choix);
$("annuler").onclick = annuler;

(async () => {
  AGENTS = await (await fetch(new URL("../agents.json", import.meta.url))).json();
  construireEntrees();
  P = { etat: etatInitial(), humain: 0, journal: [], historique: [], analyse: null, generation: 0 };
  dessiner();
  jouerContre(ENTREES.find(e => e.agent.nom === "A_s0@8M" && e.recherche === "32x8") || ENTREES[0]);
})();
