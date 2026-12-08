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
let P = null;                // { etat, humain, agent, recherche, temperature, journal, historique, analyse, generation }
let choisie = null, enAttentePromo = null, generation = 0, chargement = true;

function nouvelle() {
  const agent = AGENTS.find(a => a.nom === $("agent").value);
  P = { etat: etatInitial(), humain: +$("couleur").value, agent, recherche: $("recherche").value,
        temperature: +$("temperature").value, journal: [], historique: [], analyse: null, generation: ++generation };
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
  const r = await demander({ type: "jouer", agent: P.agent, recherche: P.recherche, temperature: P.temperature, etat });
  if (g !== P.generation || etat !== P.etat) return;        // partie relancée ou coup annulé entre-temps
  if (r.erreur) { $("statut").textContent = "Erreur : " + r.erreur; return; }
  const legaux = coupsLegaux(etat);
  const top = legaux.map(c => ({ coup: texteCoup(c), p: r.pi[c.action], visites: r.visites ? r.visites[c.action] : undefined }))
    .sort((a, b) => b.p - a.p).slice(0, 5);
  P.analyse = { valeur: r.valeur, recherche: P.recherche, top, ms: r.ms,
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

// ------------------------------------------------------------------ choix de l'adversaire
const nomAgent = a => (a.nom === "pgx" ? "Pgx (AlphaZero de référence)" : a.nom.replace("@", " à "));
const groupe = nom => nom.replace(/_s\d@/, "@");

// pour le réglage choisi : agents dont l'Elo a été mesuré, et pour chaque version sa meilleure graine
function majAgents() {
  const r = $("recherche").value, sel = $("agent"), courant = sel.value;
  const eloDe = a => (r ? a.elo_mcts[r] : a.elo);
  const meilleure = {};
  for (const a of AGENTS.filter(a => eloDe(a) !== undefined)) {
    const g = groupe(a.nom);
    if (!meilleure[g] || eloDe(a) > eloDe(meilleure[g])) meilleure[g] = a;
  }
  const dispo = Object.values(meilleure).sort((x, y) => eloDe(y) - eloDe(x));
  sel.innerHTML = dispo.map(a => `<option value="${a.nom}">${nomAgent(a)} — Elo ${eloDe(a)}</option>`).join("");
  const meme = dispo.find(a => groupe(a.nom) === groupe(courant || ""));
  if (meme) sel.value = meme.nom;
  $("style").style.display = r ? "none" : "";
  const a = AGENTS.find(x => x.nom === sel.value);
  $("elo").textContent = a ? `${nomAgent(a)}, ${r ? "avec réflexion " + r.replace("x", " simulations / ") + " coups" : "réseau seul"} : `
    + `Elo du tournoi ${eloDe(a)} (aléatoire = 0)` : "";
}

$("recherche").onchange = majAgents;
$("agent").onchange = majAgents;
$("nouvelle").onclick = async () => {
  const agent = AGENTS.find(a => a.nom === $("agent").value);
  chargement = true; $("nouvelle").disabled = true;
  $("statut").textContent = "Chargement de l'agent…";
  const r = await demander({ type: "charger", agent });
  chargement = false; $("nouvelle").disabled = false;
  if (r.erreur) { $("statut").textContent = "Erreur : " + r.erreur; return; }
  nouvelle();
};
$("annuler").onclick = annuler;

(async () => {
  AGENTS = await (await fetch(new URL("../agents.json", import.meta.url))).json();
  $("recherche").value = "32x8";
  majAgents();
  $("agent").value = AGENTS.find(a => a.nom === "A_s0@8M") ? "A_s0@8M" : $("agent").value;
  majAgents();
  P = { etat: etatInitial(), humain: 0, journal: [], historique: [], analyse: null, generation: 0 };
  dessiner();
  $("nouvelle").onclick();
})();
