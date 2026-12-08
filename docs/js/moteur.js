// Web Worker : charge les poids des agents et calcule le coup de l'IA (réseau seul ou recherche Gumbel),
// sans bloquer la page.
import { lirePoids, creerReseau } from "./reseau.js";
import { chercher, coupReseau } from "./recherche.js";

const reseaux = new Map();

async function reseau(desc) {
  if (!reseaux.has(desc.nom)) {
    const r = await fetch(new URL("../" + desc.fichier, import.meta.url));
    if (!r.ok) throw new Error(`poids introuvables : ${desc.fichier}`);
    reseaux.set(desc.nom, creerReseau(desc, lirePoids(await r.arrayBuffer(), desc)));
  }
  return reseaux.get(desc.nom);
}

onmessage = async ({ data }) => {
  try {
    const f = await reseau(data.agent);
    if (data.type === "charger") { postMessage({ id: data.id }); return; }
    const t0 = performance.now();
    let sortie;
    if (data.recherche) {
      const [n, m] = data.recherche.split("x").map(Number);
      sortie = chercher(f, data.etat, { n, m });
    } else {
      sortie = coupReseau(f, data.etat, data.temperature);
    }
    postMessage({ id: data.id, action: sortie.action, pi: sortie.pi, visites: sortie.visites, valeur: sortie.valeur,
                  ms: performance.now() - t0 });
  } catch (e) {
    postMessage({ id: data.id, erreur: String(e) });
  }
};
