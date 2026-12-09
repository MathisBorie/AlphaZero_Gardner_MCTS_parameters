// Compare le site (docs/js) aux références de pgx, jax et mctx (generer_references.py).
//   node 7_jouer/export_web/tests/test.mjs
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { etatInitial, jouer, observation } from "../../../docs/js/regles.js";
import { lirePoids, creerReseau } from "../../../docs/js/reseau.js";
import { chercher } from "../../../docs/js/recherche.js";

const ICI = path.dirname(fileURLToPath(import.meta.url));
const DOCS = path.join(ICI, "..", "..", "..", "docs");
const ref = JSON.parse(gunzipSync(readFileSync(path.join(ICI, "references.json.gz"))).toString());
let echecs = 0;
const verifier = (ok, msg) => { if (!ok) { echecs++; if (echecs <= 20) console.log("  ÉCHEC", msg); } };

const TABLE = new Uint32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c >>> 0; });
function crc32(typed) {
  const b = new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
  let c = 0xffffffff;
  for (const x of b) c = TABLE[(c ^ x) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
const rejouer = actions => actions.reduce((s, a) => jouer(s, a), etatInitial());

// ---------------------------------------------------------------- règles
{
  let n = 0;
  const e0 = echecs;
  for (const [g, p] of ref.parties.entries()) {
    let s = etatInitial();
    p.etapes.forEach((e, k) => {
      if (k > 0) s = jouer(s, p.actions[k - 1]);
      n++;
      const ici = `partie ${g}, demi-coup ${k}`;
      verifier(crc32(observation(s)) === e.obs, `${ici} : observation`);
      verifier(crc32(s.legaux) === e.legaux, `${ici} : coups légaux`);
      verifier(s.fini === e.fini, `${ici} : fin ${s.fini} au lieu de ${e.fini}`);
      verifier(s.gainDernier === e.gain, `${ici} : gain ${s.gainDernier} au lieu de ${e.gain}`);
    });
  }
  console.log(`règles : ${ref.parties.length} parties, ${n} positions, ${echecs - e0} différences`);
}

// ---------------------------------------------------------------- réseau
const agents = JSON.parse(readFileSync(path.join(DOCS, "agents.json")));
const reseaux = {};
const reseau = nom => {
  if (!reseaux[nom]) {
    const d = agents.find(a => a.nom === nom);
    const buf = readFileSync(path.join(DOCS, d.fichier));
    reseaux[nom] = creerReseau(d, lirePoids(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), d));
  }
  return reseaux[nom];
};
{
  const ecart = {};
  for (const r of ref.reseau) {
    const t0 = performance.now();
    const { logits, valeur } = reseau(r.agent)(observation(rejouer(r.actions)));
    const dt = performance.now() - t0;
    let e = Math.abs(valeur - r.valeur);
    logits.forEach((v, i) => { e = Math.max(e, Math.abs(v - r.logits[i])); });
    const x = (ecart[r.agent] ??= { max: 0, ms: 0, n: 0 });
    x.max = Math.max(x.max, e); x.ms += dt; x.n++;
  }
  for (const [nom, x] of Object.entries(ecart)) {
    console.log(`réseau ${nom} : écart max ${x.max.toExponential(2)} (logits et valeur), ${(x.ms / x.n).toFixed(1)} ms par évaluation`);
    verifier(x.max < 2e-3, `réseau ${nom} : écart ${x.max}`);
  }
}

// ---------------------------------------------------------------- recherche (gumbel_scale = 0)
{
  const stats = {};
  for (const r of ref.recherche) {
    const t0 = performance.now();
    const out = chercher(reseau(r.agent), rejouer(r.actions), { n: r.n, m: r.m, echelleGumbel: 0 });
    const dt = performance.now() - t0;
    const cle = `${r.agent} ${r.n}x${r.m}`;
    const x = (stats[cle] ??= { n: 0, coup: 0, visites: 0, pi: 0, ms: 0 });
    x.n++; x.ms += dt;
    const vis = new Map(r.visites);
    let memesVisites = true;
    out.visites.forEach((v, a) => { if (v !== (vis.get(a) ?? 0)) memesVisites = false; });
    x.visites += memesVisites;
    x.coup += out.action === r.action;
    for (const [a, p] of r.pi) x.pi = Math.max(x.pi, Math.abs(out.pi[a] - p));
    verifier(memesVisites && out.action === r.action, `recherche ${cle} après ${r.actions.length} demi-coups`);
  }
  for (const [cle, x] of Object.entries(stats))
    console.log(`recherche ${cle} : même coup ${x.coup}/${x.n}, mêmes visites ${x.visites}/${x.n}, écart max π′ ${x.pi.toExponential(1)}, ${(x.ms / x.n).toFixed(0)} ms`);
}

console.log(echecs ? `\n${echecs} échec(s)` : "\ntout est identique");
process.exit(echecs ? 1 : 0);
