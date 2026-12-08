// Réseaux de neurones en JS pur (pas de bibliothèque) : entrée 5×5×115, sortie (logits sur 1225 coups, valeur).
//   - "ppo"    : notre ActeurCritique (experiences/ligue.py) : conv 3×3, blocs résiduels, têtes politique et valeur
//   - "pgx_az" : le modèle AlphaZero de référence de Pgx (ResNet v2 avec BatchNorm, figée en affine a·x + b)
// Poids : un fichier binaire par agent (float16 ou float32), tenseurs dans l'ordre de agents.json.
// Vérifié contre jax/flax et haiku par experiences/web/tests.

function f16VersF32(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    out[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}

// buffer (ArrayBuffer) + description (entrée de agents.json) -> { nom: Float32Array }
export function lirePoids(buffer, desc) {
  const brut = desc.dtype === "f16" ? f16VersF32(new Uint16Array(buffer)) : new Float32Array(buffer);
  const t = {};
  let k = 0;
  for (const [nom, forme] of desc.tenseurs) {
    const n = forme.reduce((a, b) => a * b, 1);
    t[nom] = brut.subarray(k, k + n);
    k += n;
  }
  if (k !== brut.length) throw new Error(`poids : ${brut.length} valeurs lues, ${k} attendues`);
  return t;
}

// ------------------------------------------------------------------ opérations (activations 5×5×C, ordre [i][j][c])
function conv(x, cin, w, b, cout, k) {             // padding SAME, noyau k×k (k = 1 ou 3), poids [kh][kw][cin][cout]
  const y = new Float64Array(25 * cout), p = (k - 1) / 2;
  for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
    const o = (i * 5 + j) * cout;
    for (let c2 = 0; c2 < cout; c2++) y[o + c2] = b[c2];
    for (let di = 0; di < k; di++) {
      const ii = i + di - p;
      if (ii < 0 || ii > 4) continue;
      for (let dj = 0; dj < k; dj++) {
        const jj = j + dj - p;
        if (jj < 0 || jj > 4) continue;
        const xo = (ii * 5 + jj) * cin, wo = (di * k + dj) * cin * cout;
        for (let c = 0; c < cin; c++) {
          const v = x[xo + c];
          if (v === 0) continue;
          const wc = wo + c * cout;
          for (let c2 = 0; c2 < cout; c2++) y[o + c2] += v * w[wc + c2];
        }
      }
    }
  }
  return y;
}
function dense(x, w, b, nout) {                    // poids [nin][nout]
  const y = Float64Array.from(b);
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    if (v === 0) continue;
    const o = i * nout;
    for (let j = 0; j < nout; j++) y[j] += v * w[o + j];
  }
  return y;
}
const relu = x => x.map(v => (v > 0 ? v : 0));
function affine(x, a, b, c) {                      // BatchNorm figée, par canal
  const y = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) { const k = i % c; y[i] = x[i] * a[k] + b[k]; }
  return y;
}
const plus = (x, y) => x.map((v, i) => v + y[i]);

// ------------------------------------------------------------------ architectures
function ppo(T, obs, desc) {
  const C = desc.canaux;
  let x = relu(conv(obs, 115, T["entree.w"], T["entree.b"], C, 3));
  for (let k = 0; k < desc.blocs; k++) {
    const y = relu(conv(x, C, T[`bloc${k}.c1.w`], T[`bloc${k}.c1.b`], C, 3));
    x = relu(plus(x, conv(y, C, T[`bloc${k}.c2.w`], T[`bloc${k}.c2.b`], C, 3)));
  }
  const p = relu(conv(x, C, T["pol.conv.w"], T["pol.conv.b"], 32, 1));
  const logits = dense(p, T["pol.dense.w"], T["pol.dense.b"], 1225);
  let v = relu(conv(x, C, T["val.conv.w"], T["val.conv.b"], 8, 1));
  v = relu(dense(v, T["val.d1.w"], T["val.d1.b"], 64));
  v = dense(v, T["val.d2.w"], T["val.d2.b"], 1);
  return { logits, valeur: Math.tanh(v[0]) };
}

function pgxAz(T, obs, desc) {
  const C = desc.canaux;
  let x = conv(obs, 115, T["entree.w"], T["entree.b"], C, 3);
  for (let k = 0; k < desc.blocs; k++) {
    let y = relu(affine(x, T[`bloc${k}.bn1.a`], T[`bloc${k}.bn1.b`], C));
    y = conv(y, C, T[`bloc${k}.c1.w`], T[`bloc${k}.c1.b`], C, 3);
    y = relu(affine(y, T[`bloc${k}.bn2.a`], T[`bloc${k}.bn2.b`], C));
    y = conv(y, C, T[`bloc${k}.c2.w`], T[`bloc${k}.c2.b`], C, 3);
    x = plus(x, y);
  }
  x = relu(affine(x, T["fin.bn.a"], T["fin.bn.b"], C));
  let p = conv(x, C, T["pol.conv.w"], T["pol.conv.b"], 2, 1);
  p = relu(affine(p, T["pol.bn.a"], T["pol.bn.b"], 2));
  const logits = dense(p, T["pol.dense.w"], T["pol.dense.b"], 1225);
  let v = conv(x, C, T["val.conv.w"], T["val.conv.b"], 1, 1);
  v = relu(affine(v, T["val.bn.a"], T["val.bn.b"], 1));
  v = relu(dense(v, T["val.d1.w"], T["val.d1.b"], C));
  v = dense(v, T["val.d2.w"], T["val.d2.b"], 1);
  return { logits, valeur: Math.tanh(v[0]) };
}

// fonction obs -> {logits: Float64Array(1225), valeur}
export function creerReseau(desc, tenseurs) {
  const f = { ppo, pgx_az: pgxAz }[desc.arch];
  if (!f) throw new Error(`architecture inconnue : ${desc.arch}`);
  return obs => f(tenseurs, obs, desc);
}
