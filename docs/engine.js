// The model, in the browser. Nothing is sent to any server.
const Engine = (D) => {
  const names = Object.keys(D.features);
  const m = names.length;

  function predict(x) {
    const xs = x.map(Math.fround); // scikit-learn compares 32-bit floats
    let total = 0;
    for (const t of D.trees) {
      let n = 0;
      while (t.l[n] !== -1) n = xs[t.f[n]] <= t.t[n] ? t.l[n] : t.r[n];
      total += t.v[n];
    }
    return total / D.trees.length;
  }

  // Exact Shapley values: average the model over every subset of known features.
  function shapley(x) {
    const value = new Array(1 << m).fill(0);
    for (let mask = 0; mask < 1 << m; mask++) {
      for (const b of D.background) value[mask] += predict(b.map((v, i) => (mask >> i) & 1 ? x[i] : v));
      value[mask] /= D.background.length;
    }
    const fact = [1];
    for (let i = 1; i <= m; i++) fact[i] = fact[i - 1] * i;
    const phi = new Array(m).fill(0);
    for (let mask = 0; mask < 1 << m; mask++) {
      const size = names.reduce((c, _, i) => c + ((mask >> i) & 1), 0);
      for (let j = 0; j < m; j++) {
        if ((mask >> j) & 1) continue;
        phi[j] += (fact[size] * fact[m - size - 1] / fact[m]) * (value[mask | (1 << j)] - value[mask]);
      }
    }
    return { base: value[0], phi };
  }

  const band = (s) => D.bands.find(([floor]) => s >= floor)[1];

  function review(x, score) {
    const why = [];
    if (D.bands.some(([floor]) => floor && Math.abs(score - floor) <= D.margin)) why.push("score is close to a band boundary");
    const odd = names.filter((f, i) => x[i] < D.limits[f][0] || x[i] > D.limits[f][1]);
    if (odd.length) why.push("unusual input: " + odd.map((f) => D.features[f]).join(", "));
    return why;
  }
  return { names, predict, shapley, band, review };
};
if (typeof module !== "undefined") module.exports = Engine;
