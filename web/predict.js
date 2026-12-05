// Runs the trained logistic-regression models in the browser and explains each prediction.
(function (root) {
  // inputs: object of raw feature values (NaN / null / undefined = not recorded)
  function vector(m, inputs) {
    const raw = {};
    m.features.forEach((f) => { const v = inputs[f]; raw[f] = v === null || v === undefined || Number.isNaN(v) ? null : +v; });
    const z = [];
    m.names.forEach((n, i) => {
      let v;
      if (n.endsWith('_missing')) v = raw[n.slice(0, -8)] === null ? 1 : 0;
      else v = raw[n] === null ? m.fill[n] : raw[n];
      z.push((v - m.mu[i]) / m.sd[i]);
    });
    return z;
  }
  function predict(m, inputs) {
    const z = vector(m, inputs);
    let s = m.intercept;
    const parts = z.map((v, i) => { const c = v * m.coef[i]; s += c; return { name: m.names[i], contrib: c }; });
    return { p: 1 / (1 + Math.exp(-s)), logit: s, parts };
  }
  // Pediatric Appendicitis Score (Samuel 2002), from the same inputs. Returns null if incomplete.
  function pas(i) {
    const need = ['cough_hop_pain', 'anorexia', 'temperature', 'nausea', 'rlq_pain', 'wbc', 'neutrophil_pct', 'migratory_pain'];
    if (need.some((k) => i[k] === null || i[k] === undefined || Number.isNaN(i[k]))) return null;
    const anc = i.wbc * i.neutrophil_pct / 100;
    return 2 * i.cough_hop_pain + i.anorexia + (i.temperature >= 38 ? 1 : 0) + i.nausea + 2 * i.rlq_pain + (i.wbc > 10 ? 1 : 0) + (anc > 7.5 ? 1 : 0) + i.migratory_pain;
  }
  const api = { predict, pas, vector };
  if (typeof module !== 'undefined') module.exports = api; else root.AppxModel = api;
})(this);
