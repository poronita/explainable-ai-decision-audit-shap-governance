const test = require("node:test");
const assert = require("node:assert");
const D = require("../docs/data.js");
const E = require("../docs/engine.js")(D);

test("browser model matches Python", () => {
  D.parity.rows.forEach((x, i) => assert.ok(Math.abs(E.predict(x) - D.parity.scores[i]) < 0.01));
});
test("reasons add up to the score", () => {
  const x = D.parity.rows[0];
  const { base, phi } = E.shapley(x);
  assert.ok(Math.abs(base + phi.reduce((a, b) => a + b, 0) - E.predict(x)) < 1e-9);
});
