const E = Engine(DATA), S = DATA.stats;
const $ = (id) => document.getElementById(id);
const esc = (v) => String(v).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const row = (cells, tag = "td") => "<tr>" + cells.map((c) => `<${tag}>${esc(c)}</${tag}>`).join("") + "</tr>";
const svg = (w, h, body) => `<svg width="100%" viewBox="0 0 ${w} ${h}">${body}</svg>`;

// Horizontal bars, with negative values drawn to the left.
function bars(items) {
  const signed = items.some(([, v]) => v < 0), zero = signed ? 340 : 220, room = signed ? 100 : 180;
  const max = Math.max(...items.map(([, v]) => Math.abs(v)), 1e-9);
  return svg(480, items.length * 28 + 4, items.map(([label, v, note], i) => {
    const w = (Math.abs(v) / max) * room, x = v >= 0 ? zero : zero - w, y = i * 28 + 4;
    return `<text x="0" y="${y + 14}">${esc(label)}</text><rect x="${x}" y="${y}" width="${w}" height="18" rx="3" fill="${v >= 0 && signed ? "#d9534f" : "#2a78d6"}"/>` +
      `<text x="${v >= 0 ? x + w + 4 : x - 4}" y="${y + 13}" text-anchor="${v >= 0 ? "start" : "end"}">${esc(note ?? v.toFixed(1))}</text>`;
  }).join(""));
}

// Tabs
const tabs = [...document.querySelectorAll(".tab")];
$("nav").innerHTML = tabs.map((t, i) => `<button data-i="${i}">${t.dataset.name}</button>`).join("");
function open(i) {
  tabs.forEach((t, k) => t.classList.toggle("on", k === i));
  [...$("nav").children].forEach((b, k) => b.classList.toggle("on", k === i));
}
$("nav").onclick = (e) => e.target.dataset.i && open(+e.target.dataset.i);
open(+location.hash.slice(1) || 0);

// What-if
let current;
$("pick").innerHTML = DATA.districts.map((d, i) => `<option value="${i}">${esc(d.district)} (${d.region})</option>`).join("");
$("sliders").innerHTML = E.names.map((f) => {
  const [lo, hi] = DATA.ranges[f];
  return `<p style="margin:8px 0 0">${esc(DATA.features[f])}: <b id="v_${f}"></b><br><input type="range" style="width:100%" id="s_${f}" min="${lo}" max="${hi}" step="0.01"></p>`;
}).join("");
function load() {
  const d = DATA.districts[$("pick").value];
  E.names.forEach((f) => ($("s_" + f).value = d[f]));
  update();
}
function update() {
  const x = E.names.map((f) => +$("s_" + f).value);
  E.names.forEach((f, i) => ($("v_" + f).textContent = x[i]));
  const score = E.predict(x), { phi } = E.shapley(x), why = E.review(x, score);
  current = { score, band: E.band(score), inputs: Object.fromEntries(E.names.map((f, i) => [f, x[i]])), why };
  $("score").textContent = score.toFixed(1);
  $("band").textContent = current.band;
  $("range").textContent = `90% range: ${Math.max(0, score - S.half_width).toFixed(0)} to ${Math.min(100, score + S.half_width).toFixed(0)}`;
  $("flag").textContent = why.length ? "Needs a second look: " + why.join("; ") : "No automatic flag. A person still decides.";
  $("water").innerHTML = bars(E.names.map((f, i) => [DATA.features[f], phi[i]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])));
}
$("pick").onchange = load;
$("sliders").onchange = update;
load();

// Audit log
const log = [];
$("save").onclick = () => {
  const reason = $("reason").value.trim(), reviewer = $("who").value.trim();
  if (!reason || !reviewer) return alert("Please give a reason and your name.");
  log.push({ time: new Date().toISOString(), score: +current.score.toFixed(1), band: current.band, decision: $("decision").value, reason, reviewer, inputs: current.inputs });
  $("reason").value = "";
  $("log").innerHTML = row(["Time", "Score", "Band", "Decision", "Reason", "Reviewer"], "th") +
    log.map((e) => row([e.time.slice(0, 19).replace("T", " "), e.score, e.band, e.decision, e.reason, e.reviewer])).join("");
};
function save(name, text, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
}
$("export").onclick = () => save("audit-log.json", JSON.stringify(log, null, 2), "application/json");

// Statistics
$("kpis").innerHTML = [
  [S.test_mae, `average error in points (95% CI ${S.test_mae_ci.join(" to ")})`],
  [S.test_r2, "R² on 200 unseen districts"],
  ["±" + S.half_width, `90% range; it held ${(100 * S.coverage).toFixed(0)}% of the time`],
  [(100 * S.band_accuracy).toFixed(0) + "%", "districts placed in the right band"],
].map(([v, t]) => `<div class="kpi"><b>${v}</b><span>${t}</span></div>`).join("");
$("cv").innerHTML = row(["Model", "Error (MAE)", "Spread across folds", "R²"], "th") + S.cv.map((r) => row([r.model, r.mae, "± " + r.mae_sd, r.r2])).join("");
const [forest, linear] = S.cv;
$("verdict").textContent = linear.mae < forest.mae
  ? `The simpler linear model is more accurate here (${linear.mae} against ${forest.mae}). I would advise a department to use it. The forest stays in this demo to show how a harder-to-read model is audited.`
  : `The forest is more accurate (${forest.mae} against ${linear.mae}). Whether the gain justifies a model that is harder to read is the department's call.`;

$("scatter").innerHTML = svg(420, 320, '<line x1="40" y1="290" x2="410" y2="10" stroke="#999" stroke-dasharray="4"/>' +
  S.scatter.map(([a, p]) => `<circle cx="${40 + a * 3.7}" cy="${290 - p * 2.8}" r="3" fill="#2a78d6" opacity=".6"><title>actual ${a}, predicted ${p}</title></circle>`).join("") +
  '<text x="200" y="312">actual score</text><text x="2" y="14">predicted</text>');
const bins = new Array(12).fill(0);
S.residuals.forEach((r) => bins[Math.max(0, Math.min(11, Math.floor((r + 18) / 3)))]++);
const peak = Math.max(...bins);
$("hist").innerHTML = svg(420, 320, bins.map((n, i) =>
  `<rect x="${20 + i * 33}" y="${280 - (n / peak) * 250}" width="31" height="${(n / peak) * 250}" fill="#2a78d6"><title>${n} districts</title></rect><text x="${20 + i * 33}" y="296">${-18 + i * 3}</text>`).join(""));
$("perm").innerHTML = bars([...S.permutation].sort((a, b) => b[1] - a[1]).map(([n, m, s]) => [n, m, `${m} ± ${s}`]));
$("regions").innerHTML = row(["Region", "Districts", "Error", "95% interval"], "th") + S.regions.map((r) => row([r.region, r.n, r.mae, r.ci.join(" to ")])).join("");
$("confusion").innerHTML = row(["", ...S.band_labels], "th") + S.confusion.map((r, i) => row([S.band_labels[i], ...r])).join("");
const labels = [...E.names.map((f) => DATA.features[f]), "Stress score"];
$("corr").innerHTML = row(["", ...labels.map((_, i) => i + 1)], "th") + S.correlation.map((r, i) =>
  `<tr><td>${i + 1}. ${esc(labels[i])}</td>` + r.map((v) => `<td style="background:rgba(${v > 0 ? "217,83,79" : "42,120,214"},${Math.abs(v) * 0.7})">${v.toFixed(2)}</td>`).join("") + "</tr>").join("");

// Batch scoring
let results = [];
const csvCell = (v) => `"${String(v).replace(/"/g, '""').replace(/^([=+\-@])/, "'$1")}"`;
function score(rows) {
  results = rows.map((r) => {
    const x = E.names.map((f) => +r[f]), s = E.predict(x);
    return { district: r.district || "-", region: r.region || "-", score: +s.toFixed(1), band: E.band(s), check: E.review(x, s).join("; ") };
  }).sort((a, b) => b.score - a.score);
  const count = (b) => results.filter((r) => r.band === b).length;
  $("summary").innerHTML = bars(DATA.bands.map(([, b]) => [b, count(b), String(count(b))]));
  $("status").textContent = `${results.length} scored, ${results.filter((r) => r.check).length} need a second look.`;
  $("batch").innerHTML = row(["District", "Region", "Score", "Band", "Check"], "th") + results.map((r) => row(Object.values(r))).join("");
}
$("run").onclick = () => score(DATA.districts);
$("download").onclick = () => results.length && save("scores.csv", [Object.keys(results[0]), ...results.map(Object.values)].map((r) => r.map(csvCell).join(",")).join("\n"), "text/csv");
$("sample").onclick = () => save("sample.csv", [["district", "region", ...E.names], ...DATA.districts.slice(0, 10).map((d) => [d.district, d.region, ...E.names.map((f) => d[f])])].map((r) => r.join(",")).join("\n"), "text/csv");
$("file").onchange = async (e) => {
  const lines = (await e.target.files[0].text()).trim().split(/\r?\n/).map((l) => l.split(",").map((c) => c.trim()));
  const head = lines.shift();
  const missing = E.names.filter((f) => !head.includes(f));
  if (missing.length) return ($("status").textContent = "Missing columns: " + missing.join(", "));
  const rows = lines.map((l) => Object.fromEntries(head.map((h, i) => [h, l[i]])));
  const bad = rows.findIndex((r) => E.names.some((f) => r[f] === "" || !Number.isFinite(+r[f])));
  if (bad >= 0) return ($("status").textContent = `Row ${bad + 2} has a missing or non-numeric value.`);
  score(rows);
};
