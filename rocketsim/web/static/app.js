// RocketSim workbench: build a rocket from its YAML description, check the
// design report, fly a mission on the server and replay it in 3-D (three.js).
let THREE = null, OrbitControls = null;
try {
  THREE = await import("three");
  ({ OrbitControls } = await import("three/addons/controls/OrbitControls.js"));
} catch (e) {
  document.getElementById("nothree").classList.remove("hidden");
}

const $ = (id) => document.getElementById(id);
const api = async (path, body) => {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body) } : {});
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
};
const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : Number(v).toFixed(d);

// ------------------------------------------------------------------ tabs
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tabs button").forEach((x) => x.classList.remove("active"));
  b.classList.add("active");
  for (const t of ["build", "fly", "saved"]) $(`panel-${t}`).classList.toggle("hidden", b.dataset.tab !== t);
  if (b.dataset.tab === "saved") loadSaved();
}));

// ----------------------------------------------------------------- three
let renderer, scene, camera, controls, world, vehicle, clockPrev = performance.now();
const M_ENU = THREE ? new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1) : null;
const Q_ENU = THREE ? new THREE.Quaternion().setFromRotationMatrix(M_ENU) : null;
const toThree = (p) => new THREE.Vector3(p[0], p[2], -p[1]);   // (E,N,U) or (x,y,z) -> three (Y up)

function initThree() {
  if (!THREE) return;
  const wrap = $("canvasWrap");
  renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  wrap.appendChild(renderer.domElement);
  camera = new THREE.PerspectiveCamera(45, 1, 0.05, 5e8);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  window.addEventListener("resize", resize);
  resize();
  newScene();
  requestAnimationFrame(loop);
}
function resize() {
  if (!renderer) return;
  const w = $("canvasWrap").clientWidth, h = $("canvasWrap").clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
}
function newScene(bg = 0x0b1014) {
  scene = new THREE.Scene();
  scene.background = new THREE.Color(bg);
  scene.add(new THREE.HemisphereLight(0xdfefff, 0x202830, 1.4));
  const sun = new THREE.DirectionalLight(0xffffff, 2.0);
  sun.position.set(300, 500, 200);
  scene.add(sun);
  world = new THREE.Group();          // everything but the vehicle (floating origin)
  scene.add(world);
  vehicle = null;
}

// --------------------------------------------------------- rocket model
function ogive(u, R, L) { const rho = (R * R + L * L) / (2 * R); const x = L - u; return Math.sqrt(Math.max(rho * rho - x * x, 0)) + R - rho; }
function mat(color, opts = {}) { return new THREE.MeshStandardMaterial({ color, metalness: 0.35, roughness: 0.55, ...opts }); }

function buildRocket(geom, cfg) {
  const g = new THREE.Group();
  const model = new THREE.Group();
  g.add(model);
  const attached = geom.attached[cfg];
  for (const s of geom.outline[cfg]) {
    const pts = [];
    for (let k = 0; k <= 18; k++) {
      const u = k / 18, st = s.s0 + (s.s1 - s.s0) * u;
      let r = ((s.kind === "nose" || s.kind === "side_nose") && s.shape === "ogive") ? ogive(s.s1 - st, s.r0, s.s1 - s.s0)
        : s.r0 + (s.r1 - s.r0) * u;
      pts.push(new THREE.Vector2(Math.max(r, 0.002), st));
    }
    const lathe = new THREE.LatheGeometry(pts, 40);
    lathe.rotateZ(-Math.PI / 2);
    const m = new THREE.Mesh(lathe, mat(s.color || "#e8e8e8", { side: THREE.DoubleSide }));
    m.position.set(0, s.y, s.z);
    m.userData.fairing = s.element === -2;
    model.add(m);
  }
  for (const e of geom.engines) {
    if (!attached[e.element]) continue;
    const len = Math.max(e.pos[0] - e.exit[0], 0.2);
    const cone = new THREE.ConeGeometry(e.exit_r, len, 20, 1, true);
    cone.rotateZ(-Math.PI / 2);
    const m = new THREE.Mesh(cone, mat(0x3a3a3a, { side: THREE.DoubleSide, metalness: 0.7 }));
    m.position.set(e.pos[0] - len / 2, e.pos[1], e.pos[2]);
    model.add(m);
    const plume = new THREE.Mesh(new THREE.ConeGeometry(e.exit_r * 1.1, len * 4, 16, 1, true),
      new THREE.MeshBasicMaterial({ color: 0xffb34d, transparent: true, opacity: 0.0, depthWrite: false }));
    plume.geometry.rotateZ(Math.PI / 2);
    plume.position.set(e.exit[0] - len * 2, e.pos[1], e.pos[2]);
    plume.userData.plume = true;
    model.add(plume);
  }
  for (const f of geom.fins) {
    if (!attached[f.element]) continue;
    const span = Math.sqrt(f.area), chord = Math.sqrt(f.area);
    const box = new THREE.BoxGeometry(chord, span, f.kind === 1 ? 0.35 : 0.08);
    const m = new THREE.Mesh(box, mat(f.kind === 1 ? 0x2b2b2b : f.kind === 2 ? 0x6d6d6d : 0x54a24b));
    const sd = new THREE.Vector3(...f.span_dir);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), sd);
    m.position.set(...f.pos);
    model.add(m);
  }
  const legs = [];
  if (geom.legs && attached[geom.legs.element]) {
    for (let k = 0; k < geom.legs.deployed.length; k++) {
      const m = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.12, 1, 8), mat(0x6d4c41));
      model.add(m);
      legs.push(m);
    }
  }
  const cm = geom.cm_station[cfg];
  model.position.x = -cm;
  g.userData = { model, legs, geom, cfg };
  setLegs(g, 1.0);
  return g;
}
function setLegs(g, frac) {
  const { legs, geom } = g.userData;
  if (!legs.length) return;
  const L = geom.legs;
  legs.forEach((m, k) => {
    const dep = L.deployed[k], sto = L.stowed[k];
    const foot = new THREE.Vector3(...sto.map((v, i) => v + (dep[i] - v) * frac));
    const dir2 = new THREE.Vector3(0, dep[1], dep[2]).normalize();
    const att = new THREE.Vector3(L.attach, dir2.y * L.radius, dir2.z * L.radius);
    const mid = att.clone().add(foot).multiplyScalar(0.5);
    const d = foot.clone().sub(att);
    m.scale.set(1, d.length(), 1);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
    m.position.copy(mid);
  });
}
function setEngines(g, throttle) {
  const thr = Math.max(...(throttle || [0]));
  g.userData.model.children.forEach((c) => { if (c.userData.plume) c.material.opacity = 0.75 * Math.min(thr * 1.4, 1); });
}

// ---------------------------------------------------------------- builder
let currentGeom = null;
async function initBuilder() {
  const names = await api("/api/rockets");
  $("rocketSel").innerHTML = names.map((n) => `<option>${n}</option>`).join("");
  $("rocketSel").value = names.includes("nezha_9r") ? "nezha_9r" : names[0];
  $("loadBtn").onclick = loadRocket;
  $("analyzeBtn").onclick = analyzeRocket;
  await loadRocket();
  const cat = await api("/api/catalog");
  $("catalog").innerHTML = "<table><tr><th>engine</th><th>class of</th><th>F vac kN</th><th>Isp vac</th><th>min thr</th><th>restarts</th></tr>" +
    Object.entries(cat.engines).map(([k, e]) => `<tr><td>${k}</td><td>${e.analog}</td><td>${fmt(e.thrust_vac / 1e3, 0)}</td><td>${fmt(e.isp_vac, 0)}</td><td>${fmt(e.min_throttle, 2)}</td><td>${e.restarts}</td></tr>`).join("") +
    "</table><p class='hint'>propellants: " + Object.keys(cat.propellants).join(", ") + " · RCS: " + Object.keys(cat.rcs).join(", ") + " · aerosurfaces: " + Object.keys(cat.fins).join(", ") + "</p>";
}
async function loadRocket() {
  const r = await api(`/api/rocket/${$("rocketSel").value}`);
  $("yaml").value = r.yaml;
  await analyzeRocket();
}
async function analyzeRocket() {
  $("err").textContent = "";
  const res = await api("/api/analyze", { yaml: $("yaml").value });
  if (!res.ok) { $("err").textContent = res.error; return; }
  currentGeom = res.geometry;
  const rep = res.report;
  let h = `<table class="kv"><tr><td>name</td><td>${rep.name}</td></tr><tr><td>gross mass</td><td>${fmt(rep.gross_mass_kg / 1e3)} t</td></tr>
    <tr><td>length</td><td>${fmt(rep.length_m)} m</td></tr><tr><td>payload</td><td>${fmt(rep.payload_kg / 1e3, 2)} t</td></tr>
    <tr><td>total Δv (vac)</td><td>${fmt(rep.total_dv_vac_ms, 0)} m/s</td></tr><tr><td>lift-off T/W</td><td>${fmt(rep.liftoff_twr, 2)}</td></tr></table>`;
  h += `<table><tr><th>configuration</th><th>m0 t</th><th>burn s</th><th>T/W</th><th>Δv</th><th>SM cal</th></tr>` +
    rep.configs.map((c) => `<tr><td>${c.name}</td><td>${fmt(c.mass_ignition_kg / 1e3)}</td><td>${fmt(c.burn_time_s, 0)}</td><td>${fmt(c.config === 0 && c.twr_sl > 0 ? c.twr_sl : c.twr_vac, 2)}</td><td>${fmt(c.dv_vac_ms, 0)}</td><td>${fmt(c.static_margin_cal, 2)}</td></tr>`).join("") + "</table>";
  h += rep.warnings.map((w) => `<div class="warn">⚠ ${w}</div>`).join("");
  $("report").innerHTML = h;
  showBuilder();
}
function showBuilder() {
  if (!THREE || !currentGeom) return;
  newScene(0x10171c);
  episode = null;
  const g = buildRocket(currentGeom, 0);
  // Standing on the pad: body x = Up, y = East, z = North.
  const qb = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(
    new THREE.Vector3(0, 0, 1), new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0)));
  g.quaternion.copy(Q_ENU).multiply(qb);
  scene.add(g);
  vehicle = g;
  const grid = new THREE.GridHelper(200, 40, 0x335566, 0x223344);
  grid.position.y = -currentGeom.cm_station[0] - 3;
  world.add(grid);
  const L = currentGeom.length;
  const midY = L / 2 - currentGeom.cm_station[0];
  camera.position.set(L * 1.25, midY + L * 0.2, L * 1.25);
  controls.target.set(0, midY, 0);
  $("hud").innerHTML = `${currentGeom.name}<br>${currentGeom.configs.join(" → ")}`;
}

// ----------------------------------------------------------- quick builder
let catalogCache = null;
function qbStageHTML(i, st) {
  const engs = Object.keys(catalogCache.engines).map((k) => `<option ${k === st.engine ? "selected" : ""}>${k}</option>`).join("");
  const props = Object.keys(catalogCache.propellants).map((k) => `<option ${k === st.prop ? "selected" : ""}>${k}</option>`).join("");
  const lays = ["single", "ring", "center_ring"].map((k) => `<option ${k === st.layout ? "selected" : ""}>${k}</option>`).join("");
  return `<div class="qb-stage" data-i="${i}">
    <label>级名 name<input data-k="name" value="${st.name}"></label>
    <label>长 length m<input data-k="length" type="number" value="${st.length}"></label>
    <label>直径 dia m<input data-k="diameter" type="number" value="${st.diameter}"></label>
    <label>结构 kg<input data-k="structure" type="number" value="${st.structure}"></label>
    <label>推进剂<select data-k="prop">${props}</select></label>
    <label>推进剂 kg<input data-k="propMass" type="number" value="${st.propMass}"></label>
    <label>发动机<select data-k="engine">${engs}</select></label>
    <label>数量 / 布局<span style="display:flex;gap:3px"><input data-k="count" type="number" value="${st.count}" style="width:45%"><select data-k="layout" style="width:55%">${lays}</select></span></label>
    <label class="chk"><input data-k="legs" type="checkbox" ${st.legs ? "checked" : ""}>着陆腿 legs</label>
    <label class="chk"><input data-k="grid" type="checkbox" ${st.grid ? "checked" : ""}>栅格舵 grid fins</label>
    <label class="chk"><input data-k="rcs" type="checkbox" ${st.rcs ? "checked" : ""}>RCS</label>
    <label class="chk"><button data-del="${i}">删除 remove</button></label></div>`;
}
let qbStages = [];
function qbRender() {
  $("qbStages").innerHTML = qbStages.map((st, i) => qbStageHTML(i, st)).join("");
  document.querySelectorAll("#qbStages [data-k]").forEach((el) => el.onchange = () => {
    const i = Number(el.closest(".qb-stage").dataset.i), k = el.dataset.k;
    qbStages[i][k] = el.type === "checkbox" ? el.checked : (el.type === "number" ? Number(el.value) : el.value);
  });
  document.querySelectorAll("#qbStages [data-del]").forEach((b) => b.onclick = () => { qbStages.splice(Number(b.dataset.del), 1); qbRender(); });
}
function qbYaml() {
  const r = (x) => Math.round(x * 100) / 100;
  let y = `name: ${$("qbName").value}
description: built with the quick builder
stages:
`;
  const pay = Number($("qbPay").value);
  qbStages.forEach((st, i) => {
    const L = st.length, D = st.diameter, ring = r(D * 0.3);
    y += `  - name: ${st.name}
    length: ${L}
    diameter: ${D}
    structure_mass: ${st.structure}
`;
    y += `    tanks: {type: ${st.prop}, mass: ${st.propMass}, bottom: ${r(Math.min(1.0, L * 0.05))}}
`;
    const lay = st.count === 1 ? "single" : st.layout;
    y += `    engines:
      - {type: ${st.engine}, count: ${st.count}, layout: ${lay}${lay === "single" ? "" : `, ring_radius: ${ring}`}, mount_station: ${r(Math.min(1.5, L * 0.08))}}
`;
    if (st.legs) y += `    legs: {count: 4, attach_station: ${r(L * 0.25)}, foot_station: -1.0, foot_radius: ${r(D * 2.2)}, mass: ${Math.round(st.structure * 0.03)}}
`;
    if (st.grid) y += `    grid_fins: {count: 4, station: ${r(L - 1.0)}, span: ${r(D * 0.35)}, chord: ${r(D * 0.4)}, mass: ${Math.round(st.structure * 0.015)}}
`;
    if (st.rcs) y += `    rcs: {type: cold_gas_n2, thrust: ${Math.round(st.structure * 0.15)}, stations: [${r(L - 1.0)}], propellant_mass: ${Math.round(st.structure * 0.02)}, mass: ${Math.round(st.structure * 0.01)}}
`;
    if (i === qbStages.length - 1 && !(pay > 0)) y += `    nose: {shape: ogive, length: ${r(D * 1.5)}}
`;
  });
  if (pay > 0) {
    const D = qbStages.length ? qbStages[qbStages.length - 1].diameter : 2;
    y += `payload:
`;
    if ($("qbFair").checked) y += `  fairing: {length: ${r(D * 3)}, diameter: ${r(D * 1.1)}, mass: ${Math.round(pay * 0.1 + 200)}, nose_fraction: 0.45, shape: ogive}
`;
    y += `  items:
    - {name: payload, mass: ${pay}, length: ${r(D * 0.9)}, diameter: ${r(D * 0.8)}}
`;
  }
  return y;
}
async function initQuick() {
  catalogCache = catalogCache || await api("/api/catalog");
  qbStages = [
    { name: "first", length: 30, diameter: 3, structure: 9000, prop: "kerolox", propMass: 180000, engine: "nz-k1", count: 5, layout: "center_ring", legs: true, grid: true, rcs: true },
    { name: "second", length: 9, diameter: 3, structure: 2200, prop: "kerolox", propMass: 40000, engine: "nz-k1v", count: 1, layout: "single", legs: false, grid: false, rcs: true },
  ];
  qbRender();
  $("qbAdd").onclick = () => { qbStages.push({ name: `stage${qbStages.length + 1}`, length: 10, diameter: 2.5, structure: 2000, prop: "kerolox", propMass: 30000, engine: "nz-k1v", count: 1, layout: "single", legs: false, grid: false, rcs: true }); qbRender(); };
  $("qbGen").onclick = async () => { $("yaml").value = qbYaml(); await analyzeRocket(); };
}

// ---------------------------------------------------------------- missions
let tasks = {};
async function initFly() {
  tasks = await api("/api/tasks");
  $("taskSel").innerHTML = Object.keys(tasks).map((t) => `<option>${t}</option>`).join("");
  $("taskSel").onchange = () => { $("presetSel").innerHTML = tasks[$("taskSel").value].presets.map((p) => `<option>${p}</option>`).join(""); };
  $("taskSel").value = "recovery";
  $("taskSel").onchange();
  $("flyBtn").onclick = fly;
}
async function fly() {
  const body = { task: $("taskSel").value, preset: $("presetSel").value, policy: $("policy").value, seed: Number($("seed").value) };
  if ($("flyRocket").value === "editor") body.yaml = $("yaml").value;
  $("flyStatus").textContent = "running on the server…";
  $("flyBtn").disabled = true;
  try {
    const { job } = await api("/api/run", body);
    for (;;) {
      await new Promise((r) => setTimeout(r, 1000));
      const j = await api(`/api/job/${job}`);
      $("flyStatus").textContent = `${j.status} · ${fmt(j.elapsed, 0)} s`;
      if (j.status === "done") { showResult(j.result); break; }
      if (j.status === "error") { $("flyStatus").innerHTML = `<span class="bad">${j.error}</span>`; break; }
    }
  } finally { $("flyBtn").disabled = false; }
}
function showResult(res) {
  const ep = res.episode || {};
  const s = res.summary || {};
  let h = "";
  if (res.kind === "route") {
    h = `<table class="kv"><tr><td>route</td><td>${s.sequence.join(" → ")}</td></tr><tr><td>Δv total</td><td>${fmt(s.dv_total_ms, 0)} m/s</td></tr>
      <tr><td>duration</td><td>${fmt(s.duration_days, 0)} d</td></tr><tr><td>Δv left</td><td>${fmt(s.budget_left_ms, 0)} m/s</td></tr></table>` +
      "<table><tr><th>leg</th><th>depart</th><th>tof d</th><th>v∞ out</th><th>Δv</th></tr>" +
      s.legs.map((l) => `<tr><td>${l.from}→${l.to}</td><td>${l.depart.slice(0, 10)}</td><td>${fmt(l.tof_days, 0)}</td><td>${fmt(l.vinf_out_kms, 2)}</td><td>${fmt(l.dv_dep_ms + l.dv_arr_ms, 0)}</td></tr>`).join("") + "</table>";
  } else {
    h = `<div class="${ep.outcome_name === "success" ? "ok" : "bad"}">${ep.outcome_name || ""}</div><table class="kv">` +
      Object.entries(ep).filter(([k]) => !["env", "outcome", "outcome_name"].includes(k))
        .map(([k, v]) => `<tr><td>${k}</td><td>${typeof v === "number" ? fmt(v, 2) : v}</td></tr>`).join("") + "</table>";
  }
  if (res.saved && res.scene && res.scene.scene && res.scene.scene.frame === "enu") {
    h = `<p><a class="primary" target="_blank" href="/viewer?episode=${encodeURIComponent(res.saved)}">▶ 直播视图 webcast view</a></p>` + h;
  }
  $("flyResult").innerHTML = h;
  loadScene(res);
}

// ---------------------------------------------------------------- replay
let episode = null, playT = 0, playing = false;
function loadScene(res) {
  if (!THREE) return;
  // A saved scene file is {rocket, scene, frames}; a server result wraps it as {kind, summary, scene}.
  const sc = res.frames ? res : res.scene;
  if (sc.frame === "helio") return helioScene(sc);
  if (sc.frame === "orbit") return orbitScene(sc);
  episode = { data: sc, frames: sc.frames, scene: sc.scene, models: {} };
  newScene(sc.scene.frame === "hill" ? 0x05070a : 0x0f1a22);
  const fr = episode.frames;
  if (!fr.length) return;
  const pts = fr.map((f) => frameToThree(f));
  const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x4fb3ff }));
  world.add(line);
  if (sc.scene.frame === "enu") enuScenery(sc.scene, fr);
  if (sc.scene.frame === "hill") hillScenery(sc.scene);
  playT = fr[0].t;
  playing = true;
  $("timeSlider").value = 0;
  const L = Math.max(sc.rocket.length, 16);
  camera.position.set(L * 2.2, L * 0.8, L * 2.2);
  controls.target.set(0, 0, 0);
}
function frameToThree(f) {
  if (episode.scene.frame === "enu" || f.enu) return toThree(f.enu);
  return toThree(f.r);
}
function frameQuat(f) {
  const q = f.q_enu || f.q;
  return Q_ENU.clone().multiply(new THREE.Quaternion(q[1], q[2], q[3], q[0]));
}
function enuScenery(sc, frames) {
  const site = sc.site || {};
  if (sc.terrain) {
    const t = sc.terrain, n = t.n, size = 2 * t.half;
    const geo = new THREE.PlaneGeometry(size, size, n - 1, n - 1);
    const pos = geo.attributes.position;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) pos.setZ(i * n + j, t.heights[n - 1 - i][j]);
    geo.computeVertexNormals();
    const m = new THREE.Mesh(geo, mat(sc.body === "mars" ? 0xa0522d : sc.body === "titan" ? 0x8d6e3f : 0x8f8f8f, { roughness: 0.95, metalness: 0 }));
    m.rotation.x = -Math.PI / 2;
    world.add(m);
  }
  const far = new THREE.Mesh(new THREE.CircleGeometry(60000, 64), mat(site.platform ? 0x0d3a5c : 0x3d4a3a, { roughness: 1 }));
  far.rotation.x = -Math.PI / 2;
  far.position.y = sc.terrain ? -2 : 0;
  world.add(far);
  if (site.platform) {
    const deck = new THREE.Mesh(new THREE.BoxGeometry(site.platform.width, 2, site.platform.length), mat(0x555555));
    deck.position.set(0, 1, 0);
    world.add(deck);
  }
  const ring = new THREE.Mesh(new THREE.RingGeometry(site.pad_radius * 0.92 || 20, site.pad_radius || 22, 64),
    new THREE.MeshBasicMaterial({ color: 0xffd54f, side: THREE.DoubleSide }));
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = site.platform ? 2.05 : 0.05;
  world.add(ring);
  world.add(new THREE.GridHelper(20000, 100, 0x2e4757, 0x1f2f3a));
}
let rockMesh = null;
function hillScenery(sc) {
  const R = sc.rocks;
  const n = R.r.length;
  // Angular blocks of neutral grey, as the boulders of Bennu (OSIRIS-REx SamCam,
  // r/g 0.96) and Eros (NEAR, PIA03147) look close up: an icosphere with its
  // corners pushed in and out.
  const geo = new THREE.IcosahedronGeometry(1, 1), gp = geo.attributes.position, jit = new Map();
  for (let i = 0; i < gp.count; i++) {
    const key = [gp.getX(i), gp.getY(i), gp.getZ(i)].map((v) => v.toFixed(4)).join();
    if (!jit.has(key)) jit.set(key, 0.75 + 0.5 * Math.abs(Math.sin(12.9898 * jit.size + 78.233) * 43758.5453 % 1));
    const k = jit.get(key);
    gp.setXYZ(i, gp.getX(i) * k, gp.getY(i) * k, gp.getZ(i) * k);
  }
  geo.computeVertexNormals();
  rockMesh = new THREE.InstancedMesh(geo, mat(0x6e6b67, { roughness: 1, metalness: 0, flatShading: true }), n);
  rockMesh.userData = R;
  world.add(rockMesh);
  const box = new THREE.Box3(new THREE.Vector3(R.entry, -R.corridor, -R.corridor), new THREE.Vector3(R.x_exit, R.corridor, R.corridor));
  const helper = new THREE.Box3Helper(new THREE.Box3(toThree([box.min.x, box.min.y, box.min.z]).min(toThree([box.max.x, box.max.y, box.max.z])),
    toThree([box.min.x, box.min.y, box.min.z]).max(toThree([box.max.x, box.max.y, box.max.z]))), 0x335566);
  world.add(helper);
}
function updateRocks(t) {
  if (!rockMesh) return;
  const R = rockMesh.userData, m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3();
  for (let i = 0; i < R.r.length; i++) {
    const p = [R.p0[i][0] + R.v[i][0] * t, R.p0[i][1] + R.v[i][1] * t, R.p0[i][2] + R.v[i][2] * t];
    s.set(R.r[i], R.r[i] * 0.8, R.r[i] * 0.9);
    q.setFromAxisAngle(new THREE.Vector3(1, 0.5, 0.2).normalize(), t * 0.05 + i);
    m.compose(toThree(p), q, s);
    rockMesh.setMatrixAt(i, m);
  }
  rockMesh.instanceMatrix.needsUpdate = true;
}
function helioScene(sc) {
  newScene(0x020306);
  episode = null;
  const S = 30;  // scene units per AU (or Gm)
  world.add(new THREE.Mesh(new THREE.SphereGeometry(0.5, 32, 16), new THREE.MeshBasicMaterial({ color: sc.central_color })));
  for (const [name, o] of Object.entries(sc.orbits)) {
    const pts = o.pts.map((p) => toThree(p).multiplyScalar(S));
    world.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: o.color, transparent: true, opacity: 0.6 })));
  }
  for (const a of sc.arcs) {
    world.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(a.map((p) => toThree(p).multiplyScalar(S))), new THREE.LineBasicMaterial({ color: 0xffffff })));
  }
  for (const l of sc.legs) for (const p of [l.p_dep, l.p_arr]) {
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.35, 16, 8), new THREE.MeshBasicMaterial({ color: 0xffb34d }));
    m.position.copy(toThree(p).multiplyScalar(S));
    world.add(m);
  }
  const allArc = sc.arcs.flat().map((p) => toThree(p).multiplyScalar(S));
  const craft = new THREE.Mesh(new THREE.SphereGeometry(0.4, 12, 8), new THREE.MeshBasicMaterial({ color: 0x4fb3ff }));
  world.add(craft);
  helio = { pts: allArc, craft, k: 0 };
  const r = Math.max(...allArc.map((p) => p.length()), 10);
  camera.position.set(0, r * 1.4, r * 0.8);
  controls.target.set(0, 0, 0);
  $("hud").innerHTML = "route: " + sc.legs.map((l) => l.from).concat(sc.legs.length ? [sc.legs[sc.legs.length - 1].to] : []).join(" → ");
}
let helio = null;
function orbitScene(sc) {
  newScene(0x020306);
  episode = null;
  helio = null;
  const s = 1 / 100;  // km -> scene
  const earth = new THREE.Mesh(new THREE.SphereGeometry(sc.body_radius_km * s, 48, 24), mat(0x2a6cc8, { roughness: 0.8 }));
  world.add(earth);
  const colors = [0xff8a3d, 0x4fb3ff, 0x6bd88f, 0xffd54f, 0xc792ea, 0xff6b6b, 0x80cbc4, 0xf48fb1];
  sc.satellites.forEach((st, k) => {
    world.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(st.orbit.map((p) => toThree(p).multiplyScalar(s))), new THREE.LineBasicMaterial({ color: colors[k % 8] })));
    const m = new THREE.Mesh(new THREE.SphereGeometry(1.2, 12, 8), new THREE.MeshBasicMaterial({ color: colors[k % 8] }));
    m.position.copy(toThree(st.pos).multiplyScalar(s));
    world.add(m);
  });
  camera.position.set(0, 160, 140);
  controls.target.set(0, 0, 0);
  $("hud").innerHTML = `${sc.satellites.length} satellites in their slots`;
}

// ------------------------------------------------------------------ loop
function interpFrame(t) {
  const fr = episode.frames;
  let lo = 0, hi = fr.length - 1;
  if (t <= fr[0].t) return [fr[0], fr[0], 0];
  if (t >= fr[hi].t) return [fr[hi], fr[hi], 0];
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (fr[mid].t <= t) lo = mid; else hi = mid; }
  return [fr[lo], fr[hi], (t - fr[lo].t) / Math.max(fr[hi].t - fr[lo].t, 1e-9)];
}
function loop(now) {
  const dt = Math.min((now - clockPrev) / 1000, 0.1);
  clockPrev = now;
  if (episode && episode.frames.length) {
    const fr = episode.frames;
    const t0 = fr[0].t, t1 = fr[fr.length - 1].t;
    if (playing) {
      playT += dt * Number($("speedSel").value);
      if (playT > t1) { playT = t1; playing = false; }
      $("timeSlider").value = Math.round(1000 * (playT - t0) / Math.max(t1 - t0, 1e-9));
    }
    const [a, b, w] = interpFrame(playT);
    const cfg = a.cfg;
    if (!vehicle || vehicle.userData.cfg !== cfg) {
      if (vehicle) scene.remove(vehicle);
      vehicle = buildRocket(episode.data.rocket, cfg);
      scene.add(vehicle);
    }
    const pa = frameToThree(a), pb = frameToThree(b);
    const p = pa.clone().lerp(pb, w);
    world.position.copy(p).multiplyScalar(-1);
    vehicle.position.set(0, 0, 0);
    vehicle.quaternion.copy(frameQuat(a).slerp(frameQuat(b), w));
    setLegs(vehicle, a.legs);
    setEngines(vehicle, a.throttle);
    vehicle.userData.model.children.forEach((c) => { if (c.userData.fairing) c.visible = a.fairing > 0; });
    updateRocks(playT);
    $("timeLbl").textContent = `t = ${fmt(playT - t0, 1)} s`;
    if (!playing) $("timeSlider").value = Math.round(1000 * (playT - t0) / Math.max(t1 - t0, 1e-9));
    const enu = a.enu ? `ENU (${fmt(a.enu[0], 0)}, ${fmt(a.enu[1], 0)}, ${fmt(a.enu[2], 0)}) m<br>` : "";
    const where = episode.scene.frame === "hill"
      ? `traverse x ${fmt(a.r[0] / 1e3, 2)} km · lateral (${fmt(a.r[1], 0)}, ${fmt(a.r[2], 0)}) m<br>speed ${fmt(a.speed, 0)} m/s<br>`
      : `${enu}alt ${fmt(a.alt / 1e3, 2)} km · speed ${fmt(a.speed, 0)} m/s<br>`;
    $("hud").innerHTML = `${episode.scene.task} / ${episode.scene.preset || ""}<br>${where}` +
      `Mach ${fmt(a.mach, 2)} · q ${fmt(a.qdyn / 1e3, 1)} kPa<br>thrust ${fmt(a.thrust / 1e3, 0)} kN · mass ${fmt(a.mass / 1e3, 1)} t<br>` +
      `throttle ${fmt(Math.max(...a.throttle), 2)} · legs ${fmt(a.legs, 2)} · config ${a.cfg}`;
    if ($("camSel").value === "chase") controls.target.set(0, 0, 0);
  } else if (helio && helio.pts.length) {
    helio.k = (helio.k + dt * 60) % helio.pts.length;
    helio.craft.position.copy(helio.pts[Math.floor(helio.k)]);
  }
  if (controls) controls.update();
  if (renderer) renderer.render(scene, camera);
  requestAnimationFrame(loop);
}
$("playBtn").onclick = () => { playing = !playing; if (episode && playT >= episode.frames[episode.frames.length - 1].t) playT = episode.frames[0].t; };
$("timeSlider").oninput = () => {
  if (!episode) return;
  const fr = episode.frames;
  playT = fr[0].t + (fr[fr.length - 1].t - fr[0].t) * $("timeSlider").value / 1000;
};

async function loadSaved() {
  const list = await api("/api/episodes");
  $("savedList").innerHTML = list.length ? list.map((p) => `<div class="saved-item" data-p="${p}">${p}
    <a href="/viewer?episode=${encodeURIComponent(p)}" target="_blank" title="webcast view (launch, recovery, landing)">▶ webcast</a></div>`).join("")
    : "<p class='hint'>no saved scenes (./rocketsim.sh run … --record runs/file.json)</p>";
  document.querySelectorAll(".saved-item").forEach((d) => d.onclick = async (ev) => {
    if (ev.target.tagName === "A") return;
    loadScene(await api(`/api/episode?path=${encodeURIComponent(d.dataset.p)}`));
  });
}

initThree();
await initBuilder();
await initQuick();
await initFly();
// Deep links: ?episode=<saved scene path>  or  ?task=<name>&preset=<preset>[&seed=N]
const qs = new URLSearchParams(location.search);
if (qs.get("episode")) {
  loadScene(await api(`/api/episode?path=${encodeURIComponent(qs.get("episode"))}`));
  if (qs.get("t")) { playing = false; playT = episode.frames[0].t + Number(qs.get("t")); }
} else if (qs.get("task")) {
  $("taskSel").value = qs.get("task");
  $("taskSel").onchange();
  if (qs.get("preset")) $("presetSel").value = qs.get("preset");
  if (qs.get("seed")) $("seed").value = qs.get("seed");
  document.querySelector('.tabs button[data-tab="fly"]').click();
  fly();
}
