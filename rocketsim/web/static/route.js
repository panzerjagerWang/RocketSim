// RocketSim route viewer: planned routes flown in 3-D from their scene files (rocketsim.viz.route_episode), opened
// by viewer.html for /viewer?episode=<scene file>&scene=<scene>. Scenes:
//
//   scene=depart            departure burn from the parking orbit (planet frame, km)
//   scene=solar             the whole route over the planets (heliocentric, AU)
//   scene=flyby&k=0..n      one gravity assist on its hyperbola (planet frame, km, to scale)
//   scene=saturn|arrive     approach and capture burn at the destination (planet frame, km)
//   scene=grid              several routes side by side (episode = a panel list, see S.grid)
//   scene=miss              one arc in the N-body check near its arrival body (rocketsim.viz.route_episode.nbody_arc_episode)
//
// Drawn only when window.__frame(t) is called with ?render=1 (t: days for solar, seconds from periapsis for the planet
// frames, video seconds for grid and miss); window.__cam holds the scripted camera (see placeCamera). ?forces=1 draws
// the forces on the probe as labelled arrows: gravity of the Sun and of the planet in whose frame the probe flies
// (mass from the staged burns of the scene file times mu over r squared), the thrust of the firing stage during a
// burn, and in the N-body scene the summed pull of the other planets. Arrow length grows with the logarithm of the
// force; the label gives its size. Planet maps come from /assets/tex/ (?texbase=), served from ROCKETSIM_ASSETS.
// Planet sizes are enlarged in the solar and grid scenes only; the planet frames are to scale.
import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";

const $ = (id) => document.getElementById(id);
(() => {
  document.title = "RocketSim route";
  const st = document.createElement("style");
  st.textContent = `
    :root { --fg: #f4f7fa; --dim: rgba(244,247,250,0.62); --line: rgba(244,247,250,0.35); --esls: #58C4DD; --vel: #FF7A59; }
    html, body { margin: 0; height: 100%; background: #000; overflow: hidden; color: var(--fg);
                 font-family: "Barlow Semi Condensed", "Segoe UI", system-ui, sans-serif; }
    #view { position: fixed; inset: 0; }
    #view canvas { display: block; }
    .hud { position: fixed; pointer-events: none; text-shadow: 0 0 8px rgba(0,0,0,0.8); }
    #title { top: 30px; left: 40px; font-weight: 500; letter-spacing: 0.14em; font-size: 22px; }
    #title small { display: block; color: var(--dim); font-weight: 300; letter-spacing: 0.1em; font-size: 17px; margin-top: 4px; }
    #note { top: 34px; right: 40px; text-align: right; color: var(--dim); font-size: 16px; letter-spacing: 0.1em; font-weight: 300; }
    #bottom { left: 0; right: 0; bottom: 0; height: 210px; background: linear-gradient(to top, rgba(0,0,0,0.75), rgba(0,0,0,0)); }
    #clock { left: 50%; transform: translateX(-50%); bottom: 58px; text-align: center; }
    #clock .t { font-size: 48px; font-weight: 500; letter-spacing: 0.1em; }
    #clock .m { font-size: 17px; color: var(--dim); letter-spacing: 0.28em; margin-top: 2px; }
    .gauges { position: fixed; bottom: 52px; display: flex; gap: 46px; }
    #gl { left: 56px; } #gr { right: 56px; flex-direction: row-reverse; text-align: right; }
    .g .v { font-size: 38px; font-weight: 500; letter-spacing: 0.03em; }
    .g .v i { font-style: normal; font-size: 18px; color: var(--dim); margin-left: 6px; letter-spacing: 0.1em; }
    .g .k { font-size: 15px; letter-spacing: 0.26em; color: var(--dim); margin-top: 2px; }
    #seq { left: 50%; transform: translateX(-50%); bottom: 150px; display: flex; gap: 10px; align-items: center; }
    #seq span { font-size: 17px; letter-spacing: 0.14em; color: var(--dim); padding: 3px 9px; border: 1px solid rgba(244,247,250,0.25); border-radius: 3px; }
    #seq span.past { color: var(--esls); border-color: var(--esls); }
    #seq span.now { color: #0b0f14; background: var(--esls); border-color: var(--esls); }
    #seq b { width: 16px; height: 1px; background: var(--line); }
    #banner { left: 50%; top: 13%; transform: translateX(-50%); text-align: center; opacity: 0; white-space: nowrap; }
    #banner .a { font-size: 30px; letter-spacing: 0.32em; font-weight: 500; }
    #banner .b { font-size: 20px; letter-spacing: 0.16em; color: var(--dim); margin-top: 8px; font-weight: 400; }
    .tag { position: fixed; transform: translate(14px, -50%); font-size: 18px; letter-spacing: 0.2em; color: var(--dim); white-space: nowrap; }
    body.min #seq, body.min #tsub { display: none; }
    body.gridmode .hud { display: none; }
    #cells { position: fixed; inset: 0; pointer-events: none; }
    .cell { position: absolute; box-sizing: border-box; border: 1px solid rgba(244,247,250,0.09); border-radius: 6px; }
    .cell .nm { position: absolute; left: 12px; top: 8px; font-size: 21px; letter-spacing: 0.12em; font-weight: 500; text-transform: uppercase; text-shadow: 0 0 6px #000; }
    .cell .bd { position: absolute; right: 12px; top: 6px; font-size: 24px; font-weight: 500; letter-spacing: 0.04em; color: #f4f7fa; text-shadow: 0 0 6px #000; }
    .cell .ct { position: absolute; left: 0; right: 0; bottom: 10px; text-align: center; font-size: 40px; font-weight: 500; letter-spacing: 0.03em; opacity: 0; text-shadow: 0 0 8px #000; }
    .cell .ct i { font-style: normal; font-size: 19px; color: var(--dim); letter-spacing: 0.1em; }
    .cell .bars { position: absolute; right: 14px; bottom: 12px; display: flex; gap: 5px; align-items: flex-end; height: 60px; opacity: 0; }
    .cell .bars i { display: block; width: 11px; border-radius: 2px 2px 0 0; }
    #gtitle { position: absolute; left: 0; right: 0; top: 18px; text-align: center; font-size: 26px; letter-spacing: 0.3em; font-weight: 500; opacity: 0; }
    #gcount { position: absolute; left: 0; right: 0; top: 14px; text-align: center; font-size: 34px; letter-spacing: 0.12em; font-weight: 500; opacity: 0; }
    .cell.big .nm { font-size: 30px; left: 18px; top: 12px; }
    .cell.big .bd { font-size: 34px; right: 18px; top: 12px; }
    .cell.big .ct { font-size: 60px; bottom: 26px; }
    .cell.big .ct i { font-size: 24px; }
    #gcount.br { top: auto; left: auto; right: 70px; bottom: 60px; text-align: right; font-size: 54px; }
    #gcount small { display: block; font-size: 22px; color: var(--dim); letter-spacing: 0.14em; margin-top: 8px; }
    #gnote { position: absolute; right: 26px; bottom: 16px; font-size: 16px; letter-spacing: 0.12em; color: var(--dim); opacity: 0; }
    .tag.vel { color: var(--vel); font-size: 24px; letter-spacing: 0.1em; }
    .tag.velc { color: var(--vel); font-size: 21px; }
    .tag.eslsc { color: var(--esls); }
    .tag.big { font-size: 27px; color: var(--fg); letter-spacing: 0.14em; }
    .tag.big.eslsc { color: var(--esls); }
    #msg { position: fixed; inset: 0; display: flex; align-items: center; justify-content: center; font-size: 15px;
           letter-spacing: 0.15em; color: var(--dim); }
  
    #farrows { position: fixed; left: 0; top: 0; width: 100vw; height: 100vh; overflow: visible; pointer-events: none; z-index: 30; }
    #farrows text { font-family: "Barlow Semi Condensed", system-ui, sans-serif; font-size: 22px; letter-spacing: 0.1em; font-weight: 500;
                    paint-order: stroke; stroke: rgba(0,0,0,0.85); stroke-width: 4px; }`;
  document.head.appendChild(st);
  document.body.innerHTML = `<div id="view"></div>
<div id="msg">LOADING…</div>
<div class="hud" id="title"></div>
<div class="hud" id="note"></div>
<div class="hud" id="bottom"></div>
<div class="hud" id="seq"></div>
<div class="hud gauges" id="gl"></div>
<div class="hud gauges" id="gr"></div>
<div class="hud" id="clock"><div class="t" id="tclock"></div><div class="m" id="tsub"></div></div>
<div class="hud" id="banner"><div class="a" id="ba"></div><div class="b" id="bb"></div></div>
<div id="tags"></div>
<div id="cells"></div>
<svg id="farrows" xmlns="http://www.w3.org/2000/svg"></svg>`;
})();
const qs = new URLSearchParams(location.search);
const SCENE = { arrive: "saturn" }[qs.get("scene")] || qs.get("scene") || "solar";
// hud=min keeps a title, the source tag and one reading (the results chapters allow about 12 words a shot);
// data= flies another route file of static/data in the solar scene.
const MIN = qs.get("hud") === "min";
const episode = (p) => `/api/episode?path=${encodeURIComponent(p)}`;
const DATA = episode(qs.get("episode") || "");
const TEXB = qs.get("texbase") || "/assets/tex/";
const LW = Number(qs.get("lw") || 1);           // line widths x LW (stills for figures)
const AU_KM = 149597870.7, DAY = 86400, G0 = 9.80665;
const ESLS = new THREE.Color("#58C4DD"), VEL = new THREE.Color("#FF7A59");
const clamp = (x, a, b) => Math.min(Math.max(x, a), b);
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const fmt = (x, d = 0) => x.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
// Ecliptic (x, y, z north) -> three.js (y up).
const ecl = (v) => new THREE.Vector3(v[0], v[2], -v[1]);
const EPS = THREE.MathUtils.degToRad(23.4393);
// IAU north poles (RA, Dec in degrees) -> ecliptic -> three.
const POLES = { mercury: [281.01, 61.42], venus: [272.76, 67.16], earth: [0, 90], mars: [317.68, 52.89],
                jupiter: [268.06, 64.5], saturn: [40.59, 83.54], uranus: [257.31, -15.18], neptune: [299.36, 43.46] };
function pole(name) {
  const [a, d] = (POLES[name] || [0, 90]).map(THREE.MathUtils.degToRad);
  const x = Math.cos(d) * Math.cos(a), y = Math.cos(d) * Math.sin(a), z = Math.sin(d);
  return ecl([x, y * Math.cos(EPS) + z * Math.sin(EPS), -y * Math.sin(EPS) + z * Math.cos(EPS)]).normalize();
}
const SPIN_H = { mercury: 1407.6, venus: -5832.5, earth: 23.934, mars: 24.623, jupiter: 9.925, saturn: 10.656, uranus: -17.24, neptune: 16.11 };
const TEXTURE = { venus: "venus.jpg", jupiter: "jupiter.jpg", saturn: "saturn.jpg" };
const TINT = { mercury: 0x9a948c, mars: 0xb5643a, uranus: 0x9fd6dc, neptune: 0x4f73d8 };

// ------------------------------------------------------------------ setup
const W = window.innerWidth, H = window.innerHeight;
const renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(1);
renderer.setSize(W, H);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = Number(qs.get("expo") || 1.0);
$("view").appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, W / H, 1e-6, 1e13);
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(W, H), 0.75, 0.45, SCENE === "solar" ? 0.82 : 0.92);
composer.addPass(bloom);
composer.addPass(new OutputPass());
const loader = new THREE.TextureLoader();
const tex = async (name, srgb = true) => {
  const t = await loader.loadAsync(`${TEXB}${name}`);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
};
function glowTexture(stops) {
  const c = document.createElement("canvas"); c.width = c.height = 256;
  const x = c.getContext("2d"), g = x.createRadialGradient(128, 128, 0, 128, 128, 128);
  for (const [o, col] of stops) g.addColorStop(o, col);
  x.fillStyle = g; x.fillRect(0, 0, 256, 256);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}
const GLOW = glowTexture([[0, "rgba(255,255,255,1)"], [0.12, "rgba(255,255,255,0.75)"], [0.35, "rgba(255,255,255,0.18)"], [1, "rgba(255,255,255,0)"]]);
const SUNGLOW = glowTexture([[0, "rgba(255,250,235,1)"], [0.08, "rgba(255,236,190,0.9)"], [0.3, "rgba(255,190,110,0.25)"], [1, "rgba(255,150,60,0)"]]);

// Stars: the Milky Way map on a sphere that rides with the camera (equatorial map, tilted onto the ecliptic).
let sky = null;
async function buildSky(k = 0.32) {
  const m = new THREE.MeshBasicMaterial({ map: await tex("stars.jpg"), side: THREE.BackSide, depthWrite: false,
    color: new THREE.Color(k, k, k), fog: false });
  sky = new THREE.Mesh(new THREE.SphereGeometry(1, 96, 48), m);
  sky.rotation.x = -EPS;
  sky.renderOrder = -10;
  scene.add(sky);
}

// ------------------------------------------------------------------ bodies
// A planet as a group whose +y is its north pole; .spin turns the globe.
async function buildPlanet(name, R, sunDirFn) {
  const g = new THREE.Group(), spin = new THREE.Group();
  g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), pole(name));
  g.add(spin);
  let globe;
  if (name === "earth") {
    const [day, night, spec, cl] = await Promise.all([tex("earth_day.jpg"), tex("earth_night.jpg"), tex("earth_spec.jpg", false), tex("earth_clouds.jpg", false)]);
    const uni = { uDay: { value: day }, uNight: { value: night }, uSpec: { value: spec }, uSun: { value: new THREE.Vector3() } };
    globe = new THREE.Mesh(new THREE.SphereGeometry(R, 192, 96), new THREE.ShaderMaterial({
      uniforms: uni,
      vertexShader: `#include <common>
#include <logdepthbuf_pars_vertex>
varying vec2 vUv; varying vec3 vN; varying vec3 vP;
void main() { vUv = uv; vN = normalize(mat3(modelMatrix) * normal); vec4 w = modelMatrix * vec4(position, 1.0); vP = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
#include <logdepthbuf_vertex>
}`,
      fragmentShader: `#include <common>
#include <logdepthbuf_pars_fragment>
uniform sampler2D uDay, uNight, uSpec; uniform vec3 uSun; varying vec2 vUv; varying vec3 vN; varying vec3 vP;
void main() {
#include <logdepthbuf_fragment>
  vec3 N = normalize(vN), V = normalize(cameraPosition - vP);
  float mu = dot(N, uSun), lit = smoothstep(-0.08, 0.2, mu);
  vec3 col = texture2D(uDay, vUv).rgb * (max(mu, 0.0) * 1.25 + 0.012);
  col += texture2D(uNight, vUv).rgb * vec3(1.0, 0.78, 0.5) * (1.0 - lit) * 1.1;
  vec3 Hh = normalize(uSun + V);
  col += vec3(1.0, 0.93, 0.8) * texture2D(uSpec, vUv).r * pow(max(dot(N, Hh), 0.0), 140.0) * 0.32 * step(0.0, mu);
  float fr = pow(1.0 - max(dot(N, V), 0.0), 2.5);
  col = mix(col, vec3(0.32, 0.55, 1.0) * (0.15 + 1.1 * max(mu + 0.15, 0.0)), fr * 0.55);
  gl_FragColor = vec4(col, 1.0);
}`,
    }));
    globe.userData.uni = uni;
    const clouds = new THREE.Mesh(new THREE.SphereGeometry(R * 1.0025, 192, 96), new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, uniforms: { uMap: { value: cl }, uSun: uni.uSun },
      vertexShader: globe.material.vertexShader,
      fragmentShader: `#include <common>
#include <logdepthbuf_pars_fragment>
uniform sampler2D uMap; uniform vec3 uSun; varying vec2 vUv; varying vec3 vN; varying vec3 vP;
void main() {
#include <logdepthbuf_fragment>
  float c = texture2D(uMap, vUv).r; float mu = dot(normalize(vN), uSun);
  gl_FragColor = vec4(vec3(1.0) * (max(mu, 0.0) * 1.2 + 0.01), smoothstep(0.08, 0.8, c) * 0.95 * smoothstep(-0.25, 0.05, mu) + 0.0);
}`,
    }));
    spin.add(clouds);
    g.userData.clouds = clouds;
  } else {
    const m = TEXTURE[name] ? new THREE.MeshStandardMaterial({ map: await tex(TEXTURE[name]), roughness: 1, metalness: 0 })
      : new THREE.MeshStandardMaterial({ color: TINT[name] || 0x888888, roughness: 1, metalness: 0 });
    globe = new THREE.Mesh(new THREE.SphereGeometry(R, 160, 80), m);
  }
  spin.add(globe);
  // Limb glow of an atmosphere, brighter on the sunlit side.
  const tint = { earth: [0.35, 0.6, 1.0], venus: [1.0, 0.85, 0.55], jupiter: [0.9, 0.8, 0.65], saturn: [0.95, 0.85, 0.6],
                 uranus: [0.6, 0.9, 1.0], neptune: [0.4, 0.6, 1.0] }[name];
  if (tint) {
    const atm = new THREE.Mesh(new THREE.SphereGeometry(R * (name === "earth" ? 1.022 : 1.035), 96, 48), new THREE.ShaderMaterial({
      side: THREE.BackSide, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      uniforms: { uTint: { value: new THREE.Vector3(...tint) }, uSun: { value: new THREE.Vector3() }, uK: { value: name === "earth" ? 1.4 : 0.8 } },
      vertexShader: `#include <common>
#include <logdepthbuf_pars_vertex>
varying vec3 vN; varying vec3 vP;
void main() { vN = normalize(mat3(modelMatrix) * normal); vec4 w = modelMatrix * vec4(position, 1.0); vP = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
#include <logdepthbuf_vertex>
}`,
      fragmentShader: `#include <common>
#include <logdepthbuf_pars_fragment>
uniform vec3 uTint, uSun; uniform float uK; varying vec3 vN; varying vec3 vP;
void main() {
#include <logdepthbuf_fragment>
  vec3 V = normalize(cameraPosition - vP); float f = pow(clamp(1.0 + dot(normalize(vN), V) * 1.0, 0.0, 1.0), 5.0);
  float day = smoothstep(-0.35, 0.3, dot(normalize(vN), uSun));
  gl_FragColor = vec4(uTint * f * day * uK, f * day);
}`,
    }));
    g.add(atm);
    g.userData.atm = atm;
  }
  if (name === "saturn") g.add(await buildRings(R));
  g.userData.spin = spin;
  g.userData.globe = globe;
  g.userData.R = R;
  g.userData.name = name;
  return g;
}
// Saturn's rings from the ring map (u along the radius: 70,300 to 140,270 km,
// fitted to the C-ring edge and the Cassini division), lit by the Sun, in the
// planet's shadow.
async function buildRings(R) {
  const r0 = 70300 / 60268 * R, r1 = 140270 / 60268 * R;
  const geo = new THREE.RingGeometry(r0, r1, 256, 4);
  const p = geo.attributes.position, uv = geo.attributes.uv;
  for (let i = 0; i < p.count; i++) uv.setXY(i, (Math.hypot(p.getX(i), p.getY(i)) - r0) / (r1 - r0), 0.5);
  geo.rotateX(-Math.PI / 2);                                   // into the equator (xz of the pole frame)
  const m = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide,
    uniforms: { uMap: { value: await tex("saturn_ring.png") }, uSun: { value: new THREE.Vector3() }, uC: { value: new THREE.Vector3() }, uR: { value: R } },
    vertexShader: `#include <common>
#include <logdepthbuf_pars_vertex>
varying vec2 vUv; varying vec3 vP; varying vec3 vN;
void main() { vUv = uv; vec4 w = modelMatrix * vec4(position, 1.0); vP = w.xyz; vN = normalize(mat3(modelMatrix) * vec3(0.0, 1.0, 0.0));
  gl_Position = projectionMatrix * viewMatrix * w;
#include <logdepthbuf_vertex>
}`,
    fragmentShader: `#include <common>
#include <logdepthbuf_pars_fragment>
uniform sampler2D uMap; uniform vec3 uSun, uC; uniform float uR; varying vec2 vUv; varying vec3 vP; varying vec3 vN;
void main() {
#include <logdepthbuf_fragment>
  vec4 c = texture2D(uMap, vUv);
  vec3 v = uC - vP; float tp = dot(v, uSun); float sh = (tp > 0.0 && length(v - tp * uSun) < uR) ? 0.06 : 1.0;
  float lit = 0.35 + 0.65 * abs(dot(vN, uSun));
  gl_FragColor = vec4(c.rgb * lit * sh * 1.25, c.a * 0.92);
}`,
  });
  const ring = new THREE.Mesh(geo, m);
  ring.userData.ring = true;
  return ring;
}
function setSun(planet, dir) {
  // (dir: unit vector from the planet to the Sun, world frame)
  const u = planet.userData;
  if (u.globe.userData.uni) u.globe.userData.uni.uSun.value.copy(dir);
  if (u.atm) u.atm.material.uniforms.uSun.value.copy(dir);
  planet.traverse((o) => { if (o.userData.ring) { o.material.uniforms.uSun.value.copy(dir); o.material.uniforms.uC.value.copy(planet.position); } });
}
function spinPlanet(planet, seconds, phase = 0) {
  const h = SPIN_H[planet.userData.name] || 24;
  planet.userData.spin.rotation.y = phase + (2 * Math.PI * seconds) / (Math.abs(h) * 3600) * Math.sign(h);
  if (planet.userData.clouds) planet.userData.clouds.rotation.y = seconds * 2e-6;
}

// ------------------------------------------------------------------ the stack
// The departure stack (rockets/nezha_probe.yaml): RL10-class
// hydrolox kick stage 9 x 4 m, bipropellant spacecraft 3.5 x 3 m with its
// Aestus-class engine, 1 t science payload with a high-gain antenna. +y forward; metres.
function buildStack() {
  const g = new THREE.Group();
  const foam = new THREE.MeshStandardMaterial({ color: 0xe9e4da, roughness: 0.62, metalness: 0.05 });
  const metal = new THREE.MeshStandardMaterial({ color: 0x9aa0a8, roughness: 0.35, metalness: 0.8 });
  const gold = new THREE.MeshStandardMaterial({ color: 0xd2a246, roughness: 0.32, metalness: 0.95, emissive: 0x1a1000 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x24262a, roughness: 0.5, metalness: 0.6 });
  const white = new THREE.MeshStandardMaterial({ color: 0xcfd0cc, roughness: 0.7, metalness: 0.05 });
  const add = (geo, m, y) => { const o = new THREE.Mesh(geo, m); o.position.y = y; g.add(o); return o; };
  add(new THREE.CylinderGeometry(2, 2, 9, 64), foam, 4.5);                       // kick stage tank
  for (const y of [0.4, 4.5, 8.6]) add(new THREE.CylinderGeometry(2.02, 2.02, 0.18, 64), metal, y);
  add(new THREE.SphereGeometry(2, 48, 16, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2), metal, 0.0).scale.y = 0.45;
  // RL10-class engine: thrust frame, bell 2.15 m exit, 4.2 m long (radiation-cooled extension glows when firing).
  add(new THREE.CylinderGeometry(0.55, 0.9, 1.0, 24), dark, -1.1);
  const bellPts = [];
  for (let k = 0; k <= 24; k++) { const u = k / 24; bellPts.push(new THREE.Vector2(0.28 + 0.8 * Math.pow(u, 0.62), -1.5 - 4.2 * u)); }
  const bellMat = new THREE.MeshStandardMaterial({ color: 0x3a3b3e, roughness: 0.45, metalness: 0.75, side: THREE.DoubleSide,
    emissive: new THREE.Color(1.0, 0.42, 0.12), emissiveIntensity: 0 });
  const bell = new THREE.Mesh(new THREE.LatheGeometry(bellPts, 48), bellMat);
  g.add(bell);
  // Adapter, spacecraft in gold blanket, science payload and dish.
  add(new THREE.CylinderGeometry(1.5, 2, 1.2, 48), dark, 9.6);
  add(new THREE.CylinderGeometry(1.5, 1.5, 3.5, 48), gold, 11.95);
  for (const s of [-1, 1]) {                                               // two RTGs on booms
    const b = add(new THREE.CylinderGeometry(0.05, 0.05, 2.2, 8), metal, 11.5); b.rotation.z = Math.PI / 2; b.position.x = s * 2.4;
    const r = add(new THREE.CylinderGeometry(0.32, 0.32, 1.1, 16), dark, 11.5); r.position.x = s * 3.5;
  }
  add(new THREE.CylinderGeometry(1.25, 1.25, 1.5, 48), white, 14.45);
  const dish = [];
  for (let k = 0; k <= 16; k++) { const r = 1.9 * k / 16; dish.push(new THREE.Vector2(r, 15.3 + 0.32 * (r / 1.9) ** 2)); }
  add(new THREE.LatheGeometry(dish, 64), white, 0).material.side = THREE.DoubleSide;
  add(new THREE.CylinderGeometry(0.06, 0.06, 1.0, 8), metal, 15.9);
  // Hydrolox plume in vacuum: faint, wide, blue-violet; a bright core at the exit.
  const plume = new THREE.Group();
  const pPts = [];
  for (let k = 0; k <= 30; k++) { const u = k / 30; pPts.push(new THREE.Vector2(1.08 + 9 * Math.pow(u, 0.7), -5.7 - 45 * u)); }
  const pm = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
    uniforms: { uI: { value: 0 } },
    vertexShader: `#include <common>
#include <logdepthbuf_pars_vertex>
varying float vY; varying vec3 vN; varying vec3 vP;
void main() { vY = position.y; vN = normalize(mat3(modelMatrix) * normal); vec4 w = modelMatrix * vec4(position, 1.0); vP = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
#include <logdepthbuf_vertex>
}`,
    fragmentShader: `#include <common>
#include <logdepthbuf_pars_fragment>
uniform float uI; varying float vY; varying vec3 vN; varying vec3 vP;
void main() {
#include <logdepthbuf_fragment>
  float u = clamp((-5.7 - vY) / 45.0, 0.0, 1.0);
  vec3 V = cameraPosition - vP;
  float edge = abs(dot(vN, V)) / max(length(vN) * length(V), 1e-12);
  float a = uI * (1.0 - u) * (1.0 - u) * pow(edge, 1.5) * 0.55;
  gl_FragColor = vec4(mix(vec3(0.75, 0.8, 1.0), vec3(0.45, 0.4, 1.0), u) * a, a);
}`,
  });
  plume.add(new THREE.Mesh(new THREE.LatheGeometry(pPts, 48), pm));
  const core = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: 0xbfd0ff, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true }));
  core.position.y = -6.2; core.scale.set(4, 4, 1);
  plume.add(core);
  g.add(plume);
  g.userData.fire = (k) => {
    pm.uniforms.uI.value = k;
    plume.visible = k > 1e-3;
    core.material.opacity = k;
    core.visible = k > 0.01;
    bellMat.emissiveIntensity = 2.2 * k;
  };
  g.userData.fire(0);
  // Light from a room environment on the stack's own materials only (the planets keep their sunlit shading), so its
  // metal and blankets read against black space; the origin moves to the middle of the stack, where its arrows start.
  if (ENVI > 0) g.traverse((o) => { if (o.material && o.material.isMeshStandardMaterial) { o.material.envMap = stackEnv(); o.material.envMapIntensity = ENVI; } });
  g.position.y = -5.25;
  const v = new THREE.Group(); v.add(g); v.userData.fire = g.userData.fire;
  return v;
}
let ENV = null;
const ENVI = Number(qs.get("envi") || 0.2);
function stackEnv() {
  if (!ENV) { const pm = new THREE.PMREMGenerator(renderer); ENV = pm.fromScene(new RoomEnvironment(renderer), 0.04).texture; pm.dispose(); }
  return ENV;
}
// Turns the stack so its +y lies along dir (world) with a fixed roll.
function aimStack(stack, dir, up = new THREE.Vector3(0, 1, 0)) {
  const y = dir.clone().normalize(), x = new THREE.Vector3().crossVectors(up, y);
  if (x.lengthSq() < 1e-8) x.set(1, 0, 0);
  x.normalize();
  const z = new THREE.Vector3().crossVectors(x, y);
  stack.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
}

// ------------------------------------------------------------------ conics
// Planet-relative hyperbola with periapsis direction p, direction of motion at
// periapsis q (units: km, s): position and velocity at t s from periapsis.
class Hyperbola {
  constructor(mu, rp, vinf, p, q) {
    Object.assign(this, { mu, rp, vinf, p: p.clone().normalize(), q: q.clone().normalize() });
    this.a = mu / (vinf * vinf);
    this.e = 1 + (rp * vinf * vinf) / mu;
    this.b = this.a * Math.sqrt(this.e * this.e - 1);
    this.n = Math.sqrt(mu / this.a ** 3);
  }
  F(t) {
    const M = this.n * t, e = this.e;
    let F = Math.asinh(M / e);
    for (let k = 0; k < 50; k++) { const d = (e * Math.sinh(F) - F - M) / (e * Math.cosh(F) - 1); F -= d; if (Math.abs(d) < 1e-12) break; }
    return F;
  }
  at(t) {
    const F = this.F(t), dF = this.n / (this.e * Math.cosh(F) - 1);
    return { r: this.p.clone().multiplyScalar(this.a * (this.e - Math.cosh(F))).addScaledVector(this.q, this.b * Math.sinh(F)),
             v: this.p.clone().multiplyScalar(-this.a * Math.sinh(F) * dF).addScaledVector(this.q, this.b * Math.cosh(F) * dF) };
  }
}
class Ellipse {
  constructor(mu, rp, ra, p, q) {
    Object.assign(this, { mu, rp, ra, p: p.clone().normalize(), q: q.clone().normalize() });
    this.a = (rp + ra) / 2;
    this.e = (ra - rp) / (ra + rp);
    this.b = this.a * Math.sqrt(1 - this.e * this.e);
    this.n = Math.sqrt(mu / this.a ** 3);
  }
  at(t) {
    const M = this.n * t, e = this.e;
    let E = M;
    for (let k = 0; k < 60; k++) { const d = (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E)); E -= d; if (Math.abs(d) < 1e-13) break; }
    const dE = this.n / (1 - e * Math.cos(E));
    return { r: this.p.clone().multiplyScalar(this.a * (Math.cos(E) - e)).addScaledVector(this.q, this.b * Math.sin(E)),
             v: this.p.clone().multiplyScalar(-this.a * Math.sin(E) * dE).addScaledVector(this.q, this.b * Math.cos(E) * dE) };
  }
}
// Periapsis direction of a hyperbola in the plane with normal n, from the
// incoming (sign +1) or outgoing (sign -1) asymptote u: sin(theta) = 1/e.
function periapsisDir(u, n, e, sign) {
  const s = 1 / e, c = Math.sqrt(1 - s * s);
  return u.clone().multiplyScalar(sign * s).addScaledVector(new THREE.Vector3().crossVectors(n, u), -c);
}
function fatLine(points, color, width, opacity = 1) {
  const g = new LineGeometry();
  g.setPositions(points.flatMap((p) => [p.x, p.y, p.z]));
  const m = new LineMaterial({ color, linewidth: width * LW, transparent: true, opacity, depthWrite: false });
  m.resolution.set(W, H);
  const l = new Line2(g, m);
  l.userData.n = points.length;
  return l;
}
function showUpTo(line, n) { line.geometry.instanceCount = clamp(Math.floor(n), 0, line.userData.n - 1); }

// ------------------------------------------------------------------ HUD
const MON = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split(" ");
let D = null, T0 = null;
const dateAt = (day) => { const d = new Date(T0.getTime() + day * DAY * 1000); return `${d.getUTCFullYear()} ${MON[d.getUTCMonth()]} ${String(d.getUTCDate()).padStart(2, "0")}`; };
function gauge(v, unit, k) { return `<div class="g"><div class="v">${v}<i>${unit}</i></div><div class="k">${k}</div></div>`; }
function banner(a, b, o) { $("ba").textContent = a; $("bb").textContent = b; $("banner").style.opacity = o; }
const ABBR = { earth: "EARTH", venus: "VENUS", jupiter: "JUPITER", saturn: "SATURN" };
function seqChips(now) {
  const r = D.route;
  $("seq").innerHTML = r.map((b, i) => `<span class="${i < now ? "past" : i === now ? "now" : ""}">${ABBR[b] || b.toUpperCase()}</span>`).join("<b></b>");
}
const tags = {};
function tag(id, text, world, show = true, dx = 14, cls = "") {
  if (!tags[id]) { const d = document.createElement("div"); d.className = `tag hud ${cls}`; d.textContent = text; $("tags").appendChild(d); tags[id] = d; }
  const p = world.clone().project(camera), d = tags[id];
  const ahead = world.clone().sub(camera.position).dot(camera.getWorldDirection(new THREE.Vector3())) > 0;
  const on = show && ahead && p.z < 1 && Math.abs(p.x) < 1.05 && Math.abs(p.y) < 1.05;
  d.style.display = on ? "" : "none";
  if (on) { d.style.left = `${(p.x + 1) / 2 * W + dx}px`; d.style.top = `${(1 - p.y) / 2 * H}px`; }
}
if (qs.get("hud") === "0") document.querySelectorAll(".hud").forEach((e) => (e.style.display = "none"));

// ------------------------------------------------------------------ force arrows
const FORCES = !!qs.get("forces");
const FCOL = { thrust: "#ff8a3d", planet: "#9ad1ff", sun: "#ffe08a", planets: "#c792ea" };
const fmtF = (F) => (F >= 1e6 ? `${(F / 1e6).toFixed(1)} MN` : F >= 1e3 ? `${(F / 1e3).toFixed(F >= 1e4 ? 0 : 1)} kN`
  : F >= 1 ? `${F.toFixed(F >= 10 ? 0 : 1)} N` : `${(F * 1e3).toFixed(1)} mN`);
const fLen = (F) => clamp(18 + 14 * Math.log10(Math.max(F, 1e-4) / 1e-3), 18, 150);    // px, 1 mN 18 px, 1 N 60 px, 1 kN 102 px
const SVGNS = "http://www.w3.org/2000/svg";
const fpool = {};
let fTick = 0;
// One arrow: the force F [N] acting at world point p along world direction d, seen with camera cam in the viewport
// rect (x, y, w, h) of the page; label at the tip (none when label is empty).
function farrow(id, p, d, F, label, color, cam = camera, rect = null, scale = 1) {
  if (!FORCES || !(F > 0)) return;
  const fs = scale;                                  // arrows drawn smaller (grid cells) get smaller labels
  scale *= FSCALE;
  const svg = $("farrows");
  let g = fpool[id];
  if (!g) {
    g = document.createElementNS(SVGNS, "g");
    g.innerHTML = `<line stroke-width="3.2" stroke-linecap="round"/><polygon/><text/>`;
    svg.appendChild(g); fpool[id] = g;
  }
  const r = rect || { x: 0, y: 0, w: W, h: H };
  const toPx = (v) => { const q = v.clone().project(cam); return [r.x + (q.x + 1) / 2 * r.w, r.y + (1 - q.y) / 2 * r.h, q.z]; };
  const [x0, y0, z0] = toPx(p);
  const step = p.clone().sub(cam.position).length() * 1e-3;
  const [x1, y1] = toPx(p.clone().addScaledVector(d.clone().normalize(), step));
  let ux = x1 - x0, uy = y1 - y0;
  const n = Math.hypot(ux, uy);
  if (z0 > 1 || n < 1e-6) { g.style.display = "none"; return; }
  ux /= n; uy /= n;
  const L = fLen(F) * scale + VOFF, hx = x0 + ux * L, hy = y0 + uy * L, hl = 12 * scale, hw = 6 * scale;
  const [ln, pg, tx] = g.children;
  for (const e of [ln, pg]) { e.setAttribute("stroke", color); e.setAttribute("fill", color); }
  ln.setAttribute("x1", x0); ln.setAttribute("y1", y0); ln.setAttribute("x2", hx - ux * hl); ln.setAttribute("y2", hy - uy * hl);
  ln.setAttribute("stroke-width", 3.2 * scale);
  pg.setAttribute("points", `${hx},${hy} ${hx - ux * hl - uy * hw},${hy - uy * hl + ux * hw} ${hx - ux * hl + uy * hw},${hy - uy * hl - ux * hw}`);
  tx.setAttribute("x", hx + ux * 8 + (ux >= 0 ? 0 : -4)); tx.setAttribute("y", hy + uy * 8 + 7);
  tx.setAttribute("text-anchor", ux >= 0 ? "start" : "end"); tx.setAttribute("fill", color);
  tx.textContent = label && FLABELS ? `${label} ${fmtF(F)}` : "";
  tx.style.fontSize = fs < 1 ? `${Math.round(22 * Math.max(fs, 0.6))}px` : "";
  g.style.display = ""; g.dataset.tick = fTick;
  FA.push({ id, label, size: fmtF(F), newton: F, color, x0, y0, x: hx, y: hy });
}
// ?flabels=0 leaves the labels off the page (a figure sets them itself from window.__farrows()).
const FLABELS = qs.get("flabels") !== "0", FSCALE = Number(qs.get("fscale") || 1);      // ?fscale=: thicker, longer arrows for stills
let FA = [];
window.__farrows = () => FA;
function fbegin() { fTick++; FA = []; }
function fend() { for (const g of Object.values(fpool)) if (Number(g.dataset.tick) !== fTick) g.style.display = "none"; }
const massAt = (R, day) => { let m = R.burns ? R.burns[0].mass_before_kg : 0; for (const b of R.burns || []) if (b.day <= day + 1e-9) m = b.mass_after_kg; return m; };

// ------------------------------------------------------------------ vehicle size
// ?vpx= (default 140 at 1080 lines, 0 for true size) is the least length of the 22 m stack on the screen: below it the
// stack is drawn enlarged and the page says so. Grid cells use ?gvpx= (default 64 in a 360 px cell, at least 24).
// The stack would hide the start of its force arrows, so they start at its outline (VOFF px from the centre, at most
// 0.67 vpx when it is drawn to scale and large) and only their part outside it grows with the force.
const VPX = (Number(qs.get("vpx") ?? 140) * H) / 1080, GVPX = Number(qs.get("gvpx") ?? 64), STACK_M = 22;
let VOFF = 0;
const M_AU = 1 / (AU_KM * 1e3), SK = Number(qs.get("sk") || 1);
// Scales the stack to unit (scene units per metre), or up to px pixels on the screen of cam (ch lines high);
// returns true when it is drawn enlarged.
function sizeStack(stack, unit, cam = camera, ch = H, px = VPX) {
  const perPx = (2 * cam.position.distanceTo(stack.position) * Math.tan(THREE.MathUtils.degToRad(cam.fov / 2))) / ch;
  const need = (px * perPx) / STACK_M, s = Math.max(unit, need);
  stack.scale.setScalar(s);
  VOFF = 0.42 * Math.min((STACK_M * s) / perPx, 1.6 * Math.max(px, (140 * ch) / 1080));
  return need > unit * 1.05;
}
const vnote = (big) => { $("note").innerHTML = big ? "VEHICLE ENLARGED" : ""; };

// ------------------------------------------------------------------ camera
// window.__cam = {follow, look, az, el, dist, fov, rel, roll}: the camera sits
// at dist from a centre that slides from the scene's anchor (follow 0: Sun or
// planet) to the probe (follow 1), at azimuth az and elevation el (degrees);
// rel 1 measures az/el in the probe's frame (az 0 behind it, y along the orbit normal).
let probeFrame = null, PLANE = null;
function placeCamera(anchor, probe, vel, normal) {
  const c = Object.assign({ follow: 1, az: 30, el: 15, dist: 50, fov: 40, rel: 0, radial: 0, look: null }, window.__cam || {});
  let centre = anchor.clone().lerp(probe, c.follow);
  let lookAt = anchor.clone().lerp(probe, c.look ?? c.follow);
  if (c.pcen && PLANE) { centre = PLANE.p.clone().multiplyScalar(PLANE.rp * c.pcen); lookAt = centre.clone(); }
  const az = THREE.MathUtils.degToRad(c.az), el = THREE.MathUtils.degToRad(c.el);
  let X = new THREE.Vector3(1, 0, 0), Y = new THREE.Vector3(0, 1, 0), Z = new THREE.Vector3(0, 0, 1);
  if (c.plane && PLANE) {
    // Across the plane of the flyby: az turns about its normal, el tilts out of the plane.
    Z = PLANE.n.clone(); Y = PLANE.p.clone().negate(); X = new THREE.Vector3().crossVectors(Y, Z).normalize();
    const off = Z.clone().multiplyScalar(Math.cos(el)).addScaledVector(Y.clone().multiplyScalar(Math.cos(az)).addScaledVector(X, Math.sin(az)), -Math.sin(el));
    camera.position.copy(centre).addScaledVector(off, c.dist);
    camera.up.copy(Y.clone().multiplyScalar(Math.cos(az)).addScaledVector(X, Math.sin(az)));
    camera.lookAt(lookAt);
    camera.fov = c.fov; camera.updateProjectionMatrix(); camera.updateMatrixWorld();
    if (sky) { sky.position.copy(camera.position); sky.scale.setScalar(Math.max(c.dist, 1) * 1e6); }
    return;
  } else if (c.radial) {
    // Outside the probe on the line from the anchor through it: az/el turn off that line,
    // so with look 0 the probe stays near the middle of the frame in front of the planet.
    Z = probe.clone().sub(anchor).normalize();
    Y = normal.clone().addScaledVector(Z, -normal.dot(Z)).normalize();
    X = new THREE.Vector3().crossVectors(Y, Z).normalize();
  } else if (c.rel && vel) {
    Z = vel.clone().normalize().negate();
    Y = normal.clone().normalize();
    X = new THREE.Vector3().crossVectors(Y, Z).normalize();
    Y = new THREE.Vector3().crossVectors(Z, X).normalize();
  }
  const off = X.clone().multiplyScalar(Math.cos(el) * Math.sin(az)).addScaledVector(Y, Math.sin(el)).addScaledVector(Z, Math.cos(el) * Math.cos(az));
  camera.position.copy(centre).addScaledVector(off, c.dist);
  camera.up.copy(Y);
  camera.lookAt(lookAt);
  if (c.roll) camera.rotateZ(THREE.MathUtils.degToRad(c.roll));
  camera.fov = c.fov;
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  if (sky) { sky.position.copy(camera.position); sky.scale.setScalar(Math.max(c.dist, 1) * 1e6); }
}

// ------------------------------------------------------------------ scenes
const S = {};
// Departure from the 300 km parking orbit: the stack coasts, lights its engine
// and leaves on the hyperbola of the run's excess velocity (impulsive in the
// planner; drawn here as the finite burn of the RL10-class stage, centred on periapsis).
S.depart = async () => {
  const d = D.departure, R = d.radius_m / 1e3, rp = d.rp_m / 1e3, mu = d.mu / 1e9;
  const vinf = Math.hypot(...d.vinf_out) / 1e3;
  const sunDir = ecl(d.r_planet_au).negate().normalize();
  const earth = await buildPlanet("earth", R);
  scene.add(earth);
  setSun(earth, sunDir);
  scene.add(new THREE.AmbientLight(0xffffff, 0.04));
  const sl = new THREE.DirectionalLight(0xfff6ea, 3.2); sl.position.copy(sunDir); scene.add(sl);
  const sunS = new THREE.Sprite(new THREE.SpriteMaterial({ map: SUNGLOW, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true }));
  sunS.position.copy(sunDir.clone().multiplyScalar(4e6)); sunS.scale.setScalar(1.6e5); scene.add(sunS);
  const u = ecl(d.vinf_out).normalize();
  const north = new THREE.Vector3(0, 1, 0);
  const n = north.clone().addScaledVector(u, -north.dot(u)).normalize();          // plane nearest the ecliptic
  const hyp0 = new Hyperbola(mu, rp, vinf, new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 1));
  const p = periapsisDir(u, n, hyp0.e, -1).normalize(), q = new THREE.Vector3().crossVectors(n, p).normalize();
  const hyp = new Hyperbola(mu, rp, vinf, p, q);
  const vc = Math.sqrt(mu / rp);
  // Burn of the departure stage: thrust, Isp and mass of the scene file (the staged budget of the planner).
  const ve = d.isp_s * G0, F = d.thrust_n, m0 = d.mass_kg, mdot = F / ve;
  const Tb = (m0 * (1 - Math.exp(-d.dv_ms / ve))) / mdot;
  const circ = (t) => { const th = (vc / rp) * t; return { r: p.clone().multiplyScalar(rp * Math.cos(th)).addScaledVector(q, rp * Math.sin(th)),
                                                          v: p.clone().multiplyScalar(-vc * Math.sin(th)).addScaledVector(q, vc * Math.cos(th)) }; };
  const stateAt = (t) => {
    const s = smooth(-Tb / 2, Tb / 2, t), a = circ(t), b = hyp.at(t);
    return { r: a.r.lerp(b.r, s), v: a.v.lerp(b.v, s) };
  };
  // Parking orbit and departure hyperbola.
  const ring = [], path = [];
  for (let k = 0; k <= 360; k++) { const th = (2 * Math.PI * k) / 360; ring.push(p.clone().multiplyScalar(rp * Math.cos(th)).addScaledVector(q, rp * Math.sin(th))); }
  for (let k = 0; k <= 600; k++) path.push(hyp.at(-Tb / 2 + (k / 600) ** 2 * 6 * 3600).r);
  const orbitL = fatLine(ring, 0x8a94a3, 1.4, 0.55); scene.add(orbitL);
  const pathL = fatLine(path, ESLS, 2.6, 1.0); scene.add(pathL);
  const stack = buildStack(); stack.scale.setScalar(1e-3); scene.add(stack);   // metres -> km
  await buildSky(0.3);
  const ign = qs.get("spin") ? Number(qs.get("spin")) : 2.1;
  S.frame = (t) => {
    const st = stateAt(t);
    stack.position.copy(st.r);
    aimStack(stack, st.v, n);
    const burning = t > -Tb / 2 && t < Tb / 2, tau = clamp(t + Tb / 2, 0, Tb);
    stack.userData.fire(burning ? smooth(-Tb / 2, -Tb / 2 + 3, t) * (1 - smooth(Tb / 2 - 3, Tb / 2, t)) : 0);
    spinPlanet(earth, t, ign);
    showUpTo(pathL, t < -Tb / 2 ? 0 : 600 * Math.sqrt(clamp((t + Tb / 2) / (6 * 3600), 0, 1)));
    placeCamera(new THREE.Vector3(), st.r, st.v, n);
    vnote(sizeStack(stack, 1e-3 * SK));
    orbitL.visible = camera.position.distanceTo(st.r) > 500;          // (edge-on from close by it is a stray line)
    const dv = ve * Math.log(m0 / (m0 - mdot * tau));
    const alt = st.r.length() - R;
    const mnow = m0 - mdot * tau;
    fbegin();
    farrow("thr", st.r, st.v, burning ? F * smooth(-Tb / 2, -Tb / 2 + 3, t) * (1 - smooth(Tb / 2 - 3, Tb / 2, t)) : 0, "THRUST", FCOL.thrust);
    farrow("grav", st.r, st.r.clone().negate(), d.mu * mnow / (st.r.length() * 1e3) ** 2, d.body.toUpperCase(), FCOL.planet);
    fend();
    const te = Math.max(t + Tb / 2, 0);
    $("tclock").textContent = `T+ ${String(Math.floor(te / 3600)).padStart(2, "0")}:${String(Math.floor((te % 3600) / 60)).padStart(2, "0")}:${String(Math.floor(te % 60)).padStart(2, "0")}`;
    $("tsub").textContent = `${dateAt(0)} · FROM IGNITION`;
    $("gl").innerHTML = gauge(fmt(dv), "M/S", MIN ? "Δv" : "DELTA-V") + (MIN ? "" : gauge(fmt(alt), "KM", "ALTITUDE"));
    $("gr").innerHTML = MIN ? gauge(fmt(st.v.length(), 2), "KM/S", "SPEED") : gauge(fmt(st.v.length(), 2), "KM/S", "SPEED") + gauge(fmt(m0 - mdot * tau), "KG", "MASS");
    seqChips(0);
    const done = smooth(Tb / 2, Tb / 2 + 60, t);
    banner("ESCAPE", MIN ? `${fmt(vinf, 2)} KM/S` : `EXCESS SPEED ${fmt(vinf, 2)} KM/S · BURN ${fmt(d.dv_ms, 1)} M/S`, done);
  };
  $("title").innerHTML = MIN ? `DEPARTURE<small>LOG REPLAY</small>` : `SATURN ROUTE · DEPARTURE<small>FIRST RUN OF ESLS · LOG REPLAY</small>`;
  window.__depart = { Tb };
};

// The whole route over the Sun and planets, on the planner's ephemeris.
S.solar = async () => {
  const names = Object.keys(D.tracks);
  const days = D.track_days;
  const posAt = (name, day) => {
    const tr = D.tracks[name], x = clamp(day, 0, days[days.length - 1]);
    let lo = 0, hi = days.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (days[m] <= x) lo = m; else hi = m; }
    const w = (x - days[lo]) / Math.max(days[hi] - days[lo], 1e-9);
    return ecl(tr[lo]).lerp(ecl(tr[hi]), w);
  };
  // Probe: concatenated arcs, uniform in time on each leg.
  const pts = [], tt = [];
  for (const a of D.arcs) for (let k = 0; k < a.t.length; k++) { if (pts.length && k === 0) continue; pts.push(ecl(a.xyz[k])); tt.push(a.t[k]); }
  const probeAt = (day) => {
    const x = clamp(day, 0, tt[tt.length - 1]);
    let lo = 0, hi = tt.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (tt[m] <= x) lo = m; else hi = m; }
    const w = (x - tt[lo]) / Math.max(tt[hi] - tt[lo], 1e-9);
    return { r: pts[lo].clone().lerp(pts[hi], w), i: lo + w, v: pts[hi].clone().sub(pts[lo]).multiplyScalar(1 / Math.max(tt[hi] - tt[lo], 1e-9)) };
  };
  // Sun.
  const sunR = 0.00465 * Number(qs.get("sunk") || 6);
  const sun = new THREE.Mesh(new THREE.SphereGeometry(sunR, 64, 32), new THREE.MeshBasicMaterial({ map: await tex("sun.jpg"), color: new THREE.Color(4.5, 4.0, 3.3) }));
  scene.add(sun);
  const halo = new THREE.Sprite(new THREE.SpriteMaterial({ map: SUNGLOW, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, opacity: 0.9 }));
  halo.scale.setScalar(sunR * 7); scene.add(halo);
  scene.add(new THREE.PointLight(0xfff4e6, 2.6, 0, 0));
  scene.add(new THREE.AmbientLight(0xffffff, 0.035));
  // Planets (sizes enlarged: x900 for the rocky ones, x260 for the giants) and their orbits.
  const K = (n) => (["jupiter", "saturn", "uranus", "neptune"].includes(n) ? 260 : 900) * Number(qs.get("pk") || 1);
  const planets = {};
  for (const n of names) {
    const pl = await buildPlanet(n, (D.radii_m[n] / 1e3 / AU_KM) * K(n));
    scene.add(pl); planets[n] = pl;
    const o = fatLine(D.orbits[n].map(ecl), 0x6b7380, 1.2, D.route.includes(n) ? 0.55 : 0.28);
    scene.add(o);
  }
  // Route: the flown part bright, with a glow under it.
  const trail = fatLine(pts, ESLS, 3.0, 1.0), halo2 = fatLine(pts, ESLS, 9.0, 0.18);
  scene.add(halo2, trail);
  const dot = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: 0xdff6ff, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, sizeAttenuation: false }));
  dot.scale.set(0.028, 0.028, 1); scene.add(dot);
  const stack = buildStack(); scene.add(stack); dot.visible = !VPX; stack.visible = !!VPX;
  const flash = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: ESLS, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, sizeAttenuation: false }));
  scene.add(flash);
  await buildSky(0.28);
  const fb = D.flybys, arr = D.arrival;
  const evs = [...fb.map((f, i) => ({ day: f.day, i: i + 1, a: `${f.body.toUpperCase()} FLYBY`,
    b: `ALTITUDE ${fmt(f.alt_km)} KM · ${fmt(Math.hypot(...f.vinf_in) / 1e3, 2)} → ${fmt(Math.hypot(...f.vinf_out) / 1e3, 2)} KM/S · BURN ${fmt(f.dv_ms, 1)} M/S` })),
    { day: D.days, i: D.route.length - 1, a: "SATURN ORBIT INSERTION", b: `EXCESS SPEED ${fmt(Math.hypot(...arr.vinf_in) / 1e3, 2)} KM/S · BURN ${fmt(arr.dv_ms, 1)} M/S` }];
  S.frame = (day) => {
    for (const n of names) {
      const pl = planets[n]; pl.position.copy(posAt(n, day));
      setSun(pl, pl.position.clone().negate().normalize());
      spinPlanet(pl, day * DAY * 0.02);
    }
    const pr = probeAt(day);
    dot.position.copy(pr.r);
    fbegin();
    showUpTo(trail, pr.i); showUpTo(halo2, pr.i);
    placeCamera(new THREE.Vector3(), pr.r, pr.v, new THREE.Vector3(0, 1, 0));
    stack.position.copy(pr.r); aimStack(stack, pr.v); sizeStack(stack, M_AU);
    farrow("sun", pr.r, pr.r.clone().negate(), D.mu_sun * massAt(D, day) / (pr.r.length() * AU_KM * 1e3) ** 2, "SUN", FCOL.sun);
    halo.material.opacity = 0.9;
    // Event banner and flash within +-45 days of each encounter.
    let best = null;
    for (const e of evs) { const o = 1 - smooth(25, 60, Math.abs(day - e.day)); if (o > 0 && (!best || o > best.o)) best = { ...e, o }; }
    banner(best ? best.a : "", best && !MIN ? best.b : "", best ? best.o : 0);
    const near = evs.reduce((a, e) => (Math.abs(day - e.day) < Math.abs(day - a.day) ? e : a), evs[0]);
    const fx = clamp((day - near.day) / 40, 0, 1);
    flash.visible = day >= near.day && fx < 1;
    flash.position.copy(pr.r); flash.material.opacity = 0.9 * (1 - fx); flash.scale.setScalar(0.03 + 0.12 * fx);
    for (const n of names) tag(n, n.toUpperCase(), planets[n].position, (window.__cam || {}).tags !== 0 && (D.route.includes(n) || (!MIN && (n === "mars" || n === "mercury"))));
    fend();
    const spent = (day > 0 ? D.departure.dv_ms : 0) + fb.filter((f) => f.day <= day).reduce((s, f) => s + f.dv_ms, 0) + (day >= D.days ? arr.dv_ms : 0);
    const passed = evs.filter((e) => e.day <= day + 1e-6).length;
    seqChips(passed);
    $("tclock").textContent = dateAt(day);
    $("tsub").textContent = `MISSION DAY ${fmt(Math.floor(day))}`;
    $("gl").innerHTML = MIN ? gauge(fmt(spent, 1), "M/S", "Δv") : gauge(fmt(spent, 1), "M/S", "DELTA-V SPENT") + gauge(fmt(pr.v.length() * AU_KM / DAY, 1), "KM/S", "SPEED");
    $("gr").innerHTML = MIN ? "" : gauge(fmt(pr.r.length(), 2), "AU", "FROM THE SUN");
  };
  // Screen positions (px) of the departure, every encounter and the Sun, for labels drawn over a still.
  window.__proj = () => {
    const px = (v) => { const q = v.clone().project(camera); return [Math.round((q.x + 1) / 2 * W), Math.round((1 - q.y) / 2 * H)]; };
    return { size: [W, H], sun: px(new THREE.Vector3()), stops: [[D.route[0], px(ecl(D.arcs[0].xyz[0]))],
             ...D.arcs.map((a) => [a.to, px(ecl(a.xyz[a.xyz.length - 1]))])],
             planets: Object.fromEntries(names.map((n) => [n, px(planets[n].position)])), vehicle: px(stack.position) };
  };
  $("title").innerHTML = MIN ? `<small>LOG REPLAY</small>` : `SATURN ROUTE<small>FIRST RUN OF ESLS · LOG REPLAY</small>`;
  $("note").innerHTML = MIN ? (VPX ? "PLANETS AND VEHICLE ENLARGED" : "PLANETS ENLARGED")
    : (VPX ? "PLANET AND VEHICLE SIZES ENLARGED" : "PLANET SIZES ENLARGED") + "<br>PLANNER EPHEMERIS AND KEPLER ARCS";
};

// One gravity assist: the hyperbola that turns the excess velocity of the run
// from its incoming to its outgoing direction at the recorded periapsis.
S.flyby = async () => {
  const k = Number(qs.get("k") || 0), f = D.flybys[k];
  const R = f.radius_m / 1e3, rp = f.rp_m / 1e3, mu = f.mu / 1e9;
  const uin = ecl(f.vinf_in).normalize(), uout = ecl(f.vinf_out).normalize();
  const vinf = Math.hypot(...f.vinf_in) / 1e3;
  const p = uin.clone().sub(uout).normalize(), q = uin.clone().add(uout).normalize();
  const hyp = new Hyperbola(mu, rp, vinf, p, q);
  const turn = 2 * Math.asin(1 / hyp.e) * 180 / Math.PI;
  console.log(`flyby ${k} ${f.body}: turn ${turn.toFixed(3)} (run ${f.turn_deg})`);
  const n = new THREE.Vector3().crossVectors(p, q).normalize();
  PLANE = { p, q, n, rp };
  const sunDir = ecl(f.r_planet_au).negate().normalize();
  const planet = await buildPlanet(f.body, R);
  scene.add(planet); setSun(planet, sunDir);
  scene.add(new THREE.AmbientLight(0xffffff, 0.03));
  const sl = new THREE.DirectionalLight(0xfff6ea, 2.2); sl.position.copy(sunDir); scene.add(sl);
  const sunS = new THREE.Sprite(new THREE.SpriteMaterial({ map: SUNGLOW, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true }));
  sunS.position.copy(sunDir.clone().multiplyScalar(R * 800)); sunS.scale.setScalar(R * 28); sunS.material.color.setRGB(1.6, 1.5, 1.35); scene.add(sunS);
  const span = Number(qs.get("span") || 6) * 3600 * Math.max(1, R / 6000) * (rp / R > 20 ? 30 : 1);
  const path = [];
  for (let j = 0; j <= 800; j++) path.push(hyp.at(-span + (2 * span * j) / 800).r);
  const pathL = fatLine(path, ESLS, 2.6, 1.0); scene.add(pathL);
  const ghost = fatLine(path, ESLS, 1.2, 0.25); scene.add(ghost);
  const stack = buildStack(); stack.scale.setScalar(1e-3 * Number(qs.get("sk") || 1)); scene.add(stack);
  const pdot = marker("#eaf9ff", 8, H); scene.add(pdot);          // (the stack is below a pixel from far away)
  // arrows=1: the excess velocity before and after, drawn on the two asymptotes with one length.
  const arrows = [];
  if (qs.get("arrows")) {
    const L = Number(qs.get("alen") || 7) * R, tA = qs.get("ats") ? Number(qs.get("ats")) : Number(qs.get("at") || 0.45) * span;
    for (const [u, t0, id] of [[uin, -tA, "vin"], [uout, tA, "vout"]]) {
      const base = hyp.at(t0).r, tip = base.clone().addScaledVector(u, L);
      const shaft = fatLine([base, base.clone().addScaledVector(u, L * 0.86)], VEL, 4.0, 1.0);
      const head = new THREE.Mesh(new THREE.ConeGeometry(L * 0.055, L * 0.16, 32), new THREE.MeshBasicMaterial({ color: VEL, transparent: true }));
      head.position.copy(base).addScaledVector(u, L * 0.92);
      head.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), u);
      scene.add(shaft, head);
      arrows.push({ shaft, head, tip, id, v: Math.hypot(...(id === "vin" ? f.vinf_in : f.vinf_out)) / 1e3 });
    }
  }
  await buildSky(0.3);
  S.frame = (t) => {
    const st = hyp.at(t);
    pdot.position.copy(st.r); pdot.visible = !VPX && camera.position.distanceTo(st.r) > 3000;
    stack.position.copy(st.r); aimStack(stack, st.v, n);
    spinPlanet(planet, t);
    showUpTo(pathL, 800 * clamp((t + span) / (2 * span), 0, 1));
    placeCamera(new THREE.Vector3(), st.r, st.v, n);
    vnote(sizeStack(stack, 1e-3 * SK));
    fbegin();
    farrow("grav", st.r, st.r.clone().negate(), f.mu * f.mass_kg / (st.r.length() * 1e3) ** 2, f.body.toUpperCase(), FCOL.planet);
    farrow("sun", st.r, sunDir, D.mu_sun * f.mass_kg / (Math.hypot(...f.r_planet_au) * AU_KM * 1e3) ** 2, "SUN", FCOL.sun);
    fend();
    const ao = (window.__cam || {}).arrows ?? 1;
    for (const a of arrows) {
      a.shaft.material.opacity = ao; a.head.material.opacity = ao; a.shaft.visible = a.head.visible = ao > 0.01;
      tag(a.id, `${fmt(a.v, 2)} KM/S`, a.tip, ao > 0.5, 16, "vel");
    }
    const hrs = Math.abs(t) / 3600;
    $("tclock").textContent = `${t < 0 ? "T−" : "T+"} ${String(Math.floor(hrs)).padStart(2, "0")}:${String(Math.floor((hrs * 60) % 60)).padStart(2, "0")}`;
    $("tsub").textContent = `${f.date.replace(/-/g, " ")} · FROM PERIAPSIS`;
    $("gl").innerHTML = gauge(fmt(st.r.length() - R), "KM", "ALTITUDE") + (MIN ? "" : gauge(fmt(st.v.length(), 2), "KM/S", `SPEED · ${f.body.toUpperCase()}`));
    $("gr").innerHTML = (MIN ? "" : gauge(fmt(f.dv_ms, 1), "M/S", "BURN")) + gauge(`${fmt(Math.hypot(...f.vinf_in) / 1e3, 2)} → ${fmt(Math.hypot(...f.vinf_out) / 1e3, 2)}`, "KM/S", MIN ? "V∞ IN → OUT" : "EXCESS SPEED");
    seqChips(k + 1);
    banner(`TURN ${fmt(f.turn_deg, 1)}°`, MIN ? "" : `PERIAPSIS ALTITUDE ${fmt(f.alt_km, 1)} KM`, 1 - smooth(0.25 * span, 0.5 * span, Math.abs(t)));
  };
  const nth = D.flybys.slice(0, k + 1).filter((x) => x.body === f.body).length;
  const count = D.flybys.filter((x) => x.body === f.body).length;
  $("title").innerHTML = `${f.body.toUpperCase()} FLYBY${count > 1 ? " " + nth : ""}<small>${MIN ? "LOG REPLAY · TO SCALE" : "SATURN ROUTE · LOG REPLAY · TO SCALE"}</small>`;
};

// Arrival: the hyperbola of the run's excess speed, the capture burn at the
// periapsis of the planner's target orbit, then the bound orbit. The planner
// fixes the excess velocity but not the plane around it; the plane is chosen
// here so the path crosses the ring plane outside the dense rings.
S.saturn = async () => {
  const a = D.arrival, R = a.radius_m / 1e3, rp = a.rp_m / 1e3, ra = a.ra_m / 1e3, mu = a.mu / 1e9;
  const vinf = Math.hypot(...a.vinf_in) / 1e3, uin = ecl(a.vinf_in).normalize();
  const P = pole("saturn");
  const h0 = new Hyperbola(mu, rp, vinf, new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 1));
  const ell0 = new Ellipse(mu, rp, ra, new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 1));
  const dense = (r) => (r > 74500 && r < 92000 ? 0.4 : r >= 92000 && r < 117580 ? 1 : r >= 122170 && r < 136780 ? 0.8 : Math.abs(r - 140220) < 600 ? 0.6 : 0);
  const a1 = new THREE.Vector3().crossVectors(uin, P).normalize(), a2 = new THREE.Vector3().crossVectors(uin, a1).normalize();
  let best = null;
  for (let j = 0; j < 720; j++) {
    const phi = (j / 720) * 2 * Math.PI, n = a1.clone().multiplyScalar(Math.cos(phi)).addScaledVector(a2, Math.sin(phi));
    const p = periapsisDir(uin, n, h0.e, 1).normalize(), q = new THREE.Vector3().crossVectors(n, p);
    // Ring-plane crossings: nu with (cos nu p + sin nu q) . P = 0.
    const nu = Math.atan2(-p.dot(P), q.dot(P));
    let pen = 0;
    for (const v of [nu, nu + Math.PI]) {
      const vv = Math.atan2(Math.sin(v), Math.cos(v));
      const rh = (rp * (1 + h0.e)) / (1 + h0.e * Math.cos(vv)), re = (rp * (1 + ell0.e)) / (1 + ell0.e * Math.cos(vv));
      if (vv < 0 && 1 + h0.e * Math.cos(vv) > 0) pen += dense(rh);
      if (vv >= 0) pen += dense(re);
    }
    pen += 0.002 * Math.abs(n.dot(P));                          // then: the plane nearest the rings' edge-on view
    if (!best || pen < best.pen) best = { pen, n, p, q };
  }
  const { n, p, q } = best;
  console.log(`saturn plane penalty ${best.pen.toFixed(4)}`);
  const hyp = new Hyperbola(mu, rp, vinf, p, q), ell = new Ellipse(mu, rp, ra, p, q);
  const sunDir = ecl(a.r_planet_au).negate().normalize();
  const planet = await buildPlanet("saturn", R);
  scene.add(planet); setSun(planet, sunDir);
  scene.add(new THREE.AmbientLight(0xffffff, 0.03));
  const sl = new THREE.DirectionalLight(0xfff6ea, 3.0); sl.position.copy(sunDir); scene.add(sl);
  const span = 2.5 * DAY;
  const pin = [], pout = [];
  for (let j = 0; j <= 600; j++) pin.push(hyp.at(-span + (span * j) / 600).r);
  for (let j = 0; j <= 600; j++) pout.push(ell.at((span * 1.5 * j) / 600).r);
  const inL = fatLine(pin, ESLS, 3.4), outL = fatLine(pout, ESLS, 3.4);
  scene.add(inL, outL);
  // The probe is far below a pixel from here: a marker where it is.
  const dot = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: 0xdff6ff, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, sizeAttenuation: false }));
  dot.scale.set(0.02, 0.02, 1); scene.add(dot);
  const stack = buildStack(); stack.scale.setScalar(1e-3 * Number(qs.get("sk") || 1)); scene.add(stack);
  await buildSky(0.3);
  // Capture burn of the stage that fires at arrival, from the mass and thrust of the scene file, centred on periapsis.
  const ve = a.isp_s * G0, mdot = a.thrust_n / ve, m1 = a.mass_kg;
  const Tb = (m1 * (1 - Math.exp(-a.dv_ms / ve))) / mdot;
  S.frame = (t) => {
    const st = t < 0 ? hyp.at(t) : ell.at(t);
    planet.position.set(0, 0, 0);
    stack.position.copy(st.r); aimStack(stack, t < -Tb / 2 || t > Tb / 2 ? st.v : st.v.clone().negate(), n);
    stack.userData.fire(Math.abs(t) < Tb / 2 ? 1 : 0);
    dot.position.copy(st.r); dot.visible = !VPX;
    dot.material.color.set(Math.abs(t) < Math.max(Tb, 600) ? 0xffd2a0 : 0xdff6ff);
    spinPlanet(planet, t);
    showUpTo(inL, 600 * clamp((t + span) / span, 0, 1));
    showUpTo(outL, t > 0 ? 600 * clamp(t / (span * 1.5), 0, 1) : 0);
    placeCamera(new THREE.Vector3(), st.r, st.v, n);
    vnote(sizeStack(stack, 1e-3 * SK));
    const tau = clamp(t + Tb / 2, 0, Tb), dv = ve * Math.log(m1 / (m1 - mdot * tau));
    fbegin();
    farrow("thr", st.r, st.v.clone().negate(), Math.abs(t) < Tb / 2 ? a.thrust_n : 0, "THRUST", FCOL.thrust);
    farrow("grav", st.r, st.r.clone().negate(), a.mu * (m1 - mdot * tau) / (st.r.length() * 1e3) ** 2, a.body.toUpperCase(), FCOL.planet);
    fend();
    const hrs = Math.abs(t) / 3600;
    $("tclock").textContent = `${t < 0 ? "T−" : "T+"} ${String(Math.floor(hrs)).padStart(2, "0")}:${String(Math.floor((hrs * 60) % 60)).padStart(2, "0")}`;
    $("tsub").textContent = `${D.arrive.replace(/-/g, " ")} · FROM PERIAPSIS`;
    $("gl").innerHTML = gauge(fmt(st.r.length() - R), "KM", "ALTITUDE") + (MIN ? "" : gauge(fmt(st.v.length(), 2), "KM/S", "SPEED · SATURN"));
    $("gr").innerHTML = gauge(fmt(dv, 1), "M/S", MIN ? "BURN" : "CAPTURE BURN") + (MIN ? "" : gauge(fmt(D.total_ms - a.dv_ms + dv, 1), "M/S", "DELTA-V SPENT"));
    seqChips(t > 0 ? D.route.length : D.route.length - 1);
    banner("ORBIT INSERTION", MIN ? "" : `EXCESS SPEED ${fmt(vinf, 2)} KM/S · BURN ${fmt(a.dv_ms, 1)} M/S`, 1 - smooth(1800, 5400, Math.abs(t)));
  };
  $("title").innerHTML = MIN ? `SATURN ARRIVAL<small>LOG REPLAY · TO SCALE</small>` : `SATURN ARRIVAL<small>SATURN ROUTE · LOG REPLAY · TO SCALE</small>`;
  window.__saturn = { Tb };
};


// ------------------------------------------------------------------ panels
// scene=grid&set=NAME: route files side by side in one canvas (static/data/panels/NAME.json, written by
// make_shots.py), each in its own scene and viewport. Page time is video seconds: the manifest maps it to mission
// days (one clock for every panel) and times the labels. Planets are markers here, not globes, so nothing is to scale.
const MARK = { mercury: "#a39d95", venus: "#e8c98f", earth: "#74a9ff", mars: "#d0693d", jupiter: "#dcb98f", saturn: "#ead39a",
               uranus: "#a3dae0", neptune: "#7895ef", vesta: "#bdb3a2", ceres: "#a9a9a9", pluto: "#dcc6aa" };
function pw(keys, x) {
  if (x <= keys[0][0]) return keys[0][1];
  for (let i = 1; i < keys.length; i++) {
    if (x <= keys[i][0]) {
      const [x0, y0] = keys[i - 1], [x1, y1] = keys[i], w = (x - x0) / Math.max(x1 - x0, 1e-9);
      return typeof y0 === "number" ? y0 + (y1 - y0) * w : Object.fromEntries(Object.keys(y0).map((k) => [k, y0[k] + (y1[k] - y0[k]) * w]));
    }
  }
  return keys[keys.length - 1][1];
}
const win = (w, t, f = 0.45) => (!w ? 0 : clamp(Math.min((t - w[0]) / f, (w[1] - t) / f), 0, 1));
function lineIn(points, color, width, opacity, w, h) {
  const l = fatLine(points, color, width, opacity);
  l.material.resolution.set(w, h);
  return l;
}
function marker(color, px, ch) {
  const m = new THREE.Sprite(new THREE.SpriteMaterial({ map: GLOW, color: new THREE.Color(color), blending: THREE.AdditiveBlending,
    depthWrite: false, depthTest: false, transparent: true, sizeAttenuation: false }));
  m.scale.set((2 * px) / ch, (2 * px) / ch, 1);
  m.renderOrder = 5;
  return m;
}
function track(R, name, day) {
  const days = R.track_days, tr = R.tracks[name], x = clamp(day, 0, days[days.length - 1]);
  let lo = 0, hi = days.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (days[m] <= x) lo = m; else hi = m; }
  const w = (x - days[lo]) / Math.max(days[hi] - days[lo], 1e-9);
  return ecl(tr[lo]).lerp(ecl(tr[hi]), w);
}
const D_MU_SUN = 1.32712440018e20;
S.grid = async () => {
  const M = await (await fetch(DATA)).json();
  document.body.classList.add("gridmode");
  renderer.autoClear = false;
  const stars = await tex("stars.jpg");
  const P = [];
  for (let i = 0; i < M.panels.length; i++) {
    const spec = M.panels[i], c = M.cells[i];
    const R = await (await fetch(episode(spec.file))).json();
    const sc = new THREE.Scene(), cam = new THREE.PerspectiveCamera(M.fov || 32, c.w / c.h, 1e-4, 1e6);
    const pts = [], tt = [];
    for (const a of R.arcs) for (let k = 0; k < a.t.length; k++) { if (pts.length && k === 0) continue; pts.push(ecl(a.xyz[k])); tt.push(a.t[k]); }
    const ext = Math.max(...pts.map((q) => Math.hypot(q.x, q.z)), 1.2);
    const bodies = [...new Set(R.route)];
    const scale = Math.min(c.w, c.h) / 360;                       // marker and line sizes follow the cell
    const sun = new THREE.Sprite(new THREE.SpriteMaterial({ map: SUNGLOW, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true }));
    sun.scale.setScalar(ext * 0.16); sc.add(sun);
    sc.add(marker("#fff3d6", 7 * scale, c.h));
    for (const b of bodies) sc.add(lineIn(R.orbits[b].map(ecl), MARK[b] || 0x8a94a3, 1.0 * scale, b === R.route[R.route.length - 1] ? 0.55 : 0.32, c.w, c.h));
    const marks = Object.fromEntries(bodies.map((b) => [b, marker(MARK[b] || "#c9d1db", (b === R.route[R.route.length - 1] ? 10 : 8) * scale, c.h)]));
    for (const b of bodies) sc.add(marks[b]);
    const col = new THREE.Color(spec.color || "#58C4DD");
    const trail = lineIn(pts, col, 2.4 * scale, 1.0, c.w, c.h), glow = lineIn(pts, col, 7 * scale, 0.16, c.w, c.h);
    sc.add(glow, trail);
    const probe = marker("#eaf9ff", 9 * scale, c.h); sc.add(probe);
    const veh = buildStack(); sc.add(veh); veh.visible = !!GVPX; probe.visible = !GVPX;
    sc.add(new THREE.PointLight(0xfff4e6, 2.6, 0, 0), new THREE.AmbientLight(0xffffff, 0.04));
    const flash = marker(spec.color || "#58C4DD", 10 * scale, c.h); sc.add(flash);
    const sky = new THREE.Mesh(new THREE.SphereGeometry(1, 64, 32), new THREE.MeshBasicMaterial({ map: stars, side: THREE.BackSide,
      depthWrite: false, color: new THREE.Color(0.2, 0.2, 0.2) }));
    sky.rotation.x = -EPS; sc.add(sky);
    // Labels of the cell.
    const el = document.createElement("div"); el.className = M.big ? "cell big" : "cell"; Object.assign(el.style, { left: `${c.x}px`, top: `${c.y}px`, width: `${c.w}px`, height: `${c.h}px` });
    el.innerHTML = `<div class="nm" style="color:${spec.color || "#f4f7fa"}">${spec.name || ""}</div><div class="bd">${spec.badge || ""}</div>` +
      `<div class="ct"></div><div class="bars">${(spec.bars || []).map((b) => `<i style="background:${b.color}"></i>`).join("")}</div>`;
    $("cells").appendChild(el);
    P.push({ spec, c, R, sc, cam, pts, tt, ext, bodies, marks, trail, glow, probe, veh, flash, sky, el, scale });
  }
  $("cells").insertAdjacentHTML("beforeend", `<div id="gtitle">${M.title || ""}</div><div id="gcount" class="${M.total_pos || ""}"></div><div id="gnote">${M.note || ""}${GVPX ? `<br>VEHICLE ENLARGED` : ""}</div>`);
  S.frame = (t) => {
    const day = pw(M.days, t), view = pw(M.view, t);
    renderer.setScissorTest(false);
    renderer.setClearColor(0x000000, 1); renderer.clear();
    renderer.setScissorTest(true);
    let ticks = 0;
    fbegin();
    for (let i = 0; i < P.length; i++) {
      const p = P[i], c = p.c, d = clamp(day, 0, p.R.days);
      // Probe along its arcs, planets on their tracks.
      let lo = 0, hi = p.tt.length - 1;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (p.tt[m] <= d) lo = m; else hi = m; }
      const w = (d - p.tt[lo]) / Math.max(p.tt[hi] - p.tt[lo], 1e-9);
      p.probe.position.copy(p.pts[lo]).lerp(p.pts[hi], w);
      showUpTo(p.trail, lo + w); showUpTo(p.glow, lo + w);
      for (const b of p.bodies) p.marks[b].position.copy(track(p.R, b, d));
      const fb = p.R.flybys.filter((f) => f.day <= d + 1e-6).pop();
      const since = fb ? d - fb.day : 1e9, fl = 1 - clamp(since / (M.flash_days || 160), 0, 1);
      p.flash.visible = fl > 0; if (fb) p.flash.position.copy(track(p.R, fb.body, fb.day));
      p.flash.material.opacity = fl; p.flash.scale.setScalar((2 * (10 + 26 * (1 - fl)) * p.scale) / c.h);
      // Camera: above the ecliptic, the whole route in the cell.
      const az = THREE.MathUtils.degToRad(view.az + (p.spec.az || 0)), elv = THREE.MathUtils.degToRad(view.el);
      const fit = (p.ext * (view.zoom || 1.15)) / Math.tan(THREE.MathUtils.degToRad(p.cam.fov / 2)) / Math.min(1, p.cam.aspect);
      p.cam.position.set(Math.cos(elv) * Math.sin(az) * fit, Math.sin(elv) * fit, Math.cos(elv) * Math.cos(az) * fit);
      p.cam.lookAt(0, 0, 0); p.cam.updateMatrixWorld();
      p.veh.position.copy(p.probe.position); aimStack(p.veh, p.pts[hi].clone().sub(p.pts[lo]));
      sizeStack(p.veh, M_AU, p.cam, c.h, Math.max(24, GVPX * p.scale));
      p.sky.position.copy(p.cam.position); p.sky.scale.setScalar(fit * 50);
      const yGL = H - c.y - c.h;
      renderer.setViewport(c.x, yGL, c.w, c.h); renderer.setScissor(c.x, yGL, c.w, c.h);
      renderer.setClearColor(M.bg || 0x05070b, 1); renderer.clear();
      renderer.render(p.sc, p.cam);
      farrow(`sun${i}`, p.probe.position, p.probe.position.clone().negate(), D_MU_SUN * massAt(p.R, d) / (p.probe.position.length() * AU_KM * 1e3) ** 2,
             M.force_labels ? "SUN" : "", FCOL.sun, p.cam, c, M.force_scale || 0.55);
      // Labels: name, badge, Δv so far, mini bars.
      const q = p.el.children, s = p.spec;
      q[0].style.opacity = win(M.names, t);
      if (M.badge_at_end) {
        const done = day >= p.R.days;
        q[1].style.opacity = done ? 1 : 0;
        if (done && s.count) ticks += 1;
      } else {
        const tb = M.badges ? M.badges[0] + (s.order ?? i) * (M.stagger || 0) : null;
        q[1].style.opacity = M.badges ? win([tb, M.badges[1]], t, 0.3) : 0;
        if (M.badges && t >= tb && s.count) ticks += 1;
      }
      if (M.counter) {
        const spent = p.R.burns.filter((b) => b.day <= d + 1e-6).reduce((a, b) => a + b.dv_ms, 0);
        q[2].innerHTML = `${fmt(d >= p.R.days ? p.R.total_ms : spent)}<i> M/S</i>`;
        q[2].style.opacity = win(M.counter, t);
      }
      if (s.bars) {
        q[3].style.opacity = win(M.bars, t);
        const g = M.bars ? clamp((t - M.bars[0]) / 1.4, 0, 1) : 0, top = Math.max(...s.bars.map((b) => b.v));
        [...q[3].children].forEach((e, k) => { e.style.height = `${(s.bars[k].v / top) * (M.bar_px || 58) * g * g * (3 - 2 * g)}px`; });
      }
    }
    renderer.setScissorTest(false);
    fend();
    $("gtitle").style.opacity = win(M.title_t, t);
    $("gnote").style.opacity = win(M.note_t, t);
    if (M.total) { $("gcount").innerHTML = M.total.replace("{n}", ticks); $("gcount").style.opacity = win(M.total_t, t); }
  };
  window.__frame = (t) => { S.frame(t); return t; };
};

// Arc 2 of the Saturn route near Venus in the N-body check (routes3d/miss_venus.json): the planned Kepler arc, the
// uncorrected N-body flight and the flight with the course correction, relative to Venus (km). Page time is video
// seconds; cfg (JSON) gives the seconds of each step and the hours shown.
S.miss = async () => {
  const m = await (await fetch(DATA)).json();
  const cfg = Object.assign({ hours: 10, draw: [0.5, 4.5], dim: [5, 99], fix: [7.5, 10.5], after: [11, 99] }, JSON.parse(qs.get("cfg") || "{}"));
  const R = m.radius_m / 1e3, sunDir = ecl(m.sun_dir).normalize();
  const planet = await buildPlanet("venus", R);
  scene.add(planet); setSun(planet, sunDir);
  scene.add(new THREE.AmbientLight(0xffffff, 0.05));
  const sl = new THREE.DirectionalLight(0xfff6ea, 2.4); sl.position.copy(sunDir); scene.add(sl);
  const k0 = m.hours.findIndex((h) => h >= -cfg.hours);
  const cut = (a) => a.slice(k0).map(ecl);
  const hrs = m.hours.slice(k0), pl = cut(m.planned_km), un = cut(m.uncorrected_km), co = cut(m.corrected_km);
  const planL = fatLine(pl, ESLS, 1.8, 0.5), unL = fatLine(un, VEL, 3.4, 1.0), coL = fatLine(co, ESLS, 3.6, 1.0);
  const unG = fatLine(un, VEL, 10, 0.14), coG = fatLine(co, ESLS, 10, 0.16);
  scene.add(planL, unG, unL, coG, coL);
  const end = un[un.length - 1];
  const dimL = fatLine([end, new THREE.Vector3()], 0xf4f7fa, 1.4, 0.8); scene.add(dimL);
  const dU = marker("#ffd2c4", 9, H), dC = marker("#eaf9ff", 9, H);
  scene.add(dU, dC);
  const stack = buildStack(); scene.add(stack); stack.visible = !!VPX;
  await buildSky(0.3);
  // View across the plane of the approach and the miss.
  const e1 = pl[pl.length - 1].clone().sub(pl[0]).normalize();
  const e2 = end.clone().addScaledVector(e1, -end.dot(e1)).normalize(), e3 = new THREE.Vector3().crossVectors(e1, e2);
  const n = hrs.length - 1, idx = (u) => clamp(u, 0, 1) * n;
  const at = (a, u) => { const x = idx(u), lo = Math.floor(x), hi = Math.min(lo + 1, n); return a[lo].clone().lerp(a[hi], x - lo); };
  S.frame = (t) => {
    const c = Object.assign({ az: 0, el: 12, dist: 260000, fov: 38, ahead: 0.35, side: 0.5 }, window.__cam || {});
    const u1 = clamp((t - cfg.draw[0]) / (cfg.draw[1] - cfg.draw[0]), 0, 1), u2 = clamp((t - cfg.fix[0]) / (cfg.fix[1] - cfg.fix[0]), 0, 1);
    showUpTo(planL, idx(u1)); showUpTo(unL, idx(u1)); showUpTo(unG, idx(u1)); showUpTo(coL, idx(u2)); showUpTo(coG, idx(u2));
    unL.material.opacity = 1 - 0.55 * smooth(cfg.fix[0], cfg.fix[0] + 1, t);
    tag("lu", "NO CORRECTION", at(un, 0.6), u1 > 0.3, 0, "velc");
    tag("lp", "PLANNED", at(pl, 0.6), u1 > 0.3 && t < cfg.fix[0], 0, "eslsc");
    dU.position.copy(at(un, u1)); dC.position.copy(at(co, u2)); dC.visible = t > cfg.fix[0];
    dimL.visible = t > cfg.dim[0]; dimL.material.opacity = 0.8 * smooth(cfg.dim[0], cfg.dim[0] + 0.5, t);
    spinPlanet(planet, t * 600);
    const look = end.clone().multiplyScalar(c.side).addScaledVector(e1, -c.ahead * end.length());
    const az = THREE.MathUtils.degToRad(c.az), el = THREE.MathUtils.degToRad(c.el);
    const off = e3.clone().multiplyScalar(Math.cos(el) * Math.cos(az)).addScaledVector(e1, Math.cos(el) * Math.sin(az)).addScaledVector(e2, Math.sin(el));
    camera.position.copy(look).addScaledVector(off, c.dist); camera.up.copy(e2); camera.lookAt(look);
    camera.fov = c.fov; camera.updateProjectionMatrix(); camera.updateMatrixWorld();
    if (sky) { sky.position.copy(camera.position); sky.scale.setScalar(c.dist * 1e3); }
    if (VPX) {
      const fixed = t > cfg.fix[0], ua = fixed ? u2 : u1, arr = fixed ? co : un;
      stack.position.copy(at(arr, ua)); aimStack(stack, at(arr, Math.min(ua + 0.01, 1)).sub(at(arr, Math.max(ua - 0.01, 0))));
      vnote(sizeStack(stack, 1e-3));
      dC.visible = false; dU.visible = fixed;
    }
    const uf = t > cfg.fix[0] ? u2 : u1, kf = Math.min(Math.round(idx(uf)) + k0, m.force_sun_n.length - 1), pf = t > cfg.fix[0] ? dC.position : dU.position;
    fbegin();
    farrow("sun", pf, ecl(m.force_sun_n[kf]), Math.hypot(...m.force_sun_n[kf]), "SUN", FCOL.sun);
    farrow("pl", pf, ecl(m.force_planets_n[kf]), Math.hypot(...m.force_planets_n[kf]), "PLANETS", FCOL.planets);
    fend();
    tag("venus", "VENUS", new THREE.Vector3().addScaledVector(e2, -R * 2.2), true, 10);
    tag("miss", `MISS ${fmt(m.miss_km)} KM`, end.clone().multiplyScalar(0.5), t > cfg.dim[0] + 0.3, 22, "big");
    tag("after", `${fmt(m.tcm_ms, 1)} M/S CORRECTION → ${fmt(m.after_km * 1000, 1)} M`, new THREE.Vector3().addScaledVector(e2, -R * 5.5), t > cfg.after[0], 22, "big eslsc");
    const x = idx(t > cfg.fix[0] ? u2 : u1), lo = Math.floor(x), h = hrs[lo] + (hrs[Math.min(lo + 1, n)] - hrs[lo]) * (x - lo);
    $("tclock").textContent = `T− ${String(Math.floor(-h)).padStart(2, "0")}:${String(Math.floor((-h * 60) % 60)).padStart(2, "0")}`;
    $("tsub").textContent = "";
  };
  $("title").innerHTML = `N-BODY CHECK<small>LOG REPLAY · TO SCALE</small>`;
};

// ------------------------------------------------------------------ main
async function main() {
  if (MIN) document.body.classList.add("min");
  if (!["grid", "miss"].includes(SCENE)) {
    D = await (await fetch(DATA)).json();
    T0 = new Date(`${D.depart}T00:00:00Z`);
  }
  await S[SCENE]();
  $("msg").style.display = "none";
  if (!window.__frame) window.__frame = (t) => { S.frame(t); composer.render(); return t; };
  window.__ready = true;
  if (!qs.get("render")) window.__frame(Number(qs.get("t") || 0));
}
main().catch((e) => { $("msg").textContent = `ERROR: ${e.message}`; console.error(e); });
window.addEventListener("error", (ev) => { $("msg").style.display = "flex"; $("msg").textContent = `ERROR: ${ev.message}`; });
