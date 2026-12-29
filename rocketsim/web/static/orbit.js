// RocketSim orbit viewer: replays recorded rendezvous and docking episodes (scene files of kind "orbit_docking")
// around a station in low Earth orbit, for figures and videos.
//
//   /viewer?orbit=1&episode=<scene file>[&episode2=<second scene file>]
//           &t=<s> &eye=x,y,z &at=x,y,z [&up=x,y,z] &lens=<mm> [&fstop=&focus=<m>]   camera in the station's axes
//           or &track=<camera track under /assets/tracks/>&f=<frame>                   (tracks from a shot script)
//           &hq=<samples> (path-traced, hq_render.js; otherwise a quick raster preview)
//           &forces=1 (the forces on the ship as labelled arrows from its centre of mass), &labels=0,
//           &jets=0, &trails=1, &guides=cone|cone,sphere, &bundle=<paths file>, &lon0=<deg>, &exposure=, &tex=<size of maps>
//           forces: &fkinds=rcs,slosh,... &fships=0,1 &fwin=<s, mean over> &forcelin=<m per kN> (else log) &arroww= &labelpx=
//           &denoise=<sigma px> &tiles=<n>
//           &tonefix=1 (the contrast curve in display space, not on linear values) &contrast=<1.12>
//           &fbd=1 (each force arrow starts outside the hull's outline on the screen, &fbdr=<hull radius m> &fbdgap=<m>
//           &fbdstep=<m between the start points of arrows on one side>)
//           &earthlook=1 (ocean and clouds after the Blender reference of the docking figures; &sea=r,g,b linear albedo of
//           the water, &cloudcut= raises the cloud thresholds, &cloudalb= scales the cloud albedo, &haze= scales the light the
//           air scatters into the view, &cloudfloor= the strength of cloud fields where the cloud map is clear), &fill=<fraction of the
//           sun> (ambient light added to the path tracer's environment), &coneop=<opacity> &coneblend=normal (cone guide)
//
// Axes: the station's render axes, x along the port axis (out of the port, the direction of flight), z to
// zenith, y = z x x; the port's mating plane is at PORT. A ship's pose comes from the docking frame of its scene
// file: ring position pd and attitude q_rel (body to docking frame); render = PORT + M_D pd. Models (glTF, metres)
// come from /assets/models/: station.glb in render axes, ship.glb in body axes (x from the tail to the nose ring
// at the origin), ship_jets.json the RCS nozzles. The Earth is drawn by ray casting a sphere of the Earth's radius
// 418 km below the station, coloured from /assets/tex/earth_bm.jpg (NASA Blue Marble) and the cloud map, with
// the ground under the station at the latitude, longitude and heading the scene file records.
// window.__renderFrame(f or {t, ...}) renders one frame (batch capture); window.__done is set after each frame.
//
// Scene files of kind "orbit_lvlh" (e.g. a deployment) have no station: the axes are the ship's orbital frame, x along
// the track, z radial up, y = z x x, with the ship's reference point at the origin. Frames give the ship's attitude q
// (body to these axes), its forces in these axes and, if given, ref_station, the reference point's distance from the
// tail along body x (the centre of mass, moving aft as bodies leave). The released bodies are in "bodies", each with rows
// of [t, radial, along, cross, qw, qx, qy, qz]. The Earth lies meta.altitude_km below and turns under the circular orbit
// from meta.geo0 (latitude, longitude, heading of the inertial velocity at t = 0) with meta.period_s.
//   &trails=1 draws each body's path from its release (&trailr=<m>); &bodies=0 hides the bodies.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { PhysicalCamera } from "three-gpu-pathtracer";
import { OrbitMaterials, boxUV, hullUV } from "./orbit_materials.js";

const $ = (id) => document.getElementById(id);
const qs = new URLSearchParams(location.search);
const num = (k, d) => (qs.has(k) ? Number(qs.get(k)) : d);
const LOOK = num("earthlook", 0) > 0;
const vec3s = (k, d) => (qs.has(k) ? qs.get(k).split(",").map(Number) : d).map((x) => x.toFixed(5)).join(", ");
// Shader lines of &earthlook=1, empty without it, so the default shader text stays as it was.
const LOOK_SEA = LOOK ? `alb = mix(alb, vec3(${vec3s("sea", [0.004, 0.022, 0.040])}), water);` : "";
const LOOK_CUT = LOOK ? ` + ${num("cloudcut", 0.04).toFixed(4)}` : "";
const LOOK_ALB = LOOK ? ` * ${num("cloudalb", 0.86).toFixed(4)}` : "";
const LOOK_HAZE = LOOK ? ` * ${num("haze", 1.0).toFixed(4)}` : "";
const LOOK_FLOOR = (LOOK ? num("cloudfloor", 0.25) : 0.25).toFixed(LOOK ? 4 : 2);       // cloud fields outside the weather
const vec = (k, d) => (qs.has(k) ? qs.get(k).split(",").map(Number) : d);

const R_E = 6.371e6, ALT = 4.18e5;
const PORT = new THREE.Vector3(20.0, 0.0, -2.0);
const M_D = new THREE.Matrix3().set(-1, 0, 0, 0, -1, 0, 0, 0, 1);         // docking frame -> render axes
const SUN_TO = new THREE.Vector3(0.564, -0.474, 0.677).normalize();        // towards the sun, render axes
const SUN_I = num("sun", 4.2);                                             // solar irradiance in render units
// Render axes (z up) to three's world (y up): (x, y, z) -> (x, z, -y).
const C = new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1);
const Ci = C.clone().invert();
const toW = (v) => new THREE.Vector3(v.x, v.z, -v.y);
const V3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);

// ------------------------------------------------------------------ renderer
const HQ = num("hq", 0);
const renderer = new THREE.WebGLRenderer({ antialias: !HQ, preserveDrawingBuffer: true, powerPreference: "high-performance" });
renderer.setPixelRatio(1);
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.AgXToneMapping;
renderer.toneMappingExposure = num("exposure", 1.0);
$("view").appendChild(renderer.domElement);
for (const el of document.body.children) if (el.id !== "view" && el.id !== "msg" && el.tagName !== "SCRIPT") el.style.display = "none";
const say = (s) => { if ($("msg")) $("msg").textContent = s; console.log(s); };

const scene = new THREE.Scene();            // path-traced: station, ships, sun
const overlays = new THREE.Scene();         // emissive, rasterised against the scene's depth: jets, trails, guides
const annotations = new THREE.Scene();      // force arrows, on top
// The path tracer takes depth of field from its own camera class (fStop Infinity: a pinhole).
const camera = new PhysicalCamera(40, window.innerWidth / window.innerHeight, 0.3, 5.0e3);
camera.filmGauge = 36;                      // Blender's sensor width, horizontal fit

const sun = new THREE.DirectionalLight(0xfff7eb, SUN_I);
sun.position.copy(toW(SUN_TO)).multiplyScalar(1000);
scene.add(sun, sun.target);

// ------------------------------------------------------------------ Earth (ray cast) and its light
const EARTH_GLSL = /* glsl */ `
uniform sampler2D tDay, tCloud;
uniform vec3 sunTo; uniform float sunI; uniform float alt;
uniform mat3 geoM;              // render axes at the Earth's centre -> Earth-fixed (x to lon 0, z to the north pole)
const float RE = ${R_E.toFixed(1)}, RA = ${(R_E + 9.0e4).toFixed(1)};
const float PI = 3.14159265;
float h12(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float vn(vec2 x) { vec2 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h12(i), h12(i + vec2(1, 0)), f.x), mix(h12(i + vec2(0, 1)), h12(i + 1.0), f.x), f.y); }
float fbm(vec2 x) { float s = 0.0, a = 0.5; for (int k = 0; k < 6; k++) { s += a * vn(x); x = x * 2.03 + 7.1; a *= 0.5; } return s; }
// Blender's noise texture in effect: n octaves, roughness g, normalised to about [0, 1]
float fbmg(vec2 x, int n, float g) { float s = 0.0, a = 1.0, w = 0.0;
  for (int k = 0; k < 8; k++) { if (k >= n) break; s += a * vn(x); w += a; x = x * 2.0 + 5.3; a *= g; } return s / w; }
// Radiance seen along the ray o + s d (render axes, metres from the station's origin).
vec3 earth(vec3 o, vec3 d) {
  vec3 CE = vec3(0.0, 0.0, -(RE + alt));
  vec3 oc = o - CE;
  float b = dot(oc, d), c = dot(oc, oc) - RE * RE, disc = b * b - c;
  float ca = dot(oc, oc) - RA * RA, disca = b * b - ca;
  vec3 airC = vec3(0.36, 0.61, 1.0);
  // b > 0: the ray points away from the Earth's centre, so both intersections lie behind the camera (a miss)
  if (disc < 0.0 || b > 0.0) {
    // limb: the closest approach of the ray to the ground, glow falling off with a 8 km scale height
    if (disca < 0.0 || b > 0.0) return vec3(0.0);
    float hmin = length(oc - b * d) - RE;
    float lit = clamp(dot(normalize(oc - b * d), sunTo) * 2.0 + 0.6, 0.0, 1.0);
    return airC * 1.1 * exp(-hmin / 6000.0) * lit * sunI / 4.2;
  }
  float s = -b - sqrt(disc);
  vec3 n = normalize(oc + s * d);
  vec3 g = geoM * n;
  float lat = asin(clamp(g.z, -1.0, 1.0)), lon = atan(g.y, g.x);
  vec2 uv = vec2(lon / (2.0 * PI) + 0.5, lat / PI + 0.5);
  vec3 day = texture2D(tDay, uv).rgb;
  // ocean: dark and blue in the map
  float water = smoothstep(0.02, 0.06, day.b - max(day.r, day.g) * 0.9) * smoothstep(0.35, 0.15, dot(day, vec3(0.33)));
  // clouds: the cloud map, sharpened and broken up below its resolution by noise in metres on the ground
  vec2 gm = vec2(lon * RE * cos(lat), lat * RE);
  float cm = texture2D(tCloud, uv).r;
  // clouds after the Blender shots' recipe in metres on the ground (cloud fields of 42 km base period, 7 octaves,
  // roughness 0.62, warped; cumulus of 14 km in regions of 320 km), placed where the cloud map has weather
  vec2 q = gm / 42000.0;
  q += 0.35 * vec2(fbmg(q + 3.1, 4, 0.5), fbmg(q + 9.7, 4, 0.5));
  float fields = smoothstep(0.47${LOOK_CUT}, 0.66${LOOK_CUT}, fbmg(q, 7, 0.62));
  float cumulus = smoothstep(0.60${LOOK_CUT}, 0.74${LOOK_CUT}, fbmg(gm / 14000.0 + 17.0, 3, 0.6)) * smoothstep(0.55, 0.68, fbmg(gm / 320000.0 + 41.0, 2, 0.5));
  float weather = smoothstep(0.12, 0.6, cm);
  float cloud = max(fields * (${LOOK_FLOOR} + (1.0 - ${LOOK_FLOOR}) * weather), cumulus * (0.4 + 0.6 * weather));
  float det = fbmg(gm / 3000.0 + 7.0, 4, 0.55);
  float mu = max(dot(n, sunTo), 0.0);
  vec3 alb = day * (1.0 - water * 0.5);
  ${LOOK_SEA}
  vec3 col = alb * mu * sunI / PI;
  // sun glint on the water (GGX, roughness 0.25)
  vec3 hv = normalize(sunTo - d); float nh = max(dot(n, hv), 0.0), a2 = 0.0625;
  float D = a2 / (PI * pow(nh * nh * (a2 - 1.0) + 1.0, 2.0));
  col += water * (1.0 - cloud) * 0.02 * D * mu * sunI;
  col = mix(col, vec3(0.86, 0.89, 0.92)${LOOK_ALB} * (0.78 + 0.3 * det) * mu * sunI / PI * 1.05, cloud);
  // the air between, single Rayleigh scattering: per-channel vertical optical depth tau, slant path 1 / cos of the
  // view angle at the ground; light from the ground is attenuated, sunlight scattered into the ray is added
  vec3 tau = vec3(0.020, 0.042, 0.085);
  float facing = max(abs(dot(n, -d)), 0.035);
  vec3 T = exp(-tau / facing);
  float muv = 0.35 + 0.65 * clamp(dot(normalize(o - CE), sunTo), 0.0, 1.0);
  col = col * T + (1.0 - T) * vec3(0.55, 0.75, 1.0) * muv * sunI / PI * 0.32${LOOK_HAZE};
  return col;
}`;
const earthMat = new THREE.ShaderMaterial({
  uniforms: { tDay: { value: null }, tCloud: { value: null }, sunTo: { value: SUN_TO.clone() }, sunI: { value: SUN_I }, alt: { value: ALT },
              geoM: { value: new THREE.Matrix3() }, camW: { value: new THREE.Matrix4() }, projI: { value: new THREE.Matrix4() } },
  vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }",
  fragmentShader: `precision highp float; varying vec2 vUv; uniform mat4 camW, projI; ${EARTH_GLSL}
    void main() {
      vec4 v = projI * vec4(vUv * 2.0 - 1.0, 1.0, 1.0); v /= v.w;
      vec3 dW = normalize((camW * vec4(v.xyz, 0.0)).xyz), oW = (camW * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
      vec3 o = vec3(oW.x, -oW.z, oW.y), d = vec3(dW.x, -dW.z, dW.y);       // three world -> render axes
      gl_FragColor = vec4(earth(o, d), 1.0);
    }`,
  depthTest: false, depthWrite: false, toneMapped: true,
});
// The same radiance in all directions from the station, for the path tracer's environment (its equirect layout).
const envMat = new THREE.ShaderMaterial({
  uniforms: { ...earthMat.uniforms, origin: { value: new THREE.Vector3() } },
  vertexShader: earthMat.vertexShader,
  fragmentShader: `precision highp float; varying vec2 vUv; uniform vec3 origin; ${EARTH_GLSL}
    void main() {
      float a = (vUv.x - 0.5) * 2.0 * PI, p = (1.0 - vUv.y) * PI;
      vec3 dW = vec3(sin(p) * cos(a), cos(p), sin(p) * sin(a));
      vec3 d = vec3(dW.x, -dW.z, dW.y);
      gl_FragColor = vec4(earth(origin, d), 1.0);
    }`,
  depthTest: false, depthWrite: false,
});
const fsq = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), earthMat);
fsq.frustumCulled = false;
const fsScene = new THREE.Scene();
fsScene.add(fsq);
const fsCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
const ENV_W = 1024, ENV_H = 512;
const envRT = new THREE.WebGLRenderTarget(ENV_W, ENV_H, { type: THREE.FloatType, depthBuffer: false });

// Earth-fixed axes under the station: latitude, longitude, heading of the flight direction (render +x).
function setGeo(lat, lon, hdg) {
  const r = THREE.MathUtils.degToRad;
  const la = r(lat), lo = r(lon + num("lon0", 0)), h = r(hdg);
  const U = new THREE.Vector3(Math.cos(la) * Math.cos(lo), Math.cos(la) * Math.sin(lo), Math.sin(la));
  const E = new THREE.Vector3(-Math.sin(lo), Math.cos(lo), 0);
  const N = new THREE.Vector3(-Math.sin(la) * Math.cos(lo), -Math.sin(la) * Math.sin(lo), Math.cos(la));
  const A = N.clone().multiplyScalar(Math.cos(h)).addScaledVector(E, Math.sin(h));      // render +x
  const Y = N.clone().multiplyScalar(Math.sin(h)).addScaledVector(E, -Math.cos(h));     // render +y (left)
  // columns: where render x, y, z point in Earth-fixed axes
  earthMat.uniforms.geoM.value.set(A.x, Y.x, U.x, A.y, Y.y, U.y, A.z, Y.z, U.z);
}

function drawEarth(r, cam, target) {
  cam.updateMatrixWorld();
  earthMat.uniforms.camW.value.copy(cam.matrixWorld);
  earthMat.uniforms.projI.value.copy(cam.projectionMatrixInverse);
  fsq.material = earthMat;
  r.setRenderTarget(target);
  r.render(fsScene, fsCam);
}

let envTex = null;
function updateEnvironment() {
  envMat.uniforms.origin.value.set(0, 0, 0);
  fsq.material = envMat;
  renderer.setRenderTarget(envRT);
  renderer.render(fsScene, fsCam);
  const px = new Float32Array(ENV_W * ENV_H * 4);
  renderer.readRenderTargetPixels(envRT, 0, 0, ENV_W, ENV_H, px);
  const fill = num("fill", 0) * SUN_I / Math.PI;
  if (fill > 0) for (let i = 0; i < px.length; i += 4) { px[i] += fill; px[i + 1] += fill; px[i + 2] += fill; }
  renderer.setRenderTarget(null);
  if (envTex) envTex.dispose();
  envTex = new THREE.DataTexture(px, ENV_W, ENV_H, THREE.RGBAFormat, THREE.FloatType);
  envTex.mapping = THREE.EquirectangularReflectionMapping;
  envTex.minFilter = envTex.magFilter = THREE.LinearFilter;
  envTex.needsUpdate = true;
  scene.environment = envTex;
}

// ------------------------------------------------------------------ episodes and models
async function getJSON(url) { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json(); }
const episode = async (p) => getJSON(`/api/episode?path=${encodeURIComponent(p)}`);

const W_E = 7.2921159e-5;                   // the Earth's rotation, rad/s
// index of the last of the sorted times ts at or before t (clamped so that k + 1 exists) and the weight of t towards k + 1
function seek(ts, t) {
  const t_ = Math.min(Math.max(t, ts[0]), ts[ts.length - 1]);
  let lo = 0, hi = ts.length - 2;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (ts[m] <= t_) lo = m; else hi = m - 1; }
  return [lo, (t_ - ts[lo]) / (ts[lo + 1] - ts[lo] || 1)];
}

class Flight {
  constructor(ep) {
    this.meta = ep.meta;
    this.f = ep.frames;
    this.lvlh = ep.meta.kind === "orbit_lvlh";
    this.toR = this.lvlh ? new THREE.Matrix3() : M_D;      // frame of the forces -> render axes
    this.bodies = ep.bodies || [];
    this.t = this.f.map((x) => x.t);
    this.end = this.t[this.t.length - 1];
    this.t0 = this.t[0] - (this.t[1] - this.t[0]);
    // The origin (the centre of mass) moves through the hull as bodies leave: D(t), the integral of body x d ref_station,
    // is how far it has moved, so a point recorded at t lies at p + D(t) - D(T) from the origin at T.
    if (this.lvlh) {
      this.D = [new THREE.Vector3()];
      for (let k = 1; k < this.f.length; k++) {
        const r0 = this.f[k - 1].ref_station, r1 = this.f[k].ref_station, d = this.D[k - 1].clone();
        if (r0 !== undefined && r1 !== undefined && r1 !== r0)
          d.addScaledVector(new THREE.Vector3(1, 0, 0).applyMatrix3(this.pose(0.5 * (this.t[k - 1] + this.t[k])).R), r1 - r0);
        this.D.push(d);
      }
    }
  }
  drift(t) { const [k, a] = this.at(t); return this.D[k].clone().lerp(this.D[k + 1], a); }
  // index and weight of t between frames
  at(t) {
    const t_ = Math.min(Math.max(t, this.t[0]), this.end);
    let k = Math.min(Math.floor((t_ - this.t[0]) / (this.t[1] - this.t[0])), this.t.length - 2);
    while (k > 0 && this.t[k] > t_) k--;
    while (k < this.t.length - 2 && this.t[k + 1] < t_) k++;
    return [k, (t_ - this.t[k]) / (this.t[k + 1] - this.t[k])];
  }
  // ring position (render axes) and the ship's rotation (body -> render axes)
  pose(t) {
    const [k, a] = this.at(t), A = this.f[k], B = this.f[k + 1];
    if (this.lvlh) {
      const q = new THREE.Quaternion(A.q[1], A.q[2], A.q[3], A.q[0]).slerp(new THREE.Quaternion(B.q[1], B.q[2], B.q[3], B.q[0]), a);
      return { p: new THREE.Vector3(), R: new THREE.Matrix3().setFromMatrix4(new THREE.Matrix4().makeRotationFromQuaternion(q)) };
    }
    const pd = V3(A.pd).lerp(V3(B.pd), a);
    const qa = new THREE.Quaternion(A.q_rel[1], A.q_rel[2], A.q_rel[3], A.q_rel[0]);
    const qb = new THREE.Quaternion(B.q_rel[1], B.q_rel[2], B.q_rel[3], B.q_rel[0]);
    const q = qa.slerp(qb, a);
    const R = new THREE.Matrix3().multiplyMatrices(M_D, new THREE.Matrix3().setFromMatrix4(new THREE.Matrix4().makeRotationFromQuaternion(q)));
    return { p: pd.applyMatrix3(M_D).add(PORT), R };
  }
  frame(t) { const [k, a] = this.at(t); return a < 0.5 ? this.f[k] : this.f[k + 1]; }
  // mean of a force over the control steps in [t - w/2, t + w/2] (the thrusters pulse, so one step is on or off)
  meanForce(key, t, w) {
    let s = [0, 0, 0], n = 0;
    const get = (fr) => fr.forces[key] || (key === "drag" && fr.forces.aero) || [0, 0, 0];
    for (const fr of this.f) if (fr.t > t - w / 2 && fr.t <= t + w / 2) { const v = get(fr); s = s.map((x, i) => x + v[i]); n++; }
    return n ? s.map((x) => x / n) : get(this.frame(t));
  }
  geo(t) {
    if (this.lvlh) return this.orbitGeo(t);
    const [k, a] = this.at(t), A = this.f[k].geo, B = this.f[k + 1].geo;
    return [A[0] + (B[0] - A[0]) * a, A[1] + (B[1] - A[1]) * a, A[2] + (B[2] - A[2]) * a]; }
  // how far the ship model's nose (its origin) lies ahead of the reference point: length - ref_station, per frame
  // when the frames give it, else ref0
  noseAhead(t, ref0) {
    const [k, a] = this.at(t), A = this.f[k].ref_station, B = this.f[k + 1].ref_station;
    const ref = A === undefined || B === undefined ? ref0 : A + (B - A) * a;
    return ((this.meta.ship || {}).length || 52.1) - ref;
  }
  // latitude, longitude, heading under a circular orbit from meta.geo0, the Earth turning beneath it
  orbitGeo(t) {
    const r = THREE.MathUtils.degToRad, g = THREE.MathUtils.radToDeg;
    const [la, lo, h] = this.meta.geo0.map(r);
    const U0 = new THREE.Vector3(Math.cos(la) * Math.cos(lo), Math.cos(la) * Math.sin(lo), Math.sin(la));
    const E0 = new THREE.Vector3(-Math.sin(lo), Math.cos(lo), 0);
    const N0 = new THREE.Vector3(-Math.sin(la) * Math.cos(lo), -Math.sin(la) * Math.sin(lo), Math.cos(la));
    const A0 = N0.clone().multiplyScalar(Math.cos(h)).addScaledVector(E0, Math.sin(h));
    const th = (2 * Math.PI * t) / (this.meta.period_s || 5400), c = Math.cos(W_E * t), sn = Math.sin(W_E * t);
    const fix = (v) => new THREE.Vector3(c * v.x + sn * v.y, -sn * v.x + c * v.y, v.z);      // inertial -> Earth-fixed
    const U = fix(U0.clone().multiplyScalar(Math.cos(th)).addScaledVector(A0, Math.sin(th)));
    const A = fix(A0.clone().multiplyScalar(Math.cos(th)).addScaledVector(U0, -Math.sin(th)));
    const lat = Math.asin(U.z), lon = Math.atan2(U.y, U.x);
    const E = new THREE.Vector3(-Math.sin(lon), Math.cos(lon), 0);
    const N = new THREE.Vector3(-Math.sin(lat) * Math.cos(lon), -Math.sin(lat) * Math.sin(lon), Math.cos(lat));
    return [g(lat), g(lon), g(Math.atan2(A.dot(E), A.dot(N)))];
  }
  // share of the 10 Hz sub-steps in [t0, t1) on which channel c fires with sign s
  duty(t0, t1, c, s) {
    if (!this.f[1].jets) return 0;
    let n = 0, on = 0;
    const dt = 1.0 / (this.f[1].jets.length || 10);
    for (let k = 0; k < this.f.length; k++) {
      const fr = this.f[k], m = fr.jets.length, ts = fr.t - 1.0;
      if (fr.t < t0 || ts > t1 + 1) continue;
      for (let j = 0; j < m; j++) {
        const tj = ts + (j + 1) * dt;
        if (tj < t0 || tj >= t1) continue;
        n++;
        if (Math.sign(fr.jets[j][c]) === s) on++;
      }
    }
    return n ? on / n : 0;
  }
}

// A Starlink satellite as it leaves the stack: a flat bus under its stowed array. Body x through the thin side (the scene
// file's "length", the stacking axis), the long side along body y (its "diameter", the push axis). The short side,
// 0.42 of the long one along body z, is this viewer's assumption: the scene file gives no third dimension.
function satModel(dims) {
  const T = dims.length || 0.3, L = dims.diameter || 7.0, B = 0.42 * L;
  const g = new THREE.Group();
  for (const [tx, sy, sz, x, name] of [[0.62 * T, L, B, -0.19 * T, "silver"], [0.38 * T, 0.97 * L, 0.94 * B, 0.31 * T, "rosa"]]) {
    const geo = new THREE.BoxGeometry(tx, sz, sy);          // glTF y-up body axes: (x, y, z) -> (x, z, -y)
    geo.deleteAttribute("uv");                              // boxUV gives UVs in metres
    const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ name }));
    m.position.set(x, 0, 0);
    g.add(m);
  }
  return g;
}

function prepModel(root, mats, kind) {
  const meshes = [];
  root.updateMatrixWorld(true);
  root.traverse((o) => { if (o.isMesh) meshes.push(o); });
  for (const o of meshes) {
    const name = (o.material && o.material.name) || "";
    if (kind === "ship" && name === "steel" && o.name.includes("hull")) {
      // body axes from the glTF's (y up): (x, y, z)_gltf -> (x, -z, y)
      hullUV(o, new THREE.Matrix4().multiplyMatrices(Ci, o.matrixWorld));
    } else if (!o.geometry.attributes.uv) {
      boxUV(o);
    }
    o.material = mats.get(name);
    if (mats.textured(name)) {
      if (!o.geometry.index) {                       // tangents need an index
        const n = o.geometry.attributes.position.count;
        o.geometry.setIndex([...Array(n).keys()]);
      }
      if (!o.geometry.attributes.normal) o.geometry.computeVertexNormals();
      o.geometry.computeTangents();
    }
  }
}

// ------------------------------------------------------------------ overlays: trails, jets, guides, forces
function trailMesh(flight, color, radius) {
  const pts = flight.f.map((fr) => toW(V3(fr.pd).applyMatrix3(M_D).add(PORT)));
  const m = tube(pts, color, radius, 2.2, 0.95);
  m.userData.grow = (t) => m.userData.upTo(flight.at(t)[0]);
  return m;
}

// A glowing tube along points (three's world); userData.upTo(k) draws it up to point k.
function tube(pts, color, radius, gain, opacity, seg = 10) {
  const n = pts.length, pos = new Float32Array(n * seg * 3), idx = [];
  const up = new THREE.Vector3(0, 1, 0), tan = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3();
  for (let i = 0; i < n; i++) {
    tan.subVectors(pts[Math.min(i + 1, n - 1)], pts[Math.max(i - 1, 0)]).normalize();
    a.crossVectors(tan, Math.abs(tan.y) > 0.9 ? new THREE.Vector3(1, 0, 0) : up).normalize();
    b.crossVectors(tan, a);
    for (let j = 0; j < seg; j++) {
      const ang = (2 * Math.PI * j) / seg, v = pts[i].clone().addScaledVector(a, radius * Math.cos(ang)).addScaledVector(b, radius * Math.sin(ang));
      pos.set([v.x, v.y, v.z], 3 * (i * seg + j));
      if (i < n - 1) { const p = i * seg + j, q = i * seg + ((j + 1) % seg); idx.push(p, p + seg, q, q, p + seg, q + seg); }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setIndex(idx);
  const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(gain), transparent: true,
    opacity, depthWrite: false, toneMapped: false }));
  m.frustumCulled = false;
  m.userData.upTo = (k) => g.setDrawRange(0, Math.max(0, Math.min(k, n - 1)) * seg * 6);
  return m;
}

// A jet: a soft cone of cold gas from the nozzle, brightest at the nozzle, fading along its length.
const jetMat = new THREE.ShaderMaterial({
  uniforms: { color: { value: new THREE.Color(0.81, 0.89, 1.0).multiplyScalar(2.6) }, alpha: { value: 0.32 } },
  vertexShader: "varying float vz; void main() { vz = position.y + 0.5; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
  fragmentShader: "uniform vec3 color; uniform float alpha; varying float vz; void main() { gl_FragColor = vec4(color * alpha * pow(1.0 - vz, 1.6), 1.0); }",
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
});
function jetGroup(jets) {
  const g = new THREE.Group();
  const geo = new THREE.CylinderGeometry(1.0, 0.12, 1.0, 24, 1, true);   // y up: narrow end at -0.5 = nozzle
  for (const j of jets) {
    const m = new THREE.Mesh(geo, jetMat);
    m.userData.jet = j;
    m.matrixAutoUpdate = false;
    g.add(m);
  }
  return g;
}

const FORCE_KINDS = [["gravity", "Gravity", "#7FC8FF"], ["thrust", "Thrust", "#FFD24A"], ["rcs", "RCS thrust", "#FF9A3D"],
                     ["slosh", "Slosh", "#D19BFF"], ["drag", "Drag", "#7CFFB2"], ["contact", "Contact", "#FF5F5F"]];
const fmtF = (F) => (F >= 1e6 ? `${(F / 1e6).toFixed(2)} MN` : F >= 1e3 ? `${(F / 1e3).toFixed(F >= 1e4 ? 0 : 2)} kN` : F >= 10 ? `${F.toFixed(0)} N` :
  F >= 1 ? `${F.toFixed(1)} N` : `${(F * 1e3).toFixed(F >= 0.01 ? 0 : 1)} mN`);
function arrowMesh(color) {
  const g = new THREE.Group();
  const mk = (c, s) => {
    const m = new THREE.MeshBasicMaterial({ color: c, depthTest: false, depthWrite: false, toneMapped: false });
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(s, s, 1, 16), m);
    const head = new THREE.Mesh(new THREE.ConeGeometry(s * 3.2, 1, 20), m);
    return { shaft, head };
  };
  const out = mk(0x0b0e12, 0.34), inn = mk(color, 0.22);
  for (const p of [out, inn]) { g.add(p.shaft, p.head); }
  out.shaft.renderOrder = out.head.renderOrder = 1;
  inn.shaft.renderOrder = inn.head.renderOrder = 2;
  g.userData = { out, inn };
  return g;
}
function setArrow(g, from, dir, len, headLen) {
  const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
  const shaftLen = Math.max(len - headLen, 0.01);
  const w = num("arroww", 1);                    // thickness factor for wide views
  for (const [p, k] of [[g.userData.out, 1.15], [g.userData.inn, 1.0]]) {
    p.shaft.scale.set(w, shaftLen, w);
    p.shaft.position.copy(from).addScaledVector(dir, shaftLen / 2);
    p.shaft.quaternion.copy(q);
    p.head.scale.set(k * w, headLen * k, k * w);
    p.head.position.copy(from).addScaledVector(dir, shaftLen + headLen * k / 2);
    p.head.quaternion.copy(q);
  }
}

// Start points of the arrows of &fbd=1. n points across the hull's axis in the screen plane (towards the top of the
// screen), so the hull's outline on the screen is the band |(x - from) . n| <= hull radius. An arrow with a component
// along n starts at the band's edge on its own side and leaves the band. An arrow along the axis (or end-on) runs beside
// the band on the side with fewer arrows across the axis. Each further arrow on a side starts &fbdstep m nearer the nose,
// so no two arrows share a start point.
function fbdPlacer(from, axis, cam) {
  const view = from.clone().sub(cam.position).normalize();
  const n = view.clone().cross(axis).normalize();
  if (n.dot(new THREE.Vector3(0, 1, 0).applyQuaternion(cam.quaternion)) < 0) n.negate();
  const Rh = num("fbdr", 4.5), gap = num("fbdgap", 1.0), step = num("fbdstep", 3.0);
  const across = { "1": 0, "-1": 0 }, slot = { "1": 0, "-1": 0 };
  return { start(dir) {
    const c = dir.dot(n);
    let sg;
    if (Math.abs(c) > 0.2) { sg = Math.sign(c); across[sg]++; }
    else sg = 10 * across["1"] + slot["1"] <= 10 * across["-1"] + slot["-1"] ? 1 : -1;
    return from.clone().addScaledVector(n, sg * (Rh + gap)).addScaledVector(axis, step * slot[sg]++);
  } };
}

// ------------------------------------------------------------------ build
const state = { flights: [], ships: [], forceSets: {}, trails: [], track: null, bodies: [], near: 0.3, far: 5.0e3 };
async function build() {
  say("LOADING");
  const tex = new THREE.TextureLoader();
  const [day, cloud] = await Promise.all([tex.loadAsync("/assets/tex/earth_bm.jpg"), tex.loadAsync("/assets/tex/earth_clouds.jpg")]);
  for (const t of [day, cloud]) { t.colorSpace = t === day ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.anisotropy = 16;
    t.minFilter = THREE.LinearMipmapLinearFilter; t.wrapS = THREE.RepeatWrapping; }
  earthMat.uniforms.tDay.value = day;
  earthMat.uniforms.tCloud.value = cloud;
  const mats = new OrbitMaterials(renderer, num("tex", 2048));
  const loader = new GLTFLoader();
  const eps = [qs.get("episode"), qs.get("episode2")].filter(Boolean);
  for (const p of eps) state.flights.push(new Flight(await episode(p)));
  const LV = state.flights.length && state.flights[0].lvlh;
  const [st, sh, jets] = await Promise.all([LV ? null : loader.loadAsync("/assets/models/station.glb"), loader.loadAsync("/assets/models/ship.glb"),
                                            getJSON("/assets/models/ship_jets.json")]);
  if (st) {
    prepModel(st.scene, mats, "station");
    scene.add(st.scene);
  }
  prepModel(sh.scene, mats, "ship");
  if (LV) {
    const fl = state.flights[0], m = fl.meta, ship = m.ship || {};
    earthMat.uniforms.alt.value = (m.altitude_km || 400) * 1e3;
    state.near = 0.5; state.far = 1.0e5;
    // the model's nose (its origin) lies length - ref ahead of the reference point; ref from meta.ship.ref_station, else
    // from the first body at its release: the bay station less its distance ahead of the reference point
    let ref = ship.ref_station;
    const b0 = fl.bodies[0];
    if (ref === undefined && b0 && ship.bay_station !== undefined) {
      const ts = b0.track.map((r) => r[0]), [k] = seek(ts, b0.t_release), row = b0.track[k];
      const xb = new THREE.Vector3(1, 0, 0).applyMatrix3(fl.pose(row[0]).R);
      ref = ship.bay_station - xb.dot(new THREE.Vector3(row[2], row[3], row[1]));
    }
    state.shipRef = ref === undefined ? 22.0 : ref;
    sh.scene.position.x = fl.noseAhead(fl.t[0], state.shipRef);
    state.trailGroup = new THREE.Group();
    overlays.add(state.trailGroup);
    if (num("bodies", 1)) {
      const cols = [new THREE.Color("#4FA8FF"), new THREE.Color("#FF9A3D")];
      fl.bodies.forEach((b, i) => {
        const holder = new THREE.Group();
        holder.matrixAutoUpdate = false;
        const model = satModel(b.dimensions || {});
        prepModel(model, mats, "sat");
        holder.add(model);
        scene.add(holder);
        const ts = b.track.map((r) => r[0]);
        const body = { b, holder, ts };
        if (num("trails", 0)) {
          const k0 = seek(ts, b.t_release)[0];
          // relative to the hull (see Flight.D); the group is moved by -D(T) each frame
          const pts = b.track.slice(k0).map((r) => toW(new THREE.Vector3(r[2], r[3], r[1]).add(fl.drift(r[0]))));
          const col = cols[0].clone().lerp(cols[1], fl.bodies.length > 1 ? i / (fl.bodies.length - 1) : 0);
          body.trail = tube(pts, col, num("trailr", 1.2), 1.6, 0.8, 8);
          body.k0 = k0;
          state.trailGroup.add(body.trail);
        }
        state.bodies.push(body);
      });
    }
  }
  const colors = { dcg: "#4FA8FF", fixed: "#F2A33A" };
  state.flights.forEach((fl, i) => {
    const holder = new THREE.Group();
    holder.matrixAutoUpdate = false;
    holder.add(i === 0 ? sh.scene : sh.scene.clone(true));
    scene.add(holder);
    const jg = jetGroup(jets);
    jg.matrixAutoUpdate = false;
    if (num("jets", 1)) overlays.add(jg);
    state.ships.push({ holder, jets: jg, model: holder.children[0] });
    if (num("trails", 0) && !fl.lvlh) {
      const tr = trailMesh(fl, colors[fl.meta.key] || "#FFFFFF", 0.55);
      overlays.add(tr);
      state.trails.push(tr);
    }
  });
  if (num("forces", 0) && state.flights.length) {
    // ?fkinds=rcs,slosh picks the forces; ?fships=0 or 0,1 the ships (default the first)
    const kinds = qs.get("fkinds") ? qs.get("fkinds").split(",") : FORCE_KINDS.map((k) => k[0]);
    const ships = qs.get("fships") ? qs.get("fships").split(",").map(Number) : [0];
    for (const i of ships) {
      const set = { arrows: {}, labels: {} };
      for (const [k, name, col] of FORCE_KINDS) {
        if (!kinds.includes(k)) continue;
        const a = arrowMesh(new THREE.Color(col));
        annotations.add(a);
        const d = document.createElement("div");
        d.className = "flabel";
        d.style.cssText = `position:fixed;color:${col};font:600 ${num("labelpx", 22)}px "Barlow Semi Condensed",system-ui,sans-serif;` +
          "text-shadow:0 0 3px #000,0 0 6px #000;white-space:nowrap;transform:translate(-50%,-50%);pointer-events:none";
        if (num("labels", 1)) document.body.appendChild(d);
        set.arrows[k] = a;
        set.labels[k] = d;
      }
      const dot = new THREE.Mesh(new THREE.SphereGeometry(num("comr", 0.55), 24, 12),
        new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false, toneMapped: false }));
      dot.renderOrder = 3;
      annotations.add(dot);
      set.com = dot;
      state.forceSets[i] = set;
    }
  }
  const guides = (qs.get("guides") || "").split(",");
  if (guides.includes("cone")) {
    const L = 174.5;
    const cone = new THREE.Mesh(new THREE.ConeGeometry(L * Math.tan(THREE.MathUtils.degToRad(15)), L, 96, 1, true),
      new THREE.MeshBasicMaterial({ color: new THREE.Color("#5FE0A8"), transparent: true, opacity: num("coneop", 0.035), depthWrite: false,
        side: THREE.FrontSide, blending: qs.get("coneblend") === "normal" ? THREE.NormalBlending : THREE.AdditiveBlending, toneMapped: false }));
    cone.position.copy(toW(PORT.clone().add(new THREE.Vector3(L / 2, 0, 0))));
    cone.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), new THREE.Vector3(1, 0, 0));
    overlays.add(cone);
    const axis = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.09, 234.4, 12),
      new THREE.MeshBasicMaterial({ color: new THREE.Color("#A8F0CF").multiplyScalar(2.0), transparent: true, opacity: 0.5, depthWrite: false, toneMapped: false }));
    axis.position.copy(toW(PORT.clone().add(new THREE.Vector3(0.6 + 234.4 / 2, 0, 0))));
    axis.rotation.z = Math.PI / 2;
    overlays.add(axis);
  }
  if (guides.includes("sphere")) {
    // the keep-out sphere's equator: a thin band 200 m around the station's centre
    const band = new THREE.Mesh(new THREE.CylinderGeometry(200, 200, 0.5, 256, 1, true),
      new THREE.MeshBasicMaterial({ color: new THREE.Color("#C8D2DC"), transparent: true, opacity: 0.6, depthWrite: false,
        side: THREE.DoubleSide, toneMapped: false }));
    band.position.copy(toW(new THREE.Vector3(0, 0, -2)));
    overlays.add(band);
  }
  if (qs.get("bundle")) {
    // the ring paths of many logged flights (&bundle=<file under /assets/tracks/>), growing with the frame's trail_t
    const B = await getJSON(`/assets/tracks/${qs.get("bundle")}`);
    state.bundle = { dt: B.dt, sets: [] };
    for (const [key, col, r, hr] of [["corr", "#3F93FF", 0.32, 1.4], ["appr", "#7E6BFF", 0.5, 2.2]]) {
      for (const path of B[key] || []) {
        const pts = path.map((p) => toW(V3(p).applyMatrix3(M_D).add(PORT)));
        const tb = tube(pts, col, r, 1.4, 0.6, 6);
        const head = new THREE.Mesh(new THREE.SphereGeometry(hr, 16, 8), new THREE.MeshBasicMaterial({ color: new THREE.Color(12, 12, 12), toneMapped: false }));
        overlays.add(tb, head);
        state.bundle.sets.push({ tb, head, pts });
      }
    }
  }
  if (qs.get("track")) state.track = await getJSON(`/assets/tracks/${qs.get("track")}`);
  say("");
}

// ------------------------------------------------------------------ one frame
function poseShips(t, dt, trailT) {
  state.flights.forEach((fl, i) => {
    const { p, R } = fl.pose(t);
    const M = new THREE.Matrix4().setFromMatrix3(R).setPosition(p);
    const W = new THREE.Matrix4().multiplyMatrices(C, M).multiply(Ci);    // in three's world
    const s = state.ships[i];
    if (fl.lvlh) s.model.position.x = fl.noseAhead(t, state.shipRef);
    s.holder.matrix.copy(W);
    s.holder.matrixWorldNeedsUpdate = true;
    s.jets.matrix.copy(W);
    s.jets.matrixWorldNeedsUpdate = true;
    for (const m of s.jets.children) {
      const j = m.userData.jet, f = fl.duty(t - dt / 2, t + dt / 2, j.channel, j.sign);
      const sc = f > 0 ? 0.45 + 0.55 * Math.sqrt(f) : 1e-4;
      // jet frame in body axes (glTF y-up body): along dir, base at the nozzle, length 5 s, radius 0.5 s
      const dir = toW(V3(j.dir)).normalize(), pos = toW(V3(j.pos));
      const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
      m.matrix.compose(pos.addScaledVector(dir, 2.5 * sc), q, new THREE.Vector3(0.5 * sc, 5.0 * sc, 0.5 * sc));
      m.visible = f > 0;
    }
  });
  for (const tr of state.trails) tr.userData.grow(t);
  if (state.trailGroup) state.trailGroup.position.copy(toW(state.flights[0].drift(t).negate()));
  for (const bd of state.bodies) {
    const [k, a] = seek(bd.ts, t), A = bd.b.track[k], B = bd.b.track[k + 1];
    const p = new THREE.Vector3(A[2], A[3], A[1]).lerp(new THREE.Vector3(B[2], B[3], B[1]), a);   // (along, cross, radial)
    const q = new THREE.Quaternion(A[5], A[6], A[7], A[4]).slerp(new THREE.Quaternion(B[5], B[6], B[7], B[4]), a);
    const M = new THREE.Matrix4().makeRotationFromQuaternion(q).setPosition(p);
    bd.holder.matrix.copy(new THREE.Matrix4().multiplyMatrices(C, M).multiply(Ci));
    bd.holder.matrixWorldNeedsUpdate = true;
    bd.holder.visible = t >= bd.b.t_release;      // in the bay until then
    bd.p = p;
    if (bd.trail) bd.trail.userData.upTo(t < bd.b.t_release ? 0 : k - bd.k0 + 1);
  }
  if (state.bundle && trailT !== undefined) {
    for (const b of state.bundle.sets) {
      const k = Math.floor(trailT / state.bundle.dt);
      b.tb.userData.upTo(k);
      b.head.visible = k < b.pts.length - 1;
      b.head.position.copy(b.pts[Math.min(Math.max(k, 0), b.pts.length - 1)]);
    }
  }
  camera.updateMatrixWorld();
  const toScreen = (w) => { const v = w.clone().project(camera);
    return [(v.x * 0.5 + 0.5) * window.innerWidth, (-v.y * 0.5 + 0.5) * window.innerHeight]; };
  // ring positions on screen, for figure annotations
  window.__screen = Object.fromEntries(state.flights.map((fl) => [fl.meta.key || "ship", toScreen(toW(fl.pose(t).p))]));
  for (const bd of state.bodies) window.__screen[bd.b.name] = toScreen(toW(bd.p));
  const lab = {};
  for (const [i, set] of Object.entries(state.forceSets)) {
    const fl = state.flights[+i], fr = fl.frame(t), { p, R } = fl.pose(t);
    const from = toW(V3(fr.com || [0, 0, 0]).applyMatrix3(R).add(p));
    set.com.position.copy(from);
    const fbd = num("fbd", 0) ? fbdPlacer(from, toW(V3([1, 0, 0]).applyMatrix3(R)).normalize(), camera) : null;
    // length: log (default), 3 m at 1 N and forcescale m more per decade; or ?forcelin=<m per kN>
    const k = num("forcescale", 3.0), L0 = num("forcemin", 3.0), lin = num("forcelin", 0);
    for (const [key, name] of FORCE_KINDS) {
      const a = set.arrows[key], d = set.labels[key];
      if (!a) continue;
      const F = V3(fl.meanForce(key, t, num("fwin", 10))).applyMatrix3(fl.toR);   // mean over fwin s, into render axes
      const mag = F.length(), on = mag > num("fmin", 0.05);
      a.visible = on;
      d.style.display = on ? "" : "none";
      if (!on) continue;
      const len = lin ? Math.max(lin * mag / 1000, 0.5) : L0 + k * Math.max(Math.log10(mag), -0.5);   // below 1 N: a short stub
      const dir = toW(F.clone().normalize());
      const start = fbd ? fbd.start(dir) : from;
      setArrow(a, start, dir, len, Math.min(num("headmax", 1.6), 0.35 * len));
      const tip = toScreen(start.clone().addScaledVector(dir, len)), base = toScreen(start);
      d.textContent = `${name} ${fmtF(mag)}`;
      d.style.left = "0px";
      d.style.top = "0px";
      const { width: w, height: h } = d.getBoundingClientRect();
      // beyond the tip along the arrow on screen, clear of the head
      let ux = tip[0] - base[0], uy = tip[1] - base[1];
      const ul = Math.hypot(ux, uy) || 1;
      ux /= ul; uy /= ul;
      const off = 0.5 * w * Math.abs(ux) + 0.5 * h * Math.abs(uy) + 8;
      lab[`${fl.meta.key}.${key}`] = { x: tip[0] + ux * off, y: tip[1] + uy * off, w, h, d, text: d.textContent, F: mag,
                                       from: base, tip };
    }
  }
  // push overlapping labels apart (and off the centre-of-mass dot)
  const L = Object.values(lab);
  for (let it = 0; it < 60; it++) {
    let moved = false;
    for (let a = 0; a < L.length; a++) for (let b = a + 1; b < L.length; b++) {
      const A = L[a], B = L[b];
      const ox = (A.w + B.w) / 2 + 6 - Math.abs(A.x - B.x), oy = (A.h + B.h) / 2 + 4 - Math.abs(A.y - B.y);
      if (ox > 0 && oy > 0) {
        const sy = A.y <= B.y ? -1 : 1;
        A.y += sy * oy / 2; B.y -= sy * oy / 2;
        moved = true;
      }
    }
    if (!moved) break;
  }
  for (const l of L) { l.d.style.left = `${l.x}px`; l.d.style.top = `${l.y}px`; delete l.d; }
  window.__labels = lab;
}

function setCamera(c) {
  const eye = V3(c.eye), at = V3(c.at), up = V3(c.up || [0, 0, 1]);
  camera.position.copy(toW(eye));
  camera.up.copy(toW(up));
  camera.lookAt(toW(at));
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.setFocalLength(c.lens || 35);
  camera.near = state.near;
  camera.far = state.far;
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  camera.fStop = c.fstop || Infinity;
  camera.focusDistance = c.focus || 25;
  camera.apertureBlades = 0;
}

let hq = null;
async function renderFrame(spec) {
  window.__done = false;
  let c;
  if (typeof spec === "number" && state.track) c = state.track.frames[spec - 1];
  else c = { t: num("t", 600), eye: vec("eye", [80, -60, 20]), at: vec("at", [20, 0, -2]), up: vec("up", [0, 0, 1]),
             lens: num("lens", 35), fstop: num("fstop", 0), focus: num("focus", 25), dt: num("dt", 1.0), ...(spec || {}) };
  const t = c.t;
  setCamera(c);
  const fl0 = state.flights[0];
  if (fl0) setGeo(...fl0.geo(t)); else setGeo(51.6, 0, 60);
  poseShips(t, c.dt || 1.0, c.trail_t);
  scene.updateMatrixWorld(true);
  overlays.updateMatrixWorld(true);
  let stats = {};
  if (HQ) {
    updateEnvironment();
    if (!hq) {
      const { HQRenderer } = await import("./hq_render.js");
      hq = new HQRenderer(renderer, { textureSize: num("tex", 2048), exposure: num("exposure", 1.0), denoise: num("denoise", 0),
                                      contrast: num("contrast", 1.12), display: num("tonefix", 0) });
      hq.tiles = num("tiles", 0);
    }
    stats = await hq.render({ scene, camera, samples: HQ, background: drawEarth, overlays, annotations,
      onProgress: (s, n) => say(`${Math.round(s)} / ${n}`) });
    say("");
  } else {
    scene.environment = null;
    const hemi = scene.getObjectByName("__hemi") || (() => { const h = new THREE.HemisphereLight(0x000000, 0x8db6ea, 1.2); h.name = "__hemi"; scene.add(h); return h; })();
    hemi.visible = true;
    renderer.autoClear = false;
    renderer.setRenderTarget(null);
    renderer.clear();
    drawEarth(renderer, camera, null);
    renderer.clearDepth();
    renderer.render(scene, camera);
    renderer.render(overlays, camera);
    renderer.clearDepth();
    renderer.render(annotations, camera);
    renderer.autoClear = true;
  }
  window.__stats = stats;
  window.__done = true;
  return stats;
}

window.__renderFrame = renderFrame;
// The finished frame as a PNG data URL, read from the canvas in the page with the force labels drawn on it (a page
// screenshot reads the canvas through the compositor, which lost the context after long 3200 x 1800 frames).
window.__grab = () => {
  const src = renderer.domElement, c = document.createElement("canvas");
  c.width = src.width; c.height = src.height;
  const g = c.getContext("2d");
  g.drawImage(src, 0, 0);
  for (const d of document.querySelectorAll(".flabel")) {
    if (d.style.display === "none" || !d.isConnected) continue;
    const cs = getComputedStyle(d);
    g.font = cs.font;
    g.textAlign = "center";
    g.textBaseline = "middle";
    const x = parseFloat(d.style.left), y = parseFloat(d.style.top);
    g.lineJoin = "round";
    g.lineWidth = 5;
    g.strokeStyle = "rgba(0,0,0,0.85)";
    g.strokeText(d.textContent, x, y);
    g.fillStyle = cs.color;
    g.fillText(d.textContent, x, y);
  }
  return c.toDataURL("image/png");
};
build().then(() => renderFrame(qs.has("f") ? Number(qs.get("f")) : undefined)).catch((e) => {
  say(`ERROR ${e.message}`); console.log(e.stack); window.__err = String(e); window.__done = true; });
