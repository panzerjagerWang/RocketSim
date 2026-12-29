// RocketSim webcast viewer: replays a recorded episode the way launch webcasts
// show a flight — tracking and onboard cameras, a plume that grows with the
// ratio of nozzle exit pressure to ambient pressure (shock diamonds near the
// ground, a wide plume in near-vacuum), sky and Earth seen from altitude,
// the exhaust trail, stage and fairing separation, and a telemetry overlay
// with the mission timeline.
//
//   /viewer?episode=<saved scene>&t=<s>&cam=track|onboard|engine|deck|rocket|chase|wide|ground|lander&speed=5&clean=1&pause=1
//           &sun=<sun elevation, deg; below 0: twilight or night>&fov=<ground camera, deg>
//           &gpos=<ground camera east,north km>&soot=<0-1>&ref=<telemetry json>
//           &moon=<elevation deg>,<illuminated fraction>&camera=clean (no camera artefacts)
//           &az=,&el=,&ch= (lander camera: azimuth and elevation in deg, height in m)
//           &after=<s> (effects that long past the end: the dust settled)
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { buildSurface } from "./surface.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { ShaderPass } from "three/addons/postprocessing/ShaderPass.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";

const $ = (id) => document.getElementById(id);
const qs = new URLSearchParams(location.search);
// ?tex=assets: Earth maps from /assets/tex/planets/ (ROCKETSIM_ASSETS of the server, e.g. Solar System Scope,
// CC BY 4.0) instead of the three.js example maps.
const TEX = qs.get("tex") === "assets" ? "/assets/tex/" : "https://cdn.jsdelivr.net/gh/mrdoob/three.js@r160/examples/textures/";
// Opt-in options for renders and figures: ?render=1 draws only when window.__frame(t) is called (frame by frame
// for an encoder); ?steel=1 stainless hulls with heat tiles on the top stage; ?nologo=1, ?nopay=1 (payload inside
// the ship), ?title=, ?sub=, ?mission=, ?phys=0; ?forces=1 the forces on the vehicle as labelled arrows.
const RENDER = !!qs.get("render"), STEEL = !!qs.get("steel"), PLUME_K = Number(qs.get("plumek") || 1);
// Stainless hull (?steel=1): bright satin steel with a circumferential weld every
// 1.83 m ring and faint vertical rolling streaks; heat tiles in staggered rows.
function steelTexture(len) {
  const c = document.createElement("canvas"); c.width = 256; c.height = 2048;
  const x = c.getContext("2d");
  x.fillStyle = "#ffffff"; x.fillRect(0, 0, 256, 2048);
  let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < 520; i++) {
    const u = rnd() * 256, w = 0.5 + rnd() * 1.5, a = 0.025 + rnd() * 0.05;
    x.fillStyle = rnd() < 0.5 ? `rgba(0,0,0,${a})` : `rgba(255,255,255,${a})`;
    x.fillRect(u, 0, w, 2048);
  }
  for (let k = 1; k * 1.83 < len; k++) {
    const y = 2048 * (1 - (k * 1.83) / len);
    x.fillStyle = "rgba(40,40,44,0.35)"; x.fillRect(0, y - 1.5, 256, 2);
    x.fillStyle = "rgba(255,255,255,0.25)"; x.fillRect(0, y + 0.5, 256, 1);
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = THREE.RepeatWrapping; t.anisotropy = 8;
  return t;
}
function tileTexture() {
  const c = document.createElement("canvas"); c.width = 256; c.height = 256;
  const x = c.getContext("2d");
  x.fillStyle = "#ffffff"; x.fillRect(0, 0, 256, 256);
  x.strokeStyle = "rgba(0,0,0,0.55)"; x.lineWidth = 2;
  for (let r = 0; r < 8; r++) for (let q = 0; q < 8; q++) {
    const off = r % 2 ? 16 : 0;
    x.strokeRect(q * 32 + off + 1, r * 32 + 1, 30, 30);
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(12, 60);
  return t;
}
const toThree = (p) => new THREE.Vector3(p[0], p[2], -p[1]);          // ENU -> three (y up)
const Q_ENU = new THREE.Quaternion().setFromRotationMatrix(
  new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1));
const quatOf = (q) => Q_ENU.clone().multiply(new THREE.Quaternion(q[1], q[2], q[3], q[0]));
const clamp = (x, a, b) => Math.min(Math.max(x, a), b);
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const pad2 = (n) => String(Math.floor(n)).padStart(2, "0");

// Logarithmic depth for the custom shaders (the scene spans centimetres to
// thousands of kilometres).
const VH = "#include <common>\n#include <logdepthbuf_pars_vertex>\n";
const VT = "\n#include <logdepthbuf_vertex>\n";            // #include must start a line
const FH = "#include <common>\n#include <logdepthbuf_pars_fragment>\n";
const FT = "\n#include <logdepthbuf_fragment>\n";
const NOISE = `
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float vnoise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
float fbm(vec2 p) { float s = 0.0, a = 0.5; for (int k = 0; k < 5; k++) { s += a * vnoise(p); p *= 2.03; a *= 0.5; } return s; }`;

// ------------------------------------------------------------------ setup
const renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
// Tone curve of the video camera (tonePass below): the filmic shoulder applied to
// each colour channel on its own, as a camera's knee and clip act on its R, G and B
// signals. A saturated colour keeps its saturation (or turns toward yellow as red
// clips first: the sky around a low sun, IMAP launch angle), where three's ACES
// first mixes the channels (its RRT/ODT saturation matrices) and rolls bright
// colours to white. Greys come out the same either way. Before the curve, the
// camera's colour matrix: x1.15 saturation about the luminance in linear light (a
// broadcast camera's matrix setting; it drives the blue of a low sun's orange light
// to zero, as in the IMAP frames). ?tone=aces: three's ACES.
const TONE_ACES = qs.get("tone") === "aces";
renderer.toneMapping = TONE_ACES ? THREE.ACESFilmicToneMapping : THREE.NoToneMapping;
renderer.toneMappingExposure = 1.0;
renderer.outputColorSpace = THREE.SRGBColorSpace;
$("view").appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, 1, 0.05, 2e9);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.6, 0.5, 1.6);
// Each mip's separable Gaussian has sigma = its kernel radius and stops there, at
// 0.6 of its peak: a box. Around a flame far over the exposure the coarse mips drew
// it as a square a third of the frame wide. Sigma = radius / 3 lets every kernel fall
// to 1 % at its edge: a round glare (and the IMAP frame within 0.16 EV rms, against
// 0.19 with the boxes).
for (const m of bloom.separableBlurMaterials) {
  const R = m.defines.KERNEL_RADIUS, s = R / 3;
  m.uniforms.gaussianCoefficients.value = Array.from({ length: R }, (_, i) => Math.exp(-0.5 * i * i / (s * s)));
}
// The glare's threshold rises and its strength falls with the plume's overexposure
// (k = PLUME_EXPO above 1, set per frame): a night flame ten times over its exposure
// keeps the glow it has by day instead of one ten times stronger, which filled a
// third of the frame and lit the dark sky 1.7 EV above the CRS-25 feed at T+1:39
// By day and against the sun (k = 1) unchanged.
const BLOOM_T = bloom.threshold, BLOOM_S = bloom.strength;
composer.addPass(bloom);
const tonePass = new ShaderPass({
  uniforms: { tDiffuse: { value: null } },
  vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
  fragmentShader: `uniform sampler2D tDiffuse; varying vec2 vUv;
    // The RRT+ODT fit of three's ACES (same exposure scale, same grey scale), per channel.
    vec3 curve(vec3 x) { return (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.4329510) + 0.238081); }
    void main() { vec4 c = texture2D(tDiffuse, vUv);
      float L = dot(c.rgb, vec3(0.2126, 0.7152, 0.0722));
      vec3 m = L + 1.15 * (c.rgb - L);                                  // the camera matrix
      gl_FragColor = vec4(clamp(curve(max(m, 0.0) / 0.6), 0.0, 1.0), c.a); }`,
});
tonePass.enabled = !TONE_ACES;
composer.addPass(tonePass);
composer.addPass(new OutputPass());
// The webcast camera itself (?camera=clean turns it off), on the final sRGB image:
// shot noise growing with the signal; the lens's vignetting and lateral colour
// at the edges; the video's 4:2:0 chroma (one colour per 2x2 pixels, blocky in
// 8x8 macroblocks at broadcast bitrates); and the rolling shutter (rows read out
// over ~1/60 s, skewing the frame while the camera turns). (No vertical smear:
// broadcast cameras have CMOS sensors; a CCD's smear is a thin full-height
// streak, and the old few-row version drew the sun as a tall rectangle.)
const CAMERA_FX = qs.get("camera") !== "clean";
const cameraPass = new ShaderPass({
  uniforms: { tDiffuse: { value: null }, uRes: { value: new THREE.Vector2(1, 1) }, uTime: { value: 0 }, uSkew: { value: 0 }, uFish: { value: 0 } },
  vertexShader: "varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
  fragmentShader: `uniform sampler2D tDiffuse; uniform vec2 uRes; uniform float uTime, uSkew, uFish; varying vec2 vUv;
    float h21(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
    vec3 toYUV(vec3 c) { return vec3(dot(c, vec3(0.299, 0.587, 0.114)), dot(c, vec3(-0.169, -0.331, 0.5)), dot(c, vec3(0.5, -0.419, -0.081))); }
    vec3 toRGB(vec3 y) { return vec3(y.x + 1.402 * y.z, y.x - 0.344 * y.y - 0.714 * y.z, y.x + 1.772 * y.y); }
    void main() {
      vec2 uv = vUv;
      uv.x += uSkew * (0.5 - uv.y);                                   // rolling shutter (top row read first)
      if (uFish > 0.0) {                    // fisheye (rocket cam): barrel distortion, dark beyond the image circle
        vec2 q2 = (uv - 0.5) * vec2(uRes.x / uRes.y, 1.0);
        float rq = dot(q2, q2);
        uv = 0.5 + (uv - 0.5) * (1.0 + uFish * rq) / (1.0 + 0.45 * uFish);
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0); return; }
      }
      vec2 d = uv - 0.5;
      float r2 = dot(d, d);
      vec3 c;                                                          // lateral colour: red out, blue in
      c.r = texture2D(tDiffuse, 0.5 + d * (1.0 + 0.004 * r2)).r;
      c.g = texture2D(tDiffuse, uv).g;
      c.b = texture2D(tDiffuse, 0.5 + d * (1.0 - 0.004 * r2)).b;
      // 4:2:0 chroma: the colour of the 2x2 cell, quantised a little harder across 8x8 blocks.
      vec2 px = uv * uRes;
      vec2 cell = (floor(px / 2.0) * 2.0 + 1.0) / uRes;
      vec3 yc = toYUV(c), yb = toYUV(texture2D(tDiffuse, cell).rgb);
      vec2 blk = floor(px / 8.0);
      float q = 1.0 / 64.0 * (1.0 + 0.5 * h21(blk));
      yc.yz = floor(yb.yz / q + 0.5) * q;
      c = toRGB(yc);
      c *= 1.0 - 0.22 * r2 * 2.0;                                      // vignetting
      float L = dot(c, vec3(0.299, 0.587, 0.114));
      c += (h21(px + fract(uTime) * 917.0) - 0.5) * 0.035 * (0.25 + sqrt(max(L, 0.0)));   // shot noise
      gl_FragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
    }`,
});
cameraPass.enabled = CAMERA_FX;
composer.addPass(cameraPass);
let camYawPrev = null;
function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h);
  composer.setSize(w, h);
  if (typeof cameraPass !== "undefined") cameraPass.uniforms.uRes.value.set(w * renderer.getPixelRatio(), h * renderer.getPixelRatio());
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();

const world = new THREE.Group();          // everything fixed to the ground (floating origin)
scene.add(world);
// Sun from the south-west, behind the usual camera positions, at the elevation
// ?sun=<deg> (default 27: morning). Below the horizon (a twilight or night
// launch) the ground lies in the Earth's shadow while the vehicle climbs into
// sunlight above H_SHADOW = R (sec(depression) - 1): its trail and the hugely
// expanded exhaust of the upper stage light up against a dark sky.
const SUN_EL = THREE.MathUtils.degToRad(Number(qs.get("sun") ?? 27));
// ?sunaz=<deg from north, clockwise> places the sun (default 203: south-south-west,
// behind the usual cameras); a dawn launch from Florida has it in the east (IMAP).
const SUN_AZ = THREE.MathUtils.degToRad(Number(qs.get("sunaz") ?? 203));
const sunDir = new THREE.Vector3(Math.sin(SUN_AZ) * Math.cos(SUN_EL), Math.sin(SUN_EL), -Math.cos(SUN_AZ) * Math.cos(SUN_EL)).normalize();
// Sunlight through the air at the sun's elevation h, for R/G/B at 610/550/465 nm,
// relative to a sun 27 deg up (the camera's white balance takes out the milder
// warmth of a higher sun by day):
// - Rayleigh: optical depth 0.0088 lambda^-4.05 (lambda in um), air mass of
//   Kasten & Young (1989);
// - aerosol: depth ?aod= at 550 nm (default 0.2, a humid coastal morning), Angstrom
//   exponent 1.3, in a layer of 1.2 km scale height (its air mass from the Chapman
//   function: ~18 at 3 deg, against ~15 for the whole air);
// - ozone, Chappuis band: 0.040/0.027/0.005 for 300 DU, its layer near 22 km.
// A sun 3 deg up comes out (1, 0.48, 0.07): the gold of SpaceX's IMAP dawn launch
// shot (1, 0.52, 0 in its linear RGB).
const AOD = Number(qs.get("aod") ?? 0.2);
const chapman = (h, H) => { const x = 6.371e6 / H, y = Math.sqrt(x / 2) * Math.sin(Math.max(h, 0));
  return Math.sqrt(x / 2) * 2 / (y + Math.sqrt(y * y + 4 / Math.PI)); };   // sqrt(pi x/2) erfcx(y), erfcx bounded
const SUN_COLOR = (() => {
  const air = (h) => { const hd = THREE.MathUtils.radToDeg(h); return 1 / (Math.sin(h) + 0.50572 * Math.pow(hd + 6.07995, -1.6364)); };
  const mO3 = (h) => 1 / Math.sqrt(1 - Math.pow(6371 / 6393 * Math.cos(h), 2));
  const O3 = [0.040, 0.027, 0.005];
  const tau = (h) => [0.61, 0.55, 0.465].map((l, i) => 0.0088 * Math.pow(l, -4.05) * air(h)
    + AOD * Math.pow(l / 0.55, -1.3) * chapman(h, 1200) + O3[i] * mO3(h));
  const t = tau(Math.max(SUN_EL, 0)), t27 = tau(THREE.MathUtils.degToRad(27));
  const c = t.map((v, i) => Math.min(Math.exp(-(v - t27[i])), 1.2));
  return new THREE.Color(c[0], c[1], c[2]);
})();
// Share of the sunbeam the aerosol scatters on its way in: the strength of the
// solar aureole, the sky within ~15 deg of the sun (~0.36 at 27 deg, ~0.97 at 3 deg).
const SUN_AUREOLE = 1 - Math.exp(-AOD * chapman(Math.max(SUN_EL, 0), 1200));
const R_SHADOW = 6.371e6;
const H_SHADOW = SUN_EL >= 0 ? -1e9 : R_SHADOW * (1 / Math.cos(SUN_EL) - 1);
const sunlit = (h) => (SUN_EL >= 0 ? 1 : smooth(H_SHADOW - 4000, H_SHADOW + 6000, h));
// Daylight of the sky seen from altitude h (the horizon dips, so the sun rises
// for a climbing camera): 1 by day, 0 once the sun is ~7 deg below its horizon.
const dayAt = (h) => smooth(-0.12, 0.06, Math.sin(SUN_EL + Math.acos(R_SHADOW / (R_SHADOW + Math.max(h, 0)))));
const twilightAt = (h) => { const s = Math.sin(SUN_EL + Math.acos(R_SHADOW / (R_SHADOW + Math.max(h, 0))));
  return (1 - smooth(-0.12, 0.06, s)) * smooth(-0.32, -0.04, s); };
const sun = new THREE.DirectionalLight(new THREE.Color(0xfff4e0).multiply(SUN_COLOR), 2.4);
scene.add(sun, sun.target);
const hemi = new THREE.HemisphereLight(0xbfd8ff, 0x3a3428, 0.55);
scene.add(hemi);
// Light of the flame on the pad, hull and clouds (dominant at night), and the
// pad's floodlights after dark.
const flameLight = new THREE.PointLight(0xffb060, 0, 900, 2);
scene.add(flameLight);
// Moonlight (?moon=<elevation deg>,<illuminated fraction>): bluish, from the side
// of the sky opposite the sun as much as the moon is full. The night is drawn
// ~50x darker than the day (the adaptation of the eye or a night camera, not
// the physical 1e-8), and a full moon at that scale lights ~0.03 of the sun.
const MOON = (qs.get("moon") || "").split(",").map(Number);
const MOON_EL = THREE.MathUtils.degToRad(MOON[0] || 0), MOON_ILL = MOON.length > 1 ? clamp(MOON[1], 0, 1) : 1;
const moonDir = new THREE.Vector3(-sunDir.x, 0, -sunDir.z).normalize().lerp(new THREE.Vector3(sunDir.x, 0, sunDir.z).normalize(), 1 - MOON_ILL)
  .normalize().multiplyScalar(Math.cos(MOON_EL)).add(new THREE.Vector3(0, Math.sin(MOON_EL), 0)).normalize();
const MOON_I = qs.get("moon") ? 2.4 * 0.03 * MOON_ILL * smooth(-0.03, 0.09, Math.sin(MOON_EL)) : 0;
const moon = new THREE.DirectionalLight(0xc8d4ff, 0);
scene.add(moon, moon.target);
// Lens ghosts: a bright flame in the frame reflects between the lens elements
// into faint coloured discs on the line from it through the centre of the image
// (the violet ghost above the plume at T+0:39 in the CRS-25 webcast). Washed out
// by day; drawn in screen space just in front of the camera.
const GHOST_TEX = (() => {
  const c = document.createElement("canvas"); c.width = c.height = 128;
  const x = c.getContext("2d"), gr = x.createRadialGradient(64, 64, 0, 64, 64, 64);
  gr.addColorStop(0, "rgba(255,255,255,0.55)"); gr.addColorStop(0.7, "rgba(255,255,255,0.35)");
  gr.addColorStop(0.92, "rgba(255,255,255,0.45)"); gr.addColorStop(1, "rgba(255,255,255,0)");
  x.fillStyle = gr; x.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
})();
const ghosts = [[-1.1, 0.13, 0x8a6cff], [-0.5, 0.05, 0x6cffb0], [0.4, 0.035, 0xffb46c]].map(([k, size, col]) => {
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: GHOST_TEX, color: col, transparent: true, opacity: 0,
    depthTest: false, depthWrite: false, blending: THREE.AdditiveBlending, fog: false }));
  s.userData = { k, size };
  s.renderOrder = 999;
  s.frustumCulled = false;
  scene.add(s);
  return s;
});
function updateGhosts(src, strength) {
  const ndc = src.clone().project(camera);
  const vis = strength > 0.01 && ndc.z < 1 && Math.abs(ndc.x) < 1.05 && Math.abs(ndc.y) < 1.05;
  const h = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);        // frame height at 1 m
  for (const g of ghosts) {
    g.visible = vis;
    if (!vis) continue;
    const dir = new THREE.Vector3(ndc.x * g.userData.k, ndc.y * g.userData.k, 0.5).unproject(camera).sub(camera.position).normalize();
    g.position.copy(camera.position).addScaledVector(dir, 2.0);
    g.scale.setScalar(2.0 * h * g.userData.size);
    g.material.opacity = 0.1 * strength;
  }
}
// Soft studio reflections for the metal parts (stainless hulls, nozzles).
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
// Low-level haze (visibility a few tens of km at the coast), thinning with the
// camera's altitude; the vehicle itself is exempt (its line of sight leaves
// the dense air), the ground, pad and ship fade into it.
const FOG = new THREE.FogExp2(new THREE.Color(0.66, 0.74, 0.86), 0);
const FOG_D = { earth: 3.6e-5, mars: 1.5e-5, titan: 6e-5, venus: 6e-5 };

const texLoader = new THREE.TextureLoader();
texLoader.setCrossOrigin("anonymous");

// ------------------------------------------------------------------- sky
const SKY = { earth: 0, vacuum: 1, mars: 2, titan: 3, venus: 3 };
const skyMat = new THREE.ShaderMaterial({
  side: THREE.BackSide, depthWrite: false, depthTest: false,
  uniforms: { uSun: { value: sunDir }, uUp: { value: new THREE.Vector3(0, 1, 0) }, uAlt: { value: 0 }, uSunC: { value: SUN_COLOR },
              uR: { value: 6.371e6 }, uKind: { value: 0 }, uDay: { value: 1 }, uTw: { value: 0 }, uExpo: { value: 1 },
              uAur: { value: SUN_AUREOLE },
              // The haze's colour at the horizon and the zenith (Venus; Titan's is set in buildPlanet).
              uHor: { value: new THREE.Vector3(0.80, 0.55, 0.22) }, uZen: { value: new THREE.Vector3(0.55, 0.36, 0.14) } },
  vertexShader: VH + `varying vec3 vDir; void main() { vDir = normalize(position);
    vec4 mv = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * mv;` + VT + `}`,
  fragmentShader: FH + `uniform vec3 uSun, uUp, uSunC, uHor, uZen; uniform float uAlt, uR, uDay, uTw, uExpo, uAur; uniform int uKind; varying vec3 vDir;
    void main() {` + FT + `
      vec3 d = normalize(vDir);
      float dip = acos(clamp(uR / (uR + max(uAlt, 0.0)), 0.0, 1.0));     // horizon depression
      float e = asin(clamp(dot(d, uUp), -1.0, 1.0)) + dip;                 // elevation above the true horizon
      float cs = max(dot(d, uSun), 0.0);
      vec3 col;
      if (uKind == 0) {
        float hi = smoothstep(0.0, 1.0, uAlt / 42000.0), hi2 = smoothstep(15000.0, 90000.0, uAlt);
        vec3 zen = mix(vec3(0.10, 0.27, 0.62), vec3(0.0, 0.0, 0.012), hi);
        vec3 hor = mix(vec3(0.62, 0.74, 0.90), vec3(0.20, 0.42, 0.92), hi2);
        float band = mix(0.35, 0.035, hi2);                                 // thinning bright band at the limb
        col = mix(hor, zen, smoothstep(0.0, band, max(e, 0.0)) * 0.85 + 0.15 * clamp(e / 1.2, 0.0, 1.0));
        col *= mix(1.0, 0.25 + 0.75 * exp(-max(e, 0.0) * 18.0), hi2);
        col += vec3(1.0, 0.85, 0.6) * uSunC * pow(cs, 60.0) * mix(0.55, 0.12, hi);   // forward scattering
        // A low sun: the reddened light it scatters over its half of the sky (aerosol
        // scattering is nearly grey: the light keeps the colour of the beam).
        float low = 1.0 - smoothstep(0.0, 0.35, uSun.y);
        vec3 hue = uSunC / max(max(uSunC.r, uSunC.g), 1e-3);
        // (Toward a low sun even the Rayleigh light has come the long way: little blue left.)
        col = mix(col, col * 0.06 + hue * 1.05, low * pow(cs, 1.5) * (1.0 - hi));
        // The solar aureole: the aerosol's forward-scattering peak, radiance ~ theta^-2
        // outside ~1 deg. Scale: a continental aerosol phase function is ~18 at 5 deg
        // and ~0.4 at 90 deg, so with an optical depth of 0.2 the sky 5 deg from the
        // sun is ~20 times the sky 90 deg away (~100 times at 2 deg); and the disk.
        float th2 = 2.0 * (1.0 - cs);                                       // theta^2
        col += hue * uAur * 0.15 / (th2 + 3.0e-4) * (1.0 - hi);
        col += hue * 30.0 * smoothstep(0.99996, 0.99999, cs);
        // Below the horizon: haze over the distant ground low down, dark from high up.
        if (e < 0.0) col = mix(hor * 0.92, vec3(0.05, 0.08, 0.12), clamp(-e * 6.0, 0.0, 1.0) * hi2);
        // After sunset: a dark sky, with the twilight glow over the horizon under
        // the sun (orange low down, deep blue above) while the sun is < ~18 deg down.
        vec2 dh = normalize(d.xz + 1e-6), sh = normalize(uSun.xz + 1e-6);
        float az = max(dot(dh, sh), 0.0), eu = max(e, 0.0);
        vec3 night = mix(vec3(0.010, 0.015, 0.035), vec3(0.002, 0.003, 0.008), clamp(e * 2.0, 0.0, 1.0));
        vec3 glow = vec3(1.0, 0.42, 0.14) * exp(-eu * 9.0) * (0.15 + 0.85 * pow(az, 3.0)) * 0.55
                  + vec3(0.03, 0.07, 0.20) * exp(-eu * 1.5) * (0.5 + 0.5 * az);
        col = mix(night + uTw * glow, col, uDay) * uExpo;
      } else if (uKind == 2) {                                                // Mars: butterscotch, blue near the sun
        // Near the horizon r/g ~1.3, b/g ~0.45 as Viking 1 and Curiosity raw colour record it.
        vec3 hor = vec3(0.80, 0.61, 0.28), zen = vec3(0.56, 0.42, 0.20);
        col = mix(hor, zen, clamp(e * 2.0, 0.0, 1.0)) * mix(1.0, 0.1, smoothstep(10000.0, 60000.0, uAlt));
        col = mix(col, vec3(0.45, 0.55, 0.75), pow(cs, 30.0) * 0.6);
      } else if (uKind == 3) {                                                // Titan / Venus haze
        col = mix(uHor, uZen, clamp(e * 1.5, 0.0, 1.0)) * mix(1.0, 0.2, smoothstep(100000.0, 400000.0, uAlt));
        col *= 0.75 + 0.5 * pow(cs, 2.0);                                   // the overcast is brightest toward the sun
      } else {
        col = vec3(0.0);
      }
      // Sun disk (Earth's above); none through the cloud deck of Venus or the haze of Titan.
      if (uKind != 0 && uKind != 3) col += vec3(1.0, 0.97, 0.9) * smoothstep(0.99996, 0.99999, cs) * 30.0;
      gl_FragColor = vec4(col, 1.0);
    }`,
});
const sky = new THREE.Mesh(new THREE.SphereGeometry(1000, 48, 24), skyMat);
sky.renderOrder = -10;
scene.add(sky);
const starGeo = new THREE.BufferGeometry();
{
  const n = 2500, p = new Float32Array(n * 3), s = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const u = Math.random() * 2 - 1, a = Math.random() * Math.PI * 2, r = Math.sqrt(1 - u * u);
    p.set([900 * r * Math.cos(a), 900 * u, 900 * r * Math.sin(a)], i * 3);
    s[i] = Math.pow(Math.random(), 6) * 2.5 + 0.6;
  }
  starGeo.setAttribute("position", new THREE.BufferAttribute(p, 3));
  starGeo.setAttribute("aSize", new THREE.BufferAttribute(s, 1));
}
const starMat = new THREE.ShaderMaterial({
  // Drawn first with the sky (not in the transparent pass), so ground and bodies hide them.
  transparent: false, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending,
  uniforms: { uOpacity: { value: 0 } },
  vertexShader: VH + `attribute float aSize; void main() { vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv; gl_PointSize = aSize;` + VT + `}`,
  fragmentShader: FH + `uniform float uOpacity; void main() {` + FT + `
    float r = length(gl_PointCoord - 0.5); if (r > 0.5) discard; gl_FragColor = vec4(vec3(1.0), uOpacity * (1.0 - 2.0 * r)); }`,
});
const stars = new THREE.Points(starGeo, starMat);
stars.renderOrder = -9;
scene.add(stars);

// --------------------------------------------------------------- planet
// A sphere built in the site's ENU frame (the ground below the scene) with
// the Earth texture, its specular ocean glint, clouds and the limb glow.
const BODY_R = { earth: 6.371e6, moon: 1.7374e6, mars: 3.3895e6, titan: 2.5747e6, venus: 6.0518e6, ceres: 4.7e5,
                 vesta: 2.63e5, europa: 1.5608e6 };
function enuSphere(R, lat0, lon0, nx = 256, ny = 128, lift = 0) {
  const la0 = THREE.MathUtils.degToRad(lat0), lo0 = THREE.MathUtils.degToRad(lon0);
  const E = [-Math.sin(lo0), Math.cos(lo0), 0];
  const N = [-Math.sin(la0) * Math.cos(lo0), -Math.sin(la0) * Math.sin(lo0), Math.cos(la0)];
  const U = [Math.cos(la0) * Math.cos(lo0), Math.cos(la0) * Math.sin(lo0), Math.sin(la0)];
  const pos = [], uv = [], nor = [], idx = [];
  for (let j = 0; j <= ny; j++) {
    const lat = -Math.PI / 2 + Math.PI * j / ny;
    for (let i = 0; i <= nx; i++) {
      const lon = -Math.PI + 2 * Math.PI * i / nx;
      const d = [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)];
      const e = d[0] * E[0] + d[1] * E[1], n = d[0] * N[0] + d[1] * N[1] + d[2] * N[2];
      const u = d[0] * U[0] + d[1] * U[1] + d[2] * U[2];
      const rr = R + lift;
      pos.push(rr * e, rr * u - R, -rr * n);
      nor.push(e, u, -n);
      uv.push(i / nx, j / ny);
    }
  }
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const a = j * (nx + 1) + i, b = a + nx + 1;
    idx.push(a, a + 1, b, a + 1, b + 1, b);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  return g;
}
let planet = null, clouds = null, limb = null, groundPatch = null, haze = null, surface = null;
const SURF_EXPO = Number(qs.get("sexpo") ?? 0.50);   // grey level of sunlit ground on other worlds (linear)
// Textures are awaited (with a time limit) so the first frames are complete.
function loadTex(url, ms = 15000) {
  return Promise.race([texLoader.loadAsync(url).catch(() => null), new Promise((r) => setTimeout(() => r(null), ms))]);
}
async function buildPlanet(sc) {
  const body = sc.body || "earth", R = sc.body_radius || BODY_R[body] || 6.371e6;
  const site = sc.site || { lat_deg: 0, lon_deg: 0 };
  skyMat.uniforms.uR.value = R;
  skyMat.uniforms.uKind.value = body === "earth" ? 0 : body === "mars" ? 2 : (body === "titan" || body === "venus") ? 3 : 1;
  // Titan's haze from Huygens' surface image (PIA07232): the sky r/g ~1.9, b/g ~0.33,
  // ~1.7x the ground (linear green); Venus' paler, brighter overcast stays as it was.
  if (body === "titan") { skyMat.uniforms.uHor.value.set(0.55, 0.24, 0.11); skyMat.uniforms.uZen.value.set(0.37, 0.165, 0.073); }
  let mat;
  if (body === "earth") {
    // (4096 px of Earth imagery; the 2048 px clouds are 4 MB, too slow to wait for.)
    const [map, spec, cl] = await Promise.all([loadTex(TEX + "planets/earth_atmos_4096.jpg"),
      loadTex(TEX + "planets/earth_specular_2048.jpg"), loadTex(TEX + "planets/earth_clouds_1024.png")]);
    if (map) map.colorSpace = THREE.SRGBColorSpace;
    mat = new THREE.MeshPhongMaterial({ map, specularMap: spec, color: map ? 0xffffff : 0x2a4f7a,
      specular: new THREE.Color(0x2a3644), shininess: 70 });
    if (cl) {
      // Cloud cover from the map (brightness as coverage), broken up below its
      // ~40 km texels by fractal noise, so that from 50-100 km up the clouds have
      // edges and gaps; high-albedo tops, white in sunlight, dark on the night side
      // (the booster's camera at staging, Crew-13).
      clouds = new THREE.Mesh(enuSphere(R, site.lat_deg, site.lon_deg, 192, 96, 9000), new THREE.ShaderMaterial({
        transparent: true, depthWrite: false, uniforms: { uMap: { value: cl }, uSun: { value: sunDir }, uExpo: { value: 1 } },
        vertexShader: VH + `varying vec2 vUv; varying vec3 vNW; void main() { vUv = uv; vNW = normal;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);` + VT + `}`,
        fragmentShader: FH + NOISE + `uniform sampler2D uMap; uniform vec3 uSun; uniform float uExpo; varying vec2 vUv; varying vec3 vNW;
          void main() {` + FT + `
            float c = texture2D(uMap, vUv).r;
            float n = fbm(vUv * vec2(3000.0, 1500.0)) + 0.5 * fbm(vUv * vec2(12000.0, 6000.0));
            float a = smoothstep(0.34, 0.82, c + 0.6 * (n - 0.75)) * 0.97;
            float relief = 0.72 + 0.4 * fbm(vUv * vec2(24000.0, 12000.0) + 3.1);     // lit tops, shaded hollows
            float mu = dot(normalize(vNW), uSun);
            vec3 col = vec3(0.97, 0.98, 1.0) * relief * (0.55 + 0.6 * max(mu, 0.0)) * smoothstep(-0.12, 0.15, mu);
            gl_FragColor = vec4(col, a);
          }`,
      }));
      world.add(clouds);
    }
    // Aerial perspective: the atmosphere between the eye and the ground,
    // thicker toward the limb.
    haze = new THREE.Mesh(enuSphere(R, site.lat_deg, site.lon_deg, 256, 128, 3000), new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, uniforms: { uOn: { value: 0 }, uSun: { value: sunDir } },
      vertexShader: VH + `varying vec3 vN; varying vec3 vV; varying vec3 vNW; void main() { vN = normalize(normalMatrix * normal); vNW = normal;
        vec4 mv = modelViewMatrix * vec4(position, 1.0); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv;` + VT + `}`,
      fragmentShader: FH + `uniform float uOn; uniform vec3 uSun; varying vec3 vN; varying vec3 vV; varying vec3 vNW; void main() {` + FT + `
        float mu = clamp(dot(vN, vV), 0.0, 1.0); float day = smoothstep(-0.1, 0.25, dot(normalize(vNW), uSun));
        // Thickest toward the limb (seen from 70 km the clouds and the sea stay crisp
        // well out toward the horizon, Crew-13), fading at the shell's own edge.
        float a = uOn * (0.03 + 0.55 * pow(1.0 - mu, 7.0) * smoothstep(0.0, 0.2, mu)) * day;
        gl_FragColor = vec4(vec3(0.42, 0.62, 0.95), a); }`,
    }));
    world.add(haze);
  } else {
    const c = { moon: 0x8a8a86, mars: 0xa0582e, titan: 0x8a6a3a, venus: 0xc9a46a, ceres: 0x6e6a66 }[body] || 0x777777;
    mat = new THREE.MeshStandardMaterial({ color: c, roughness: 1, metalness: 0 });
  }
  // (Under the lowest of the site's terrain: Ceres' 4 km tile spans +-180 m, and the
  // sphere 25 m under the site rose above the ground beyond a hollow as a band.)
  let hmin = 0;
  if (body !== "earth" && sc.terrain) for (const row of sc.terrain.heights) for (const h of row) hmin = Math.min(hmin, h);
  planet = new THREE.Mesh(enuSphere(R, site.lat_deg, site.lon_deg, 256, 128, hmin - 25), mat);
  world.add(planet);
  if (qs.get("noplanet")) planet.visible = false;                 // (a check of what the near ground covers)
  if (body === "earth" || body === "mars" || body === "titan" || body === "venus") {
    const tint = body === "earth" ? new THREE.Color(0.35, 0.6, 1.0) : body === "mars" ? new THREE.Color(0.9, 0.6, 0.4)
      : new THREE.Color(0.9, 0.6, 0.25);
    limb = new THREE.Mesh(enuSphere(R, site.lat_deg, site.lon_deg, 128, 64, body === "earth" ? 85000 : 60000),
      new THREE.ShaderMaterial({ side: THREE.BackSide, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
        uniforms: { uTint: { value: tint }, uSun: { value: sunDir }, uOn: { value: 0 } },
        vertexShader: VH + `varying vec3 vN; varying vec3 vV; void main() { vN = normalize(normalMatrix * normal);
          vec4 mv = modelViewMatrix * vec4(position, 1.0); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv;` + VT + `}`,
        fragmentShader: FH + `uniform vec3 uTint; uniform float uOn; varying vec3 vN; varying vec3 vV; void main() {` + FT + `
          float f = pow(clamp(1.0 + dot(vN, vV), 0.0, 1.0), 6.0); gl_FragColor = vec4(uTint * f * 1.6 * uOn, f * uOn); }`,
      }));
    world.add(limb);
  }
}
// Detailed ground around an Earth site: ocean with sun glint and wave
// sparkle, a coastline with land to the west (none for a drone ship).
// ?ground=<name>: aerial imagery over it, from /assets/ground/<name>.json ({"tiles": [{"file", "half"}, ...], finest
// first, at most three, squares centred on the site with north up; ROCKETSIM_ASSETS of the server), blended into the
// procedural ground at the edges of the outer tile, with a fine grain near the camera; ?gk= its brightness.
const WHITE1 = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1); WHITE1.needsUpdate = true;
async function groundTiles() {
  if (!qs.get("ground")) return null;
  try {
    const meta = await (await fetch(`/assets/ground/${qs.get("ground")}.json`)).json();
    const tl = meta.tiles.slice(0, 3);
    const tex = await Promise.all(tl.map((t) => loadTex(`/assets/ground/${t.file}`, 90000)));
    tex.forEach((t) => { if (t) { t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = renderer.capabilities.getMaxAnisotropy(); } });
    return { half: tl.map((t, i) => (tex[i] ? t.half : 0)), tex, sea: meta.sea || null };
  } catch (e) { console.warn("ground imagery", e); return null; }
}
async function buildEarthGround(sc) {
  const ocean = !!(sc.site && sc.site.platform);
  const G = ocean ? null : await groundTiles();
  const gh = G ? [0, 1, 2].map((i) => G.half[i] || 0) : [0, 0, 0];
  const m = new THREE.ShaderMaterial({
    transparent: true, depthWrite: true,
    uniforms: { uTime: { value: 0 }, uSun: { value: sunDir }, uOcean: { value: ocean ? 1 : 0 }, uCam: { value: new THREE.Vector3() },
                uFogC: { value: FOG.color }, uFogD: { value: 0 }, uDay: { value: 1 },
                uG0: { value: (G && G.tex[0]) || WHITE1 }, uG1: { value: (G && G.tex[1]) || WHITE1 }, uG2: { value: (G && G.tex[2]) || WHITE1 },
                uGH: { value: new THREE.Vector3(...gh) }, uGK: { value: Number(qs.get("gk") || 1) },
                uSea: { value: G && G.sea ? new THREE.Color().setRGB(...G.sea.map((c) => c / 255), THREE.SRGBColorSpace) : new THREE.Color(-1, -1, -1) } },
    vertexShader: VH + `varying vec2 vXZ; varying vec3 vW; void main() { vXZ = position.xz;
      vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; vec4 mv = viewMatrix * w; gl_Position = projectionMatrix * mv;` + VT + `}`,
    fragmentShader: FH + NOISE + `uniform float uTime, uOcean, uFogD, uDay; uniform vec3 uSun, uCam, uFogC; varying vec2 vXZ; varying vec3 vW;
      uniform sampler2D uG0, uG1, uG2; uniform vec3 uGH, uSea; uniform float uGK;
      float inTile(float h, float e) { return h > 0.0 ? 1.0 - smoothstep(e * h, 0.995 * h, max(abs(vXZ.x), abs(vXZ.y))) : 0.0; }
      vec3 tileCol(sampler2D s, float h) { return texture2D(s, vec2(vXZ.x / (2.0 * h) + 0.5, 0.5 - vXZ.y / (2.0 * h))).rgb; }
      void main() {` + FT + `
        float r = length(vXZ);
        float coast = 2600.0 + 900.0 * fbm(vXZ.yy * 0.00025 + 3.1) - 400.0 * fbm(vXZ * 0.001);
        float land = uOcean > 0.5 || uSea.r >= 0.0 ? 0.0 : 1.0 - smoothstep(coast - 60.0, coast + 60.0, vXZ.x);   // (with imagery: its land, else sea)
        vec3 V = normalize(cameraPosition - vW);
        // ocean: wave normals, sky reflection, sun glint
        vec2 q = vXZ * 0.035;
        float h1 = fbm(q + vec2(uTime * 0.05, uTime * 0.03)), h2 = fbm(q * 3.1 - vec2(uTime * 0.09, 0.0));
        vec3 N = normalize(vec3((h1 - 0.5) * 0.35 + (h2 - 0.5) * 0.15, 1.0, (h2 - 0.5) * 0.35));
        float fres = 0.02 + 0.98 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
        vec3 sea = mix(vec3(0.008, 0.045, 0.075), vec3(0.20, 0.32, 0.48), fres);
        if (uSea.r >= 0.0) sea = mix(uSea * uGK * (0.55 + 0.45 * max(uSun.y, 0.0)) / 0.92, vec3(0.20, 0.32, 0.48), 0.6 * fres);   // the imagery's sea
        sea += vec3(1.0, 0.92, 0.8) * pow(max(dot(reflect(-uSun, N), V), 0.0), 220.0) * 6.0;
        // land: scrub, sand
        float n = fbm(vXZ * 0.0012), n2 = fbm(vXZ * 0.02);
        vec3 ground = mix(vec3(0.22, 0.27, 0.15), vec3(0.36, 0.36, 0.26), smoothstep(0.3, 0.75, n));
        ground = mix(ground, vec3(0.72, 0.68, 0.55), smoothstep(coast - 260.0, coast - 60.0, vXZ.x));   // beach
        ground *= 0.92 + 0.16 * n2;
        ground *= 0.55 + 0.45 * max(dot(vec3(0.0, 1.0, 0.0), uSun), 0.0);
        vec3 col = mix(sea, ground, land);
        // Aerial imagery (photographed in sunlight: only the sun's height changes its brightness here).
        float w2 = inTile(uGH.z, 0.9), w1 = inTile(uGH.y, 0.6), w0 = inTile(uGH.x, 0.75);
        if (w2 + w1 + w0 > 0.0) {
          vec3 img = col; float wi = 0.0;
          if (w2 > 0.0) { vec4 c2 = texture2D(uG2, vec2(vXZ.x / (2.0 * uGH.z) + 0.5, 0.5 - vXZ.y / (2.0 * uGH.z)));
                          w2 *= c2.a; img = mix(img, c2.rgb, w2); }
          if (w1 > 0.0) { img = mix(img, tileCol(uG1, uGH.y), w1); }
          if (w0 > 0.0) { img = mix(img, tileCol(uG0, uGH.x), w0); }
          float lit = uGK * (0.55 + 0.45 * max(uSun.y, 0.0)) / 0.92;
          float near = smoothstep(500.0, 60.0, length(vW - cameraPosition));
          img *= lit * mix(1.0, 0.90 + 0.2 * fbm(vXZ * 0.7), near);
          col = mix(col, img, max(max(w2, w1), w0));
        }
        col *= mix(0.02, 1.0, uDay);           // after dark: starlight and skyglow
        // Aerial perspective near the ground (the same exponential fog as the scene).
        float fd = uFogD * length(vW - cameraPosition);
        col = mix(col, uFogC, 1.0 - exp(-fd * fd));
        // The detailed patch gives way to the planet texture with altitude.
        float a = (1.0 - smoothstep(26000.0, 38000.0, r)) * (1.0 - smoothstep(5000.0, 16000.0, cameraPosition.y - vW.y + 0.0 * uTime));
        gl_FragColor = vec4(col, a);
      }`,
  });
  const g = new THREE.CircleGeometry(40000, 256);
  g.rotateX(-Math.PI / 2);
  groundPatch = new THREE.Mesh(g, m);
  groundPatch.position.y = -0.5;
  // The ground is drawn before every other see-through thing (it is only
  // transparent where it fades into the planet): sorted by its centre, the
  // site, it could come after a plume above it and paint over it.
  groundPatch.renderOrder = -1;
  world.add(groundPatch);
}

// --------------------------------------------------------- pad / ship / terrain
const matStd = (color, o = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.6, metalness: 0.1, envMapIntensity: 0.4, ...o });
function latticeTexture(cells = 8, line = 0.12) {
  const c = document.createElement("canvas"); c.width = c.height = 256;
  const x = c.getContext("2d"); x.clearRect(0, 0, 256, 256); x.strokeStyle = "#fff"; x.lineWidth = 256 / cells * line;
  for (let i = 0; i <= cells; i++) { const p = i * 256 / cells; x.beginPath(); x.moveTo(p, 0); x.lineTo(p, 256); x.stroke();
    x.beginPath(); x.moveTo(0, p); x.lineTo(256, p); x.stroke(); }
  x.beginPath(); x.moveTo(0, 0); x.lineTo(256, 256); x.stroke(); x.beginPath(); x.moveTo(256, 0); x.lineTo(0, 256); x.stroke();
  const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; return t;
}
let deck = null, deckParams = null, deckFlood = null;
function buildLaunchPad(L) {
  const g = new THREE.Group();
  // Concrete apron with the flame trench running out to one side, gravel around.
  const gravel = new THREE.Mesh(new THREE.CylinderGeometry(95, 100, 0.6, 64), matStd(0x8d8a80, { roughness: 1 }));
  gravel.position.y = -0.55; g.add(gravel);
  const conc = matStd(0xb9b6ae, { roughness: 0.95 });
  const padDisk = new THREE.Mesh(new THREE.CylinderGeometry(42, 44, 1.2, 48), conc);
  padDisk.position.y = -0.4; g.add(padDisk);
  const trench = new THREE.Mesh(new THREE.BoxGeometry(90, 1.4, 14), matStd(0x2a2724, { roughness: 1 }));
  trench.position.set(50, -0.3, 0); g.add(trench);
  const lat = latticeTexture(6, 0.2);
  const latMat = () => matStd(0x8e9296, { map: lat, alphaMap: lat, transparent: true, alphaTest: 0.02, side: THREE.DoubleSide, metalness: 0.5 });
  const tower = new THREE.Mesh(new THREE.BoxGeometry(9, L * 1.35, 9), latMat());
  tower.material.map.repeat.set(1, 10); tower.position.set(-24, L * 0.675, 6); g.add(tower);
  const arm = new THREE.Mesh(new THREE.BoxGeometry(18, 2.5, 2.5), matStd(0x8e9296, { metalness: 0.5 }));
  arm.position.set(-12, L * 0.92, 6); g.add(arm);
  const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.6, 8, 6), new THREE.MeshBasicMaterial({ color: 0xff2a1a }));
  beacon.position.set(-24, L * 1.35 + 1, 6); g.add(beacon);
  // Four lightning masts taller than the vehicle, with the catenary wires between them.
  const hm = Math.max(L * 1.3, 60), tops = [];
  for (const [x, z] of [[-62, -62], [62, -62], [62, 62], [-62, 62]]) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(2.4, hm, 2.4), latMat());
    m.material.map = m.material.alphaMap = lat.clone();
    m.material.map.repeat.set(1, Math.round(hm / 3)); m.material.map.needsUpdate = true;
    m.position.set(x, hm / 2, z); g.add(m);
    const tip = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.4, 12, 6), matStd(0x9a9a9a, { metalness: 0.4 }));
    tip.position.set(x, hm + 6, z); g.add(tip);
    tops.push(new THREE.Vector3(x, hm + 11, z));
  }
  const wire = new THREE.LineBasicMaterial({ color: 0x3a3d40, transparent: true, opacity: 0.6 });
  for (let k = 0; k < 4; k++) {
    const a = tops[k], b = tops[(k + 1) % 4], pts = [];
    for (let i = 0; i <= 16; i++) { const w = i / 16; pts.push(a.clone().lerp(b, w).add(new THREE.Vector3(0, -0.12 * hm * 4 * w * (1 - w), 0))); }
    g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), wire));
  }
  const wt = new THREE.Group();
  const leg = new THREE.Mesh(new THREE.CylinderGeometry(2.2, 2.2, 75, 12), matStd(0xd8d8d0));
  leg.position.y = 37; wt.add(leg);
  const ball = new THREE.Mesh(new THREE.SphereGeometry(11, 24, 16), matStd(0xe8e8e2));
  ball.position.y = 82; wt.add(ball);
  wt.position.set(320, 0, 260); g.add(wt);
  world.add(g);
}
function targetTexture(drone) {
  const c = document.createElement("canvas"); c.width = c.height = 512;
  const x = c.getContext("2d");
  x.fillStyle = drone ? "#3a3d40" : "#bdbab2"; x.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 2600; i++) { x.fillStyle = `rgba(0,0,0,${Math.random() * 0.08})`; x.fillRect(Math.random() * 512, Math.random() * 512, 3, 3); }
  x.strokeStyle = drone ? "#f0f0f0" : "#ffd23a"; x.lineWidth = 14;
  x.beginPath(); x.arc(256, 256, 200, 0, Math.PI * 2); x.stroke();
  x.lineWidth = 20; x.beginPath(); x.moveTo(170, 170); x.lineTo(342, 342); x.moveTo(342, 170); x.lineTo(170, 342); x.stroke();
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
}
// ?pad=nrl: a concrete pad of 40 m radius (slabs 5 m square, tyre and scorch marks, a yellow ring at the site's pad
// radius, and a white centre cross), its edge raised 0.3 m over the sand.
function padTexture(R, rPad) {
  const N = 4096, c = document.createElement("canvas"); c.width = c.height = N;
  const x = c.getContext("2d"), k = N / (2 * R), cx = N / 2;
  let seed = 11; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  x.fillStyle = "#bcb8ae"; x.fillRect(0, 0, N, N);
  for (let i = 0; i < 9000; i++) {            // weathering: blotches from slab to grain size
    const s = Math.pow(rnd(), 3) * 3.5 * k + 1, a = 0.02 + 0.05 * rnd();
    x.fillStyle = rnd() < 0.55 ? `rgba(60,58,52,${a})` : `rgba(255,252,240,${a})`;
    x.beginPath(); x.arc(rnd() * N, rnd() * N, s, 0, Math.PI * 2); x.fill();
  }
  // scorch of earlier landings: dark round the centre, streaks outward
  const gr = x.createRadialGradient(cx, cx, 0, cx, cx, 16 * k);
  gr.addColorStop(0, "rgba(28,26,24,0.55)"); gr.addColorStop(0.45, "rgba(40,36,32,0.30)"); gr.addColorStop(1, "rgba(60,56,50,0)");
  x.fillStyle = gr; x.beginPath(); x.arc(cx, cx, 16 * k, 0, Math.PI * 2); x.fill();
  for (let i = 0; i < 240; i++) {
    const a = rnd() * Math.PI * 2, r0 = (2 + 6 * rnd()) * k, r1 = r0 + (4 + 14 * rnd()) * k;
    x.strokeStyle = `rgba(35,32,28,${0.04 + 0.08 * rnd()})`; x.lineWidth = (0.2 + 0.8 * rnd()) * k;
    x.beginPath(); x.moveTo(cx + r0 * Math.cos(a), cx + r0 * Math.sin(a)); x.lineTo(cx + r1 * Math.cos(a), cx + r1 * Math.sin(a)); x.stroke();
  }
  // slab joints every 5 m (sealant: dark, 2 cm)
  x.strokeStyle = "rgba(55,52,48,0.75)"; x.lineWidth = Math.max(0.04 * k, 1.5);
  for (let v = -R; v <= R; v += 5) {
    const p = cx + v * k; x.beginPath(); x.moveTo(p, 0); x.lineTo(p, N); x.stroke(); x.beginPath(); x.moveTo(0, p); x.lineTo(N, p); x.stroke();
  }
  // markings: the pad-radius ring (0.8 m), a thin inner ring at 10 m and the centre cross, worn by the scorch
  x.globalAlpha = 0.92;
  x.strokeStyle = "#e5b51e"; x.lineWidth = 0.8 * k; x.beginPath(); x.arc(cx, cx, rPad * k, 0, Math.PI * 2); x.stroke();
  x.strokeStyle = "#f2f0ea"; x.lineWidth = 0.3 * k; x.beginPath(); x.arc(cx, cx, 10 * k, 0, Math.PI * 2); x.stroke();
  x.lineWidth = 0.6 * k;
  for (const [dx, dy] of [[1, 0], [0, 1]]) { x.beginPath(); x.moveTo(cx - 6 * k * dx, cx - 6 * k * dy); x.lineTo(cx + 6 * k * dx, cx + 6 * k * dy); x.stroke(); }
  for (let q = 0; q < 4; q++) {                 // ticks on the ring every 90 degrees
    const a = q * Math.PI / 2; x.strokeStyle = "#e5b51e"; x.lineWidth = 0.8 * k;
    x.beginPath(); x.moveTo(cx + (rPad - 3) * k * Math.cos(a), cx + (rPad - 3) * k * Math.sin(a));
    x.lineTo(cx + (rPad + 3) * k * Math.cos(a), cx + (rPad + 3) * k * Math.sin(a)); x.stroke();
  }
  x.globalAlpha = 1;
  const g2 = x.createRadialGradient(cx, cx, 6 * k, cx, cx, 14 * k);     // the markings burnt off at the centre
  g2.addColorStop(0, "rgba(34,31,28,0.5)"); g2.addColorStop(1, "rgba(34,31,28,0)");
  x.fillStyle = g2; x.beginPath(); x.arc(cx, cx, 14 * k, 0, Math.PI * 2); x.fill();
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return t;
}
function buildLandingZone(site) {
  if (qs.get("pad") === "nrl") {
    const R = 40, side = matStd(0x9c988e, { roughness: 0.95 });
    const top = new THREE.MeshStandardMaterial({ map: padTexture(R, site.pad_radius || 25), roughness: 0.93, metalness: 0, envMapIntensity: 0.25 });
    const m = new THREE.Mesh(new THREE.CylinderGeometry(R, R + 0.4, 0.8, 128), [side, top, side]);
    m.position.y = -0.4 + 0.3;
    m.receiveShadow = true;
    world.add(m);
    return;
  }
  const r = Math.max(site.pad_radius || 25, 20) * 1.6;
  const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r * 1.03, 0.6, 64),
    [matStd(0xbdbab2, { roughness: 0.95 }), matStd(0xffffff, { roughness: 0.95, map: targetTexture(false) }), matStd(0xbdbab2)]);
  m.position.y = -0.25;
  world.add(m);
}
// Catch tower of the tower-catch presets (scene.catch, written by the recorder): the tower's lattice column at
// its place about the catch point, a carriage on its face and two arms at their height that reach past the catch
// point on both sides of the vehicle; a plain concrete apron under it instead of the landing-pad target.
function buildCatchTower(cat, geom) {
  const [te, tn, half, top] = cat.tower;
  const g = new THREE.Group();
  const apron = new THREE.Mesh(new THREE.CylinderGeometry(70, 73, 0.6, 64), matStd(0xb9b6ae, { roughness: 0.95 }));
  apron.position.y = -0.25; g.add(apron);
  const lat = latticeTexture(6, 0.2);
  lat.repeat.set(1, Math.max(1, Math.round(top / (2 * half))));
  const col = new THREE.Mesh(new THREE.BoxGeometry(2 * half, top, 2 * half),
    matStd(0x8e9296, { map: lat, alphaMap: lat, transparent: true, alphaTest: 0.02, side: THREE.DoubleSide, metalness: 0.5 }));
  col.position.copy(toThree([te, tn, top / 2])); g.add(col);
  const core = new THREE.Mesh(new THREE.BoxGeometry(2 * half - 1.2, top, 2 * half - 1.2), matStd(0x5c6064, { roughness: 0.8 }));
  core.position.copy(col.position); g.add(core);
  const ul = Math.hypot(te, tn) || 1, u = [-te / ul, -tn / ul], s = [u[1], -u[0]];      // toward the catch point, across
  const yaw = Math.atan2(u[0], -u[1]);                     // a box's local z along u (three: x east, z south)
  const R = (geom.diameter || 9) / 2, reach = (ul - half) + R + 3.0;
  const steel = matStd(0x7d8186, { metalness: 0.55, roughness: 0.5 });
  for (const k of [-1, 1]) {
    const d = half + reach / 2, off = k * (R + 1.2);
    const arm = new THREE.Mesh(new THREE.BoxGeometry(1.6, 2.6, reach), steel);
    arm.position.copy(toThree([te + u[0] * d + s[0] * off, tn + u[1] * d + s[1] * off, cat.arm_height - 1.3]));
    arm.rotation.y = yaw; g.add(arm);
  }
  const car = new THREE.Mesh(new THREE.BoxGeometry(2 * R + 5.2, 6, 2.5), steel);
  car.position.copy(toThree([te + u[0] * (half + 1.25), tn + u[1] * (half + 1.25), cat.arm_height + 1.5]));
  car.rotation.y = yaw; g.add(car);
  const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.6, 8, 6), new THREE.MeshBasicMaterial({ color: 0xff2a1a }));
  beacon.position.copy(toThree([te, tn, top + 1])); g.add(beacon);
  world.add(g);
}
function buildDroneShip(site) {
  const p = site.platform;
  const g = new THREE.Group();
  const hullMat = matStd(0x2d3135, { roughness: 0.7, metalness: 0.3 });
  const deckTop = new THREE.Mesh(new THREE.BoxGeometry(p.width, 3.0, p.length),
    [hullMat, hullMat, matStd(0xffffff, { map: targetTexture(true), roughness: 0.8 }), hullMat, hullMat, hullMat]);
  deckTop.position.y = -1.5; g.add(deckTop);
  const hull = new THREE.Mesh(new THREE.BoxGeometry(p.width * 0.98, 6, p.length * 0.98), matStd(0x1d2124, { roughness: 0.8 }));
  hull.position.y = -6; g.add(hull);
  for (const s of [-1, 1]) {
    const wall = new THREE.Mesh(new THREE.BoxGeometry(1.0, 3.5, p.length * 0.92), matStd(0x6a6f74, { metalness: 0.4 }));
    wall.position.set(s * (p.width / 2 + 0.5), 1.2, 0); g.add(wall);
  }
  for (const [sx, sz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
    const pod = new THREE.Mesh(new THREE.BoxGeometry(6, 4, 9), matStd(0xd9dde0, { metalness: 0.2 }));
    pod.position.set(sx * (p.width / 2 + 3.5), 0.5, sz * (p.length / 2 - 6)); g.add(pod);
  }
  // Floodlights over the deck (they light it after dark, before the flame does).
  deckFlood = new THREE.PointLight(0xffe2b0, 0, 300, 2);
  deckFlood.position.set(0, 30, 0);
  g.add(deckFlood);
  deck = g;
  deckParams = p;
  world.add(g);
}
function deckPose(t) {
  if (!deckParams) return;
  const p = deckParams, ph = p.phase || 0;
  deck.position.y = (p.deck_height || 2) + (p.heave_amp || 0) * Math.sin(2 * Math.PI * t / (p.heave_period || 9) + ph);
  deck.rotation.z = THREE.MathUtils.degToRad(p.roll_amp_deg || 0) * Math.sin(2 * Math.PI * t / (p.roll_period || 11) + 1.3 * ph);
  deck.rotation.x = THREE.MathUtils.degToRad(p.pitch_amp_deg || 0) * Math.sin(2 * Math.PI * t / (p.pitch_period || 8) + 0.7 * ph);
}
function buildTerrain(sc) {
  const t = sc.terrain, n = t.n, size = 2 * t.half;
  const geo = new THREE.PlaneGeometry(size, size, n - 1, n - 1);
  const pos = geo.attributes.position, col = new Float32Array(n * n * 3);
  const base = { moon: [0.22, 0.22, 0.21], mars: [0.55, 0.32, 0.18], titan: [0.45, 0.34, 0.2] }[sc.body] || [0.4, 0.4, 0.4];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const k = i * n + j, h = t.heights[n - 1 - i][j];
    pos.setZ(k, h);
    const v = 0.85 + 0.3 * Math.random() + 0.02 * h;
    col.set([base[0] * v, base[1] * v, base[2] * v], k * 3);
  }
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geo.computeVertexNormals();
  const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1, metalness: 0 }));
  m.rotation.x = -Math.PI / 2;
  world.add(m);
  const far = new THREE.Mesh(new THREE.CircleGeometry(80000, 96), new THREE.MeshStandardMaterial({
    color: new THREE.Color(...base).multiplyScalar(0.9), roughness: 1 }));
  far.rotation.x = -Math.PI / 2; far.position.y = -3;
  world.add(far);
}

// --------------------------------------------------------------- plumes
// Propellant colours: core (hot, next to the exit), mantle, tail; brightness;
// luminous length at sea level in exit radii (afterburning soot makes a
// kerosene plume long and opaque, a hydrogen one short and nearly clear).
const PLUME = {
  kerolox: [[1.0, 0.86, 0.6], [1.0, 0.6, 0.17], [0.85, 0.32, 0.07], 1.0, 95],
  // Methane-oxygen burning on in air: a white-yellow core and an orange tail (New
  // Glenn's BE-4s at night, Jan. 2025); without oxygen around, see PLUME_VAC.
  methalox: [[1.0, 0.95, 0.86], [1.0, 0.72, 0.38], [0.95, 0.45, 0.2], 0.9, 80],
  hydrolox: [[0.85, 0.88, 1.0], [0.48, 0.55, 1.0], [0.40, 0.35, 0.65], 0.38, 40],
  hypergolic: [[1.0, 0.86, 0.72], [1.0, 0.48, 0.38], [0.70, 0.30, 0.38], 0.6, 60],
  hydrazine: [[0.9, 0.92, 1.0], [0.6, 0.65, 0.9], [0.4, 0.4, 0.6], 0.3, 25],
};
// The look without afterburning (vacuum, or an air with no oxygen: Mars' CO2,
// Titan's N2-CH4): the fuel-rich exhaust no longer burns on, and only the gas's
// own emission is left. Kerosene's soot still glows (unchanged); methane-oxygen
// keeps a faint violet-blue; storable hypergols and hydrazine are all but
// invisible (Apollo 15's ascent stage leaving the Moon, seen by the rover's TV
// camera: no plume, only the debris it throws). Colours and brightness.
const PLUME_VAC = {
  methalox: [[0.85, 0.85, 1.0], [0.45, 0.42, 1.0], [0.62, 0.30, 0.62], 0.12],
  hydrolox: [[0.85, 0.88, 1.0], [0.48, 0.55, 1.0], [0.40, 0.35, 0.65], 0.06],
  hypergolic: [[0.95, 0.85, 0.8], [0.8, 0.55, 0.5], [0.5, 0.32, 0.36], 0.04],
  hydrazine: [[0.9, 0.92, 1.0], [0.6, 0.65, 0.9], [0.4, 0.4, 0.6], 0.03],
};
// Oxygen mole fraction of each atmosphere (what afterburning needs).
const AIR_O2 = { earth: 0.21 };
// Afterburning: from the oxygen partial pressure, ~full near the ground, a third
// at 20 km, gone by ~40 km on Earth; never on Mars or Titan.
const afterburn = (pAmb) => { const pO2 = (AIR_O2[(data && data.scene.body) || "earth"] || 0) * Math.max(pAmb, 0);
  return pO2 / (pO2 + 2000); };
// Two glowing shells per engine (the gas emits, so the light adds up along
// the line of sight: linear in the emission, additive): the hot inviscid core
// next to the exit, about one exit diameter wide, with its shock diamonds; and
// the jet boundary, which swells in thin air.
const plumeVS = VH + `uniform float uLen, uRe, uExp, uSpread, uCoreL, uBell; varying float vS; varying vec3 vN; varying vec3 vV; varying float vA; varying float vR;
  void main() {
    float s = -position.y;                                    // 0 at the exit .. 1 at the tail
#ifdef CORE
    float L = 3.0 * uCoreL, r = uRe * (1.0 + 0.35 * s), dr = 0.35 * uRe;
#else
    // Jet boundary: an under-expanded jet swells to sqrt(p_e / p_a) exit radii
    // (equal momentum flux at the ambient pressure), then the mixing layer grows.
    float L = uLen, bal = 1.0 + (uExp - 1.0) * (1.0 - exp(-7.0 * s));
    // (A freely expanding exhaust cloud seen in sunlight is a paraboloid bell: r ~ sqrt(s).)
    float r = uRe * bal + uSpread * uLen * mix(s, 0.55 * sqrt(s), uBell);
    float dr = uRe * (uExp - 1.0) * 7.0 * exp(-7.0 * s) + uSpread * uLen * mix(1.0, 0.275 / sqrt(max(s, 1e-3)), uBell);
#endif
    vec3 p = vec3(position.x * r, -s * L, position.z * r);
    vS = s; vA = atan(position.z, position.x); vR = r;
    // The normal of the widening surface (dr/ds against the length): with the cylinder's
    // radial normal a cone seen obliquely stayed bright at its silhouette and showed
    // its facets as a hard, stepped edge.
    vN = normalize(normalMatrix * vec3(position.x, dr / L, position.z));
    vec4 mv = modelViewMatrix * vec4(p, 1.0); vV = normalize(-mv.xyz);
    gl_Position = projectionMatrix * mv;` + VT + `}`;
const plumeFS = FH + NOISE + `uniform vec3 uCore, uMid, uTail; uniform float uI, uCoreI, uCoreL, uDiam, uTime, uLen, uRe, uScat, uExp;
  varying float vS; varying vec3 vN; varying vec3 vV; varying float vA; varying float vR;
  void main() {` + FT + `
    float face = abs(dot(normalize(vN), normalize(vV)));
    float vol = pow(face, 1.3);
    // Turbulent eddies convected down the jet, larger and slower downstream.
    float fl = 0.72 + 0.4 * fbm(vec2(vS * 9.0 - uTime * 14.0, vA * 2.0 + uTime * 3.0));
#ifdef CORE
    vec3 col = mix(uCore, uMid, smoothstep(0.15, 1.0, vS));
    float lam = 2.4 * uRe / (3.0 * uCoreL);                   // shock-cell spacing ~1.2 exit diameters
    float dia = 1.0 + uDiam * pow(max(cos(6.2831 * vS / lam), 0.0), 12.0);
    float a = uCoreI * exp(-3.0 * vS) * smoothstep(0.0, 0.01, vS) * (1.0 - smoothstep(0.6, 1.0, vS)) * dia * vol * (0.85 + 0.15 * fl);
#else
    vec3 col = mix(uCore, uMid, smoothstep(0.0, 0.18, vS));
    col = mix(col, uTail, smoothstep(0.2, 0.8, vS));
    // (A jet swelling into thin air fades in over its barrel, without a hard collar.)
    float axial = smoothstep(0.0, 0.03 + 0.12 * clamp((uExp - 1.0) / 8.0, 0.0, 1.0), vS) * (1.0 - smoothstep(0.4, 1.0, vS));
    // (In near-vacuum the thin jet hardly glows by itself: sunlight it scatters dominates.)
    // (An optically thin jet spreading at constant mass flow: density ~ 1/r^2, so the
    // brightness seen across it ~ 1/r beyond twice its swollen radius.)
    float dil = min(1.0, 2.0 * uRe * max(uExp, 1.0) / max(vR, 1e-3));
    float a = uI * axial * vol * fl * dil * (1.0 - 0.8 * clamp(uScat * 5.0, 0.0, 1.0));
    // Sunlight scattered by the expanded exhaust: a thin luminous envelope,
    // brightest where the line of sight grazes it.
    float sc = uScat * (0.3 + 0.7 * pow(1.0 - face, 2.0) * smoothstep(0.0, 0.3, face)) * smoothstep(0.0, 0.02, vS) * (1.0 - smoothstep(0.3, 1.0, vS))
             * (0.8 + 0.3 * fl);
    col = col * a + vec3(0.74, 0.86, 1.0) * sc;
    a = 1.0;
#endif
    gl_FragColor = vec4(col * a, 1.0);
  }`;
function makePlume(eng) {
  const pc = PLUME[eng.propellant] || PLUME.kerolox;
  const u = { uLen: { value: 10 }, uRe: { value: eng.exit_r }, uExp: { value: 1 }, uSpread: { value: 0.05 }, uI: { value: 0 },
              uCoreI: { value: 0 }, uCoreL: { value: 1 }, uDiam: { value: 0 }, uScat: { value: 0 }, uBell: { value: 0 },
              uTime: { value: 0 }, uCore: { value: new THREE.Vector3(...pc[0]).multiplyScalar(2.0) },
              uMid: { value: new THREE.Vector3(...pc[1]).multiplyScalar(1.6) }, uTail: { value: new THREE.Vector3(...pc[2]) } };
  const g = new THREE.Group();
  for (const core of [false, true]) {
    const geo = new THREE.CylinderGeometry(1, 1, 1, 36, core ? 40 : 60, true);
    geo.translate(0, -0.5, 0);
    const m = new THREE.Mesh(geo, new THREE.ShaderMaterial({ uniforms: u, vertexShader: plumeVS, fragmentShader: plumeFS,
      defines: core ? { CORE: 1 } : {}, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide }));
    m.frustumCulled = false;
    m.layers.enable(1);                                        // (metered by the auto-exposure)
    g.add(m);
  }
  g.rotation.z = -Math.PI / 2;       // cylinder axis (-y) -> body -x
  const pv = PLUME_VAC[eng.propellant];
  g.userData = { eng, u, brightness: pc[3], lumLen: pc[4],
                 air: [pc[0], pc[1], pc[2]].map((c, i) => new THREE.Vector3(...c).multiplyScalar([2.0, 1.6, 1.0][i])),
                 vac: pv ? [pv[0], pv[1], pv[2]].map((c, i) => new THREE.Vector3(...c).multiplyScalar([2.0, 1.6, 1.0][i])) : null,
                 bVac: pv ? pv[3] : pc[3] };
  return g;
}
// PLUME_SCAT (0..1, set per frame): the exhaust high up is sunlit against a dark
// sky. Its condensed water and CO2 ice and soot then scatter sunlight over the
// whole, kilometres-wide expanded jet: the twilight "jellyfish".
let PLUME_SCAT = 0;
// The plume's brightness on Earth: the exposure 2^EV against a daylight one (mid-grey
// at 3,000 cd/m^2, the camera's exposure for the flight at T+16), so a flame far
// brighter than the night sky comes out as overexposed as the camera makes it: ~10x
// a daylight flame with the camera wide open after dark (white in every channel, the
// CRS-25 feed at T+1:39), less when the sun or a big flame stops it down. The flame
// probe draws the plumes at 1 (their share of the frame must not follow the exposure).
// null: the old night factor (other bodies).
let PLUME_EXPO = null;
const EV_PLUME_REF = Math.log2(0.18 / 3000);
// Exposure (EXPO), from the auto-exposure loop below. By day the camera exposes
// for the sky; after dark it runs out of exposure and the flame clips, so the
// flame and what it lights keep their look while the twilight sky, the stars and
// anything lit only by the sky go black (CRS-25 webcast, T+0:09, T+1:39, the
// drone ship at T+7:25). EXPO scales the sky dome, stars, skylight and fog;
// DARK is 1 - the daylight of the sky seen by the camera.
let EXPO = 1, DARK = 0;
// The camera's auto-exposure loop, in physical luminance. Sky: the clear-sky
// luminance at the camera's sun elevation h (~1000 + 4000 sin h cd/m^2 by day,
// a decade per 2 deg of twilight below the horizon: ~1 at -6 deg, 1e-3 at -12,
// night 1e-4). Flame: ~2e5 cd/m^2 (kerosene soot near 1900 K), less as the jet
// expands. The flame's share of the frame is measured on the rendered image (a
// 128x72 probe of the emitters alone, layer 1, centre-weighted). The sensor clips
// at 1 (mid-grey 0.18); the loop meters the clipped signal and drives the
// exposure EV toward mid-grey (first order, time constant AE_TAU, slew-limited to
// AE_RATE: fitted to the CRS-25 pad camera through ignition), between a minimum
// and the maximum the shutter, iris and gain allow (mid-grey at 300 cd/m^2: a
// launch camera after dark records a black sky, CRS-25). The drawn sky is then scaled by EXPO, the
// exposure's effect on it relative to the drawn (adapted) brightness.
// (128x72: a thin flame far off, a few pixels wide in the frame, fell between the
// pixel centres of the old 32x18 probe and was not metered at all.)
const PW = 128, PH = 72, PROBE = new THREE.WebGLRenderTarget(PW, PH), probeBuf = new Uint8Array(PW * PH * 4);
let AE_EV = null, probeFrac = 0, probeTick = 0, probeMax = 0, probeRuns = 0;
// The pad camera of the CRS-25 feed (T-11 s to T+8 s, one shot) stops down 7.6 EV
// for the flame: at most 1.9 EV/s, then closing in with a 2.6 s time constant
// (blue of the night sky, rms 0.09 EV; a constant 1.5 EV/s fits to 0.23 EV).
const AE_RATE = 1.9, AE_TAU = 2.6;
// In daylight the camera works on its iris alone, and slowly: the Crew-10 pad camera
// (NASA isolated views, sunset, one shot from T-12 s to T+8 s) stops down 1.06 EV
// in 4.5 s for the flame at a steady 0.33 EV/s and opens again at ~0.3 EV/s as the
// rocket leaves the frame (rms 0.05 EV for a constant rate). The fast response
// above is the electronic gain of a camera exposing for a dark scene. The camera
// is taken to be in its gain range when it exposes mid-grey for less than 600 cd/m^2
// (on this viewer's scale, whose longest exposure sets mid-grey at 300): the CRS-25 sky
// before ignition (twilight) needs it; the Crew-10 sky (~1,300 cd/m^2) does not.
const AE_RATE_IRIS = 0.33, AE_GAIN_EV = Math.log2(0.18 / 600);
// Highlight-weighted metering: a region's weight grows by 1 + AE_HL s with its
// clipped signal s (0..1), so a bright sun or flame pulls the exposure down more
// than its share of the frame (?hl= overrides). 3 fits SpaceX's IMAP dawn launch
// shot into the sun: sky 0.12 / 0.25 / 0.7 frame widths from the sun within
// -0.27 / -0.00 / -0.03 EV (0: +0.87 EV far from it).
const AE_HL = Number(qs.get("hl") ?? 3);
const AE_EV_MAX = Math.log2(0.18 / 300), AE_EV_MIN = Math.log2(0.18 / 3e5);
function skyLuminance(h) {
  return h >= 0 ? 1000 + 4000 * Math.sin(h) : Math.max(1000 * Math.pow(10, THREE.MathUtils.radToDeg(h) / 2), 1e-4);
}
function meterFlames() {
  const cc = renderer.getClearColor(new THREE.Color()), ca = renderer.getClearAlpha(), mask = camera.layers.mask;
  camera.layers.set(1);
  // (No shadow map for the probe's plumes-only view: it would be the one the frame keeps.)
  const shAuto = renderer.shadowMap.autoUpdate;
  renderer.shadowMap.autoUpdate = false;
  renderer.setRenderTarget(PROBE);
  renderer.setClearColor(0x000000, 1);
  renderer.clear();
  renderer.render(scene, camera);
  renderer.setRenderTarget(null);
  renderer.setClearColor(cc, ca);
  camera.layers.mask = mask;
  renderer.shadowMap.autoUpdate = shAuto;
  renderer.shadowMap.needsUpdate = true;
  renderer.readRenderTargetPixels(PROBE, 0, 0, PW, PH, probeBuf);
  let w = 0, s = 0;
  for (let j = 0; j < PH; j++) for (let i = 0; i < PW; i++) {
    const k = (j * PW + i) * 4, L = (0.2126 * probeBuf[k] + 0.7152 * probeBuf[k + 1] + 0.0722 * probeBuf[k + 2]) / 255;
    const x = (i + 0.5) / PW - 0.5, y = (j + 0.5) / PH - 0.5, wt = Math.exp(-(x * x + y * y) / 0.08);
    w += wt; s += wt * smooth(0.08, 0.3, L);
  }
  probeFrac = s / w;
  if (qs.get("debug")) { probeRuns++; probeMax = 0; for (let k = 0; k < probeBuf.length; k += 4) probeMax = Math.max(probeMax, probeBuf[k], probeBuf[k + 1], probeBuf[k + 2]); }
}
function setPlume(m, thr, pAmb, t, nLit, vel = 0) {
  const { eng, u, lumLen, air, vac, bVac } = m.userData;
  const E = clamp(Math.sqrt(eng.p_exit / Math.max(pAmb, 1e-3)), 0.82, 45);
  // Afterburning (oxygen around) or the gas's own emission (none).
  const ab = afterburn(pAmb);
  const brightness = bVac + (m.userData.brightness - bVac) * ab;
  if (vac) { u.uCore.value.lerpVectors(vac[0], air[0], ab); u.uMid.value.lerpVectors(vac[1], air[1], ab);
             u.uTail.value.lerpVectors(vac[2], air[2], ab); }
  // Against a black sky the camera, exposed for the flame, records the jet down to
  // ~1e-3 of its core radiance, against ~6e-2 in front of a daylit sky. The radiance
  // of the cooling jet falls about exponentially along it, so the luminous length
  // goes as ln(core / threshold): x2.5; and the faint outer jet shows (up to x2 wider).
  // (Near the ground the afterburning flame ends sharply where the fuel-rich gas is
  // burnt: little change there.)
  const night = DARK * (1 - PLUME_SCAT) * (1 - smooth(20000, 80000, pAmb));
  // Visible swelling: beyond ~8 exit radii the gas is too thin to glow in daylight.
  const Ev = Math.min(E, 8 * (1 + night));
  u.uExp.value = Ev + (E - Ev) * PLUME_SCAT;
  // Luminous length: afterburning in the dense air near the ground (~1 vehicle
  // length for a kerosene cluster), a long faint expanded jet in thin air.
  // Scattering sunlight, the jet is the whole cloud of exhaust still expanding at
  // ~3 km/s behind the vehicle: tens of kilometres across.
  u.uLen.value = (eng.vacuum ? 1 : PLUME_K) * eng.exit_r * (lumLen * (0.75 + 0.25 * thr) + 2 * E) * (1 + 1.5 * night) * (1 - PLUME_SCAT) + 20000 * PLUME_SCAT;
  // Mixing-layer growth (half-angle ~3 deg at sea level), slowly widening as the
  // jet swells into thinner air (a compressible mixing layer grows a third to a half
  // as fast as an incompressible one); the broad cloud of an engine firing into
  // near-vacuum is the sunlit veil (PLUME_SCAT). (0.02 per unit of E drew the jet at
  // 24 km as a cone 8 deg wide, 1.5 times as long as wide against the CRS-25 feed's
  // streak at 3-4: paper/telemetry/plume_shape/.) The air the vehicle flies
  // through streams along the jet at its speed V: a shear layer between streams of
  // velocity ratio r = V / v_e grows as (1 - r) / (1 + r sqrt(s)), s ~ 10 the density
  // ratio of cold air to hot exhaust (Brown & Roshko 1974; Dimotakis 1991): 0.4 of
  // the still-air rate at T+1:39 (790 m/s against ~3 km/s), unchanged at lift-off.
  const rV = clamp(vel / (eng.v_exit ?? 3000), 0, 0.9), coflow = (1 - rV) / (1 + 3.2 * rV);
  u.uSpread.value = clamp(0.05 + 0.005 * (E - 1), 0.05, 0.3) * coflow * (1 - PLUME_SCAT) + 0.75 * PLUME_SCAT;
  // Inviscid core, ~4 exit diameters; in near-vacuum the jet turns at once into a
  // Prandtl-Meyer expansion and the bright core is short.
  u.uCoreL.value = eng.exit_r * 8.5 / (1 + 0.1 * (E - 1));
  u.uDiam.value = smooth(4000, 30000, pAmb) * 1.6;
  // The expanded jet is thin: its brightness per unit area falls with the
  // expansion (a faint veil in daylight, the "jellyfish" only against a dark
  // sky), and overlapping cluster plumes should not add up to white.
  // Afterburning of the fuel-rich exhaust in dense air makes the sea-level
  // mantle bright (x1.8 near the ground). On Earth the plume follows the camera's
  // exposure (PLUME_EXPO, relative to a daylight one); elsewhere, after dark, the
  // flame is taken as less overexposed near the ground (x0.55) and more high up (x2.5).
  const G = PLUME_EXPO ?? (1 + 1.5 * night - 0.45 * DARK * (1 - PLUME_SCAT) * smooth(20000, 80000, pAmb));
  const pAir = (AIR_O2[(data && data.scene.body) || "earth"] || 0) / 0.21 * pAmb;     // Earth-air equivalent for afterburning
  u.uI.value = thr > 0.01 ? brightness * (0.55 + 0.45 * thr) * (1 + 0.8 * smooth(5000, 60000, pAir)) / (1 + 0.12 * (E - 1))
    / Math.sqrt(Math.max(1, nLit) * Math.max(1, E / 4)) * G : 0;
  u.uCoreI.value = thr > 0.01 ? brightness * (0.4 + 0.6 * thr) * 0.9 / Math.sqrt(Math.max(1, nLit)) * G : 0;
  u.uBell.value = PLUME_SCAT;
  u.uScat.value = thr > 0.01 ? 0.35 * PLUME_SCAT * smooth(0, 2000, 4000 - pAmb) / Math.sqrt(Math.max(1, nLit)) : 0;
  u.uTime.value = t;
  m.visible = thr > 0.01;
}

// -------------------------------------------------------------- vehicle
const WHITE = 0xf1f2f0;
function ogive(u, R, L) { const rho = (R * R + L * L) / (2 * R); const x = L - u; return Math.sqrt(Math.max(rho * rho - x * x, 0)) + R - rho; }
function latheSeg(s, phi0 = 0, phiLen = Math.PI * 2) {
  const pts = [];
  for (let k = 0; k <= 24; k++) {
    const u = k / 24, st = s.s0 + (s.s1 - s.s0) * u;
    const r = ((s.kind === "nose" || s.kind === "side_nose") && s.shape === "ogive") ? ogive(s.s1 - st, s.r0, s.s1 - s.s0)
      : (s.kind === "nose" && s.shape === "blunt") ? s.r0 * Math.sqrt(Math.max(1 - Math.pow(u, 2.2), 0)) : s.r0 + (s.r1 - s.r0) * u;
    pts.push(new THREE.Vector2(Math.max(r, 0.003), st));
  }
  const g = new THREE.LatheGeometry(pts, 48, phi0, phiLen);
  g.rotateZ(-Math.PI / 2);
  return g;
}
function bellGeometry(rt, re, len) {
  const pts = [];
  for (let k = 0; k <= 20; k++) {
    const u = k / 20;
    pts.push(new THREE.Vector2(rt + (re - rt) * (1 - Math.pow(1 - u, 1.8)), -len * u));
  }
  const g = new THREE.LatheGeometry(pts, 32);
  g.rotateZ(-Math.PI / 2);         // lathe axis y -> body x (exit toward -x)
  return g;
}
// Radiatively cooled nozzle extension of a vacuum engine (a niobium alloy): it
// glows in radiative equilibrium with the convective heating, which falls along
// the expanding nozzle as D^-1.8 (Bartz), so T ~ D^-0.45: ~1500 K where the
// extension starts, ~1150 K at the lip. Bright orange near the top, dull red at
// the exit, the regeneratively cooled part above dark (the second-stage engine
// camera of the CRS-25 webcast, T+4:39). Radiance and colour: Planck at
// 610/550/465 nm, relative to the red at NOZZLE_T. Map along the bell (v: throat
// to exit), sRGB-encoded so the factor-100 range keeps its precision.
const NOZZLE_T = 1500, NOZZLE_TAU = 4.0;   // K at full thrust; thermal time constant, s (1 mm of niobium)
const planck = (T, lam) => Math.pow(610 / lam, 5) / Math.expm1(1.4388e7 / (lam * T));
function nozzleGlowTexture(rt, re) {
  const n = 128, d = new Uint8Array(n * 4), u0 = 0.3, ref = planck(NOZZLE_T, 610);
  const rad = (u) => rt + (re - rt) * (1 - Math.pow(1 - u, 1.8));
  const enc = (x) => Math.round(255 * clamp(x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055, 0, 1));
  for (let i = 0; i < n; i++) {
    const u = i / (n - 1), T = NOZZLE_T * Math.pow(rad(u0) / rad(Math.max(u, u0)), 0.45), on = smooth(u0 - 0.05, u0 + 0.02, u);
    d.set([...[610, 550, 465].map((l) => enc(on * planck(T, l) / ref)), 255], i * 4);
  }
  const tex = new THREE.DataTexture(d, 1, n, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}
function gridFinTexture() {
  const c = document.createElement("canvas"); c.width = c.height = 128;
  const x = c.getContext("2d"); x.strokeStyle = "#fff"; x.lineWidth = 5;
  for (let i = -8; i <= 16; i++) { x.beginPath(); x.moveTo(i * 16, 0); x.lineTo(i * 16 + 128, 128); x.stroke();
    x.beginPath(); x.moveTo(i * 16, 128); x.lineTo(i * 16 + 128, 0); x.stroke(); }
  x.lineWidth = 10; x.strokeRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}
const GRIDTEX = gridFinTexture();
// Engine start: a kerosene engine starts fuel-rich (fuel lead, the igniter's
// burst), so each start throws out a short orange fireball of sooty gas around
// the nozzle, swelling fast in near-vacuum (the second-stage start seen from the
// booster's camera at separation, Crew-13). IGN[engine]: start times of the
// recorded flight.
const FIRE_TEX = (() => {
  const c = document.createElement("canvas"); c.width = c.height = 128;
  const x = c.getContext("2d");
  let s = 7;
  const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  for (let k = 0; k < 26; k++) {
    const a = rnd() * 6.283, r = 10 + 26 * rnd(), cx = 64 + Math.cos(a) * r, cy = 64 + Math.sin(a) * r, rr = 12 + 20 * rnd();
    const g = x.createRadialGradient(cx, cy, 0, cx, cy, rr);
    g.addColorStop(0, "rgba(255,230,160,0.95)"); g.addColorStop(0.5, "rgba(255,150,45,0.7)"); g.addColorStop(1, "rgba(120,40,10,0)");
    x.fillStyle = g; x.beginPath(); x.arc(cx, cy, rr, 0, 6.283); x.fill();
  }
  return new THREE.CanvasTexture(c);
})();
let IGN = [];
// Soot on the first stage: the plume of the boostback, entry and landing burns
// wraps around a returning booster and leaves streaks of kerosene soot along
// it. SOOT.value (0 clean .. 1) is set per frame from the burn time so far.
const SOOT = { value: 0 };
function sootTexture() {
  const W = 256, H = 1024, c = document.createElement("canvas"); c.width = W; c.height = H;
  const x = c.getContext("2d"), img = x.createImageData(W, H);
  const waves = Array.from({ length: 14 }, (_, k) => [3 + Math.floor(Math.random() * (6 + 5 * k)), Math.random() * 6.283, 1 / (1 + 0.25 * k)]);
  const streak = (u, y) => waves.reduce((s, [n, ph, a]) => s + a * Math.sin(6.283 * n * u + ph + 1.5 * Math.sin(3.1 * y + ph)), 0);
  const norm = waves.reduce((s, w) => s + w[2], 0);
  for (let j = 0; j < H; j++) {
    const y = 1 - j / H;                                   // 0 at the aft end .. 1 at the top of the stage
    for (let i = 0; i < W; i++) {
      const u = i / W, sv = 0.5 + 0.5 * streak(u, y) / norm;
      const mottle = Math.random() * 0.12;
      let d = 0.55 + 0.38 * sv * sv + mottle + 0.12 * smooth(0.55, 0.95, y) + 0.3 * (1 - smooth(0.0, 0.1, y));
      const v = 1 - clamp(d, 0, 0.9);
      const o = (j * W + i) * 4;
      img.data[o] = 255 * v; img.data[o + 1] = 255 * v * 0.96; img.data[o + 2] = 255 * v * 0.9; img.data[o + 3] = 255;
    }
  }
  x.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = THREE.RepeatWrapping; return t;
}
const SOOTTEX = sootTexture();
// The vehicle's name painted along the first stage (as launchers carry theirs),
// on two opposite sides, read from the bottom up.
function logoTexture(text) {
  const c = document.createElement("canvas"); c.width = 160; c.height = 1024;
  const x = c.getContext("2d");
  x.clearRect(0, 0, 160, 1024);
  x.save(); x.translate(80, 512); x.rotate(-Math.PI / 2);
  x.fillStyle = "#17191b"; x.font = "bold 118px Helvetica, Arial, sans-serif";
  x.textAlign = "center"; x.textBaseline = "middle";
  if (x.letterSpacing !== undefined) x.letterSpacing = "18px";
  x.fillText(text, 0, 4); x.restore();
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4; return t;
}
function addLogo(model, st, name) {
  const R = st.radius * 1.006, len = 0.42 * st.length, arc = Math.min(1.3 / st.radius, 1.2);
  const tex = logoTexture(name);
  for (const phi of [Math.PI / 2, -Math.PI / 2]) {
    const g = new THREE.CylinderGeometry(R, R, len, 12, 1, true, phi - arc / 2, arc);
    g.rotateZ(-Math.PI / 2);                     // cylinder axis -> body x
    const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ map: tex, transparent: true, alphaTest: 0.35, roughness: 0.5,
      metalness: 0.0, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 }));
    m.position.x = st.s0 + 0.55 * st.length;
    model.add(m);
  }
}
function sootMat(color) {
  const m = matStd(color, { roughness: 0.5, metalness: 0.05, map: SOOTTEX });
  m.onBeforeCompile = (sh) => {
    sh.uniforms.uSoot = SOOT;
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nuniform float uSoot;")
      .replace("#include <map_fragment>", "#ifdef USE_MAP\n  diffuseColor.rgb *= mix(vec3(1.0), texture2D(map, vMapUv).rgb, uSoot);\n#endif");
  };
  m.customProgramCacheKey = () => "soot";
  return m;
}
// Texture v along the stage (station), so the streaks run its whole length.
function stationUV(geo, s0, len) {
  const p = geo.attributes.position, uv = geo.attributes.uv;
  for (let i = 0; i < p.count; i++) uv.setY(i, (p.getX(i) - s0) / Math.max(len, 1e-3));
  uv.needsUpdate = true;
  return geo;
}
// Builds the vehicle of configuration cfg (or only the given elements, for a
// stage that has been dropped). The group origin is the CoM.
function buildVehicle(geom, cfg, only = null) {
  const g = new THREE.Group();
  const model = new THREE.Group();
  g.add(model);
  const attached = only ? geom.attached[0].map((_, k) => (only.includes(k) ? 1 : 0)) : geom.attached[cfg];
  const segs = (only ? geom.outline[0].filter((s) => only.includes(s.element)) : geom.outline[cfg]);
  const serial = geom.serial || [];
  const top = serial.length ? serial[serial.length - 1] : -1;
  const white = matStd(WHITE, { roughness: 0.42, metalness: 0.05 });
  const black = matStd(0x141516, { roughness: 0.55, metalness: 0.2 });
  const fairMats = [];
  const first = serial.length ? serial[0] : 0;
  for (const s of segs) {
    const color = s.color && s.element >= 0 ? new THREE.Color(s.color) : new THREE.Color(WHITE);
    const st = geom.stages && s.element >= 0 ? geom.stages[s.element] : null;
    const sooty = st && s.element === first && st.mount === "serial";
    const m0 = STEEL ? matStd(new THREE.Color(qs.get("steelc") || "#dfe2e5"), { roughness: Number(qs.get("steelr") || 0.3),
      metalness: Number(qs.get("steelm") || 0.5), envMapIntensity: Number(qs.get("steele") || 1.4), map: st ? steelTexture(st.length) : null })
      : sooty ? sootMat(color) : matStd(color, { roughness: 0.42, metalness: 0.05 });
    if (STEEL && st && s.element === top && (s.kind === "body" || s.kind === "nose")) {
      // Stainless on the lee side, black heat tiles on the windward half between the flaps.
      const tiles = matStd(0x1d1e20, { roughness: 0.78, metalness: 0.05, map: tileTexture() });
      for (const [phi0, mm] of [[0, m0], [Math.PI, tiles]]) {
        const mesh = new THREE.Mesh(STEEL ? stationUV(latheSeg(s, phi0, Math.PI), st.s0, st.length) : latheSeg(s, phi0, Math.PI), mm);
        mesh.position.set(0, s.y, s.z);
        model.add(mesh);
      }
      continue;
    }
    const seg = (part) => ((sooty || (STEEL && st)) ? stationUV(latheSeg(part), st.s0, st.length) : latheSeg(part));
    // Interstage: the top of every serial stage that carries another one is
    // dark composite (a booster flying home alone, with grid fins, keeps it).
    const carrier = s.element !== top || (geom.fins || []).some((f) => f.element === s.element && f.kind === 1);
    if (st && s.kind === "body" && st.mount === "serial" && carrier) {
      const band = Math.min(4.5, 0.12 * st.length);
      const lower = { ...s, s1: s.s1 - band }, upper = { ...s, s0: s.s1 - band };
      for (const [part, mm] of [[lower, m0], [upper, black]]) {
        const mesh = new THREE.Mesh(seg(part), mm);
        mesh.position.set(0, s.y, s.z);
        model.add(mesh);
      }
      continue;
    }
    if (st && st.heat_shield) continue;          // drawn as its aeroshell below
    if (s.element === -2) {
      for (const half of [0, 1]) {
        const mesh = new THREE.Mesh(latheSeg(s, half * Math.PI, Math.PI), white);
        mesh.position.set(0, s.y, s.z);
        mesh.userData.fairing = half;
        model.add(mesh);
        fairMats.push(mesh);
      }
      continue;
    }
    const mesh = new THREE.Mesh(seg(s), m0);
    mesh.position.set(0, s.y, s.z);
    model.add(mesh);
  }
  // Name along the first stage.
  const st0 = (geom.stages || [])[first];
  if (!qs.get("nologo") && st0 && attached[first] && st0.mount === "serial" && st0.length > 15) addLogo(model, st0, String(geom.name || "").split(/[- ]/)[0].toUpperCase());
  // Aft heat shield of each attached stage that has engines.
  for (const [k, st] of (geom.stages || []).entries()) {
    if (!attached[k] || !geom.engines.some((e) => e.element === k)) continue;
    const disk = new THREE.Mesh(new THREE.CylinderGeometry(st.radius * 0.98, st.radius * 0.98, 0.25, 40), black);
    disk.rotation.z = Math.PI / 2;
    const y0 = st.mount === "side" ? 0 : 0;
    disk.position.set(st.s0 + 0.12, y0, 0);
    if (st.mount !== "side") model.add(disk);
  }
  const engines = [];
  for (const [ei, e] of geom.engines.entries()) {
    if (!attached[e.element]) continue;
    const len = Math.max(e.pos[0] - e.exit[0], 0.2);
    const pivot = new THREE.Group();
    pivot.position.set(...e.pos);
    const re = e.exit_r, rt = re * (e.vacuum ? 0.18 : 0.42);
    const bellMat = e.vacuum ? new THREE.MeshStandardMaterial({ color: 0x2b2b2e, roughness: 0.5, metalness: 0.6,
      emissive: new THREE.Color(1, 1, 1), emissiveMap: nozzleGlowTexture(rt, re), emissiveIntensity: 0 })
      : matStd(0x262628, { roughness: 0.45, metalness: 0.75 });
    const bell = new THREE.Mesh(bellGeometry(rt, re, len), bellMat);
    bell.material.side = THREE.DoubleSide;
    pivot.add(bell);
    const flash = new THREE.Sprite(new THREE.SpriteMaterial({ map: FIRE_TEX, color: 0xffffff, transparent: true, opacity: 0,
      blending: THREE.AdditiveBlending, depthWrite: false, fog: false }));
    flash.position.set(-len - 2 * e.exit_r, 0, 0);
    flash.visible = false;
    flash.layers.enable(1);
    pivot.add(flash);
    const plume = makePlume(e);
    plume.position.set(-len, 0, 0);
    pivot.add(plume);
    model.add(pivot);
    engines.push({ e, ei, pivot, bell, plume, flash });     // ei: index into the recorded throttles
  }
  const fins = [];
  for (const [k, f] of geom.fins.entries()) {
    if (!attached[f.element]) continue;
    const span = Math.sqrt(f.area) * (f.kind === 1 ? 1.0 : 1.2), chord = f.area / span;
    const sd = new THREE.Vector3(...f.span_dir).normalize();
    const ax = new THREE.Vector3(1, 0, 0);
    let mesh;
    if (f.kind === 1) {          // grid fin: lattice normal to the body axis
      mesh = new THREE.Mesh(new THREE.PlaneGeometry(span, chord),
        new THREE.MeshStandardMaterial({ color: 0x5b5d60, metalness: 0.85, roughness: 0.35, alphaMap: GRIDTEX,
          transparent: true, alphaTest: 0.35, side: THREE.DoubleSide }));
      const tang = new THREE.Vector3().crossVectors(ax, sd);
      mesh.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(sd, tang, ax));
    } else {                     // planar fin / flap: plate containing the axis
      mesh = new THREE.Mesh(new THREE.BoxGeometry(chord, span, f.kind === 2 ? 0.25 : 0.06), f.kind === 2 ? black : white);
      const nrm = new THREE.Vector3().crossVectors(ax, sd);
      mesh.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(ax, sd, nrm));
    }
    const holder = new THREE.Group();
    holder.position.set(...f.pos);
    holder.add(mesh);
    model.add(holder);
    fins.push({ k, holder, axis: sd, base: mesh.quaternion.clone(), mesh });
  }
  const legs = [];
  if (geom.legs && attached[geom.legs.element]) {
    for (let k = 0; k < geom.legs.deployed.length; k++) {
      const m = new THREE.Mesh(new THREE.BoxGeometry(0.55, 1, 0.22), black);
      const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.65, 0.18, 16), black);
      model.add(m, foot);
      legs.push({ m, foot });
    }
  }
  const rcs = [];
  for (const r of (geom.rcs || [])) {
    if (!attached[r.element]) continue;
    for (const s of r.stations) for (let q = 0; q < 4; q++) {
      const az = Math.PI / 4 + q * Math.PI / 2;
      const puff = new THREE.Mesh(new THREE.ConeGeometry(0.5, 2.6, 12, 1, true),
        new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, depthWrite: false }));
      puff.position.set(s, (r.radius + 1.3) * Math.cos(az), (r.radius + 1.3) * Math.sin(az));
      puff.lookAt(new THREE.Vector3(s, 10 * Math.cos(az), 10 * Math.sin(az)));
      puff.rotateX(Math.PI / 2);
      puff.userData = { az, s };
      model.add(puff);
      rcs.push(puff);
    }
  }
  const pays = [];
  for (const p of geom.payload || []) {
    if (only || !attached[top] || qs.get("nopay")) continue;
    const m = new THREE.Mesh(new THREE.CylinderGeometry(p.diameter / 2, p.diameter / 2, p.length, 6),
      matStd(0xc9a24a, { metalness: 0.8, roughness: 0.35 }));
    m.rotation.z = Math.PI / 2;
    m.position.set(p.station, 0, 0);
    model.add(m);
    pays.push(m);
  }
  // Entry vehicles: the heat shield's forebody, the backshell over the lander and
  // the parachute (posed per frame in poseVehicle).
  const shieldSt = (geom.stages || []).find((x) => x.heat_shield);
  const cone = shieldSt && shieldSt.heat_shield.cd >= 1.2;           // 70 deg sphere-cone (Mars); else a sphere (Venera)
  const Rhs = shieldSt ? shieldSt.radius : 0;
  for (const [k, st] of (geom.stages || []).entries()) {
    if (!st.heat_shield || !attached[k]) continue;
    const top = st.s0 + st.length, pts = [];
    if (cone) {
      // Spherical nose (r_n = R/2) tangent to a 70 deg cone, a rounded shoulder.
      const rn = 0.5 * Rhs, a = (20 * Math.PI) / 180;
      for (let j = 0; j <= 8; j++) { const p = (a * j) / 8; pts.push([rn * Math.sin(p), rn * (1 - Math.cos(p))]); }
      const [rt, xt] = pts[pts.length - 1];
      pts.push([Rhs * 0.97, xt + (Rhs * 0.97 - rt) * Math.tan(a)]);
    } else {
      const Rs = Rhs / Math.sin(Math.PI / 3);
      for (let j = 0; j <= 12; j++) { const p = (Math.PI / 3) * j / 12; pts.push([Rs * Math.sin(p) * 0.97, Rs * (1 - Math.cos(p))]); }
    }
    const xr = pts[pts.length - 1][1];
    pts.push([Rhs, xr + 0.03 * Rhs], [Rhs * 0.96, xr + 0.07 * Rhs], [0.003, xr + 0.07 * Rhs]);
    const h = xr + 0.07 * Rhs;
    const g2 = new THREE.LatheGeometry(pts.map(([r, x]) => new THREE.Vector2(Math.max(r, 0.003), top - h + x)), 64);
    g2.rotateZ(-Math.PI / 2);
    const ablator = matStd(new THREE.Color(st.color || "#5d4037"), { roughness: 0.85, metalness: 0.0 });
    ablator.side = THREE.DoubleSide;
    model.add(new THREE.Mesh(g2, ablator));
  }
  let backshell = null, chute = null;
  for (const [k, st] of (geom.stages || []).entries()) {
    if (!st.parachute || !attached[k] || only || !shieldSt) continue;
    // Backshell: a cone (Mars) or a dome (Venera) from the shield's rim over the lander.
    const x0 = shieldSt.s0 + shieldSt.length, x1 = st.s0 + st.length + 0.1, pts = [];
    if (cone) {
      const rTop = Math.max(st.radius * 1.08, 0.4 * Rhs), rc = 0.28 * Rhs;
      pts.push([Rhs * 1.005, x0], [rTop, x1], [rc, x1], [rc, x1 + 0.22 * Rhs], [0.003, x1 + 0.22 * Rhs]);
    } else {
      for (let j = 0; j <= 12; j++) { const u = j / 12; pts.push([Rhs * 1.005 * Math.sqrt(Math.max(1 - u * u, 0)), x0 + (x1 - x0) * u]); }
    }
    const gb = new THREE.LatheGeometry(pts.map(([r, x]) => new THREE.Vector2(Math.max(r, 0.003), x)), 64);
    gb.rotateZ(-Math.PI / 2);
    const mb = matStd(0xd9d9d6, { roughness: 0.55, metalness: 0.15 });
    mb.side = THREE.DoubleSide;
    backshell = new THREE.Mesh(gb, mb);
    backshell.userData.lidWithChute = !cone;            // Venera: the lid goes when the canopy opens
    model.add(backshell);
    // Disk-gap-band canopy (C_D ~0.6 on the nominal area), its lines and riser,
    // built along +y and turned onto the body axis (it trails up the riser).
    const D0 = Math.sqrt((4 * st.parachute.cd_area) / (Math.PI * 0.6));
    const grp = new THREE.Group(), canopy = new THREE.Group();
    const rim = 0.45 * D0, capA = 0.8, Rc = rim / Math.sin(capA), band = 0.12 * D0, gap = 0.04 * D0;
    const cvs = document.createElement("canvas"); cvs.width = 512; cvs.height = 8;
    const cx = cvs.getContext("2d");
    for (let j = 0; j < 32; j++) { cx.fillStyle = j % 2 ? "#f4f1ea" : "#e0632a"; cx.fillRect(j * 16, 0, 16, 8); }
    const tex = new THREE.CanvasTexture(cvs); tex.colorSpace = THREE.SRGBColorSpace;
    const cm2 = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.85, metalness: 0, side: THREE.DoubleSide });
    const cap = new THREE.Mesh(new THREE.SphereGeometry(Rc, 48, 10, 0, Math.PI * 2, 0, capA), cm2);
    cap.position.y = -Rc * Math.cos(capA);                             // its rim at y = 0
    const bandM = new THREE.Mesh(new THREE.CylinderGeometry(rim, rim, band, 48, 1, true), cm2);
    bandM.position.y = -gap - band / 2;
    canopy.add(cap, bandM);
    const L = 1.7 * D0, nl = 24, lp = [];
    for (let j = 0; j < nl; j++) {
      const ph = (2 * Math.PI * j) / nl;
      lp.push(rim * Math.cos(ph), -gap - band, rim * Math.sin(ph), 0, -gap - band - L, 0);
    }
    const lg = new THREE.BufferGeometry(); lg.setAttribute("position", new THREE.Float32BufferAttribute(lp, 3));
    const lines = new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: 0xcfcac0 }));
    canopy.add(lines);
    const riser = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1, 6), matStd(0xcfcac0));
    grp.add(canopy, riser);
    grp.rotation.z = -Math.PI / 2;                                     // canopy axis +y -> body +x
    grp.position.set(st.parachute.station, 0, 0);
    grp.visible = false;
    model.add(grp);
    chute = { grp, canopy, riser, D0, L, offs: gap + band + L };
  }
  let cm;
  if (only) {
    const st = only.map((k) => geom.stages[k]).filter((x) => x.mount === "serial");
    cm = st.length ? st[0].s0 + 0.38 * st[0].length : 0;
  } else cm = geom.cm_station[cfg];
  model.position.x = -cm;
  g.userData = { model, legs, geom, cfg, engines, fins, rcs, fairMats, pays, cm, backshell, chute };
  setLegs(g, 1.0);
  g.traverse((o) => { if (o.material) [].concat(o.material).forEach((m) => { m.fog = false; }); });
  return g;
}
function setLegs(g, frac) {
  const { legs, geom } = g.userData;
  if (!legs.length) return;
  const L = geom.legs;
  legs.forEach((o, k) => {
    const dep = L.deployed[k], sto = L.stowed[k];
    const foot = new THREE.Vector3(...sto.map((v, i) => v + (dep[i] - v) * frac));
    const dir2 = new THREE.Vector3(0, dep[1], dep[2]).normalize();
    const att = new THREE.Vector3(L.attach, dir2.y * (L.radius + 0.12), dir2.z * (L.radius + 0.12));
    const d = foot.clone().sub(att);
    o.m.scale.set(1, d.length(), 1);
    o.m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize());
    o.m.position.copy(att.clone().add(foot).multiplyScalar(0.5));
    o.foot.position.copy(foot);
    o.foot.rotation.z = Math.PI / 2;
    o.foot.visible = frac > 0.3;
  });
}
function poseVehicle(g, f, t) {
  const u = g.userData;
  const nLit = (f.throttle || []).filter((x) => x > 0.01).length;
  u.engines.forEach((en) => {
    const thr = (f.throttle || [])[en.ei] || 0;
    // Start fireball: the last start of this engine at or before t.
    const starts = IGN[en.ei] || [];
    let t_ig = -1e9;
    for (const s of starts) if (s <= t) t_ig = s;
    const tau = t - t_ig, vacF = clamp(1 - (f.p_amb ?? 0) / 5e4, 0, 1);
    en.flash.visible = tau >= 0 && tau < 2.5 && (f.throttle || []).length > 0;
    if (en.flash.visible) {
      en.flash.scale.setScalar(en.e.exit_r * (3 + (4 + 14 * vacF) * tau));
      en.flash.material.opacity = 0.9 * Math.exp(-tau / (0.35 + 0.5 * vacF)) * Math.min(tau / 0.05, 1);
    }
    setPlume(en.plume, thr, f.p_amb ?? 0, t, nLit, f.speed_rel ?? f.speed ?? 0);
    if (en.e.gimbaled && f.gimbal) {
      const gm = en.e.gimbal_max || 0.09;
      en.pivot.rotation.set(0, -(f.gimbal[1] || 0) * gm, (f.gimbal[0] || 0) * gm);
    }
    if (en.e.vacuum) {
      // Wall temperature: radiative equilibrium T ~ q^0.25 ~ (chamber pressure)^0.25,
      // reached with the wall's thermal time constant (and cooling after cutoff).
      const Teq = thr > 0.01 ? NOZZLE_T * Math.pow(thr, 0.25) : 300;
      const dtw = t - (en.tw ?? -1e9);
      en.Tw = Math.abs(dtw) > 3 * NOZZLE_TAU || en.Tw === undefined ? Teq : en.Tw + (Teq - en.Tw) * Math.min(Math.max(dtw, 0) / NOZZLE_TAU, 1);
      en.tw = t;
      en.bell.material.emissiveIntensity = 2.5 * planck(en.Tw, 610) / planck(NOZZLE_T, 610);
    }
  });
  u.fins.forEach((fn) => {
    const d = (f.fins || [])[fn.k] || 0;
    fn.mesh.quaternion.copy(new THREE.Quaternion().setFromAxisAngle(fn.axis, d).multiply(fn.base));
  });
  setLegs(g, f.legs ?? 1);
  const c = f.rcs || [];
  u.rcs.forEach((p) => {
    const ca = Math.cos(p.userData.az), sa = Math.sin(p.userData.az);
    const lat = Math.abs((c[1] || 0) * sa) + Math.abs((c[2] || 0) * ca) + Math.abs((c[3] || 0) * ca) + Math.abs((c[4] || 0) * sa)
      + Math.abs(c[0] || 0) * 0.5 + Math.abs(c[5] || 0) * 0.6;
    p.material.opacity = clamp(lat, 0, 1) * 0.55 * (0.7 + 0.3 * Math.random());
  });
  const cs = f.chute_state ?? 0;
  if (u.backshell) u.backshell.visible = u.backshell.userData.lidWithChute ? cs === 0 : cs !== 3;
  if (u.chute) {
    // Inflating: the canopy opens out of the lines as the riser stretches.
    const fr = cs === 1 ? clamp(f.chute ?? 0, 0, 1) : 0, ch = u.chute;
    ch.grp.visible = fr > 0;
    if (fr > 0) {
      const reach = 0.25 + 0.75 * Math.min(1, fr * 2.5), open = 0.12 + 0.88 * fr;
      const dist = (0.9 * ch.D0 + ch.offs) * reach;
      ch.canopy.scale.set(open, 0.6 + 0.4 * fr, open);
      ch.canopy.position.y = dist;
      const rl = Math.max(dist - ch.offs * (0.6 + 0.4 * fr), 0.1);
      ch.riser.scale.set(1, rl, 1);
      ch.riser.position.y = rl / 2;
    }
  }
  u.fairMats.forEach((m) => { m.visible = (f.fairing ?? 1) > 0; });
  u.pays.forEach((m, k) => { m.visible = (f.fairing ?? 1) <= 0 && ((f.pay || [])[k] ?? 1) > 0; });
}

// --------------------------------------------------------- exhaust trail
// One tube along the flown path; each ring knows when it was emitted and the
// shader grows and fades it with age (no per-frame geometry updates).
// Recorded steady wind [surface, peak, jet altitude, jet width, direction rad, veer rad/m] (calm if none).
const WIND = [0, 0, 12000, 6000, 0, 0];
function buildTrail(frames, kind) {
  const ring = 14, pts = [];
  let last = -1e9;
  for (const f of frames) {
    // Climbing flight from just above the pad, or fast flight: a slow landing
    // burn raises a cloud at the pad instead.
    const climbing = f.venu && f.venu[2] > 5 && f.alt > 40;
    if (!f.enu || f.thrust <= 0 || f.alt > (SUN_EL < 0 ? 170000 : 75000) || (!climbing && (f.speed_rel ?? f.speed) < 150)) continue;
    if (f.t - last < 0.4) continue;
    last = f.t;
    pts.push(f);
  }
  if (pts.length < 3) return null;
  const n = pts.length, P = new Float32Array(n * ring * 3), D = new Float32Array(n * ring * 3), T = new Float32Array(n * ring),
        A = new Float32Array(n * ring), idx = [];
  for (let i = 0; i < n; i++) {
    const c = toThree(pts[i].enu);
    const nb = toThree(pts[Math.min(i + 1, n - 1)].enu), pb = toThree(pts[Math.max(i - 1, 0)].enu);
    const tg = nb.clone().sub(pb).normalize();
    const a = Math.abs(tg.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
    const b1 = new THREE.Vector3().crossVectors(tg, a).normalize(), b2 = new THREE.Vector3().crossVectors(tg, b1);
    for (let k = 0; k < ring; k++) {
      const ang = 2 * Math.PI * k / ring, d = b1.clone().multiplyScalar(Math.cos(ang)).addScaledVector(b2, Math.sin(ang));
      const j = i * ring + k;
      P.set([c.x, c.y, c.z], j * 3); D.set([d.x, d.y, d.z], j * 3); T[j] = pts[i].t; A[j] = pts[i].alt;
    }
  }
  for (let i = 0; i < n - 1; i++) for (let k = 0; k < ring; k++) {
    const a = i * ring + k, b = i * ring + (k + 1) % ring, c2 = a + ring, d2 = b + ring;
    idx.push(a, b, c2, b, d2, c2);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(P, 3));
  g.setAttribute("aDir", new THREE.BufferAttribute(D, 3));
  g.setAttribute("aT", new THREE.BufferAttribute(T, 1));
  g.setAttribute("aAlt", new THREE.BufferAttribute(A, 1));
  g.setIndex(idx);
  const dark = kind === "kerolox" ? 0.82 : 1.0;
  const mat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide,
    uniforms: { uTime: { value: 0 }, uSun: { value: sunDir }, uShade: { value: dark }, uHs: { value: H_SHADOW }, uWind: { value: WIND }, uSkyL: { value: new THREE.Vector3() },
                uFade: { value: new THREE.Vector2(...(SUN_EL < 0 ? [120000, 170000] : [38000, 75000])) } },
    vertexShader: VH + `attribute vec3 aDir; attribute float aT, aAlt; uniform float uTime; uniform float uWind[6];
      varying float vAge; varying float vAlt; varying vec3 vN; varying vec3 vV;
      void main() { vAge = uTime - aT; vAlt = aAlt;
        float spread = 1.0 + aAlt / 9000.0;
        float r = vAge < 0.0 ? 0.0 : 2.0 + 2.6 * spread * sqrt(vAge) + 0.35 * spread * vAge;
        // The trail drifts with the wind at its altitude (jet profile, veering with height).
        float ws = uWind[0] + (uWind[1] - uWind[0]) * exp(-pow((aAlt - uWind[2]) / uWind[3], 2.0));
        float wd = uWind[4] + uWind[5] * max(aAlt, 0.0);
        vec3 drift = vec3(ws * sin(wd), 0.0, -ws * cos(wd)) * max(vAge, 0.0);
        vec3 p = position + aDir * r + drift; vN = normalize(normalMatrix * aDir);
        vec4 mv = modelViewMatrix * vec4(p, 1.0); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv;` + VT + `}`,
    fragmentShader: FH + `uniform vec3 uSun, uSkyL; uniform vec2 uFade; uniform float uShade, uHs; varying float vAge; varying float vAlt; varying vec3 vN; varying vec3 vV;
      void main() {` + FT + `
        if (vAge < 0.6) discard;
        float face = abs(dot(normalize(vN), normalize(vV)));
        float a = 0.62 * exp(-vAge / 140.0) * (1.0 - smoothstep(uFade.x, uFade.y, vAlt)) * smoothstep(0.6, 3.0, vAge) * pow(face, 0.8);
        float lit = 0.55 + 0.45 * max(dot(normalize(vN), uSun), 0.0);
        vec3 c = mix(vec3(0.62, 0.60, 0.58) * uShade, vec3(0.97, 0.97, 1.0), smoothstep(2000.0, 15000.0, vAlt)) * lit;
        // In the Earth's shadow only the sky lights it (the twilight's blue, the moon);
        // above the shadow it is sunlit against the night sky.
        c = mix(c * 0.03 + uSkyL * lit, c, smoothstep(uHs - 4000.0, uHs + 6000.0, vAlt));
        gl_FragColor = vec4(c, a);
      }`,
  });
  const m = new THREE.Mesh(g, mat);
  m.frustumCulled = false;
  return m;
}
// Clouds of steam and exhaust at liftoff and at an Earth landing, or dust
// blown off the ground elsewhere: camera-facing puffs (instanced quads, so
// they can grow to any size on screen) with ragged edges, lit by the sun on
// one side and by the flame from below while it is close. Each puff moves as
// a function of its age: ejected along a direction and slowed by drag (time
// constant tau), buoyant rise, wind, and ballistic flight where there is no air.
// The deluge water and the exhaust leave a launch mount mostly through the
// flame trench (to the east here, TRENCH), building the long cloud on one side of the pad.
const TRENCH = new THREE.Vector3(1, 0, 0);
// ?smoke=soft: the cloud of a concrete landing zone as many small, thin, soft-edged puffs that rise and spread.
const SMOKE_SOFT = qs.get("smoke") === "soft";
function buildBillow(center, tStart, kind, opt = {}) {
  const P = [];                  // dir xyz, speed, t0, size, seed, tau
  const R = Math.random;
  const push = (v, sp, t0, sz, tau) => { v.normalize(); P.push(v.x, v.y, v.z, sp, t0, sz, R(), tau); };
  if (kind === "launch") {
    for (let i = 0; i < 900; i++) {            // out of the trench exit
      const a = Math.atan2(TRENCH.z, TRENCH.x) + (R() - 0.5) * 0.9, v = new THREE.Vector3(Math.cos(a), 0.04 + 0.22 * R(), Math.sin(a));
      push(v, 18 + 45 * R(), 12 * R() * R(), 12 + 18 * R(), 5 + 3 * R());
    }
    for (let i = 0; i < 500; i++) {            // around the mount
      const a = R() * Math.PI * 2, v = new THREE.Vector3(Math.sin(a), 0.1 + 0.6 * R(), Math.cos(a));
      push(v, 6 + 22 * R(), 8 * R() * R(), 9 + 14 * R(), 4);
    }
  } else if (kind === "steam") {
    // The jet only raises much once it is close (its pressure on the ground goes
    // as 1/h^2): most puffs leave in the last seconds before touchdown. A deck
    // (wet, sooty) smokes more than a dry concrete landing zone.
    const soft = SMOKE_SOFT && opt.land;
    const n = soft ? 900 : opt.land ? 260 : 520, big = opt.land ? 0.6 : 1.0;
    for (let i = 0; i < n; i++) {
      const a = R() * Math.PI * 2, v = new THREE.Vector3(Math.sin(a), opt.land ? 0.02 + (soft ? 0.16 : 0.1) * R() : 0.05 + 0.35 * R(), Math.cos(a));
      push(v, 12 + 30 * R(), (opt.span || 6) * (1 - Math.pow(R(), 3)), soft ? (3 + 8 * R()) * 0.8 : (5 + 10 * R()) * big, 3);
    }
  } else if (opt.airless) {
    // No air: the jet strips grains off in a sheet a degree or less off the ground
    // at hundreds of m/s (Apollo films: radial streaks, the ground seen through a
    // haze), gone from sight within a second or two; while the engine fires low.
    for (let i = 0; i < 900; i++) {
      const a = R() * Math.PI * 2, v = new THREE.Vector3(Math.sin(a), 0.003 + 0.015 * R(), Math.cos(a));
      push(v, 120 + 400 * R(), (opt.span || 5) * R(), 0.6 + 1.4 * R(), 1e4);
    }
  } else {                                      // dust in thin air: low, slowed, lingering
    for (let i = 0; i < 420; i++) {
      const a = R() * Math.PI * 2, v = new THREE.Vector3(Math.sin(a), 0.03 + 0.18 * R(), Math.cos(a));
      push(v, 25 + 60 * R(), (opt.span || 5) * R(), 2.5 + 6 * R(), 2.5);
    }
  }
  const n = P.length / 8;
  const base = new THREE.PlaneGeometry(1, 1);
  const g = new THREE.InstancedBufferGeometry();
  g.index = base.index;
  g.setAttribute("position", base.attributes.position);
  const A = new Float32Array(n * 4), B = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) { A.set(P.slice(i * 8, i * 8 + 4), i * 4); B.set(P.slice(i * 8 + 4, i * 8 + 8), i * 4); }
  g.setAttribute("aA", new THREE.InstancedBufferAttribute(A, 4));
  g.setAttribute("aB", new THREE.InstancedBufferAttribute(B, 4));
  g.instanceCount = n;
  const dust = kind === "dust";
  const col = new THREE.Vector3(...(opt.color || (dust ? [0.55, 0.5, 0.45] : [0.96, 0.96, 0.95])));
  const life = kind === "launch" ? 150 : kind === "steam" ? 60 : opt.airless ? 1.5 : 30;
  const mat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    uniforms: { uTime: { value: -1 }, uC: { value: center }, uCol: { value: col }, uSunV: { value: new THREE.Vector3(0, 1, 0) },
                uRise: { value: dust ? (opt.airless ? 0 : 0.4) : opt.land ? (SMOKE_SOFT ? 1.6 : 0.8) : 3.0 }, uGrav: { value: opt.airless ? opt.g || 1.6 : 0 },
                uGrow: { value: dust ? (opt.airless ? 0.05 : 0.25) : SMOKE_SOFT && opt.land ? 0.62 : 0.42 }, uLife: { value: life }, uWind: { value: new THREE.Vector3(...(opt.airless ? [0, 0, 0] : [1.6, 0, 0.8])) },
                uFireI: { value: 0 }, uFire: { value: new THREE.Vector3(1.0, 0.55, 0.22) }, uAmb: { value: 1 },
                uSunT: { value: new THREE.Vector3(SUN_COLOR.r, SUN_COLOR.g, SUN_COLOR.b) }, uGlow: { value: 0 },
                uOp: { value: opt.airless ? 0.35 : SMOKE_SOFT && opt.land ? 0.34 : 0.8 }, uSoft: { value: SMOKE_SOFT && opt.land ? 1 : 0 } },
    vertexShader: VH + `attribute vec4 aA, aB; uniform float uTime, uRise, uGrav, uGrow, uLife; uniform vec3 uC, uWind;
      varying vec2 vUv; varying float vA; varying float vAge; varying float vSeed;
      void main() { float age = uTime - aB.x, a = max(age, 0.0), tau = aB.w;
        vUv = position.xy; vAge = age; vSeed = aB.z;
        float sz = aB.y * (1.0 + uGrow * sqrt(a) + 0.02 * a);
        float d = aA.w * tau * (1.0 - exp(-a / tau));
        vec3 p = uC + aA.xyz * d + uWind * a + vec3(0.0, uRise * a - 0.5 * uGrav * a * a, 0.0);
        p.y = max(p.y, uC.y + 0.3 * sz);                       // resting on the ground
        vA = age < 0.0 ? 0.0 : smoothstep(0.0, 0.5, a) * (1.0 - smoothstep(0.35 * uLife, uLife, a));
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        mv.xy += position.xy * sz;
        gl_Position = projectionMatrix * mv;` + VT + `}`,
    fragmentShader: FH + NOISE + `uniform vec3 uCol, uSunV, uFire, uSunT; uniform float uFireI, uAmb, uGlow, uOp, uSoft;
      varying vec2 vUv; varying float vA; varying float vAge; varying float vSeed;
      void main() {` + FT + `
        vec2 q = vUv * 2.0; float r = length(q);
        float n = fbm(q * 1.6 + vSeed * 37.0), n2 = fbm(q * 4.5 + vSeed * 11.0);
        // Billows within billows: a crisp, lumpy edge (fine noise) on the big lobes (?smoke=soft: a soft edge).
        float dens = uSoft > 0.5 ? smoothstep(1.0, 0.25, r + 0.45 * (n - 0.5) + 0.25 * (n2 - 0.5)) * (0.55 + 0.45 * n2)
                                 : smoothstep(0.95, 0.72, r + 0.5 * (n - 0.5) + 0.22 * (n2 - 0.5));
        if (dens * vA < 0.003) discard;
        // A lumpy sphere for the lighting: bright cauliflower tops, blue-grey shade.
        vec3 N = normalize(vec3(q * 0.85 + (n - 0.5) * 0.7 + (n2 - 0.5) * 0.45, sqrt(max(1.0 - r * r, 0.08))));
        float ld = dot(N, normalize(uSunV));
        // Skylight plus direct sun, the sun's share coloured (and dimmed) by its path
        // through the air: a cloud against a low sun is lit by the sky alone.
        vec3 c = uCol * (0.48 + 0.62 * max(ld, 0.0) * uSunT);
        c *= mix(vec3(0.72, 0.78, 0.90), vec3(1.0), smoothstep(-0.25, 0.45, ld));
        // Daylight (dark at night), the flame lighting the young cloud next to it, and
        // after dark the whole cloud glowing orange from below while the engines fire
        // (uGlow: night x the exposure relative to the night's; a camera stopped down
        // for a bright dawn sky does not see it).
        c *= mix(0.03, 1.0, uAmb);
        c += uFire * uFireI * (exp(-max(vAge, 0.0) / 2.5) * (0.5 + 0.8 * n) + uGlow * 1.1 * (0.4 + 0.6 * n) * (0.6 + 0.4 * (1.0 - vUv.y)));
        gl_FragColor = vec4(c, vA * dens * uOp);
      }`,
  });
  const m = new THREE.Mesh(g, mat);
  m.frustumCulled = false;
  m.userData.tStart = tStart;
  return m;
}
// Condensation collar around the vehicle in the transonic regime.
function buildVaporCone() {
  const g = new THREE.CylinderGeometry(1, 2.6, 1, 40, 8, true);
  const m = new THREE.Mesh(g, new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, side: THREE.DoubleSide,
    uniforms: { uI: { value: 0 }, uTime: { value: 0 } },
    vertexShader: VH + `varying vec2 vUv; varying vec3 vN; varying vec3 vV; void main() { vUv = uv; vN = normalize(normalMatrix * normal);
      vec4 mv = modelViewMatrix * vec4(position, 1.0); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv;` + VT + `}`,
    fragmentShader: FH + NOISE + `uniform float uI, uTime; varying vec2 vUv; varying vec3 vN; varying vec3 vV; void main() {` + FT + `
      float f = 1.0 - abs(dot(normalize(vN), normalize(vV)));
      float n = fbm(vec2(vUv.x * 18.0, vUv.y * 4.0 - uTime * 3.0));
      float a = uI * smoothstep(0.0, 0.35, vUv.y) * (1.0 - smoothstep(0.6, 1.0, vUv.y)) * (0.35 + 0.65 * n) * (0.4 + 0.6 * f);
      gl_FragColor = vec4(vec3(0.96), a * 0.55); }`,
  }));
  m.frustumCulled = false;
  return m;
}
// Glow of the shock layer on the leading end during entry heating.
function buildShockGlow() {
  const m = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 16, 0, Math.PI * 2, 0, Math.PI / 2), new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
    uniforms: { uI: { value: 0 } },
    vertexShader: VH + `varying vec3 vN; varying vec3 vV; void main() { vN = normalize(normalMatrix * normal);
      vec4 mv = modelViewMatrix * vec4(position, 1.0); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv;` + VT + `}`,
    fragmentShader: FH + `uniform float uI; varying vec3 vN; varying vec3 vV; void main() {` + FT + `
      float f = pow(abs(dot(normalize(vN), normalize(vV))), 0.6); gl_FragColor = vec4(vec3(1.0, 0.42, 0.12) * f * uI * 2.5, f * uI); }`,
  }));
  m.frustumCulled = false;
  return m;
}

// --------------------------------------------------------------- replay
let data = null, frames = [], events = [], vehicle = null, trail = null, billows = [], vapor = null, shock = null;
// Reference telemetry of a real flight (SpaceXtract: time [s], velocity [m/s], altitude [km],
// downrange_distance [km]), compared at the same T+ and drawn as a ghost trajectory.
let ref = null;
const interp = (x, xs, ys) => { if (x <= xs[0]) return ys[0]; if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  let lo = 0, hi = xs.length - 1; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= x) lo = m; else hi = m; }
  return ys[lo] + (ys[hi] - ys[lo]) * (x - xs[lo]) / Math.max(xs[hi] - xs[lo], 1e-9); };
async function loadRef(path) {
  const r = await (await fetch(`/api/episode?path=${encodeURIComponent(path)}`)).json();
  if (!r.time) return;
  let t = r.time.map(Number);
  const v = r.velocity.map(Number);
  if (v[0] > 3) { const a0 = (v[3] - v[0]) / Math.max(t[3] - t[0], 1e-6); t = t.map((x) => x + v[0] / Math.max(a0, 1)); }
  ref = { t, v, h: r.altitude.map(Number), d: r.downrange_distance ? r.downrange_distance.map(Number) : null,
          name: (qs.get("refname") || path.split("/").pop().replace(/_(analysed|stage1).*/, "").replace(/_/g, " ")).toUpperCase() };
  if (ref.d && frames.length) {
    // Ghost path in the vertical plane of the simulated flight's heading.
    const fr = frames.find((f) => f.t - tLift > 120) || frames[frames.length - 1];
    const e = new THREE.Vector3(fr.enu[0], 0, fr.enu[1]); e.normalize();
    const pts = ref.t.map((_, i) => toThree([e.x * ref.d[i] * 1000, e.z * ref.d[i] * 1000, ref.h[i] * 1000]));
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineDashedMaterial({ color: 0xffa040, dashSize: 400, gapSize: 250, transparent: true, opacity: 0.8 }));
    line.computeLineDistances();
    world.add(line);
  }
}
let sootT = [], sootV = [];
let lastCamAlt = 0, lastCamDist = 1e9, lastEnvK = 1, TRACK_LAUNCH = null;
let released = [], playT = 0, playing = true, camMode = qs.get("cam") || "track", tLift = 0, missionStart = 0;
let lastBanner = null;
const lerp = (a, b, w) => a + (b - a) * w;
// ---- force arrows (?forces=1): the itemised forces that the Recorder logs in body axes (thrust, aerodynamics,
// RCS, gravity, contact, slosh), drawn from the centre of mass with lengths proportional to the force (the largest
// force of the episode is FORCE_LEN vehicle lengths, ?forcelen=) and labelled with their size.
// Options for figures:
//   ?fbd=1          each force at its point of application, beside the body (square to the axis and to the line of
//                   sight), with a dot where it acts on the body: thrust pushing on the engines, weight at the centre of mass,
//                   body aerodynamics at the centre of pressure "cp_aero" of the frame (the centre of mass when the
//                   frame has none), grid fins at the fin station, ground contact pushing on the feet
//   ?forcekinds=thrust,aero,fins,gravity,contact   the kinds drawn, in this order ("fins": the grid-fin share of the
//                   aerodynamic force, when the frame logs it apart from the body's "aero")
//   ?forcecol=paper the colours and names of printed force panels
//   ?forcescale=<m per MN>  a fixed scale (forces under 2 kN not drawn), ?forcebar=<kN> a scale bar of that size
//   ?forcelabel=0   no labels; ?forcefont=<px> their size
const FORCES = !!qs.get("forces"), FBD = !!qs.get("fbd");
const FORCE_ALL = [["thrust", "THRUST", 0xff8a3d], ["gravity", "GRAVITY", 0x9ad1ff], ["aero", "AERO", 0x7cffb2],
                   ["fins", "GRID FINS", 0x3fd16a], ["rcs", "RCS", 0xffd21f], ["contact", "CONTACT", 0xf0f0f0],
                   ["slosh", "SLOSH", 0xc792ea]];
const FORCE_PAPER = { thrust: ["THRUST", 0xe8590c], aero: ["BODY AERO", 0x1f5fbf], fins: ["GRID FINS", 0x2e9e44],
                      gravity: ["WEIGHT", 0x7b3fa0], contact: ["GROUND", 0xe0b000] };
const FORCE_SEL = qs.get("forcekinds") ? qs.get("forcekinds").split(",") : null;
const FORCE_KINDS = (FORCE_SEL ? FORCE_SEL.map((k) => FORCE_ALL.find((x) => x[0] === k)).filter(Boolean) : FORCE_ALL)
  .map(([k, n, c]) => (qs.get("forcecol") === "paper" && FORCE_PAPER[k] ? [k, ...FORCE_PAPER[k]] : [k, n, c]));
const FORCE_LEN = Number(qs.get("forcelen") || 0.55), FORCE_MIN = 0.01, FORCE_SCALE = Number(qs.get("forcescale") || 0);
const FORCE_LABEL = qs.get("forcelabel") !== "0", FORCE_FONT = Number(qs.get("forcefont") || 22);
const FORCE_BAR = Number(qs.get("forcebar") || 0);
let forceGroup = null, forceRef = 1, forceDivs = {}, forceBar = null;
const fmtForce = (F) => (F >= 1e6 ? `${(F / 1e6).toFixed(F >= 1e7 ? 0 : 1)} MN` : F >= 1e3 ? `${(F / 1e3).toFixed(F >= 1e4 ? 0 : 1)} kN` : `${F.toFixed(0)} N`);
const Y_UP = new THREE.Vector3(0, 1, 0);
function buildForces() {
  forceGroup = new THREE.Group();
  forceRef = 1;
  for (const fr of frames) for (const [k] of FORCE_KINDS) if (fr.forces && fr.forces[k]) forceRef = Math.max(forceRef, Math.hypot(...fr.forces[k]));
  const L = Math.max(data.rocket.length, 12);
  const box = document.createElement("div"); box.id = "forcelabels";
  box.style.cssText = "position:fixed;inset:0;pointer-events:none;z-index:40;font-family:'Barlow Semi Condensed',system-ui,sans-serif";
  document.body.appendChild(box);
  const rs = FBD ? 0.011 : 0.016, rh = FBD ? 0.030 : 0.042, lh = FBD ? 0.075 : 0.10;
  // A dark rim (the back faces of a wider copy, drawn first) keeps an arrow readable on sky and ground alike.
  const rim = new THREE.MeshBasicMaterial({ color: 0x0b0d10, depthTest: false, transparent: true, opacity: 0.6, side: THREE.BackSide, fog: false });
  for (const [k, , col] of FORCE_KINDS) {
    const mat = new THREE.MeshBasicMaterial({ color: col, depthTest: false, transparent: true, opacity: 0.97, fog: false });
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(L * rs, L * rs, 1, 16), mat);
    const head = new THREE.Mesh(new THREE.ConeGeometry(L * rh, L * lh, 24), mat);
    shaft.renderOrder = head.renderOrder = 22;
    const g = new THREE.Group(); g.add(shaft, head);
    if (FBD) {
      const rS = new THREE.Mesh(shaft.geometry, rim), rH = new THREE.Mesh(head.geometry, rim);
      rS.scale.set(1.6, 1.0, 1.6); rH.scale.set(1.3, 1.12, 1.3); rS.renderOrder = rH.renderOrder = 21;
      shaft.add(rS); head.add(rH);
    }
    const dot = new THREE.Mesh(new THREE.SphereGeometry(L * 0.013, 16, 12), mat);
    const link = new THREE.Mesh(new THREE.CylinderGeometry(L * 0.0035, L * 0.0035, 1, 8), mat);
    dot.renderOrder = link.renderOrder = 22;
    dot.visible = link.visible = FBD;
    g.userData = { shaft, head, L, hl: L * lh, dot, link };
    forceGroup.add(g, dot, link); forceGroup.userData[k] = g;
    const d = document.createElement("div");
    d.style.cssText = `position:absolute;font-size:${FORCE_FONT}px;letter-spacing:0.10em;font-weight:500;white-space:nowrap;color:#${col.toString(16).padStart(6, "0")};text-shadow:0 0 6px #000,0 0 3px #000,0 0 1px #000`;
    if (!FORCE_LABEL) d.style.visibility = "hidden";
    box.appendChild(d); forceDivs[k] = d;
  }
  if (FORCE_BAR && FORCE_SCALE) {
    forceBar = document.createElement("div");
    forceBar.style.cssText = `position:absolute;left:28px;bottom:${document.body.classList.contains("nohud") ? 26 : 150}px;color:#f4f7fa;font-size:${FORCE_FONT}px;letter-spacing:0.08em;text-shadow:0 0 6px #000`;
    forceBar.innerHTML = `<div class="bar" style="height:6px;border:2px solid #f4f7fa;border-top:none;box-shadow:0 0 4px #000"></div><div style="margin-top:4px">${FORCE_BAR >= 1000 ? FORCE_BAR / 1000 + " MN" : FORCE_BAR + " kN"}</div>`;
    box.appendChild(forceBar);
  }
  scene.add(forceGroup);
}
function placeLink(m, a, b) {
  const v = b.clone().sub(a), n = v.length();
  m.visible = n > 1e-3;
  if (!m.visible) return;
  m.scale.set(1, n, 1); m.position.copy(a).addScaledVector(v, 0.5);
  m.quaternion.setFromUnitVectors(Y_UP, v.divideScalar(n));
}
function updateForces(f) {
  if (!FORCES || !data || !frames.length) return;
  if (!forceGroup) buildForces();
  forceGroup.position.set(0, 0, 0);
  forceGroup.quaternion.copy(f._q);
  forceGroup.updateMatrixWorld(true);
  const W = renderer.domElement.clientWidth, H = renderer.domElement.clientHeight;
  const geo = data.rocket, R = Math.max(...geo.stages.map((s) => s.radius || 0), 0.5);
  const cm = vehicle ? vehicle.userData.cm : (f.cm ?? geo.length / 2);          // (where the model is placed)
  // Across the axis and square to the line of sight, in body axes; its sign on the screen places the labels.
  const camL = forceGroup.worldToLocal(camera.position.clone());
  const side = new THREE.Vector3(1, 0, 0).cross(camL);
  if (side.lengthSq() < 1e-6) side.set(0, 1, 0); else side.normalize();
  const o2 = new THREE.Vector3().applyMatrix4(forceGroup.matrixWorld).project(camera);
  const s2 = side.clone().applyMatrix4(forceGroup.matrixWorld).project(camera);
  const right = s2.x >= o2.x ? 1 : -1;
  const finX = geo.fins && geo.fins.length ? geo.fins.reduce((a, b) => a + b.pos[0], 0) / geo.fins.length : geo.length * 0.95;
  const engX = geo.engines && geo.engines.length ? geo.engines[0].pos[0] : 0;
  const footX = geo.legs && geo.legs.deployed ? geo.legs.deployed[0][0] : 0;
  // [station, side (+1, -1; 0 on the axis), pushes (the arrow ends at the point)]
  // (thrust pushes on the engines from below, clear of the body; aerodynamics on one side, the weight on the other)
  const at = { thrust: [engX, 1, true], gravity: [cm, -1, false], aero: [f.cp_aero ?? cm, 1, false], fins: [finX, 1, false],
               rcs: [geo.length * 0.9, 1, false], slosh: [cm, 1, false], contact: [footX, 0, true] };
  for (const [k, name] of FORCE_KINDS) {
    const g = forceGroup.userData[k], d = forceDivs[k], v = f.forces && f.forces[k];
    const F = v ? Math.hypot(...v) : 0;
    const on = F > (FORCE_SCALE ? 2000 : FORCE_MIN * forceRef);
    g.visible = on; d.style.display = on ? "" : "none";
    const { shaft, head, L, hl, dot, link } = g.userData;
    dot.visible = link.visible = on && FBD;
    if (!on) continue;
    const dir = new THREE.Vector3(v[0], v[1], v[2]).normalize();
    const len = FORCE_SCALE ? Math.max(FORCE_SCALE * F / 1e6, hl * 1.4) : Math.max(L * FORCE_LEN * F / forceRef, L * 0.12);
    shaft.scale.set(1, Math.max(len - hl, 1e-3), 1); shaft.position.set(0, (len - hl) / 2, 0);
    head.position.set(0, len - hl / 2, 0);
    let tail = new THREE.Vector3(), sgn = 1;
    if (FBD) {
      const [x, s, push] = at[k];
      sgn = s || 1;
      const p = new THREE.Vector3(x - cm, 0, 0);
      const end = p.clone().addScaledVector(side, s * (R + 0.06 * L));
      tail = push ? end.clone().addScaledVector(dir, -len) : end;
      dot.position.copy(p).addScaledVector(side, s * R);
      placeLink(link, dot.position, end);
    }
    g.position.copy(tail);
    g.quaternion.setFromUnitVectors(Y_UP, dir);
    const tip = tail.clone().addScaledVector(dir, FBD && at[k][2] ? 0 : len).applyMatrix4(forceGroup.matrixWorld).project(camera);
    if (tip.z > 1) { d.style.display = "none"; continue; }
    d.style.left = `${(tip.x + 1) / 2 * W}px`; d.style.top = `${(1 - tip.y) / 2 * H}px`;
    d.style.transform = sgn * right > 0 || !FBD ? "translate(10px,-50%)" : "translate(calc(-100% - 10px),-50%)";
    d.textContent = `${name} ${fmtForce(F)}`;
  }
  if (forceBar) {
    // Length on the screen of FORCE_BAR kN at the distance of the vehicle.
    const r = new THREE.Vector3(1, 0, 0).applyQuaternion(camera.quaternion).multiplyScalar(FORCE_SCALE * FORCE_BAR / 1000);
    const a = new THREE.Vector3().project(camera), b = r.project(camera);
    forceBar.querySelector(".bar").style.width = `${Math.abs(b.x - a.x) / 2 * W}px`;
  }
}
// ---- wind and path
//   ?windarrows=1   the steady wind of the flight ("wind_profile" of the scene: height, east, north) as arrows on a
//                   lattice of ?windgrid= m (60) fixed to the ground: the lattice points within half a cell of the vertical
//                   plane through the vehicle square to the line of sight, ?windcells= cells to each side (3) and up and
//                   down (2); ?windscale= m of arrow per m/s (1.2), ?windcol= colour (1abfe6)
//   ?path=1         the flown path of the centre of mass up to the moment shown, ?pathw= px (2.5)
const WINDARROWS = !!qs.get("windarrows"), WIND_GRID = Number(qs.get("windgrid") || 60), WIND_CELLS = Number(qs.get("windcells") || 3);
const WIND_SCALE = Number(qs.get("windscale") || 1.2), WIND_COL = parseInt(qs.get("windcol") || "1abfe6", 16);
let windPool = null;
function windProfileAt(h) {
  const P = data.wind_profile;
  if (!P || !P.length) return [0, 0];
  if (h <= P[0][0]) return [P[0][1], P[0][2]];
  for (let i = 1; i < P.length; i++) if (h <= P[i][0]) {
    const w = (h - P[i - 1][0]) / (P[i][0] - P[i - 1][0]);
    return [lerp(P[i - 1][1], P[i][1], w), lerp(P[i - 1][2], P[i][2], w)];
  }
  return [P[P.length - 1][1], P[P.length - 1][2]];
}
function updateWindArrows(f) {
  if (!WINDARROWS || !data) return;
  const L = Math.max(data.rocket.length, 12);
  if (!windPool) {
    windPool = [];
    const mat = new THREE.MeshBasicMaterial({ color: WIND_COL, transparent: true, opacity: 0.8, fog: false });
    const n = (2 * WIND_CELLS + 1) * 5 * 2;
    for (let i = 0; i < n; i++) {
      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(L * 0.006, L * 0.006, 1, 8), mat);
      const head = new THREE.Mesh(new THREE.ConeGeometry(L * 0.018, L * 0.05, 12), mat);
      const g = new THREE.Group(); g.add(shaft, head); g.visible = false; g.userData = { shaft, head, hl: L * 0.05 };
      scene.add(g); windPool.push(g);
    }
  }
  // the line of sight, level, in ENU; the lattice plane square to it
  const cv = camera.position.clone();                       // camera from the vehicle (three: x east, y up, -z north)
  let dE = cv.x, dN = -cv.z;
  const dl = Math.hypot(dE, dN) || 1; dE /= dl; dN /= dl;
  const pE = f.enu[0], pN = f.enu[1], pU = f.alt;
  const G = WIND_GRID, pts = [];
  const iE0 = Math.round((pE - 4 * G) / G), iE1 = Math.round((pE + 4 * G) / G);
  const iN0 = Math.round((pN - 4 * G) / G), iN1 = Math.round((pN + 4 * G) / G);
  const iU0 = Math.max(Math.round(pU / G) - 2, 0), iU1 = Math.round(pU / G) + 2;
  for (let a = iE0; a <= iE1; a++) for (let b = iN0; b <= iN1; b++) {
    const e = a * G - pE, nn = b * G - pN;
    if (Math.abs(e * dE + nn * dN) > G / 2) continue;                       // the lattice plane through the vehicle
    if (Math.abs(-e * dN + nn * dE) > WIND_CELLS * G + 1) continue;         // across the view
    for (let c = iU0; c <= iU1; c++) if (c * G > 8) pts.push([e, nn, c * G]);
  }
  windPool.forEach((g, i) => {
    const q = pts[i];
    g.visible = !!q;
    if (!q) return;
    const [wE, wN] = windProfileAt(q[2]), sp = Math.hypot(wE, wN);
    if (sp < 0.5) { g.visible = false; return; }
    const len = Math.max(WIND_SCALE * sp, g.userData.hl * 1.5), dir = new THREE.Vector3(wE / sp, 0, -wN / sp);
    const { shaft, head, hl } = g.userData;
    shaft.scale.set(1, len - hl, 1); shaft.position.set(0, (len - hl) / 2, 0); head.position.set(0, len - hl / 2, 0);
    g.quaternion.setFromUnitVectors(Y_UP, dir);
    g.position.set(q[0], q[2] - pU, -q[1]).addScaledVector(dir, -len / 2);
  });
}
let pathLine = null, pathT = [];
function updatePath(f) {
  if (!qs.get("path") || !data) return;
  const W = renderer.domElement.clientWidth, H = renderer.domElement.clientHeight;
  if (!pathLine) {
    const pos = [];
    pathT = [];
    for (const fr of frames) { const v = toThree(fr.enu); pos.push(v.x, v.y, v.z); pathT.push(fr.t); }
    const g = new LineGeometry(); g.setPositions(pos);
    const mat = new LineMaterial({ color: 0xffffff, linewidth: Number(qs.get("pathw") || 2.5), transparent: true, opacity: 0.85, depthTest: false, fog: false });
    pathLine = new Line2(g, mat); pathLine.computeLineDistances(); pathLine.renderOrder = 15; pathLine.frustumCulled = false;
    world.add(pathLine);
  }
  pathLine.material.resolution.set(W, H);
  // up to the moment shown, stopping half a vehicle length short of the centre of mass
  const L = data.rocket.length;
  let k = 0;
  while (k < pathT.length - 1 && pathT[k + 1] <= f.t) k++;
  while (k > 0 && Math.hypot(frames[k].enu[0] - f.enu[0], frames[k].enu[1] - f.enu[1], frames[k].enu[2] - f.enu[2]) < 0.5 * L) k--;
  pathLine.geometry.instanceCount = Math.max(k, 0);
  pathLine.visible = k > 0;
}
function frameAt(t) {
  let lo = 0, hi = frames.length - 1;
  const end = (a) => ({ ...a, _q: quatOf(a.q_enu || a.q) });     // before the first or after the last frame
  if (t <= frames[0].t) return end(frames[0]);
  if (t >= frames[hi].t) return end(frames[hi]);
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (frames[mid].t <= t) lo = mid; else hi = mid; }
  const a = frames[lo], b = frames[hi], w = (t - a.t) / Math.max(b.t - a.t, 1e-9);
  const f = { ...a, t };
  for (const k of ["alt", "speed", "speed_rel", "mach", "qdyn", "thrust", "mass", "legs", "heat", "base_T", "p_amb", "g_load", "alpha", "slosh", "bend", "bend_hz", "dust", "crater", "cm", "cp_aero"]) {
    if (typeof a[k] === "number" && typeof b[k] === "number") f[k] = lerp(a[k], b[k], w);
  }
  if (a.enu && b.enu) f.enu = a.enu.map((v, i) => lerp(v, b.enu[i], w));
  if (a.venu && b.venu) f.venu = a.venu.map((v, i) => lerp(v, b.venu[i], w));
  for (const k of ["throttle", "gimbal", "fins", "rcs"]) if (a[k] && b[k]) f[k] = a[k].map((v, i) => lerp(v, b[k][i], w));
  if (a.forces && b.forces) {
    f.forces = {};
    for (const k of Object.keys(a.forces)) if (b.forces[k]) f.forces[k] = a.forces[k].map((v, i) => lerp(v, b.forces[k][i], w));
  }
  f._q = quatOf(a.q_enu || a.q).slerp(quatOf(b.q_enu || b.q), w);
  return f;
}
function releaseState(o, t) {
  const tau = t - o.t, g = data.scene.g || 9.81;
  const p = [o.enu[0] + o.venu[0] * tau, o.enu[1] + o.venu[1] * tau, o.enu[2] + o.venu[2] * tau - 0.5 * g * tau * tau];
  const v = [o.venu[0], o.venu[1], o.venu[2] - g * tau];
  return { p, v, alt: p[2], speed: Math.hypot(...v) };
}
async function load() {
  const ep = qs.get("episode");
  if (!ep) { $("msg").textContent = "OPEN /viewer?episode=<saved scene path>"; return; }
  data = await (await fetch(`/api/episode?path=${encodeURIComponent(ep)}`)).json();
  if (!data.frames || !data.frames.length || (data.scene.frame !== "enu")) {
    $("msg").textContent = "THIS VIEWER REPLAYS SITE-FRAME EPISODES (LAUNCH, RECOVERY, LANDING)";
    return;
  }
  frames = data.frames;
  events = data.events || [];
  const sc = data.scene;
  // Heights over the landing site (InSight's plain lies 2.6 km below the Mars datum).
  const alt0 = (sc.site && sc.site.altitude) || 0;
  if (alt0) for (const fr of frames) fr.alt -= alt0;
  if (sc.wind) {
    const w = sc.wind;
    WIND.splice(0, 6, w.surface, w.peak, w.jet_alt, w.jet_width, THREE.MathUtils.degToRad(w.dir_deg),
                THREE.MathUtils.degToRad(w.veer_deg_per_km) / 1000);
  }
  const body = sc.body || "earth";
  await buildPlanet(sc);
  if (body === "earth") await buildEarthGround(sc);
  if (sc.terrain && (body === "earth" || !sc.site)) buildTerrain(sc);
  if (body !== "earth" && sc.site) {
    // The ground around the landing point after the landers' photographs (surface.js),
    // with the sun casting shadows.
    // (Rocks are kept clear of the vehicle's footprint, its feet or its body.)
    const g0 = data.rocket, legs0 = g0.legs && g0.legs.deployed ? g0.legs.deployed.map((d) => Math.hypot(d[1], d[2])) : [0];
    const clear = Math.max(...legs0, ...g0.stages.map((s) => s.radius || 0)) + 0.3;
    surface = buildSurface(sc, frames, { sunDir, R: sc.body_radius || BODY_R[body], clear });
    // (In the scene itself, moved with the floating origin each frame: as a child of
    // the world group its meshes cast no shadows in this viewer, for reasons not found.)
    scene.add(surface.group);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;           // (the sun is half a degree across: sharp edges)
    sun.castShadow = true;
    sun.shadow.mapSize.set(4096, 4096);
    Object.assign(sun.shadow.camera, { left: -30, right: 30, top: 30, bottom: -30, near: 100, far: 500 });
    sun.shadow.camera.updateProjectionMatrix();
    sun.shadow.bias = -0.0004;
    sun.shadow.normalBias = 0.02;
  }
  if (qs.get("shadow") && body === "earth") {
    // The vehicle's shadow on the pad (the sun 300 m out, as for the landing sites of other worlds).
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    sun.castShadow = true;
    sun.shadow.mapSize.set(4096, 4096);
    Object.assign(sun.shadow.camera, { left: -70, right: 70, top: 70, bottom: -70, near: 100, far: 520 });
    sun.shadow.camera.updateProjectionMatrix();
    sun.shadow.bias = -0.0004;
    sun.shadow.normalBias = 0.03;
  }
  const geom = data.rocket;
  if (sc.task === "launch") buildLaunchPad(geom.length);
  else if (sc.site && sc.site.platform) buildDroneShip(sc.site);
  else if (body === "earth" && sc.catch) buildCatchTower(sc.catch, geom);
  else if (body === "earth") buildLandingZone(sc.site || {});
  const prop = (geom.engines[0] || {}).propellant || "kerolox";
  trail = body === "earth" ? buildTrail(frames, prop) : null;
  if (trail) world.add(trail);
  const lift = events.find((e) => e.label === "LIFTOFF");
  tLift = lift ? lift.t : frames[0].t;
  // The long-lens tracker of a launch stands off to the side of the ground track
  // (the sunlit side), so the climbing vehicle crosses its view instead of flying
  // straight away from it: the plume is seen side-on, as in the webcasts.
  if (sc.task === "launch") {
    const fr = frames.find((x) => x.t - tLift > 100) || frames[frames.length - 1];
    const az = Math.atan2(fr.enu[0], fr.enu[1]), d = [Math.sin(az), Math.cos(az)];
    const side = d[1] * sunDir.x + d[0] * sunDir.z > 0 ? 1 : -1;        // (right of the track: east d_n, north -d_e)
    TRACK_LAUNCH = [side * 6000 * d[1] - 1500 * d[0], -side * 6000 * d[0] - 1500 * d[1], 6];
  }
  missionStart = sc.task === "launch" ? tLift : frames[0].t;
  const ign = frames.find((f) => f.thrust > 0);
  if (sc.task === "launch" && ign) { const b = buildBillow(new THREE.Vector3(0, 0.5, 0), ign.t, "launch"); billows.push(b); world.add(b); }
  if (sc.task !== "launch" && !qs.get("nodust")) {     // landing: dust on airless or dry ground, steam and exhaust on Earth
    const last = frames[frames.length - 1];
    const airless = !(body === "earth" || body === "mars" || body === "titan" || body === "venus");
    // (In vacuum only the last tens of metres of firing strip the ground, and the
    // sheet stops with the engine.)
    const tl = frames.find((f) => f.thrust > 0 && f.alt < (airless ? 25 : 60));
    const pad = sc.site && sc.site.platform ? (sc.site.platform.deck_height || 2) + 0.5 : 0.5;
    if (tl) {
      const lit = frames.filter((f) => f.thrust > 0), tEnd = airless && lit.length ? lit[lit.length - 1].t : last.t;
      const span = Math.max(tEnd - tl.t, 1);
      const color = { moon: [0.5, 0.49, 0.47], mars: [0.66, 0.42, 0.28], titan: [0.55, 0.42, 0.25] }[body];
      // (A concrete landing zone throws up dust and steam, tan in the flame light; a deck white smoke.)
      const b = buildBillow(toThree([last.enu[0], last.enu[1], pad]), tl.t, body === "earth" ? "steam" : "dust",
        { airless, span, land: body === "earth" && !(sc.site && sc.site.platform),
          color: body === "earth" ? (sc.site && sc.site.platform ? null : [0.80, 0.70, 0.60]) : color, g: sc.g || 1.6 });
      billows.push(b); world.add(b);
    }
  }
  // Soot on a returning booster grows with its engine-seconds of firing
  // (boostback, entry and landing burns); ?soot= sets a flown booster's level.
  sootT = []; sootV = [];
  if (sc.task === "recovery") {
    let acc = 0;
    frames.forEach((f, i) => {
      if (i) acc += (frames[i - 1].throttle || []).reduce((a, b) => a + (b > 0.01 ? b : 0), 0) * (f.t - frames[i - 1].t);
      sootT.push(f.t); sootV.push(1 - Math.exp(-acc / 60));
    });
  }
  // Clouds near the ground drift with the surface wind.
  if (sc.wind && (sc.body || "earth") === "earth") for (const b of billows)
    b.material.uniforms.uWind.value.set(WIND[0] * Math.sin(WIND[4]), 0, -WIND[0] * Math.cos(WIND[4]));
  vapor = buildVaporCone(); scene.add(vapor);
  shock = buildShockGlow(); scene.add(shock);
  released = (data.releases || []).filter((o) => o.enu).map((o) => {
    let mesh;
    if (o.kind === "stage") mesh = buildVehicle(geom, 0, o.elements || [0]);
    else if (o.kind === "fairing") {
      mesh = new THREE.Group();
      const v = buildVehicle(geom, 0);
      const fr = geom.fairing || { base: 0, length: 0 };
      for (const half of v.userData.fairMats) { const h = half.clone(); h.position.x -= fr.base + 0.45 * fr.length; mesh.add(h); }
    } else {
      mesh = new THREE.Mesh(new THREE.BoxGeometry(1.6, 1.6, 1.6), matStd(0xc9a24a, { metalness: 0.8, roughness: 0.3, fog: false }));
    }
    mesh.visible = false;
    scene.add(mesh);
    return { o, mesh };
  });
  buildTimeline();
  IGN = (data.rocket.engines || []).map((_, ei) => {
    const out = [];
    for (let k = 1; k < frames.length; k++) {
      const a = (frames[k - 1].throttle || [])[ei] || 0, b = (frames[k].throttle || [])[ei] || 0;
      if (a <= 0.01 && b > 0.01) out.push(frames[k].t);
    }
    return out;
  });
  if (qs.get("ref")) await loadRef(qs.get("ref")).catch((e) => console.warn("ref", e));
  const t0 = Number(qs.get("t") || 0);
  playT = (sc.task === "launch" ? tLift : frames[0].t) + t0;
  if (qs.get("pause")) playing = false;
  $("speed").value = qs.get("speed") || "5";
  if (qs.get("clean")) document.body.classList.add("clean");
  if (qs.get("hud") === "0") document.body.classList.add("nohud");
  setCam(camMode);
  $("title").innerHTML = qs.get("title") !== null ? `${qs.get("title")}<small>${qs.get("sub") || ""}</small>`
    : `${geom.name.toUpperCase()}<small>${sc.task.toUpperCase()} · ${(sc.preset || "").toUpperCase().replace(/_/g, " ")}</small>`;
  if (qs.get("phys") === "0") $("physics").style.display = "none";
  $("msg").style.display = "none";
  if (RENDER) {
    // Frame by frame: __frame(t) draws mission time t (s after lift-off), stepping
    // the exposure loop and the camera smoothing by one video frame.
    $("speed").value = "1";
    playing = true;
    let clock = 0;
    window.__setCam = setCam;
    window.__frame = (t, fps = 30) => {
      prev = clock; clock += 1000 / fps;
      playT = missionStart + t - 1 / fps;
      playing = true;
      loop(clock);
      return playT - missionStart;
    };
    window.__info = () => ({ t0: frames[0].t - missionStart, t1: frames[frames.length - 1].t - missionStart,
                             events: events.map((e) => [e.label, e.t - missionStart]) });
    // Screen positions [px] of points on the vehicle's axis at stations xs [m from the base] (labels of figures).
    window.__bodyProj = (xs) => {
      const W = renderer.domElement.clientWidth, H = renderer.domElement.clientHeight;
      return xs.map((x) => { const v = new THREE.Vector3(x - vehicle.userData.cm, 0, 0).applyQuaternion(vehicle.quaternion).project(camera);
                             return [(v.x + 1) / 2 * W, (1 - v.y) / 2 * H]; });
    };
    window.__ready = true;
  } else requestAnimationFrame(loop);
}

// ----------------------------------------------------------------- HUD
function gaugeSVG(frac) {
  const a0 = Math.PI * 0.85, a1 = Math.PI * 2.15, a = a0 + (a1 - a0) * clamp(frac, 0, 1);
  const P = (ang, r) => `${46 + r * Math.cos(ang)},${50 + r * Math.sin(ang)}`;
  const arc = (from, to) => `M${P(from, 40)} A40,40 0 ${to - from > Math.PI ? 1 : 0} 1 ${P(to, 40)}`;
  return `<svg viewBox="0 0 92 58"><path d="${arc(a0, a1)}" stroke="rgba(244,247,250,0.28)" stroke-width="2.5" fill="none"/>` +
    `<path d="${arc(a0, Math.max(a, a0 + 0.001))}" stroke="#f4f7fa" stroke-width="3" fill="none"/></svg>`;
}
function engineSVG(geom, element, thr) {
  const es = geom.engines.map((e, k) => ({ e, k })).filter((x) => x.e.element === element);
  if (!es.length) return "";
  const R = Math.max(...es.map((x) => Math.hypot(x.e.pos[1], x.e.pos[2]) + x.e.exit_r), 0.5);
  const sc = 28 / R;
  return `<svg viewBox="0 0 64 64">` + es.map(({ e, k }) => {
    const on = (thr[k] || 0) > 0.01;
    return `<circle cx="${32 + e.pos[1] * sc}" cy="${32 - e.pos[2] * sc}" r="${Math.max(e.exit_r * sc * 0.82, 2.5)}"
      fill="${on ? "#f4f7fa" : "none"}" stroke="#f4f7fa" stroke-width="1.2"/>`;
  }).join("") + `</svg>`;
}
function propBars(geom, el, prop) {
  const tk = (geom.tanks || [])[el];
  if (!tk) return "";
  const fr = clamp((prop[el] || 0) / Math.max(tk.loaded, 1), 0, 1);
  const names = tk.mixture_ratio > 0 ? [tk.oxidizer, tk.fuel] : [tk.fuel];
  return `<div class="prop">` + names.map((n) => `<div style="display:flex;flex-direction:column;align-items:center;gap:3px">
    <div class="bar"><i style="height:${(fr * 100).toFixed(1)}%"></i></div><div class="lbl">${n}</div></div>`).join("") + `</div>`;
}
function stageBlock(name, speedKmh, altKm, geom, el, f, vmax) {
  return `<div class="gauge">${gaugeSVG(speedKmh / vmax)}<div class="val">${Math.round(speedKmh).toLocaleString("en-US")}</div>
      <div class="unit">KM/H</div></div>
    <div class="gauge">${gaugeSVG(altKm / 250)}<div class="val">${altKm < 10 ? altKm.toFixed(1) : Math.round(altKm)}</div>
      <div class="unit">KM</div></div>
    <div><div class="name">${name}</div><div class="engines">${engineSVG(geom, el, f.throttle || [])}</div></div>
    ${propBars(geom, el, f.prop || [])}`;
}
function buildTimeline() {
  const tl = $("timeline");
  tl.querySelectorAll(".ev").forEach((x) => x.remove());
  for (const e of events) {
    if (e.t < missionStart - 1) continue;
    const d = document.createElement("div");
    d.className = "ev";
    d.innerHTML = `<span>${e.label}</span>`;
    d.dataset.t = e.t;
    tl.appendChild(d);
  }
}
function updateHUD(f) {
  const geom = data.rocket, sc = data.scene;
  const tm = f.t - missionStart, sg = tm < 0 ? "−" : "+", a = Math.abs(tm);
  $("tclock").textContent = `T${sg} ${pad2(a / 3600)}:${pad2((a % 3600) / 60)}:${pad2(a % 60)}`;
  $("tmission").textContent = qs.get("mission") ?? `${(sc.task || "").toUpperCase()} · ${geom.name.toUpperCase()}`;
  const serial = geom.serial || [0];
  const v = (f.speed_rel ?? f.speed) * 3.6, h = f.alt / 1000;
  const launch = sc.task === "launch";
  const vmax = launch ? 30000 : 8000;
  if (launch && f.cfg > 0) {
    const st = released.find((r) => r.o.kind === "stage");
    if (st && f.t >= st.o.t) {
      const s = releaseState(st.o, f.t);
      $("s1").innerHTML = stageBlock("STAGE 1", s.speed * 3.6, Math.max(s.alt, 0) / 1000, geom, serial[0], { throttle: [], prop: [] }, 10000);
    }
    $("s2").innerHTML = stageBlock(`STAGE ${f.cfg + 1}`, v, h, geom, serial[Math.min(f.cfg, serial.length - 1)], f, vmax);
  } else {
    $("s1").innerHTML = stageBlock(launch || sc.task === "recovery" ? "STAGE 1" : geom.name.toUpperCase(), v, h, geom, serial[Math.min(f.cfg, serial.length - 1)], f, vmax);
    $("s2").innerHTML = "";
  }
  const thr = Math.max(0, ...(f.throttle || [0]));
  const rows = [["ALT", `${h.toFixed(2)} km`], ["VEL", `${Math.round(v).toLocaleString("en-US")} km/h`],
    ["MACH", (f.mach ?? 0).toFixed(2)], ["Q", `${((f.qdyn ?? 0) / 1000).toFixed(1)} kPa`], ["G", `${(f.g_load ?? 0).toFixed(2)}`],
    ["THROTTLE", `${Math.round(thr * 100)} %`], ["α", `${(THREE.MathUtils.radToDeg(f.alpha ?? 0)).toFixed(1)}°`],
    ["P AMB", `${((f.p_amb ?? 0) / 1000).toFixed(2)} kPa`], ["HEAT", `${((f.heat ?? 0) / 1000).toFixed(0)} kW/m²`],
    ...(f.base_T !== undefined ? [["BASE", `${Math.round(f.base_T)} K`]] : []),
    ["SLOSH", `${((f.slosh ?? 0) * 100).toFixed(1)} cm`],
    ["BENDING", (f.bend_hz ?? 0) > 50 ? "rigid" : `${((f.bend ?? 0) * 100).toFixed(1)} cm @ ${(f.bend_hz ?? 0).toFixed(1)} Hz`]];
  // Plume-surface interaction, once the jet starts eroding the ground.
  if ((f.dust ?? 0) > 0 || (f.crater ?? 0) > 0) rows.push(["DUST τ", (f.dust ?? 0).toFixed(2)], ["CRATER", `${((f.crater ?? 0) * 100).toFixed(1)} cm`]);
  $("physics").innerHTML = rows.map(([k, val]) => `<span class="k">${k}</span> <b>${val}</b>`).join("<br>") +
    (f.ullage ? `<br><span class="warn">ULLAGE SETTLING</span>` : "") + (ref ? refRows(f) : "");
  // Scrolling timeline: the last 75 s and the next 225 s of the flight.
  const t1 = frames[frames.length - 1].t, W = 300, ws = f.t - 75;
  $("tdone").style.width = "25%";
  $("scrubbar").style.width = `${100 * clamp((f.t - frames[0].t) / Math.max(t1 - frames[0].t, 1), 0, 1)}%`;
  let lastX = -1e9, row = 0;
  $("timeline").querySelectorAll(".ev").forEach((d) => {
    const x = 100 * (Number(d.dataset.t) - ws) / W;
    d.style.display = x < 0 || x > 100 ? "none" : "";
    if (x < 0 || x > 100) return;
    d.style.left = `${x}%`;
    d.classList.toggle("past", Number(d.dataset.t) <= f.t);
    row = x - lastX < 20 ? (row + 1) % 3 : 0;
    d.querySelector("span").style.top = `${13 + 11 * row}px`;
    lastX = x;
  });
  const recent = events.filter((e) => e.t <= f.t && f.t - e.t < 4.5).pop();
  const bn = $("banner");
  if (recent) { bn.textContent = recent.label; bn.style.opacity = 1; lastBanner = recent; } else bn.style.opacity = 0;
}

// --------------------------------------------------------------- cameras
let fovSmooth = 30, camSnap = true;
function setCam(m) {
  camMode = m;
  camSnap = true;
  document.querySelectorAll("#controls [data-cam]").forEach((b) => b.classList.toggle("on", b.dataset.cam === m));
  controls.enabled = m === "chase" || m === "wide";
  const L = data ? Math.max(data.rocket.length, 12) : 50;
  if (m === "chase") { camera.position.set(L * 1.6, L * 0.35, L * 1.6); camera.fov = 40; }
  if (m === "wide") { camera.position.set(L * 9, L * 3, L * 9); camera.fov = 40; }
  camera.updateProjectionMatrix();
}
document.querySelectorAll("#controls [data-cam]").forEach((b) => b.onclick = () => setCam(b.dataset.cam));
$("play").onclick = () => { playing = !playing; $("play").textContent = playing ? "PAUSE" : "PLAY"; };
$("scrub").onclick = (ev) => { if (!frames.length) return;
  const t0 = frames[0].t, t1 = frames[frames.length - 1].t; playT = t0 + (t1 - t0) * ev.clientX / window.innerWidth; };
function trackCamPos(sc) {
  if (sc.task === "launch") return TRACK_LAUNCH || [-3800, -2600, 6];
  if (sc.site && sc.site.platform) return [-1300, -900, 14];
  if (sc.body !== "earth") {
    // Near where the vehicle came down, 4 m over the ground: an unguided entry lands
    // tens of km from the site, below the horizon of a camera there (5 km on Mars).
    const last = frames[frames.length - 1].enu, e = last[0] - 80, n = last[1] - 60;    // (inside the drawn rocks, 110 m)
    return [e, n, (surface ? surface.heightAt(e, n) : 0) + 4];
  }
  return [-1100, -800, 5];
}
function placeCamera(f, vp) {
  const L = Math.max(data.rocket.length, 12);
  if (camMode === "ground") {
    // A spectator on the ground (the tracking site, or ?gpos=east,north km) with a
    // fixed wide lens (?fov=); far from the pad the curvature lowers the ground.
    const gp = qs.get("gpos") ? qs.get("gpos").split(",").map((x) => 1000 * Number(x)) : null;    // east,north km
    camera.position.copy(toThree(gp ? [gp[0], gp[1], 2 - (gp[0] ** 2 + gp[1] ** 2) / (2 * 6.371e6)] : trackCamPos(data.scene)).sub(vp));
    camera.up.set(0, 1, 0);
    camera.lookAt(0, 0, 0);
    camera.fov = Number(qs.get("fov") || 30);
    camera.updateProjectionMatrix();
  } else if (camMode === "track") {
    const c = toThree(trackCamPos(data.scene)).sub(vp);
    camera.position.copy(c);
    const dist = c.length();
    camera.up.set(0, 1, 0);
    // Near the ground the shot widens to keep the pad or the deck in frame.
    const low = data.scene.task !== "launch" && f.alt < 400 ? f.alt : 0;
    camera.lookAt(0, -L * 0.15 - 0.45 * low, 0);
    const ext = Math.max(L * 2.6, (low + L) * 1.35);
    const want = clamp(THREE.MathUtils.radToDeg(2 * Math.atan(ext / (2 * dist))), 0.25, 38);
    fovSmooth = (!playing || camSnap) ? want : fovSmooth + (want - fovSmooth) * 0.08;
    camSnap = false;
    camera.fov = fovSmooth;
    camera.updateProjectionMatrix();
  } else if (camMode === "onboard") {
    // Camera on the side of the active stage, near its top, looking aft.
    const u = vehicle.userData, geom = data.rocket, serial = geom.serial || [0];
    const st = geom.stages[serial[Math.min(f.cfg, serial.length - 1)]];
    // On the side of the stage near its top, looking aft along the body and a
    // little outward: the hull along the bottom of the frame, the engines and
    // plume at the far end, the Earth or sky beyond.
    const sCam = st.s0 + Math.max(st.length - 6.5, 0.75 * st.length) - u.cm, R = st.radius + 0.9;   // short landers too
    const q = f._q;
    // Mounted on the sunlit side (as the cameras that make the webcast are).
    const sb = sunDir.clone().applyQuaternion(q.clone().invert());
    const phi = Math.round(Math.atan2(sb.z, sb.y) / (Math.PI / 2)) * (Math.PI / 2);   // between fins and legs
    const ry = Math.cos(phi), rz = Math.sin(phi);
    const pos = new THREE.Vector3(sCam, R * ry, R * rz).applyQuaternion(q);
    const out = R + 30 * Math.tan(0.3);
    const look = new THREE.Vector3(sCam - 30, out * ry, out * rz).applyQuaternion(q);
    camera.position.copy(pos);
    camera.up.copy(new THREE.Vector3(0, ry, rz).applyQuaternion(q));
    camera.lookAt(look);
    camera.fov = 70;
    camera.updateProjectionMatrix();
  } else if (camMode === "engine") {
    // The webcast's engine cameras. A vacuum stage: on the thrust structure beside
    // the engine, looking down the glowing nozzle extension at the Earth or space
    // beyond. A booster: on the side of the base, looking aft past a leg at the
    // engines, the flame and (landing) the deck.
    const u = vehicle.userData, geom = data.rocket, serial = geom.serial || [0];
    const k = serial[Math.min(f.cfg, serial.length - 1)], st = geom.stages[k], q = f._q;
    const en = u.engines.find((x) => x.e.element === k);
    const sb = sunDir.clone().applyQuaternion(q.clone().invert());
    let phi = Math.atan2(sb.z, sb.y);                       // the sunlit side
    const legs = geom.legs && geom.legs.element === k ? geom.legs.deployed : [];
    if (legs.length) {                                       // beside the leg nearest the sunlit side
      const az = legs.map((d) => Math.atan2(d[2], d[1]));
      const dif = (a) => Math.abs(Math.atan2(Math.sin(a - phi), Math.cos(a - phi)));
      phi = az.reduce((a, b) => (dif(b) < dif(a) ? b : a)) + 0.35;
    }
    const ry = Math.cos(phi), rz = Math.sin(phi);
    let pos, look, up = new THREE.Vector3(1, 0, 0);
    if (en && en.e.vacuum) {
      const top = en.e.pos[0], ex = en.e.exit[0], R = st.radius + 1.6;
      pos = new THREE.Vector3(Math.min(top, st.s0) - 0.3 - u.cm, R * ry, R * rz);
      look = new THREE.Vector3(top - 0.5 * (top - ex) - u.cm, 0, 0);
      up = new THREE.Vector3(0, -rz, ry);                    // the nozzle across the frame
      camera.fov = 75;
    } else {
      const R = st.radius + 1.0;
      pos = new THREE.Vector3(st.s0 + 3 - u.cm, R * ry, R * rz);
      look = new THREE.Vector3(st.s0 - 25 - u.cm, 0, 0);
      camera.fov = 80;
    }
    camera.position.copy(pos.applyQuaternion(q));
    camera.up.copy(up.applyQuaternion(q));
    camera.lookAt(look.applyQuaternion(q));
    camera.updateProjectionMatrix();
  } else if (camMode === "rocket") {
    // The booster's own "rocket cam" (Crew-13): on the side of its interstage,
    // looking forward past the grid fins at the second stage, through a fisheye
    // lens (see cameraPass). It rides the booster after separation.
    const geom = data.rocket, k0 = (geom.serial || [0])[0], st0 = geom.stages[k0];
    let host = vehicle, cm = vehicle.userData.cm, q = f._q;
    const rel = released.find((r) => r.o.kind === "stage" && r.mesh.visible);
    if (f.cfg > 0 && rel) { host = rel.mesh; cm = rel.mesh.userData.cm; q = rel.mesh.quaternion; }
    const top = st0.s0 + st0.length, R = st0.radius + 0.3;
    // On the side facing the ground (the Earth fills the view beyond the interstage).
    const dn = new THREE.Vector3(0, -1, 0).applyQuaternion(q.clone().invert());
    const ph = Math.atan2(dn.z, dn.y), ry = Math.cos(ph), rz = Math.sin(ph);
    camera.position.copy(new THREE.Vector3(top - 1.0 - cm, R * ry, R * rz).applyQuaternion(q).add(host.position));
    camera.up.copy(new THREE.Vector3(0, ry, rz).applyQuaternion(q));
    camera.lookAt(new THREE.Vector3(top + 40 - cm, (R - 3.0) * ry, (R - 3.0) * rz).applyQuaternion(q).add(host.position));
    camera.fov = 100;
    camera.updateProjectionMatrix();
  } else if (camMode === "upcam" || camMode === "downcam") {
    // Mars 2020's descent cameras: on the backshell looking up at the parachute;
    // on the lander's underside looking down at the heat shield falling away, then
    // the ground coming up and the dust the engines raise.
    const geom = data.rocket, u = vehicle.userData, q = f._q, serial = geom.serial || [0];
    let k = (geom.stages || []).findIndex((s) => s.parachute);
    if (k < 0) k = serial[serial.length - 1];
    const st = geom.stages[k], up = camMode === "upcam";
    const s = up ? st.s0 + st.length + 0.2 : st.s0 + 0.05, R = 0.55 * st.radius;
    const pos = new THREE.Vector3(s - u.cm, R, 0);
    camera.position.copy(pos.clone().applyQuaternion(q).add(vehicle.position));
    camera.up.copy(new THREE.Vector3(0, 0, 1).applyQuaternion(q));
    camera.lookAt(pos.clone().add(new THREE.Vector3(up ? 50 : -50, up ? -2 : 0, 0)).applyQuaternion(q).add(vehicle.position));
    camera.fov = up ? 70 : 80;
    camera.updateProjectionMatrix();
  } else if (camMode === "lander" && surface) {
    // A camera on the landed vehicle looking out at the ground, as the Venera, Viking
    // and Apollo-era cameras did: ?az= (deg from north; default a little off
    // down-sun, the shadows and the opposition surge in view), ?el= (deg), ?fov=,
    // ?ch= (height above the ground, m).
    const g = data.rocket, legR = g.legs && g.legs.deployed ? Math.max(...g.legs.deployed.map((d) => Math.hypot(d[1], d[2]))) : 0;
    const R = Math.max(legR, ...g.stages.map((s) => s.radius || 0)) + 0.6;
    const az = THREE.MathUtils.degToRad(Number(qs.get("az") ?? (THREE.MathUtils.radToDeg(SUN_AZ) + 160)));
    const el = THREE.MathUtils.degToRad(Number(qs.get("el") ?? -14));
    const de = R * Math.sin(az), dn = R * Math.cos(az), e = f.enu[0] + de, n = f.enu[1] + dn;
    const hz = surface.heightAt(e, n) + Number(qs.get("ch") ?? 1.5);
    camera.position.copy(toThree([e, n, hz])).sub(vp);
    camera.up.set(0, 1, 0);
    camera.lookAt(camera.position.clone().add(toThree([Math.sin(az) * Math.cos(el), Math.cos(az) * Math.cos(el), Math.sin(el)])));
    camera.fov = Number(qs.get("fov") || 60);
    camera.updateProjectionMatrix();
  } else if (camMode === "deck") {
    // The landing-zone camera: on the drone ship (riding its roll, pitch and heave),
    // at one end a few metres above the deck, looking along it past the target; on
    // land, at the edge of the pad. Fixed: the vehicle comes down into the frame.
    world.updateMatrixWorld(true);
    if (deck) {
      const p = deckParams;
      camera.position.copy(deck.localToWorld(new THREE.Vector3(0.3 * p.width, 5, 0.5 * p.length - 1)));
      camera.up.set(0, 1, 0).applyQuaternion(deck.getWorldQuaternion(new THREE.Quaternion()));
      camera.lookAt(deck.localToWorld(new THREE.Vector3(0, 6, -0.3 * p.length)));
    } else {
      const r = Math.max((data.scene.site || {}).pad_radius || 25, 20) * 1.6 + 8;
      camera.position.copy(toThree([0.6 * r, -0.8 * r, 4]).sub(vp));
      camera.up.set(0, 1, 0);
      camera.lookAt(toThree([0, 0, 14]).sub(vp));
    }
    camera.fov = Number(qs.get("fov") || 75);
    camera.updateProjectionMatrix();
  } else if (camMode === "cine" && window.__cam) {
    // Scripted camera (cam=cine and window.__cam): around the vehicle's centre of mass in the local
    // frame (y up), azimuth and elevation in degrees, distance in m.
    const c = window.__cam, az = THREE.MathUtils.degToRad(c.az), el = THREE.MathUtils.degToRad(c.el);
    camera.position.set(c.dist * Math.cos(el) * Math.sin(az), c.dist * Math.sin(el), c.dist * Math.cos(el) * Math.cos(az));
    camera.up.set(0, 1, 0);
    camera.lookAt(...(c.look || [0, 0, 0]));
    camera.fov = c.fov || 35;
    camera.updateProjectionMatrix();
  } else {
    controls.target.set(0, 0, 0);
  }
}

// ------------------------------------------------------------------ loop
let prev = performance.now();
function loop(now) {
  const dt = Math.min((now - prev) / 1000, 0.1);
  prev = now;
  const t1 = frames[frames.length - 1].t;
  if (playing) { playT += dt * Number($("speed").value); if (playT >= t1) { playT = t1; playing = false; $("play").textContent = "PLAY"; } }
  const f = frameAt(playT);
  if (!vehicle || vehicle.userData.cfg !== f.cfg) {
    if (vehicle) scene.remove(vehicle);
    vehicle = buildVehicle(data.rocket, f.cfg);
    scene.add(vehicle);
  }
  const vp = toThree(f.enu);
  world.position.copy(vp).multiplyScalar(-1);
  vehicle.position.set(0, 0, 0);
  vehicle.quaternion.copy(f._q);
  // A frame that logs its centre of mass (station from the base, "cm") places the model by it: the stage's
  // centre of mass moves down the body as the tanks drain (5.8 m for the Nezha-9R booster at landing).
  if (typeof f.cm === "number" && f.cfg === vehicle.userData.cfg) { vehicle.userData.model.position.x = -f.cm; vehicle.userData.cm = f.cm; }
  // The expanded exhaust scatters sunlight when the vehicle is sunlit, most visibly
  // when the sky behind it (seen from the camera) is dark.
  // (Also by day: the high plume is a white veil against the deep-blue sky.)
  PLUME_SCAT = (data.scene.body || "earth") === "earth"
    ? sunlit(f.alt) * (0.3 + 0.7 * (1 - dayAt(lastCamAlt))) * smooth(35000, 85000, f.alt)
      * smooth(2000, 20000, lastCamDist) : 0;       // a distant sight: from close by, the veil is all around
  // Auto-exposure loop (see AE_EV_MAX): meter the clipped signal, drive the EV.
  const E0 = clamp(Math.sqrt(7.0e4 / Math.max(f.p_amb ?? 0, 1e-3)), 0.82, 45), wF = 1 / (1 + 0.12 * (E0 - 1));
  // (Metered on this frame's plumes; every frame while paused, when few frames are drawn.)
  const earthSky = (data.scene.body || "earth") === "earth";
  if (!playing || probeTick++ % 4 === 0) { PLUME_EXPO = earthSky ? 1 : null; poseVehicle(vehicle, f, playT); meterFlames(); }
  const Ls = earthSky ? skyLuminance(SUN_EL + Math.acos(R_SHADOW / (R_SHADOW + Math.max(lastCamAlt, 0)))) : 5000;
  const Lf = f.thrust > 0 ? Math.max(2e5 * wF, Ls) : Ls;
  // The sky as the camera sees it: a 16x9 grid of view directions, centre-weighted
  // like the flame probe. Near the sun the drawn sky carries the solar aureole
  // (theta^-2, the sky shader's law), so with the sun in or near the frame the
  // camera stops down for it (silhouettes, the IMAP dawn launch).
  const aurK = earthSky && SUN_EL > -0.01 ? SUN_AUREOLE * 0.15 * (1 - smooth(0, 42000, lastCamAlt)) : 0;
  const skyK = [], skyW = [];
  for (let j = 0; j < 9; j++) for (let i = 0; i < 16; i++) {
    const x = (i + 0.5) / 16 - 0.5, y = (j + 0.5) / 9 - 0.5;
    let k = 1;
    if (aurK > 0) {
      const dv = new THREE.Vector3(2 * x, 2 * y, 0.5).unproject(camera).sub(camera.position).normalize();
      if (dv.y > 0) k += aurK / (2 * (1 - dv.dot(sunDir)) + 3.0e-4);
    }
    skyK.push(k); skyW.push(Math.exp(-(x * x + y * y) / 0.08));
  }
  const wSum = skyW.reduce((a, b) => a + b, 0);
  const sig = (ev) => { const X = Math.pow(2, ev);
    let s = 0, w = 0;
    for (let n = 0; n < skyK.length; n++) {
      const c = Math.min(Ls * skyK[n] * X, 1), wc = (1 - probeFrac) * skyW[n] / wSum * (1 + AE_HL * c);
      s += wc * c; w += wc;
    }
    const cf = Math.min(Lf * X, 1), wf = probeFrac * (1 + AE_HL * cf);
    return (s + wf * cf) / (w + wf); };
  let evLo = AE_EV_MIN, evHi = AE_EV_MAX;
  for (let k = 0; k < 30; k++) { const mid = 0.5 * (evLo + evHi); if (sig(mid) > 0.18) evHi = mid; else evLo = mid; }
  AE_EV = AE_EV === null || !playing ? evLo
    : AE_EV > AE_GAIN_EV ? AE_EV + clamp((evLo - AE_EV) * (1 - Math.exp(-dt / AE_TAU)), -AE_RATE * dt, AE_RATE * dt)
    : AE_EV + clamp(evLo - AE_EV, -AE_RATE_IRIS * dt, AE_RATE_IRIS * dt);
  // The drawn sky stands for its adapted look; scale it by what this exposure makes of it.
  EXPO = earthSky ? clamp(Ls * Math.pow(2, AE_EV) / 0.18 / Math.max(dayAt(lastCamAlt), 0.02), 0.02, 1) : 1;
  PLUME_EXPO = earthSky ? clamp(Math.pow(2, AE_EV - EV_PLUME_REF), 0.03, 30) : null;
  const kGlare = Math.max(PLUME_EXPO ?? 1, 1);
  bloom.threshold = BLOOM_T * kGlare; bloom.strength = BLOOM_S / kGlare;
  if (qs.get("debug")) {                    // ?debug=1: the exposure loop's state on screen
    let dbg = document.getElementById("rs-debug");
    if (!dbg) { dbg = document.createElement("div"); dbg.id = "rs-debug";
      dbg.style.cssText = "position:fixed;left:8px;top:60px;color:#0f0;font:12px monospace;z-index:99;background:#000a;padding:4px";
      document.body.appendChild(dbg); }
    dbg.textContent = `EV ${AE_EV.toFixed(2)} EXPO ${EXPO.toFixed(3)} Ls ${Ls.toFixed(0)} flame ${probeFrac.toFixed(3)} (max ${probeMax}, runs ${probeRuns}) ` +
      `aurK ${aurK.toExponential(2)} kmax ${Math.max(...skyK).toFixed(1)} sunC ${SUN_COLOR.toArray().map((v) => v.toFixed(3))}`;
  }
  poseVehicle(vehicle, f, playT);
  deckPose(playT);
  if (deckFlood) deckFlood.intensity = 2000 * (1 - dayAt(0));          // (drone ships are on Earth)
  const soot0 = Number(qs.get("soot") || 0);
  SOOT.value = sootT.length ? Math.max(soot0, interp(playT, sootT, sootV)) : soot0;
  // Released stages and fairing halves fly on ballistically (with tumbling).
  for (const r of released) {
    const on = playT >= r.o.t && playT - r.o.t < 240;
    r.mesh.visible = on;
    if (!on) continue;
    const tau = playT - r.o.t, s = releaseState(r.o, playT);
    r.mesh.position.copy(toThree(s.p)).sub(vp);
    const w = new THREE.Vector3(...(r.o.w || [0, 0, 0]));
    const q0 = quatOf(r.o.q_enu);
    if (r.o.kind === "fairing") {
      r.mesh.quaternion.copy(q0);
      r.mesh.children.forEach((c) => { const sgn = c.userData.fairing ? -1 : 1;
        c.position.y = sgn * 2.2 * tau; c.rotation.x = 0; c.rotation.z = sgn * 0.12 * tau; });
    } else {
      const wn = w.length();
      const dq = wn > 1e-9 ? new THREE.Quaternion().setFromAxisAngle(w.clone().normalize(), wn * tau) : new THREE.Quaternion();
      r.mesh.quaternion.copy(q0.multiply(dq));
      if (r.mesh.userData.engines) poseVehicle(r.mesh, { throttle: [], fins: [], legs: 0, rcs: [], fairing: 0, p_amb: f.p_amb }, playT);
    }
  }
  placeCamera(f, vp);
  if (controls.enabled) controls.update();     // (update() would turn the track and onboard cameras to its target)
  camera.updateMatrixWorld();
  // Atmosphere- and altitude-dependent environment. What the sky looks like
  // depends on where the camera is (a ground camera tracking the vehicle at
  // 60 km still sees a blue sky); the light on the vehicle on where it is.
  const alt = f.alt;
  const body = data.scene.body || "earth";
  const Rb = skyMat.uniforms.uR.value, pc = camera.position.clone().add(vp);
  const camAlt = Math.hypot(pc.x, pc.y + Rb, pc.z) - Rb;
  lastCamAlt = camAlt;
  lastCamDist = camera.position.length();
  const earth = body === "earth", day0 = earth ? dayAt(0) : 1, dayCam = earth ? dayAt(camAlt) : 1;
  DARK = earth ? 1 - dayCam : 0;
  skyMat.uniforms.uDay.value = dayCam;
  skyMat.uniforms.uExpo.value = EXPO;
  skyMat.uniforms.uTw.value = earth ? twilightAt(camAlt) : 0;
  skyMat.uniforms.uAlt.value = camAlt;
  sky.position.copy(camera.position);
  stars.position.copy(camera.position);
  // Exposure is set for the sunlit vehicle and Earth: stars only faintly, high up.
  // (Stopped down for a flame after dark, the camera loses the stars too.)
  // (A camera exposed for sunlit ground on another world records no stars, as in
  // every Apollo photograph.)
  starMat.uniforms.uOpacity.value = (earth ? Math.max(0.4 * smooth(60000, 250000, camAlt), 0.9 * (1 - dayCam)) : (surface && SUN_EL > 0) || body === "titan" ? 0 : body === "mars" ? 0.25 : 1)
    * EXPO * EXPO;
  if (limb) limb.material.uniforms.uOn.value = smooth(85000, 120000, camAlt);     // seen from above the glowing shell
  if (haze) haze.material.uniforms.uOn.value = smooth(3000, 20000, camAlt);
  if (clouds) clouds.visible = camAlt > 2500;
  // (?fogk= scales the haze: about 5 gives the 20 to 30 km visibility of a humid coastal day near the ground)
  FOG.density = (FOG_D[body] || 0) * Math.exp(-Math.max(camAlt, 0) / 6000) * Number(qs.get("fogk") || 1);
  scene.fog = FOG.density > 1e-8 ? FOG : null;
  if (groundPatch) { groundPatch.material.uniforms.uTime.value = playT; groundPatch.visible = camAlt < 30000;     // (higher up the globe's imagery and clouds take over)
    groundPatch.material.uniforms.uFogD.value = FOG.density; groundPatch.material.uniforms.uDay.value = day0 * EXPO; }
  FOG.color.setRGB(0.66, 0.74, 0.86).multiplyScalar((0.03 + 0.97 * day0) * EXPO);
  // (300 m out when it casts the shadows of a landing site: placed 10 km out, the
  // shadow map lost its depth precision in the software renderer and drew none.)
  sun.position.copy(sunDir).multiplyScalar(surface || sun.castShadow ? 300 : 1e4);
  if (sun.castShadow && !surface && !vehicle.userData.shadowSet) {
    vehicle.traverse((o) => { if (o.isMesh && !o.material.isShaderMaterial && !o.material.transparent) o.castShadow = true; });
    vehicle.userData.shadowSet = true;
  }
  sun.target.position.set(0, 0, 0);
  hemi.intensity = (body === "earth" ? 0.55 * (1 - smooth(20000, 80000, alt)) + 0.12 : body === "mars" || body === "titan" ? 0.45 : 0.12)
    * (earth ? (0.05 + 0.95 * Math.max(dayAt(alt), sunlit(alt))) * EXPO : 1);
  sun.intensity = 2.4 * (earth ? sunlit(alt) : 1);
  if (surface) {
    // The light on another world's ground: its sunlight and the sky's (Mars' dusty sky
    // lights the shadows; Venus is overcast; the Moon has only the light off the ground).
    const P = surface.params, Ih = Math.max(P.skyI, P.bounceI, 1e-3);
    // The camera exposed for sunlit level ground (as the lander and Apollo cameras
    // were): irradiance from the sun at its elevation and from the sky, times the
    // soil's albedo, brought to one grey level.
    const lum = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    const Kx = SURF_EXPO / (lum(P.soil) * (P.sunI * Math.max(Math.sin(SUN_EL), 0.05) + P.skyI * lum(P.sky)));
    sun.color.setRGB(...P.sun); sun.intensity = P.sunI * Kx;
    hemi.color.setRGB(...P.sky.map((c) => c * P.skyI / Ih)); hemi.groundColor.setRGB(...P.bounce.map((c) => c * P.bounceI / Ih));
    hemi.intensity = Ih * Kx;
    surface.group.position.copy(world.position);
    surface.update(sunDir, world.position);
    if (!surface.vehShadow) {         // the vehicle's own shadow on the ground (not the glowing plumes')
      vehicle.traverse((o) => { if (o.isMesh && !o.material.isShaderMaterial && !o.material.transparent) o.castShadow = o.receiveShadow = true; });
      surface.vehShadow = true;
    }
  }
  moon.position.copy(moonDir).multiplyScalar(1e4);
  moon.intensity = MOON_I * (1 - sunlit(alt)) * EXPO;
  // The studio environment of the reflections stands for the sky: it dims with the
  // skylight on the vehicle and with the exposure (a hull lit by nothing but the
  // flame after dark).
  // (On another world the studio stands for that world's sky: next to nothing on the Moon.)
  const envK = earth ? (0.05 + 0.95 * Math.max(dayAt(alt), sunlit(alt))) * EXPO : surface ? surface.params.envK : 1;
  if (envK < 0.999 || lastEnvK < 0.999) {
    scene.traverse((o) => { if (o.material) [].concat(o.material).forEach((m) => {
      if (m.envMapIntensity === undefined) return;
      m.userData.env0 ??= m.envMapIntensity;
      m.envMapIntensity = m.userData.env0 * envK;
    }); });
    lastEnvK = envK;
  }
  // Flame light: on the pad, the hull and the clouds near the ground (noticeable after dark).
  flameLight.position.copy(vehicle.userData.engines.length ? vehicle.userData.engines[0].pivot.getWorldPosition(new THREE.Vector3()) : new THREE.Vector3());
  flameLight.position.y -= 6;
  flameLight.intensity = f.thrust > 0 ? 3.0e3 * Math.sqrt(f.thrust / 1e6) * (1 - 0.9 * day0) * (1 - smooth(300, 2000, alt)) : 0;
  if (trail) {
    trail.material.uniforms.uTime.value = playT;
    // Skylight on the trail in the Earth's shadow (seen through the same exposure).
    trail.material.uniforms.uSkyL.value.set(0.30, 0.40, 0.70).multiplyScalar(0.5 * (earth ? twilightAt(camAlt) : 0) * EXPO)
      .add(new THREE.Vector3(0.78, 0.83, 1.0).multiplyScalar(MOON_I / 2.4 * 4 * EXPO));
  }
  // Puffs: sun direction in view space; the flame lights the young cloud while
  // the engines fire close to the ground.
  const sunV = sunDir.clone().transformDirection(camera.matrixWorldInverse);
  const fire = f.thrust > 0 ? 1 - smooth(40, 600, alt) : 0;
  for (const b of billows) {
    const u = b.material.uniforms;
    // (?after= s, or 60 s for the lander camera: the scene that long after the end, the
    // dust settled, as the lander photographs were taken.)
    u.uTime.value = playT + (playT >= frames[frames.length - 1].t ? Number(qs.get("after") ?? (camMode === "lander" ? 60 : 0)) : 0) - b.userData.tStart;
    u.uSunV.value.copy(sunV);
    u.uFireI.value = fire;
    u.uAmb.value = day0 * EXPO;                 // (daylight on the cloud, through the exposure)
    u.uGlow.value = (1 - day0) * clamp(Math.pow(2, AE_EV - AE_EV_MAX), 0, 1);
  }
  // Transonic condensation collar and entry heating glow.
  const L = data.rocket.length;
  const vi = (f.mach > 0.85 && f.mach < 1.35 && alt < 14000 && f.qdyn > 12000 && data.scene.task === "launch")
    ? smooth(0.85, 0.95, f.mach) * (1 - smooth(1.2, 1.35, f.mach)) : 0;
  vapor.visible = vi > 0.01;
  if (vapor.visible) {
    const s0 = (vehicle.userData.geom.stages || [])[0];
    const sx = s0 ? s0.s0 + s0.length - vehicle.userData.cm : 0;
    const R0 = s0 ? s0.radius : 2;
    vapor.quaternion.copy(f._q).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -Math.PI / 2));
    vapor.position.set(sx, 0, 0).applyQuaternion(f._q);
    vapor.scale.set(R0 * 1.1, 9, R0 * 1.1);
    vapor.material.uniforms.uI.value = vi;
    vapor.material.uniforms.uTime.value = playT;
  }
  const heat = f.heat || 0;
  shock.visible = heat > 15000;
  if (shock.visible) {
    const lead = (f.venu && f.venu[2] < 0) ? -1 : 1;           // engines first when descending
    const base = -vehicle.userData.cm + (lead < 0 ? (data.rocket.stages[(data.rocket.serial || [0])[Math.min(f.cfg, 9)]] || { s0: 0 }).s0 : L);
    const R0 = 2.2;
    shock.scale.set(R0 * 1.6, R0 * 1.2, R0 * 1.6);
    shock.quaternion.copy(f._q).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), lead < 0 ? Math.PI / 2 : -Math.PI / 2));
    shock.position.set(base, 0, 0).applyQuaternion(f._q);
    shock.material.uniforms.uI.value = clamp((heat - 15000) / 120000, 0, 1);
  }
  updateHUD(f);
  updateGhosts(flameLight.position.clone().setY(flameLight.position.y + 6), f.thrust > 0 ? (0.15 + 0.85 * DARK) * wF : 0);
  if (CAMERA_FX) {
    // Rolling shutter: the camera's sideways turn during the ~1/60 s readout, as a
    // share of the frame width.
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
    let skew = 0;
    if (camYawPrev && playing && dt > 0) {
      const local = camYawPrev.clone().applyQuaternion(camera.quaternion.clone().invert());
      const rate = -Math.atan2(local.x, -local.z) / dt;                           // rad/s, + to the right
      const hfov = 2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) * camera.aspect);
      skew = clamp(rate * (1 / 60) / hfov, -0.05, 0.05);
    }
    camYawPrev = fwd;
    cameraPass.uniforms.uSkew.value = skew;
    cameraPass.uniforms.uFish.value = camMode === "rocket" ? 0.55 : camMode === "upcam" || camMode === "downcam" ? 0.3 : 0.0;
    cameraPass.uniforms.uTime.value = now / 1000;
  }
  updateForces(f);
  updateWindArrows(f);
  updatePath(f);
  composer.render();
  if (!RENDER) requestAnimationFrame(loop);
}
load().catch((e) => { $("msg").textContent = `ERROR: ${e.message}`; console.error(e); });
// A failure inside the render loop stops it: say so on the screen (with where).
window.addEventListener("error", (ev) => {
  const where = ev.error && ev.error.stack ? ev.error.stack.split("\n").slice(0, 4).join(" | ") : "";
  $("msg").style.display = "block";
  $("msg").textContent = `ERROR: ${ev.message}`;
  console.error(`viewer error: ${ev.message} ${where}`);
});

// The real flight at the same mission time, beside the model.
function refRows(f) {
  const tm = f.t - missionStart;
  if (tm < 0 || tm > ref.t[ref.t.length - 1]) return "";
  const vr = interp(tm, ref.t, ref.v) * 3.6, hr = interp(tm, ref.t, ref.h);
  const vm = (f.speed_rel ?? f.speed) * 3.6, hm = f.alt / 1000;
  const pct = (a, b) => `${a >= b ? "+" : ""}${(100 * (a - b) / Math.max(b, 1e-6)).toFixed(0)} %`;
  return `<br><br><span class="warn">${ref.name}</span><br><span class="k">VEL</span> <b>${Math.round(vr).toLocaleString("en-US")} km/h</b>` +
    `<br><span class="k">ALT</span> <b>${hr.toFixed(2)} km</b><br><span class="k">MODEL Δ</span> <b>${pct(vm, vr)} / ${pct(hm, hr)}</b>`;
}
