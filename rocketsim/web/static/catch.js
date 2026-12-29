// RocketSim catch viewer (/static/catch.html?episode=<catch scene>): path-traced stills of a tower catch, the vehicle at a
// logged moment between the arms of the tower with the forces on it as arrows. A page of its own, so the webcast, route,
// orbit and belt viewers are unchanged.
//
//   /static/catch.html?episode=<scene json under ROCKETSIM_RUNS>&spp=<samples per pixel>&w=&h=&exp=<exposure>
//                      &sun=<sun irradiance>&sky=<sky radiance>&tex=<path-tracer texture size WxH>&forces=0
//                      &gdn=<iterations> (guided denoise: the light filtered apart from the albedo, texture kept sharp)
//                      or &denoise=<sigma px> (hq_render's colour-only filter, softens texture)
//
// The scene (kind "catch") is in the site frame with z up
// (x east, y north, metres from the catch point); it holds rocket.models (per attached stage, a part list under
// ROCKETSIM_ASSETS/catch/, the station s0 of its aft end in the stack and the throttle of each of its mesh engines),
// scene.catch (tower [east, north, half width, height], arm_height, station, radius), scene.sun_dir, frames[0] (pos,
// q = [w, x, y, z] body to scene, cm, arrows) and shot (eye, look, up, focal_mm, aperture_mm, width, height, arrow_colors).
// The vehicle, the tower, the ground, the sun (an area light with the solar disk's solid angle) and the sky (an
// environment map) are path-traced by hq_render.js; the exhaust sprites are drawn on the tone-mapped frame against the
// traced depth, then the force arrows on top in display colours.
// window.__ready turns true after loading; window.__render() draws the still; window.__png() returns it as a data URL.
import * as THREE from "three";
import { HQRenderer } from "./hq_render.js";

const qs = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);
const ASSETS = qs.get("assets") || "/assets/catch/";
const ASSETS_ROOT = ASSETS.replace(/catch\/$/, "");
const SPP = Number(qs.get("spp") || 256);
const EXPOSURE = Number(qs.get("exp") || 1.0);
const SUN_E = Number(qs.get("sun") || 5.0);           // irradiance of the sun on a surface facing it
const SKY_L = Number(qs.get("sky") || 0.5);           // radiance of the sky at the horizon
const [TEXW, TEXH] = (qs.get("tex") || "4096x2048").split("x").map(Number).concat([0]).map((v, i, a) => v || a[0]);
const FORCES = qs.get("forces") !== "0";
const GDN = Number(qs.get("gdn") || 0);                 // guided denoise iterations (0 = off)
const msg = (s) => { const m = $("msg"); if (m) { m.textContent = s; m.style.display = s ? "flex" : "none"; } };

// site frame (z up) -> three (y up), as webcast.js
const toThree = (p) => new THREE.Vector3(p[0], p[2], -p[1]);
const Q_ENU = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1));
const quatOf = (q) => Q_ENU.clone().multiply(new THREE.Quaternion(q[1], q[2], q[3], q[0]));

async function loadMesh(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`missing ${url}`);
  const buf = await r.arrayBuffer();
  const n = new DataView(buf).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  const base = 4 + n, g = new THREE.BufferGeometry();
  for (const [name, [off, count, k]] of Object.entries(head.attrs))
    g.setAttribute(name, new THREE.BufferAttribute(new Float32Array(buf, base + off, count), k));
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(buf, base + head.index[0], head.index[1]), 1));
  g.userData = head;
  return g;
}
const texLoader = new THREE.TextureLoader();
const texCache = new Map();
function tex(path, srgb) {
  const key = path + (srgb ? ":s" : "");
  if (!texCache.has(key)) texCache.set(key, new Promise((res, rej) => texLoader.load(ASSETS + path, (t) => {
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.anisotropy = 16;
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    res(t);
  }, undefined, () => rej(new Error(`missing ${path}`)))));
  return texCache.get(key);
}
function rng(seed) { let s = seed >>> 0; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296); }

// Ground maps: value noise in octaves around a base colour (sand, concrete), sRGB albedo and a roughness map.
function noiseMaps(size, seed, rgb, amp, rough, roughAmp, cells = 8) {
  const r = rng(seed), oct = [];
  for (let o = 0; o < 5; o++) {
    const n = cells << o, g = new Float32Array((n + 1) * (n + 1));
    for (let i = 0; i < g.length; i++) g[i] = r();
    oct.push({ n, g });
  }
  const val = (u, v) => {
    let s = 0, w = 0.5, tw = 0;
    for (const { n, g } of oct) {
      const x = u * n, y = v * n, i = Math.floor(x), j = Math.floor(y), fx = x - i, fy = y - j;
      const a = g[(j % n) * (n + 1) + (i % n)], b = g[(j % n) * (n + 1) + ((i + 1) % n)];
      const c = g[((j + 1) % n) * (n + 1) + (i % n)], d = g[((j + 1) % n) * (n + 1) + ((i + 1) % n)];
      const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
      s += w * (a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy); tw += w; w *= 0.5;
    }
    return s / tw - 0.5;
  };
  const ca = document.createElement("canvas"), cr = document.createElement("canvas");
  ca.width = ca.height = cr.width = cr.height = size;
  const xa = ca.getContext("2d"), xr = cr.getContext("2d");
  const ia = xa.createImageData(size, size), ir = xr.createImageData(size, size);
  for (let j = 0; j < size; j++) for (let i = 0; i < size; i++) {
    const v = val(i / size, j / size), k = 4 * (j * size + i), f = 1 + amp * 2 * v;
    for (let c = 0; c < 3; c++) ia.data[k + c] = Math.min(255, Math.max(0, 255 * Math.pow(rgb[c] * f, 1 / 2.2)));
    ia.data[k + 3] = 255;
    const rr = Math.min(1, Math.max(0, rough + roughAmp * 2 * v));
    ir.data[k] = ir.data[k + 1] = ir.data[k + 2] = 255 * rr; ir.data[k + 3] = 255;
  }
  xa.putImageData(ia, 0, 0); xr.putImageData(ir, 0, 0);
  const ta = new THREE.CanvasTexture(ca), tr = new THREE.CanvasTexture(cr);
  ta.colorSpace = THREE.SRGBColorSpace; tr.colorSpace = THREE.NoColorSpace;
  for (const t of [ta, tr]) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 16; }
  return [ta, tr];
}

// Sky radiance (three's y-up equirectangular map): the horizon colour blending into the zenith colour, a glow around
// the sun, and below the horizon the ground's light; the sun itself is the area light. Colours from scene.look
// (sky_horizon, sky_zenith, sky_ground), Earth's by default.
const SKY_EARTH = { sky_horizon: [0.78, 0.87, 1.0], sky_zenith: [0.25, 0.43, 0.88], sky_ground: [0.42, 0.4, 0.36] };
function skyMap(sunY, look = {}, w = 1024, h = 512) {
  const hz = look.sky_horizon || SKY_EARTH.sky_horizon, ze = look.sky_zenith || SKY_EARTH.sky_zenith;
  const gd = look.sky_ground || SKY_EARTH.sky_ground;
  const data = new Float32Array(w * h * 4), d = new THREE.Vector3();
  for (let j = 0; j < h; j++) {
    // three's equirect lookup: u = atan2(z, x) / 2 pi + 1/2, v = asin(y) / pi + 1/2, row 0 at v = 0 (the nadir)
    const th = Math.PI * (j + 0.5) / h, cy = -Math.cos(th), sy = Math.sin(th);
    for (let i = 0; i < w; i++) {
      const ph = 2 * Math.PI * (i + 0.5) / w;
      d.set(-Math.cos(ph) * sy, cy, -Math.sin(ph) * sy);
      const up = d.y, mu = Math.max(d.dot(sunY), -1);
      let r, g, b;
      if (up >= 0) {
        const z = Math.pow(up, 0.45);
        r = hz[0] + (ze[0] - hz[0]) * z; g = hz[1] + (ze[1] - hz[1]) * z; b = hz[2] + (ze[2] - hz[2]) * z;
        const glow = 0.9 * Math.pow(Math.max(mu, 0), 24) + 0.25 * Math.pow(Math.max(mu, 0), 4);
        r += glow; g += 0.92 * glow; b += 0.8 * glow;
      } else {
        [r, g, b] = gd;
        const k = Math.min(1, -up * 8);
        r *= 0.6 + 0.4 * (1 - k); g *= 0.6 + 0.4 * (1 - k); b *= 0.6 + 0.4 * (1 - k);
      }
      const o = 4 * (j * w + i);
      data[o] = r * SKY_L; data[o + 1] = g * SKY_L; data[o + 2] = b * SKY_L; data[o + 3] = 1;
    }
  }
  const t = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.FloatType);
  t.mapping = THREE.EquirectangularReflectionMapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearFilter;
  t.needsUpdate = true;
  return t;
}

// Height grid (rows north, columns east, from (e0, n0) at res metres) as a mesh in three's frame; UVs in metres / 40.
// lower: [e_min, e_max, n_min, n_max, dz], heights inside that box dropped by dz (under a finer grid that covers it).
function gridMesh(h, e0, n0, res, mat, lower = null) {
  const m = h.length, k = h[0].length, pos = new Float32Array(m * k * 3), uv = new Float32Array(m * k * 2);
  for (let i = 0; i < m; i++) for (let j = 0; j < k; j++) {
    const e = e0 + j * res, n = n0 + i * res, o = i * k + j;
    let z = h[i][j];
    if (lower && e > lower[0] && e < lower[1] && n > lower[2] && n < lower[3]) z -= lower[4];
    pos.set([e, z, -n], 3 * o);
    uv.set([e / 40, n / 40], 2 * o);
  }
  const idx = new Uint32Array((m - 1) * (k - 1) * 6);
  let q = 0;
  for (let i = 0; i < m - 1; i++) for (let j = 0; j < k - 1; j++) {
    const a = i * k + j, b = a + 1, c = a + k, d = c + 1;
    idx.set([a, b, d, a, d, c], q); q += 6;               // counter-clockwise seen from above
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g.computeVertexNormals();
  return new THREE.Mesh(g, mat);
}

// ---- space scenes: the Earth below, ray cast per pixel (the Earth shader of orbit.js, default look, with a hit behind
// the ray treated as a miss), maps NASA Blue Marble and its cloud map from ROCKETSIM_ASSETS/earth/. Render axes = the
// scene's site frame (z up); the Earth's centre lies alt below the origin; geoM turns render axes into Earth-fixed ones.
const EARTH_GLSL = /* glsl */ `
uniform sampler2D tDay, tCloud;
uniform vec3 sunTo; uniform float sunI; uniform float alt;
uniform mat3 geoM;              // render axes at the Earth's centre -> Earth-fixed (x to lon 0, z to the north pole)
const float RE = 6371000.0, RA = 6461000.0;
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
  // (a hit behind the ray is a miss: orbit.js shades it and draws a mirrored Earth above 16.6 deg at 277 km)
  if (disc < 0.0 || -b - sqrt(max(disc, 0.0)) < 0.0) {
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
  float fields = smoothstep(0.47, 0.66, fbmg(q, 7, 0.62));
  float cumulus = smoothstep(0.60, 0.74, fbmg(gm / 14000.0 + 17.0, 3, 0.6)) * smoothstep(0.55, 0.68, fbmg(gm / 320000.0 + 41.0, 2, 0.5));
  float weather = smoothstep(0.12, 0.6, cm);
  float cloud = max(fields * (0.25 + (1.0 - 0.25) * weather), cumulus * (0.4 + 0.6 * weather));
  float det = fbmg(gm / 3000.0 + 7.0, 4, 0.55);
  float mu = max(dot(n, sunTo), 0.0);
  vec3 alb = day * (1.0 - water * 0.5);
  
  vec3 col = alb * mu * sunI / PI;
  // sun glint on the water (GGX, roughness 0.25)
  vec3 hv = normalize(sunTo - d); float nh = max(dot(n, hv), 0.0), a2 = 0.0625;
  float D = a2 / (PI * pow(nh * nh * (a2 - 1.0) + 1.0, 2.0));
  col += water * (1.0 - cloud) * 0.02 * D * mu * sunI;
  col = mix(col, vec3(0.86, 0.89, 0.92) * (0.78 + 0.3 * det) * mu * sunI / PI * 1.05, cloud);
  // the air between, single Rayleigh scattering: per-channel vertical optical depth tau, slant path 1 / cos of the
  // view angle at the ground; light from the ground is attenuated, sunlight scattered into the ray is added
  vec3 tau = vec3(0.020, 0.042, 0.085);
  float facing = max(abs(dot(n, -d)), 0.035);
  vec3 T = exp(-tau / facing);
  float muv = 0.35 + 0.65 * clamp(dot(normalize(o - CE), sunTo), 0.0, 1.0);
  col = col * T + (1.0 - T) * vec3(0.55, 0.75, 1.0) * muv * sunI / PI * 0.32;
  return col;
}`;
const VERT_FS = "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }";
async function earthLayer(sp, sunTo) {
  const tl = new THREE.TextureLoader();
  const [day, cloud] = await Promise.all(["earth/earth_bm.jpg", "earth/earth_clouds.jpg"].map((f) => tl.loadAsync(ASSETS_ROOT + f)));
  for (const t of [day, cloud]) {
    t.colorSpace = t === day ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.anisotropy = 16;
    t.minFilter = THREE.LinearMipmapLinearFilter; t.wrapS = THREE.RepeatWrapping;
  }
  const g = sp.geoM;                                       // row-major 3 x 3
  const uniforms = { tDay: { value: day }, tCloud: { value: cloud }, sunTo: { value: sunTo.clone() }, sunI: { value: sp.sun_I },
    alt: { value: sp.altitude_m }, geoM: { value: new THREE.Matrix3().set(...g[0], ...g[1], ...g[2]) },
    camW: { value: new THREE.Matrix4() }, projI: { value: new THREE.Matrix4() }, origin: { value: new THREE.Vector3() } };
  const view = new THREE.ShaderMaterial({ uniforms, vertexShader: VERT_FS, depthTest: false, depthWrite: false,
    fragmentShader: `precision highp float; varying vec2 vUv; uniform mat4 camW, projI; ${EARTH_GLSL}
      void main() {
        vec4 v = projI * vec4(vUv * 2.0 - 1.0, 1.0, 1.0); v /= v.w;
        vec3 dW = normalize((camW * vec4(v.xyz, 0.0)).xyz), oW = (camW * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
        gl_FragColor = vec4(earth(vec3(oW.x, -oW.z, oW.y), vec3(dW.x, -dW.z, dW.y)), 1.0);
      }` });
  // the same radiance in all directions from the origin, in three's equirect layout, for the path tracer's environment
  const env = new THREE.ShaderMaterial({ uniforms, vertexShader: VERT_FS, depthTest: false, depthWrite: false,
    fragmentShader: `precision highp float; varying vec2 vUv; uniform vec3 origin; ${EARTH_GLSL}
      void main() {
        float a = (vUv.x - 0.5) * 2.0 * PI, p = (1.0 - vUv.y) * PI;
        vec3 dW = vec3(sin(p) * cos(a), cos(p), sin(p) * sin(a));        // three's equirect lookup: u = atan2(z, x) / 2 pi + 1/2
        gl_FragColor = vec4(earth(origin, vec3(dW.x, -dW.z, dW.y)), 1.0);
      }` });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), view);
  quad.frustumCulled = false;
  const fs = new THREE.Scene();
  fs.add(quad);
  const fsCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const down = new THREE.ShaderMaterial({ uniforms: { tSrc: { value: null }, texel: { value: new THREE.Vector2() } },
    vertexShader: VERT_FS, depthTest: false, depthWrite: false,
    fragmentShader: `uniform sampler2D tSrc; uniform vec2 texel; varying vec2 vUv;
      void main() { vec4 s = vec4(0.0);                      // 4 x 4 box over the supersampled layer
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) s += texture2D(tSrc, vUv + texel * (vec2(float(i), float(j)) - 1.5));
        gl_FragColor = s / 16.0; }` });
  let big = null;
  return {
    // the background: the Earth at SS times the frame's resolution, averaged down into the target
    background(r, cam, tgt, SS = 4) {
      const w = tgt.width * SS, h = tgt.height * SS;
      if (!big || big.width !== w) big = new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, depthBuffer: false });
      cam.updateMatrixWorld();
      uniforms.camW.value.copy(cam.matrixWorld);
      uniforms.projI.value.copy(cam.projectionMatrixInverse);
      quad.material = view;
      r.setRenderTarget(big);
      r.render(fs, fsCam);
      quad.material = down;
      down.uniforms.tSrc.value = big.texture;
      down.uniforms.texel.value.set(1 / w, 1 / h);
      r.setRenderTarget(tgt);
      r.render(fs, fsCam);
    },
    environment(r, W = 1024, H = 512) {
      const rt = new THREE.WebGLRenderTarget(W, H, { type: THREE.FloatType, depthBuffer: false });
      quad.material = env;
      r.setRenderTarget(rt);
      r.render(fs, fsCam);
      const px = new Float32Array(W * H * 4);
      r.readRenderTargetPixels(rt, 0, 0, W, H, px);
      r.setRenderTarget(null);
      rt.dispose();
      const t = new THREE.DataTexture(px, W, H, THREE.RGBAFormat, THREE.FloatType);
      t.mapping = THREE.EquirectangularReflectionMapping; t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true;
      return t;
    },
  };
}

// ---- guided denoise (?gdn=<iterations>, ?gsig=<light sigma>, ?gz=<depth sigma, share of the distance>, ?ga=<albedo
// sigma>): the traced light divided by the surface albedo (a raster pass with each mesh's base colour and map), filtered
// by an edge-avoiding a-trous wavelet (5 x 5 B3 kernel, steps 1, 2, 4, ...; weights from the normal, the depth, the
// light's luminance, the albedo and the roughness, the normals with the normal maps applied, so the fine shadows of a
// lattice and the bumps and gloss of a textured hull are not averaged away), multiplied back by the albedo. Texture detail
// is carried by the albedo and stays sharp; the sampling noise of the light is averaged. Pixels the traced layer covers
// only in part (silhouettes) or whose albedo is near black pass unfiltered.
// On a surface with a normal map (the steel hull) the bumps show in the light itself, as crinkles in its reflections, not
// in the albedo, and a light sigma wide enough to clean sand and sky averages them away (2026-12-07:
// the default lost the hull's crinkle to Cycles, a sigma small enough to keep it left the sand grainier than Cycles').
// ?gsn=<factor> multiplies the light sigma on normal-mapped surfaces only (0.03: the hull keeps its crinkle, the rest is
// filtered as before); the default 1 changes nothing. The roughness guide's blue channel marks those surfaces.
function guidedDenoiser(renderer, W, H) {
  const hf = { type: THREE.HalfFloatType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter };
  const albRT = new THREE.WebGLRenderTarget(W, H, { ...hf, depthBuffer: true, samples: 4 });
  const gRT = new THREE.WebGLRenderTarget(W, H, { ...hf, depthBuffer: true });      // view-space normal (normal maps applied)
  const zRT = new THREE.WebGLRenderTarget(W, H, { ...hf, depthBuffer: true });      // linear depth
  const rRT = new THREE.WebGLRenderTarget(W, H, { ...hf, depthBuffer: true });      // roughness (value times its map)
  const ping = [0, 1].map(() => new THREE.WebGLRenderTarget(W, H, { type: THREE.FloatType, minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter, depthBuffer: false }));
  const out = new THREE.WebGLRenderTarget(W, H, { type: THREE.FloatType, depthBuffer: false });
  const zMat = new THREE.ShaderMaterial({
    vertexShader: `varying float vZ; void main() { vec4 mv = modelViewMatrix * vec4(position, 1.0); vZ = -mv.z;
      gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `varying float vZ; void main() { gl_FragColor = vec4(vZ); }`, side: THREE.DoubleSide });
  const nrmCache = new Map(), rghCache = new Map();
  const nrmOf = (m) => {
    if (!nrmCache.has(m)) nrmCache.set(m, new THREE.MeshNormalMaterial({ normalMap: m.normalMap || null,
      normalScale: m.normalScale ? m.normalScale.clone() : new THREE.Vector2(1, 1), side: THREE.DoubleSide }));
    return nrmCache.get(m);
  };
  const rghOf = (m) => {
    if (!rghCache.has(m)) { const r = m.roughness ?? 1;
      rghCache.set(m, new THREE.MeshBasicMaterial({ map: m.roughnessMap || null, color: new THREE.Color(r, r, m.normalMap ? r : 0), side: THREE.DoubleSide, toneMapped: false })); }
    return rghCache.get(m);
  };
  const albCache = new Map();
  const albOf = (m) => {
    if (!albCache.has(m)) albCache.set(m, new THREE.MeshBasicMaterial({ map: m.map || null, color: m.color ? m.color.clone() : new THREE.Color(1, 1, 1),
      side: THREE.DoubleSide, toneMapped: false }));
    return albCache.get(m);
  };
  const VS = "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }";
  const lum = "float lum(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }";
  const demod = new THREE.ShaderMaterial({ uniforms: { tPt: { value: null }, tAlb: { value: null } }, vertexShader: VS,
    depthTest: false, depthWrite: false,
    fragmentShader: `uniform sampler2D tPt, tAlb; varying vec2 vUv;
      void main() { vec4 p = texture2D(tPt, vUv); vec3 a = texture2D(tAlb, vUv).rgb;
        bool ok = p.a > 0.995 && max(a.r, max(a.g, a.b)) > 0.02 && !any(isnan(p)) && !any(isinf(p));
        gl_FragColor = ok ? vec4(p.rgb / max(a, vec3(0.02)), 1.0) : vec4(0.0); }` });     // alpha: filtered or not
  const atrous = new THREE.ShaderMaterial({ uniforms: { tL: { value: null }, tG: { value: null }, tA: { value: null },
    tZ: { value: null }, tR: { value: null }, texel: { value: new THREE.Vector2(1 / W, 1 / H) }, stepPx: { value: 1 },
    sigL: { value: 0.35 }, sigZ: { value: 0.002 }, sigA: { value: 0.08 }, sigN: { value: 1.0 } }, vertexShader: VS, depthTest: false, depthWrite: false,
    fragmentShader: `uniform sampler2D tL, tG, tA, tZ, tR; uniform vec2 texel; uniform float stepPx, sigL, sigZ, sigA, sigN; varying vec2 vUv; ${lum}
      vec3 nrm(vec2 uv) { return normalize(texture2D(tG, uv).xyz * 2.0 - 1.0); }
      void main() {
        vec4 c = texture2D(tL, vUv);
        if (c.a < 0.5) { gl_FragColor = c; return; }
        vec3 n0 = nrm(vUv); float z0 = texture2D(tZ, vUv).r, r0 = texture2D(tR, vUv).r;
        float l0 = lum(c.rgb); vec3 a0 = texture2D(tA, vUv).rgb;
        float sl = sigL * (texture2D(tR, vUv).b > 0.5 * r0 + 1e-4 ? sigN : 1.0);   // (a normal-mapped surface: blue = red)
        float k[5]; k[0] = 0.0625; k[1] = 0.25; k[2] = 0.375; k[3] = 0.25; k[4] = 0.0625;
        vec3 s = vec3(0.0); float ws = 0.0;
        for (int i = -2; i <= 2; i++) for (int j = -2; j <= 2; j++) {
          vec2 uv = vUv + texel * stepPx * vec2(float(i), float(j));
          vec4 q = texture2D(tL, uv);
          if (q.a < 0.5) continue;
          float wn = pow(max(dot(n0, nrm(uv)), 0.0), 64.0);
          // depth relative to the distance, the light's luminance, and the albedo (each material filtered with itself)
          float wz = exp(-abs(z0 - texture2D(tZ, uv).r) / (sigZ * z0 * stepPx + 1e-3));
          float wr = exp(-abs(r0 - texture2D(tR, uv).r) / 0.04);              // roughness: specular texture kept
          float wl = exp(-abs(lum(q.rgb) - l0) / (sl * (sqrt(l0) + 0.05)));
          float wa = exp(-length(texture2D(tA, uv).rgb - a0) / sigA);
          float w = k[i + 2] * k[j + 2] * wn * wz * wl * wa * wr;
          s += q.rgb * w; ws += w;
        }
        gl_FragColor = vec4(s / max(ws, 1e-6), 1.0);
      }` });
  // Silhouettes (?rim=0 turns this off): pixels the traced layer covers only in part came out brighter than both the
  // surface and the sky behind it (a 1-pixel line round a white hull and along the horizon, where Cycles shows a slightly
  // dark limb). Such a pixel's own colour (colour over coverage) takes at most the brightness of its brightest fully
  // covered neighbour within 2 pixels, then goes back over the background as before; the hue is kept. Clamping fully
  // covered grazing pixels as well darkened the edges of every lattice member and the ground beside them, so it is not done.
  const remod = new THREE.ShaderMaterial({ uniforms: { tPt: { value: null }, tAlb: { value: null }, tL: { value: null },
    texel: { value: new THREE.Vector2(1 / W, 1 / H) }, rim: { value: 1 } }, vertexShader: VS,
    depthTest: false, depthWrite: false,
    fragmentShader: `uniform sampler2D tPt, tAlb, tL; uniform vec2 texel; uniform float rim; varying vec2 vUv; ${lum}
      vec3 col(vec2 uv) { vec4 l = texture2D(tL, uv); return l.a > 0.5 ? l.rgb * max(texture2D(tAlb, uv).rgb, vec3(0.02)) : texture2D(tPt, uv).rgb; }
      void main() { vec4 p = texture2D(tPt, vUv);
        vec3 c = col(vUv);
        if (rim > 0.5 && p.a > 0.001 && p.a < 0.995) {
          float m = -1.0;
          for (int i = -2; i <= 2; i++) for (int j = -2; j <= 2; j++) {
            vec2 uv = vUv + texel * vec2(float(i), float(j));
            vec4 q = texture2D(tPt, uv);
            if (q.a < 0.995 || any(isnan(q)) || any(isinf(q))) continue;
            m = max(m, lum(col(uv)));
          }
          vec3 o = c / p.a;
          float lo = lum(o);
          if (m >= 0.0 && lo > m) c = o * (m / lo) * p.a;
        }
        gl_FragColor = vec4(c, p.a); }` });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), demod);
  quad.frustumCulled = false;
  const fs = new THREE.Scene(); fs.add(quad);
  const fsCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const pass = (mat, tgt) => { quad.material = mat; renderer.setRenderTarget(tgt); renderer.render(fs, fsCam); };
  return (scene, camera, traced, iters = 4, sigL = 0.35, sigZ = 0.001, sigA = 0.04, sigN = 1.0) => {
    // guides: albedo (base colour and map) and view-space normal with linear depth, from the same camera
    const saved = [], bg = scene.background, env = scene.environment;
    scene.background = null;
    scene.traverse((o) => { if (o.isMesh) { saved.push([o, o.material]); o.material = albOf(o.material); } });
    renderer.setRenderTarget(albRT); renderer.setClearColor(0x000000, 0); renderer.clear(); renderer.render(scene, camera);
    for (const [o, m] of saved) o.material = nrmOf(m);
    renderer.setRenderTarget(gRT); renderer.clear(); renderer.render(scene, camera);
    for (const [o, m] of saved) o.material = zMat;
    renderer.setRenderTarget(zRT); renderer.clear(); renderer.render(scene, camera);
    for (const [o, m] of saved) o.material = rghOf(m);
    renderer.setRenderTarget(rRT); renderer.clear(); renderer.render(scene, camera);
    for (const [o, m] of saved) o.material = m;
    scene.background = bg; scene.environment = env;
    demod.uniforms.tPt.value = traced; demod.uniforms.tAlb.value = albRT.texture;
    pass(demod, ping[0]);
    let k = 0;
    for (let i = 0; i < iters; i++) {
      atrous.uniforms.tL.value = ping[k].texture; atrous.uniforms.tG.value = gRT.texture; atrous.uniforms.tA.value = albRT.texture;
      atrous.uniforms.tZ.value = zRT.texture; atrous.uniforms.tR.value = rRT.texture;
      atrous.uniforms.stepPx.value = 1 << i; atrous.uniforms.sigL.value = sigL;
      atrous.uniforms.sigZ.value = sigZ; atrous.uniforms.sigA.value = sigA; atrous.uniforms.sigN.value = sigN;
      pass(atrous, ping[1 - k]); k = 1 - k;
    }
    remod.uniforms.tPt.value = traced; remod.uniforms.tAlb.value = albRT.texture; remod.uniforms.tL.value = ping[k].texture;
    remod.uniforms.rim.value = Number(qs.get("rim") ?? 1);
    pass(remod, out);
    renderer.setRenderTarget(null);
    return out.texture;
  };
}

// mats: material by name, or a function (part name, material name) -> material
async function partGroup(def, mats) {
  const g = new THREE.Group();
  let tris = 0;
  const pick = typeof mats === "function" ? mats : (name, key) => mats[key] || mats.steel;
  await Promise.all(Object.entries(def.parts).map(async ([name, part]) => {
    const geo = await loadMesh(ASSETS + part.file);
    const m = new THREE.Mesh(geo, pick(name, part.material));
    m.name = name;
    g.add(m);
    tris += geo.userData.n_tri;
  }));
  g.userData.tris = tris;
  return g;
}

async function build(data) {
  const sc = data.scene, fr = data.frames[0], shot = data.shot, look = sc.look || {};
  const W = Number(qs.get("w") || shot.width), H = Number(qs.get("h") || shot.height);
  const renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(1);
  renderer.setSize(W, H, false);
  renderer.domElement.style.width = "100vw"; renderer.domElement.style.height = "auto";
  $("view").appendChild(renderer.domElement);
  const fovV = 2 * Math.atan((shot.aperture_mm * H / W / 2) / shot.focal_mm) * 180 / Math.PI;
  const eye = toThree(shot.eye), target = toThree(shot.look);
  const camera = new THREE.PerspectiveCamera(fovV, W / H, 0.5, 20000);
  camera.position.copy(eye); camera.up.set(0, 1, 0); camera.lookAt(target); camera.updateMatrixWorld();

  const scene = new THREE.Scene();
  const sunY = toThree(sc.sun_dir).normalize();
  const sunCol = new THREE.Color(1.0, 0.96, 0.9);
  {
    const D = 1e6, omega = Math.PI * Math.pow(0.265 * Math.PI / 180, 2), side = Math.sqrt(omega) * D;
    const sunE = qs.get("sun") || !sc.space ? SUN_E : sc.space.sun_I;
    const sun = new THREE.RectAreaLight(sunCol, sunE / omega, side, side);
    sun.position.copy(sunY).multiplyScalar(D);
    sun.lookAt(0, 0, 0);
    scene.add(sun);
  }
  const earth = sc.space ? await earthLayer(sc.space, new THREE.Vector3(...sc.sun_dir).normalize()) : null;
  const sky = earth ? null : skyMap(sunY, look);
  scene.environment = earth ? earth.environment(renderer) : sky;

  // ---- space: the released bodies (boxes in body axes: size [x, y, z] and offset along x, material silver or rosa)
  const bodyMats = { silver: new THREE.MeshStandardMaterial({ color: new THREE.Color("#C9CDD3"), roughness: 0.3, metalness: 0.9 }),
    rosa: new THREE.MeshStandardMaterial({ color: new THREE.Color("#141824"), roughness: 0.35, metalness: 0.1 }) };
  for (const b of sc.bodies || []) {
    const g = new THREE.Group();
    g.position.copy(toThree(b.pos));
    g.quaternion.copy(quatOf(b.q));
    for (const pt of b.parts) {
      // in body axes, as the vehicle's parts (the group turns body axes into the scene's)
      const m = new THREE.Mesh(new THREE.BoxGeometry(...pt.size), bodyMats[pt.material] || bodyMats.silver);
      m.position.set(pt.offset, 0, 0);
      g.add(m);
    }
    scene.add(g);
  }

  let towerTris = 0;
  if (!sc.space) {
    // ---- ground: sand (scene.look.sand, Earth's by default) out to 3 km, a concrete apron round a tower
    const [sandA, sandR] = noiseMaps(1024, 11, look.sand || [0.52, 0.47, 0.38], look.sand_amp ?? 0.24, 0.95, 0.04, 6);
    const sandMat = new THREE.MeshStandardMaterial({ map: sandA, roughnessMap: sandR, roughness: 1.0, metalness: 0 });
    if (sc.ground) {
      // the recorded terrain: a fine grid round the vehicle, the coarse grid beyond (dropped 1 m under the fine one),
      // a far disc at the coarse grid's lowest edge
      const fg = sc.ground.fine, cg = sc.ground.coarse, cres = 2 * cg.half / (cg.n - 1);
      const box = [fg.e0 + 4, fg.e0 + (fg.n - 1) * fg.res - 4, fg.n0 + 4, fg.n0 + (fg.n - 1) * fg.res - 4, 1.0];
      scene.add(gridMesh(fg.heights, fg.e0, fg.n0, fg.res, sandMat));
      scene.add(gridMesh(cg.heights, -cg.half, -cg.half, cres, sandMat, box));
      const rim = Math.min(...cg.heights[0], ...cg.heights[cg.n - 1], ...cg.heights.map((r) => r[0]), ...cg.heights.map((r) => r[cg.n - 1]));
      const farMat = sandMat.clone();
      const far = new THREE.Mesh(new THREE.RingGeometry(cg.half * 0.98, 30000, 128, 1), farMat);
      far.rotation.x = -Math.PI / 2; far.position.y = rim - 0.5;
      scene.add(far);
    } else {
      // (out to 30 km: the horizon of a camera 70 m up is 30 km away)
      sandA.repeat.set(600, 600); sandR.repeat.set(600, 600);
      const ground = new THREE.Mesh(new THREE.CircleGeometry(30000, 192), sandMat);
      ground.rotation.x = -Math.PI / 2; ground.position.y = -0.05;
      scene.add(ground);
    }
    // ---- a landing pad (scene.pad: radius of the target circle): a concrete disc with the circle and a centre ring painted
    if (sc.pad) {
      const [padA, padR] = noiseMaps(1024, 7, [0.58, 0.57, 0.54], 0.1, 0.85, 0.06, 10);
      padA.repeat.set(4, 4); padR.repeat.set(4, 4);
      const rp = sc.pad.radius || 25;
      const pad = new THREE.Mesh(new THREE.CircleGeometry(rp * 1.6, 128),
        new THREE.MeshStandardMaterial({ map: padA, roughnessMap: padR, roughness: 1.0, metalness: 0 }));
      pad.rotation.x = -Math.PI / 2; pad.position.y = 0.02;
      scene.add(pad);
      const paintMat = new THREE.MeshStandardMaterial({ color: new THREE.Color(0.75, 0.75, 0.73), roughness: 0.6, metalness: 0 });
      for (const [r0, r1] of [[rp - 0.6, rp + 0.6], [5.4, 6.6]]) {
        const ring = new THREE.Mesh(new THREE.RingGeometry(r0, r1, 192, 1), paintMat);
        ring.rotation.x = -Math.PI / 2; ring.position.y = 0.035;
        scene.add(ring);
      }
    }
    const cat = sc.catch;
    if (cat) {
      const [conA, conR] = noiseMaps(1024, 5, [0.6, 0.59, 0.56], 0.1, 0.85, 0.06, 10);
      conA.repeat.set(6, 6); conR.repeat.set(6, 6);
      const apron = new THREE.Mesh(new THREE.CircleGeometry(75, 96),
        new THREE.MeshStandardMaterial({ map: conA, roughnessMap: conR, roughness: 1.0, metalness: 0 }));
      apron.rotation.x = -Math.PI / 2; apron.position.y = 0.02;
      scene.add(apron);

      // ---- tower and arms (tower.json: tower-local frame x east, y north, z up, origin at the base centre)
      const [te, tn, half] = cat.tower;
      const steel = new THREE.MeshStandardMaterial({ color: new THREE.Color(0.5, 0.51, 0.52), roughness: 0.55, metalness: 0.75 });
      const towerDef = await (await fetch(`${ASSETS}tower/tower.json`)).json();
      const tmats = { steel, dark: new THREE.MeshStandardMaterial({ color: new THREE.Color(0.12, 0.12, 0.125), roughness: 0.7, metalness: 0.3 }),
        core: new THREE.MeshStandardMaterial({ color: new THREE.Color(0.2, 0.2, 0.21), roughness: 0.8, metalness: 0.2 }) };
      const towerParts = await partGroup({ parts: Object.fromEntries(Object.entries(towerDef.parts).filter(([k]) =>
        !k.startsWith("arm") && k !== "carriage" && !k.startsWith("mount"))) }, tmats);
      // the launch mount stands on the pad, the origin of the scene (mount parts are in the pad's frame)
      const mountDef = Object.fromEntries(Object.entries(towerDef.parts).filter(([k]) => k.startsWith("mount")));
      if (Object.keys(mountDef).length && sc.mount !== false) {
        const mount = await partGroup({ parts: mountDef }, tmats);
        const mg = new THREE.Group();
        mg.quaternion.copy(Q_ENU);
        mg.add(mount);
        scene.add(mg);
      }
      const tw = new THREE.Group();
      tw.quaternion.copy(Q_ENU);
      tw.position.copy(toThree([te, tn, 0]));
      tw.add(towerParts);
      scene.add(tw);
      // arms: roots on the face toward the catch point, on both sides of the vehicle, each turned so that its -y runs toward
      // the catch point (tower-local frame; the catch point is at (-te, -tn)); the carriage on the same face
      const ul = Math.hypot(te, tn) || 1, u = [-te / ul, -tn / ul], s = [u[1], -u[0]];
      const yaw = Math.atan2(u[0], -u[1]);
      const R = data.rocket.radius || 4.5;
      for (const [k, name] of [[-1, "arm_left"], [1, "arm_right"]]) {
        if (!towerDef.parts[name]) continue;
        const arm = await partGroup({ parts: { [name]: towerDef.parts[name] } }, tmats);
        arm.position.set(u[0] * half + s[0] * k * (R + 1.2), u[1] * half + s[1] * k * (R + 1.2), cat.arm_height);
        arm.rotation.z = yaw;
        tw.add(arm);
      }
      if (towerDef.parts.carriage) {
        const car = await partGroup({ parts: { carriage: towerDef.parts.carriage } }, tmats);
        car.position.set(u[0] * half, u[1] * half, cat.arm_height);
        car.rotation.z = yaw;
        tw.add(car);
      }
      towerTris = towerParts.userData.tris;
    }

  }

  // ---- vehicle: one part list per attached stage (rocket.models: model, s0 = station of its aft end in the stack,
  // throttle of each of its mesh engines), or rocket.model alone with frames[0].throttle. A frame may carry its own
  // throttles (frames[i].throttles: one list per model), pose (pos, q, cm), arrows and camera (frames[i].shot: eye, look).
  const models = data.rocket.models || [{ model: data.rocket.model, s0: 0, throttle: fr.throttle || [] }];
  const defs = await Promise.all(models.map(async (m) => (await fetch(ASSETS + m.model)).json()));
  const veh = new THREE.Group();
  const body = new THREE.Group();
  veh.add(body);
  const tint = look.steel_tint ?? 1.0;
  const [hAlb, hRough, hMetal, hNrm] = await Promise.all([tex("tex/hull_albedo_t.png", true), tex("tex/hull_rough_t.png", false),
    tex("tex/hull_metal_t.png", false), tex("tex/hull_normal_t.png", false)]);
  const bellEmis = (k) => (look.bell_emis ?? 1.2) * Math.max(k - 0.04, 0);
  const vmats = {
    hull: new THREE.MeshStandardMaterial({ map: hAlb, roughnessMap: hRough, metalnessMap: hMetal, normalMap: hNrm,
      roughness: 1.0, metalness: 1.0, color: new THREE.Color(tint, tint, tint) }),
    steel: new THREE.MeshStandardMaterial({ color: new THREE.Color(0.62 * tint, 0.63 * tint, 0.65 * tint), roughness: 0.42, metalness: 0.8 }),
    tile: new THREE.MeshStandardMaterial({ color: new THREE.Color(0.04, 0.04, 0.045), roughness: 0.62, metalness: 0 }),
    dark: new THREE.MeshStandardMaterial({ color: new THREE.Color(0.07, 0.07, 0.075), roughness: 0.55, metalness: 0.3 }),
    gridfin: new THREE.MeshStandardMaterial({ color: new THREE.Color(0.18, 0.18, 0.19), roughness: 0.5, metalness: 0.6 }),
    engine: new THREE.MeshStandardMaterial({ color: new THREE.Color(0.17, 0.18, 0.15), roughness: 0.45, metalness: 0.6 }),
    nozzle_ext: new THREE.MeshStandardMaterial({ color: new THREE.Color(0.62, 0.62, 0.6), roughness: 0.35, metalness: 0.85 }),
    engine_in: new THREE.MeshStandardMaterial({ color: new THREE.Color(0.05, 0.045, 0.045), roughness: 0.5, metalness: 0.6,
      emissive: new THREE.Color(1.0, 0.82, 0.62), emissiveIntensity: 0 }),
    // the Falcon-9-class booster (booster9r): white paint, black composite, titanium grid fins, fabric engine boots
    paint: new THREE.MeshStandardMaterial({ color: new THREE.Color(0.72, 0.725, 0.73), roughness: 0.4, metalness: 0 }),
    carbon: new THREE.MeshStandardMaterial({ color: new THREE.Color(0.028, 0.028, 0.03), roughness: 0.42, metalness: 0 }),
    titanium: new THREE.MeshStandardMaterial({ color: new THREE.Color(0.36, 0.35, 0.34), roughness: 0.5, metalness: 0.85 }),
    boot: new THREE.MeshStandardMaterial({ color: new THREE.Color(0.1, 0.095, 0.09), roughness: 0.85, metalness: 0 }),
    merlin: new THREE.MeshStandardMaterial({ color: new THREE.Color(0.05, 0.045, 0.04), roughness: 0.45, metalness: 0.75 }),
  };
  // the painted hull's maps load only for a model that uses them (tex/paint9r_*.png)
  if (defs.some((d) => Object.values(d.parts).some((p) => p.material === "paint9r"))) {
    const [pA, pR, pN] = await Promise.all([tex("tex/paint9r_albedo.png", true), tex("tex/paint9r_rough.png", false),
      tex("tex/paint9r_normal.png", false)]);
    vmats.paint9r = new THREE.MeshStandardMaterial({ map: pA, roughnessMap: pR, normalMap: pN, roughness: 1.0, metalness: 0 });
  }
  // the interior of bell k glows with the throttle of mesh engine k (bell<k>_in), the others stay dark
  const bellMats = [];
  const bellIn = (k) => (name, key) => {
    const m = /^bell(\d+)_in$/.exec(name);
    if (!key.startsWith("engine_in") || !m) return vmats[key] || vmats.steel;
    const mat = vmats.engine_in.clone();
    bellMats.push({ model: k, engine: Number(m[1]), mat });
    return mat;
  };
  let vtris = 0;
  for (const [k] of models.entries()) {
    const g = await partGroup(defs[k], bellIn(k));
    g.position.x = models[k].s0 || 0;
    body.add(g);
    vtris += g.userData.tris;
  }
  scene.add(veh);

  // ---- exhaust sprites on the tone-mapped frame (belt.js masks), against the traced depth
  const post = new THREE.Scene();
  const sprMat = async (name, rgb, gain, max = false) => new THREE.MeshBasicMaterial({ map: await tex(`tex/spr_${name}.png`, false),
    color: new THREE.Color(...rgb).multiplyScalar(gain), transparent: true, depthWrite: false, side: THREE.DoubleSide, toneMapped: false,
    ...(max ? { blending: THREE.CustomBlending, blendEquation: THREE.MaxEquation }
      : { alphaMap: await tex(`tex/op_spr_${name}.png`, false), blending: THREE.CustomBlending, blendEquation: THREE.AddEquation,
          blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor }) });
  const spr = { core: await sprMat("core", [0.92, 0.85, 1.0], look.core ?? 1.0, true), plume: await sprMat("plume", [0.75, 0.62, 0.85], look.plume ?? 0.18) };
  const quadAlong = new THREE.BufferGeometry();
  quadAlong.setAttribute("position", new THREE.Float32BufferAttribute([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0], 3));
  quadAlong.setAttribute("uv", new THREE.Float32BufferAttribute([0, 0, 0, 1, 1, 1, 1, 0], 2));
  quadAlong.setIndex([0, 1, 2, 0, 2, 3]);
  const annotations = new THREE.Scene();
  const disposeAll = (sc) => { for (const o of [...sc.children]) { sc.remove(o); if (o.geometry && o.geometry !== quadAlong) o.geometry.dispose(); } };

  // pose, glow, plumes, arrows and camera of frame i
  function setFrame(i) {
    const f = data.frames[i];
    const thrs = models.map((m, k) => (f.throttles ? f.throttles[k] : m.throttle) || []);
    veh.position.copy(toThree(f.pos));
    veh.quaternion.copy(quatOf(f.q));
    body.position.set(-f.cm, 0, 0);
    veh.updateMatrixWorld(true);
    for (const b of bellMats) b.mat.emissiveIntensity = bellEmis(thrs[b.model][b.engine] || 0);
    const sh = f.shot || shot;
    camera.position.copy(toThree(sh.eye)); camera.up.set(0, 1, 0); camera.lookAt(toThree(sh.look)); camera.updateMatrixWorld();
    const eyeNow = camera.position.clone();
    disposeAll(post);
    const axW = new THREE.Vector3(-1, 0, 0).applyQuaternion(veh.quaternion);
    models.forEach((md, k) => (defs[k].params.engines || []).forEach((e, j) => {
      const th = thrs[k][j] || 0;
      if (th < 0.05) return;
      // exit radius and station: from the part list, else the ship's (vacuum bells exit 0.4 m behind the base)
      const r = e.exit_r ?? (e.vacuum ? 1.15 : 0.65), ex = (md.s0 || 0) + (e.station_exit ?? (e.vacuum ? -0.4 : 0.6));
      const base = veh.localToWorld(new THREE.Vector3(ex - f.cm, e.radial * Math.cos(e.azimuth), e.radial * Math.sin(e.azimuth)));
      const n = new THREE.Vector3().crossVectors(eyeNow.clone().sub(base), axW).normalize();
      const basis = new THREE.Matrix4().makeBasis(axW, n, new THREE.Vector3().crossVectors(axW, n));
      for (const kind of ["core", "plume"]) {
        const [len, hw] = kind === "core" ? [6.0 + 6.0 * th, r * 1.2] : [18.0 + 24.0 * th, r * 4.0];
        const m = new THREE.Mesh(quadAlong, spr[kind]);
        m.quaternion.setFromRotationMatrix(basis); m.position.copy(base); m.scale.set(len, hw, 1);
        m.renderOrder = kind === "core" ? 3 : 1;
        post.add(m);
      }
    }));
    // force arrows (annotations, display colours): shaft, cone and a thin leader to the point of application
    disposeAll(annotations);
    for (const a of (FORCES && f.arrows) || []) {
      const tail = toThree(a.tail), head = toThree(a.head);
      const d = head.clone().sub(tail), L = d.length();
      if (L < 1e-3) continue;
      d.normalize();
      const mat = new THREE.MeshBasicMaterial({ color: new THREE.Color(...(shot.arrow_colors[a.kind] || [1, 1, 1])), toneMapped: false });
      const hl = Math.min(a.head_length, 0.6 * L);
      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(a.shaft_radius, a.shaft_radius, L - hl, 20), mat);
      const cone = new THREE.Mesh(new THREE.ConeGeometry(a.head_radius, hl, 28), mat);
      const qd = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), d);
      shaft.quaternion.copy(qd); shaft.position.copy(tail).addScaledVector(d, (L - hl) / 2);
      cone.quaternion.copy(qd); cone.position.copy(head).addScaledVector(d, -hl / 2);
      annotations.add(shaft, cone);
      if (a.leader) {
        const p0 = toThree(a.leader[0]), p1 = toThree(a.leader[1]);
        const dl = p1.clone().sub(p0), ll = dl.length();
        if (ll > 1e-3) {
          const line = new THREE.Mesh(new THREE.CylinderGeometry(a.leader_radius, a.leader_radius, ll, 10),
            new THREE.MeshBasicMaterial({ color: new THREE.Color(0.15, 0.15, 0.15), toneMapped: false }));
          line.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dl.normalize());
          line.position.copy(p0).addScaledVector(dl, ll / 2);
          annotations.add(line);
          const dot = new THREE.Mesh(new THREE.SphereGeometry(a.leader_radius * 5, 16, 12), mat);
          dot.position.copy(p0);
          annotations.add(dot);
        }
      }
    }
  }
  setFrame(0);

  // ---- background for camera rays: the same sky
  // (the scene's own equirectangular background, linear into the HDR target; a sphere's UVs mirror the lookup)
  const bg = new THREE.Scene();
  bg.background = sky;
  const background = earth ? (r, cam, tgt) => earth.background(r, cam, tgt)
    : (r, cam, tgt) => { r.setRenderTarget(tgt); r.render(bg, cam); };

  const hq = new HQRenderer(renderer, { bounces: Number(qs.get("bounces") || 6), textureSize: TEXW, glare: look.glare ?? 0.12,
    exposure: EXPOSURE, contrast: 1.06, denoise: Number(qs.get("denoise") || 0), display: 1 });
  hq.pt.textureSize.set(TEXW, TEXH);
  return { renderer, scene, camera, post, annotations, background, hq, W, H, setFrame, nFrames: data.frames.length,
    stats: { vehicle_triangles: vtris, tower_triangles: towerTris } };
}

async function main() {
  try {
    const ep = qs.get("episode");
    if (!ep) { msg("OPEN /static/catch.html?episode=<catch scene>"); return; }
    msg("LOADING…");
    const data = await (await fetch(`/api/episode?path=${encodeURIComponent(ep)}`)).json();
    if (data.kind !== "catch") throw new Error("not a catch scene");
    const S = await build(data);
    window.__stats = S.stats;
    // one frame of a sequence: the page stays loaded, the vehicle moves and the path tracer's BVH is rebuilt
    window.__renderFrame = async (i, spp = SPP) => { S.setFrame(i); window.__cur = i; return window.__render(spp); };
    window.__frames = S.nFrames;
    window.__render = async (spp = SPP) => {
      const res = await S.hq.render({ scene: S.scene, camera: S.camera, samples: spp, background: S.background,
        onProgress: (s, n) => { window.__progress = [s, n]; } });
      if (GDN > 0) {
        // the guided denoise on the traced layer, then hq_render's own composite, glare and tone curve again
        const den = S.gdn || (S.gdn = guidedDenoiser(S.renderer, S.W, S.H));
        const filtered = den(S.scene, S.camera, S.hq.pt.target.texture, GDN, Number(qs.get("gsig") || 0.35),
          Number(qs.get("gz") || 0.001), Number(qs.get("ga") || 0.04), Number(qs.get("gsn") || 1));
        const keep = S.hq.denoise;
        S.hq.denoise = 0;
        S.hq._post(S.scene, S.camera, filtered, null, null);
        S.hq.denoise = keep;
      }
      const r = S.renderer, auto = r.autoClear, ov = S.scene.overrideMaterial, bgd = S.scene.background;
      r.autoClear = false;
      r.setRenderTarget(null);
      r.clearDepth();
      S.scene.overrideMaterial = new THREE.MeshBasicMaterial({ colorWrite: false });
      S.scene.background = null;
      r.render(S.scene, S.camera);
      S.scene.overrideMaterial = ov;
      S.scene.background = bgd;
      r.render(S.post, S.camera);
      r.clearDepth();
      r.render(S.annotations, S.camera);
      r.autoClear = auto;
      window.__rendered = true;
      return { ...res, ...S.stats };
    };
    window.__png = () => S.renderer.domElement.toDataURL("image/png");
    // where the arrows land in the picture (pixels from the top left), for labels set outside the render
    window.__arrows2d = () => (data.frames[window.__cur || 0].arrows || []).map((a) => {
      const px = (p) => { const v = toThree(p).project(S.camera); return [(v.x + 1) / 2 * S.W, (1 - v.y) / 2 * S.H]; };
      return { kind: a.kind, newtons: a.newtons, head: px(a.head), tail: px(a.tail), point: a.leader ? px(a.leader[0]) : null };
    });
    msg("");
    window.__ready = true;
    if (qs.get("auto")) await window.__render();
  } catch (e) {
    console.error(e);
    msg("ERROR " + e.message);
  }
}
main();
