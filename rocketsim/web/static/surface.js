// Planetary surfaces near a landing site, after what the landers photographed:
//   Moon  — Apollo 11 (AS11-40-5903) and 17 (AS17-146-22294): grey regolith under a
//           black sky, hard shadows, and the opposition surge that brightens the
//           ground around the antisolar point (around one's own shadow);
//   Mars  — Viking Lander 1 (12B069), Curiosity Mastcam raw colour (PIA16769,
//           PIA16919), Perseverance natural colour (PIA24745): ochre dust and sand,
//           darker rocks, a butterscotch sky that lights the shadows;
//   Venus — Venera 13 (VG00261/262) and 14: dark soil between pale slabs of
//           layered rock, under an overcast orange light that casts no hard shadow;
//   Titan — Huygens DISR (PIA07232): rounded ice cobbles on dark sand, all under
//           an orange haze.
// Rocks are drawn from the size-frequency distribution the physics uses
// (scene.rocks_sfd: cumulative fractional area F(D) = k exp(-q D)); the ground under
// the lander is the simulation's own full-resolution terrain (scene.terrain_local).
import * as THREE from "three";

// Linear albedos (lit by a white sun of unit irradiance the camera exposes for).
export const SURFACE = {
  moon: {
    // Lunar soils: normal albedo ~0.1 (mare) to ~0.15 (highland), reddening toward
    // the red (reflectance rises ~40 % from 450 to 650 nm).
    soil: [0.112, 0.110, 0.104], soilVar: 0.22, rock: [0.102, 0.101, 0.098], rockVar: 0.25,
    craters: 1.0, pebbles: 0.6, slabs: 0.0, lunar: 1.0,
    sun: [1.0, 1.0, 1.0], sunI: 3.2, sky: [0, 0, 0], skyI: 0.0, bounce: [0.12, 0.11, 0.10], bounceI: 0.15, envK: 0.06,
  },
  mars: {
    // Bright dust ~0.25 in the red, ~0.06 in the blue; basaltic rocks darker and greyer
    // under a dust coat. Sunlight through a dust optical depth ~0.5 comes ~half
    // direct and ~half scattered from the sky (the shadows are lit and reddish).
    // (Albedo under a reddened sun and sky: natural-colour images, r/g ~1.75 and b/g
    // ~0.42, are the product of the two.)
    soil: [0.205, 0.180, 0.165], soilVar: 0.25, rock: [0.085, 0.078, 0.072], rockVar: 0.35,
    craters: 0.15, pebbles: 1.0, slabs: 0.0, lunar: 0.25,
    sun: [1.0, 0.86, 0.70], sunI: 2.2, sky: [0.95, 0.66, 0.43], skyI: 1.1, bounce: [0.5, 0.28, 0.15], bounceI: 0.25, envK: 0.45,
  },
  venus: {
    // Basaltic soil, dark (Venera 13: like volcanic tuff or weathered basalt), and
    // lighter slabs. The light: sunlight diffused by ~20 km of cloud and filtered by
    // the thick CO2 air, blue all but gone; ~no direct beam.
    soil: [0.075, 0.068, 0.060], soilVar: 0.30, rock: [0.17, 0.16, 0.145], rockVar: 0.25,
    craters: 0.0, pebbles: 0.8, slabs: 0.75, lunar: 0.0,
    // Slabs and stones over roughly a quarter of the near field (an estimate from the
    // Venera 13 panorama; no rock count was published).
    sfd: { k: 0.25, q: 3.0, d_min: 0.04 },
    sun: [1.0, 0.72, 0.36], sunI: 0.25, sky: [1.0, 0.70, 0.33], skyI: 2.6, bounce: [0.4, 0.3, 0.2], bounceI: 0.3, envK: 0.9,
  },
  titan: {
    // Huygens' DISR surface image (PIA07232, colour from its reflection spectra): one
    // orange cast over all, r/g ~1.9 and b/g ~0.33, low contrast (~0.2), rounded
    // cobbles of ice a little brighter than the dark sand, the hazy sky ~1.3x the
    // ground (cobbles 1.4-1.6x the sand in linear brightness). Cobbles: smooth,
    // flattened, resting on the sand (smooth).
    soil: [0.10, 0.078, 0.062], soilVar: 0.2, rock: [0.15, 0.117, 0.093], rockVar: 0.2, smooth: 1.0,
    craters: 0.0, pebbles: 1.0, slabs: 0.0, lunar: 0.0,
    sun: [1.0, 0.78, 0.55], sunI: 0.3, sky: [0.9, 0.68, 0.45], skyI: 2.0, bounce: [0.3, 0.22, 0.14], bounceI: 0.2, envK: 0.7,
  },
  ceres: {
    soil: [0.090, 0.088, 0.086], soilVar: 0.2, rock: [0.085, 0.084, 0.083], rockVar: 0.2,
    craters: 1.0, pebbles: 0.8, slabs: 0.0, lunar: 1.0,
    sun: [1.0, 1.0, 1.0], sunI: 3.2, sky: [0, 0, 0], skyI: 0.0, bounce: [0.1, 0.1, 0.1], bounceI: 0.12, envK: 0.06,
  },
};

// Deterministic random numbers (a site always looks the same).
function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// Tileable value noise on a P-periodic lattice.
function tileNoise(P, rand) {
  const v = new Float32Array(P * P).map(() => rand());
  return (x, y) => {
    const xi = Math.floor(x), yi = Math.floor(y), fx = x - xi, fy = y - yi;
    const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
    const a = (i, j) => v[((j % P + P) % P) * P + ((i % P + P) % P)];
    const l0 = a(xi, yi) + (a(xi + 1, yi) - a(xi, yi)) * sx;
    const l1 = a(xi, yi + 1) + (a(xi + 1, yi + 1) - a(xi, yi + 1)) * sx;
    return l0 + (l1 - l0) * sy;
  };
}

// Detail textures of one tile (TILE metres): albedo and normal map. Height: fractal
// relief, small craters with raised rims (N(>D) ~ D^-2), pebbles; albedo: fractal
// variation, darker in the hollows, specks of brighter and darker grains.
const TILE = 4.0, TEXN = 512;
function detailTextures(p, seed) {
  const rand = rng(seed), n = TEXN;
  const H = new Float32Array(n * n), A = new Float32Array(n * n);
  const oct = [8, 16, 32, 64, 128].map((P) => [P, tileNoise(P, rand)]);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    let h = 0, a = 0, amp = 1;
    for (const [P, f] of oct) { const v = f(x * P / n, y * P / n) - 0.5; h += amp * v; a += amp * v; amp *= 0.55; }
    H[y * n + x] = 0.004 * h;                           // [m]: millimetre-scale texture
    A[y * n + x] = a;
  }
  const px = TILE / n;
  const add = (cx, cy, r, f) => {                       // wrap-around stamp
    const R = Math.ceil(r * 2.2);
    for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
      const d = Math.hypot(dx, dy) / r;
      if (d > 2.2) continue;
      const k = ((cy + dy + n) % n) * n + ((cx + dx + n) % n);
      f(k, d);
    }
  };
  // Small craters (Moon, Ceres): a tile of 4 m holds ~40 craters of 2-40 cm.
  const nc = Math.round(40 * p.craters);
  for (let c = 0; c < nc; c++) {
    const D = 0.02 / Math.sqrt(1 - rand() * 0.9975), r = Math.min(D / 2, 0.25) / px;
    const depth = 0.18 * Math.min(D, 0.5);
    add(Math.floor(rand() * n), Math.floor(rand() * n), r, (k, d) => {
      H[k] += d < 1 ? -depth * (1 - d * d) : depth * 0.25 * Math.exp(-(((d - 1) * 4) ** 2));
      if (d < 1) A[k] -= 0.15 * (1 - d);
    });
  }
  // Pebbles: a few hundred grains of 0.5-3 cm.
  const np = Math.round(600 * p.pebbles);
  for (let c = 0; c < np; c++) {
    const r = (0.0025 + 0.012 * rand() ** 3) / px, hgt = 0.6 * r * px, br = rand() < 0.5 ? 0.35 : -0.25;
    add(Math.floor(rand() * n), Math.floor(rand() * n), r, (k, d) => {
      if (d < 1) { H[k] += hgt * Math.sqrt(1 - d * d); A[k] += br * (1 - d); }
    });
  }
  // To canvas: albedo (mean 1, the colour comes from the material) and normals.
  const ca = document.createElement("canvas"), cn = document.createElement("canvas");
  ca.width = ca.height = cn.width = cn.height = n;
  const ia = ca.getContext("2d").createImageData(n, n), inn = cn.getContext("2d").createImageData(n, n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const k = y * n + x;
    const v = Math.min(Math.max(1 + p.soilVar * 1.6 * A[k], 0.2), 1.9) / 2;
    const c8 = Math.round(255 * Math.pow(v, 1 / 2.2));
    ia.data.set([c8, c8, c8, 255], 4 * k);
    const hx = (H[y * n + (x + 1) % n] - H[y * n + (x - 1 + n) % n]) / (2 * px);
    const hy = (H[((y + 1) % n) * n + x] - H[((y - 1 + n) % n) * n + x]) / (2 * px);
    const l = Math.hypot(hx, hy, 1);
    inn.data.set([Math.round(127.5 * (1 - hx / l)), Math.round(127.5 * (1 + hy / l)), Math.round(127.5 * (1 + 1 / l)), 255], 4 * k);
  }
  ca.getContext("2d").putImageData(ia, 0, 0);
  cn.getContext("2d").putImageData(inn, 0, 0);
  const map = new THREE.CanvasTexture(ca), nrm = new THREE.CanvasTexture(cn);
  map.colorSpace = THREE.SRGBColorSpace;
  for (const t of [map, nrm]) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8; }
  return { map, nrm };
}

// Ground material: lit by three's lights (with shadows), its albedo varied at two
// scales, and for regolith the lunar photometric function: Lommel-Seeliger
// (2 mu0 / (mu0 + mu)) blended with Lambert, times the opposition surge
// 1 + B0 / (1 + tan(g/2) / h) (Hapke: B0 ~ 1, h ~ 0.06 for the Moon), normalised
// to 1 at a phase of 45 degrees (about twice as bright toward opposition).
function groundMaterial(p, tex, uniforms) {
  const m = new THREE.MeshStandardMaterial({ color: new THREE.Color(...p.soil), map: tex.map, normalMap: tex.nrm,
    normalScale: new THREE.Vector2(1.0, 1.0), roughness: 1.0, metalness: 0.0, vertexColors: true, envMapIntensity: 0 });
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, uniforms);
    sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vWP; varying vec3 vWN;")
      .replace("#include <worldpos_vertex>", "#include <worldpos_vertex>\nvWP = (modelMatrix * vec4(transformed, 1.0)).xyz; vWN = normalize(mat3(modelMatrix) * objectNormal);");
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", `#include <common>
      varying vec3 vWP; varying vec3 vWN; uniform vec3 uSunW, uOrg; uniform float uLunar, uVar;
      float h2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      float vn2(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
        return mix(mix(h2(i), h2(i + vec2(1, 0)), f.x), mix(h2(i + vec2(0, 1)), h2(i + vec2(1, 1)), f.x), f.y); }`)
      .replace("#include <map_fragment>", `
      vec4 t1 = texture2D(map, vMapUv);
      // Albedo patches of tens of metres, from the world position (a stretched texture
      // drew streaks radiating from the camera).
      vec2 xz = vWP.xz - uOrg.xz;                              // (scene to ground coordinates)
      float mac = 0.55 * vn2(xz / 23.0) + 0.3 * vn2(xz / 9.0 + 3.7) + 0.15 * vn2(xz / 61.0 + 8.1);
      diffuseColor.rgb *= 2.0 * t1.rgb * (1.0 + uVar * 2.0 * (mac - 0.5));
      {
        vec3 L = normalize(uSunW), V = normalize(cameraPosition - vWP), Nn = normalize(vWN);
        float mu0 = max(dot(Nn, L), 0.0), mu = max(dot(Nn, V), 1e-3);
        float g = acos(clamp(dot(L, V), -1.0, 1.0));
        float ls = 2.0 / (mu0 + mu + 1e-3);                     // x mu0 (in the lighting) = Lommel-Seeliger
        float Lw = clamp(1.0 - g / 2.6, 0.0, 1.0);             // share of Lommel-Seeliger, falling with phase
        float opp = 1.0 + 1.0 / (1.0 + tan(0.5 * g) / 0.06);
        float f = mix(1.0, (Lw * ls + (1.0 - Lw)) * opp / 1.92, uLunar);   // 1 at mu0 = mu = 0.5, g = 45 deg
        diffuseColor.rgb *= f;
      }`);
  };
  return m;
}

// Rock shapes: lumpy rounded blocks (an icosphere pushed in and out by noise), or
// thin slabs with ragged outlines (Venera's layered rock); smooth (0-1) wears the
// lumps down toward river cobbles (Titan's).
function rockGeometry(rand, slab, smooth = 0) {
  const g = slab ? new THREE.CylinderGeometry(0.5, 0.5, 1, 9, 1) : new THREE.IcosahedronGeometry(0.5, 1);
  const lump = 1 - 0.75 * smooth;
  const pos = g.attributes.position, seeds = [rand() * 10, rand() * 10, rand() * 10];
  for (let i = 0; i < pos.count; i++) {
    const v = new THREE.Vector3().fromBufferAttribute(pos, i);
    if (slab) {
      const a = Math.atan2(v.z, v.x), rr = Math.hypot(v.x, v.z);
      const k = 1 + 0.35 * Math.sin(3 * a + seeds[0]) * Math.sin(5 * a + seeds[1]) + 0.15 * Math.sin(11 * a + seeds[2]);
      v.x *= k; v.z *= k; if (rr < 1e-3) { v.x = v.z = 0; }
    } else {
      const k = 1 + lump * (0.22 * Math.sin(3 * v.x + seeds[0]) * Math.sin(3 * v.y + seeds[1]) * Math.sin(3 * v.z + seeds[2])
              + 0.12 * Math.sin(7 * v.x + seeds[1]) * Math.sin(6 * v.z + seeds[2]));
      v.multiplyScalar(k);
      v.y *= 0.75;                                      // rocks are wider than tall
    }
    pos.setXYZ(i, v.x, v.y, v.z);
  }
  g.computeVertexNormals();
  return g;
}

// Rock diameters from F(D) = k exp(-q D): number density per m^2 of rocks of at least
// D, N(>D) = int_D^inf k q e^{-q x} / (pi x^2 / 4) dx, tabulated on a log grid.
function rockTable(k, q, dLo = 0.02, dHi = 4.0, nb = 240) {
  const D = [], N = [];
  for (let i = 0; i <= nb; i++) D.push(dLo * Math.pow(dHi / dLo, i / nb));
  N[nb] = 0;
  for (let i = nb - 1; i >= 0; i--) {
    const x = Math.sqrt(D[i] * D[i + 1]);
    N[i] = N[i + 1] + k * q * Math.exp(-q * x) / (Math.PI * x * x / 4) * (D[i + 1] - D[i]);
  }
  const Nof = (d) => { if (d <= D[0]) return N[0]; if (d >= dHi) return 0;
    const i = Math.min(Math.floor(Math.log(d / dLo) / Math.log(dHi / dLo) * nb), nb - 1);
    const f = (d - D[i]) / (D[i + 1] - D[i]); return N[i] + (N[i + 1] - N[i]) * f; };
  const sample = (dmin, u) => {                         // inverse CDF above dmin
    const target = Nof(dmin) * (1 - u);
    let lo = dmin, hi = dHi;
    for (let it = 0; it < 30; it++) { const mid = Math.sqrt(lo * hi); if (Nof(mid) > target) lo = mid; else hi = mid; }
    return lo;
  };
  return { Nof, sample };
}

export function buildSurface(sc, frames, ctx) {
  const body = sc.body || "moon", p = SURFACE[body] || SURFACE.moon;
  const group = new THREE.Group();
  const seed = Math.round(1000 * ((sc.site && sc.site.lat_deg) || 0) + 7 * ((sc.site && sc.site.lon_deg) || 0)) + 17;
  const rand = rng(seed);
  const last = frames[frames.length - 1].enu, e0 = last[0], n0 = last[1];
  // Heights: the full-resolution window under the lander, else the coarse tile.
  const tl = sc.terrain_local, tc = sc.terrain;
  // Catmull-Rom (C1) between grid points: bilinear heights crease the shading along
  // every cell edge, lines that converge on the horizon as streaks. (The physics uses
  // bilinear heights; the two differ by centimetres.)
  const cr = (p0, p1, p2, p3, t) => p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)));
  const bil = (H, x, y) => {
    const ny = H.length, nx = H[0].length;
    x = Math.min(Math.max(x, 0), nx - 1.000001); y = Math.min(Math.max(y, 0), ny - 1.000001);
    const j = Math.floor(x), i = Math.floor(y), fx = x - j, fy = y - i;
    const g = (ii, jj) => H[Math.min(Math.max(ii, 0), ny - 1)][Math.min(Math.max(jj, 0), nx - 1)];
    const row = (ii) => cr(g(ii, j - 1), g(ii, j), g(ii, j + 1), g(ii, j + 2), fx);
    return cr(row(i - 1), row(i), row(i + 1), row(i + 2), fy);
  };
  // The ground falls away with the body's curvature: the frames are in the site's
  // tangent plane and the physics' ground is the sphere plus the terrain (clamped
  // beyond its tile), so a lander 387 km from the Venera site stands 12 km below
  // the plane. (On Ceres the horizon from 2 m up is only 1.4 km away.)
  const Rb = ctx.R || sc.body_radius || 1e12;
  const drop = (e, n) => Rb - Math.sqrt(Math.max(Rb * Rb - e * e - n * n, 0));
  const coarse0 = (e, n) => (tc ? bil(tc.heights, (e + tc.half) / (2 * tc.half / (tc.n - 1)), (n + tc.half) / (2 * tc.half / (tc.n - 1))) : 0);
  const coarse = (e, n) => coarse0(e, n) - drop(e, n);
  const heightAt = (e, n) => {
    if (tl) {
      const x = (e - tl.e0) / tl.res, y = (n - tl.n0) / tl.res, m = tl.heights.length - 1;
      if (x >= 0 && y >= 0 && x <= m && y <= m) {
        // Blend into the coarse grid over the window's last 20 m.
        const edge = Math.min(x, y, m - x, m - y) * tl.res, w = Math.min(edge / 20, 1);
        return w * (bil(tl.heights, x, y) - drop(e, n)) + (1 - w) * coarse(e, n);
      }
    }
    return coarse(e, n);
  };
  // The local ground: 240 m square at 0.6 m spacing, centred where the vehicle ended.
  const S = 240, NS = 400;
  const geo = new THREE.PlaneGeometry(S, S, NS, NS);
  const pos = geo.attributes.position, uv = geo.attributes.uv, col = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const e = e0 + pos.getX(i), n = n0 + pos.getY(i);
    pos.setZ(i, heightAt(e, n));
    uv.setXY(i, e / TILE, n / TILE);
    col.set([1, 1, 1], 3 * i);
  }
  geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
  geo.computeVertexNormals();
  const tex = detailTextures(p, seed);
  const uniforms = { uSunW: { value: ctx.sunDir.clone() }, uOrg: { value: new THREE.Vector3() }, uLunar: { value: p.lunar },
    uVar: { value: 0.2 } };
  const ground = new THREE.Mesh(geo, groundMaterial(p, tex, uniforms));
  ground.rotation.x = -Math.PI / 2;
  ground.position.set(e0, 0.03, -n0);
  ground.receiveShadow = true;
  group.add(ground);
  // Beyond it, the coarse tile (4 km) and an 80 km disc, in the same material so the
  // ground runs on without a seam (the texture's mipmaps average it out far away).
  const mat = ground.material;
  if (tc) {
    const size = 2 * tc.half, nn = tc.n, cg = new THREE.PlaneGeometry(size, size, nn - 1, nn - 1);
    const cp = cg.attributes.position, cu = cg.attributes.uv, cc = new Float32Array(cp.count * 3).fill(1);
    for (let i = 0; i < cp.count; i++) {
      const e = cp.getX(i), n = cp.getY(i);
      cp.setZ(i, coarse(e, n) - 0.05);
      cu.setXY(i, e / TILE, n / TILE);
    }
    cg.setAttribute("color", new THREE.BufferAttribute(cc, 3));
    cg.computeVertexNormals();
    const cm = new THREE.Mesh(cg, mat);
    cm.rotation.x = -Math.PI / 2;
    cm.receiveShadow = true;
    group.add(cm);
  }
  // (Rings spaced geometrically from 100 m out, so that it can follow the curvature;
  // outside the tile at the tile's edge heights, which the physics' ground keeps
  // beyond it, so that the two meet; under the tile well below it. At one level the
  // ground beyond a rise of Ceres' tile fell out of sight, with sky in the gap.)
  const NR = 48, NA = 96, dv = [], di = [];
  const inTile = (e, n) => tc && Math.abs(e) < tc.half && Math.abs(n) < tc.half;
  for (let j = 0; j <= NR; j++) {
    const r = 100 * Math.pow(800, j / NR);
    for (let k = 0; k < NA; k++) {
      const a = 2 * Math.PI * k / NA, e = e0 + r * Math.cos(a), n = n0 + r * Math.sin(a);
      dv.push(e, n, coarse0(e, n) - (inTile(e, n) ? 30 : 0.3) - drop(e, n));
      if (j < NR) { const v0 = j * NA + k, v1 = j * NA + (k + 1) % NA; di.push(v0, v0 + NA, v1, v1, v0 + NA, v1 + NA); }
    }
  }
  const dg = new THREE.BufferGeometry();
  dg.setAttribute("position", new THREE.Float32BufferAttribute(dv, 3));
  dg.setAttribute("uv", new THREE.Float32BufferAttribute(dv.filter((_, i) => i % 3 < 2).map((x) => x / TILE), 2));
  dg.setAttribute("color", new THREE.BufferAttribute(new Float32Array(dv.length).fill(1), 3));
  dg.setIndex(di);
  dg.computeVertexNormals();
  const disc = new THREE.Mesh(dg, mat);
  disc.rotation.x = -Math.PI / 2;
  group.add(disc);
  // Rocks within 110 m: everything a camera could resolve, D > max(3 cm, s r), s from
  // 0.002 up as far as the budget of 15000 rocks needs (Titan's ~40 cobbles a square
  // metre used it up 10 m out, and left the distance bare).
  const rocks = [];
  if (sc.rocks_sfd || p.sfd) {
    const sfd = sc.rocks_sfd || p.sfd || { k: 0.08, q: 4.0, d_min: 0.05 };
    const tab = rockTable(sfd.k, sfd.q), clear = ctx.clear || 3.0;
    const total = (s) => { let c = 0; for (let r0 = 0; r0 < 110; r0 += 2) { const r1 = r0 + 2, ra = Math.max(r0, Math.min(clear, r1));
      c += Math.PI * (r1 * r1 - ra * ra) * tab.Nof(Math.max(0.03, sfd.d_min, s * r1)); } return c; };
    let slope = 0.002;
    while (total(slope) > 14000 && slope < 0.05) slope *= 1.25;
    for (let r0 = 0; r0 < 110; r0 += 2) {
      const r1 = r0 + 2, A = Math.PI * (r1 * r1 - r0 * r0), dmin = Math.max(0.03, sfd.d_min, slope * r1);
      let cnt = A * tab.Nof(dmin);
      cnt = Math.floor(cnt) + (rand() < cnt % 1 ? 1 : 0);
      for (let c = 0; c < cnt && rocks.length < 15000; c++) {
        const rr = Math.sqrt(r0 * r0 + rand() * (r1 * r1 - r0 * r0)), a = rand() * 2 * Math.PI;
        const e = e0 + rr * Math.cos(a), n = n0 + rr * Math.sin(a);
        if (rr < (ctx.clear || 3.0)) continue;          // the lander's own footprint
        rocks.push([e, n, tab.sample(dmin, rand()), rand()]);
      }
    }
  }
  // (No studio environment light on the ground: the sky and the ground's bounce come
  // from the hemisphere light, and an airless sky gives none.)
  const nShapes = 4, rockMat = new THREE.MeshStandardMaterial({ color: new THREE.Color(...p.rock), roughness: 0.95, metalness: 0, envMapIntensity: 0 });
  const slabFrac = p.slabs;
  // Shadow casters: the rocks within the sun's shadow box (30 m) merged into one plain
  // mesh that draws nothing but its shadow (instanced, they cast none in this viewer).
  const caster = [], tmpV = new THREE.Vector3();
  for (let s = 0; s < nShapes; s++) {
    const slab = s < Math.round(nShapes * slabFrac);
    const mine = rocks.filter((r) => Math.floor(r[3] * nShapes) === s);
    if (!mine.length) continue;
    const geom = rockGeometry(rand, slab, p.smooth || 0), gpos = geom.index ? geom.toNonIndexed().attributes.position : geom.attributes.position;
    const im = new THREE.InstancedMesh(geom, rockMat, mine.length);
    const M = new THREE.Matrix4(), q = new THREE.Quaternion(), sc3 = new THREE.Vector3(), ps = new THREE.Vector3();
    const c = new THREE.Color();
    mine.forEach(([e, n, D, u], i) => {
      const h = slab ? D * (0.06 + 0.06 * u) : D * (0.45 + 0.25 * u);       // height/diameter ~0.5 (Viking)
      const burial = slab ? 0.4 : 0.3 - 0.15 * (p.smooth || 0);
      ps.set(e, heightAt(e, n) + h * (0.5 - burial), -n);
      // (Worn cobbles lie flat on the sand; blocks sit at any tilt.)
      const tilt = slab ? 0.15 : 0.6 * (1 - 0.75 * (p.smooth || 0));
      q.setFromEuler(new THREE.Euler(slab ? tilt * (u - 0.5) : rand() * tilt, rand() * 6.283, slab ? tilt * (rand() - 0.5) : rand() * tilt));
      sc3.set(D * (0.8 + 0.4 * rand()), h, D * (0.8 + 0.4 * rand()));
      M.compose(ps, q, sc3);
      im.setMatrixAt(i, M);
      c.setScalar(1 + p.rockVar * (rand() - 0.5) * 2);
      im.setColorAt(i, c);
      if (Math.hypot(e - e0, n - n0) < 42 && D > 0.04)
        for (let k = 0; k < gpos.count; k++) { tmpV.fromBufferAttribute(gpos, k).applyMatrix4(M); caster.push(tmpV.x, tmpV.y, tmpV.z); }
    });
    im.computeBoundingSphere();
    im.receiveShadow = true;
    group.add(im);
  }
  if (caster.length) {
    const cg = new THREE.BufferGeometry();
    cg.setAttribute("position", new THREE.Float32BufferAttribute(caster, 3));
    cg.computeVertexNormals();
    const cm = new THREE.Mesh(cg, new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: false }));
    cm.castShadow = true;
    group.add(cm);
  }
  return {
    group, params: p, nRocks: rocks.length, heightAt,
    update(sunDir, origin) { uniforms.uSunW.value.copy(sunDir); if (origin) uniforms.uOrg.value.copy(origin); },
  };
}
