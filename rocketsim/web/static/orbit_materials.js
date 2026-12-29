// Materials of the orbit viewer (orbit.js): the station's panels, blankets, foils, solar cells and radiators,
// and the ship's stainless steel and heat tiles, as physically based materials with textures generated on the
// GPU (no image files). Each texture covers one period of its pattern in metres and repeats; the models carry
// UVs in metres (boxUV gives them to meshes without). A generator writes three maps from one GLSL function:
// colour (sRGB), roughness and metalness (G, B, as three reads them), and a normal map from the height field.
import * as THREE from "three";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";

const srgb = (h) => new THREE.Color(h);   // three converts hex colours from sRGB to linear
const fl = (x) => (Number.isInteger(x) ? x.toFixed(1) : String(+x.toFixed(6)));   // a GLSL float literal

const NOISE = /* glsl */ `
float hash12(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
// Value noise, periodic with integer period per (in lattice cells).
float pnoise(vec2 x, vec2 per) {
  vec2 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  vec2 i0 = mod(i, per), i1 = mod(i + 1.0, per);
  return mix(mix(hash12(i0), hash12(vec2(i1.x, i0.y)), f.x), mix(hash12(vec2(i0.x, i1.y)), hash12(i1), f.x), f.y);
}
// Fractal noise over one texture period: base cells per period n, octaves k, gain g.
float pfbm(vec2 uv, vec2 n, int k, float g) {
  float s = 0.0, a = 0.5, w = 0.0;
  for (int o = 0; o < 8; o++) { if (o >= k) break; s += a * pnoise(uv * n, n); w += a; n *= 2.0; a *= g; }
  return s / w;
}
// Rectangular panels of size sz (metres) at p: returns (distance to the nearest seam, panel id hash).
vec2 panel(vec2 p, vec2 sz) { vec2 c = floor(p / sz), f = fract(p / sz) * sz; vec2 d = min(f, sz - f);
  return vec2(min(d.x, d.y), hash12(c + 17.0)); }
// Pointy-top hexagons fw across the flats: (distance to the nearest edge, tile id hash), periodic in id.
vec2 hexTile(vec2 p, float fw, vec2 per) {
  float R = fw / sqrt(3.0);
  float q = (sqrt(3.0) / 3.0 * p.x - p.y / 3.0) / R, r = (2.0 / 3.0 * p.y) / R;
  vec3 c = vec3(q, -q - r, r), rc = floor(c + 0.5), d = abs(rc - c);
  if (d.x > d.y && d.x > d.z) rc.x = -rc.y - rc.z; else if (d.y > d.z) rc.y = -rc.x - rc.z; else rc.z = -rc.x - rc.y;
  vec2 ctr = vec2(R * sqrt(3.0) * (rc.x + rc.z / 2.0), R * 1.5 * rc.z);
  vec2 o = p - ctr;
  float proj = max(abs(o.x), max(abs(0.5 * o.x + 0.8660254 * o.y), abs(-0.5 * o.x + 0.8660254 * o.y)));
  float col = rc.x + (rc.z - mod(rc.z, 2.0)) / 2.0;
  return vec2(0.8660254 * R - proj, hash12(mod(vec2(col, rc.z), per) + 3.0));
}
`;

const GEN_VERT = "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }";
// mode 0: colour (linear out; its sRGB target encodes on write and decodes on read), 1: (clear-coat mask = metalness,
// roughness, metalness), 2: normal from the height field
const genFrag = (body) => /* glsl */ `
precision highp float;
uniform vec2 P, Pm; uniform float bump; uniform int mode; uniform vec2 texel; varying vec2 vUv;
${NOISE}
void surf(vec2 p, vec2 uv, out vec3 col, out float rough, out float metal, out float h) { ${body} }
void main() {
  vec3 col; float rough, metal, h;
  if (mode == 2) {
    vec2 e = texel; float hx0, hx1, hy0, hy1; vec3 c0; float r0, m0;
    surf((vUv - vec2(e.x, 0.0)) * P, vUv - vec2(e.x, 0.0), c0, r0, m0, hx0);
    surf((vUv + vec2(e.x, 0.0)) * P, vUv + vec2(e.x, 0.0), c0, r0, m0, hx1);
    surf((vUv - vec2(0.0, e.y)) * P, vUv - vec2(0.0, e.y), c0, r0, m0, hy0);
    surf((vUv + vec2(0.0, e.y)) * P, vUv + vec2(0.0, e.y), c0, r0, m0, hy1);
    vec2 g = vec2((hx1 - hx0) / (2.0 * e.x * Pm.x), (hy1 - hy0) / (2.0 * e.y * Pm.y)) * bump;   // slope per metre
    gl_FragColor = vec4(normalize(vec3(-g, 1.0)) * 0.5 + 0.5, 1.0);
    return;
  }
  surf(vUv * P, vUv, col, rough, metal, h);
  gl_FragColor = mode == 0 ? vec4(clamp(col, 0.0, 1.0), 1.0) : vec4(clamp(metal, 0.0, 1.0), clamp(rough, 0.02, 1.0), clamp(metal, 0.0, 1.0), 1.0);
}`;

// Pattern bodies. p: position in metres within the period, uv: the same in [0,1).
const PANELS = (P, c1, c2, seam, sz, gap, rough, metal, vary = 0.5) => `
  vec2 pa = panel(p, vec2(${fl(sz[0])}, ${fl(sz[1])}));
  float s = smoothstep(${fl(gap * 0.5)}, ${fl(gap * 0.5 + 0.004)}, pa.x);
  float n = pfbm(uv, vec2(${fl(Math.round(P[0] * 2))}, ${fl(Math.round(P[1] * 2))}), 5, 0.55);
  vec3 base = mix(vec3(${c1}), vec3(${c2}), clamp(pa.y * ${fl(vary)} + 0.25 * n, 0.0, 1.0));
  // rivet rows 3 cm inside the seams, 12 cm apart
  vec2 sz = vec2(${fl(sz[0])}, ${fl(sz[1])});
  vec2 f = fract(p / sz) * sz, e = min(f, sz - f);
  float rv = min(length(vec2(e.x - 0.03, mod(f.y, 0.12) - 0.06)), length(vec2(e.y - 0.03, mod(f.x, 0.12) - 0.06)));
  float rivet = 1.0 - smoothstep(0.004, 0.007, rv);
  col = mix(vec3(${seam}), base, s) * (1.0 - 0.15 * rivet);
  rough = ${fl(rough)} * (0.75 + 0.55 * n) + 0.2 * (1.0 - s);
  metal = ${fl(metal)} * s;
  h = s * 0.6 + 0.08 * n + 0.15 * rivet;`;
const BLANKET = (quilt) => `
  // quilting: diagonal stitch lines every ${quilt} m both ways, puffed between them, plus soft wrinkles
  vec2 d = vec2(p.x + p.y, p.x - p.y) / ${fl(quilt * Math.SQRT2)};
  vec2 fq = abs(fract(d) - 0.5) * 2.0;
  float stitch = smoothstep(0.92, 1.0, max(fq.x, fq.y));
  float puff = (1.0 - fq.x * fq.x) * (1.0 - fq.y * fq.y);
  float wr = pfbm(uv, vec2(5.0), 7, 0.6);
  float crease = 1.0 - abs(2.0 * pfbm(uv + 0.37, vec2(9.0), 5, 0.55) - 1.0);
  float lum = 0.95 + 0.07 * wr - 0.035 * stitch - 0.04 * pow(crease, 6.0);
  col = vec3(lum);
  rough = 0.72 + 0.1 * wr;
  metal = 0.0;
  h = 0.25 * puff - 0.25 * stitch + 0.6 * wr + 0.3 * pow(crease, 4.0);`;
const FOIL = `
  float a = pfbm(uv, vec2(7.0), 8, 0.62), b = pfbm(uv + 0.5, vec2(13.0), 6, 0.6);
  float facets = abs(2.0 * a - 1.0);
  col = vec3(0.92 + 0.08 * b);
  rough = 0.16 + 0.12 * b;
  metal = 1.0;
  h = 1.0 - facets + 0.35 * b;`;
const CELLS = (cell, line, sz, gap, busbars) => `
  vec2 sz = vec2(${fl(sz[0])}, ${fl(sz[1])});
  vec2 pa = panel(p, sz);
  float s = smoothstep(${fl(gap * 0.5)}, ${fl(gap * 0.5 + 0.002)}, pa.x);
  vec2 f = fract(p / sz) * sz;
  float bus = 0.0;
  for (int k = 1; k <= ${busbars}; k++) bus = max(bus, 1.0 - smoothstep(0.0012, 0.0024, abs(f.x - sz.x * float(k) / ${fl(busbars + 1)})));
  float n = pfbm(uv, vec2(6.0), 4, 0.5);
  vec3 c = vec3(${cell}) * (0.92 + 0.16 * pa.y + 0.08 * n);
  col = mix(vec3(${line}), mix(c, vec3(0.62, 0.62, 0.64), bus * 0.55), s);
  rough = mix(0.5, 0.18, s);
  metal = mix(0.2, 0.35, s) + 0.4 * bus;
  h = s * 0.5 + 0.2 * bus;`;
const PAINT = `
  float n = pfbm(uv, vec2(4.0), 5, 0.55);
  col = vec3(0.97 + 0.03 * n); rough = 0.32 + 0.22 * n; metal = 0.0; h = 0.2 * n;`;
// Bare 304L steel, brushed around the hoops: weld seams every 1.83 m along the ship, three staggered vertical
// seams per ring, a little shade per panel, the waviness of the thin skin. tiled: the hull's angular map
// (u = 0..1 around, belly at 0.5; v in metres, period 36.6 m = 20 rings ~ 11 tile patches) with the black
// hexagonal tiles over the windward 190 degrees, by whole tiles.
const STEEL = (tiled) => `
  float circ = 28.274;                                         // hull circumference at r = 4.5 m
  vec2 m = ${tiled ? "vec2(uv.x * circ, p.y)" : "p"};        // metres along the skin
  float ring = floor(m.y / 1.83);
  float off = hash12(vec2(ring, 5.0)) * 9.424;
  float hf = fract(m.y / 1.83); float hseam = 1.0 - smoothstep(0.004, 0.009, min(hf, 1.0 - hf) * 1.83);
  float uf = fract((m.x + off) / 9.424); float vseam = 1.0 - smoothstep(0.003, 0.007, min(uf, 1.0 - uf) * 9.424);
  float seam = max(hseam, vseam);
  float pv = hash12(vec2(ring, floor((m.x + off) / 9.424)));
  float brushed = pfbm(uv, ${tiled ? "vec2(2.0, 1800.0)" : "vec2(6.0, 360.0)"}, 3, 0.5);   // streaks around the hoops
  float wav = pfbm(uv, ${tiled ? "vec2(17.0, 22.0)" : "vec2(6.0, 2.0)"}, 3, 0.5);
  vec3 steel = mix(vec3(0.83, 0.85, 0.87), vec3(0.94, 0.95, 0.955), pv) * (0.97 + 0.05 * brushed);
  steel = mix(steel, vec3(0.52, 0.47, 0.40), seam * 0.75);              // weld bead, darker and slightly heat-tinted
  float sr = 0.46 + 0.06 * pv + 0.04 * brushed + 0.3 * seam;
  float sh = 1.2 * wav - 0.08 * seam;
  ${tiled ? `
  vec2 ht = hexTile(m, 0.24, vec2(16.0, 16.0));
  // whole tiles: the tile centre's angle from the belly, from the tile centre's u
  float R = 0.24 / sqrt(3.0);
  float q = (sqrt(3.0) / 3.0 * m.x - m.y / 3.0) / R, r = (2.0 / 3.0 * m.y) / R;
  vec3 cc = vec3(q, -q - r, r), rc = floor(cc + 0.5), dd = abs(rc - cc);
  if (dd.x > dd.y && dd.x > dd.z) rc.x = -rc.y - rc.z; else if (dd.y > dd.z) rc.y = -rc.x - rc.z; else rc.z = -rc.x - rc.y;
  float uc = R * sqrt(3.0) * (rc.x + rc.z / 2.0) / circ;
  float tile = step(abs(uc - 0.5), 95.0 / 360.0);
  float inside = smoothstep(0.0025, 0.0045, ht.x);
  float shade = mix(0.016, 0.042, ht.y) * (ht.y > 0.96 ? 2.4 : 1.0);
  float mott = pfbm(uv, vec2(260.0, 300.0), 3, 0.5);
  vec3 tc = vec3(shade * (0.9 + 0.2 * mott)) * inside + 0.006 * (1.0 - inside);
  float tr = mix(0.9, mix(0.32, 0.62, fract(ht.y * 7.31)), inside);
  float th = sqrt(clamp((ht.x - 0.0025) / 0.010, 0.0, 1.0));
  col = mix(steel, tc, tile); rough = mix(sr, tr, tile); metal = 1.0 - tile; h = mix(sh, 0.6 * th, tile);` : `
  col = steel; rough = sr; metal = 1.0; h = sh;`}`;
const TILES = `
  vec2 ht = hexTile(p, 0.24, vec2(16.0, 16.0));
  float inside = smoothstep(0.0025, 0.0045, ht.x);
  float shade = mix(0.016, 0.042, ht.y) * (ht.y > 0.96 ? 2.4 : 1.0);
  float mott = pfbm(uv, vec2(64.0), 3, 0.5);
  col = vec3(shade * (0.9 + 0.2 * mott)) * inside + 0.006 * (1.0 - inside);
  rough = mix(0.9, mix(0.32, 0.62, fract(ht.y * 7.31)), inside); metal = 0.0;
  h = 0.6 * sqrt(clamp((ht.x - 0.0025) / 0.010, 0.0, 1.0));`;

const vec3c = (h) => { const c = srgb(h); return `${c.r.toFixed(5)}, ${c.g.toFixed(5)}, ${c.b.toFixed(5)}`; };

// name: [period (m), pattern, bump (m per unit of height), material properties]
const SPECS = {
  mmod: [[5.8, 4.2], PANELS([5.8, 4.2], vec3c("#D0D3D5"), vec3c("#B9BDC1"), vec3c("#5F6366"), [1.45, 1.05], 0.02, 0.38, 0.45), 0.006, {}],
  struct: [[3.6, 5.5], PANELS([3.6, 5.5], vec3c("#9A9EA3"), vec3c("#878B91"), vec3c("#45484C"), [0.9, 2.75], 0.03, 0.42, 0.6), 0.004, {}],
  radiator: [[6.8, 5.8], PANELS([6.8, 5.8], vec3c("#F0F0EE"), vec3c("#E4E5E3"), vec3c("#9A9C9E"), [3.4, 2.9], 0.02, 0.32, 0.0, 0.3), 0.003, {}],
  cygnus: [[4.8, 3.6], PANELS([4.8, 3.6], vec3c("#BFC3C6"), vec3c("#AEB2B6"), vec3c("#64676A"), [1.2, 0.9], 0.02, 0.3, 0.7), 0.003, {}],
  beta: [[4.2, 4.2], BLANKET(0.35), 0.012, { color: "#E2E0D8", sheen: 0.5, sheenRoughness: 0.6, sheenColor: "#FFFFFF" }],
  ru_blanket: [[4.2, 4.2], BLANKET(0.6), 0.014, { color: "#CFCFC8", sheen: 0.4, sheenRoughness: 0.6, sheenColor: "#FFFFFF" }],
  ru_green: [[4.0, 4.0], BLANKET(0.5), 0.014, { color: "#8C948A", sheen: 0.3, sheenRoughness: 0.6, sheenColor: "#C8D0C4" }],
  gold: [[2.0, 2.0], FOIL, 0.02, { color: "#C8963E" }],
  silver: [[2.0, 2.0], FOIL, 0.02, { color: "#C9CDD3" }],
  array: [[4.6, 3.36], CELLS(vec3c("#5E3519"), vec3c("#1A120B"), [0.575, 0.21], 0.04, 2), 0.0015, { clearcoat: 0.5, clearcoatRoughness: 0.06 }],
  rosa: [[6.0, 4.8], CELLS(vec3c("#141824"), vec3c("#22252C"), [0.75, 0.30], 0.015, 3), 0.0015, { clearcoat: 0.25, clearcoatRoughness: 0.06 }],
  ru_array: [[3.8, 4.4], CELLS(vec3c("#25385E"), vec3c("#8A8F98"), [0.95, 0.55], 0.04, 3), 0.0015, { clearcoat: 0.6, clearcoatRoughness: 0.06 }],
  ultraflex: [[3.2, 3.2], CELLS(vec3c("#844A1E"), vec3c("#2A1A0F"), [0.4, 0.4], 0.04, 2), 0.0015, { clearcoat: 0.6, clearcoatRoughness: 0.06 }],
  dragon_cells: [[2.4, 2.4], CELLS(vec3c("#0C1018"), vec3c("#30343C"), [0.3, 0.3], 0.04, 2), 0.0015, { clearcoat: 0.9, clearcoatRoughness: 0.05 }],
  paint: [[3.0, 3.0], PAINT, 0.001, { color: "#E9EBEC" }],
  ida: [[3.0, 3.0], PAINT, 0.001, { color: "#D9DBDC" }],
  steel: [[1.0, 36.6], STEEL(true), 0.02, { clearcoat: 1.0, clearcoatRoughness: 0.05 }, [28.274, 36.6]],
  steel_plain: [[9.424, 3.66], STEEL(false), 0.02, { clearcoat: 1.0, clearcoatRoughness: 0.05 }],
  tiles: [[3.84, 3.3255], TILES, 0.02, {}],
};
// Plain materials: [colour, metalness, roughness, extra]
const PLAIN = {
  handrail: ["#C9963F", 0.9, 0.35], box_white: ["#C9C9C3", 0.0, 0.62], box_grey: ["#7C8187", 0.4, 0.45],
  box_dark: ["#2D3034", 0.3, 0.5], metal: ["#B9BDC2", 0.8, 0.42], cbm: ["#9A9EA3", 0.8, 0.48],
  glass: ["#05070A", 0.0, 0.04, { clearcoat: 1.0, clearcoatRoughness: 0.02 }], array_back: ["#3B2E25", 0.2, 0.55],
  mast: ["#3E4247", 0.6, 0.45], engine: ["#3A3632", 1.0, 0.36], nozzle_in: ["#1A1816", 0.6, 0.5],
  aft_shield: ["#232222", 0.0, 0.7], adapter: ["#D0D3D6", 0.7, 0.42], rcs: ["#202224", 0.8, 0.35],
};
// White boxes on the truss are blanketed: they share the beta cloth's maps.
const SHARE = { box_white: "beta" };

export class OrbitMaterials {
  constructor(renderer, size = 2048) {
    this.r = renderer;
    this.size = size;
    this.quad = new FullScreenQuad(null);
    this.maps = {};
    this.cache = {};
  }

  _gen(name) {
    if (this.maps[name]) return this.maps[name];
    const [P, body, bump] = SPECS[name];
    const S = this.size;
    const mat = new THREE.ShaderMaterial({
      uniforms: { P: { value: new THREE.Vector2(...P) }, Pm: { value: new THREE.Vector2(...(SPECS[name][4] || P)) }, bump: { value: bump }, mode: { value: 0 },
                  texel: { value: new THREE.Vector2(1 / S, 1 / S) } },
      vertexShader: GEN_VERT, fragmentShader: genFrag(body), depthTest: false, depthWrite: false,
    });
    const out = [];
    for (let mode = 0; mode < 3; mode++) {
      // three picks the internal format when the target is allocated, so the colour space is set here, not after
      const rt = new THREE.WebGLRenderTarget(S, S, { type: THREE.UnsignedByteType, generateMipmaps: true,
        minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false,
        colorSpace: mode === 0 ? THREE.SRGBColorSpace : THREE.NoColorSpace });
      mat.uniforms.mode.value = mode;
      this.quad.material = mat;
      this.r.setRenderTarget(rt);
      this.quad.render(this.r);
      const t = rt.texture;
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.anisotropy = 16;
      t.repeat.set(1 / P[0], 1 / P[1]);
      out.push(t);
    }
    this.r.setRenderTarget(null);
    mat.dispose();
    return (this.maps[name] = { map: out[0], rm: out[1], normal: out[2], P });
  }

  // The material for a glTF material name (one instance per name).
  get(name) {
    if (this.cache[name]) return this.cache[name];
    let m;
    const key = SHARE[name] || name;
    if (SPECS[key]) {
      const g = this._gen(key);
      const extra = { ...SPECS[key][3] };
      const opts = { map: g.map, roughnessMap: g.rm, metalnessMap: g.rm, normalMap: g.normal, roughness: 1, metalness: 1 };
      if (key.startsWith("steel")) opts.clearcoatMap = g.rm;          // clear layer on bare steel only, not on tiles
      if (PLAIN[name]) opts.color = srgb(PLAIN[name][0]);
      if (extra.color) { opts.color = srgb(extra.color); delete extra.color; }
      if (extra.sheenColor) extra.sheenColor = srgb(extra.sheenColor);
      m = new THREE.MeshPhysicalMaterial({ ...opts, ...extra });
    } else if (PLAIN[name]) {
      const [c, metal, rough, extra = {}] = PLAIN[name];
      m = new THREE.MeshPhysicalMaterial({ color: srgb(c), metalness: metal, roughness: rough, ...extra });
    } else {
      m = new THREE.MeshPhysicalMaterial({ color: 0xb0b0b0, metalness: 0.3, roughness: 0.5 });
    }
    m.name = name;
    return (this.cache[name] = m);
  }

  textured(name) { return !!SPECS[SHARE[name] || name]; }
}

// UVs in metres for a mesh without any, by box projection in world coordinates (the dominant axis of each
// face's normal picks the plane), on a non-indexed copy so that faces of different planes do not share UVs.
export function boxUV(mesh) {
  let g = mesh.geometry;
  if (g.index) g = g.toNonIndexed();
  mesh.updateWorldMatrix(true, false);
  const pos = g.attributes.position, n = pos.count, uv = new Float32Array(2 * n);
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), nn = new THREE.Vector3();
  const w = [a, b, c];
  for (let i = 0; i < n; i += 3) {
    for (let k = 0; k < 3; k++) w[k].fromBufferAttribute(pos, i + k).applyMatrix4(mesh.matrixWorld);
    nn.subVectors(b, a).cross(c.clone().sub(a));
    const ax = Math.abs(nn.x), ay = Math.abs(nn.y), az = Math.abs(nn.z);
    for (let k = 0; k < 3; k++) {
      const v = w[k];
      const [u0, v0] = ax >= ay && ax >= az ? [v.y, v.z] : ay >= az ? [v.x, v.z] : [v.x, v.y];
      uv[2 * (i + k)] = u0; uv[2 * (i + k) + 1] = v0;
    }
  }
  g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  mesh.geometry = g;
}

// The hull's angular map for the tiled steel: u = 0..1 around the body x axis with the belly (-z) at 0.5,
// v = position along the body in metres. Positions here are in the ship's body axes (x to the nose ring).
export function hullUV(mesh, toBody) {
  let g = mesh.geometry;
  if (g.index) g = g.toNonIndexed();
  const pos = g.attributes.position, n = pos.count, uv = new Float32Array(2 * n), v = new THREE.Vector3();
  const tri = [0, 0, 0];
  for (let i = 0; i < n; i += 3) {
    for (let k = 0; k < 3; k++) {
      v.fromBufferAttribute(pos, i + k).applyMatrix4(toBody);
      tri[k] = (Math.atan2(v.y, -v.z) / (2 * Math.PI) + 1.5) % 1.0;    // belly -z -> 0.5, top +z -> 0 / 1
      uv[2 * (i + k) + 1] = v.x;
    }
    // keep a triangle on one side of the seam at the top
    const hi = Math.max(...tri), lo = Math.min(...tri);
    for (let k = 0; k < 3; k++) uv[2 * (i + k)] = hi - lo > 0.5 && tri[k] < 0.5 ? tri[k] + 1.0 : tri[k];
  }
  g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
  mesh.geometry = g;
}
