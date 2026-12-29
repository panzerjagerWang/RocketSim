// RocketSim high-quality frames (?hq=N): path-traced pictures for paper figures and videos.
//
// A frame is composed in linear light and tone-mapped once:
//   1. the background (the Earth and the sky of orbit.js), drawn by a callback into an HDR target;
//   2. the scene, path-traced with N samples per pixel by three-gpu-pathtracer (global illumination, soft
//      shading, glossy reflections, depth of field); rays that escape leave the pixel transparent; optionally an
//      edge-preserving denoise of the traced layer (denoise: its sigma in pixels, 0 = off);
//   3. emissive overlays (RCS jets, trails, guides) rasterised against the depth of the scene;
//   4. a soft glare around what is brighter than white, the tone curve (AgX) and the exposure, to the canvas;
//   5. annotations (force arrows) in display colours on top, unlit.
// Labels are DOM, so a screenshot of the page is the frame. The path tracer resamples every texture of the
// scene into one array of textureSize x textureSize.
import * as THREE from "three";
import { DenoiseMaterial, WebGLPathTracer } from "three-gpu-pathtracer";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";

// three r160 has no Scene.backgroundRotation / environmentRotation (added in r162); the path tracer reads both.
for (const k of ["backgroundRotation", "environmentRotation"]) if (!(k in THREE.Scene.prototype))
  Object.defineProperty(THREE.Scene.prototype, k, {
    get() { return this["_" + k] || (this["_" + k] = new THREE.Euler()); }, set(v) { this["_" + k] = v; } });

const VERT = "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }";

// Background under the path-traced scene: the path tracer's target holds colour times coverage (premultiplied).
// A rare sample comes back NaN and stays in that pixel's mean; it takes the mean of its valid neighbours here
// (spread by the glare blur, one NaN pixel blacked out a 200-pixel rectangle).
const composeMat = new THREE.ShaderMaterial({
  uniforms: { tBg: { value: null }, tPt: { value: null }, texel: { value: new THREE.Vector2() } },
  vertexShader: VERT, depthTest: false, depthWrite: false,
  fragmentShader: `uniform sampler2D tBg, tPt; uniform vec2 texel; varying vec2 vUv;
    bool bad(vec4 v) { return any(isnan(v)) || any(isinf(v)); }
    void main() {
      vec4 p = texture2D(tPt, vUv);
      if (bad(p)) {
        vec4 s = vec4(0.0); float n = 0.0;
        for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) {
          vec4 q = texture2D(tPt, vUv + texel * vec2(float(i), float(j)));
          if (!bad(q) && (i != 0 || j != 0)) { s += q; n += 1.0; }
        }
        p = n > 0.0 ? s / n : vec4(0.0);
      }
      // fireflies: a pixel far brighter than all eight neighbours is limited to 1.5 times their brightest
      float lm = 0.0;
      for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) {
        if (i == 0 && j == 0) continue;
        vec4 q = texture2D(tPt, vUv + texel * vec2(float(i), float(j)));
        if (!bad(q)) lm = max(lm, dot(q.rgb, vec3(0.2126, 0.7152, 0.0722)));
      }
      float lc = dot(p.rgb, vec3(0.2126, 0.7152, 0.0722));
      if (lc > 1.5 * lm + 0.02) p.rgb *= (1.5 * lm + 0.02) / lc;
      vec3 b = texture2D(tBg, vUv).rgb;
      gl_FragColor = vec4(b * (1.0 - clamp(p.a, 0.0, 1.0)) + max(p.rgb, 0.0), 1.0); }`,
});
// Glare: what is brighter than the threshold, blurred at a quarter of the size (Blender's fog glow, mix -0.75).
const brightMat = new THREE.ShaderMaterial({
  uniforms: { tSrc: { value: null }, threshold: { value: 1.2 } },
  vertexShader: VERT, depthTest: false, depthWrite: false,
  fragmentShader: `uniform sampler2D tSrc; uniform float threshold; varying vec2 vUv;
    void main() { vec3 c = texture2D(tSrc, vUv).rgb; if (any(isnan(c)) || any(isinf(c))) c = vec3(0.0); float l = max(max(c.r, c.g), c.b);
      gl_FragColor = vec4(c * max(l - threshold, 0.0) / max(l, 1e-4), 1.0); }`,
});
const blurMat = new THREE.ShaderMaterial({
  uniforms: { tSrc: { value: null }, dir: { value: new THREE.Vector2() } },
  vertexShader: VERT, depthTest: false, depthWrite: false,
  fragmentShader: `uniform sampler2D tSrc; uniform vec2 dir; varying vec2 vUv;
    void main() { vec3 s = vec3(0.0); float w = 0.0;
      for (int i = -12; i <= 12; i++) { float k = exp(-0.5 * float(i * i) / 25.0); s += k * texture2D(tSrc, vUv + dir * float(i)).rgb; w += k; }
      gl_FragColor = vec4(s / w, 1.0); }`,
});
const toneMat = new THREE.ShaderMaterial({
  uniforms: { tSrc: { value: null }, tGlare: { value: null }, glare: { value: 0.0 }, contrast: { value: 1.0 }, display: { value: 0.0 } },
  vertexShader: VERT, depthTest: false, depthWrite: false, toneMapped: true,
  fragmentShader: `uniform sampler2D tSrc, tGlare; uniform float glare, contrast, display; varying vec2 vUv;
    void main() {
      vec3 c = texture2D(tSrc, vUv).rgb + glare * texture2D(tGlare, vUv).rgb;
      gl_FragColor = vec4(c, 1.0);
      #include <tonemapping_fragment>
      // A gentle S around mid-grey after the curve (AgX's "Medium High Contrast" look is about 1.15).
      // On linear values this clips every channel below 0.054 to black; display = 1 applies it in display space.
      if (display > 0.5) {
        vec3 e = clamp(0.5 + (pow(max(gl_FragColor.rgb, 0.0), vec3(1.0 / 2.2)) - 0.5) * contrast, 0.0, 1.0);
        gl_FragColor.rgb = pow(e, vec3(2.2));
      } else gl_FragColor.rgb = clamp(0.5 + (gl_FragColor.rgb - 0.5) * contrast, 0.0, 1.0);
      #include <colorspace_fragment>
    }`,
});

export class HQRenderer {
  constructor(renderer, { bounces = 8, textureSize = 2048, glare = 0.25, exposure = 1.0, contrast = 1.12, denoise = 0, display = 0 } = {}) {
    this.r = renderer;
    renderer.domElement.addEventListener("webglcontextlost", () => console.log(`CONTEXT LOST at sample ${this.pt ? this.pt.samples : 0}`));
    this.glare = glare;
    this.contrast = contrast;
    this.display = display;
    this.denoise = denoise;
    this.denoiseMat = new DenoiseMaterial();
    renderer.toneMapping = THREE.AgXToneMapping;
    renderer.toneMappingExposure = exposure;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    const pt = (this.pt = new WebGLPathTracer(renderer));
    Object.assign(pt, { bounces, renderToCanvas: false, rasterizeScene: false, renderDelay: 0, fadeDuration: 0,
      minSamples: 0, dynamicLowRes: false, synchronizeRenderSize: true, filterGlossyFactor: 0.25,
      multipleImportanceSampling: true });
    pt.textureSize.set(textureSize, textureSize);
    pt.tiles.set(2, 2);
    // A black background map: escaped camera rays add nothing (the background is drawn in step 1).
    this.black = new THREE.DataTexture(new Float32Array(4 * 4), 2, 2, THREE.RGBAFormat, THREE.FloatType);
    this.black.mapping = THREE.EquirectangularReflectionMapping;
    this.black.needsUpdate = true;
    this.depthOnly = new THREE.MeshBasicMaterial({ colorWrite: false });
    this.quad = new FullScreenQuad(null);
    this.size = new THREE.Vector2(-1, -1);
    this.samples = 0;
  }

  _targets(w, h) {
    if (this.size.x === w && this.size.y === h) return;
    this.size.set(w, h);
    for (const k of ["bg", "comp", "q1", "q2", "dn"]) if (this[k]) this[k].dispose();
    const hdr = { type: THREE.HalfFloatType, format: THREE.RGBAFormat, colorSpace: THREE.LinearSRGBColorSpace,
      minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false };
    this.bg = new THREE.WebGLRenderTarget(w, h, hdr);
    this.comp = new THREE.WebGLRenderTarget(w, h, { ...hdr, depthBuffer: true, samples: 4 });
    this.dn = new THREE.WebGLRenderTarget(w, h, { ...hdr, type: THREE.FloatType });
    const qw = Math.max(1, Math.round(w / 4)), qh = Math.max(1, Math.round(h / 4));
    this.q1 = new THREE.WebGLRenderTarget(qw, qh, hdr);
    this.q2 = new THREE.WebGLRenderTarget(qw, qh, hdr);
  }

  _pass(mat, target) {
    this.quad.material = mat;
    this.r.setRenderTarget(target);
    this.quad.render(this.r);
  }

  // Steps 3 to 5 on the traced layer: denoise, composite, overlays against the scene's depth, glare, tone curve,
  // annotations.
  _post(scene, camera, traced, overlays, annotations) {
    const r = this.r;
    if (this.denoise > 0) {
      const dm = this.denoiseMat;
      dm.map = traced;
      dm.sigma = this.denoise;
      dm.threshold = 0.03;
      dm.kSigma = 1.0;
      dm.opacity = 1.0;
      this._pass(dm, this.dn);
      traced = this.dn.texture;
    }
    composeMat.uniforms.tBg.value = this.bg.texture;
    composeMat.uniforms.tPt.value = traced;
    composeMat.uniforms.texel.value.set(1 / this.size.x, 1 / this.size.y);
    r.autoClear = false;
    r.setRenderTarget(this.comp);
    r.clear(true, true, true);
    this._pass(composeMat, this.comp);
    if (overlays) {
      r.setRenderTarget(this.comp);
      const ov = scene.overrideMaterial, bgd = scene.background;
      scene.overrideMaterial = this.depthOnly;
      scene.background = null;
      r.render(scene, camera);
      scene.overrideMaterial = ov;
      scene.background = bgd;
      r.render(overlays, camera);
    }
    // 4. glare, tone curve, to the canvas
    brightMat.uniforms.tSrc.value = this.comp.texture;
    this._pass(brightMat, this.q1);
    for (let k = 0; k < 2; k++) {
      blurMat.uniforms.tSrc.value = this.q1.texture;
      blurMat.uniforms.dir.value.set(1 / this.q1.width, 0);
      this._pass(blurMat, this.q2);
      blurMat.uniforms.tSrc.value = this.q2.texture;
      blurMat.uniforms.dir.value.set(0, 1 / this.q1.height);
      this._pass(blurMat, this.q1);
    }
    toneMat.uniforms.tSrc.value = this.comp.texture;
    toneMat.uniforms.tGlare.value = this.q1.texture;
    toneMat.uniforms.glare.value = this.glare;
    toneMat.uniforms.contrast.value = this.contrast;
    toneMat.uniforms.display.value = this.display;
    r.setRenderTarget(null);
    r.clear(true, true, true);
    this._pass(toneMat, null);
    // 5. annotations
    if (annotations) {
      r.clearDepth();
      r.render(annotations, camera);
    }
  }

  // scene: what is path-traced; camera: a PerspectiveCamera or the path tracer's PhysicalCamera (depth of field);
  // background(renderer, camera, target): draws the HDR background into target; overlays, annotations: scenes.
  // rebuild: false keeps the BVH of the previous call (nothing in the scene moved).
  async render({ scene, camera, samples = 256, background = null, overlays = null, annotations = null,
                 rebuild = true, onProgress = null }) {
    const r = this.r, pt = this.pt;
    const sz = r.getDrawingBufferSize(new THREE.Vector2());
    this._targets(sz.x, sz.y);
    // tiles of about 800 x 450 pixels: one draw call per tile and sample stays short for the GPU's watchdog
    const nt = this.tiles || Math.max(2, Math.ceil(Math.sqrt((sz.x * sz.y) / (800 * 450))));
    pt.tiles.set(nt, nt);
    const auto = r.autoClear;
    // 1. background
    r.setRenderTarget(this.bg);
    r.setClearColor(0x000000, 1);
    r.clear(true, true, true);
    if (background) background(r, camera, this.bg);
    // 2. path tracing
    const t0 = performance.now();
    scene.background = this.black;
    if (rebuild || !this._built) {
      pt.setScene(scene, camera);
      this._built = true;
    } else {
      pt.setCamera(camera);
      pt.reset();
    }
    pt._pathTracer.material.backgroundAlpha = 0;
    pt.reset();
    // Compile every program of steps 3 to 5 now: compiled after minutes of tracing, they failed to link and the
    // context was lost (3200 x 1800, 1024 samples).
    if (!this._warm) {
      pt.renderSample();
      this._post(scene, camera, pt.target.texture, overlays, annotations);
      this._warm = true;
      r.autoClear = auto;
      pt.reset();
    }
    const tSet = performance.now();
    // renderSample draws one tile and returns at once: the browser only queues the work (its gl.finish does not
    // block). After every full sample, wait on a fence until the GPU has done it, so the queue never holds more
    // than one sample; with minutes of work queued, the final read-back lost the context.
    const gl = r.getContext();
    const waitGPU = async () => {
      const f = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      while (gl.getSyncParameter(f, gl.SYNC_STATUS) !== gl.SIGNALED) await new Promise((res) => setTimeout(res, 2));
      gl.deleteSync(f);
    };
    let last = 0;
    while (pt.samples < samples) {
      pt.renderSample();
      if (Math.floor(pt.samples) !== last || pt.isCompiling) {
        last = Math.floor(pt.samples);
        await waitGPU();
        if (onProgress) onProgress(pt.samples, samples);
      }
    }
    await waitGPU();
    this.samples = pt.samples;
    const tPt = performance.now();
    // 3. composite, depth of the scene, emissive overlays
    this._post(scene, camera, pt.target.texture, overlays, annotations);
    r.autoClear = auto;
    await waitGPU();                                // the frame is on the canvas before the caller reads it
    return { samples: pt.samples, setup_ms: tSet - t0, trace_ms: tPt - tSet, total_ms: performance.now() - t0 };
  }
}
