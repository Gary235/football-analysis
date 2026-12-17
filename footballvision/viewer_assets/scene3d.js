/* Minimal 3D view: players as coloured blocks, ball as a sphere, on a wireframe pitch.
   Driven by the same interpolated samples and video clock as the 2D plot. three.js r160 vendored locally. */
import * as THREE from "three";
import { OrbitControls } from "./vendor/three/OrbitControls.js";

let token = 0, args = null;
export function reset(WALL) { if (args) start(args[0], WALL, args[1]); }

export function start(box, WALL, reduce) {
  args = [box, reduce]; const my = ++token;
  const D = WALL.data, cal = D.calibrated, L = cal ? D.length_m : 105, Wd = cal ? D.width_m : 105 * D.h / D.w;
  const toPitch = (x, y) => cal ? [x, y] : [x / D.w * L, y / D.h * Wd];  // uncalibrated: pixel plane, NOT metres
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x000000);
  const cam = new THREE.PerspectiveCamera(45, 1.6, 0.5, 400);
  cam.position.set(L / 2, 70, Wd + 55); const target = new THREE.Vector3(L / 2, 0, Wd / 2);
  const r = new THREE.WebGLRenderer({ antialias: true }); r.setPixelRatio(Math.min(devicePixelRatio, 2));
  box.innerHTML = ""; box.appendChild(r.domElement);
  const hud = document.createElement("div"); hud.className = "hud"; box.appendChild(hud);
  const ctl = new OrbitControls(cam, r.domElement); ctl.target.copy(target); ctl.enableDamping = !reduce; ctl.maxPolarAngle = Math.PI / 2 - 0.05;
  scene.add(new THREE.AmbientLight(0xffffff, 0.8)); const sun = new THREE.DirectionalLight(0xffffff, 0.6); sun.position.set(30, 80, 20); scene.add(sun);
  const gm = new THREE.Mesh(new THREE.PlaneGeometry(L, Wd), new THREE.MeshBasicMaterial({ color: 0x021b20 }));
  gm.rotation.x = -Math.PI / 2; gm.position.set(L / 2, 0, Wd / 2); scene.add(gm);
  // pitch lines in the same vector style as the 2D plot
  const P = []; const seg = (a, b) => P.push(a[0], 0.02, a[1], b[0], 0.02, b[1]); const cy = Wd / 2;
  seg([0, 0], [L, 0]); seg([L, 0], [L, Wd]); seg([L, Wd], [0, Wd]); seg([0, Wd], [0, 0]);
  if (cal) { seg([L / 2, 0], [L / 2, Wd]);
    [[0, 1], [L, -1]].forEach(([x, s]) => [[16.5, 20.16], [5.5, 9.16]].forEach(([d, h]) => { seg([x, cy - h], [x + s * d, cy - h]); seg([x + s * d, cy - h], [x + s * d, cy + h]); seg([x + s * d, cy + h], [x, cy + h]); }));
    for (let i = 0; i < 48; i++) { const a = i / 48 * 6.2832, b = (i + 1) / 48 * 6.2832; seg([L / 2 + 9.15 * Math.cos(a), cy + 9.15 * Math.sin(a)], [L / 2 + 9.15 * Math.cos(b), cy + 9.15 * Math.sin(b)]); } }
  const lg = new THREE.BufferGeometry(); lg.setAttribute("position", new THREE.Float32BufferAttribute(P, 3));
  scene.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: 0x5ff2ff })));
  const mats = { 0: new THREE.MeshBasicMaterial({ color: 0x5ff2ff }), 1: new THREE.MeshBasicMaterial({ color: 0xeaffff }), o: new THREE.MeshBasicMaterial({ color: 0xffb627 }) };
  const bodyGeo = new THREE.BoxGeometry(1.4, 3.2, 1.0)  /* exaggerated ~1.8x so players read at pitch scale */, ballMesh = new THREE.Mesh(new THREE.SphereGeometry(0.8, 12, 8), new THREE.MeshBasicMaterial({ color: 0xffb627 }));
  ballMesh.visible = false; ballMesh.userData.id = -1; scene.add(ballMesh);
  const ring = new THREE.Mesh(new THREE.RingGeometry(2.4, 3.1, 40), new THREE.MeshBasicMaterial({ color: 0xffb627, side: THREE.DoubleSide }));
  ring.rotation.x = -Math.PI / 2; ring.visible = false; scene.add(ring);
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(); let down = null;
  r.domElement.addEventListener("pointerdown", e => { down = [e.clientX, e.clientY]; });
  r.domElement.addEventListener("pointerup", e => {  // click/tap (not an orbit drag) selects
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 6) return;
    const b = r.domElement.getBoundingClientRect(); ndc.set(((e.clientX - b.left) / b.width) * 2 - 1, -((e.clientY - b.top) / b.height) * 2 + 1);
    ray.setFromCamera(ndc, cam);
    const hit = ray.intersectObjects([ballMesh, ...[...blocks.values()].filter(m => m.visible)], false)[0];
    WALL.select(hit ? { id: hit.object.userData.id } : null);
  });
  WALL.onSelect(() => { last = -1; });
  WALL.project3d = id => {  // screen position of an object (used by browser tests)
    const m = id === -1 ? ballMesh : blocks.get(id); if (!m || !m.visible) return null;
    const v = m.position.clone().project(cam), b = r.domElement.getBoundingClientRect();
    return [b.left + (v.x + 1) / 2 * b.width, b.top + (1 - v.y) / 2 * b.height];
  };
  const blocks = new Map();  // track id -> mesh (reused, no per-frame allocation)
  let last = -1;
  function resize() { const w = box.clientWidth, h = Math.round(w / 1.6); r.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); }
  new ResizeObserver(resize).observe(box); resize();
  function update(t) {
    const seen = new Set(); let n = 0; ballMesh.visible = false;
    for (const o of WALL.sample(t)) {
      const [x, z] = toPitch(o[2], o[3]); if (isNaN(x)) continue;
      if (o[1] === -9) { ballMesh.visible = true; ballMesh.position.set(x, 0.4, z); continue; }  // ball height unknown: kept on the ground
      let m = blocks.get(o[0]); const mat = o[1] === 0 || o[1] === 1 ? mats[o[1]] : mats.o;
      if (!m) { m = new THREE.Mesh(bodyGeo, mat); m.userData.id = o[0]; scene.add(m); blocks.set(o[0], m); } else if (m.material !== mat) m.material = mat;
      m.visible = true; m.position.set(x, 1.6, z); seen.add(o[0]); n++;
    }
    blocks.forEach((m, id) => { if (!seen.has(id)) m.visible = false; m.scale.setScalar(WALL.sel && WALL.sel.id === id ? 1.35 : 1); });
    const sp = WALL.sel ? (WALL.sel.id === -1 ? (ballMesh.visible ? ballMesh : null) : blocks.get(WALL.sel.id)) : null;
    ring.visible = !!(sp && sp.visible); if (ring.visible) ring.position.set(sp.position.x, 0.05, sp.position.z);
    hud.textContent = (cal ? "3D PITCH 105x68 M" : "3D SENSOR PLANE (not metres)") + "  PLAYERS " + n + "  DRAG TO ORBIT";
  }
  function loop() { if (my !== token) { r.dispose(); return; } requestAnimationFrame(loop); if (box.hidden) return; const t = WALL.time(); if (t !== last) { last = t; update(t); } ctl.update(); r.render(scene, cam); }
  loop();
}
