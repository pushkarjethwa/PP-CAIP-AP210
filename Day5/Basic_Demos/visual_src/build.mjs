// Builds ../Day5_Visual_Explainers.html: six anatomy-style machines for Day 5 (ship, govern and monitor a model).
// Run:  python make_data.py   (once, measures the real numbers)   then   node build.mjs
// Needs the anatomy skill in ~/.claude/skills/anatomy. Every number shown comes from figure_data.json or a Basic Demo's printed output.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { homedir } from "node:os";

const SKILL = join(homedir(), ".claude", "skills", "anatomy");
const k = await import(pathToFileURL(join(SKILL, "kit", "iso-kit.mjs")).href);
const G = await import(pathToFileURL(join(SKILL, "kit", "lathe.mjs")).href);
const { kitScript } = await import(pathToFileURL(join(SKILL, "scripts", "inline-kit.mjs")).href);
const HERE = dirname(fileURLToPath(import.meta.url));
const OUT = join(HERE, "..", "Day5_Visual_Explainers.html");
const DATA = JSON.parse(readFileSync(join(HERE, "figure_data.json"), "utf8"));

/* ================= Numbers printed by the Basic Demos (run them to check) ================= */
const DOOR = [ // Demo 05, step 2 and 3
  { id: "d0", label: "Good request", ok: true, fail: -1, reply: "200 OK · fraud risk 0.005% · model v1" },
  { id: "d1", label: "Age −5", ok: false, fail: 2, reply: "422 · customer_age: must be 18 or more" },
  { id: "d2", label: "Amount “lots”", ok: false, fail: 0, reply: "422 · amount_aed: not a number" },
  { id: "d3", label: "Distance missing", ok: false, fail: 1, reply: "422 · distance_from_home_km: field required" },
];
const VERSIONS = [ // Demo 07, step 1
  { v: 1, name: "simple-logistic", pr: 0.384 },
  { v: 2, name: "boosted-trees", pr: 0.298 },
];
const SHADOW = { disagree: 48, of: 10000, canary: 503 };   // Demo 08, step 3
const COPY = [ // Demo 13, step 2: questions allowed -> share of the bank's holds the copy matches
  { asked: 100, agree: 0.10, probes: 5 },
  { asked: 1000, agree: 0.26, probes: 13 },
  { asked: 50000, agree: 0.91, probes: 61 },
];

/* ================= Shared drawing helpers ================= */
const S = (paths, style) => k.solidSvg(paths, style);
const L = (d, style) => k.lineSvg(d, style);
const byDepth = P => pts => [...pts].sort((a, b) => k.depthOf([a[0], a[1], 0], P) - k.depthOf([b[0], b[1], 0], P));
function plateOnFeet(plan, P, { feet = 26, h = 10 } = {}){
  const out = [`<path class="iso-halo" d="${k.haloOf(plan, -h - 6, h + 6, P)}"/>`];
  for (const [x, y] of byDepth(P)(k.corners(plan, feet))){
    out.push(S(k.cylinder(x, y, 8, -h - 6, 1.6, P, 28), { tone: "lo" }), S(k.cylinder(x, y, 6.2, -h - 4.4, 4.4, P, 28), { tone: "mid" }));
  }
  out.push(S(k.slabOf(plan, -h, h, P, 8, 1.6), { tone: "mid" }), L(k.planOutline(k.insetPlan(plan, 5), 0, P), { tone: "lo" }));
  const screws = k.corners(plan, 11);
  out.push(L(screws.map(([x, y]) => k.ring(x, y, 2.4, 0, P, 16)).join(""), { tone: "lo" }), k.dotsSvg(screws.map(([x, y]) => k.iso([x, y, 0], P)), { size: 0.55 }));
  return out.join("");
}
function labelPlate(x, y, P, w = 34){
  const plate = { x, y, w, d: 15, r: 1.5 }, at = p => k.iso(p, P);
  return S(k.slabOf(plate, 0, 0.9, P, 4), { tone: "mid", crease: "none" }) + L(k.planOutline(k.insetPlan(plate, 1.6), 0.9, P), { tone: "faint" })
    + [[5, w * 0.6], [8, w * 0.74], [11, w * 0.4]].map(([dy, len]) => L(k.lineOnTop([x + 4, y + dy], [x + 4 + len, y + dy], 0.9, P), { tone: "lo", free: true })).join("")
    + k.dotsSvg([at([x + 1.8, y + 7.5, 0.9]), at([x + w - 1.8, y + 7.5, 0.9])], { size: 0.4 });
}
const screwsOn = (plan, z, P, inset = 3) => k.dotsSvg(k.corners(plan, inset).map(([x, y]) => k.iso([x, y, z], P)), { size: 0.45 });
const post = (x, y, r, z0, z1, P, tone = "mid") => S(k.cylinder(x, y, r + 2.6, z0, 2.4, P, 28, 0.4), { tone }) + S(k.cylinder(x, y, r, z0 + 2.4, z1 - z0 - 2.4, P, 24), { tone, crease: "none" })
  + L([0.35, 0.7].map(f => k.sideArc(x, y, r, z0 + (z1 - z0) * f, P, 16)).join(""), { tone: "faint" });
const faceScrews = (pts, P) => k.dotsSvg(pts.map(p => k.iso(p, P)), { size: 0.45 });

/* ================= Fig 1 · The door: a request checker in front of the model ================= */
const W = 640, H = 340;
const B1 = { x: -160, y: -56, w: 320, d: 112, r: 8 };
const P1 = k.fitProjection([...k.boxCorners(B1, -16, 0), [-60, -28, 58], [70, -14, 58]], W, H, { pad: 14, azimuth: 62 });
const DRUM = [72, -4], DRUM_R = 24, DRUM_H = 34;
function doorBack(){
  const P = P1, out = [plateOnFeet(B1, P)];
  for (const y of [-13, 10]) out.push(S(k.slabOf({ x: -146, y, w: 196, d: 3, r: 1 }, 0, 4, P, 3), { tone: "mid" }));
  out.push(L(k.lineOnTop([-146, 0], [48, 0], 0.05, P), { tone: "faint" }));
  out.push(post(-146, -34, 3.5, 0, 26, P), S(k.cylinder(-146, -4, 13, 0, 24, P, 40, 0.8), { tone: "mid" }), L(k.ring(-146, -4, 9, 24, P, 32), { tone: "lo" }), L(k.knurl(-146, -4, 13, 16, 22, 60, P, 0.3), { tone: "faint" }));
  out.push(S(k.slabOf({ x: -62, y: -28, w: 48, d: 10, r: 2 }, 0, 40, P, 3, 0.6), { tone: "mid" }));
  out.push(labelPlate(-150, 28, P, 40));
  return out.join("");
}
function doorFront(){
  const P = P1, out = [];
  const wall = { x: -62, y: 18, w: 48, d: 10, r: 2 };
  out.push(S(k.slabOf(wall, 0, 40, P, 3, 0.6), { tone: "mid", inner: k.sideSeam(wall, 30, P) }));
  out.push(faceScrews([[-58, 28, 36], [-18, 28, 36], [-58, 28, 4], [-18, 28, 4]], P));
  const bridge = { x: -64, y: -30, w: 52, d: 60, r: 3 };
  out.push(S(k.slabOf(bridge, 40, 6, P, 4, 0.8), { tone: "mid" }), L(k.planOutline(k.insetPlan(bridge, 4), 46, P), { tone: "lo" }), screwsOn(bridge, 46, P, 6));
  // three check lamps on the bridge: amount, distance, age
  [-52, -38, -24].forEach((x, i) => {
    out.push(S(k.cylinder(x, 0, 5.4, 46, 2, P, 28, 0.4), { tone: "mid" }));
    const lamp = cls => S(k.cylinder(x, 0, 3.8, 48, 3.4, P, 28, 1.2), { tone: "hi", className: cls });
    out.push(`<g id="d-lamp${i}"><g data-s="off">${lamp("glass")}</g><g data-s="ok" style="display:none">${lamp("blue")}</g><g data-s="bad" style="display:none">${lamp("rust")}</g></g>`);
  });
  // chute and reject tray
  out.push(S(k.extrude([[-4, 12], [12, 12], [26, 31], [10, 31]], 0, 1.2, P), { tone: "lo", crease: "none" }));
  const tray = { x: 2, y: 30, w: 46, d: 22, r: 3 };
  out.push(S(k.slabOf(tray, 0, 1.4, P, 4), { tone: "lo" }));
  out.push(S(k.slabOf({ x: 2, y: 30, w: 7, d: 2.4, r: 0.8 }, 1.4, 8, P, 2), { tone: "mid" }), S(k.slabOf({ x: 28, y: 30, w: 20, d: 2.4, r: 0.8 }, 1.4, 8, P, 2), { tone: "mid" }));
  out.push(S(k.slabOf({ x: 2, y: 30, w: 2.4, d: 22, r: 0.8 }, 1.4, 8, P, 2), { tone: "mid" }));
  return out.join("");
}
function doorTrayFront(){
  const P = P1, out = [];
  out.push(S(k.slabOf({ x: 45.6, y: 30, w: 2.4, d: 22, r: 0.8 }, 1.4, 8, P, 2), { tone: "mid" }));
  const front = { x: 2, y: 49.6, w: 46, d: 2.4, r: 0.8 };
  out.push(S(k.slabOf(front, 1.4, 8, P, 2), { tone: "mid" }), k.faceTextSvg(k.sideMatrix([25, 52], 2.6, P, "left"), "422", { size: 5, anchor: "middle", tone: "mid" }));
  return out.join("");
}
function doorDrum(){
  const P = P1, [x, y] = DRUM, top = DRUM_H, out = [];
  out.push(S(k.cylinder(x, y, DRUM_R + 3, 0, 3, P, 64, 0.6), { tone: "lo" }));
  out.push(S(k.cylinder(x, y, DRUM_R, 3, top - 3, P, 64, 1), { tone: "hi", crease: "lo" }));
  out.push(L(k.knurl(x, y, DRUM_R, top - 8, top - 3, 96, P, 0.3), { tone: "faint" }), L(k.sideArc(x, y, DRUM_R, 12, P, 40), { tone: "faint" }));
  out.push(L(k.ring(x, y, DRUM_R - 2.4, top, P, 64), { tone: "lo" }));
  const ticks = k.radialTicks(x, y, DRUM_R - 3.4, 10, 5, top, [1.6, 3], P);
  out.push(L(ticks.minor, { tone: "lo" }), L(ticks.major, { tone: "mid" }));
  out.push(S(k.slabOf({ x: x - 12, y: y - 15, w: 24, d: 3, r: 0.6 }, top, 0.3, P, 2), { tone: "lo", crease: "none", flat: true }));
  out.push(S(k.cylinder(x, y, 2.6, top, 1.6, P, 20), { tone: "mid" }));
  return out.join("");
}
const door = k.figureSvg({ width: W, height: H, label: "A request checker: a token rolls along a track into a gate with three check lamps; bad tokens drop into a reject tray marked 422, good ones go on into the model drum, whose counter shows how many times the model ran.",
  body: [doorBack(), `<g data-layer="track"></g>`, doorFront(), `<g data-layer="tray"></g>`, doorTrayFront(), doorDrum(), `<g data-layer="ticket"></g>`, `<path data-part="needle" class="iso-line" data-tone="lit" style="stroke-width:1.2" d=""/>`] });

/* ================= Fig 2 · The registry: a champion label on a rail ================= */
const B2 = { x: -150, y: -58, w: 300, d: 116, r: 8 };
const P2 = k.fitProjection([...k.boxCorners(B2, -16, 0), [-140, -44, 100], [100, -44, 100]], W, H, { pad: 14, azimuth: 60 });
const DOCKS = [-96, -28, 40], CART_TOP = 50;
function registryBack(){
  const P = P2, out = [plateOnFeet(B2, P)];
  for (const x of [-138, 98]) out.push(post(x, -38, 4, 0, 84, P));
  const rail = { x: -142, y: -42, w: 244, d: 8, r: 2 };
  out.push(S(k.slabOf(rail, 84, 6, P, 3, 0.6), { tone: "mid" }), L(k.lineOnTop([-138, -38], [98, -38], 90, P), { tone: "faint" }));
  for (const x of [-126, 86]) out.push(S(k.slabOf({ x: x - 3, y: -44, w: 6, d: 12, r: 1 }, 90, 4, P, 2, 0.3), { tone: "mid" }));
  out.push(k.dotsSvg([-138, 98].map(x => k.iso([x, -38, 90], P)), { size: 0.5 }));
  DOCKS.forEach((cx, i) => {
    const dock = { x: cx - 24, y: -16, w: 48, d: 38, r: 3 };
    out.push(S(k.slabOf(dock, 0, 8, P, 4, 0.6), { tone: "mid" }), L(k.planOutline(k.insetPlan(dock, 3.5), 8, P), { tone: "lo" }), screwsOn(dock, 8, P, 2.4));
    if (i < VERSIONS.length){
      const c = { x: cx - 16, y: -5, w: 32, d: 12, r: 2 };
      out.push(S(k.slabOf(c, 8, CART_TOP - 8, P, 4, 0.8), { tone: "hi", inner: k.sideSeam(c, CART_TOP - 7, P) + k.sideSeam(c, 16, P) }));
      out.push(k.faceTextSvg(k.sideMatrix([cx, 7], 27, P, "left"), "v" + VERSIONS[i].v, { size: 9, anchor: "middle", tone: "hi" }));
      out.push(faceScrews([[cx - 12, 7, 38], [cx + 12, 7, 38]], P), L(k.planOutline(k.insetPlan(c, 3), CART_TOP, P), { tone: "faint" }));
    } else {
      const cap = { x: cx - 16, y: -5, w: 32, d: 12, r: 2 };
      out.push(S(k.slabOf(cap, 8, 3, P, 4, 0.6), { tone: "lo" }), L(k.lineOnTop([cx - 8, 1], [cx + 8, 1], 11, P), { tone: "faint" }));
    }
  });
  return out.join("");
}
function appBox(){
  const P = P2, box = { x: 112, y: -26, w: 30, d: 52, r: 3 }, out = [];
  out.push(S(k.slabOf(box, 0, 46, P, 4, 1), { tone: "hi", inner: k.sideSeam(box, 40, P) }));
  for (let i = 0; i < 6; i++) out.push(L(k.lineOnTop([118, -18 + i * 6], [136, -18 + i * 6], 46, P), { tone: "lo" }));
  out.push(L(k.planOutline(k.insetPlan(box, 3), 46, P), { tone: "faint" }), screwsOn(box, 46, P, 2));
  out.push(k.faceTextSvg(k.sideMatrix([127, 26], 16, P, "left"), "fraud app", { size: 3.6, anchor: "middle", tone: "mid" }));
  out.push(S(k.cylinder(118, -22, 2.4, 46, 2.4, P, 16), { tone: "mid" }), S(k.cylinder(134, 18, 1.4, 46, 0.8, P, 12), { tone: "hi", lit: true }));
  return out.join("");
}
const registry = k.figureSvg({ width: W, height: H, label: "A model registry drawn as a rail over three docks: cartridges v1 and v2 stand in their docks and the third dock is empty. A carriage on the rail holds the lit champion pointer and the cable to the fraud app.",
  body: [registryBack(), `<g data-layer="carriage"></g>`, appBox(), `<g data-layer="cable"></g>`] });

/* ================= Fig 3 · Shadow and canary: a sorter with two lanes ================= */
const B3 = { x: -162, y: -72, w: 324, d: 144, r: 8 };
const P3 = k.fitProjection([...k.boxCorners(B3, -16, 0), [54, -40, 40]], W, H, { pad: 12, azimuth: 58 });
const BALL = 4.6, LANE_A = -34, LANE_B = 34, BINS = [{ x: 114, y: LANE_A - 17 }, { x: 114, y: LANE_B - 17 }];
function sorterBack(){
  const P = P3, out = [plateOnFeet(B3, P)];
  const hopper = { x: -158, y: -18, w: 24, d: 36, r: 3 };
  out.push(S(k.slabOf(hopper, 0, 30, P, 4, 0.8), { tone: "mid", inner: k.sideSeam(hopper, 24, P) }), L(k.planOutline(k.insetPlan(hopper, 4), 30, P), { tone: "lo" }), screwsOn(hopper, 30, P, 2));
  const belt = (plan) => S(k.slabOf(plan, 0, 5, P, 3, 0.4), { tone: "mid", className: "belt" }) + L(k.lineOnTop([plan.x + 2, plan.y + plan.d / 2], [plan.x + plan.w - 2, plan.y + plan.d / 2], 5.05, P), { tone: "faint" });
  out.push(belt({ x: -134, y: -9, w: 96, d: 18, r: 2 }));
  out.push(S(k.slabOf({ x: -134, y: -12, w: 96, d: 3, r: 1 }, 0, 9, P, 2), { tone: "mid" }));
  const junction = { x: -40, y: -46, w: 38, d: 92, r: 3 };
  out.push(S(k.slabOf(junction, 0, 5, P, 4, 0.6), { tone: "mid" }), L(k.planOutline(k.insetPlan(junction, 3), 5, P), { tone: "lo" }), screwsOn(junction, 5, P, 2));
  out.push(belt({ x: -2, y: LANE_A - 9, w: 118, d: 18, r: 2 }), belt({ x: -2, y: LANE_B - 9, w: 118, d: 18, r: 2 }));
  out.push(S(k.slabOf({ x: -2, y: LANE_A - 12, w: 118, d: 3, r: 1 }, 0, 9, P, 2), { tone: "mid" }), S(k.slabOf({ x: -2, y: LANE_B - 12, w: 118, d: 3, r: 1 }, 0, 9, P, 2), { tone: "mid" }));
  for (const b of BINS){
    out.push(S(k.slabOf({ x: b.x, y: b.y, w: 46, d: 34, r: 3 }, 0, 2, P, 4), { tone: "lo" }));
    out.push(S(k.slabOf({ x: b.x, y: b.y, w: 46, d: 2.4, r: 0.8 }, 2, 10, P, 2), { tone: "mid" }), S(k.slabOf({ x: b.x, y: b.y, w: 2.4, d: 34, r: 0.8 }, 2, 10, P, 2), { tone: "mid" }));
  }
  // the gantry's back post and the tally box for the shadow reader
  out.push(post(54, -56, 2.6, 0, 34, P));
  const tally = { x: 18, y: -68, w: 30, d: 12, r: 2 };
  out.push(S(k.slabOf(tally, 0, 18, P, 3, 0.6), { tone: "hi" }), L(k.planOutline(k.insetPlan(tally, 2.4), 18, P), { tone: "faint" }), screwsOn(tally, 18, P, 1.6));
  out.push(labelPlate(-150, 30, P, 40));
  return out.join("");
}
const flapRing = th => { const c = Math.cos(th), s = Math.sin(th), L0 = 30, w = 1.4, x0 = -34, y0 = 0; return [[x0 - s * w, y0 + c * w], [x0 + c * L0 - s * w, y0 + s * L0 + c * w], [x0 + c * L0 + s * w, y0 + s * L0 - c * w], [x0 + s * w, y0 - c * w]] };
function ballDefs(id, P){
  const ball = G.sphereOf([0, 0, BALL], BALL, P, { steps: 28 });
  return `<defs><g id="${id}-b">${S(ball, { tone: "hi", className: "blue" })}</g><g id="${id}-g">${S(ball, { tone: "hi", className: "gold" })}</g></defs>`;
}
const sorterFrontStatic = () => {
  const P = P3, out = [];
  out.push(S(k.slabOf({ x: 50, y: -60, w: 8, d: 50, r: 1.5 }, 34, 5, P, 3, 0.4), { tone: "mid" }), k.dotsSvg([k.iso([54, -56, 39], P), k.iso([54, -12, 39], P)], { size: 0.5 }));
  return out.join("");
};
const sorter = k.figureSvg({ width: W, height: H, label: "A payment sorter: balls leave a hopper on a belt, a flap at the junction sends each to the old model's lane or the new model's lane, and a reader on a gantry over the old lane records what the new model would have done.",
  body: [ballDefs("cb", P3), sorterBack(), `<g data-layer="dyn"></g>`, sorterFrontStatic(), `<g data-layer="head"></g>`, `<g data-layer="wire"></g>`] });

/* ================= Fig 4 · Drift: coin rolls for each bin, a PSI dial and a catch-rate track ================= */
const B4 = { x: -164, y: -60, w: 328, d: 120, r: 8 };
const P4 = k.fitProjection([...k.boxCorners(B4, -16, 0), [-150, -24, 88], [40, -24, 88]], W, H, { pad: 12, azimuth: 60 });
const DIAL = [112, -14], DIAL_R = 30, DIAL_TOP = 22;
const psiAngle = v => (-135 + 270 * Math.sqrt(Math.min(v, 1.5) / 1.5)) * Math.PI / 180;
function annulus(cx, cy, r0, r1, a0, a1, z, P){
  const n = 18, pts = [];
  for (let i = 0; i <= n; i++){ const a = a0 + (a1 - a0) * i / n; pts.push([cx + Math.sin(a) * r1, cy - Math.cos(a) * r1]) }
  for (let i = n; i >= 0; i--){ const a = a0 + (a1 - a0) * i / n; pts.push([cx + Math.sin(a) * r0, cy - Math.cos(a) * r0]) }
  return k.onTop(pts, z, P, true);
}
function driftStatic(){
  const P = P4, out = [plateOnFeet(B4, P)];
  const rack = { x: -152, y: -36, w: 204, d: 56, r: 3 };
  out.push(S(k.slabOf(rack, 0, 3, P, 4, 0.4), { tone: "lo" }), L(k.planOutline(k.insetPlan(rack, 3), 3, P), { tone: "faint" }), screwsOn(rack, 3, P, 2));
  // PSI dial on a round housing
  const [x, y] = DIAL;
  out.push(S(k.cylinder(x, y, DIAL_R + 4, 0, 4, P, 64, 0.6), { tone: "lo" }));
  out.push(S(k.cylinder(x, y, DIAL_R, 4, DIAL_TOP - 4, P, 64, 1), { tone: "hi", crease: "lo" }));
  out.push(L(k.knurl(x, y, DIAL_R, DIAL_TOP - 6, DIAL_TOP - 1.5, 110, P, 0.3), { tone: "faint" }));
  out.push(L(k.ring(x, y, DIAL_R - 2.4, DIAL_TOP, P, 64), { tone: "lo" }));
  const A = v => psiAngle(v);
  out.push(`<path class="zone ok" d="${annulus(x, y, DIAL_R - 9, DIAL_R - 4.4, A(0), A(0.1), DIAL_TOP + 0.05, P)}"/>`);
  out.push(`<path class="zone watch" d="${annulus(x, y, DIAL_R - 9, DIAL_R - 4.4, A(0.1), A(0.25), DIAL_TOP + 0.05, P)}"/>`);
  out.push(`<path class="zone alert" d="${annulus(x, y, DIAL_R - 9, DIAL_R - 4.4, A(0.25), A(1.5), DIAL_TOP + 0.05, P)}"/>`);
  const tick = (v, len, tone) => L(k.lineOnTop([x + Math.sin(A(v)) * (DIAL_R - 4.4 - len), y - Math.cos(A(v)) * (DIAL_R - 4.4 - len)], [x + Math.sin(A(v)) * (DIAL_R - 3), y - Math.cos(A(v)) * (DIAL_R - 3)], DIAL_TOP, P), { tone });
  [0, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5].forEach(v => out.push(tick(v, [0, 0.1, 0.25, 0.5, 1, 1.5].includes(v) ? 6 : 3, [0, 0.1, 0.25].includes(v) ? "hi" : "mid")));
  [[0, "0"], [0.1, ".1"], [0.25, ".25"], [0.5, ".5"], [1, "1"], [1.5, "1.5"]].forEach(([v, t]) => out.push(k.faceTextSvg(k.topMatrix([x + Math.sin(A(v)) * (DIAL_R - 15), y - Math.cos(A(v)) * (DIAL_R - 15) + 1.2], DIAL_TOP, P, "x"), t, { size: 2.8, anchor: "middle", tone: "lo" })));
  out.push(k.faceTextSvg(k.topMatrix([x, y + 12], DIAL_TOP, P, "x"), "PSI", { size: 3.2, anchor: "middle", tone: "mid" }));
  // catch-rate track along the front edge
  const track = { x: -150, y: 30, w: 200, d: 14, r: 2 };
  out.push(S(k.slabOf(track, 0, 3, P, 3, 0.4), { tone: "mid" }), L(k.lineOnTop([-146, 37], [46, 37], 3.02, P), { tone: "lo" }));
  const t = k.topTicks(-146, 46, 19.2, 5, 30.8, 3, [2, 3.6], P, "x");
  out.push(L(t.minor, { tone: "lo" }), L(t.major, { tone: "mid" }), screwsOn(track, 3, P, 1.4));
  [[0, "0%"], [0.5, "50%"], [1, "100%"]].forEach(([f, s]) => out.push(k.faceTextSvg(k.topMatrix([-146 + 192 * f, 42.4], 3, P, "x"), s, { size: 2.6, anchor: "middle", tone: "lo" })));
  const before = -146 + 192 * DATA.drift.catch_before;
  out.push(S(k.slabOf({ x: before - 1, y: 30.4, w: 2, d: 6, r: 0.4 }, 3, 1.4, P, 2), { tone: "hi", lit: true }));
  out.push(labelPlate(64, 26, P, 36));
  return out.join("");
}
const drift = k.figureSvg({ width: W, height: H, label: "A drift station: pairs of coin rolls show the share of payments in each bin, training months at the back and the live week in front; a dial reads the Population Stability Index and a carriage on the front track shows the latest confirmed share of fraud caught.",
  body: [driftStatic(), `<g data-layer="rolls"></g>`, `<path data-part="psi-needle" class="iso-line" data-tone="lit" style="stroke-width:1.3" d=""/>`, `<g data-layer="hub"></g>`, `<g data-layer="catch"></g>`] });

/* ================= Fig 5 · Copying a model: a key duplicator ================= */
const B5 = { x: -164, y: -66, w: 328, d: 132, r: 8 };
const P5 = k.fitProjection([...k.boxCorners(B5, -16, 0), [-80, -64, 44], [80, 64, 44]], W, H, { pad: 12, azimuth: 60 });
const TEETH = [[-66, 7], [-44, 3], [-22, 8.5], [0, 4.5], [22, 9], [44, 2.5]];   // tooth centre x, height
const profile = x => Math.max(0, ...TEETH.map(([c, h]) => h - Math.abs(x - c) * 0.9));
const X0 = -80, X1 = 62, ORIG_EDGE = -28, COPY_EDGE = 26, STOCK = 11;
function keyRing(edgeY, depthAt, from = X0 - 13, to = X1){
  const pts = [[from, edgeY - 16]];
  for (let x = from; x <= to + 1e-6; x += 1) pts.push([x, edgeY + depthAt(x)]);
  pts.push([to + 6, edgeY + depthAt(to) * 0.5], [to + 6, edgeY - 10], [to, edgeY - 16]);
  return pts.reverse();
}
function copierRails(){
  const P = P5, out = [plateOnFeet(B5, P)];
  for (const y of [-62, 56]) out.push(S(k.slabOf({ x: -150, y, w: 300, d: 6, r: 1.5 }, 0, 4, P, 3), { tone: "mid" }), L(k.lineOnTop([-146, y + 3], [146, y + 3], 4.02, P), { tone: "faint" }));
  return out.join("");
}
function copierStatic(){
  const P = P5, out = [];
  for (const [y, edge] of [[-52, ORIG_EDGE], [2, COPY_EDGE]]){
    const holder = { x: -132, y, w: 214, d: 42, r: 3 };
    out.push(S(k.slabOf(holder, 0, 8, P, 4, 0.6), { tone: "mid" }), L(k.planOutline(k.insetPlan(holder, 3.5), 8, P), { tone: "lo" }), screwsOn(holder, 8, P, 2));
    out.push(S(k.slabOf({ x: 72, y: edge - 22, w: 8, d: 26, r: 1.5 }, 8, 8, P, 3, 0.5), { tone: "mid" }));
    out.push(S(k.cylinder(76, edge - 9, 3.4, 16, 5, P, 24, 0.4), { tone: "mid" }), L(k.knurl(76, edge - 9, 3.4, 16.6, 20.4, 22, P, 0.2), { tone: "lo" }));
  }
  // the original key: bow + blade with teeth, lit
  out.push(S(k.cylinder(-104, ORIG_EDGE - 8, 13, 8, 2.4, P, 40, 0.4), { tone: "hi" }), L(k.ring(-104, ORIG_EDGE - 8, 4, 10.4, P, 20), { tone: "mid" }));
  out.push(S(k.extrude(keyRing(ORIG_EDGE, profile), 8, 2.4, P, { convex: false }), { tone: "hi", className: "keymetal" }));
  out.push(L(k.lineOnTop([X0 + 2, ORIG_EDGE - 9], [X1, ORIG_EDGE - 9], 10.42, P), { tone: "faint" }));
  out.push(S(k.cylinder(-104, COPY_EDGE - 8, 13, 8, 2.4, P, 40, 0.4), { tone: "hi", className: "keyblank" }), L(k.ring(-104, COPY_EDGE - 8, 4, 10.4, P, 20), { tone: "mid" }));
  out.push(labelPlate(96, -50, P, 40));
  return out.join("");
}
const copier = k.figureSvg({ width: W, height: H, label: "A key duplicator: the bank's original key is clamped at the back and a blank at the front; a carriage on two rails carries a stylus that touches the original's teeth and a cutter that cuts the blank to match the points it touched.",
  body: [copierRails(), `<g data-layer="back"></g>`, copierStatic(), `<g data-layer="copy"></g>`, `<g data-layer="front"></g>`] });

/* ================= Fig 6 · Fairness: lift posts, one per group, under an 80% gauge bar ================= */
const B6 = { x: -164, y: -46, w: 328, d: 92, r: 8 };
const P6 = k.fitProjection([...k.boxCorners(B6, -16, 0), [-150, -22, 118], [150, -22, 118]], W, H, { pad: 12, azimuth: 64, elevation: 24 });
const GROUPS = DATA.fair.groups, GX = GROUPS.map((_, i) => -117 + i * 39), NICE = { Arab_Expat: "Arab expat", Other_Asian: "Other Asian", South_Asian: "South Asian" };
function fairStatic(){
  const P = P6, out = [plateOnFeet(B6, P)];
  for (const x of [-150, 150]){
    out.push(post(x, -22, 4, 0, 112, P));
  }
  out.push(S(k.slabOf({ x: -156, y: -28, w: 312, d: 12, r: 2 }, 112, 4, P, 3, 0.4), { tone: "mid" }));
  GX.forEach((x, i) => {
    out.push(S(k.cylinder(x, 0, 9, 0, 2.4, P, 32, 0.4), { tone: "lo" }), S(k.cylinder(x, 0, 6.4, 2.4, 9, P, 32, 0.6), { tone: "mid" }), L(k.sideArc(x, 0, 6.4, 8, P, 20), { tone: "faint" }));
    const plate = { x: x - 18.5, y: 15, w: 37, d: 15, r: 1.5 };
    out.push(S(k.slabOf(plate, 0, 1, P, 3), { tone: "mid", crease: "none" }), L(k.planOutline(k.insetPlan(plate, 1.4), 1, P), { tone: "faint" }));
    out.push(k.faceTextSvg(k.topMatrix([x, 24.2], 1, P, "x"), NICE[GROUPS[i]] || GROUPS[i], { size: 4.2, anchor: "middle", tone: "hi" }));
  });
  return out.join("");
}
const fair = k.figureSvg({ width: W, height: H, label: "A row of seven lift posts, one per nationality group, each raised to the share of that group offered the retention deal; a gauge bar between two uprights sits at 80% of the tallest post.",
  body: [fairStatic(), `<g data-layer="bar"></g>`, `<g data-layer="posts"></g>`] });

/* ================= Live code ================= */
const LIVE = `
const still = matchMedia("(prefers-reduced-motion: reduce)");
const ease = t => t < .5 ? 4*t*t*t : 1 - (-2*t + 2)**3 / 2;
function animate(ms, fn, done){ // eased 0→1; returns a cancel function; jumps to the end under reduced motion or in a hidden tab
  if (still.matches || document.hidden){ fn(1); done && done(); return () => {} }
  let live = true; const t0 = performance.now();
  const step = now => { if (!live) return; const q = Math.min(1, (now - t0) / ms); fn(ease(q)); if (q < 1) requestAnimationFrame(step); else done && done() };
  requestAnimationFrame(step); return () => { live = false };
}
const lerp = (a, b, q) => a + (b - a) * q;
const pct = v => (v * 100).toFixed(v < 0.1 ? 1 : 0) + "%";
function press(ids, on){ ids.forEach(id => document.getElementById(id).setAttribute("aria-pressed", String(id === on))) }
const shiftOf = (P, x, y, z) => { const a = iso([x, y, z], P), o = iso([0, 0, 0], P); return [a[0] - o[0], a[1] - o[1]] };
const useAt = (id, P, x, y, z) => { const [dx, dy] = shiftOf(P, x, y, z); return '<use href="#' + id + '" transform="translate(' + dx.toFixed(2) + ' ' + dy.toFixed(2) + ')"/>' };

/* ---- Fig 1 · request checker ---- */
{
  const P = ${JSON.stringify(P1)}, DOOR = ${JSON.stringify(DOOR)}, DRUM = ${JSON.stringify(DRUM)}, TOP = ${DRUM_H};
  const root = document.getElementById("fig-door"), track = root.querySelector('[data-layer="track"]'), tray = root.querySelector('[data-layer="tray"]');
  const ticket = root.querySelector('[data-layer="ticket"]'), needle = root.querySelector('[data-part="needle"]'), readout = root.querySelector("[data-readout]");
  const status = document.getElementById("d-status");
  let requests = 0, runs = 0, rejects = [], busy = false;
  const token = (x, y, z, cls) => solidSvg(cylinder(x, y, 7.5, z, 4, P, 28, 0.5), { tone: "hi", className: cls }) + lineSvg(ring(x, y, 3.6, z + 4, P, 16), { tone: "faint" });
  const lamp = (i, s) => document.querySelectorAll("#d-lamp" + i + " > g").forEach(g => g.style.display = g.dataset.s === s ? "" : "none");
  const setNeedle = n => { const a = n / 10 * Math.PI * 2; needle.setAttribute("d", lineOnTop([DRUM[0] - Math.sin(a) * 3, DRUM[1] + Math.cos(a) * 3], [DRUM[0] + Math.sin(a) * 17, DRUM[1] - Math.cos(a) * 17], TOP + 0.2, P)) };
  const drawTray = () => { tray.innerHTML = rejects.map(([x, y, z]) => token(x, y, z, "rust")).join("") };
  const say = () => { readout.textContent = "requests " + requests + " · model ran " + runs };
  setNeedle(0); say();
  function send(r){
    if (busy) return; busy = true; requests++; say(); [0, 1, 2].forEach(i => lamp(i, "off")); ticket.innerHTML = "";
    status.textContent = "Checking: amount, then distance, then age…";
    animate(900, q => { track.innerHTML = token(lerp(-120, -38, q), 0, 4, "blue") }, () => {
      let i = 0;
      const next = () => {
        if (i < 3){ const bad = i === r.fail; lamp(i, bad ? "bad" : "ok"); i++; if (bad) return setTimeout(reject, still.matches ? 0 : 350); return setTimeout(next, still.matches ? 0 : 260) }
        animate(800, q => { track.innerHTML = q < 0.98 ? token(lerp(-38, 52, q), 0, 4, "blue") : "" }, () => {
          runs++; say(); setNeedle(runs);
          animate(600, q => { ticket.innerHTML = solidSvg(slabOf({ x: DRUM[0] - 11, y: DRUM[1] - 14.6, w: 22, d: 2.2, r: 0.5 }, TOP + 0.3, 1 + 13 * q, P, 2), { tone: "hi", lit: true }) }, () => { busy = false; status.textContent = r.reply + ". The model ran once." });
        });
      };
      const reject = () => {
        const n = rejects.length % 6, slot = [[13, 40], [27, 40], [40, 40]][n % 3].concat(1.4 + 4 * Math.floor(n / 3));
        animate(800, q => { const p = q < 0.4 ? [lerp(-38, 2, q / 0.4), 0, 4] : [lerp(2, slot[0], (q - 0.4) / 0.6), lerp(0, slot[1], (q - 0.4) / 0.6), lerp(4, slot[2], (q - 0.4) / 0.6)];
          if (q < 0.4) track.innerHTML = token(...p, "blue"); else { track.innerHTML = ""; tray.innerHTML = rejects.map(([x, y, z]) => token(x, y, z, "rust")).join("") + token(...p, "rust") } },
          () => { rejects.push(slot); if (rejects.length > 6) rejects.shift(); drawTray(); busy = false; status.textContent = r.reply + ". Stopped at the door: the model never saw it." });
      };
      next();
    });
  }
  DOOR.forEach(r => document.getElementById(r.id).addEventListener("click", () => send(r)));
  document.getElementById("d-reset").addEventListener("click", () => { if (busy) return; requests = runs = 0; rejects = []; drawTray(); ticket.innerHTML = ""; track.innerHTML = ""; [0, 1, 2].forEach(i => lamp(i, "off")); setNeedle(0); say(); status.textContent = "Counters cleared." });
  track.innerHTML = token(-120, 0, 4, "blue");
}

/* ---- Fig 2 · champion label ---- */
{
  const P = ${JSON.stringify(P2)}, DOCKS = ${JSON.stringify(DOCKS)}, VERSIONS = ${JSON.stringify(VERSIONS)}, TOPZ = ${CART_TOP};
  const root = document.getElementById("fig-registry"), car = root.querySelector('[data-layer="carriage"]'), cable = root.querySelector('[data-layer="cable"]');
  const readout = root.querySelector("[data-readout]"), status = document.getElementById("r-status"), log = document.getElementById("r-log");
  let cx = DOCKS[0], at = 0, stop = () => {};
  function draw(){
    let s = solidSvg(slabOf({ x: cx - 15, y: -46, w: 30, d: 16, r: 2 }, 82, 13, P, 3, 0.6), { tone: "mid" });
    s += dotsSvg([iso([cx - 11, -44, 95], P), iso([cx + 11, -44, 95], P)], { size: 0.45 });
    s += solidSvg(slabOf({ x: cx - 3.5, y: -32, w: 7, d: 33, r: 1.2 }, 86, 4, P, 2, 0.3), { tone: "mid" });
    s += solidSvg(cylinder(cx, -1, 1.7, TOPZ + 2.6, 86 - TOPZ - 2.6, P, 14), { tone: "hi", lit: true, crease: "none" });
    s += solidSvg(cylinder(cx, -1, 4.2, TOPZ, 2.6, P, 24, 0.5), { tone: "hi", lit: true });
    car.innerHTML = s;
    const a = iso([cx + 15, -36, 91], P), b = iso([118, -22, 48.4], P);
    cable.innerHTML = wireSvg(a, b, { via: [iso([92, -36, 91], P), iso([104, -36, 88], P), iso([104, -36, 54], P), iso([110, -28, 48.6], P)], tone: "mid", size: 1.3 });
  }
  function move(i, why){
    stop(); const from = cx, to = DOCKS[i]; at = i;
    stop = animate(1100, q => { cx = lerp(from, to, q); draw() });
    const v = VERSIONS[i];
    readout.textContent = "champion → v" + v.v;
    status.textContent = "The fraud app asks the registry for mizan-fraud@champion and gets version " + v.v + " (" + v.name + ", PR-AUC " + v.pr.toFixed(3) + ")." + (why ? " " + why : "");
    const li = document.createElement("li"); li.textContent = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }) + "  champion → v" + v.v; log.prepend(li);
    while (log.children.length > 4) log.lastChild.remove();
  }
  document.getElementById("r-promote").addEventListener("click", () => { if (at !== 1){ press(["r-promote", "r-rollback"], "r-promote"); move(1, "No file was copied and no code changed. Its PR-AUC on recent months is lower than v1's, so watch it closely.") } });
  document.getElementById("r-rollback").addEventListener("click", () => { if (at !== 0){ press(["r-promote", "r-rollback"], "r-rollback"); move(0, "Rolled back in one move. The registry keeps a record of every label change.") } });
  draw(); readout.textContent = "champion → v1";
  status.textContent = "The fraud app asks the registry for mizan-fraud@champion and gets version 1 (simple-logistic, PR-AUC 0.384).";
}

/* ---- Fig 3 · shadow and canary ---- */
{
  const P = ${JSON.stringify(P3)}, LA = ${LANE_A}, LB = ${LANE_B}, BINS = ${JSON.stringify(BINS)}, R = ${BALL}, SH = ${JSON.stringify(SHADOW)};
  const root = document.getElementById("fig-canary"), dyn = root.querySelector('[data-layer="dyn"]'), head = root.querySelector('[data-layer="head"]'), wire = root.querySelector('[data-layer="wire"]');
  const readout = root.querySelector("[data-readout]"), status = document.getElementById("c-status"), shareR = document.getElementById("c-share"), shareL = document.getElementById("c-sharel");
  const SHARES = [0.05, 0.25, 0.5, 1], N = 20, flapRing = ${flapRing.toString()};
  let mode = "shadow", share = 0.05, stop = () => {}, flap = -0.62;
  const binFronts = BINS.map(b => ({ d: Math.max(depthOf([b.x, b.y + 34, 0], P), depthOf([b.x + 46, b.y + 34, 0], P), depthOf([b.x + 46, b.y, 0], P)), s: solidSvg(slabOf({ x: b.x, y: b.y + 31.6, w: 46, d: 2.4, r: 0.8 }, 2, 10, P, 2), { tone: "mid" }) + solidSvg(slabOf({ x: b.x + 43.6, y: b.y, w: 2.4, d: 34, r: 0.8 }, 2, 10, P, 2), { tone: "mid" }) }));
  const gantryFront = { d: depthOf([54, -12, 0], P), s: (() => { let s = solidSvg(cylinder(54, -12, 5.2, 0, 2.4, P, 24, 0.4), { tone: "mid" }) + solidSvg(cylinder(54, -12, 2.6, 2.4, 31.6, P, 20), { tone: "mid", crease: "none" }); return s })() };
  const toNew = i => Math.floor((i + 1) * share + 0.5) > Math.floor(i * share + 0.5);   // exactly share × N picks, spread evenly
  const pathOfBall = lane => { const y = lane ? LB : LA, b = BINS[lane ? 1 : 0]; return [[-128, 0], [-36, 0], [-2, y], [112, y], [b.x + 23, b.y + 17]] };
  const at = (pts, q) => { const seg = []; let tot = 0; for (let i = 1; i < pts.length; i++){ const l = Math.hypot(pts[i][0] - pts[i-1][0], pts[i][1] - pts[i-1][1]); seg.push(l); tot += l } let d = q * tot; for (let i = 0; i < seg.length; i++){ if (d <= seg[i] || i === seg.length - 1){ const t = Math.min(1, d / seg[i]); return [lerp(pts[i][0], pts[i+1][0], t), lerp(pts[i][1], pts[i+1][1], t)] } d -= seg[i] } };
  const slot = (lane, n) => { const b = BINS[lane ? 1 : 0]; return [b.x + 8 + (n % 5) * 7.6, b.y + 7 + Math.floor(n / 5) % 4 * 6.2] };
  function headSvg(on){
    let s = solidSvg(slabOf({ x: 48, y: -40, w: 12, d: 12, r: 1.5 }, 26, 8, P, 3, 0.4), { tone: "mid" });
    s += solidSvg(cylinder(54, -34, 3.2, 23.6, 2.4, P, 20, 0.4), on ? { tone: "hi", className: "gold" } : { tone: "mid" });
    return s;
  }
  function frame(t){ // t in seconds since the run began
    const items = [...binFronts, gantryFront], inBin = [0, 0]; let reading = false;
    for (let i = 0; i < N; i++){
      const lane = mode === "canary" && toNew(i) ? 1 : 0, start = i * 0.17, q = (t - start) / 1.7;
      if (q < 0) continue;
      let x, y, z = 5;
      if (q >= 1){ [x, y] = slot(lane, inBin[lane]++); z = 2 }
      else { [x, y] = at(pathOfBall(lane), q); if (mode === "shadow" && Math.abs(x - 54) < 7 && y < -20) reading = true }
      items.push({ d: depthOf([x, y, z], P), s: useAt("cb-" + (lane ? "g" : "b"), P, x, y, z) });
    }
    const next = Array.from({ length: N }, (_, i) => i).find(i => t < i * 0.17 + 0.9);
    const target = next === undefined ? flap : (mode === "canary" && toNew(next) ? 0.62 : -0.62);
    flap += (target - flap) * 0.25;
    items.push({ d: depthOf([-24, 0, 0], P) + 0.01, s: solidSvg(extrude(flapRing(flap), 5, 10, P), { tone: "hi", lit: true }) + solidSvg(cylinder(-34, 0, 3, 5, 12, P, 20, 0.4), { tone: "mid" }) });
    items.sort((a, b) => a.d - b.d);
    dyn.innerHTML = items.map(it => it.s).join("");
    head.innerHTML = headSvg(reading);
  }
  function run(){
    stop(); const total = (N - 1) * 0.17 + 1.75;
    const nNew = mode === "canary" ? Array.from({ length: N }, (_, i) => i).filter(toNew).length : 0;
    readout.textContent = mode === "shadow" ? "shadow · old model decides " + N + " of " + N : "canary " + Math.round(share * 100) + "% · new model decides " + nNew + " of " + N;
    status.textContent = mode === "shadow"
      ? "Shadow: every payment goes down the old model's lane and the old model decides. The reader over that lane asks the new model too and only writes its answer down. In Demo 08 the two disagreed on " + SH.disagree + " of " + SH.of.toLocaleString("en-US") + " payments; the team checks those before switching."
      : "Canary: the flap sends about " + Math.round(share * 100) + "% of payments to the new model, which decides them for real (" + nNew + " of these " + N + "). In Demo 08 a 5% canary gave the new model " + SH.canary + " of " + SH.of.toLocaleString("en-US") + " payments. If its results look wrong, the flap goes back.";
    stop = animate(total * 1000, q => frame(q * total), () => frame(total + 1));
  }
  ["c-shadow", "c-canary"].forEach(id => document.getElementById(id).addEventListener("click", () => { mode = id === "c-shadow" ? "shadow" : "canary"; press(["c-shadow", "c-canary"], id); shareR.disabled = mode !== "canary"; shareL.style.opacity = mode === "canary" ? 1 : .45; run() }));
  shareR.addEventListener("input", () => { share = SHARES[+shareR.value]; document.getElementById("c-sharev").textContent = Math.round(share * 100) + "%"; if (mode === "canary") run() });
  document.getElementById("c-run").addEventListener("click", run);
  const a = iso([54, -59, 34], P), b = iso([40, -62, 18], P); wire.innerHTML = wireSvg(a, b, { via: [iso([51, -60, 24], P), iso([46, -62, 18.2], P)], tone: "mid", size: 1.2 });
  frame(99); run();
}

/* ---- Fig 4 · drift station ---- */
{
  const P = ${JSON.stringify(P4)}, D = ${JSON.stringify(DATA.drift)}, DIAL = ${JSON.stringify(DIAL)}, DIAL_TOP = ${DIAL_TOP}, LAG = 4;
  const root = document.getElementById("fig-drift"), rolls = root.querySelector('[data-layer="rolls"]'), needle = root.querySelector('[data-part="psi-needle"]');
  const hub = root.querySelector('[data-layer="hub"]'), track = root.querySelector('[data-layer="catch"]'), readout = root.querySelector("[data-readout]");
  const status = document.getElementById("f-status"), weekR = document.getElementById("f-week");
  const psiAngle = ${psiAngle.toString()};
  const NAMES = { channel: ["Tap", "Chip", "Online", "ATM", "Wallet"], amount: null };
  let feature = "channel", week = 0, shown = null, catchX = -146 + 192 * D.catch_before, stop = () => {};
  const psi = (e, a) => e.reduce((s, ei, i) => { const p = Math.max(ei, 1e-4), q = Math.max(a[i], 1e-4); return s + (q - p) * Math.log(q / p) }, 0);
  const liveOf = () => week === 0 ? D[feature].sep : D[feature].weeks[week - 1];
  function roll(x, y, r, h, cls){
    let s = solidSvg(cylinder(x, y, r + 1.6, 3, 1.4, P, 28, 0.3), { tone: "lo" });
    if (h > 0.3){ s += solidSvg(cylinder(x, y, r, 4.4, h, P, 28, 0.4), { tone: "hi", className: cls });
      let seams = ""; for (let z = 4.4 + 10; z < 4.4 + h - 1; z += 10) seams += sideArc(x, y, r, z, P, 20); if (seams) s += lineSvg(seams, { tone: "faint", className: "seam" }) }
    return s;
  }
  function draw(train, live, names){
    const n = train.length, gap = 196 / n, r = Math.min(8.5, gap * 0.27), items = [];
    for (let i = 0; i < n; i++){
      const x = -148 + gap * (i + 0.5);
      items.push({ d: depthOf([x, -22, 0], P), s: roll(x, -22, r, train[i] * 200, "grey") });
      items.push({ d: depthOf([x, 4, 0], P), s: roll(x, 4, r, live[i] * 200, "blue") });
      if (names) items.push({ d: depthOf([x, 16, 0], P), s: faceTextSvg(topMatrix([x, 18.4], 3, P, "x"), names[i], { size: 3.8, anchor: "middle", tone: "hi" }) });
    }
    if (!names) items.push({ d: depthOf([-148, 16, 0], P), s: faceTextSvg(topMatrix([-146, 18], 3, P, "x"), "smallest ←", { size: 3, tone: "mid" }) + faceTextSvg(topMatrix([46, 18], 3, P, "x"), "→ largest", { size: 3, anchor: "end", tone: "mid" }) });
    items.sort((a, b) => a.d - b.d); rolls.innerHTML = items.map(i => i.s).join("");
  }
  function setNeedle(v){
    const a = psiAngle(v), [x, y] = DIAL;
    needle.setAttribute("d", lineOnTop([x - Math.sin(a) * 4, y + Math.cos(a) * 4], [x + Math.sin(a) * 22, y - Math.cos(a) * 22], DIAL_TOP + 0.2, P));
    hub.innerHTML = solidSvg(cylinder(x, y, 2.8, DIAL_TOP, 1.4, P, 20, 0.3), { tone: "mid" });
  }
  function drawCatch(known){
    const x = catchX, cls = known ? "blue" : "glass";
    let s = solidSvg(slabOf({ x: x - 6, y: 30.6, w: 12, d: 12.8, r: 1.5 }, 3, 5, P, 3, 0.5), { tone: "hi", className: cls });
    s += lineSvg(lineOnTop([x, 31.2], [x, 42.8], 8.02, P), { tone: known ? "lit" : "mid" });
    track.innerHTML = s;
  }
  function update(animateIt){
    const train = D[feature].train, live = liveOf(), names = NAMES[feature], v = psi(train, live);
    const knownWeek = week - LAG, known = week === 0 || knownWeek >= 1, rate = week === 0 ? D.catch_before : known ? D.catch_weeks[knownWeek - 1] : null;
    const targetX = -146 + 192 * (rate === null ? D.catch_before : rate);   // until new answers arrive, the gauge still shows the old confirmed value
    stop();
    const from = shown || train.map(() => 0), fromX = catchX, fromV = update.v || 0;
    stop = animate(animateIt ? 700 : 0, q => { draw(train, from.length === live.length ? from.map((f, i) => lerp(f, live[i], q)) : live, names); setNeedle(lerp(fromV, v, q)); catchX = lerp(fromX, targetX, q); drawCatch(rate !== null) },
      () => { shown = live; update.v = v });
    const when = week === 0 ? "September (still training-time data)" : "week " + week + " of live traffic";
    readout.textContent = (feature === "channel" ? "channel" : "amount") + " · PSI " + v.toFixed(2) + " · " + (week === 0 ? "Sep" : "week " + week);
    const level = v < 0.1 ? "stable" : v < 0.25 ? "moderate shift, keep watching" : "major shift";
    const catchText = week === 0 ? "Catch rate on recent confirmed fraud: " + pct(D.catch_before) + "."
      : known ? "Confirmed answers have now arrived for week " + knownWeek + ": the model caught " + pct(rate) + " of fraud, against " + pct(D.catch_before) + " before go-live. Concept drift is confirmed."
      : "The catch-rate gauge (grey) still shows " + pct(D.catch_before) + " from before go-live: fraud is confirmed weeks later through chargebacks, so it can't update until week " + (LAG + 1) + ".";
    status.textContent = when + ". " + (feature === "channel" ? "Payment channel" : "Payment amount") + " PSI " + v.toFixed(2) + ": " + level + ". " + catchText;
  }
  ["f-channel", "f-amount"].forEach(id => document.getElementById(id).addEventListener("click", () => { feature = id === "f-channel" ? "channel" : "amount"; press(["f-channel", "f-amount"], id); shown = null; update(true) }));
  weekR.addEventListener("input", () => { week = +weekR.value; document.getElementById("f-weekv").textContent = week === 0 ? "Sep" : "week " + week; update(true) });
  update(false);
}

/* ---- Fig 5 · key duplicator ---- */
{
  const P = ${JSON.stringify(P5)}, COPY = ${JSON.stringify(COPY)}, TEETH = ${JSON.stringify(TEETH)}, X0 = ${X0}, X1 = ${X1}, OE = ${ORIG_EDGE}, CE = ${COPY_EDGE}, STOCK = ${STOCK};
  const profile = ${profile.toString()};
  const keyRing = ${keyRing.toString()};
  const root = document.getElementById("fig-copy"), back = root.querySelector('[data-layer="back"]'), copyL = root.querySelector('[data-layer="copy"]'), front = root.querySelector('[data-layer="front"]');
  const readout = root.querySelector("[data-readout]"), status = document.getElementById("k-status");
  let pick = 0, stop = () => {};
  function copyAt(probes, upto){
    const xs = Array.from({ length: probes }, (_, i) => X0 + (X1 - X0) * i / (probes - 1)), ys = xs.map(profile);
    const est = x => { if (x > upto) return STOCK; let i = xs.findIndex(v => v >= x); if (i <= 0) return ys[0]; const t = (x - xs[i-1]) / (xs[i] - xs[i-1]); return lerp(ys[i-1], ys[i], t) };
    return { xs, ys, est };
  }
  function draw(cx, probes){
    const c = copyAt(probes, cx), z = 10.4;
    back.innerHTML = solidSvg(cylinder(cx, -59, 5, 4, 2.4, P, 24, 0.4), { tone: "mid" }) + solidSvg(cylinder(cx, -59, 2.8, 6.4, 33, P, 20), { tone: "mid", crease: "none" });
    let s = solidSvg(extrude(keyRing(CE, c.est), 8, 2.4, P, { convex: false }), { tone: "hi", className: "keyblank" });
    s += lineSvg(lineOnTop([X0 + 2, CE - 9], [X1, CE - 9], 10.42, P), { tone: "faint" });
    const done = c.xs.filter(x => x <= cx + 0.01);
    s += dotsSvg(done.map(x => iso([x, OE + profile(x) + 0.2, z + 0.05], P)), { size: 1.1, tone: "hi" });
    copyL.innerHTML = s;
    const sy = OE + profile(cx) + 2.2, cy = CE + c.est(cx) + 3.6;
    let f = solidSvg(slabOf({ x: cx - 5, y: -64, w: 10, d: 128, r: 1.6 }, 39, 5, P, 3, 0.5), { tone: "mid" });
    f += solidSvg(cylinder(cx, sy, 1.3, 11.2, 27.8, P, 14), { tone: "hi", lit: true, crease: "none" }) + solidSvg(cylinder(cx, sy, 2.2, 10.6, 1.4, P, 16, 0.3), { tone: "hi", lit: true });
    f += solidSvg(cylinder(cx, cy, 1.8, 15, 24, P, 14), { tone: "mid", crease: "none" }) + solidSvg(cylinder(cx, cy, 4.6, 10.4, 4.6, P, 24, 0.4), { tone: "hi", className: "gold" }) + lineSvg(knurl(cx, cy, 4.6, 10.6, 14.8, 18, P, 0.2), { tone: "lo" });
    f += solidSvg(cylinder(cx, 59, 5, 4, 2.4, P, 24, 0.4), { tone: "mid" }) + solidSvg(cylinder(cx, 59, 2.8, 6.4, 33, P, 20), { tone: "mid", crease: "none" });
    front.innerHTML = f;
  }
  function go(i){
    stop(); pick = i; press(["k0", "k1", "k2"], "k" + i); const c = COPY[i];
    readout.textContent = c.asked.toLocaleString("en-US") + " questions · copy matches " + Math.round(c.agree * 100) + "%";
    status.textContent = "Touching the original at " + c.probes + " points…";
    stop = animate(2600, q => draw(lerp(X0 - 6, X1 + 4, q), c.probes), () => {
      status.textContent = "The stylus could only touch the original at " + c.probes + " points, so the cutter joins those points with straight cuts. In Demo 13, an attacker allowed " + c.asked.toLocaleString("en-US") + " questions built a copy that agrees on " + Math.round(c.agree * 100) + "% of the payments the bank's model would hold." + (i === 0 ? " A rate limit keeps the copy this rough." : i === 2 ? " With no limit, the copy is almost as good as the original." : "");
    });
  }
  ["k0", "k1", "k2"].forEach((id, i) => document.getElementById(id).addEventListener("click", () => go(i)));
  draw(X1 + 4, COPY[0].probes); go(0);
}

/* ---- Fig 6 · fairness lift posts ---- */
{
  const P = ${JSON.stringify(P6)}, F = ${JSON.stringify(DATA.fair)}, GX = ${JSON.stringify(GX)}, NICE = ${JSON.stringify(NICE)};
  const root = document.getElementById("fig-fair"), bar = root.querySelector('[data-layer="bar"]'), posts = root.querySelector('[data-layer="posts"]');
  const readout = root.querySelector("[data-readout]"), status = document.getElementById("q-status"), sizeR = document.getElementById("q-size"), table = document.getElementById("q-table");
  let mode = "offer", size = 1, shown = null, stop = () => {};
  const values = () => (mode === "offer" ? F.offer : F.leavers_offered)[size];
  const scale = () => 96 / Math.max(...(mode === "offer" ? F.offer : F.leavers_offered).flat());
  function draw(v, k){
    const top = Math.max(...v), barZ = 9 + 0.8 * top * k;
    bar.innerHTML = [-150, 150].map(x => solidSvg(slabOf({ x: x - 6, y: -28, w: 12, d: 12, r: 2 }, barZ - 3, 8, P, 3, 0.4), { tone: "mid" })).join("")
      + solidSvg(slabOf({ x: -146, y: -25, w: 292, d: 6, r: 1.5 }, barZ - 1, 3, P, 3, 0.4), { tone: "hi", lit: true });
    let s = "";
    GX.forEach((x, i) => {
      const h = Math.max(0.5, v[i] * k), low = v[i] / top < 0.8;
      s += solidSvg(cylinder(x, 0, 2.6, 9, h, P, 18), { tone: "hi", crease: "none" });
      s += solidSvg(cylinder(x, 0, 7.6, 9 + h, 2.6, P, 32, 0.5), { tone: "hi", className: low ? "rust" : "blue" });
    });
    posts.innerHTML = s;
  }
  function update(animateIt){
    const v = values(), k = scale(), top = Math.max(...v), from = shown || v; stop();
    stop = animate(animateIt ? 650 : 0, q => draw(v.map((x, i) => lerp(from[i], x, q)), k), () => { shown = v });
    const flagged = F.groups.filter((g, i) => v[i] / top < 0.8).map(g => NICE[g] || g);
    readout.textContent = "top " + F.sizes[size] + "% · " + flagged.length + (flagged.length === 1 ? " group" : " groups") + " below 0.8";
    status.textContent = (mode === "offer" ? "Share of each group offered the deal when the campaign takes the top " + F.sizes[size] + "% of churn scores. "
      : "Of the customers who really left within 6 months, the share in each group the campaign offered the deal to (top " + F.sizes[size] + "%). ")
      + (flagged.length ? flagged.join(" and ") + (flagged.length === 1 ? " sits" : " sit") + " below the bar (less than 0.8 of the highest group): flag for review, not an automatic block." : "Every group is at or above the bar.");
    table.innerHTML = "<tr><th>Group</th><th>People</th><th>Leave rate</th><th>" + (mode === "offer" ? "Offered" : "Leavers offered") + "</th><th>vs highest</th></tr>" + F.groups.map((g, i) => "<tr" + (v[i] / top < 0.8 ? ' class="flag"' : "") + "><td>" + (NICE[g] || g) + "</td><td>" + F.people[i].toLocaleString("en-US") + "</td><td>" + pct(F.leave_rate[i]) + "</td><td>" + pct(v[i]) + "</td><td>" + (v[i] / top).toFixed(2) + "</td></tr>").join("");
  }
  ["q-offer", "q-leavers"].forEach(id => document.getElementById(id).addEventListener("click", () => { mode = id === "q-offer" ? "offer" : "leavers"; press(["q-offer", "q-leavers"], id); shown = null; update(true) }));
  sizeR.addEventListener("input", () => { size = +sizeR.value; document.getElementById("q-sizev").textContent = F.sizes[size] + "%"; update(true) });
  update(false);
}
`;

/* ================= Figures in their cards ================= */
const fig = (id, plate, controls) => `<div id="${id}">${plate}${controls}</div>`;
const keysBlueRust = [{ mark: "blue", label: "Passed / caught" }, { mark: "red", label: "Rejected / flagged" }];
const fig1 = k.plateHtml({ fig: "Fig 1", title: "Request checker", hint: "Send a request below", keys: [{ mark: "blue", label: "Check passed" }, { mark: "red", label: "Check failed: rejected with 422" }, { mark: "lit", label: "Needle: times the model ran" }],
  caption: "A token is one request to the fraud API. Three lamps on the gate are the three rules in the request contract: amount above 0, distance given and not negative, age from 18 to 100. Only tokens that pass all three reach the model drum.",
  body: `<div class="iso-stage">${door}</div>` });
const fig2 = k.plateHtml({ fig: "Fig 2", title: "Champion label", hint: "Promote or roll back below", keys: [{ mark: "lit", label: "The champion pointer: the one thing that moves" }],
  caption: "Each cartridge is a saved model version in the registry; the third dock waits for the next one. The fraud app is wired to the carriage, not to a cartridge, so it always gets whatever the champion pointer touches. Versions and scores are from Demo 07.",
  body: `<div class="iso-stage">${registry}</div>` });
const fig3 = k.plateHtml({ fig: "Fig 3", title: "Shadow and canary", hint: "Pick a mode below", keys: [{ mark: "blue", label: "Decided by the old model" }, { mark: "gold", label: "Decided by the new model" }, { mark: "lit", label: "Flap" }],
  caption: "Twenty payments leave the hopper. The flap at the junction chooses the lane, and the lane decides which model's answer the bank acts on. Counts for this run are shown above; the real-traffic counts are from Demo 08.",
  body: `<div class="iso-stage">${sorter}</div>` });
const fig4 = k.plateHtml({ fig: "Fig 4", title: "Drift station", hint: "Move through the weeks below", keys: [{ mark: "grey", label: "Training months (Apr–Sep)" }, { mark: "blue", label: "The week being checked" }, { mark: "lit", label: "Needle; catch rate before go-live" }],
  caption: "Each pair of coin rolls is one bin: how many payments fall in it, as a share (one band = 5%). The dial compares the two rows with the Population Stability Index. The front track shows the share of real fraud the model caught, which is only known weeks later. Real course data: 1.5 million training payments, 400,000 live ones.",
  body: `<div class="iso-stage">${drift}</div>` });
const fig5 = k.plateHtml({ fig: "Fig 5", title: "Copying a model", hint: "Choose how many questions below", keys: [{ mark: "lit", label: "Stylus and the points it touched" }, { mark: "gold", label: "Cutter" }],
  caption: "The bank's model is the original key at the back: only the bank has it. An attacker can't see inside, but every answer the API gives is one touch of the stylus. The copy at the front is cut from those touches. Agreement figures are from Demo 13.",
  body: `<div class="iso-stage">${copier}</div>` });
const fig6 = k.plateHtml({ fig: "Fig 6", title: "Fair share", hint: "Change the campaign below", keys: [{ mark: "blue", label: "At or above the bar" }, { mark: "red", label: "Below 0.8 of the highest: review" }, { mark: "lit", label: "Gauge bar at 80% of the tallest" }],
  caption: "One lift post per nationality group in the churn test set (50,000 customers). Each rises to the share of that group the retention campaign would contact. The gauge bar always sits at 80% of the tallest post: the four-fifths rule. Real Day 3 churn scores.",
  body: `<div class="iso-stage">${fair}</div>` });

/* ================= Page ================= */
const tone = (name, base, top, s0, s1, s2, s3, edge) => `.${name}>.iso-fill{fill:${base}}.${name}>.iso-top{fill:${top};stroke:${top}}.${name}>.iso-shade[data-shade="0"]{fill:${s0};stroke:${s0}}.${name}>.iso-shade[data-shade="1"]{fill:${s1};stroke:${s1}}.${name}>.iso-shade[data-shade="2"]{fill:${s2};stroke:${s2}}.${name}>.iso-shade[data-shade="3"]{fill:${s3};stroke:${s3}}.${name}>.iso-edge{stroke:${edge}}`;
const PAGE_CSS = `
body{margin:0}
.iso[data-theme="light"],body.iso[data-theme="light"]{--anatomy-muted:#5c5c61}
.wrap{max-width:1200px;margin:0 auto;padding:clamp(24px,4vw,56px) max(4vw,16px)}
header h1{font-size:clamp(30px,4vw,46px);line-height:1.05;margin:0 0 12px;color:var(--anatomy-strong);text-wrap:balance}
header p{font-size:17px;max-width:70ch;margin:0 0 10px;color:var(--anatomy-text)}
.brand{font-size:13px;color:var(--anatomy-muted);margin:0 0 8px}
nav.toc{display:flex;gap:8px;overflow-x:auto;margin-top:16px}nav.toc a{flex:none;color:var(--anatomy-strong);text-decoration:none;border:1px solid var(--anatomy-faint);background:var(--anatomy-card);border-radius:999px;padding:8px 14px;font-size:15px}
section.topic{display:grid;grid-template-columns:minmax(0,4fr) minmax(0,7fr);gap:clamp(20px,3vw,44px);align-items:start;padding:clamp(28px,4vw,52px) 0;border-top:1px solid var(--anatomy-faint)}
@media(max-width:900px){section.topic{grid-template-columns:minmax(0,1fr)}}
.topic h2{font-size:clamp(22px,2.4vw,30px);line-height:1.15;margin:0 0 10px;color:var(--anatomy-strong);text-wrap:balance}
.topic p,.steps{font-size:16px;line-height:1.6;max-width:60ch;margin:0 0 12px;color:var(--anatomy-text)}
.steps{padding-left:20px}.steps li{margin:4px 0}
.slide-tag{font-size:13px;color:var(--anatomy-muted);margin:0 0 6px}
.term,.ask,.bank{border:1px solid var(--anatomy-faint);border-radius:10px;padding:12px 14px;margin:14px 0;font-size:15px;color:var(--anatomy-text)}
.ask{border-style:dashed;border-color:#c8963e}.bank{background:var(--anatomy-card)}
.term>b:first-child,.ask>b:first-child,.bank>b:first-child{display:block;margin-bottom:2px}.term b,.ask b,.bank b{color:var(--anatomy-strong)}
.ask details{margin-top:6px}.ask summary{cursor:pointer;color:var(--anatomy-muted)}
.ctrl{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:14px}
.ctrl label{display:grid;gap:2px;flex:1 1 240px;font-size:15px;color:var(--anatomy-strong)}
.ctrl input[type=range]{width:100%;height:44px;accent-color:#244e7a;margin:0}
.ends{display:flex;justify-content:space-between;font-size:13px;color:var(--anatomy-muted)}
button{font:inherit;font-size:15px;min-height:44px;padding:8px 16px;border-radius:8px;border:1px solid var(--anatomy-hi);background:var(--anatomy-card);color:var(--anatomy-strong);cursor:pointer}
button[aria-pressed=true]{background:var(--anatomy-strong);color:var(--anatomy-card)}
button:disabled{opacity:.45;cursor:default}
button:focus-visible,input:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid #c8963e;outline-offset:2px}
.status{min-height:3.2em;font-size:15px;color:var(--anatomy-strong);margin:12px 0 0}
.run{font-size:15px;margin:10px 0 0}.run a{color:#244e7a}
.log{font:13px/1.5 var(--anatomy-mono);color:var(--anatomy-muted);margin:8px 0 0;padding-left:18px;min-height:1.5em}
table.data{border-collapse:collapse;width:100%;font-size:14px;margin-top:12px;font-variant-numeric:tabular-nums}
table.data th,table.data td{text-align:right;padding:5px 8px;border-bottom:1px solid var(--anatomy-faint)}table.data th:first-child,table.data td:first-child{text-align:left}
table.data th{color:var(--anatomy-muted);font-weight:600}table.data tr.flag td{color:#8a3d26;font-weight:600}
.iso-stage svg{width:100%;height:auto;display:block}
.recap{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,210px),1fr));gap:12px;margin:16px 0}
.recap div{background:var(--anatomy-card);border:1px solid var(--anatomy-faint);border-radius:10px;padding:14px 16px}.recap b{display:block;color:var(--anatomy-strong);font-size:17px;margin-bottom:4px}.recap p{margin:0;font-size:15px;color:var(--anatomy-text)}
.q{border:1px solid var(--anatomy-faint);border-radius:10px;padding:14px 16px;margin:12px 0;background:var(--anatomy-card)}.q p{font-weight:600;color:var(--anatomy-strong);margin:0}
.fb{min-height:1.5em;margin:10px 0 0;font-size:15px}.ok{color:#1f7a50}.no{color:#8a3d26}
footer{font-size:14px;color:var(--anatomy-muted);border-top:1px solid var(--anatomy-faint);padding-top:20px}
${tone("blue", "#244e7a", "#5b8fc4", "#173556", "#1f4670", "#2a5888", "#3a6fa6", "#10263f")}
${tone("rust", "#8a3d26", "#cf7a52", "#5e2818", "#7a3520", "#95452b", "#b35d3b", "#3f1a0f")}
${tone("gold", "#a8772a", "#e2b763", "#6e4c14", "#86601d", "#9c7127", "#bb8a39", "#4d3510")}
${tone("grey", "#9a9aa0", "#d9d9dd", "#7c7c82", "#8a8a90", "#a2a2a8", "#b8b8be", "#55555b")}
${tone("glass", "#eef2f6", "#ffffff", "#d7dee6", "#dfe5ec", "#e7ecf1", "#f0f3f7", "#7d8a99")}
${tone("keymetal", "#c9a64a", "#f0d98a", "#8d6f24", "#a7852f", "#bb983d", "#d6b55b", "#5a4512")}
${tone("keyblank", "#b9bcc2", "#eceef1", "#8b8f96", "#9da1a8", "#b0b4ba", "#c7cad0", "#55585e")}
.belt>.iso-top{fill:#5a5f69}.belt>.iso-fill{fill:#4a4f58}.belt>.iso-shade{fill:#3c4048}
.zone{stroke:none}.zone.ok{fill:#6fae8c}.zone.watch{fill:#e2b763}.zone.alert{fill:#cf7a52}
.iso-swatch[data-mark="blue"] path{stroke:#244e7a;stroke-width:3}.iso-swatch[data-mark="red"] path{stroke:#8a3d26;stroke-width:3}
.iso-swatch[data-mark="gold"] path{stroke:#a8772a;stroke-width:3}.iso-swatch[data-mark="grey"] path{stroke:#9a9aa0;stroke-width:3}
`;

const run = (folder, n, what) => `<p class="run">Run it in Python: <a href="${folder}/demo_guide.html">Demo ${n} · ${what}</a></p>`;
const body = `<div class="wrap">
<header>
 <p class="brand">Horizon Gulf Bank · Project MIZAN · Day 5 · Pictures for the trainer transcript</p>
 <h1>Day 5 in six machines: ship it, guard it, watch it</h1>
 <p>Yesterday the models were built. Today they go to work at the bank. Each machine below is one idea from the Day 5 slides, built so you can see it working. Press the buttons. Every number comes from the course data or from the Basic Demo named under the figure.</p>
 <nav class="toc" aria-label="Sections"><a href="#door">Slide 5 · Request checks</a><a href="#registry">Slide 7 · Champion label</a><a href="#canary">Slide 8 · Shadow and canary</a><a href="#drift">Slides 11–12 · Drift</a><a href="#copy">Slide 13 · Copying a model</a><a href="#fair">Slide 14 · Fairness</a><a href="#check">Quick check</a></nav>
</header>

<section class="topic" id="door"><div>
  <p class="slide-tag">Slide 5 · Models as services</p>
  <h2>Check every request at the door, before the model sees it</h2>
  <p>The fraud model now sits behind an API: a door that other systems knock on. Each knock carries a payment. The door has a written contract: what a valid request must look like.</p>
  <ol class="steps"><li>Press <b>Good request</b>. All three lamps go blue and the model drum answers.</li><li>Press <b>Age −5</b>, <b>Amount "lots"</b> and <b>Distance missing</b>. Each fails one lamp and drops into the 422 tray.</li><li>Watch the needle: it only moves when the model actually runs.</li></ol>
  <div class="term"><b>Name the idea</b><b>Input validation</b> means checking every request against a <b>schema</b> (the contract) before scoring it. A failed check returns <b>HTTP 422</b>. It protects reliability (no nonsense in) and security (no strange inputs reaching the model).</div>
  <div class="bank"><b>At the bank</b>The card system calls the fraud API about a million times a day. A bug upstream that sends age −5 must be stopped and logged, not scored.</div>
  <div class="ask"><b>Ask the room</b>A request arrives with age = −5. Where should it be stopped?<details><summary>Answer</summary>At the door: the schema check rejects it with 422 and the model never runs.</details></div>
  ${run("05_model_behind_a_door", "05", "Model behind a door")}
 </div>
 ${fig("fig-door", fig1, `<div class="ctrl" role="group" aria-label="Requests">${DOOR.map(r => `<button id="${r.id}">${r.label}</button>`).join("")}<button id="d-reset">Clear counters</button></div><p class="status" id="d-status" aria-live="polite">Press a button to send a request.</p>`)}
</section>

<section class="topic" id="registry"><div>
  <p class="slide-tag">Slide 7 · MLOps and the model registry</p>
  <h2>The app asks for "the champion", never for a file</h2>
  <p>Every trained model is saved in the registry as a numbered version, like cartridges in a rack. The fraud app is wired to one movable label, <b>champion</b>.</p>
  <ol class="steps"><li>Press <b>Promote v2</b>. The carriage slides; the cable goes with it.</li><li>Press <b>Roll back to v1</b>. One move, no new code, no copied files.</li><li>The log under the figure is the audit trail.</li></ol>
  <div class="term"><b>Name the idea</b>A <b>model registry</b> stores versions with their scores and history. An <b>alias</b> such as <code>@champion</code> points at one version. Promotion and rollback are label moves, which makes them fast and auditable.</div>
  <div class="ask"><b>Ask the room</b>Why use a label instead of a file path?<details><summary>Answer</summary>Switching or rolling back becomes one recorded registry change, with no redeploy and no risk of loading the wrong file.</details></div>
  ${run("07_registry_and_champion_label", "07", "Registry and champion label")}
 </div>
 ${fig("fig-registry", fig2, `<div class="ctrl" role="group" aria-label="Champion"><button id="r-promote" aria-pressed="false">Promote v2</button><button id="r-rollback" aria-pressed="true">Roll back to v1</button></div><p class="status" id="r-status" aria-live="polite"></p><ol class="log" id="r-log" aria-label="Label changes"></ol>`)}
</section>

<section class="topic" id="canary"><div>
  <p class="slide-tag">Slide 8 · CI/CD for ML</p>
  <h2>Try the new model safely: shadow first, then canary</h2>
  <p>A new model has passed the quality gate. Before it decides for every customer, the bank tries it on real traffic in two steps.</p>
  <ol class="steps"><li><b>Shadow</b>: every payment still goes to the old model. The new model only watches and writes down what it would have said.</li><li><b>Canary</b>: the flap sends a small share of payments to the new model, which now decides them for real. Slide the share up as confidence grows.</li></ol>
  <div class="term"><b>Name the idea</b><b>Shadow mode</b>: the new model scores but does not act. <b>Canary release</b>: the new model acts for a small share of traffic. Both come after the <b>quality gate</b>, a set of checks written as code whose result is saved as evidence.</div>
  <div class="ask"><b>Ask the room</b>Which step can never hurt a customer, and why?<details><summary>Answer</summary>Shadow: the old model still makes every decision; the new model's answers are only recorded.</details></div>
  ${run("08_quality_gate_shadow_canary", "08", "Quality gate, shadow and canary")}
 </div>
 ${fig("fig-canary", fig3, `<div class="ctrl" role="group" aria-label="Mode"><button id="c-shadow" aria-pressed="true">Shadow</button><button id="c-canary" aria-pressed="false">Canary</button><button id="c-run">Run 20 payments again</button></div><div class="ctrl"><label id="c-sharel" style="opacity:.45"><span>Canary share: <output id="c-sharev">5%</output></span><input id="c-share" type="range" min="0" max="3" step="1" value="0" disabled><span class="ends"><span>5%</span><span>100%</span></span></label></div><p class="status" id="c-status" aria-live="polite"></p>`)}
</section>

<section class="topic" id="drift"><div>
  <p class="slide-tag">Slides 11–12 · Monitoring, data drift and concept drift</p>
  <h2>Two kinds of drift, and why one alarm rings weeks later</h2>
  <p>On 1 October a new wallet app launched. Here are the bank's real card payments before and after.</p>
  <ol class="steps"><li>With <b>Channel</b> chosen, slide from <b>Sep</b> to <b>week 1</b>. The front rolls change at once and the dial jumps into red: <b>data drift</b>, the inputs look different.</li><li>Press <b>Amount</b>. Those rolls barely move: not every input drifts.</li><li>Keep sliding to <b>week 5</b>. Only now do confirmed fraud answers arrive, and the front carriage shows the model catching less fraud: <b>concept drift</b>. Scammers now use the customer's own phone, so fraud looks like a normal payment.</li></ol>
  <div class="term"><b>Name the idea</b><b>Data drift</b>: the inputs change (P(X)). <b>Concept drift</b>: the same inputs now mean something different (P(y | X)). <b>PSI</b> rule of thumb: below 0.1 stable, 0.1–0.25 moderate, above 0.25 major. Drift checks are <b>leading</b> signals; catch rate is <b>lagging</b> because labels arrive late.</div>
  <div class="ask"><b>Ask the room</b>PSI on every input is near 0, but fraud losses double. Which drift is it?<details><summary>Answer</summary>Concept drift: the link between the inputs and fraud changed, not the inputs themselves.</details></div>
  ${run("11_five_layer_monitor", "11", "Five-layer monitor")} ${run("12_data_drift_or_concept_drift", "12", "Data drift or concept drift")}
 </div>
 ${fig("fig-drift", fig4, `<div class="ctrl" role="group" aria-label="Input"><button id="f-channel" aria-pressed="true">Channel</button><button id="f-amount" aria-pressed="false">Amount</button></div><div class="ctrl"><label><span>Live traffic: <output id="f-weekv">Sep</output></span><input id="f-week" type="range" min="0" max="8" step="1" value="0"><span class="ends"><span>September</span><span>week 8 (late Nov)</span></span></label></div><p class="status" id="f-status" aria-live="polite"></p>`)}
</section>

<section class="topic" id="copy"><div>
  <p class="slide-tag">Slide 13 · Securing ML systems</p>
  <h2>Every answer leaks a little: copying a model through its API</h2>
  <p>An attacker can't download the bank's model. But they can send payments to the API and read the risk score that comes back. Each answer is one touch of the stylus on the original key.</p>
  <ol class="steps"><li>Press <b>100 questions</b>: a few touches, a rough copy.</li><li>Press <b>50,000 questions</b>: so many touches that the copy nearly matches.</li></ol>
  <div class="term"><b>Name the idea</b><b>Model extraction</b>: rebuilding a model from its answers. Defences: <b>rate limits</b>, monitoring for unusual query patterns, and returning a decision rather than an exact probability. Also on slide 13: <b>evasion</b> (tweaking an input to slip past) and <b>poisoning</b> (corrupting training labels). Demo 13 shows all three.</div>
  <div class="ask"><b>Ask the room</b>Why rate-limit a scoring API that returns probabilities?<details><summary>Answer</summary>Unlimited questions let an attacker copy the model or map exactly where its line is, then slip under it.</details></div>
  ${run("13_three_attacks_on_a_model", "13", "Three attacks on a model")}
 </div>
 ${fig("fig-copy", fig5, `<div class="ctrl" role="group" aria-label="Questions allowed">${COPY.map((c, i) => `<button id="k${i}" aria-pressed="${i === 0}">${c.asked.toLocaleString("en-US")} questions</button>`).join("")}</div><p class="status" id="k-status" aria-live="polite"></p>`)}
</section>

<section class="topic" id="fair"><div>
  <p class="slide-tag">Slide 14 · Responsible AI and governance</p>
  <h2>Fair share: the four-fifths check on the churn campaign</h2>
  <p>The bank will offer a retention deal to customers the churn model scores highest. Is any group left out?</p>
  <ol class="steps"><li>Read the posts: each is the share of a group that gets the offer. Rust caps sit below the gauge bar.</li><li>Press <b>Of real leavers</b>: among customers who really left, did each group get the offer? This is fairer to judge by.</li><li>Change the campaign size and watch which groups cross the bar.</li></ol>
  <div class="term"><b>Name the idea</b><b>Disparate impact ratio</b> = a group's selection rate ÷ the highest group's. Below 0.8 (the <b>four-fifths rule</b>) is a flag for review, not a verdict. <b>Equal opportunity</b> compares the share of real leavers each group catches. Add <b>reason codes</b> so each decision can be explained, and record it all in a <b>model card</b>.</div>
  <div class="ask"><b>Ask the room</b>Emirati customers score 0.61. Block the campaign automatically?<details><summary>Answer</summary>No. It's a screening flag. Emirati customers really do leave less often (10.8% vs about 12%), so check the outcome view and the business reason, then record the decision.</details></div>
  ${run("14_fairness_and_reasons", "14", "Fairness and reason codes")}
 </div>
 ${fig("fig-fair", fig6, `<div class="ctrl" role="group" aria-label="Measure"><button id="q-offer" aria-pressed="true">Offer rate</button><button id="q-leavers" aria-pressed="false">Of real leavers</button></div><div class="ctrl"><label><span>Campaign size: top <output id="q-sizev">10%</output> of churn scores</span><input id="q-size" type="range" min="0" max="5" step="1" value="1"><span class="ends"><span>5%</span><span>30%</span></span></label></div><p class="status" id="q-status" aria-live="polite"></p><table class="data" id="q-table"></table>`)}
</section>

<section id="check" style="border-top:1px solid var(--anatomy-faint);padding:clamp(28px,4vw,52px) 0">
 <h2 style="font-size:clamp(22px,2.4vw,30px);color:var(--anatomy-strong);margin:0">Recap, then check yourself</h2>
 <div class="recap">
  <div><b>Guard the door</b><p>Validate every request against a schema. Bad ones get 422 and never reach the model.</p></div>
  <div><b>Move a label, not files</b><p>The app asks for the champion. Promote and roll back by moving the label.</p></div>
  <div><b>Shadow, then canary</b><p>Watch first, then let the new model decide a small share.</p></div>
  <div><b>Two drifts</b><p>Data drift shows at once on the inputs. Concept drift shows weeks later in results.</p></div>
  <div><b>Answers leak</b><p>Rate-limit and watch the API, or someone can copy the model.</p></div>
  <div><b>Fair share</b><p>Compare groups with the four-fifths check, look at outcomes, then decide and record.</p></div>
 </div>
 <div id="quiz"></div>
</section>

<footer><p>Horizon Gulf Bank and Project MIZAN are fictional; the payments and customers are the course's synthetic data. Back to the <a href="Day5_Trainer_Transcript.html">Day 5 trainer transcript</a>. Rebuild this page with <code>python visual_src/make_data.py</code> then <code>node visual_src/build.mjs</code>.</p></footer>
</div>`;

const QUIZ = `
{
  const QS = ${JSON.stringify([
    { q: "The fraud API receives a request with customer_age = −5. What should happen?", o: ["The model scores it and flags it as risky", "The schema check rejects it with 422 before the model runs", "The request is silently changed to age 18"], a: 1, why: "Input validation stops bad requests at the door, and the model never sees them." },
    { q: "Version 2 is live and complaints rise. What is the fastest safe fix?", o: ["Retrain tonight and redeploy the code", "Move the champion label back to version 1", "Copy the v1 file over the v2 file"], a: 1, why: "Rollback is one recorded label move in the registry." },
    { q: "The new model scores every payment, but the old model still makes every decision. What is this called?", o: ["Canary release", "Shadow mode", "Champion–challenger retraining"], a: 1, why: "In shadow mode the new model only records its answers." },
    { q: "PSI is near 0 on every input, yet fraud losses double. What is the most likely cause?", o: ["Data drift", "Concept drift", "A broken schema check"], a: 1, why: "The inputs look the same, but what they mean has changed." },
    { q: "Why put a rate limit on a scoring API?", o: ["To make predictions more accurate", "So an attacker can't ask enough questions to copy the model or map its boundary", "To reduce training time"], a: 1, why: "Every answer leaks a little; unlimited answers leak the model." },
    { q: "A group's selection rate is 0.61 of the highest group's. What do you do first?", o: ["Block the model automatically", "Flag it, check outcome-based measures and the business reason, and record the decision", "Ignore it because the model is accurate"], a: 1, why: "The four-fifths rule is a screening flag, not a verdict." },
  ])};
  const box = document.getElementById("quiz");
  box.innerHTML = QS.map((q, i) => '<div class="q"><p>' + (i + 1) + ". " + q.q + '</p><div class="ctrl">' + q.o.map((o, j) => '<button data-q="' + i + '" data-o="' + j + '">' + o + "</button>").join("") + '</div><p class="fb" id="fb' + i + '" aria-live="polite"></p></div>').join("");
  box.addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; const q = QS[+b.dataset.q], ok = +b.dataset.o === q.a, fb = document.getElementById("fb" + b.dataset.q); fb.className = "fb " + (ok ? "ok" : "no"); fb.textContent = (ok ? "Correct. " : "Not quite. ") + q.why });
}
`;

const html = k.pageHtml({ title: "Day 5 in six machines", theme: "light", body, script: kitScript() + LIVE + QUIZ, width: 1200 }).replace("</style>", PAGE_CSS + "</style>");
writeFileSync(OUT, html);
console.log("wrote", OUT, (html.length / 1024).toFixed(0) + " KB");
