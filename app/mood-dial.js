/**
 * Mood Dial: six curved isometric arcs around a central oscilloscope well on a
 * calibrated circular plinth. Hovering a sector lifts its arc in staggered wave
 * order and pulls the central spring-driven waveform peak toward that band.
 */
const {
  Cam, circ, clamp, disposer, facing, fit, flatDot, hull, mk, open, place,
  pointer, poly, proj, rad, reflect, register, ringAt, run, seg, solid,
  spring, stepS, tdone, tset, tval, tween, unproj,
} = HL;

const N = 6, R_BASE = 72, R_WELL = 34, R_IN = 42, R_OUT = 61, PH = 6, GAP_DEG = 10;
const REST_H = [12, 24, 9, 17, 14, 7], PEAK_IDX = 1, RISE = 14, DIP = -3;

function arcRings(a0, a1, rIn, rOut, inset, steps = 10) {
  const mkRing = (ri, ro, d0, d1) => {
    const pts = [];
    for (let k = 0; k <= steps; k++) {
      const th = rad(d0 + (d1 - d0) * (k / steps));
      pts.push({ u: ro * Math.cos(th), v: ro * Math.sin(th), nu: Math.cos(th), nv: Math.sin(th) });
    }
    for (let k = steps; k >= 0; k--) {
      const th = rad(d0 + (d1 - d0) * (k / steps));
      pts.push({ u: ri * Math.cos(th), v: ri * Math.sin(th), nu: -Math.cos(th), nv: -Math.sin(th) });
    }
    return pts;
  };
  const pad = (inset / ((rIn + rOut) * 0.5)) * (180 / Math.PI);
  return [mkRing(rIn, rOut, a0, a1), mkRing(rIn + inset, rOut - inset, a0 + pad, a1 - pad)];
}

function mount({ stage, svg, read }, value) {
  const bag = disposer();
  let stag = value;
  const C = Cam(45, 0.5, 1.72);
  fit(C, [
    [-R_BASE, -R_BASE, 0], [R_BASE, R_BASE, -8], [R_BASE, -R_BASE, 0], [-R_BASE, R_BASE, 0],
    [0, 0, PH + Math.max(...REST_H) + RISE + 4],
  ], 200, 166);
  const P = proj(C), front = facing(C), g = mk("g", {}, svg);

  const baseOuter = circ(R_BASE, 40), baseInner = circ(R_BASE - 2.0, 40);
  reflect(svg, g, P, front, baseOuter, 0, 14);
  const plinth = solid(g);
  plinth.sil.setAttribute("d", poly(hull(ringAt(P, baseOuter, 0).concat(ringAt(P, baseOuter, PH)))));
  plinth.cr.setAttribute("d", open(ringAt(P, run(baseInner, front), PH)));

  const ticks = [];
  for (let k = 0; k < 24; k++) {
    const th = rad(k * 15), r0 = k % 4 === 0 ? R_OUT + 3.5 : R_OUT + 5.5;
    ticks.push(seg(P(r0 * Math.cos(th), r0 * Math.sin(th), PH), P((R_BASE - 3.5) * Math.cos(th), (R_BASE - 3.5) * Math.sin(th), PH)));
  }
  mk("path", { d: ticks.join(""), class: "nf lo" }, g);
  mk("path", { d: poly(ringAt(P, circ(R_WELL, 32), PH)), class: "nf lo" }, g);
  mk("path", { d: seg(P(-R_WELL * 0.78, 0, PH + 1), P(R_WELL * 0.78, 0, PH + 1)), class: "nf lo" }, g);

  const wavePath = mk("path", { class: "nf hi" }, g);
  function waveD(shift, amp) {
    const pts = [];
    for (let k = 0; k <= 28; k++) {
      const u = -1 + (2 * k) / 28, env = Math.exp(-3.2 * (u - shift) * (u - shift));
      pts.push(P(u * R_WELL * 0.78, 0, PH + 2 + amp * env * Math.sin((u - shift) * 11.5)));
    }
    return open(pts);
  }

  const sectorStep = 360 / N, rawSectors = [];
  for (let i = 0; i < N; i++) {
    const a0 = i * sectorStep + GAP_DEG / 2 - 150, a1 = (i + 1) * sectorStep - GAP_DEG / 2 - 150;
    const amid = rad((a0 + a1) / 2), rMid = (R_IN + R_OUT) / 2;
    rawSectors.push({ i, a0, a1, amid, depth: rMid * Math.cos(amid) + rMid * Math.sin(amid) });
  }
  rawSectors.sort((a, b) => a.depth - b.depth);

  const drawArc = (item, h) => {
    item.s.sil.setAttribute("d", poly(hull(ringAt(P, item.ring, PH).concat(ringAt(P, item.ring, PH + h)))));
    item.s.cr.setAttribute("d", poly(ringAt(P, item.inner, PH + h)));
  };

  const arcs = rawSectors.map((sec) => {
    const [ring, inner] = arcRings(sec.a0, sec.a1, R_IN, R_OUT, 1.5, 10);
    const s = solid(g), dot = flatDot(g, C, 2.1, sec.i === PEAK_IDX ? "dot" : "dot off");
    place(dot, P((R_BASE - 6.5) * Math.cos(sec.amid), (R_BASE - 6.5) * Math.sin(sec.amid), PH));
    const h0 = REST_H[sec.i], item = { ...sec, ring, inner, s, dot, h0, z: tween(h0), last: h0 };
    drawArc(item, h0);
    s.sil.classList.toggle("hi", sec.i === PEAK_IDX);
    return item;
  });

  const spShift = spring(0.0), spAmp = spring(9.0);
  wavePath.setAttribute("d", waveD(spShift.x, spAmp.x));

  const B = register(stage, (dt, now) => {
    let moving = false;
    for (const item of arcs) {
      const h = tval(item.z, now);
      if (Math.abs(h - item.last) > 0.02) { drawArc(item, h); item.last = h; }
      if (!tdone(item.z, now)) moving = true;
    }
    if (stepS(spShift, dt) || stepS(spAmp, dt)) {
      wavePath.setAttribute("d", waveD(spShift.x, spAmp.x));
      moving = true;
    }
    return moving;
  });
  bag.add(B.unregister);

  function hit([sx, sy]) {
    const [wx, wy] = unproj(C, sx, sy, PH), r = Math.hypot(wx, wy);
    if (r < R_WELL * 0.5 || r > R_BASE + 8) return -1;
    const deg = (((Math.atan2(wy, wx) * 180) / Math.PI + 150) % 360 + 360) % 360;
    return clamp(Math.floor(deg / sectorStep), 0, N - 1);
  }

  let act = -1;
  function setActive(a) {
    if (a === act) return;
    const now = performance.now(), from = a >= 0 ? a : act;
    act = a;
    const lit = a >= 0 ? a : PEAK_IDX;
    for (const item of arcs) {
      const rawDist = Math.abs(item.i - from);
      const delay = Math.min(rawDist, N - rawDist) * stag;
      const target = a < 0 ? item.h0 : item.i === a ? clamp(item.h0 + RISE, 12, 42) : clamp(item.h0 + DIP, 5, 30);
      tset(item.z, target, now, delay);
      item.s.sil.classList.toggle("hi", item.i === lit);
      item.dot.setAttribute("class", item.i === lit ? "dot" : "dot off");
    }
    spShift.t = a < 0 ? 0.0 : ((a / (N - 1)) - 0.5) * 0.72;
    spAmp.t = a < 0 ? 9.0 : 14.5;
    read.textContent = a < 0 ? "rest" : String(a + 1).padStart(2, "0");
    B.wake();
  }

  bag.add(pointer(stage, { move: (p) => setActive(hit(p)), leave: () => setActive(-1) }));
  bag.add(() => svg.replaceChildren());
  return { set: (v) => { stag = v; }, destroy: bag.dispose };
}

hairline({
  name: "mood-dial",
  means: "Six curved isometric arcs surround a live waveform well; hovering a sector lifts its arc and pulls the pulse.",
  rules: [1, 2, 4, 5, 6, 8, 9, 10],
  range: [0, 35, 80],
  tour: [[148, 124], [255, 138], [218, 212], null],
  mount,
});
