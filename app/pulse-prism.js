/**
 * Pulse: six rounded isometric bars seated on a low deck, resting in a composed
 * asymmetric wave with the tallest bar marked bright. The pointer picks a bar
 * along static resting centres: the chosen bar rises while its neighbours dip,
 * staggered outwards by distance on the 700ms lift curve. Dot codes on the deck
 * edge carry each bar's index; the read-out names the band (01..06 or rest).
 */
const {
  Cam, clamp, facing, fit, mk, place, pointer, prism, proj, put, reflect,
  register, rings, solid, tdone, tset, tval, tween, disposer, flatDot,
} = HL;

const N = 6, BW = 18, BD = 30, GAP = 24, BR = 4, BI = 1.4;
const REST_H = [26, 46, 18, 34, 28, 14];
const PEAK_IDX = 1;
const RISE = 22, DIP = -6;
const PX0 = -10, PX1 = (N - 1) * GAP + BW + 10, PY0 = -10, PY1 = BD + 14, PH = 7;

function mount({ stage, svg, read }, value) {
  const bag = disposer();
  let stag = value;

  const C = Cam(45, 0.5, 1.82);
  fit(C, [
    [PX0, PY0, 0], [PX1, PY1, -8], [PX1, PY0, 0], [PX0, PY1, 0],
    [PX0, PY0, Math.max(...REST_H) + RISE + PH], [PX1, PY1, Math.max(...REST_H) + RISE + PH],
  ], 200, 166);
  const P = proj(C), front = facing(C);

  const g = mk("g", {}, svg);
  const [deckR, deckI] = rings(PX0, PY0, PX1, PY1, 6, 1.8);
  reflect(svg, g, P, front, deckR, 0, 14);
  const deck = solid(g);
  put(deck, prism(P, front, deckR, deckI, 0, PH));

  // Six bars built back-to-front along +x (ascending x + y)
  const bars = [];
  for (let i = 0; i < N; i++) {
    const x0 = i * GAP, x1 = x0 + BW;
    const [r, ri] = rings(x0, 0, x1, BD, BR, BI);
    const s = solid(g);
    const dot = flatDot(g, C, 2.2, i === PEAK_IDX ? "dot" : "dot off");
    place(dot, P(x0 + BW / 2, BD + 7, PH));
    const h0 = REST_H[i];
    const bar = { i, r, ri, s, dot, h0, z: tween(h0), last: -1 };
    put(s, prism(P, front, r, ri, PH, PH + h0));
    s.sil.classList.toggle("hi", i === PEAK_IDX);
    bars.push(bar);
  }

  // Static hit centres on the resting tops (rule 01: never moves)
  const centers = bars.map((b) => P(b.i * GAP + BW / 2, BD / 2, PH + b.h0 / 2));
  const halfX = Math.abs(centers[1][0] - centers[0][0]) * 0.55;
  const minY = Math.min(...centers.map((c) => c[1])) - 42;
  const maxY = Math.max(...centers.map((c) => c[1])) + 48;

  function hit([x, y]) {
    if (y < minY || y > maxY) return -1;
    let best = -1, bestD = Infinity;
    for (let i = 0; i < N; i++) {
      const dx = Math.abs(x - centers[i][0]);
      if (dx < bestD) { bestD = dx; best = i; }
    }
    return bestD <= halfX ? best : -1;
  }

  const B = register(stage, (_dt, now) => {
    let moving = false;
    for (const b of bars) {
      const h = tval(b.z, now);
      if (Math.abs(h - b.last) > 0.02) {
        put(b.s, prism(P, front, b.r, b.ri, PH, PH + h));
        b.last = h;
      }
      if (!tdone(b.z, now)) moving = true;
    }
    return moving;
  });
  bag.add(B.unregister);

  let act = -1;
  function setActive(a) {
    if (a === act) return;
    const now = performance.now(), from = a >= 0 ? a : act;
    act = a;
    const lit = a >= 0 ? a : PEAK_IDX;
    for (const b of bars) {
      const delay = Math.abs(b.i - from) * stag;
      const target = a < 0 ? b.h0 : b.i === a ? clamp(b.h0 + RISE, 14, 72) : clamp(b.h0 + DIP, 10, 64);
      tset(b.z, target, now, delay);
      b.s.sil.classList.toggle("hi", b.i === lit);
      b.dot.setAttribute("class", b.i === lit ? "dot" : "dot off");
    }
    read.textContent = a < 0 ? "rest" : String(a + 1).padStart(2, "0");
    B.wake();
  }

  bag.add(pointer(stage, { move: (p) => setActive(hit(p)), leave: () => setActive(-1) }));
  bag.add(() => svg.replaceChildren());

  return {
    set: (v) => { stag = v; },
    destroy: bag.dispose,
  };
}

hairline({
  name: "pulse-prism",
  means: "Six isometric bars rest in an uneven pulse; the pointer lifts one band while its neighbours dip in turn.",
  rules: [1, 2, 4, 5, 8, 9, 10],
  range: [0, 35, 80],
  tour: [[140, 155], [205, 165], [265, 190], null],
  mount,
});
