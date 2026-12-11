// Wind sock geometry. Pure function, no DOM, so it can be tested in Node.
//
// The sock is one tapered tube along a curved centerline. F is how many of the
// five stripes are filled (0–5; airport rule: about 3 kt per stripe, full at
// 15 kt). Filled fabric is round and nearly level; empty fabric goes flat and
// hangs, curving down smoothly. t (seconds) drives the slow sway and the tail
// shiver; gust (0–1) adds a little extra shiver while a gust is blowing.
(function (root) {
  const N = 60, STRIPE = 70, L = 5 * STRIPE, DS = L / N, R0 = 28, R1 = 14;
  const D2R = Math.PI / 180;

  const smooth = (x) => { x = Math.max(0, Math.min(1, x)); return x * x * (3 - 2 * x); };
  const f1 = (v) => v.toFixed(1);

  function sockShape(F, t, gust) {
    F = Math.max(0, Math.min(5, F));
    const sag = 2 + 5 * (1 - F / 5);
    const P = [];
    let x = 0, y = 0, th = sag;
    for (let i = 0; i <= N; i++) {
      const s = i * DS;
      // a = 1 where the wind has filled the fabric, easing to 0 over the next 0.8 stripe.
      const a = smooth((F - s / STRIPE) / 0.8 + 1);
      const target = sag + (84 - sag) * (1 - a);
      th = i === 0 ? sag + (40 - sag) * (1 - smooth(F / 1.2)) : th + (target - th) * 0.16;
      const sway = 3.2 * (1 - a) * Math.sin(1.05 * t - s * 0.012) * (s / L);
      const shiver = (0.5 + 1.6 * gust) * a * (F / 5) * Math.sin(8.5 * t - s * 0.05) * Math.pow(s / L, 1.5);
      const thw = th + sway + shiver;
      const taper = R0 + (R1 - R0) * (s / L);
      const breathe = 1 + 0.02 * a * Math.sin(4.2 * t - s * 0.04);
      P.push({ x, y, th: thw, r: taper * (0.3 + 0.7 * a) * breathe, a });
      x += Math.cos(thw * D2R) * DS;
      y += Math.sin(thw * D2R) * DS;
    }

    // Point offset from the centerline along the "up" normal, k in units of radius.
    const off = (p, k) => [p.x + Math.sin(p.th * D2R) * p.r * k, p.y - Math.cos(p.th * D2R) * p.r * k];
    const band = (i0, i1, kTop, kBot) => {
      let d = '';
      for (let i = i0; i <= i1; i++) { const q = off(P[i], kTop); d += (i === i0 ? 'M' : 'L') + f1(q[0]) + ' ' + f1(q[1]); }
      for (let i = i1; i >= i0; i--) { const q = off(P[i], kBot); d += 'L' + f1(q[0]) + ' ' + f1(q[1]); }
      return d + 'Z';
    };

    const per = N / 5;
    const out = { stripes: [] };
    for (let k = 0; k < 5; k++) out.stripes.push(band(k * per, (k + 1) * per, 1, -1));
    out.outline = band(0, N, 1, -1);
    out.hi = band(0, N, 0.62, 0.18);
    out.shadow = band(0, N, -0.42, -1);
    let seams = '';
    for (let k = 1; k < 5; k++) {
      const p = P[k * per], a = off(p, 1), b = off(p, -1);
      seams += 'M' + f1(a[0]) + ' ' + f1(a[1]) + 'L' + f1(b[0]) + ' ' + f1(b[1]);
    }
    out.seams = seams;
    const tail = P[N];
    out.tail = { x: tail.x, y: tail.y, r: Math.max(1, tail.r * 0.9), th: tail.th, opacity: tail.a };
    out.hoopAngle = P[0].th;
    return out;
  }

  root.sockShape = sockShape;
  if (typeof module !== 'undefined') module.exports = { sockShape };
})(typeof window !== 'undefined' ? window : globalThis);
