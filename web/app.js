// Aeroflex Windsock page: loads forecast.json, drives the readout, slider and wind sock.
(function () {
  const ZONE = 'America/New_York';
  const $ = (id) => document.getElementById(id);

  const POINTS = ['north', 'north-northeast', 'northeast', 'east-northeast', 'east', 'east-southeast',
    'southeast', 'south-southeast', 'south', 'south-southwest', 'southwest', 'west-southwest',
    'west', 'west-northwest', 'northwest', 'north-northwest'];
  const fromWords = (deg) => POINTS[Math.round(deg / 22.5) % 16];

  const clock = (d, hourOnly) => {
    const o = { timeZone: ZONE, hour: 'numeric' };
    if (!hourOnly) o.minute = '2-digit';
    return d.toLocaleTimeString('en-US', o);
  };
  const zoneAbbr = (d) => {
    const p = new Intl.DateTimeFormat('en-US', { timeZone: ZONE, timeZoneName: 'short' })
      .formatToParts(d).find((x) => x.type === 'timeZoneName');
    return p ? p.value : '';
  };
  const localHour = (d) => Number(new Intl.DateTimeFormat('en-US', { timeZone: ZONE, hour: 'numeric', hourCycle: 'h23' }).format(d));

  // Calm: sustained 3 kt or less with no gust to show. No direction then: it isn't meaningful.
  const CALM_KT = 3;
  const isCalm = (s) => s.spd <= CALM_KT && s.gust - s.spd < 3;

  function describe(spd, gust) {
    const base = spd < 4 ? 'Nearly calm' : spd < 8 ? 'A light breeze' : spd < 13 ? 'Breezy' : spd < 19 ? 'Windy' : 'Very windy';
    return base + (gust - spd >= 8 ? ' and gusty' : '');
  }

  function leadText(min) {
    if (min <= 0) return 'now';
    if (min < 60) return 'in ' + min + ' min';
    const h = Math.floor(min / 60), m = min % 60;
    return 'in ' + h + ' h' + (m ? ' ' + m + ' min' : '');
  }

  // Sky, ridge, trees, night shade and text color by local hour.
  function setScene(date) {
    const h = localHour(date);
    const night = h < 6 || h >= 18, dusk = !night && (h < 7 || h >= 16);
    const c = night ? ['#0B1430', '#2A3A62', '#1E2946', '#0F1712', '0.5', '#FFFFFF']
      : dusk ? ['#5E77A6', '#F2C7A0', '#8A7C92', '#2A3826', '0.15', '#111418']
      : ['#6FA6D8', '#D3E7F4', '#8EA8BB', '#2E4829', '0', '#111418'];
    const s = document.documentElement.style;
    s.setProperty('--sky-top', c[0]); s.setProperty('--sky-bot', c[1]);
    s.setProperty('--ridge', c[2]); s.setProperty('--trees', c[3]);
    s.setProperty('--shade', c[4]); s.setProperty('--scene-ink', c[5]);
    // Overscroll above the page (and the mobile browser bar) shows the top of the sky,
    // with the night shade (.night, #0A1024 at --shade) mixed in, so the sky just continues.
    skyTop = mix(c[0], '#0A1024', +c[4]);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.content = skyTop;
    edgeColor();
  }

  // The page background is what overscroll reveals: sky while the top of the page is
  // closer (pulling down shows more sky), white once scrolled past halfway (pulling up
  // at the bottom shows white, matching the text section).
  let skyTop = '#6FA6D8';
  function edgeColor() {
    const max = document.documentElement.scrollHeight - window.innerHeight;
    document.documentElement.style.backgroundColor = max > 0 && window.scrollY > max / 2 ? '#FFFFFF' : skyTop;
  }
  window.addEventListener('scroll', edgeColor, { passive: true });
  window.addEventListener('resize', edgeColor);

  function mix(a, b, t) {
    const p = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
    const x = p(a), y = p(b);
    return '#' + x.map((v, i) => Math.round(v + (y[i] - v) * t).toString(16).padStart(2, '0')).join('');
  }

  // Horizontal scale for the side view: + points right (wind blowing east), shorter when
  // the wind blows toward or away from the viewer.
  const sxFor = (dir) => {
    const east = -Math.sin(dir * Math.PI / 180);
    return (east >= 0 ? 1 : -1) * (0.5 + 0.5 * Math.abs(east));
  };

  // ---------- Forecast ----------

  let steps = [];   // [{ at: Date, lead: minutes, dir, spd, gust }]
  let idx = 0;
  let arrowDeg = null;

  function normalize(fc) {
    const issued = new Date(fc.issued);
    // Sample forecasts are re-anchored to the current half hour so the demo shows live local times.
    const anchor = fc.sample ? new Date(Math.floor(Date.now() / 1800000) * 1800000) : issued;
    const shift = anchor - issued;
    return {
      sample: !!fc.sample,
      issued: anchor,
      model: fc.model || '',
      // when the forecast was actually made (live files); sample files only have the data time
      generated: fc.generated && !fc.sample ? new Date(fc.generated) : null,
      steps: fc.steps.map((s) => {
        const at = new Date(new Date(s.valid).getTime() + shift);
        return {
          at,
          lead: Math.round((at - anchor) / 60000),
          dir: s.dir,
          spd: Math.round(s.spd),
          gust: Math.round(s.gust == null ? s.spd : Math.max(s.gust, s.spd)),
        };
      }),
    };
  }

  function render() {
    const s = steps[idx];
    const calm = isCalm(s);
    $('spd').textContent = calm ? 'Calm' : s.spd;
    $('spd').classList.toggle('calm', calm);
    $('from').parentNode.classList.toggle('calm', calm);   // .from.calm: no arrow, subtitle indented
    $('unit').hidden = calm;
    $('gust').textContent = s.gust;
    $('gust-line').hidden = calm || s.gust - s.spd < 3;
    $('from').textContent = calm ? 'Wind 3 knots or less'
      : describe(s.spd, s.gust) + ', from the ' + fromWords(s.dir) + ' (' + s.dir + '°)';
    // Rotate the arrow the short way round from wherever it is now.
    const target = (s.dir + 180) % 360;
    if (arrowDeg == null) arrowDeg = target;
    arrowDeg += ((target - arrowDeg) % 360 + 540) % 360 - 180;
    $('arrow').style.transform = 'rotate(' + arrowDeg + 'deg)';
    $('time').textContent = clock(s.at);
    $('time-sub').textContent = zoneAbbr(s.at) + ' · ' + leadText(s.lead);
    const said = calm ? 'calm, 3 knots or less'
      : 'from the ' + fromWords(s.dir) + ' at ' + s.spd + ' knots' + (s.gust - s.spd >= 3 ? ', gusting ' + s.gust : '');
    $('lead').setAttribute('aria-valuetext', clock(s.at) + ', ' + said);
    $('scene').setAttribute('aria-label', 'Wind sock: wind ' + said);
    setScene(s.at);
    drawChart();
  }

  function buildTicks() {
    const box = $('ticks');
    box.textContent = '';
    // Label "Now" and the whole hours, placed at their slider positions.
    const hours = steps.map((s, i) => i).filter((i) => i > 0 && steps[i].at.getMinutes() === 0 && steps[i].at.getSeconds() === 0);
    const every = hours.length > 7 ? 2 : 1;
    const marks = [0].concat(hours.filter((_, k) => k % every === every - 1));
    const n = Math.max(1, steps.length - 1);
    const width = box.clientWidth || 300;
    let last = -Infinity;
    marks.forEach((i) => {
      const px = (i / n) * width;
      if (px - last < 48) return;                 // too close to the previous label (e.g. Now 2:30, 3 PM)
      last = px;
      const span = document.createElement('span');
      span.textContent = i === 0 ? 'Now' : clock(steps[i].at, true);
      const pct = (i / n) * 100;
      span.style.left = pct + '%';
      span.style.transform = 'translateX(' + (i === 0 ? '0' : pct > 95 ? '-100%' : '-50%') + ')';
      box.appendChild(span);
    });
  }


  // ---------- Wind chart over the slider ----------
  // The slider is the x-axis: step i sits over the slider thumb's center for value i
  // (thumb centers run from --thumb/2 to width - --thumb/2). Top row, per step: direction
  // arrow (pointing downwind, like the readout arrow), sustained kt, and under it the gust
  // (when 3 kt or more above sustained). Below: sustained speed line and a soft band up to the gust.

  function drawChart() {
    const svg = $('chart');
    const W = svg.clientWidth, H = svg.clientHeight;
    if (!steps.length || !W || !H) return;
    const inset = parseFloat(getComputedStyle(svg.parentNode).getPropertyValue('--thumb')) / 2 || 11;
    const n = steps.length;
    const x = (i) => inset + (n > 1 ? i * (W - 2 * inset) / (n - 1) : 0);
    const spacing = n > 1 ? (W - 2 * inset) / (n - 1) : W;
    const every = spacing >= 30 ? 1 : spacing >= 15 ? 2 : 3;       // label density on narrow screens
    const labeled = (i) => i === idx || (i % every === 0 && Math.abs(i - idx) >= every / 2);
    const top = 34, bot = H - 3;                                    // graph area under the direction row
    const vmax = Math.max(10, Math.ceil(Math.max(...steps.map((s) => s.gust)) / 5) * 5);
    const y = (v) => bot - (v / vmax) * (bot - top);
    const f = (v) => v.toFixed(1);
    const out = [];

    out.push('<line class="grid" x1="' + f(inset) + '" x2="' + f(W - inset) + '" y1="' + f(bot) + '" y2="' + f(bot) + '"/>');
    out.push('<line class="guide" x1="' + f(x(idx)) + '" x2="' + f(x(idx)) + '" y1="' + f(top - 6) + '" y2="' + f(bot) + '"/>');

    const up = steps.map((s, i) => f(x(i)) + ',' + f(y(s.gust)));
    const down = steps.map((s, i) => f(x(i)) + ',' + f(y(s.spd))).reverse();
    out.push('<polygon class="band" points="' + up.concat(down).join(' ') + '"/>');
    out.push('<polyline class="line" points="' + steps.map((s, i) => f(x(i)) + ',' + f(y(s.spd))).join(' ') + '"/>');

    steps.forEach((s, i) => {
      const on = i === idx ? ' on' : '';
      out.push('<circle class="dot' + on + '" cx="' + f(x(i)) + '" cy="' + f(y(s.spd)) + '" r="' + (on ? 4.5 : 2.5) + '"/>');
      if (!labeled(i)) return;
      // label: direction arrow (downwind), then sustained kt over the gust factor
      const gf = s.gust - s.spd;
      const rot = (s.dir + 180) % 360;
      const tier = s.gust > 15 ? ' g-hi' : s.gust > 10 ? ' g-mid' : '';   // color by peak wind: <=10 white, 11-15, >15
      if (isCalm(s)) {                                               // calm: no arrow, no number
        out.push('<g class="lbl' + on + '" transform="translate(' + f(x(i)) + ',0)"><text class="calm" x="0" y="16" text-anchor="middle">calm</text></g>');
        return;
      }
      out.push('<g class="lbl' + on + tier + '" transform="translate(' + f(x(i)) + ',0)">' +
        '<path transform="translate(-9,13) rotate(' + rot + ')" d="M0,-6 L4,3 L0,1.2 L-4,3 Z"/>' +
        '<text class="kt" x="-2" y="' + (gf >= 3 ? 10 : 17) + '">' + s.spd + '</text>' +
        (gf >= 3 ? '<text class="gf" x="-2" y="21">' + s.gust + '</text>' : '') + '</g>');
    });
    svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
    svg.innerHTML = out.join('');
  }

  // Clicking or dragging on the chart moves the slider.
  function bindChart() {
    const svg = $('chart'), slider = $('lead');
    let down = false;
    const pick = (ev) => {
      const r = svg.getBoundingClientRect();
      const inset = parseFloat(getComputedStyle(svg.parentNode).getPropertyValue('--thumb')) / 2 || 11;
      const t = (ev.clientX - r.left - inset) / Math.max(1, r.width - 2 * inset);
      const i = Math.max(0, Math.min(steps.length - 1, Math.round(t * (steps.length - 1))));
      if (i !== idx) {
        slider.value = String(i);
        slider.dispatchEvent(new Event('input'));
      }
    };
    svg.addEventListener('pointerdown', (ev) => { down = true; svg.setPointerCapture(ev.pointerId); pick(ev); });
    svg.addEventListener('pointermove', (ev) => { if (down) pick(ev); });
    const up = () => { down = false; };
    svg.addEventListener('pointerup', up);
    svg.addEventListener('pointercancel', up);
    if (window.ResizeObserver) new ResizeObserver(drawChart).observe(svg);
    else window.addEventListener('resize', drawChart);
  }

  // ---------- Wind sock animation ----------

  const reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const el = {
    dir: $('sock-dir'),
    stripes: [0, 1, 2, 3, 4].map((k) => $('s' + k)),
    shadow: $('shadow'), hi: $('hi'), seams: $('seams'), outline: $('outline'),
    tail: $('tail'), hoop: $('hoop'),
  };
  const sim = { B: null, SX: null, g: null, next: null, lastT: null };

  function draw(F, t, gustAmt, sx) {
    const o = window.sockShape(F, t, gustAmt);
    el.dir.setAttribute('transform', 'scale(' + sx.toFixed(3) + ',1)');
    o.stripes.forEach((d, k) => el.stripes[k].setAttribute('d', d));
    el.shadow.setAttribute('d', o.shadow);
    el.hi.setAttribute('d', o.hi);
    el.seams.setAttribute('d', o.seams);
    el.outline.setAttribute('d', o.outline);
    const tl = o.tail;
    el.tail.setAttribute('cx', tl.x.toFixed(1));
    el.tail.setAttribute('cy', tl.y.toFixed(1));
    el.tail.setAttribute('ry', tl.r.toFixed(1));
    el.tail.setAttribute('opacity', tl.opacity.toFixed(2));
    el.tail.setAttribute('transform', 'rotate(' + tl.th.toFixed(1) + ' ' + tl.x.toFixed(1) + ' ' + tl.y.toFixed(1) + ')');
    el.hoop.setAttribute('transform', 'rotate(' + o.hoopAngle.toFixed(1) + ')');
  }

  function frame(ms) {
    const t = ms / 1000;
    const dt = sim.lastT == null ? 0.016 : Math.min(0.1, t - sim.lastT);
    sim.lastT = t;
    const s = steps[idx];
    const base = s.spd / 3, peak = s.gust / 3;
    const k = 1 - Math.exp(-dt / 0.9);
    sim.B = sim.B == null ? base : sim.B + (base - sim.B) * k;
    const sxT = sxFor(s.dir);
    sim.SX = sim.SX == null ? sxT : sim.SX + (sxT - sim.SX) * k;

    // Gusts: open with ease-in, hold, collapse with ease-out.
    let e = 0;
    if (sim.next == null) sim.next = t + 2;
    if (!sim.g && t >= sim.next && peak - base >= 1) {
      sim.g = { t0: t, rise: 1.3 + Math.random() * 0.7, hold: 0.5 + Math.random() * 1.2, fall: 2.0 + Math.random() * 1.0 };
    }
    if (sim.g) {
      const g = sim.g, p = t - g.t0;
      if (p < g.rise) { const x = p / g.rise; e = x * x * x; }
      else if (p < g.rise + g.hold) e = 1;
      else if (p < g.rise + g.hold + g.fall) { const x = (p - g.rise - g.hold) / g.fall; e = Math.pow(1 - x, 3); }
      else {
        sim.g = null;
        const gf = s.gust - s.spd;
        sim.next = t + Math.max(2.5, 9 - gf * 0.45) * (0.6 + Math.random() * 0.8);
      }
    }
    draw(sim.B + Math.max(0, peak - base) * e, t, e, sim.SX);
    requestAnimationFrame(frame);
  }

  function start() {
    if (reduceMotion) {
      const still = () => { const s = steps[idx]; draw(s.spd / 3, 0, 0, sxFor(s.dir)); };
      still();
      $('lead').addEventListener('input', still);
    } else {
      requestAnimationFrame(frame);
    }
  }

  // ---------- Boot ----------

  // The live forecast (hourly Fargate job, infra/terraform/live, CloudFront cached 5 min);
  // the bundled sample forecast.json if that fails, or with ?sample in the URL.
  const LIVE_URL = 'https://d3pbzielnmw718.cloudfront.net/forecast.json';
  // The live file carries its own 5-minute Cache-Control, so no cache override here.
  const getJSON = (url, opts) => fetch(url, opts)
    .then((r) => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.json(); });
  let fellBack = false;
  const sample = () => getJSON('forecast.json', { cache: 'no-cache' });
  const load = new URLSearchParams(location.search).has('sample')
    ? sample()
    : getJSON(LIVE_URL).catch((err) => {
      console.warn('live forecast unavailable, showing the sample:', err);
      fellBack = true;
      return sample();
    });

  load
    .then((raw) => {
      const fc = normalize(raw);
      steps = fc.steps;
      const slider = $('lead');
      slider.max = String(steps.length - 1);
      slider.value = '0';
      slider.addEventListener('input', () => { idx = Number(slider.value); render(); });
      buildTicks();
      bindChart();
      render();
      // Turn on the arrow's rotation transition only after the first position is set.
      requestAnimationFrame(() => $('arrow').classList.add('ready'));
      $('status').textContent = (fellBack ? 'The live forecast could not be loaded, so this is sample data. ' :
        fc.sample ? 'Sample data. ' : '') +
        (fc.generated
          ? 'Made ' + clock(fc.generated) + ' ' + zoneAbbr(fc.generated) + ' from data through ' + clock(fc.issued)
          : 'Issued ' + clock(fc.issued) + ' ' + zoneAbbr(fc.issued)) +
        (fc.model && !fc.sample ? ' · ' + fc.model : '') + '.' +
        (!fc.sample && Date.now() - new Date(fc.issued).getTime() > 3 * 3600e3 ? ' This forecast is out of date.' : '');
      start();
    })
    .catch((err) => {
      $('from').textContent = 'Forecast unavailable right now.';
      $('status').textContent = 'Could not load the forecast (' + err.message + ').';
    });
})();
