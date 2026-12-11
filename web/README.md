# Aeroflex Windsock website

A static site showing the 0–6 h wind forecast at 12N: a wind sock in a field, a slider for the projected time, and an about page. No build step and no dependencies apart from the Inter font from Google Fonts.

| File | What |
|---|---|
| `index.html` | Main page: scene, readout, slider |
| `about.html` | About the project |
| `style.css` | All styles. Scene colors are CSS variables that `app.js` sets by local time of day |
| `sock.js` | Wind sock geometry (pure function `sockShape`, also loadable in Node for tests) |
| `app.js` | Loads `forecast.json`, drives the readout, slider and animation |
| `forecast.json` | The forecast. Currently **sample data** (`"sample": true`) |

## Preview locally

```bash
python3 -m http.server 8765 --directory web
# open http://127.0.0.1:8765/
```

It needs a server (not `file://`), because the page fetches `forecast.json`.

## forecast.json

```json
{
  "station": "12N",
  "issued": "2026-11-12T19:00:00Z",
  "generated": "2026-11-12T19:26:41Z",
  "model": "cavu-seed-v1",
  "sample": false,
  "steps": [
    { "valid": "2026-11-12T19:00:00Z", "dir": 290, "spd": 8, "gust": 13 }
  ]
}
```

- `dir`: degrees true, the direction the wind blows **from**. `spd` and `gust`: knots. `gust` may be `null`, which means no gust (the page treats it as equal to `spd`).
- `steps`: any count. The slider gets one position per step, and the first step is labelled "Now". Whole local hours are labelled under the slider.
- `"sample": true` re-anchors the times to the current half hour so the demo always shows live local times. Real model output should set `"sample": false`, and the page will then show the actual issue and valid times.
- `issued` is the data time (the latest observations the model used, top of the hour); `generated` is when the forecast was actually made (about 25 minutes later). The page shows "Made <generated> from data through <issued>", or "Issued <issued>" for files without `generated`.
- Times are UTC ISO 8601; the page shows them in America/New_York.

## Wind sock behavior

- Fill follows the standard airport rule: about 3 kt per stripe, all five stripes full at 15 kt. Unfilled fabric narrows and hangs.
- Gusts: when `gust` is at least 3 kt above `spd`, the sock fills up to the gust speed every few seconds (easing in), holds, then collapses back (easing out). A bigger gust factor means more frequent gusts.
- `prefers-reduced-motion` gets a still sock at the sustained speed.
