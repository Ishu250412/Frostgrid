# FrostGrid dashboard

React + Vite + Tailwind CSS v4 (`@tailwindcss/vite`) + Recharts + lucide-react + axios.

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173 (server.host = true, *.app.github.dev allowed for Codespaces)
npm run build
```

## Data

All data goes through `src/api.js`.

- `VITE_API_BASE_URL` **unset**: reads the bundled JSON in `src/mock/`, one file per scenario plus
  `benchmark.json`. The scenario selector lists every file there except `benchmark.json`. These files
  are generated: run `python -m scripts.benchmark` from the repo root and never edit them by hand.
- `VITE_API_BASE_URL` **set** (see `.env.example`): calls `GET /facilities/{id}/forecast` and
  `/schedule` and shows them as a single "live" scenario. It assumes these return the contract's
  forecast and schedule documents unchanged; adjust `getScenario` in `src/api.js` once the API
  response shape is fixed. `getMetrics`, `getEvents`, `postOptimise` and `postSimulate` are thin
  wrappers that are not used by a page yet. The benchmark always comes from the bundled file.

## Pages

| Page | Shows |
|---|---|
| Overview | KPI cards, alert banner (baseline/locked overload or INFEASIBLE), point-load chart |
| Forecast & Schedule | per-slot baseline + uncertainty margin + flexible load vs capacity; Before / Greedy / MILP |
| Appliances | Gantt: allowed window, scheduled runs, requested start, locked appliances |
| Replanning | `cold_wave_midday`: v1 → v2, keep-previous vs replanned, locked/rescheduled lists |
| Benchmark | strategy comparison chart and table from `benchmark.json` |
| Decision log | status, message and diagnostics of each run, unmodified |

Every metric is read from the JSON. The UI derives only per-slot sums for the charts, the
over-capacity check (integer watts, same rule as the optimiser), headroom and percentage changes.
Missing values show as "—".

The uncontrolled run of `cold_wave_midday` has no per-slot allocations in the mock, so its chart
shows only the baseline; the Overview and Replanning charts compare against "keep previous plan" there.

## Palette ("Polar Dusk", in `src/index.css` `@theme` and `src/theme.js`)

bg `#211D29`, cards `#332C3E`, accent `#D5A6B8` (active nav, flexible load, MILP), warning `#E9B872`
(uncertainty margin, near capacity), ice `#C4D5E4` (baseline, highlights), alert `#F0626E` (capacity
violations and alerts only).
