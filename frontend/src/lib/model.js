// Turns the raw JSON (mock files or API responses) into one shape the pages share:
//   { id, description, source, currency, clipped, runs: {key: Run}, order, primaryKey,
//     beforeKey, compareKey, replan }
// Run = { key, forecast, appliances, schedule, chartAllocations, allocationsMissing, lockedIds }
// Nothing here computes metrics; every number shown comes from the JSON.

function makeRun(key, { forecast, appliances, schedule, chartAllocations }) {
  const allocations = chartAllocations ?? schedule?.allocations ?? [];
  return {
    key,
    forecast: forecast ?? null,
    appliances: appliances ?? [],
    schedule: schedule ?? null,
    chartAllocations: allocations,
    // An uncontrolled run whose file carries no per-slot rows (the schedule itself has none).
    allocationsMissing: key === 'uncontrolled' && allocations.length === 0,
    lockedIds: schedule?.diagnostics?.locked_appliances ?? [],
  };
}

const RUN_ORDER = ['previous', 'uncontrolled', 'keep_previous', 'greedy', 'milp'];

function orderKeys(keys) {
  const known = RUN_ORDER.filter((k) => keys.includes(k));
  const rest = keys.filter((k) => !RUN_ORDER.includes(k)).sort();
  return [...known, ...rest];
}

function pickPrimary(runs) {
  if (runs.milp) return 'milp';
  if (runs.greedy) return 'greedy';
  return Object.keys(runs).find((k) => k !== 'uncontrolled' && k !== 'previous') ?? Object.keys(runs)[0] ?? null;
}

function normalizePlain(raw) {
  const schedules = raw.schedules ?? {};
  const runs = {};
  for (const [key, schedule] of Object.entries(schedules)) {
    runs[key] = makeRun(key, {
      forecast: raw.forecast,
      appliances: raw.appliances,
      schedule,
      chartAllocations:
        key === 'uncontrolled' ? raw.uncontrolled_reference_allocations ?? [] : schedule?.allocations,
    });
  }
  const order = orderKeys(Object.keys(runs));
  const beforeKey = runs.uncontrolled ? 'uncontrolled' : null;
  const compareKey = beforeKey && !runs[beforeKey].allocationsMissing ? beforeKey : null;
  return {
    id: raw.scenario ?? 'scenario',
    description: raw.description ?? '',
    source: raw.source ?? raw.forecast?.source ?? null,
    currency: raw.tariff?.currency ?? null,
    clipped: raw.clipped_appliance_windows ?? [],
    runs,
    order,
    primaryKey: pickPrimary(runs),
    beforeKey,
    compareKey,
    replan: null,
  };
}

function normalizeReplan(raw) {
  const original = raw.original ?? {};
  const replan = raw.replan ?? {};
  const alternatives = replan.alternatives ?? {};
  const newAppliances = replan.schedule?.diagnostics?.replan_appliances ?? [];
  const runs = {};

  runs.previous = makeRun('previous', {
    forecast: original.forecast,
    appliances: original.appliances,
    schedule: original.schedule,
  });
  for (const [key, schedule] of Object.entries(alternatives)) {
    runs[key] = makeRun(key, { forecast: replan.forecast, appliances: newAppliances, schedule });
  }
  if (replan.schedule) {
    const key = replan.schedule.strategy === 'greedy' && !runs.greedy ? 'greedy' : 'milp';
    runs[key] = makeRun(key, { forecast: replan.forecast, appliances: newAppliances, schedule: replan.schedule });
  }

  return {
    id: raw.scenario ?? 'replan',
    description: raw.description ?? '',
    source: raw.source ?? replan.forecast?.source ?? null,
    currency: replan.tariff?.currency ?? original.tariff?.currency ?? null,
    clipped: [],
    runs,
    order: orderKeys(Object.keys(runs)),
    primaryKey: pickPrimary(runs),
    beforeKey: runs.uncontrolled ? 'uncontrolled' : null,
    // The replan's uncontrolled run has no per-slot rows in the file, so charts compare
    // against "keep previous plan", which does.
    compareKey: runs.keep_previous ? 'keep_previous' : null,
    replan: {
      previousForecastStart: replan.previous_forecast_start ?? null,
      lockedRequested: replan.locked_appliance_ids ?? [],
    },
  };
}

export function normalizeScenario(raw) {
  if (!raw || typeof raw !== 'object') throw new Error('Scenario data is empty or not an object');
  if (raw.replan && raw.original) return normalizeReplan(raw);
  return normalizePlain(raw);
}

// Options for the Before / Greedy / MILP toggles (keep-previous only exists in replan scenarios).
const TOGGLE_KEYS = ['uncontrolled', 'keep_previous', 'greedy', 'milp'];
const TOGGLE_LABELS = { uncontrolled: 'Before', keep_previous: 'Keep previous', greedy: 'Greedy', milp: 'MILP' };

export function toggleOptions(scenario) {
  const keys = Object.keys(scenario?.runs ?? {});
  const known = TOGGLE_KEYS.filter((k) => keys.includes(k));
  const extra = keys.filter((k) => !TOGGLE_KEYS.includes(k) && k !== 'previous');
  return [...known, ...extra].map((key) => ({ key, label: TOGGLE_LABELS[key] ?? key }));
}
