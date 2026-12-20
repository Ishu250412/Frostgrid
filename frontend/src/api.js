// Data access for the dashboard.
// VITE_API_BASE_URL unset -> bundled mock JSON from src/mock/ (<scenario>.json, benchmark.json).
// VITE_API_BASE_URL set   -> backend API (GET /facilities/{id}/forecast, /schedule, /metrics, /events;
//                            POST /optimise, /simulate).
import axios from 'axios';
import { normalizeScenario } from './lib/model.js';

const BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').trim();

export const USE_MOCK = BASE_URL === '';
export const API_BASE_URL = BASE_URL;
export const FACILITY_ID = import.meta.env.VITE_FACILITY_ID || 'hostel-01';

const mockModules = import.meta.glob('./mock/*.json', { eager: true, import: 'default' });
const MOCKS = Object.fromEntries(
  Object.entries(mockModules).map(([path, data]) => [path.split('/').pop().replace(/\.json$/, ''), data]),
);

const SCENARIO_ORDER = [
  'normal',
  'cold_wave',
  'cold_wave_midday',
  'simultaneous_geysers',
  'greedy_trap',
  'essential_increase',
  'reduced_capacity',
  'overload',
];

const client = USE_MOCK ? null : axios.create({ baseURL: BASE_URL.replace(/\/+$/, ''), timeout: 15000 });

async function getJson(path, params) {
  const res = await client.get(path, { params });
  return res.data;
}

const facilityPath = (suffix) => `/facilities/${encodeURIComponent(FACILITY_ID)}/${suffix}`;

export const LIVE_SCENARIO_ID = 'live';

export async function listScenarios() {
  if (!USE_MOCK) {
    return [{ id: LIVE_SCENARIO_ID, description: 'Latest forecast and schedule from the backend API' }];
  }
  const ids = Object.keys(MOCKS).filter((id) => id !== 'benchmark');
  const rank = (id) => (SCENARIO_ORDER.includes(id) ? SCENARIO_ORDER.indexOf(id) : SCENARIO_ORDER.length);
  ids.sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
  return ids.map((id) => ({ id, description: MOCKS[id]?.description ?? '' }));
}

export async function getScenario(id) {
  if (USE_MOCK) {
    const raw = MOCKS[id];
    if (!raw) throw new Error(`Unknown scenario '${id}' (no src/mock/${id}.json)`);
    return normalizeScenario(raw);
  }
  // Assumes the API returns the contract's forecast and schedule documents as-is.
  const [forecast, schedule] = await Promise.all([
    getJson(facilityPath('forecast')),
    getJson(facilityPath('schedule')),
  ]);
  const key = schedule?.strategy ?? 'milp';
  return normalizeScenario({
    scenario: LIVE_SCENARIO_ID,
    description: 'Latest published forecast and schedule from the backend API.',
    source: forecast?.source ?? null,
    forecast,
    appliances: schedule?.diagnostics?.replan_appliances ?? [],
    schedules: schedule ? { [key]: schedule } : {},
    uncontrolled_reference_allocations: [],
  });
}

// The benchmark is an offline simulation result; there is no API endpoint for it,
// so the bundled file is used in both modes.
export async function getBenchmark() {
  return MOCKS.benchmark ?? null;
}

export async function getMetrics() {
  if (USE_MOCK) return null;
  return getJson(facilityPath('metrics'));
}

export async function getEvents() {
  if (USE_MOCK) return [];
  return getJson(facilityPath('events'));
}

export async function postOptimise(payload) {
  if (USE_MOCK) throw new Error('POST /optimise needs VITE_API_BASE_URL');
  const res = await client.post('/optimise', payload);
  return res.data;
}

export async function postSimulate(payload) {
  if (USE_MOCK) throw new Error('POST /simulate needs VITE_API_BASE_URL');
  const res = await client.post('/simulate', payload);
  return res.data;
}
