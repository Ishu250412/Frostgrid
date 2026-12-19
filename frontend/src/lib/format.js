// Display helpers. Missing values (null/undefined) always render as an em dash, never as 0.

export const DASH = '—';

const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

export function fmtKw(v, digits = 1) {
  return isNum(v) ? `${v.toFixed(digits)} kW` : DASH;
}

export function fmtPct(v, digits = 1) {
  return isNum(v) ? `${v.toFixed(digits)}%` : DASH;
}

export function fmtInr(v) {
  return isNum(v) ? `₹${v.toLocaleString('en-IN', { maximumFractionDigits: 1 })}` : DASH;
}

export function fmtNum(v, digits = 0) {
  return isNum(v) ? v.toLocaleString('en-IN', { maximumFractionDigits: digits }) : DASH;
}

export function fmtMs(v) {
  return isNum(v) ? `${v.toFixed(v < 10 ? 2 : 0)} ms` : DASH;
}

// Slot timestamps are offset-aware local times ("2026-12-18T06:00:00+05:30").
// Take the clock time straight from the string so the browser's timezone never shifts it.
export function hourLabel(timestamp) {
  if (typeof timestamp === 'string' && timestamp.length >= 16) return timestamp.slice(11, 16);
  return String(timestamp ?? '');
}

export function dateLabel(timestamp) {
  if (typeof timestamp === 'string' && timestamp.length >= 10) return timestamp.slice(0, 10);
  return '';
}

export function prettyId(id) {
  if (!id) return '';
  const s = String(id).replace(/[_-]+/g, ' ');
  return s.charAt(0).toUpperCase() + s.slice(1);
}

export const RUN_LABELS = {
  uncontrolled: 'Before (uncontrolled)',
  greedy: 'Greedy',
  milp: 'MILP',
  keep_previous: 'Keep previous plan',
  previous: 'Previous plan (v1)',
};

export const RUN_SHORT_LABELS = {
  uncontrolled: 'Before',
  greedy: 'Greedy',
  milp: 'MILP',
  keep_previous: 'Keep previous',
  previous: 'Previous (v1)',
};

export function runLabel(key) {
  return RUN_LABELS[key] ?? prettyId(key);
}

// Percentage change from a to b; null when either is missing or a is 0.
export function pctChange(a, b) {
  if (!isNum(a) || !isNum(b) || a === 0) return null;
  return ((b - a) / a) * 100;
}
