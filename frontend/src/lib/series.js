import { hourLabel } from './format.js';
import { NEAR_CAPACITY_SHARE } from '../theme.js';

const round1 = (v) => Math.round(v * 10) / 10;

export function loadBySlot(allocations, slotCount) {
  const load = Array(slotCount).fill(0);
  for (const row of allocations ?? []) {
    const t = row.assigned_slot;
    if (Number.isInteger(t) && t >= 0 && t < slotCount) load[t] += row.power_kw;
  }
  return load;
}

// Same rule as the optimiser: integer watts, safe baseline rounded up, capacity rounded down.
export function isOverCapacity(baselineKw, uncertaintyKw, flexibleKw, capacityKw) {
  const safeW = Math.ceil((baselineKw + uncertaintyKw) * 1000 - 1e-6);
  const flexW = Math.round(flexibleKw * 1000);
  const capW = Math.floor(capacityKw * 1000 + 1e-6);
  return safeW + flexW > capW;
}

export function slotLabels(forecast) {
  return (forecast?.forecast ?? []).map((p) => hourLabel(p.timestamp));
}

// One entry per forecast slot, for the load charts.
export function buildSeries(run) {
  const points = run?.forecast?.forecast ?? [];
  const flex = loadBySlot(run?.chartAllocations, points.length);
  const diag = run?.schedule?.diagnostics ?? {};
  const baselineOverload = new Set(diag.baseline_overload_slots ?? []);
  const lockedOverload = new Set(diag.locked_overload_slots ?? []);

  return points.map((p, t) => {
    const safeTotal = p.baseline_kw + p.uncertainty_kw + flex[t];
    const over =
      baselineOverload.has(t) ||
      lockedOverload.has(t) ||
      isOverCapacity(p.baseline_kw, p.uncertainty_kw, flex[t], p.capacity_kw);
    return {
      slot: t,
      label: hourLabel(p.timestamp),
      baseline: p.baseline_kw,
      uncertainty: p.uncertainty_kw,
      flexible: round1(flex[t]),
      pointTotal: round1(p.baseline_kw + flex[t]),
      safeTotal: round1(safeTotal),
      capacity: p.capacity_kw,
      headroom: round1(p.capacity_kw - safeTotal),
      over,
      near: !over && safeTotal >= NEAR_CAPACITY_SHARE * p.capacity_kw,
      baselineOverload: baselineOverload.has(t),
      lockedOverload: lockedOverload.has(t),
    };
  });
}

// Slot with the least headroom (capacity − safe load); null for an empty series.
export function tightestSlot(series) {
  if (!series.length) return null;
  return series.reduce((min, d) => (d.headroom < min.headroom ? d : min), series[0]);
}

// [3,4,5,9] -> [{start:3,length:3},{start:9,length:1}]
export function groupContiguous(slots) {
  const sorted = [...new Set(slots)].sort((a, b) => a - b);
  const groups = [];
  for (const s of sorted) {
    const last = groups[groups.length - 1];
    if (last && s === last.start + last.length) last.length += 1;
    else groups.push({ start: s, length: 1 });
  }
  return groups;
}

// One row per appliance (appliance list first, then any id that only appears in allocations).
export function buildGanttRows(run) {
  const appliances = run?.appliances ?? [];
  const allocations = run?.chartAllocations ?? [];
  const locked = new Set(run?.lockedIds ?? []);
  const ids = appliances.map((a) => a.appliance_id);
  for (const row of allocations) if (!ids.includes(row.appliance_id)) ids.push(row.appliance_id);

  return ids.map((id) => {
    const appliance = appliances.find((a) => a.appliance_id === id) ?? null;
    const mine = allocations.filter((r) => r.appliance_id === id);
    return {
      id,
      appliance,
      powerKw: appliance?.power_kw ?? mine[0]?.power_kw ?? null,
      segments: groupContiguous(mine.map((r) => r.assigned_slot)),
      locked: locked.has(id),
    };
  });
}
