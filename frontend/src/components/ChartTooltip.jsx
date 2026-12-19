// Custom Recharts tooltip. Values are kW unless `unit` says otherwise.
export default function ChartTooltip({ active, payload, label, unit = 'kW', showFlags = true }) {
  if (!active || !payload || !payload.length) return null;
  const row = payload[0]?.payload ?? {};
  return (
    <div className="min-w-44 rounded-xl bg-frost-raised/95 p-3 text-xs shadow-xl ring-1 ring-white/10">
      <div className="mb-1.5 font-semibold text-frost-text">{label}</div>
      <ul className="space-y-1">
        {payload.map((p) => (
          <li key={String(p.dataKey)} className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5 text-frost-muted">
              <span className="h-2 w-2 rounded-full" style={{ background: p.color }} aria-hidden="true" />
              {p.name}
            </span>
            <span className="font-medium text-frost-text">
              {p.value == null ? '—' : `${Number(p.value).toFixed(1)} ${unit}`}
            </span>
          </li>
        ))}
      </ul>
      {showFlags && row.over && <div className="mt-2 font-semibold text-frost-alert">Over capacity</div>}
      {showFlags && !row.over && row.near && <div className="mt-2 font-medium text-frost-warn">Near capacity</div>}
    </div>
  );
}
