import { Lock } from 'lucide-react';
import { slotLabels, buildGanttRows } from '../lib/series.js';

// One row per appliance over the forecast's slots: allowed window shaded, scheduled runs as bars
// (contiguous allocations grouped), requested slot as a vertical marker, locked appliances marked.
export default function GanttChart({ run }) {
  const labels = slotLabels(run?.forecast);
  const n = labels.length || 24;
  const rows = buildGanttRows(run);
  const columns = { gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))` };

  return (
    <div>
      <div className="mb-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-frost-muted">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-4 rounded-sm bg-frost-accent/15 ring-1 ring-frost-accent/30" aria-hidden="true" />
          Allowed window
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-4 rounded-sm bg-frost-accent" aria-hidden="true" />
          Scheduled
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-3 w-0.5 bg-frost-ice" aria-hidden="true" />
          Requested start
        </span>
        <span className="inline-flex items-center gap-1.5">
          <Lock size={12} className="text-frost-warn" aria-hidden="true" />
          Locked (kept in place)
        </span>
      </div>

      <div className="overflow-x-auto">
        <div className="min-w-[760px]">
          <div className="flex items-end">
            <div className="w-48 shrink-0" />
            <div className="grid flex-1" style={columns}>
              {labels.map((label, t) => (
                <div key={t} className="text-center text-[10px] text-frost-muted">
                  {t % 2 === 0 ? label : ''}
                </div>
              ))}
            </div>
          </div>

          <div className="mt-1 space-y-1.5">
            {rows.map((row) => {
              const a = row.appliance;
              const hasWindow = a && Number.isInteger(a.earliest_slot) && Number.isInteger(a.latest_slot);
              return (
                <div key={row.id} className="flex items-center">
                  <div className="flex w-48 shrink-0 items-center gap-1.5 pr-3">
                    {row.locked && <Lock size={12} className="shrink-0 text-frost-warn" aria-label="locked" />}
                    <span className="truncate text-xs text-frost-text" title={row.id}>
                      {row.id}
                    </span>
                    {row.powerKw != null && (
                      <span className="ml-auto shrink-0 text-[10px] text-frost-muted">{row.powerKw} kW</span>
                    )}
                  </div>
                  <div className="relative grid h-8 flex-1 rounded-lg bg-white/[0.03]" style={columns}>
                    {labels.map((_, t) => (
                      <div
                        key={`g${t}`}
                        className="border-l border-white/5"
                        style={{ gridColumn: `${t + 1}`, gridRow: 1 }}
                      />
                    ))}
                    {hasWindow && (
                      <div
                        className="my-1 rounded-md bg-frost-accent/15 ring-1 ring-frost-accent/25"
                        style={{ gridColumn: `${a.earliest_slot + 1} / ${a.latest_slot + 2}`, gridRow: 1 }}
                        title={`Allowed ${labels[a.earliest_slot] ?? a.earliest_slot}–${labels[a.latest_slot] ?? a.latest_slot} (start of last slot)`}
                      />
                    )}
                    {row.segments.map((seg) => (
                      <div
                        key={`s${seg.start}`}
                        className={`z-10 my-1.5 flex items-center justify-center overflow-hidden rounded-md text-[10px] font-semibold text-frost-bg ${
                          row.locked
                            ? 'bg-frost-accent ring-2 ring-frost-warn'
                            : 'bg-frost-accent'
                        }`}
                        style={{ gridColumn: `${seg.start + 1} / span ${seg.length}`, gridRow: 1 }}
                        title={`${row.id}: ${seg.length} h from ${labels[seg.start] ?? seg.start}${row.locked ? ' (locked)' : ''}`}
                      >
                        {seg.length > 1 ? `${seg.length}h` : ''}
                      </div>
                    ))}
                    {a && Number.isInteger(a.requested_slot) && a.requested_slot >= 0 && a.requested_slot < n && (
                      <div
                        className="z-20 w-0.5 justify-self-start bg-frost-ice"
                        style={{ gridColumn: `${a.requested_slot + 1}`, gridRow: 1 }}
                        title={`Requested start ${labels[a.requested_slot] ?? a.requested_slot}`}
                      />
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
