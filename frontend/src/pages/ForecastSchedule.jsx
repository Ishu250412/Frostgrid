import { useState } from 'react';
import { Info as InfoIcon } from 'lucide-react';
import LoadChart from '../components/LoadChart.jsx';
import StrategyToggle from '../components/StrategyToggle.jsx';
import { Card, Pill, StatusBadge } from '../components/Card.jsx';
import { buildSeries } from '../lib/series.js';
import { toggleOptions } from '../lib/model.js';
import { dateLabel, fmtKw, runLabel } from '../lib/format.js';

export default function ForecastSchedule({ scenario }) {
  const options = toggleOptions(scenario);
  const [selected, setSelected] = useState(scenario.primaryKey);
  const key = scenario.runs[selected] ? selected : scenario.primaryKey;
  const run = scenario.runs[key];
  if (!run) return <Card title="Forecast & Schedule">No schedule in this data.</Card>;

  const series = buildSeries(run);
  const s = run.schedule ?? {};
  const first = run.forecast?.forecast?.[0]?.timestamp;

  return (
    <div className="space-y-5">
      <Card
        title="Forecast & schedule"
        subtitle={`${series.length} hourly slots from ${first ? `${dateLabel(first)} ${series[0]?.label}` : '—'} (local time) · forecast ${run.forecast?.forecast_id ?? '—'}`}
        action={<StrategyToggle options={options} value={key} onChange={setSelected} />}
      >
        <div className="mb-4 flex flex-wrap items-center gap-2 text-xs">
          <StatusBadge status={s.status} />
          <Pill>{runLabel(key)}</Pill>
          <Pill tone="ice">peak {fmtKw(s.optimised_peak_kw)}</Pill>
          <Pill tone={s.capacity_violations > 0 ? 'alert' : 'neutral'}>
            capacity violations: {s.capacity_violations ?? '—'}
          </Pill>
        </div>

        {run.allocationsMissing && (
          <div className="mb-4 flex gap-2 rounded-xl bg-white/5 p-3 text-xs text-frost-muted">
            <InfoIcon size={14} className="mt-0.5 shrink-0 text-frost-ice" aria-hidden="true" />
            This data has no per-slot allocations for the uncontrolled run, so only the baseline is drawn. Its peak
            and violation count above come from the schedule.
          </div>
        )}

        <LoadChart series={series} />
      </Card>

      <Card title="Slot table" subtitle="The same numbers as the chart (kW)">
        <details>
          <summary className="cursor-pointer text-xs text-frost-accent">Show {series.length} slots</summary>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full min-w-[640px] text-left text-xs">
              <thead className="text-frost-muted">
                <tr>
                  {['Time', 'Baseline', 'Uncertainty', 'Flexible', 'Safe total', 'Capacity', 'Headroom', ''].map((h) => (
                    <th key={h} className="px-2 py-2 font-medium">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {series.map((d) => (
                  <tr key={d.slot} className="border-t border-white/5">
                    <td className="px-2 py-1.5 text-frost-ice">{d.label}</td>
                    <td className="px-2 py-1.5">{d.baseline.toFixed(1)}</td>
                    <td className="px-2 py-1.5">{d.uncertainty.toFixed(1)}</td>
                    <td className="px-2 py-1.5">{d.flexible.toFixed(1)}</td>
                    <td className="px-2 py-1.5">{d.safeTotal.toFixed(1)}</td>
                    <td className="px-2 py-1.5">{d.capacity.toFixed(1)}</td>
                    <td className={`px-2 py-1.5 ${d.over ? 'text-frost-alert' : ''}`}>{d.headroom.toFixed(1)}</td>
                    <td className="px-2 py-1.5">
                      {d.over ? (
                        <Pill tone="alert">over</Pill>
                      ) : d.near ? (
                        <Pill tone="warn">near</Pill>
                      ) : null}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </Card>
    </div>
  );
}
