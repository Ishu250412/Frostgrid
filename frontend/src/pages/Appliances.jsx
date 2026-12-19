import { useState } from 'react';
import { Lock } from 'lucide-react';
import GanttChart from '../components/GanttChart.jsx';
import StrategyToggle from '../components/StrategyToggle.jsx';
import { Card, Pill } from '../components/Card.jsx';
import { slotLabels } from '../lib/series.js';
import { toggleOptions } from '../lib/model.js';

export default function Appliances({ scenario }) {
  const options = toggleOptions(scenario);
  const [selected, setSelected] = useState(scenario.primaryKey);
  const key = scenario.runs[selected] ? selected : scenario.primaryKey;
  const run = scenario.runs[key];
  if (!run) return <Card title="Appliances">No schedule in this data.</Card>;

  const labels = slotLabels(run.forecast);
  const locked = new Set(run.lockedIds);
  const at = (t) => (Number.isInteger(t) ? labels[t] ?? `slot ${t}` : '—');

  return (
    <div className="space-y-5">
      <Card
        title="Appliance schedule"
        subtitle="Flexible loads only; essential loads are part of the baseline"
        action={<StrategyToggle options={options} value={key} onChange={setSelected} />}
      >
        {run.allocationsMissing && (
          <p className="mb-3 text-xs text-frost-muted">
            No per-slot allocations in this data for the uncontrolled run; windows and requested starts only.
          </p>
        )}
        <GanttChart run={run} />
      </Card>

      {scenario.clipped.length > 0 && (
        <Card title="Clipped windows" subtitle="Windows adjusted to fit the 24-hour horizon">
          <pre className="overflow-x-auto text-xs text-frost-muted">{JSON.stringify(scenario.clipped, null, 2)}</pre>
        </Card>
      )}

      <Card title="Appliance list" subtitle="Window times are the start of the first and last allowed slot">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[720px] text-left text-xs">
            <thead className="text-frost-muted">
              <tr>
                {['Appliance', 'Power', 'Slots', 'Window', 'Requested', 'Priority', 'Interruptible', ''].map((h) => (
                  <th key={h} className="px-2 py-2 font-medium">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {run.appliances.map((a) => (
                <tr key={a.appliance_id} className="border-t border-white/5">
                  <td className="px-2 py-1.5 text-frost-text">{a.appliance_id}</td>
                  <td className="px-2 py-1.5">{a.power_kw} kW</td>
                  <td className="px-2 py-1.5">{a.required_slots}</td>
                  <td className="px-2 py-1.5 text-frost-ice">
                    {at(a.earliest_slot)}–{at(a.latest_slot)}
                  </td>
                  <td className="px-2 py-1.5 text-frost-ice">{at(a.requested_slot)}</td>
                  <td className="px-2 py-1.5">
                    <Pill tone={a.priority === 'high' ? 'accent' : a.priority === 'medium' ? 'ice' : 'neutral'}>
                      {a.priority}
                    </Pill>
                  </td>
                  <td className="px-2 py-1.5">{a.interruptible ? 'yes' : 'no'}</td>
                  <td className="px-2 py-1.5">
                    {locked.has(a.appliance_id) && (
                      <Pill tone="warn" icon={Lock}>
                        locked
                      </Pill>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
