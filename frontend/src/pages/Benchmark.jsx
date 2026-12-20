import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import ChartTooltip from '../components/ChartTooltip.jsx';
import { Card, EmptyState, StatusBadge } from '../components/Card.jsx';
import { fmtInr, fmtKw, fmtMs, fmtPct, prettyId, runLabel } from '../lib/format.js';
import { COLORS, STRATEGY_COLORS } from '../theme.js';

function ResultsTable({ rows, keys }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[860px] text-left text-xs">
        <thead className="text-frost-muted">
          <tr>
            {['Scenario', 'Strategy', 'Status', 'Peak', 'Reduction', 'Violations', 'Cost', 'Delay', 'Weighted delay', 'Solve time'].map(
              (h) => (
                <th key={h} className="px-2 py-2 font-medium">
                  {h}
                </th>
              ),
            )}
          </tr>
        </thead>
        <tbody>
          {rows.flatMap((sc) =>
            keys
              .filter((k) => sc.results?.[k])
              .map((k, i) => {
                const r = sc.results[k];
                return (
                  <tr key={`${sc.scenario}-${k}`} className={i === 0 ? 'border-t border-white/10' : ''}>
                    <td className="px-2 py-1.5 text-frost-ice">{i === 0 ? prettyId(sc.scenario) : ''}</td>
                    <td className="px-2 py-1.5 text-frost-text">{runLabel(k)}</td>
                    <td className="px-2 py-1.5">
                      <StatusBadge status={r.status} />
                    </td>
                    <td className="px-2 py-1.5">{fmtKw(r.peak_kw)}</td>
                    <td className="px-2 py-1.5">{fmtPct(r.peak_reduction_percent)}</td>
                    <td className={`px-2 py-1.5 ${r.capacity_violations > 0 ? 'text-frost-alert' : ''}`}>
                      {r.capacity_violations ?? '—'}
                    </td>
                    <td className="px-2 py-1.5">{fmtInr(r.energy_cost_inr)}</td>
                    <td className="px-2 py-1.5">{r.total_delay_slots ?? '—'}</td>
                    <td className="px-2 py-1.5">{r.priority_weighted_delay_slots ?? '—'}</td>
                    <td className="px-2 py-1.5">{fmtMs(r.solve_time_ms)}</td>
                  </tr>
                );
              }),
          )}
        </tbody>
      </table>
    </div>
  );
}

export default function Benchmark({ benchmark }) {
  if (!benchmark?.scenarios?.length) {
    return (
      <Card title="Benchmark">
        <EmptyState>No benchmark data (src/mock/benchmark.json).</EmptyState>
      </Card>
    );
  }
  const strategies = benchmark.strategies ?? ['uncontrolled', 'greedy', 'milp'];
  const chartData = benchmark.scenarios.map((sc) => {
    const row = { label: prettyId(sc.scenario) };
    for (const k of strategies) row[k] = sc.results?.[k]?.peak_kw ?? null;
    return row;
  });
  const missing = benchmark.scenarios.flatMap((sc) =>
    strategies.filter((k) => sc.results?.[k] && sc.results[k].peak_kw == null).map((k) => `${prettyId(sc.scenario)} / ${runLabel(k)}`),
  );
  const replanKeys = ['previous', 'keep_previous', 'uncontrolled', 'greedy', 'milp'];

  return (
    <div className="space-y-5">
      <Card
        title="Peak load by strategy"
        subtitle={`Point baseline + flexible load · source: ${benchmark.source ?? '—'}`}
      >
        <div className="mb-3 flex flex-wrap gap-x-4 gap-y-1">
          {strategies.map((k) => (
            <span key={k} className="inline-flex items-center gap-1.5 text-xs text-frost-muted">
              <span className="h-2.5 w-2.5 rounded-sm" style={{ background: STRATEGY_COLORS[k] ?? COLORS.muted }} aria-hidden="true" />
              {runLabel(k)}
            </span>
          ))}
        </div>
        <div style={{ height: 320 }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 8, right: 8, left: 0, bottom: 0 }} barGap={2} barCategoryGap="22%">
              <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="label"
                tick={{ fill: COLORS.muted, fontSize: 11 }}
                tickLine={false}
                axisLine={{ stroke: COLORS.grid }}
                interval={0}
                angle={-20}
                textAnchor="end"
                height={56}
              />
              <YAxis tick={{ fill: COLORS.muted, fontSize: 11 }} tickLine={false} axisLine={false} width={44} unit=" kW" />
              <Tooltip content={<ChartTooltip showFlags={false} />} cursor={{ fill: 'rgba(255,255,255,0.05)' }} />
              {strategies.map((k) => (
                <Bar
                  key={k}
                  dataKey={k}
                  name={runLabel(k)}
                  fill={STRATEGY_COLORS[k] ?? COLORS.muted}
                  radius={[4, 4, 0, 0]}
                  isAnimationActive={false}
                />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
        {missing.length > 0 && (
          <p className="mt-2 text-xs text-frost-muted">No bar where no valid schedule exists: {missing.join(', ')}.</p>
        )}
      </Card>

      <Card title="Strategy comparison" subtitle={`Currency: ${benchmark.currency ?? '—'}`}>
        <ResultsTable rows={benchmark.scenarios} keys={strategies} />
      </Card>

      {benchmark.replanning?.length > 0 && (
        <Card title="Replanning" subtitle="Previous plan, keeping it, and replanning under the new forecast">
          <ResultsTable rows={benchmark.replanning} keys={replanKeys} />
        </Card>
      )}
    </div>
  );
}
