import { ArrowRight, Lock, RefreshCw } from 'lucide-react';
import AlertBanner from '../components/AlertBanner.jsx';
import GanttChart from '../components/GanttChart.jsx';
import TrendChart from '../components/TrendChart.jsx';
import { Card, EmptyState, KpiCard, Pill, StatusBadge } from '../components/Card.jsx';
import { buildSeries, slotLabels } from '../lib/series.js';
import { fmtInr, fmtKw, fmtMs, fmtPct, hourLabel, runLabel } from '../lib/format.js';
import { COLORS } from '../theme.js';

const REPLAN_SCENARIO = 'cold_wave_midday';

function IdList({ title, ids, icon: Icon, tone }) {
  return (
    <div>
      <div className="mb-1.5 text-xs font-medium text-frost-muted">
        {title} ({ids.length})
      </div>
      {ids.length === 0 ? (
        <span className="text-xs text-frost-muted">none</span>
      ) : (
        <div className="flex flex-wrap gap-1.5">
          {ids.map((id) => (
            <Pill key={id} tone={tone} icon={Icon}>
              {id}
            </Pill>
          ))}
        </div>
      )}
    </div>
  );
}

export default function Replanning({ scenario, scenarios, onScenarioChange }) {
  if (!scenario.replan) {
    const available = scenarios.some((s) => s.id === REPLAN_SCENARIO);
    return (
      <Card title="Replanning" subtitle="Shown for replan scenarios">
        <EmptyState>
          The scenario “{scenario.id}” is a single schedule. Replanning compares a published plan with a new plan made
          when a later forecast arrives.
        </EmptyState>
        {available && (
          <button
            type="button"
            onClick={() => onScenarioChange(REPLAN_SCENARIO)}
            className="mt-4 inline-flex items-center gap-2 rounded-xl bg-frost-accent px-4 py-2 text-sm font-semibold text-frost-bg hover:brightness-105"
          >
            <RefreshCw size={15} aria-hidden="true" />
            Open cold_wave_midday
          </button>
        )}
      </Card>
    );
  }

  const prev = scenario.runs.previous;
  const next = scenario.runs[scenario.primaryKey];
  const keep = scenario.runs.keep_previous ?? null;
  const unc = scenario.runs.uncontrolled ?? null;
  const ps = prev?.schedule ?? {};
  const ns = next?.schedule ?? {};
  const nd = ns.diagnostics ?? {};
  const from = nd.replanned_from ?? {};
  const labels = slotLabels(next?.forecast);

  const nextSeries = buildSeries(next);
  const keepSeries = keep ? buildSeries(keep) : [];
  const chartData = nextSeries.map((row, t) => ({
    label: row.label,
    replanned: row.safeTotal,
    keep: keepSeries[t]?.safeTotal ?? null,
    capacity: row.capacity,
  }));
  const keepOver = keepSeries.filter((d) => d.over).map((d) => d.label);

  const alternatives = ['keep_previous', 'uncontrolled', 'greedy', scenario.primaryKey]
    .filter((k, i, arr) => arr.indexOf(k) === i && scenario.runs[k])
    .map((k) => scenario.runs[k]);

  return (
    <div className="space-y-5">
      <Card
        title={
          <span className="inline-flex flex-wrap items-center gap-2">
            Schedule v{ps.schedule_version ?? '—'} <ArrowRight size={14} aria-hidden="true" /> v
            {ns.schedule_version ?? '—'}
          </span>
        }
        subtitle={scenario.description}
      >
        <div className="grid grid-cols-1 gap-3 text-xs md:grid-cols-2">
          <div className="rounded-xl bg-white/5 p-3">
            <div className="text-frost-muted">Previous</div>
            <div className="mt-1 break-all text-frost-text">{from.forecast_id ?? ps.forecast_id}</div>
            <div className="text-frost-muted">
              starts {hourLabel(scenario.replan.previousForecastStart)} · <StatusBadge status={ps.status} />
            </div>
          </div>
          <div className="rounded-xl bg-white/5 p-3">
            <div className="text-frost-muted">Replanned</div>
            <div className="mt-1 break-all text-frost-text">{ns.forecast_id}</div>
            <div className="text-frost-muted">
              starts {labels[0] ?? '—'} · shifted {from.shift_slots ?? '—'} slot(s) · <StatusBadge status={ns.status} />
            </div>
          </div>
        </div>
      </Card>

      <AlertBanner run={next} labels={labels} />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard
          label="Peak, previous plan (v1)"
          value={fmtKw(ps.optimised_peak_kw)}
          hint={`its own horizon from ${hourLabel(scenario.replan.previousForecastStart)}`}
        />
        <KpiCard
          label="Peak, replanned (v2)"
          value={fmtKw(ns.optimised_peak_kw)}
          pill={ns.peak_reduction_percent != null ? <Pill tone="accent">−{fmtPct(ns.peak_reduction_percent)} vs uncontrolled</Pill> : null}
        />
        <KpiCard
          label="Violations: keep previous → replanned"
          value={
            <span>
              <span className={keep?.schedule?.capacity_violations > 0 ? 'text-frost-alert' : ''}>
                {keep?.schedule?.capacity_violations ?? '—'}
              </span>{' '}
              <span className="text-frost-muted">→</span>{' '}
              <span className={ns.capacity_violations > 0 ? 'text-frost-alert' : ''}>{ns.capacity_violations ?? '—'}</span>
            </span>
          }
          hint="under the new forecast"
        />
        <KpiCard
          label="Violations if uncontrolled"
          value={<span className={unc?.schedule?.capacity_violations > 0 ? 'text-frost-alert' : ''}>{unc?.schedule?.capacity_violations ?? '—'}</span>}
          hint="appliances at requested times"
        />
      </div>

      <Card
        title="Keep previous plan vs replanned"
        subtitle="Safe load (baseline + uncertainty margin + flexible load) under the new forecast"
      >
        <TrendChart
          data={chartData}
          lines={[
            ...(keep ? [{ key: 'keep', name: 'Keep previous plan', color: COLORS.ice, dashed: true }] : []),
            { key: 'replanned', name: `Replanned (${runLabel(next?.key)})`, color: COLORS.accent, area: true },
          ]}
        />
        {keep && (
          <p className="mt-3 text-xs text-frost-muted">
            {keepOver.length ? (
              <>
                <span className="font-semibold text-frost-alert">Keeping the previous plan is over capacity at: </span>
                <span className="text-frost-text">{keepOver.join(', ')}</span>
              </>
            ) : (
              'Keeping the previous plan stays within capacity.'
            )}
          </p>
        )}
      </Card>

      <Card title="What happened to each appliance">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <IdList title="Locked (kept in place)" ids={nd.locked_appliances ?? []} icon={Lock} tone="warn" />
          <IdList title="Rescheduled" ids={nd.rescheduled_appliances ?? []} tone="accent" />
          <IdList title="Executed (dropped)" ids={nd.executed_appliances ?? []} tone="ice" />
          <IdList title="Missed" ids={nd.missed_appliances ?? []} tone="alert" />
        </div>
      </Card>

      <Card title="Replanned schedule (v2)" subtitle="Locked appliances keep their remaining slots">
        <GanttChart run={next} />
      </Card>

      <Card title="Alternatives under the new forecast">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[720px] text-left text-xs">
            <thead className="text-frost-muted">
              <tr>
                {['Option', 'Status', 'Peak', 'Violations', 'Cost', 'Delay (slots)', 'Weighted delay', 'Solve time'].map((h) => (
                  <th key={h} className="px-2 py-2 font-medium">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {alternatives.map((r) => {
                const s = r.schedule ?? {};
                const d = s.diagnostics ?? {};
                return (
                  <tr key={r.key} className="border-t border-white/5">
                    <td className="px-2 py-1.5 text-frost-text">{runLabel(r.key)}</td>
                    <td className="px-2 py-1.5">
                      <StatusBadge status={s.status} />
                    </td>
                    <td className="px-2 py-1.5">{fmtKw(s.optimised_peak_kw)}</td>
                    <td className={`px-2 py-1.5 ${s.capacity_violations > 0 ? 'text-frost-alert' : ''}`}>
                      {s.capacity_violations ?? '—'}
                    </td>
                    <td className="px-2 py-1.5">{fmtInr(d.energy_cost_inr)}</td>
                    <td className="px-2 py-1.5">{d.total_delay_slots ?? '—'}</td>
                    <td className="px-2 py-1.5">{d.priority_weighted_delay_slots ?? '—'}</td>
                    <td className="px-2 py-1.5">{fmtMs(d.solve_time_ms)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-frost-muted">
          Cost and delay cover the rescheduled appliances only; locked load counts in peaks and violations.
        </p>
      </Card>
    </div>
  );
}
