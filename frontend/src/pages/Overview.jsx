import { Gauge, IndianRupee, ShieldAlert, TrendingDown, TrendingUp, Zap } from 'lucide-react';
import AlertBanner from '../components/AlertBanner.jsx';
import TrendChart from '../components/TrendChart.jsx';
import { Card, KpiCard, Pill, StatusBadge } from '../components/Card.jsx';
import { buildSeries, slotLabels, tightestSlot } from '../lib/series.js';
import { fmtInr, fmtKw, fmtMs, fmtPct, pctChange, runLabel } from '../lib/format.js';
import { COLORS, NEAR_CAPACITY_SHARE } from '../theme.js';

function Info({ label, children }) {
  return (
    <div className="flex justify-between gap-3 border-b border-white/5 py-1.5 text-xs last:border-0">
      <dt className="text-frost-muted">{label}</dt>
      <dd className="min-w-0 break-all text-right text-frost-text">{children}</dd>
    </div>
  );
}

export default function Overview({ scenario }) {
  const primary = scenario.runs[scenario.primaryKey];
  const before = scenario.beforeKey ? scenario.runs[scenario.beforeKey] : null;
  const compare = scenario.compareKey ? scenario.runs[scenario.compareKey] : null;
  if (!primary?.schedule) return <Card title="Overview">No schedule in this data.</Card>;

  const s = primary.schedule;
  const d = s.diagnostics ?? {};
  const labels = slotLabels(primary.forecast);
  const series = buildSeries(primary);
  const compareSeries = compare ? buildSeries(compare) : [];
  const tight = tightestSlot(series);

  const chartData = series.map((row, t) => ({
    label: row.label,
    optimised: row.pointTotal,
    compare: compareSeries[t]?.pointTotal ?? null,
    capacity: row.capacity,
  }));
  const chartLines = [
    ...(compare ? [{ key: 'compare', name: runLabel(compare.key), color: COLORS.ice, dashed: true }] : []),
    { key: 'optimised', name: runLabel(primary.key), color: COLORS.accent, area: true },
  ];

  const vBefore = before?.schedule?.capacity_violations;
  const vAfter = s.capacity_violations;
  const costBefore = before?.schedule?.diagnostics?.energy_cost_inr;
  const costAfter = d.energy_cost_inr;
  const costDelta = pctChange(costBefore, costAfter);
  const reduction = s.peak_reduction_percent;
  const nearShare = Math.round(NEAR_CAPACITY_SHARE * 100);

  return (
    <div className="space-y-5">
      <AlertBanner run={primary} labels={labels} />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-6">
        <KpiCard
          label="Uncontrolled peak"
          icon={Zap}
          value={fmtKw(s.original_peak_kw)}
          hint="appliances at requested times"
        />
        <KpiCard
          label="Optimised peak"
          icon={Gauge}
          value={fmtKw(s.optimised_peak_kw)}
          pill={
            reduction != null && reduction > 0 ? (
              <Pill tone="accent" icon={TrendingDown}>
                −{fmtPct(reduction)}
              </Pill>
            ) : null
          }
          hint={runLabel(primary.key)}
        />
        <KpiCard
          label="Peak reduction"
          icon={TrendingDown}
          value={fmtPct(reduction)}
          pill={<StatusBadge status={s.status} />}
        />
        <KpiCard
          label="Capacity violations"
          icon={ShieldAlert}
          value={
            <span>
              {vBefore ?? '—'} <span className="text-frost-muted">→</span>{' '}
              <span className={vAfter > 0 ? 'text-frost-alert' : ''}>{vAfter ?? '—'}</span>
            </span>
          }
          pill={
            vAfter == null ? null : vAfter > 0 ? (
              <Pill tone="alert">{vAfter} slot(s) over</Pill>
            ) : (
              <Pill tone="accent">none after</Pill>
            )
          }
          hint="before → after, safe load"
        />
        <KpiCard
          label="Energy cost"
          icon={IndianRupee}
          value={fmtInr(costAfter)}
          pill={
            costDelta == null ? null : (
              <Pill tone={costDelta <= 0 ? 'accent' : 'ice'} icon={costDelta <= 0 ? TrendingDown : TrendingUp}>
                {costDelta > 0 ? '+' : ''}
                {costDelta.toFixed(1)}% vs before
              </Pill>
            )
          }
          hint={costBefore != null ? `before ${fmtInr(costBefore)}` : 'flexible load, synthetic tariff'}
        />
        <KpiCard
          label="Tightest slot headroom"
          icon={Gauge}
          value={tight ? fmtKw(tight.headroom) : '—'}
          pill={
            tight ? (
              <Pill tone={tight.over ? 'alert' : tight.near ? 'warn' : 'neutral'}>
                {tight.over ? 'over capacity' : tight.near ? `≥${nearShare}% of capacity` : 'ok'} at {tight.label}
              </Pill>
            ) : null
          }
        />
      </div>

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-3">
        <Card
          className="xl:col-span-2"
          title="Point load over the horizon"
          subtitle="Baseline forecast + flexible load (the basis of the peak metrics)"
        >
          <TrendChart data={chartData} lines={chartLines} height={260} />
        </Card>

        <Card title="Run summary" subtitle={scenario.description}>
          <dl>
            <Info label="Status">
              <StatusBadge status={s.status} />
            </Info>
            <Info label="Strategy">{s.strategy}</Info>
            <Info label="Schedule version">v{s.schedule_version}</Info>
            <Info label="Forecast">{s.forecast_id}</Info>
            <Info label="Model">{primary.forecast?.model_version ?? '—'}</Info>
            <Info label="Generated">{primary.forecast?.generated_at ?? '—'}</Info>
            <Info label="Solve time">{fmtMs(d.solve_time_ms)}</Info>
          </dl>
          {d.message && <p className="mt-3 break-words text-xs text-frost-muted">{d.message}</p>}
        </Card>
      </div>
    </div>
  );
}
