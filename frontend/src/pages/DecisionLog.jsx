import { Card, Pill, StatusBadge } from '../components/Card.jsx';
import { runLabel } from '../lib/format.js';

const SKIP = new Set(['message', 'replan_appliances']);

function renderValue(key, value) {
  if (value === null || value === undefined) return <span className="text-frost-muted">null</span>;
  if (Array.isArray(value)) {
    if (value.length === 0) return <span className="text-frost-muted">[]</span>;
    return value.join(', ');
  }
  if (typeof value === 'object') return <code className="break-all">{JSON.stringify(value)}</code>;
  return String(value);
}

export default function DecisionLog({ scenario }) {
  return (
    <div className="space-y-4">
      <p className="text-xs text-frost-muted">
        Every run in this scenario as returned by the scheduler: status, message and diagnostics, unmodified.
      </p>
      {scenario.order.map((key) => {
        const run = scenario.runs[key];
        const s = run.schedule ?? {};
        const d = s.diagnostics ?? {};
        return (
          <Card
            key={key}
            title={runLabel(key)}
            subtitle={`forecast ${s.forecast_id ?? '—'} · schedule v${s.schedule_version ?? '—'}`}
            action={
              <div className="flex flex-wrap items-center gap-2">
                <Pill>{s.strategy ?? '—'}</Pill>
                <StatusBadge status={s.status} />
              </div>
            }
          >
            {d.message && (
              <p
                className={`mb-3 whitespace-pre-wrap break-words rounded-xl p-3 text-xs ${
                  s.status === 'INFEASIBLE' || s.status === 'ERROR' ? 'bg-frost-alert/10 text-frost-text' : 'bg-white/5 text-frost-text'
                }`}
              >
                {d.message}
              </p>
            )}
            <dl className="grid grid-cols-1 gap-x-6 gap-y-1 text-xs sm:grid-cols-2">
              {['original_peak_kw', 'optimised_peak_kw', 'peak_reduction_percent', 'capacity_violations'].map((k) => (
                <div key={k} className="flex justify-between gap-3 border-b border-white/5 py-1">
                  <dt className="text-frost-muted">{k}</dt>
                  <dd className="text-right text-frost-text">{renderValue(k, s[k])}</dd>
                </div>
              ))}
              {Object.entries(d)
                .filter(([k]) => !SKIP.has(k))
                .map(([k, v]) => (
                  <div key={k} className="flex justify-between gap-3 border-b border-white/5 py-1">
                    <dt className="text-frost-muted">{k}</dt>
                    <dd className="min-w-0 text-right text-frost-text">{renderValue(k, v)}</dd>
                  </div>
                ))}
              {Array.isArray(d.replan_appliances) && (
                <div className="flex justify-between gap-3 border-b border-white/5 py-1">
                  <dt className="text-frost-muted">replan_appliances</dt>
                  <dd className="text-right text-frost-text">{d.replan_appliances.length} appliance(s)</dd>
                </div>
              )}
            </dl>
          </Card>
        );
      })}
    </div>
  );
}
