import { ShieldAlert } from 'lucide-react';

// Red banner for a run with baseline overload, locked-load overload, or an INFEASIBLE/ERROR status.
export default function AlertBanner({ run, labels = [] }) {
  const schedule = run?.schedule;
  if (!schedule) return null;
  const diag = schedule.diagnostics ?? {};
  const baseline = diag.baseline_overload_slots ?? [];
  const locked = diag.locked_overload_slots ?? [];
  const failed = schedule.status === 'INFEASIBLE' || schedule.status === 'ERROR';
  if (!baseline.length && !locked.length && !failed) return null;

  const slotText = (slots) => slots.map((t) => labels[t] ?? `slot ${t}`).join(', ');
  const titles = [];
  if (baseline.length) titles.push('Baseline overload');
  if (locked.length) titles.push('Locked load overload');
  if (failed) titles.push(`No valid schedule (${schedule.status})`);

  return (
    <div
      role="alert"
      className="flex gap-3 rounded-2xl bg-frost-alert/15 p-4 ring-1 ring-frost-alert/50"
    >
      <ShieldAlert className="mt-0.5 shrink-0 text-frost-alert" size={20} aria-hidden="true" />
      <div className="min-w-0 space-y-1 text-sm">
        <div className="font-semibold text-frost-alert">{titles.join(' · ')}</div>
        {baseline.length > 0 && (
          <div className="text-frost-text">
            Safe baseline exceeds capacity in {baseline.length} slot{baseline.length > 1 ? 's' : ''}:{' '}
            <span className="text-frost-ice">{slotText(baseline)}</span>. No flexible load is placed there.
          </div>
        )}
        {locked.length > 0 && (
          <div className="text-frost-text">
            Safe baseline + locked load exceeds capacity in: <span className="text-frost-ice">{slotText(locked)}</span>.
          </div>
        )}
        {diag.message && <div className="break-words text-xs text-frost-muted">{diag.message}</div>}
      </div>
    </div>
  );
}
