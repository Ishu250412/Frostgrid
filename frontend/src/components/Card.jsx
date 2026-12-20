export function Card({ title, subtitle, action, className = '', children }) {
  return (
    <section
      className={`rounded-2xl bg-frost-card p-4 shadow-lg shadow-black/20 ring-1 ring-white/5 sm:p-5 ${className}`}
    >
      {(title || action) && (
        <header className="mb-4 flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            {title && <h2 className="text-sm font-semibold text-frost-text">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-xs text-frost-muted">{subtitle}</p>}
          </div>
          {action}
        </header>
      )}
      {children}
    </section>
  );
}

const PILL_TONES = {
  accent: 'bg-frost-accent/15 text-frost-accent ring-frost-accent/30',
  warn: 'bg-frost-warn/15 text-frost-warn ring-frost-warn/30',
  alert: 'bg-frost-alert/15 text-frost-alert ring-frost-alert/40',
  ice: 'bg-frost-ice/10 text-frost-ice ring-frost-ice/25',
  neutral: 'bg-white/5 text-frost-muted ring-white/10',
};

export function Pill({ tone = 'neutral', icon: Icon, children, className = '' }) {
  return (
    <span
      className={`inline-flex items-center gap-1 whitespace-nowrap rounded-full px-2 py-0.5 text-[11px] font-medium ring-1 ${PILL_TONES[tone] ?? PILL_TONES.neutral} ${className}`}
    >
      {Icon && <Icon size={12} aria-hidden="true" />}
      {children}
    </span>
  );
}

const STATUS_TONES = { OPTIMAL: 'accent', FEASIBLE: 'ice', INFEASIBLE: 'alert', ERROR: 'alert' };

export function StatusBadge({ status }) {
  if (!status) return <Pill>no status</Pill>;
  return <Pill tone={STATUS_TONES[status] ?? 'neutral'}>{status}</Pill>;
}

export function KpiCard({ label, value, icon: Icon, pill, hint }) {
  return (
    <div className="flex flex-col gap-2 rounded-2xl bg-frost-card p-4 shadow-lg shadow-black/20 ring-1 ring-white/5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-frost-muted">{label}</span>
        {Icon && (
          <span className="rounded-lg bg-white/5 p-1.5 text-frost-ice">
            <Icon size={14} aria-hidden="true" />
          </span>
        )}
      </div>
      <div className="text-2xl font-semibold tracking-tight text-frost-text">{value}</div>
      <div className="flex min-h-5 flex-wrap items-center gap-2">
        {pill}
        {hint && <span className="text-[11px] text-frost-muted">{hint}</span>}
      </div>
    </div>
  );
}

export function EmptyState({ children }) {
  return <p className="rounded-xl bg-white/5 p-4 text-sm text-frost-muted">{children}</p>;
}
