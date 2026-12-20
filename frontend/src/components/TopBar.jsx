import { Building2, ChevronRight, Database, Menu } from 'lucide-react';
import { prettyId } from '../lib/format.js';

export default function TopBar({
  facilityId,
  pageLabel,
  simulated,
  scenarios,
  scenarioId,
  onScenarioChange,
  onOpenNav,
}) {
  return (
    <header className="sticky top-0 z-20 border-b border-white/5 bg-frost-bg/85 backdrop-blur">
      <div className="flex flex-wrap items-center gap-3 px-4 py-3 sm:px-6">
        <button
          type="button"
          className="rounded-lg p-2 text-frost-muted hover:bg-white/5 lg:hidden"
          onClick={onOpenNav}
          aria-label="Open navigation"
        >
          <Menu size={20} />
        </button>

        <div className="min-w-0 flex-1">
          <nav aria-label="Breadcrumb" className="flex items-center gap-1 text-xs text-frost-muted">
            <span>FrostGrid</span>
            <ChevronRight size={12} aria-hidden="true" />
            <span>{facilityId}</span>
            <ChevronRight size={12} aria-hidden="true" />
            <span className="text-frost-ice">{pageLabel}</span>
          </nav>
          <div className="mt-0.5 flex flex-wrap items-center gap-2">
            <Building2 size={16} className="text-frost-ice" aria-hidden="true" />
            <h1 className="truncate text-lg font-semibold text-frost-text">Hostel {facilityId}</h1>
            {simulated && (
              <span className="inline-flex items-center gap-1 rounded-full bg-frost-warn/15 px-2 py-0.5 text-[11px] font-medium text-frost-warn ring-1 ring-frost-warn/30">
                <Database size={11} aria-hidden="true" />
                Simulated data
              </span>
            )}
          </div>
        </div>

        <label className="flex items-center gap-2 text-xs text-frost-muted">
          <span className="hidden sm:inline">Scenario</span>
          <select
            value={scenarioId ?? ''}
            onChange={(e) => onScenarioChange(e.target.value)}
            className="rounded-xl border border-white/10 bg-frost-card px-3 py-2 text-sm text-frost-text outline-none focus:border-frost-accent"
          >
            {scenarios.map((s) => (
              <option key={s.id} value={s.id}>
                {prettyId(s.id)}
              </option>
            ))}
          </select>
        </label>
      </div>
    </header>
  );
}
