import { Snowflake, X } from 'lucide-react';

export default function Sidebar({ pages, current, onSelect, open, onClose, dataModeLabel }) {
  return (
    <>
      {open && (
        <button
          type="button"
          aria-label="Close navigation"
          className="fixed inset-0 z-30 bg-black/50 lg:hidden"
          onClick={onClose}
        />
      )}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-64 flex-col bg-frost-card ring-1 ring-white/5 transition-transform lg:translate-x-0 ${
          open ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex items-center justify-between px-5 py-5">
          <div className="flex items-center gap-2.5">
            <span className="rounded-xl bg-linear-to-br from-frost-accent to-frost-ice p-2 text-frost-bg">
              <Snowflake size={18} aria-hidden="true" />
            </span>
            <div>
              <div className="text-base font-semibold text-frost-text">FrostGrid</div>
              <div className="text-[11px] text-frost-muted">Winter energy scheduler</div>
            </div>
          </div>
          <button
            type="button"
            className="rounded-lg p-1 text-frost-muted hover:bg-white/5 lg:hidden"
            onClick={onClose}
            aria-label="Close navigation"
          >
            <X size={18} />
          </button>
        </div>

        <nav className="flex-1 space-y-1 px-3" aria-label="Pages">
          {pages.map(({ key, label, icon: Icon }) => {
            const active = key === current;
            return (
              <button
                key={key}
                type="button"
                onClick={() => onSelect(key)}
                aria-current={active ? 'page' : undefined}
                className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left text-sm transition-colors ${
                  active
                    ? 'bg-frost-accent text-frost-bg font-semibold shadow-md shadow-frost-accent/20'
                    : 'text-frost-muted hover:bg-white/5 hover:text-frost-text'
                }`}
              >
                <Icon size={17} aria-hidden="true" />
                {label}
              </button>
            );
          })}
        </nav>

        <div className="m-3 rounded-xl bg-white/5 p-3 text-[11px] leading-relaxed text-frost-muted">
          <div className="font-medium text-frost-ice">Data source</div>
          <div className="break-all">{dataModeLabel}</div>
        </div>
      </aside>
    </>
  );
}
