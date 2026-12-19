export default function StrategyToggle({ options, value, onChange, label = 'Schedule' }) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex flex-wrap rounded-xl bg-white/5 p-1">
      {options.map((o) => {
        const active = o.key === value;
        return (
          <button
            key={o.key}
            type="button"
            role="radio"
            aria-checked={active}
            onClick={() => onChange(o.key)}
            className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
              active ? 'bg-frost-accent text-frost-bg' : 'text-frost-muted hover:text-frost-text'
            }`}
          >
            {o.label}
          </button>
        );
      })}
    </div>
  );
}
