import {
  Bar,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { COLORS } from '../theme.js';
import ChartTooltip from './ChartTooltip.jsx';

function LegendItem({ color, label, dashed = false }) {
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-frost-muted">
      {dashed ? (
        <span className="w-4 border-t-2 border-dashed" style={{ borderColor: color }} aria-hidden="true" />
      ) : (
        <span className="h-2.5 w-2.5 rounded-sm" style={{ background: color }} aria-hidden="true" />
      )}
      {label}
    </span>
  );
}

// Stacked per-slot load: point baseline + uncertainty margin + flexible load = the load that
// is checked against capacity. Over-capacity slots are drawn red and listed in text below.
export default function LoadChart({ series, height = 340 }) {
  if (!series.length) return null;
  const topValue = Math.max(...series.map((d) => Math.max(d.capacity, d.safeTotal)));
  const yMax = Math.ceil((topValue + 5) / 10) * 10;
  const overSlots = series.filter((d) => d.over);

  return (
    <div>
      <div className="mb-3 flex flex-wrap gap-x-4 gap-y-1">
        <LegendItem color={COLORS.ice} label="Baseline forecast" />
        <LegendItem color={COLORS.warn} label="Uncertainty margin" />
        <LegendItem color={COLORS.accent} label="Flexible load" />
        <LegendItem color={COLORS.text} label="Capacity" dashed />
        <LegendItem color={COLORS.alert} label="Over capacity" />
      </div>
      <div style={{ height }}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={series} margin={{ top: 8, right: 8, left: 0, bottom: 0 }} barCategoryGap="16%">
            <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
            <XAxis
              dataKey="label"
              tick={{ fill: COLORS.muted, fontSize: 11 }}
              tickLine={false}
              axisLine={{ stroke: COLORS.grid }}
              interval="preserveStartEnd"
              minTickGap={10}
            />
            <YAxis
              domain={[0, yMax]}
              tick={{ fill: COLORS.muted, fontSize: 11 }}
              tickLine={false}
              axisLine={false}
              width={44}
              unit=" kW"
            />
            <Tooltip content={<ChartTooltip />} cursor={{ fill: 'rgba(255,255,255,0.05)' }} />
            <Bar dataKey="baseline" name="Baseline forecast" stackId="load" fill={COLORS.ice} isAnimationActive={false} />
            <Bar dataKey="uncertainty" name="Uncertainty margin" stackId="load" fill={COLORS.warn} isAnimationActive={false}>
              {series.map((d) => (
                <Cell key={d.slot} fill={d.over ? COLORS.alert : COLORS.warn} fillOpacity={d.over ? 0.75 : 0.7} />
              ))}
            </Bar>
            <Bar
              dataKey="flexible"
              name="Flexible load"
              stackId="load"
              fill={COLORS.accent}
              radius={[4, 4, 0, 0]}
              isAnimationActive={false}
            >
              {series.map((d) => (
                <Cell key={d.slot} fill={d.over ? COLORS.alert : COLORS.accent} />
              ))}
            </Bar>
            <Line
              dataKey="capacity"
              name="Capacity"
              type="linear"
              stroke={COLORS.text}
              strokeWidth={2}
              strokeDasharray="6 4"
              dot={false}
              activeDot={false}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-3 text-xs text-frost-muted">
        {overSlots.length === 0 ? (
          <>No slot exceeds capacity (safe baseline + flexible load).</>
        ) : (
          <>
            <span className="font-semibold text-frost-alert">Over capacity in {overSlots.length} slot(s): </span>
            <span className="text-frost-text">{overSlots.map((d) => d.label).join(', ')}</span>
          </>
        )}
      </p>
    </div>
  );
}
