import { useId } from 'react';
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { COLORS } from '../theme.js';
import ChartTooltip from './ChartTooltip.jsx';

// Area chart with soft gradients. `lines` = [{ key, name, color, area?, dashed? }] over `data`
// (one row per slot with a `label`). A dashed capacity line is drawn when rows have `capacity`.
export default function TrendChart({ data, lines, height = 260, showFlags = false }) {
  const uid = useId().replace(/:/g, '');
  if (!data.length) return null;
  const values = data.flatMap((d) => [d.capacity ?? 0, ...lines.map((l) => d[l.key] ?? 0)]);
  const yMax = Math.ceil((Math.max(...values) + 5) / 10) * 10;
  const hasCapacity = data.some((d) => d.capacity != null);

  return (
    <div>
      <div className="mb-3 flex flex-wrap gap-x-4 gap-y-1">
        {lines.map((l) => (
          <span key={l.key} className="inline-flex items-center gap-1.5 text-xs text-frost-muted">
            <span
              className={`w-4 border-t-2 ${l.dashed ? 'border-dashed' : ''}`}
              style={{ borderColor: l.color }}
              aria-hidden="true"
            />
            {l.name}
          </span>
        ))}
        {hasCapacity && (
          <span className="inline-flex items-center gap-1.5 text-xs text-frost-muted">
            <span className="w-4 border-t-2 border-dashed" style={{ borderColor: COLORS.text }} aria-hidden="true" />
            Capacity
          </span>
        )}
      </div>
      <div style={{ height }}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <defs>
              {lines.map((l) => (
                <linearGradient key={l.key} id={`${uid}-${l.key}`} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor={l.color} stopOpacity={0.4} />
                  <stop offset="100%" stopColor={l.color} stopOpacity={0} />
                </linearGradient>
              ))}
            </defs>
            <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
            <XAxis
              dataKey="label"
              tick={{ fill: COLORS.muted, fontSize: 11 }}
              tickLine={false}
              axisLine={{ stroke: COLORS.grid }}
              interval="preserveStartEnd"
              minTickGap={14}
            />
            <YAxis
              domain={[0, yMax]}
              tick={{ fill: COLORS.muted, fontSize: 11 }}
              tickLine={false}
              axisLine={false}
              width={44}
              unit=" kW"
            />
            <Tooltip
              content={<ChartTooltip showFlags={showFlags} />}
              cursor={{ stroke: COLORS.muted, strokeDasharray: '3 3' }}
            />
            {lines.map((l) =>
              l.area ? (
                <Area
                  key={l.key}
                  dataKey={l.key}
                  name={l.name}
                  type="monotone"
                  stroke={l.color}
                  strokeWidth={2}
                  fill={`url(#${uid}-${l.key})`}
                  dot={false}
                  activeDot={{ r: 4, stroke: COLORS.card, strokeWidth: 2 }}
                  isAnimationActive={false}
                />
              ) : (
                <Line
                  key={l.key}
                  dataKey={l.key}
                  name={l.name}
                  type="monotone"
                  stroke={l.color}
                  strokeWidth={2}
                  strokeDasharray={l.dashed ? '5 4' : undefined}
                  dot={false}
                  activeDot={{ r: 4, stroke: COLORS.card, strokeWidth: 2 }}
                  isAnimationActive={false}
                />
              ),
            )}
            {hasCapacity && (
              <Line
                dataKey="capacity"
                name="Capacity"
                type="linear"
                stroke={COLORS.text}
                strokeWidth={1.5}
                strokeDasharray="6 4"
                dot={false}
                activeDot={false}
                isAnimationActive={false}
              />
            )}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
