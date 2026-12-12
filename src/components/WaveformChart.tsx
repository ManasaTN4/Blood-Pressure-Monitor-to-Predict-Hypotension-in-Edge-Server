import React, { useMemo, useState } from 'react';
import { AlertState, VitalReading } from '../lib/hypotensionModel';

export interface HistoryPoint {
  reading: VitalReading;
  state: AlertState;
  probability: number;
}

interface WaveformChartProps {
  history: HistoryPoint[];
  thresholdMmhg?: number;
}

export const WaveformChart: React.FC<WaveformChartProps> = ({
  history,
  thresholdMmhg = 65,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 820;
  const height = 310;
  const pad = { top: 24, right: 24, bottom: 38, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const yMin = 35;
  const yMax = 155;
  const yTicks = [40, 65, 80, 100, 120, 140];

  const displayCount = Math.max(20, history.length);
  const startIdx = Math.max(0, history.length - 60);
  const visible = useMemo(() => history.slice(startIdx), [history, startIdx]);

  const xScale = (idx: number) => {
    const denom = Math.max(19, visible.length - 1);
    return pad.left + (idx / denom) * plotW;
  };

  const yScale = (val: number) => {
    const clamped = Math.max(yMin, Math.min(yMax, val));
    return pad.top + ((yMax - clamped) / (yMax - yMin)) * plotH;
  };

  const buildPath = (getter: (p: HistoryPoint) => number) => {
    if (visible.length === 0) return '';
    return visible
      .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${xScale(i).toFixed(1)} ${yScale(getter(pt)).toFixed(1)}`)
      .join(' ');
  };

  const sbpPath = useMemo(() => buildPath((p) => p.reading.sbp), [visible]);
  const dbpPath = useMemo(() => buildPath((p) => p.reading.dbp), [visible]);
  const mapPath = useMemo(() => buildPath((p) => p.reading.map), [visible]);

  const thresholdY = yScale(thresholdMmhg);

  // Highlight last 10 readings window
  const windowLen = Math.min(10, visible.length);
  const windowStartIdx = visible.length - windowLen;
  const windowX1 = visible.length > 0 ? xScale(windowStartIdx) : 0;
  const windowX2 = visible.length > 0 ? xScale(visible.length - 1) : 0;

  const activePoint =
    hoverIdx !== null && visible[hoverIdx]
      ? visible[hoverIdx]
      : visible.length > 0
      ? visible[visible.length - 1]
      : null;

  const activeX =
    hoverIdx !== null && visible[hoverIdx]
      ? xScale(hoverIdx)
      : visible.length > 0
      ? xScale(visible.length - 1)
      : null;

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (visible.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const denom = Math.max(19, visible.length - 1);
    const rawIdx = Math.round(((relX - pad.left) / plotW) * denom);
    if (rawIdx >= 0 && rawIdx < visible.length) {
      setHoverIdx(rawIdx);
    } else {
      setHoverIdx(null);
    }
  };

  return (
    <div className="relative bg-white border border-slate-200 rounded-lg p-4">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Real-Time Hemodynamic Waveform
          </h3>
          <p className="text-xs text-slate-500">
            1 reading = 1 simulated minute · Trailing 10-reading feature window shaded
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs text-slate-600">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-slate-400 inline-block" />
            SBP
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-blue-600 inline-block" />
            MAP
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-slate-400/70 border-t border-dashed border-slate-500 inline-block" />
            DBP
          </span>
          <span className="inline-flex items-center gap-1.5 text-rose-700 font-medium">
            <span className="w-3 border-t border-dashed border-rose-600 inline-block" />
            65 mmHg Limit
          </span>
        </div>
      </div>

      {visible.length === 0 ? (
        <div className="h-[270px] flex flex-col items-center justify-center border border-dashed border-slate-200 rounded bg-slate-50/70 text-center px-6">
          <p className="text-sm font-medium text-slate-700">
            Edge Buffer Cleared (0 / 10 readings)
          </p>
          <p className="text-xs text-slate-500 mt-1 max-w-md">
            Start the virtual monitor stream or inject a manual SBP/DBP reading to populate the sliding window and compute MAP.
          </p>
        </div>
      ) : (
        <div className="relative">
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="w-full h-auto select-none cursor-crosshair overflow-visible"
            onMouseMove={handleMouseMove}
            onMouseLeave={() => setHoverIdx(null)}
            role="img"
            aria-label="Real-time systolic, diastolic, and mean arterial pressure chart"
          >
            {/* Hypotension danger zone below 65 mmHg */}
            <rect
              x={pad.left}
              y={thresholdY}
              width={plotW}
              height={pad.top + plotH - thresholdY}
              fill="#FFF1F2"
              opacity={0.75}
            />

            {/* Trailing 10-reading sliding window highlight */}
            {visible.length >= 2 && (
              <rect
                x={windowX1}
                y={pad.top}
                width={Math.max(4, windowX2 - windowX1)}
                height={plotH}
                fill="#EFF6FF"
                opacity={0.75}
              />
            )}

            {/* Horizontal grid lines */}
            {yTicks.map((tick) => {
              const y = yScale(tick);
              const isThreshold = tick === thresholdMmhg;
              return (
                <g key={tick}>
                  <line
                    x1={pad.left}
                    y1={y}
                    x2={pad.left + plotW}
                    y2={y}
                    stroke={isThreshold ? '#E11D48' : '#E2E8F0'}
                    strokeWidth={isThreshold ? 1.5 : 1}
                    strokeDasharray={isThreshold ? '5 4' : undefined}
                  />
                  <text
                    x={pad.left - 8}
                    y={y + 4}
                    textAnchor="end"
                    className="text-[11px] font-mono tabular-nums"
                    fill={isThreshold ? '#BE123C' : '#64748B'}
                  >
                    {tick}
                  </text>
                </g>
              );
            })}

            {/* Axis label */}
            <text
              x={14}
              y={pad.top + plotH / 2}
              transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
              textAnchor="middle"
              className="text-[10px] font-mono fill-slate-400"
            >
              mmHg
            </text>

            {/* X-axis ticks */}
            {visible.map((pt, i) => {
              const step = visible.length > 35 ? 10 : 5;
              if (pt.reading.minute % step !== 0 && i !== 0 && i !== visible.length - 1) {
                return null;
              }
              const x = xScale(i);
              return (
                <g key={`xtick-${pt.reading.minute}-${i}`}>
                  <line
                    x1={x}
                    y1={pad.top + plotH}
                    x2={x}
                    y2={pad.top + plotH + 4}
                    stroke="#CBD5E1"
                  />
                  <text
                    x={x}
                    y={pad.top + plotH + 18}
                    textAnchor="middle"
                    className="text-[11px] font-mono tabular-nums fill-slate-500"
                  >
                    {pt.reading.minute}m
                  </text>
                </g>
              );
            })}

            {/* Window label */}
            {visible.length >= 2 && (
              <text
                x={(windowX1 + windowX2) / 2}
                y={pad.top + 14}
                textAnchor="middle"
                className="text-[10px] font-mono fill-blue-700"
              >
                10-reading buffer ({windowLen}/10)
              </text>
            )}

            {/* SBP & DBP series */}
            <path d={sbpPath} fill="none" stroke="#94A3B8" strokeWidth={1.5} />
            <path
              d={dbpPath}
              fill="none"
              stroke="#94A3B8"
              strokeWidth={1.5}
              strokeDasharray="3 3"
            />

            {/* MAP primary series */}
            <path
              d={mapPath}
              fill="none"
              stroke="#2563EB"
              strokeWidth={2.5}
              strokeLinejoin="round"
            />

            {/* Alert markers on MAP points */}
            {visible.map((pt, i) => {
              if (pt.state === 'STABLE') return null;
              const cx = xScale(i);
              const cy = yScale(pt.reading.map);
              const fill = pt.state === 'HYPOTENSION_NOW' ? '#E11D48' : '#D97706';
              return (
                <circle
                  key={`alert-${i}`}
                  cx={cx}
                  cy={cy}
                  r={3.5}
                  fill={fill}
                  stroke="#FFFFFF"
                  strokeWidth={1.25}
                />
              );
            })}

            {/* Crosshair vertical line */}
            {activeX !== null && activePoint && (
              <g>
                <line
                  x1={activeX}
                  y1={pad.top}
                  x2={activeX}
                  y2={pad.top + plotH}
                  stroke="#64748B"
                  strokeWidth={1}
                  strokeDasharray="2 2"
                />
                <circle
                  cx={activeX}
                  cy={yScale(activePoint.reading.map)}
                  r={4.5}
                  fill={
                    activePoint.state === 'HYPOTENSION_NOW'
                      ? '#E11D48'
                      : activePoint.state === 'RISK_NEXT_5_MIN'
                      ? '#D97706'
                      : '#2563EB'
                  }
                  stroke="#FFFFFF"
                  strokeWidth={1.5}
                />
              </g>
            )}

            {/* Chart frame bottom */}
            <line
              x1={pad.left}
              y1={pad.top + plotH}
              x2={pad.left + plotW}
              y2={pad.top + plotH}
              stroke="#CBD5E1"
            />
          </svg>

          {/* Compact HUD Probe */}
          {activePoint && (
            <div className="mt-2 flex flex-wrap items-center justify-between gap-3 px-3 py-2 bg-slate-50 border border-slate-200 rounded text-xs font-mono tabular-nums text-slate-700">
              <div className="flex flex-wrap items-center gap-4">
                <span>
                  <span className="text-slate-400">MIN</span>{' '}
                  <strong className="text-slate-900">{activePoint.reading.minute}</strong>
                </span>
                <span>
                  <span className="text-slate-400">SBP/DBP</span>{' '}
                  <strong className="text-slate-900">
                    {activePoint.reading.sbp}/{activePoint.reading.dbp}
                  </strong>{' '}
                  mmHg
                </span>
                <span>
                  <span className="text-slate-400">MAP</span>{' '}
                  <strong className="text-blue-700">
                    {activePoint.reading.map.toFixed(1)}
                  </strong>{' '}
                  mmHg
                </span>
                <span>
                  <span className="text-slate-400">P(RISK)</span>{' '}
                  <strong className="text-slate-900">
                    {(activePoint.probability * 100).toFixed(1)}%
                  </strong>
                </span>
              </div>
              <span
                className={
                  activePoint.state === 'HYPOTENSION_NOW'
                    ? 'font-semibold text-rose-700'
                    : activePoint.state === 'RISK_NEXT_5_MIN'
                    ? 'font-semibold text-amber-700'
                    : 'font-semibold text-emerald-700'
                }
              >
                {activePoint.state}
              </span>
            </div>
          )}

          {displayCount > 60 && (
            <p className="text-[11px] text-slate-400 mt-1 text-right font-mono">
              Showing most recent 60 of {displayCount} readings
            </p>
          )}
        </div>
      )}
    </div>
  );
};
