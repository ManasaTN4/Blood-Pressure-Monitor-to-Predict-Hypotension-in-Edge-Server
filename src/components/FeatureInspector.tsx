import React from 'react';
import {
  FEATURE_META,
  PredictionResult,
  VitalReading,
} from '../lib/hypotensionModel';

interface FeatureInspectorProps {
  windowReadings: VitalReading[];
  prediction: PredictionResult;
  threshold: number;
}

export const FeatureInspector: React.FC<FeatureInspectorProps> = ({
  windowReadings,
  prediction,
  threshold,
}) => {
  const latest = windowReadings[windowReadings.length - 1];
  const maxAbsContrib = Math.max(
    0.5,
    ...prediction.contributions.map((c) => Math.abs(c.contribution))
  );

  return (
    <section
      id="feature-pipeline"
      className="bg-white border border-slate-200 rounded-lg p-6 space-y-6"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            02. MAP Estimation & 10-Reading Feature Extraction
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Steps 3–5 · Converts raw SBP/DBP into MAP, computes 6 sliding-window features, and scores logistic log-odds.
          </p>
        </div>
        <div className="text-xs font-mono tabular-nums text-slate-600">
          Buffer: {windowReadings.length}/10 readings · Decision threshold:{' '}
          {(threshold * 100).toFixed(0)}%
        </div>
      </div>

      {/* Step 3: Live MAP Equation */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-5 bg-slate-50 border border-slate-200 rounded-lg p-4 flex flex-col justify-between">
          <div>
            <div className="text-xs font-medium text-slate-500">
              Step 3 · Mean Arterial Pressure Estimator
            </div>
            <div className="mt-2 font-mono text-sm text-slate-800 bg-white border border-slate-200 rounded px-3 py-2.5">
              MAP = (SBP + 2 × DBP) ÷ 3
            </div>
            {latest ? (
              <div className="mt-3 font-mono tabular-nums text-sm text-slate-700">
                = ({latest.sbp} + 2 × {latest.dbp}) ÷ 3 ={' '}
                <span className="text-base font-semibold text-blue-700">
                  {latest.map.toFixed(2)} mmHg
                </span>
              </div>
            ) : (
              <div className="mt-3 text-xs text-slate-500">
                Waiting for first blood pressure reading...
              </div>
            )}
          </div>

          <div className="mt-4 pt-3 border-t border-slate-200 text-xs text-slate-600 flex items-center justify-between font-mono tabular-nums">
            <span>Direct Alert Rule: MAP &lt; 65.0 mmHg</span>
            <span
              className={
                latest && latest.map < 65
                  ? 'font-semibold text-rose-700'
                  : 'text-slate-500'
              }
            >
              {latest
                ? latest.map < 65
                  ? 'TRIGGERED'
                  : `+${(latest.map - 65).toFixed(1)} mmHg margin`
                : '—'}
            </span>
          </div>
        </div>

        {/* Trailing 10-Reading Ring Buffer */}
        <div className="lg:col-span-7 bg-slate-50 border border-slate-200 rounded-lg p-4">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-medium text-slate-500">
              Step 4 · Sliding 10-Reading MAP Buffer
            </span>
            <span className="text-xs font-mono tabular-nums text-slate-500">
              {windowReadings.length < 3
                ? `Warming up (${windowReadings.length}/3 min for ML)`
                : windowReadings.length < 10
                ? `Partial window (${windowReadings.length}/10)`
                : 'Full 10-minute window'}
            </span>
          </div>

          <div className="grid grid-cols-5 sm:grid-cols-10 gap-2">
            {Array.from({ length: 10 }).map((_, idx) => {
              const reading = windowReadings[idx];
              const isLatest = reading && idx === windowReadings.length - 1;
              const isLow = reading && reading.map < 65;
              const isWarn = reading && reading.map >= 65 && reading.map < 72;

              return (
                <div
                  key={idx}
                  className={`rounded border px-2 py-2 text-center font-mono tabular-nums ${
                    !reading
                      ? 'bg-white/60 border-dashed border-slate-200 text-slate-300'
                      : isLow
                      ? 'bg-rose-50 border-rose-300 text-rose-800'
                      : isWarn
                      ? 'bg-amber-50 border-amber-300 text-amber-800'
                      : isLatest
                      ? 'bg-blue-50 border-blue-400 text-blue-900'
                      : 'bg-white border-slate-200 text-slate-800'
                  }`}
                >
                  <div className="text-[10px] text-slate-400">
                    {reading ? `${reading.minute}m` : `t-${9 - idx}`}
                  </div>
                  <div className="text-sm font-semibold mt-0.5">
                    {reading ? reading.map.toFixed(1) : '—'}
                  </div>
                  <div className="text-[10px] text-slate-500 truncate">
                    {reading ? `${reading.sbp}/${reading.dbp}` : 'empty'}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* 6 Extracted Features & Logistic Regression Contributions */}
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h3 className="text-sm font-semibold text-slate-900">
            Extracted Features & Logistic Regression Contributions
          </h3>
          <div className="text-xs font-mono tabular-nums text-slate-600">
            Log-odds z = {prediction.logOdds.toFixed(3)} → P(Risk in 5m) ={' '}
            <strong className="text-slate-900">
              {(prediction.probability * 100).toFixed(1)}%
            </strong>
          </div>
        </div>

        <div className="overflow-x-auto border border-slate-200 rounded-lg">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-500">
                <th className="py-2.5 px-3">Feature</th>
                <th className="py-2.5 px-3">Formula</th>
                <th className="py-2.5 px-3 text-right">Current Value</th>
                <th className="py-2.5 px-3 text-right">Model Weight (w)</th>
                <th className="py-2.5 px-3">Log-Odds Impact (w · z)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 text-sm">
              {prediction.contributions.map((item) => {
                const meta = FEATURE_META[item.key];
                const barPct = Math.min(
                  100,
                  (Math.abs(item.contribution) / maxAbsContrib) * 100
                );
                const increasesRisk = item.contribution >= 0;

                return (
                  <tr key={item.key} className="hover:bg-slate-50/70">
                    <td className="py-2.5 px-3">
                      <div className="font-medium text-slate-900">{meta.label}</div>
                      <div className="text-xs text-slate-500">{meta.description}</div>
                    </td>
                    <td className="py-2.5 px-3 font-mono text-xs text-slate-600 whitespace-nowrap">
                      {meta.formula}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums font-semibold text-slate-900 whitespace-nowrap">
                      {windowReadings.length > 0 ? item.rawValue.toFixed(2) : '—'}{' '}
                      <span className="text-xs font-normal text-slate-400">
                        {meta.unit}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-xs text-slate-700 whitespace-nowrap">
                      {item.weight >= 0 ? '+' : ''}
                      {item.weight.toFixed(3)}
                    </td>
                    <td className="py-2.5 px-3 min-w-[190px]">
                      <div className="flex items-center gap-2">
                        <div className="flex-1 h-2 bg-slate-100 rounded overflow-hidden flex items-center">
                          <div
                            className={`h-full transition-all duration-150 ${
                              increasesRisk ? 'bg-amber-500' : 'bg-blue-600'
                            }`}
                            style={{ width: `${windowReadings.length > 0 ? barPct : 0}%` }}
                          />
                        </div>
                        <span
                          className={`w-16 text-right font-mono tabular-nums text-xs ${
                            increasesRisk ? 'text-amber-700' : 'text-blue-700'
                          }`}
                        >
                          {windowReadings.length > 0
                            ? `${item.contribution >= 0 ? '+' : ''}${item.contribution.toFixed(2)}`
                            : '0.00'}
                        </span>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
};
