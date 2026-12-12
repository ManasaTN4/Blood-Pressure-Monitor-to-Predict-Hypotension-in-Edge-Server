import React, { useMemo } from 'react';
import { RefreshCw } from 'lucide-react';
import {
  evaluateAtThreshold,
  FEATURE_KEYS,
  FEATURE_META,
  TrainedModel,
} from '../lib/hypotensionModel';

interface EvaluationPanelProps {
  model: TrainedModel;
  threshold: number;
  onThresholdChange: (next: number) => void;
  dropRate: number;
  onDropRateChange: (next: number) => void;
  noiseStd: number;
  onNoiseStdChange: (next: number) => void;
  onRetrain: () => void;
}

export const EvaluationPanel: React.FC<EvaluationPanelProps> = ({
  model,
  threshold,
  onThresholdChange,
  dropRate,
  onDropRateChange,
  noiseStd,
  onNoiseStdChange,
  onRetrain,
}) => {
  const evalMetrics = useMemo(
    () => evaluateAtThreshold(model.testSamples, threshold),
    [model.testSamples, threshold]
  );

  // SVG Precision-Recall curve dimensions
  const w = 480;
  const h = 250;
  const pad = { top: 18, right: 20, bottom: 38, left: 46 };
  const pw = w - pad.left - pad.right;
  const ph = h - pad.top - pad.bottom;

  const xPos = (recall: number) => pad.left + recall * pw;
  const yPos = (precision: number) => pad.top + (1 - precision) * ph;

  const prPath = useMemo(() => {
    if (evalMetrics.prCurve.length === 0) return '';
    return evalMetrics.prCurve
      .map(
        (pt, i) =>
          `${i === 0 ? 'M' : 'L'} ${xPos(pt.recall).toFixed(1)} ${yPos(pt.precision).toFixed(1)}`
      )
      .join(' ');
  }, [evalMetrics.prCurve]);

  const areaPath = useMemo(() => {
    if (!prPath) return '';
    const last = evalMetrics.prCurve[evalMetrics.prCurve.length - 1];
    return `${prPath} L ${xPos(last.recall).toFixed(1)} ${yPos(0).toFixed(1)} L ${xPos(0).toFixed(1)} ${yPos(0).toFixed(1)} Z`;
  }, [prPath, evalMetrics.prCurve]);

  const activeX = xPos(evalMetrics.recall);
  const activeY = yPos(evalMetrics.precision);
  const baselineY = yPos(evalMetrics.positiveRate);

  const cm = evalMetrics.confusionMatrix;

  return (
    <section
      id="model-evaluation"
      className="bg-white border border-slate-200 rounded-lg p-6 space-y-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">
            03. Logistic Regression Evaluation (train.py)
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Step 6 · Held-out evaluation across {evalMetrics.totalSamples.toLocaleString()} simulated 10-minute windows ({evalMetrics.positiveSamples} pre-hypotension events). Scores apply to simulated data, not real patients.
          </p>
        </div>

        <button
          type="button"
          onClick={onRetrain}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 transition-colors cursor-pointer whitespace-nowrap shrink-0"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Retrain Logistic Model
        </button>
      </div>

      {/* Primary Printed Metrics from train.py */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Precision</div>
          <div className="mt-1 text-2xl font-mono font-semibold tabular-nums text-slate-900">
            {(evalMetrics.precision * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            TP / (TP + FP) = {cm.tp} / {cm.tp + cm.fp}
          </div>
        </div>

        <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">Recall (Sensitivity)</div>
          <div className="mt-1 text-2xl font-mono font-semibold tabular-nums text-slate-900">
            {(evalMetrics.recall * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            TP / (TP + FN) = {cm.tp} / {cm.tp + cm.fn}
          </div>
        </div>

        <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">PR-AUC (Avg Precision)</div>
          <div className="mt-1 text-2xl font-mono font-semibold tabular-nums text-blue-700">
            {evalMetrics.prAuc.toFixed(3)}
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            Baseline prevalence: {evalMetrics.positiveRate.toFixed(3)}
          </div>
        </div>

        <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
          <div className="text-xs font-medium text-slate-500">F1 Score</div>
          <div className="mt-1 text-2xl font-mono font-semibold tabular-nums text-slate-900">
            {evalMetrics.f1.toFixed(3)}
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-slate-500">
            Threshold θ = {threshold.toFixed(2)}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* PR Curve */}
        <div className="lg:col-span-6 border border-slate-200 rounded-lg p-4">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-sm font-semibold text-slate-900">
              Precision-Recall Curve
            </h3>
            <span className="text-xs font-mono tabular-nums text-slate-500">
              PR-AUC = {evalMetrics.prAuc.toFixed(3)}
            </span>
          </div>

          <svg
            viewBox={`0 0 ${w} ${h}`}
            className="w-full h-auto select-none"
            role="img"
            aria-label="Precision-Recall curve for logistic regression model"
          >
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <g key={v}>
                <line
                  x1={pad.left}
                  y1={yPos(v)}
                  x2={pad.left + pw}
                  y2={yPos(v)}
                  stroke="#E2E8F0"
                />
                <text
                  x={pad.left - 8}
                  y={yPos(v) + 4}
                  textAnchor="end"
                  className="text-[10px] font-mono tabular-nums fill-slate-500"
                >
                  {v.toFixed(2)}
                </text>
                <line
                  x1={xPos(v)}
                  y1={pad.top}
                  x2={xPos(v)}
                  y2={pad.top + ph}
                  stroke="#E2E8F0"
                />
                <text
                  x={xPos(v)}
                  y={pad.top + ph + 16}
                  textAnchor="middle"
                  className="text-[10px] font-mono tabular-nums fill-slate-500"
                >
                  {v.toFixed(2)}
                </text>
              </g>
            ))}

            {/* Prevalence baseline */}
            <line
              x1={pad.left}
              y1={baselineY}
              x2={pad.left + pw}
              y2={baselineY}
              stroke="#94A3B8"
              strokeDasharray="4 4"
            />
            <text
              x={pad.left + pw - 4}
              y={baselineY - 5}
              textAnchor="end"
              className="text-[10px] font-mono fill-slate-500"
            >
              No-skill baseline ({evalMetrics.positiveRate.toFixed(2)})
            </text>

            {/* PR Area + Line */}
            <path d={areaPath} fill="#DBEAFE" opacity={0.55} />
            <path d={prPath} fill="none" stroke="#2563EB" strokeWidth={2.25} />

            {/* Current operating point */}
            <circle
              cx={activeX}
              cy={activeY}
              r={5}
              fill="#2563EB"
              stroke="#FFFFFF"
              strokeWidth={1.75}
            />

            <text
              x={pad.left + pw / 2}
              y={h - 4}
              textAnchor="middle"
              className="text-[11px] font-mono fill-slate-500"
            >
              Recall
            </text>
            <text
              x={12}
              y={pad.top + ph / 2}
              transform={`rotate(-90 12 ${pad.top + ph / 2})`}
              textAnchor="middle"
              className="text-[11px] font-mono fill-slate-500"
            >
              Precision
            </text>
          </svg>
        </div>

        {/* Confusion Matrix + Tuning Controls */}
        <div className="lg:col-span-6 space-y-4">
          <div className="border border-slate-200 rounded-lg p-4">
            <h3 className="text-sm font-semibold text-slate-900 mb-3">
              Confusion Matrix (Next 5-Minute Horizon)
            </h3>
            <div className="grid grid-cols-3 gap-2 text-center text-xs">
              <div />
              <div className="font-medium text-slate-500 py-1">
                Actual: Risk (&lt;65 in 5m)
              </div>
              <div className="font-medium text-slate-500 py-1">
                Actual: Stable (≥65)
              </div>

              <div className="font-medium text-slate-500 flex items-center justify-end pr-2">
                Predicted: Alert
              </div>
              <div className="bg-emerald-50 border border-emerald-200 rounded p-3 font-mono tabular-nums">
                <div className="text-lg font-semibold text-emerald-800">{cm.tp}</div>
                <div className="text-[11px] text-emerald-700">True Positive</div>
              </div>
              <div className="bg-amber-50 border border-amber-200 rounded p-3 font-mono tabular-nums">
                <div className="text-lg font-semibold text-amber-800">{cm.fp}</div>
                <div className="text-[11px] text-amber-700">False Positive</div>
              </div>

              <div className="font-medium text-slate-500 flex items-center justify-end pr-2">
                Predicted: Stable
              </div>
              <div className="bg-rose-50 border border-rose-200 rounded p-3 font-mono tabular-nums">
                <div className="text-lg font-semibold text-rose-800">{cm.fn}</div>
                <div className="text-[11px] text-rose-700">False Negative</div>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded p-3 font-mono tabular-nums">
                <div className="text-lg font-semibold text-slate-800">{cm.tn}</div>
                <div className="text-[11px] text-slate-600">True Negative</div>
              </div>
            </div>
          </div>

          <div className="border border-slate-200 rounded-lg p-4 space-y-3 bg-slate-50">
            <h3 className="text-sm font-semibold text-slate-900">
              Decision Threshold & Cohort Calibration
            </h3>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-600">Alert Probability Threshold (θ)</span>
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  {(threshold * 100).toFixed(0)}%
                </span>
              </div>
              <input
                type="range"
                min={0.15}
                max={0.85}
                step={0.01}
                value={threshold}
                onChange={(e) => onThresholdChange(parseFloat(e.target.value))}
                className="w-full accent-blue-600 cursor-pointer"
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-600">Cohort Drop Prevalence</span>
                  <span className="font-mono tabular-nums font-medium text-slate-800">
                    {(dropRate * 100).toFixed(0)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.15}
                  max={0.65}
                  step={0.05}
                  value={dropRate}
                  onChange={(e) => onDropRateChange(parseFloat(e.target.value))}
                  className="w-full accent-blue-600 cursor-pointer"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-600">Sensor Noise (σ mmHg)</span>
                  <span className="font-mono tabular-nums font-medium text-slate-800">
                    {noiseStd.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.4}
                  max={2.5}
                  step={0.1}
                  value={noiseStd}
                  onChange={(e) => onNoiseStdChange(parseFloat(e.target.value))}
                  className="w-full accent-blue-600 cursor-pointer"
                />
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Console-style train.py printout + Learned Weights */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 bg-slate-900 text-slate-100 rounded-lg p-4 font-mono text-xs leading-relaxed">
          <div className="text-slate-400 mb-2">$ python train.py</div>
          <div>Trained on {model.trainSamples.toLocaleString()} windows (pos rate {(model.trainPositiveRate * 100).toFixed(1)}%)</div>
          <div>Evaluated on {evalMetrics.totalSamples.toLocaleString()} held-out windows</div>
          <div className="mt-2 text-emerald-400">
            Precision : {evalMetrics.precision.toFixed(4)}
          </div>
          <div className="text-emerald-400">
            Recall    : {evalMetrics.recall.toFixed(4)}
          </div>
          <div className="text-sky-400">
            PR-AUC    : {evalMetrics.prAuc.toFixed(4)}
          </div>
          <div className="mt-2 text-slate-400">
            Intercept (b): {model.bias.toFixed(4)} · Updated {model.trainedAt}
          </div>
        </div>

        <div className="lg:col-span-7 border border-slate-200 rounded-lg p-4">
          <h3 className="text-sm font-semibold text-slate-900 mb-2">
            Learned Standardized Coefficients
          </h3>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
            {FEATURE_KEYS.map((key, idx) => {
              const wVal = model.weights[idx];
              return (
                <div
                  key={key}
                  className="bg-slate-50 border border-slate-200 rounded px-3 py-2 font-mono tabular-nums"
                >
                  <div className="text-[11px] font-sans text-slate-500">
                    {FEATURE_META[key].label}
                  </div>
                  <div
                    className={`text-sm font-semibold mt-0.5 ${
                      wVal >= 0 ? 'text-amber-700' : 'text-blue-700'
                    }`}
                  >
                    {wVal >= 0 ? '+' : ''}
                    {wVal.toFixed(4)}
                  </div>
                  <div className="text-[10px] text-slate-400">
                    μ={model.means[idx].toFixed(1)} σ={model.stds[idx].toFixed(2)}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
};
