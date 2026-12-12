/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  OctagonAlert,
  Pause,
  Play,
  RotateCcw,
  Send,
  StepForward,
} from 'lucide-react';
import {
  AlertState,
  computeMAP,
  generatePatientStream,
  predictRisk,
  trainAndEvaluateModel,
  TrainedModel,
  VIRTUAL_PATIENT_PRESETS,
  VitalReading,
} from './lib/hypotensionModel';
import { HistoryPoint, WaveformChart } from './components/WaveformChart';
import { FeatureInspector } from './components/FeatureInspector';
import { EvaluationPanel } from './components/EvaluationPanel';
import { PythonCodePanel } from './components/PythonCodePanel';

function buildInitialHistory(
  model: TrainedModel,
  threshold: number,
  presetIndex: number,
  initialMinutes: number
): { history: HistoryPoint[]; stream: VitalReading[] } {
  const preset = VIRTUAL_PATIENT_PRESETS[presetIndex] ?? VIRTUAL_PATIENT_PRESETS[0];
  const fullStream = generatePatientStream(
    preset.id,
    preset.archetype,
    preset.seed,
    60,
    1.1
  );

  const history: HistoryPoint[] = [];
  const slice = fullStream.slice(0, initialMinutes);
  const runningReadings: VitalReading[] = [];

  for (const r of slice) {
    runningReadings.push(r);
    const pred = predictRisk(runningReadings, model, threshold);
    history.push({
      reading: r,
      state: pred.state,
      probability: pred.probability,
    });
  }

  return { history, stream: fullStream };
}

export default function App() {
  // Model training & evaluation state
  const [dropRate, setDropRate] = useState(0.36);
  const [noiseStd, setNoiseStd] = useState(1.15);
  const [threshold, setThreshold] = useState(0.5);
  const [trainSeed, setTrainSeed] = useState(42);

  const [model, setModel] = useState<TrainedModel>(() =>
    trainAndEvaluateModel({
      seed: 42,
      dropRate: 0.36,
      noiseStd: 1.15,
      threshold: 0.5,
    })
  );

  // Virtual monitor & edge server state
  const [selectedPresetIdx, setSelectedPresetIdx] = useState(1); // Start on Bed 02 (Gradual Drop) so users see early warning quickly
  const [autoCycleCohort, setAutoCycleCohort] = useState(true);
  const [isStreaming, setIsStreaming] = useState(false);
  const [replayMs, setReplayMs] = useState(1000); // 1 simulated minute per 1 second (Step 2)

  // Track which steps user has exercised
  const [serverRestartedOnce, setServerRestartedOnce] = useState(false);
  const [monitorStartedOnce, setMonitorStartedOnce] = useState(false);

  const initialSetup = useMemo(
    () => buildInitialHistory(model, 0.5, 1, 14),
    // Only computed once on mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
    []
  );

  const [patientStream, setPatientStream] = useState<VitalReading[]>(
    initialSetup.stream
  );
  const [history, setHistory] = useState<HistoryPoint[]>(initialSetup.history);
  const [cursorIdx, setCursorIdx] = useState<number>(initialSetup.history.length);

  // Manual SBP/DBP injection state
  const [manualSbp, setManualSbp] = useState(108);
  const [manualDbp, setManualDbp] = useState(66);

  // Latest readings buffer (last 10)
  const allReadings = useMemo(
    () => history.map((h) => h.reading),
    [history]
  );
  const windowReadings = useMemo(() => allReadings.slice(-10), [allReadings]);

  const currentPrediction = useMemo(
    () => predictRisk(allReadings, model, threshold),
    [allReadings, model, threshold]
  );

  const activePreset =
    VIRTUAL_PATIENT_PRESETS[selectedPresetIdx] ?? VIRTUAL_PATIENT_PRESETS[0];

  // Step 1: Restart Edge Server (clears earlier readings)
  const handleRestartEdgeServer = useCallback(() => {
    setIsStreaming(false);
    setHistory([]);
    setCursorIdx(0);
    setServerRestartedOnce(true);

    const preset = VIRTUAL_PATIENT_PRESETS[selectedPresetIdx];
    const freshStream = generatePatientStream(
      preset.id,
      preset.archetype,
      preset.seed,
      60,
      noiseStd
    );
    setPatientStream(freshStream);
  }, [selectedPresetIdx, noiseStd]);

  // Switch patient preset
  const handleSelectPreset = useCallback(
    (idx: number) => {
      setSelectedPresetIdx(idx);
      const preset = VIRTUAL_PATIENT_PRESETS[idx];
      const freshStream = generatePatientStream(
        preset.id,
        preset.archetype,
        preset.seed,
        60,
        noiseStd
      );
      setPatientStream(freshStream);
      setHistory([]);
      setCursorIdx(0);
    },
    [noiseStd]
  );

  // Advance 1 minute from virtual monitor stream
  const stepOneMinute = useCallback(() => {
    if (cursorIdx >= patientStream.length) {
      if (autoCycleCohort) {
        const nextIdx = (selectedPresetIdx + 1) % VIRTUAL_PATIENT_PRESETS.length;
        const nextPreset = VIRTUAL_PATIENT_PRESETS[nextIdx];
        const nextStream = generatePatientStream(
          nextPreset.id,
          nextPreset.archetype,
          nextPreset.seed,
          60,
          noiseStd
        );
        setSelectedPresetIdx(nextIdx);
        setPatientStream(nextStream);
        setHistory([]);
        setCursorIdx(0);
      } else {
        setIsStreaming(false);
      }
      return;
    }

    const nextReading = patientStream[cursorIdx];
    setHistory((prev) => {
      const nextReadings = [...prev.map((h) => h.reading), nextReading];
      const pred = predictRisk(nextReadings, model, threshold);
      return [
        ...prev,
        {
          reading: nextReading,
          state: pred.state,
          probability: pred.probability,
        },
      ];
    });
    setCursorIdx((c) => c + 1);
  }, [
    cursorIdx,
    patientStream,
    autoCycleCohort,
    selectedPresetIdx,
    noiseStd,
    model,
    threshold,
  ]);

  // Timer loop for virtual monitor (1 message = 1 minute, replayed each second)
  const stepRef = useRef(stepOneMinute);
  stepRef.current = stepOneMinute;

  useEffect(() => {
    if (!isStreaming) return;
    const timer = window.setInterval(() => {
      stepRef.current();
    }, replayMs);
    return () => window.clearInterval(timer);
  }, [isStreaming, replayMs]);

  const handleToggleStream = () => {
    setIsStreaming((prev) => {
      const next = !prev;
      if (next) setMonitorStartedOnce(true);
      return next;
    });
  };

  // Manual SBP/DBP reading injection
  const handleSendManualReading = () => {
    const sbp = Math.max(50, Math.min(220, Math.round(manualSbp)));
    const dbp = Math.max(30, Math.min(sbp - 10, Math.round(manualDbp)));
    const map = computeMAP(sbp, dbp);
    const nextMinute =
      history.length > 0 ? history[history.length - 1].reading.minute + 1 : 1;

    const reading: VitalReading = {
      minute: nextMinute,
      sbp,
      dbp,
      map,
      patientId: activePreset.id,
      source: 'manual',
    };

    setHistory((prev) => {
      const nextReadings = [...prev.map((h) => h.reading), reading];
      const pred = predictRisk(nextReadings, model, threshold);
      return [
        ...prev,
        {
          reading,
          state: pred.state,
          probability: pred.probability,
        },
      ];
    });
  };

  // Step 6: Retrain Logistic Regression
  const handleRetrain = () => {
    const nextSeed = trainSeed + 13;
    setTrainSeed(nextSeed);
    const retrained = trainAndEvaluateModel({
      seed: nextSeed,
      dropRate,
      noiseStd,
      threshold,
    });
    setModel(retrained);
  };

  const latestReading = allReadings[allReadings.length - 1];
  const alertState: AlertState = currentPrediction.state;

  const alertStyles =
    alertState === 'HYPOTENSION_NOW'
      ? {
          container: 'bg-rose-50 border-rose-300 text-rose-950',
          labelColor: 'text-rose-700',
          title: 'HYPOTENSION_NOW',
          subtitle: 'Mean arterial pressure is currently below 65.0 mmHg.',
          Icon: OctagonAlert,
        }
      : alertState === 'RISK_NEXT_5_MIN'
      ? {
          container: 'bg-amber-50 border-amber-300 text-amber-950',
          labelColor: 'text-amber-700',
          title: 'RISK_NEXT_5_MIN',
          subtitle:
            'Downward trend detected: logistic regression predicts MAP < 65 mmHg within 5 minutes.',
          Icon: AlertTriangle,
        }
      : {
          container: 'bg-emerald-50 border-emerald-200 text-emerald-950',
          labelColor: 'text-emerald-700',
          title: 'STABLE',
          subtitle:
            history.length === 0
              ? 'Edge buffer empty. Start the virtual monitor or inject SBP/DBP readings.'
              : history.length < 3
              ? 'Collecting initial readings before 5-minute risk classification stabilizes.'
              : 'Hemodynamic trajectory within normotensive bounds.',
          Icon: CheckCircle2,
        };

  const AlertIcon = alertStyles.Icon;

  // Recent alert log entries (last 6 transitions or notable events)
  const recentLog = useMemo(() => {
    return [...history].reverse().slice(0, 8);
  }, [history]);

  const caseSteps = [
    {
      num: '1',
      label: 'Restart edge server',
      cmd: 'python edge_server.py',
      done: serverRestartedOnce || history.length === 0,
    },
    {
      num: '2',
      label: 'Start virtual monitor',
      cmd: 'python simulate.py bp',
      done: monitorStartedOnce || isStreaming,
    },
    {
      num: '3',
      label: 'Estimate mean pressure',
      cmd: 'MAP = (SBP + 2 × DBP) ÷ 3',
      done: history.length > 0,
    },
    {
      num: '4',
      label: 'Extract 10-reading features',
      cmd: 'latest, mean, min, spread, slope, Δ',
      done: windowReadings.length >= 3,
    },
    {
      num: '5',
      label: 'Predict risk state',
      cmd: 'STABLE / RISK_NEXT_5_MIN / HYPOTENSION_NOW',
      done: history.length >= 3,
    },
    {
      num: '6',
      label: 'Evaluate model (PR-AUC)',
      cmd: 'python train.py',
      done: true,
    },
  ];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Top Bar Contract: 3 zones separated by gap-8 */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-[1440px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#top"
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            HemoEdge
          </a>

          <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
            <a
              href="#live-monitor"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Live Monitor
            </a>
            <a
              href="#feature-pipeline"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Feature Pipeline
            </a>
            <a
              href="#model-evaluation"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Model Evaluation
            </a>
            <a
              href="#python-scripts"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Python Scripts
            </a>
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={handleRestartEdgeServer}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Restart Edge Server
            </button>
          </div>
        </div>
      </header>

      <main id="top" className="flex-1 max-w-[1440px] w-full mx-auto px-6 py-8 space-y-8">
        {/* Case Study Context Header */}
        <section className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-slate-200 pb-6">
          <div className="space-y-2 max-w-3xl">
            <div className="flex flex-wrap items-center gap-2 text-xs font-mono text-slate-500">
              <span>Case Study II</span>
              <span aria-hidden="true">·</span>
              <span>Input: SBP & DBP</span>
              <span aria-hidden="true">·</span>
              <span>Edge Model: Logistic Regression</span>
              <span aria-hidden="true">·</span>
              <span>Alert: MAP &lt; 65 mmHg or within 5 min</span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 text-balance">
              Blood Pressure Monitor to Predict Hypotension
            </h1>
            <p className="text-sm text-slate-600 leading-relaxed">
              Streams simulated arterial pressure readings at one minute per second, estimates mean arterial pressure, extracts six features across the trailing 10 readings, and warns before MAP falls below 65 mmHg.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={handleToggleStream}
              className={`inline-flex items-center gap-2 px-4 py-2 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                isStreaming
                  ? 'bg-amber-600 text-white hover:bg-amber-700'
                  : 'bg-blue-600 text-white hover:bg-blue-700'
              }`}
            >
              {isStreaming ? (
                <>
                  <Pause className="w-3.5 h-3.5" />
                  Pause Virtual Monitor
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5" />
                  Start Virtual Monitor
                </>
              )}
            </button>

            <button
              type="button"
              onClick={stepOneMinute}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <StepForward className="w-3.5 h-3.5" />
              Step +1 Min
            </button>
          </div>
        </section>

        {/* Section 01: Asymmetric Split Console (Left Controls + Main Telemetry Stage) */}
        <section
          id="live-monitor"
          className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start"
        >
          {/* Left Control & Parameter Column */}
          <aside className="lg:col-span-4 space-y-4">
            {/* Virtual Monitor Controls */}
            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-900">
                  Virtual Monitor (simulate.py bp)
                </h2>
                <span
                  className={`text-xs font-mono font-medium ${
                    isStreaming ? 'text-emerald-700' : 'text-slate-500'
                  }`}
                >
                  {isStreaming ? '● Streaming' : '❚❚ Paused'}
                </span>
              </div>

              <div className="space-y-1.5">
                <label
                  htmlFor="patient-select"
                  className="block text-xs font-medium text-slate-600"
                >
                  Simulated Patient Stream
                </label>
                <select
                  id="patient-select"
                  value={selectedPresetIdx}
                  onChange={(e) => handleSelectPreset(Number(e.target.value))}
                  className="w-full px-3 py-2 text-xs bg-white border border-slate-200 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-500"
                >
                  {VIRTUAL_PATIENT_PRESETS.map((p, idx) => (
                    <option key={p.id} value={idx}>
                      {p.name}
                    </option>
                  ))}
                </select>
                <p className="text-xs text-slate-500 leading-snug">
                  {activePreset.clinicalNote}
                </p>
              </div>

              <div className="flex items-center justify-between gap-3 pt-1">
                <span className="text-xs text-slate-600">Replay Rate</span>
                <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                  {[
                    { label: '1m / 1s', ms: 1000 },
                    { label: '2x', ms: 500 },
                    { label: '5x', ms: 200 },
                  ].map((opt) => (
                    <button
                      key={opt.label}
                      type="button"
                      onClick={() => setReplayMs(opt.ms)}
                      className={`px-2.5 py-1 text-xs font-mono rounded transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                        replayMs === opt.ms
                          ? 'bg-white text-slate-900 shadow-sm'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <label className="flex items-center justify-between gap-2 pt-1 cursor-pointer">
                <span className="text-xs text-slate-600">
                  Auto-cycle cohort (only some drop)
                </span>
                <input
                  type="checkbox"
                  checked={autoCycleCohort}
                  onChange={(e) => setAutoCycleCohort(e.target.checked)}
                  className="h-4 w-4 accent-blue-600 rounded cursor-pointer"
                />
              </label>
            </div>

            {/* Manual SBP/DBP Input */}
            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-900">
                  Inject Custom BP Reading
                </h2>
                <span className="text-xs font-mono tabular-nums text-blue-700">
                  MAP = {computeMAP(manualSbp, manualDbp).toFixed(1)} mmHg
                </span>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label
                    htmlFor="manual-sbp"
                    className="block text-xs text-slate-500 mb-1"
                  >
                    Systolic (SBP)
                  </label>
                  <input
                    id="manual-sbp"
                    type="number"
                    min={50}
                    max={220}
                    value={manualSbp}
                    onChange={(e) => setManualSbp(Number(e.target.value))}
                    className="w-full px-3 py-1.5 text-sm font-mono tabular-nums border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
                  />
                </div>
                <div>
                  <label
                    htmlFor="manual-dbp"
                    className="block text-xs text-slate-500 mb-1"
                  >
                    Diastolic (DBP)
                  </label>
                  <input
                    id="manual-dbp"
                    type="number"
                    min={30}
                    max={140}
                    value={manualDbp}
                    onChange={(e) => setManualDbp(Number(e.target.value))}
                    className="w-full px-3 py-1.5 text-sm font-mono tabular-nums border border-slate-200 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-500"
                  />
                </div>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {[
                  { label: 'Normal 120/78', sbp: 120, dbp: 78 },
                  { label: 'Trending 94/58', sbp: 94, dbp: 58 },
                  { label: 'Hypotensive 86/52', sbp: 86, dbp: 52 },
                ].map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() => {
                      setManualSbp(preset.sbp);
                      setManualDbp(preset.dbp);
                    }}
                    className="px-2.5 py-1 text-[11px] font-mono text-slate-600 bg-slate-100 hover:bg-slate-200 rounded transition-colors cursor-pointer whitespace-nowrap shrink-0"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>

              <button
                type="button"
                onClick={handleSendManualReading}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-medium text-slate-900 bg-slate-100 hover:bg-slate-200 border border-slate-200 rounded-md transition-colors cursor-pointer whitespace-nowrap"
              >
                <Send className="w-3.5 h-3.5" />
                Send Reading to Edge Server
              </button>
            </div>

            {/* Steps 1-6 Guide Checklist */}
            <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <h2 className="text-sm font-semibold text-slate-900">
                Case Study II Procedure
              </h2>
              <ol className="space-y-2.5">
                {caseSteps.map((step) => (
                  <li key={step.num} className="flex items-start gap-2.5 text-xs">
                    <span
                      className={`mt-0.5 w-5 h-5 rounded-full flex items-center justify-center font-mono text-[11px] shrink-0 ${
                        step.done
                          ? 'bg-blue-600 text-white'
                          : 'bg-slate-100 text-slate-500 border border-slate-200'
                      }`}
                    >
                      {step.num}
                    </span>
                    <div className="min-w-0">
                      <div className="font-medium text-slate-800">{step.label}</div>
                      <div className="font-mono text-[11px] text-slate-500 truncate">
                        {step.cmd}
                      </div>
                    </div>
                  </li>
                ))}
              </ol>
            </div>
          </aside>

          {/* Main Telemetry Viewport */}
          <div className="lg:col-span-8 space-y-4">
            {/* Clinical Alert State Banner */}
            <div
              className={`border rounded-lg p-4 flex flex-wrap items-center justify-between gap-4 transition-colors duration-150 ${alertStyles.container}`}
              role="status"
              aria-live="polite"
            >
              <div className="flex items-start gap-3">
                <AlertIcon className={`w-5 h-5 mt-0.5 shrink-0 ${alertStyles.labelColor}`} />
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`font-mono text-sm font-semibold ${alertStyles.labelColor}`}>
                      {alertStyles.title}
                    </span>
                    <span className="text-xs opacity-75 font-mono tabular-nums">
                      · {activePreset.id} · Minute {latestReading ? latestReading.minute : 0}
                    </span>
                  </div>
                  <p className="text-xs mt-0.5 opacity-90">{alertStyles.subtitle}</p>
                </div>
              </div>

              <div className="text-right font-mono tabular-nums">
                <div className="text-[11px] uppercase tracking-wider opacity-75">
                  5-Min Hypotension Risk
                </div>
                <div className="text-xl font-semibold">
                  {history.length === 0
                    ? '—'
                    : alertState === 'HYPOTENSION_NOW'
                    ? 'ACTIVE (<65)'
                    : `${(currentPrediction.probability * 100).toFixed(1)}%`}
                </div>
              </div>
            </div>

            {/* Vital Readouts Strip */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">Systolic (SBP)</div>
                <div className="mt-1 flex items-baseline">
                  <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
                    {latestReading ? latestReading.sbp : '—'}
                  </span>
                  <span className="text-xs font-mono text-slate-400 ml-1.5">mmHg</span>
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">Diastolic (DBP)</div>
                <div className="mt-1 flex items-baseline">
                  <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900">
                    {latestReading ? latestReading.dbp : '—'}
                  </span>
                  <span className="text-xs font-mono text-slate-400 ml-1.5">mmHg</span>
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">Estimated MAP</div>
                <div className="mt-1 flex items-baseline">
                  <span
                    className={`text-2xl font-mono font-semibold tabular-nums ${
                      latestReading && latestReading.map < 65
                        ? 'text-rose-700'
                        : 'text-blue-700'
                    }`}
                  >
                    {latestReading ? latestReading.map.toFixed(1) : '—'}
                  </span>
                  <span className="text-xs font-mono text-slate-400 ml-1.5">mmHg</span>
                </div>
              </div>

              <div className="bg-white border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">10-Min Slope</div>
                <div className="mt-1 flex items-baseline">
                  <span
                    className={`text-2xl font-mono font-semibold tabular-nums ${
                      windowReadings.length >= 2 && currentPrediction.features.slope < -0.5
                        ? 'text-amber-700'
                        : 'text-slate-900'
                    }`}
                  >
                    {windowReadings.length >= 2
                      ? `${currentPrediction.features.slope >= 0 ? '+' : ''}${currentPrediction.features.slope.toFixed(2)}`
                      : '—'}
                  </span>
                  <span className="text-xs font-mono text-slate-400 ml-1.5">
                    mmHg/m
                  </span>
                </div>
              </div>
            </div>

            {/* Real-Time Waveform Chart */}
            <WaveformChart history={history} thresholdMmhg={65} />

            {/* Edge Inference Event Log */}
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="flex items-center justify-between mb-3">
                <h3 className="text-sm font-semibold text-slate-900">
                  Edge Server Reading Stream Log
                </h3>
                <span className="text-xs font-mono tabular-nums text-slate-500">
                  Total processed: {history.length}
                </span>
              </div>

              {recentLog.length === 0 ? (
                <p className="text-xs text-slate-500 py-2">
                  No readings received since last edge server restart.
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
                    <thead>
                      <tr className="border-b border-slate-200 text-slate-500 font-sans">
                        <th className="py-1.5 pr-3 font-medium">Minute</th>
                        <th className="py-1.5 px-3 font-medium">Patient</th>
                        <th className="py-1.5 px-3 font-medium text-right">SBP</th>
                        <th className="py-1.5 px-3 font-medium text-right">DBP</th>
                        <th className="py-1.5 px-3 font-medium text-right">MAP</th>
                        <th className="py-1.5 px-3 font-medium text-right">Risk Prob</th>
                        <th className="py-1.5 pl-3 font-medium text-right">Prediction</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {recentLog.map((item, idx) => (
                        <tr key={`${item.reading.minute}-${idx}`}>
                          <td className="py-1.5 pr-3 text-slate-700">
                            min {String(item.reading.minute).padStart(2, '0')}
                          </td>
                          <td className="py-1.5 px-3 text-slate-500">
                            {item.reading.patientId}
                            {item.reading.source === 'manual' ? ' (manual)' : ''}
                          </td>
                          <td className="py-1.5 px-3 text-right text-slate-800">
                            {item.reading.sbp}
                          </td>
                          <td className="py-1.5 px-3 text-right text-slate-800">
                            {item.reading.dbp}
                          </td>
                          <td className="py-1.5 px-3 text-right font-semibold text-slate-900">
                            {item.reading.map.toFixed(1)}
                          </td>
                          <td className="py-1.5 px-3 text-right text-slate-600">
                            {item.state === 'HYPOTENSION_NOW'
                              ? '100.0%'
                              : `${(item.probability * 100).toFixed(1)}%`}
                          </td>
                          <td
                            className={`py-1.5 pl-3 text-right font-semibold ${
                              item.state === 'HYPOTENSION_NOW'
                                ? 'text-rose-700'
                                : item.state === 'RISK_NEXT_5_MIN'
                                ? 'text-amber-700'
                                : 'text-emerald-700'
                            }`}
                          >
                            {item.state}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </section>

        {/* Section 02: Feature Extraction Inspector */}
        <FeatureInspector
          windowReadings={windowReadings}
          prediction={currentPrediction}
          threshold={threshold}
        />

        {/* Section 03: Logistic Regression Evaluation (train.py) */}
        <EvaluationPanel
          model={model}
          threshold={threshold}
          onThresholdChange={setThreshold}
          dropRate={dropRate}
          onDropRateChange={setDropRate}
          noiseStd={noiseStd}
          onNoiseStdChange={setNoiseStd}
          onRetrain={handleRetrain}
        />

        {/* Section 04: Python Reference Implementation */}
        <PythonCodePanel />
      </main>

      <footer className="border-t border-slate-200 bg-white mt-12">
        <div className="max-w-[1440px] mx-auto px-6 py-5 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>
            HemoEdge Case Study II · Blood Pressure Monitor &amp; Hypotension Edge Predictor
          </span>
          <span>
            Scores and alerts apply to simulated patient cohorts only, not real clinical patients.
          </span>
        </div>
      </footer>
    </div>
  );
}
