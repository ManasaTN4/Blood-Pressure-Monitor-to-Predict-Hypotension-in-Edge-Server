export type AlertState = 'STABLE' | 'RISK_NEXT_5_MIN' | 'HYPOTENSION_NOW';

export type PatientArchetype =
  | 'stable'
  | 'gradual_drop'
  | 'rapid_drop'
  | 'transient_dip';

export interface VitalReading {
  minute: number;
  sbp: number;
  dbp: number;
  map: number;
  patientId: string;
  source: 'simulator' | 'manual';
}

export interface WindowFeatures {
  latest: number;
  mean: number;
  minimum: number;
  spread: number;
  slope: number;
  recentChange: number;
}

export type FeatureKey = keyof WindowFeatures;

export const FEATURE_KEYS: FeatureKey[] = [
  'latest',
  'mean',
  'minimum',
  'spread',
  'slope',
  'recentChange',
];

export const FEATURE_META: Record<
  FeatureKey,
  { label: string; unit: string; formula: string; description: string }
> = {
  latest: {
    label: 'Latest MAP',
    unit: 'mmHg',
    formula: 'MAP[t]',
    description: 'Most recent mean arterial pressure reading in the 10-minute buffer.',
  },
  mean: {
    label: 'Window Mean',
    unit: 'mmHg',
    formula: '(1/n) Σ MAP[i]',
    description: 'Average MAP across the trailing 10-minute sliding window.',
  },
  minimum: {
    label: 'Window Minimum',
    unit: 'mmHg',
    formula: 'min(MAP[t−9..t])',
    description: 'Lowest MAP observed within the last 10 readings.',
  },
  spread: {
    label: 'Pressure Spread',
    unit: 'mmHg',
    formula: 'max − min',
    description: 'Range between peak and trough MAP over the 10-minute window.',
  },
  slope: {
    label: 'Linear Slope',
    unit: 'mmHg/min',
    formula: 'OLS β₁(MAP ~ t)',
    description: 'Ordinary least-squares rate of pressure change per minute.',
  },
  recentChange: {
    label: 'Recent Change',
    unit: 'mmHg',
    formula: 'MAP[t] − MAP[t−3]',
    description: 'Short-horizon pressure shift over the most recent 3 minutes.',
  },
};

export interface FeatureContribution {
  key: FeatureKey;
  rawValue: number;
  standardizedValue: number;
  weight: number;
  contribution: number;
}

export interface PredictionResult {
  state: AlertState;
  probability: number;
  logOdds: number;
  currentMap: number;
  bufferSize: number;
  features: WindowFeatures;
  contributions: FeatureContribution[];
}

export interface PRPoint {
  threshold: number;
  precision: number;
  recall: number;
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface EvaluationMetrics {
  precision: number;
  recall: number;
  f1: number;
  prAuc: number;
  positiveRate: number;
  totalSamples: number;
  positiveSamples: number;
  confusionMatrix: ConfusionMatrix;
  prCurve: PRPoint[];
}

export interface TestSample {
  probability: number;
  label: number;
}

export interface TrainedModel {
  weights: number[];
  bias: number;
  means: number[];
  stds: number[];
  l2Penalty: number;
  trainSamples: number;
  trainPositiveRate: number;
  testSamples: TestSample[];
  evaluation: EvaluationMetrics;
  trainedAt: string;
}

export interface VirtualPatientPreset {
  id: string;
  name: string;
  clinicalNote: string;
  archetype: PatientArchetype;
  seed: number;
}

export const VIRTUAL_PATIENT_PRESETS: VirtualPatientPreset[] = [
  {
    id: 'BED-01',
    name: 'Patient 01 · Normotensive Baseline',
    clinicalNote: 'Stable hemodynamics; minor respiratory variation around MAP 88 mmHg.',
    archetype: 'stable',
    seed: 101,
  },
  {
    id: 'BED-02',
    name: 'Patient 02 · Gradual Vasodilation',
    clinicalNote: 'Starts stable (~87 mmHg), drifts downward after minute 14 toward <65 mmHg.',
    archetype: 'gradual_drop',
    seed: 204,
  },
  {
    id: 'BED-03',
    name: 'Patient 03 · Transient Borderline Dip',
    clinicalNote: 'Dips toward 67–69 mmHg mid-session, then recovers without hypotension.',
    archetype: 'transient_dip',
    seed: 309,
  },
  {
    id: 'BED-04',
    name: 'Patient 04 · Acute Hemodynamic Drop',
    clinicalNote: 'Rapid downward trajectory after minute 12; tests early 5-minute warning.',
    archetype: 'rapid_drop',
    seed: 417,
  },
  {
    id: 'BED-05',
    name: 'Patient 05 · Late Post-Op Drift',
    clinicalNote: 'Normotensive for 22 minutes before developing progressive hypotension.',
    archetype: 'gradual_drop',
    seed: 523,
  },
  {
    id: 'BED-06',
    name: 'Patient 06 · Stable Mildly Elevated',
    clinicalNote: 'Consistent normotensive/elevated pressures around MAP 98 mmHg.',
    archetype: 'stable',
    seed: 618,
  },
];

// Deterministic Mulberry32 PRNG
function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalRandom(rng: () => number): number {
  const u1 = Math.max(1e-9, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function computeMAP(sbp: number, dbp: number): number {
  return (sbp + 2 * dbp) / 3;
}

export function extractFeatures(mapValues: number[]): WindowFeatures {
  const window = mapValues.slice(-10);
  const n = window.length;
  if (n === 0) {
    return {
      latest: 0,
      mean: 0,
      minimum: 0,
      spread: 0,
      slope: 0,
      recentChange: 0,
    };
  }

  const latest = window[n - 1];
  let sum = 0;
  let minimum = Infinity;
  let maximum = -Infinity;

  for (let i = 0; i < n; i++) {
    const val = window[i];
    sum += val;
    if (val < minimum) minimum = val;
    if (val > maximum) maximum = val;
  }

  const mean = sum / n;
  const spread = maximum - minimum;

  // OLS slope across index 0..n-1
  let slope = 0;
  if (n >= 2) {
    const xMean = (n - 1) / 2;
    let num = 0;
    let den = 0;
    for (let i = 0; i < n; i++) {
      const dx = i - xMean;
      num += dx * (window[i] - mean);
      den += dx * dx;
    }
    slope = den > 0 ? num / den : 0;
  }

  const refIdx = Math.max(0, n - 4);
  const recentChange = latest - window[refIdx];

  return {
    latest,
    mean,
    minimum,
    spread,
    slope,
    recentChange,
  };
}

export function featuresToVector(features: WindowFeatures): number[] {
  return [
    features.latest,
    features.mean,
    features.minimum,
    features.spread,
    features.slope,
    features.recentChange,
  ];
}

export function generatePatientStream(
  patientId: string,
  archetype: PatientArchetype,
  seed: number,
  durationMinutes = 60,
  noiseStd = 1.15
): VitalReading[] {
  const rng = createRng(seed);
  const readings: VitalReading[] = [];

  // Baseline hemodynamic parameters
  const baseMap =
    archetype === 'stable'
      ? 84 + rng() * 18
      : archetype === 'transient_dip'
      ? 80 + rng() * 10
      : 82 + rng() * 12;

  const basePulsePressure = 42 + rng() * 14;
  const onsetMinute =
    archetype === 'gradual_drop'
      ? 13 + Math.floor(rng() * 15)
      : archetype === 'rapid_drop'
      ? 11 + Math.floor(rng() * 14)
      : archetype === 'transient_dip'
      ? 14 + Math.floor(rng() * 14)
      : 999;

  const dropRate =
    archetype === 'gradual_drop'
      ? 1.35 + rng() * 0.75
      : archetype === 'rapid_drop'
      ? 2.5 + rng() * 1.1
      : 0;

  const recoveryStart = onsetMinute + 16 + Math.floor(rng() * 8);
  const phaseShift = rng() * Math.PI * 2;
  let arNoise = 0;

  for (let m = 0; m < durationMinutes; m++) {
    // Autocorrelated physiological fluctuation + measurement noise
    arNoise = 0.55 * arNoise + normalRandom(rng) * noiseStd * 0.8;
    const oscillation = 1.6 * Math.sin(m * 0.32 + phaseShift);
    let targetMap = baseMap + oscillation + arNoise;

    if (archetype === 'gradual_drop' || archetype === 'rapid_drop') {
      if (m >= onsetMinute && m < recoveryStart) {
        const elapsed = m - onsetMinute;
        const dropAmount = Math.min(34, elapsed * dropRate);
        targetMap -= dropAmount;
      } else if (m >= recoveryStart) {
        const maxDrop = Math.min(34, (recoveryStart - onsetMinute) * dropRate);
        const recovered = (m - recoveryStart) * 1.1;
        targetMap -= Math.max(8, maxDrop - recovered);
      }
    } else if (archetype === 'transient_dip') {
      const center = onsetMinute + 6;
      const dist = (m - center) / 4.2;
      const dip = 14 * Math.exp(-0.5 * dist * dist);
      targetMap -= dip;
    }

    // Clamp MAP to physiologically plausible bounds
    const clampedMap = Math.max(46, Math.min(125, targetMap));

    // Pulse pressure narrows slightly when MAP drops
    const ppFactor = Math.max(0.68, Math.min(1.12, clampedMap / baseMap));
    const pulsePressure = Math.max(
      24,
      basePulsePressure * ppFactor + normalRandom(rng) * 1.6
    );

    // Since MAP = (SBP + 2*DBP)/3 and PP = SBP - DBP:
    // DBP = MAP - PP/3, SBP = DBP + PP
    const dbp = Math.round(clampedMap - pulsePressure / 3);
    const sbp = Math.round(dbp + pulsePressure);
    const exactMap = computeMAP(sbp, dbp);

    readings.push({
      minute: m + 1,
      sbp,
      dbp,
      map: exactMap,
      patientId,
      source: 'simulator',
    });
  }

  return readings;
}

function generateCohortReadings(
  seed: number,
  numPatients: number,
  dropRate: number,
  noiseStd: number
): VitalReading[][] {
  const rng = createRng(seed);
  const cohort: VitalReading[][] = [];

  for (let i = 0; i < numPatients; i++) {
    const r = rng();
    let archetype: PatientArchetype;
    if (r < dropRate * 0.72) {
      archetype = 'gradual_drop';
    } else if (r < dropRate) {
      archetype = 'rapid_drop';
    } else if (r < dropRate + 0.14) {
      archetype = 'transient_dip';
    } else {
      archetype = 'stable';
    }
    const patientSeed = seed * 100 + i * 37 + 11;
    cohort.push(generatePatientStream(`SIM-${i + 1}`, archetype, patientSeed, 55, noiseStd));
  }

  return cohort;
}

interface LabeledSample {
  x: number[];
  y: number;
}

function buildLabeledWindows(patients: VitalReading[][]): LabeledSample[] {
  const samples: LabeledSample[] = [];
  const horizon = 5;
  const windowSize = 10;

  for (const series of patients) {
    const maps = series.map((r) => r.map);
    for (let t = windowSize - 1; t < maps.length - horizon; t++) {
      // Only train/evaluate predictive model when patient is NOT already hypotensive
      if (maps[t] < 65) continue;

      const window = maps.slice(t - windowSize + 1, t + 1);
      const feats = extractFeatures(window);
      const x = featuresToVector(feats);

      let futureHypotension = 0;
      for (let k = 1; k <= horizon; k++) {
        if (maps[t + k] < 65) {
          futureHypotension = 1;
          break;
        }
      }
      samples.push({ x, y: futureHypotension });
    }
  }

  return samples;
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export function evaluateAtThreshold(
  testSamples: TestSample[],
  threshold: number
): EvaluationMetrics {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  let positives = 0;

  for (const s of testSamples) {
    if (s.label === 1) positives++;
    const pred = s.probability >= threshold ? 1 : 0;
    if (pred === 1 && s.label === 1) tp++;
    else if (pred === 1 && s.label === 0) fp++;
    else if (pred === 0 && s.label === 0) tn++;
    else fn++;
  }

  const precision = tp + fp > 0 ? tp / (tp + fp) : 1;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  // Sort descending by probability for exact Average Precision (PR-AUC)
  const sorted = [...testSamples].sort((a, b) => b.probability - a.probability);
  let cumTp = 0;
  let cumFp = 0;
  let ap = 0;
  let prevRecall = 0;

  const rawCurve: PRPoint[] = [{ threshold: 1, precision: 1, recall: 0 }];
  const stepInterval = Math.max(1, Math.floor(sorted.length / 80));

  for (let i = 0; i < sorted.length; i++) {
    if (sorted[i].label === 1) cumTp++;
    else cumFp++;

    const r = positives > 0 ? cumTp / positives : 0;
    const p = cumTp / (cumTp + cumFp);

    if (sorted[i].label === 1) {
      ap += p * (r - prevRecall);
      prevRecall = r;
    }

    if (i % stepInterval === 0 || i === sorted.length - 1) {
      rawCurve.push({
        threshold: sorted[i].probability,
        precision: p,
        recall: r,
      });
    }
  }

  return {
    precision,
    recall,
    f1,
    prAuc: ap,
    positiveRate: testSamples.length > 0 ? positives / testSamples.length : 0,
    totalSamples: testSamples.length,
    positiveSamples: positives,
    confusionMatrix: { tp, fp, tn, fn },
    prCurve: rawCurve,
  };
}

export interface TrainingConfig {
  seed?: number;
  numTrainPatients?: number;
  numTestPatients?: number;
  dropRate?: number;
  noiseStd?: number;
  l2Penalty?: number;
  threshold?: number;
}

export function trainAndEvaluateModel(config: TrainingConfig = {}): TrainedModel {
  const {
    seed = 42,
    numTrainPatients = 90,
    numTestPatients = 45,
    dropRate = 0.36,
    noiseStd = 1.15,
    l2Penalty = 0.05,
    threshold = 0.5,
  } = config;

  const trainCohort = generateCohortReadings(seed, numTrainPatients, dropRate, noiseStd);
  const testCohort = generateCohortReadings(seed + 777, numTestPatients, dropRate, noiseStd);

  const trainData = buildLabeledWindows(trainCohort);
  const testData = buildLabeledWindows(testCohort);

  const d = FEATURE_KEYS.length;
  const n = trainData.length;

  // Compute feature means and standard deviations on training set
  const means = new Array(d).fill(0);
  const stds = new Array(d).fill(0);

  for (const sample of trainData) {
    for (let j = 0; j < d; j++) {
      means[j] += sample.x[j];
    }
  }
  for (let j = 0; j < d; j++) {
    means[j] /= Math.max(1, n);
  }

  for (const sample of trainData) {
    for (let j = 0; j < d; j++) {
      const diff = sample.x[j] - means[j];
      stds[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    stds[j] = Math.sqrt(stds[j] / Math.max(1, n)) || 1;
  }

  // Standardize training vectors
  const XTrain = trainData.map((sample) =>
    sample.x.map((val, j) => (val - means[j]) / stds[j])
  );
  const yTrain = trainData.map((s) => s.y);

  const trainPositives = yTrain.reduce((acc, v) => acc + v, 0);
  const trainPositiveRate = n > 0 ? trainPositives / n : 0;

  // Mild class balance weighting so minority upcoming hypotension events aren't under-recalled
  const posWeight =
    trainPositives > 0 ? Math.min(3.5, Math.max(1.0, (n - trainPositives) / (2.2 * trainPositives))) : 1;

  // Train Logistic Regression via Adam-accelerated gradient descent
  const weights = new Array(d).fill(0);
  let bias = 0;

  const mW = new Array(d).fill(0);
  const vW = new Array(d).fill(0);
  let mB = 0;
  let vB = 0;

  const lr = 0.08;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const epochs = 450;

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const gradW = new Array(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      const xi = XTrain[i];
      for (let j = 0; j < d; j++) {
        z += weights[j] * xi[j];
      }
      const p = sigmoid(z);
      const wSample = yTrain[i] === 1 ? posWeight : 1;
      const err = (p - yTrain[i]) * wSample;
      gradB += err;
      for (let j = 0; j < d; j++) {
        gradW[j] += err * xi[j];
      }
    }

    gradB /= Math.max(1, n);
    for (let j = 0; j < d; j++) {
      gradW[j] = gradW[j] / Math.max(1, n) + l2Penalty * weights[j];
    }

    // Adam update
    mB = beta1 * mB + (1 - beta1) * gradB;
    vB = beta2 * vB + (1 - beta2) * gradB * gradB;
    const mBHat = mB / (1 - Math.pow(beta1, epoch));
    const vBHat = vB / (1 - Math.pow(beta2, epoch));
    bias -= (lr * mBHat) / (Math.sqrt(vBHat) + eps);

    for (let j = 0; j < d; j++) {
      mW[j] = beta1 * mW[j] + (1 - beta1) * gradW[j];
      vW[j] = beta2 * vW[j] + (1 - beta2) * gradW[j] * gradW[j];
      const mHat = mW[j] / (1 - Math.pow(beta1, epoch));
      const vHat = vW[j] / (1 - Math.pow(beta2, epoch));
      weights[j] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
    }
  }

  // Score test cohort
  const testSamples: TestSample[] = testData.map((sample) => {
    let z = bias;
    for (let j = 0; j < d; j++) {
      const zVal = (sample.x[j] - means[j]) / stds[j];
      z += weights[j] * zVal;
    }
    return {
      probability: sigmoid(z),
      label: sample.y,
    };
  });

  const evaluation = evaluateAtThreshold(testSamples, threshold);

  return {
    weights,
    bias,
    means,
    stds,
    l2Penalty,
    trainSamples: n,
    trainPositiveRate,
    testSamples,
    evaluation,
    trainedAt: new Date().toLocaleTimeString(),
  };
}

export function predictRisk(
  readings: VitalReading[],
  model: TrainedModel,
  threshold = 0.5
): PredictionResult {
  const window = readings.slice(-10);
  const maps = window.map((r) => r.map);
  const features = extractFeatures(maps);
  const vec = featuresToVector(features);
  const currentMap = maps.length > 0 ? maps[maps.length - 1] : 0;

  let logOdds = model.bias;
  const contributions: FeatureContribution[] = FEATURE_KEYS.map((key, idx) => {
    const rawValue = vec[idx];
    const standardizedValue =
      maps.length > 0 ? (rawValue - model.means[idx]) / model.stds[idx] : 0;
    const weight = model.weights[idx];
    const contribution = weight * standardizedValue;
    logOdds += contribution;
    return {
      key,
      rawValue,
      standardizedValue,
      weight,
      contribution,
    };
  });

  const probability = maps.length > 0 ? sigmoid(logOdds) : 0;

  let state: AlertState = 'STABLE';
  if (maps.length > 0 && currentMap < 65) {
    state = 'HYPOTENSION_NOW';
  } else if (maps.length >= 3 && probability >= threshold) {
    state = 'RISK_NEXT_5_MIN';
  }

  return {
    state,
    probability,
    logOdds,
    currentMap,
    bufferSize: window.length,
    features,
    contributions,
  };
}
