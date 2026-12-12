export interface PythonScriptFile {
  filename: string;
  stepLabel: string;
  command: string;
  summary: string;
  code: string;
}

export const PYTHON_SCRIPTS: PythonScriptFile[] = [
  {
    filename: 'train.py',
    stepLabel: 'Step 6 · Train & Evaluate Edge Model',
    command: 'python train.py',
    summary:
      'Generates simulated SBP/DBP trajectories, extracts 10-reading MAP features, trains a Logistic Regression model, prints Precision, Recall, and PR-AUC, and saves edge_model.json.',
    code: `"""
train.py — Train and evaluate logistic regression model for hypotension prediction.
"""
import json
import math
import random
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

WINDOW_SIZE = 10
HORIZON_MINUTES = 5
MAP_THRESHOLD = 65.0


def compute_map(sbp: float, dbp: float) -> float:
    return (sbp + 2.0 * dbp) / 3.0


def extract_features(window_maps: list[float]) -> list[float]:
    arr = np.asarray(window_maps[-WINDOW_SIZE:], dtype=float)
    latest = float(arr[-1])
    mean = float(np.mean(arr))
    minimum = float(np.min(arr))
    spread = float(np.max(arr) - np.min(arr))
    x = np.arange(len(arr), dtype=float)
    slope = float(np.polyfit(x, arr, 1)[0]) if len(arr) >= 2 else 0.0
    ref_idx = max(0, len(arr) - 4)
    recent_change = float(arr[-1] - arr[ref_idx])
    return [latest, mean, minimum, spread, slope, recent_change]


def simulate_patient(seed: int, will_drop: bool, minutes: int = 60) -> list[float]:
    rng = random.Random(seed)
    base_map = rng.uniform(82.0, 96.0)
    onset = rng.randint(12, 28) if will_drop else 999
    drop_rate = rng.uniform(1.4, 2.8) if will_drop else 0.0
    maps = []
    for m in range(minutes):
        noise = rng.gauss(0.0, 1.1) + 1.5 * math.sin(m * 0.32)
        val = base_map + noise
        if m >= onset:
            val -= min(34.0, (m - onset) * drop_rate)
        pp = max(24.0, 46.0 * max(0.7, val / base_map))
        dbp = round(val - pp / 3.0)
        sbp = round(dbp + pp)
        maps.append(compute_map(sbp, dbp))
    return maps


def build_dataset(num_patients: int, start_seed: int):
    X, y = [], []
    rng = random.Random(start_seed)
    for i in range(num_patients):
        will_drop = rng.random() < 0.36
        maps = simulate_patient(start_seed * 100 + i, will_drop)
        for t in range(WINDOW_SIZE - 1, len(maps) - HORIZON_MINUTES):
            if maps[t] < MAP_THRESHOLD:
                continue
            feats = extract_features(maps[t - WINDOW_SIZE + 1 : t + 1])
            label = int(any(maps[t + k] < MAP_THRESHOLD for k in range(1, HORIZON_MINUTES + 1)))
            X.append(feats)
            y.append(label)
    return np.asarray(X), np.asarray(y)


def main():
    X_train, y_train = build_dataset(num_patients=90, start_seed=42)
    X_test, y_test = build_dataset(num_patients=45, start_seed=819)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=500)
    clf.fit(X_train_s, y_train)

    probs = clf.predict_proba(X_test_s)[:, 1]
    preds = (probs >= 0.5).astype(int)

    precision = precision_score(y_test, preds, zero_division=0)
    recall = recall_score(y_test, preds, zero_division=0)
    pr_auc = average_precision_score(y_test, probs)

    print("=== Edge Logistic Regression Evaluation (Simulated Cohort) ===")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"PR-AUC    : {pr_auc:.4f}")

    artifact = {
        "weights": clf.coef_[0].tolist(),
        "bias": float(clf.intercept_[0]),
        "means": scaler.mean_.tolist(),
        "stds": scaler.scale_.tolist(),
    }
    with open("edge_model.json", "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    print("Saved trained parameters to edge_model.json")


if __name__ == "__main__":
    main()
`,
  },
  {
    filename: 'edge_server.py',
    stepLabel: 'Step 1 · Restart the Edge Server',
    command: 'python edge_server.py',
    summary:
      'Starts a fresh HTTP edge inference server with an empty 10-reading buffer, computes MAP = (SBP + 2 * DBP) / 3, extracts the 6 rolling features, and returns STABLE, RISK_NEXT_5_MIN, or HYPOTENSION_NOW.',
    code: `"""
edge_server.py — Edge inference server for real-time hypotension risk prediction.
"""
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
import numpy as np

PORT = 5001
BUFFER = deque(maxlen=10)

with open("edge_model.json", "r", encoding="utf-8") as f:
    MODEL = json.load(f)


def compute_map(sbp: float, dbp: float) -> float:
    return (sbp + 2.0 * dbp) / 3.0


def extract_features(window: list[float]) -> list[float]:
    arr = np.asarray(window, dtype=float)
    latest = float(arr[-1])
    mean = float(np.mean(arr))
    minimum = float(np.min(arr))
    spread = float(np.max(arr) - np.min(arr))
    x = np.arange(len(arr), dtype=float)
    slope = float(np.polyfit(x, arr, 1)[0]) if len(arr) >= 2 else 0.0
    recent_change = float(arr[-1] - arr[max(0, len(arr) - 4)])
    return [latest, mean, minimum, spread, slope, recent_change]


def predict_status(sbp: float, dbp: float) -> dict:
    current_map = compute_map(sbp, dbp)
    BUFFER.append(current_map)
    feats = extract_features(list(BUFFER))

    if current_map < 65.0:
        status = "HYPOTENSION_NOW"
        prob = 1.0
    else:
        z = MODEL["bias"]
        for val, w, mu, sd in zip(feats, MODEL["weights"], MODEL["means"], MODEL["stds"]):
            z += w * ((val - mu) / sd)
        prob = 1.0 / (1.0 + math.exp(-z))
        status = "RISK_NEXT_5_MIN" if (len(BUFFER) >= 3 and prob >= 0.5) else "STABLE"

    return {
        "sbp": sbp,
        "dbp": dbp,
        "map": round(current_map, 2),
        "status": status,
        "risk_probability": round(prob, 4),
        "buffer_len": len(BUFFER),
    }


class EdgeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path == "/reset":
            BUFFER.clear()
            self._respond(200, {"status": "BUFFER_CLEARED"})
            return

        if self.path == "/bp":
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length))
            result = predict_status(float(payload["sbp"]), float(payload["dbp"]))
            print(
                f"SBP={result['sbp']:>5.1f} DBP={result['dbp']:>5.1f} "
                f"MAP={result['map']:>5.1f} -> {result['status']} "
                f"(p={result['risk_probability']:.2f})"
            )
            self._respond(200, result)
            return

        self._respond(404, {"error": "Not found"})

    def _respond(self, code: int, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    print(f"Edge server listening on http://127.0.0.1:{PORT} (buffer cleared)")
    HTTPServer(("127.0.0.1", PORT), EdgeHandler).serve_forever()
`,
  },
  {
    filename: 'simulate.py',
    stepLabel: 'Step 2 · Start the Virtual Monitor',
    command: 'python simulate.py bp',
    summary:
      'Streams simulated patient SBP/DBP readings at 1 reading per second (representing 1 minute each). Only some patients drop into hypotension.',
    code: `"""
simulate.py — Virtual blood pressure monitor streaming 1 minute per second.
Usage: python simulate.py bp
"""
import json
import math
import random
import sys
import time
import urllib.request

EDGE_URL = "http://127.0.0.1:5001"


def post_json(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{EDGE_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=3) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_bp():
    patient_idx = 1
    while True:
        will_drop = patient_idx % 2 == 0  # Only some simulated patients drop
        post_json("/reset", {})
        print(f"\\n--- Streaming Patient #{patient_idx:02d} (drop={will_drop}) ---")

        base_map = random.uniform(83.0, 94.0)
        onset = random.randint(12, 22)
        drop_rate = random.uniform(1.5, 2.6)

        for minute in range(1, 46):
            target_map = base_map + random.gauss(0.0, 1.1) + 1.4 * math.sin(minute * 0.3)
            if will_drop and minute >= onset:
                target_map -= min(34.0, (minute - onset) * drop_rate)

            pp = max(24.0, 46.0 * max(0.68, target_map / base_map))
            dbp = round(target_map - pp / 3.0)
            sbp = round(dbp + pp)

            res = post_json("/bp", {"sbp": sbp, "dbp": dbp})
            print(f"[min {minute:02d}] SBP={sbp} DBP={dbp} MAP={res['map']} -> {res['status']}")
            time.sleep(1.0)

        patient_idx += 1


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "bp"
    if mode != "bp":
        raise SystemExit("Usage: python simulate.py bp")
    stream_bp()
`,
  },
];
