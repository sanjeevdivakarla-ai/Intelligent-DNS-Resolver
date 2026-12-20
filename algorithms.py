"""DNS selection algorithms, written as separate functions for easy explanation."""
import math                         # Square roots and missing numerical values.
import statistics as stats          # Mean and median calculations.
import time                         # Measure ranking execution time.
from collections import deque       # Store a fixed-size rolling window.
import numpy as np                  # Matrix operations for TOPSIS.
import pandas as pd                 # Create the final comparison table.
from dns_probe import SERVERS, TIMEOUT  # Resolver names and timeout in seconds.

# Names used by the Streamlit dashboard.
ALGORITHMS = ["Minimum RTT", "EWMA", "TOPSIS", "Kalman Filter", "AP-TOPSIS", "Static DNS"]
MAIN_ALGORITHMS = ALGORITHMS[:5]     # Five main algorithms, excluding Static DNS.
WINDOW = 20                         # Retain the latest 20 probe attempts.
ALPHA = 0.4                         # EWMA weight for the newest observation.
WARMUP = 5                          # Initial observations used to establish history.
FIXED = (0.5, 0.2, 0.3)             # Fixed latency, jitter and failure weights.
Q = 25.0                            # Kalman process noise variance (ms squared).
R = 400.0                           # Kalman measurement noise variance (ms squared).


# ==================== 1. MINIMUM AVERAGE RTT ====================
def minimum_rtt(metrics):
    """Rank resolvers by the mean of their recent successful RTTs."""
    scores = {}                     # Store average latency for each resolver.
    for server in SERVERS:          # Visit each of the four resolvers.
        scores[server] = metrics[server]["mean"]  # Read the rolling average RTT.
    return sorted(scores, key=scores.get)  # Lowest RTT first; ties keep server order.


# ==================== 2. EWMA ====================
def update_ewma(previous, measured):
    """Update the exponentially weighted moving average after a success."""
    if previous is None:            # No previous estimate exists yet.
        return measured             # Initialize using the first measured RTT.
    recent = ALPHA * measured       # Give the new observation 40% importance.
    history = (1 - ALPHA) * previous  # Give the previous estimate 60% importance.
    return recent + history         # Return the updated latency estimate.


def ewma_selection(metrics):
    """Rank resolvers using their EWMA latency estimates."""
    scores = {}                     # Store the smoothed latency estimates.
    for server in SERVERS:          # Examine each resolver.
        scores[server] = metrics[server]["ewma"]  # Read its latest EWMA estimate.
    return sorted(scores, key=scores.get)  # Lowest estimated latency first.


# ==================== 3. TOPSIS ====================
def topsis(metrics, latency_key="mean", weights=FIXED):
    """Rank resolvers by their closeness to the ideal multi-criteria solution."""
    # Step 1: Build the decision matrix (four resolvers, three cost criteria).
    matrix = np.array([
        [metrics[s][latency_key], metrics[s]["jitter"], metrics[s]["failure"]]
        for s in SERVERS
    ], dtype=float)

    # Step 2: Calculate the Euclidean norm of each criterion column.
    norms = np.linalg.norm(matrix, axis=0)
    # Divide each column by its norm; a zero column remains zero.
    normalized = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)

    # Step 3: Multiply each normalized column by its criterion weight.
    weighted = normalized * np.array(weights)

    # Step 4: All criteria are costs, so smaller values are preferable.
    ideal_best = weighted.min(axis=0)   # Smallest value in each weighted column.
    ideal_worst = weighted.max(axis=0)  # Largest value in each weighted column.

    # Step 5: Calculate each resolver's Euclidean distance from both ideals.
    distance_best = np.linalg.norm(weighted - ideal_best, axis=1)
    distance_worst = np.linalg.norm(weighted - ideal_worst, axis=1)

    # Step 6: Calculate C = D_worst / (D_best + D_worst).
    denominator = distance_best + distance_worst
    # Identical alternatives have zero denominator, so give them equal scores.
    closeness = np.divide(distance_worst, denominator,
                          out=np.full(len(SERVERS), 0.5), where=denominator > 0)

    # Step 7: Store every calculation for the Streamlit decision-matrix tables.
    details = {}                    # One row per resolver.
    for i, server in enumerate(SERVERS):
        details[server] = {
            "predicted_latency": matrix[i, 0],     # Input latency (mean or Kalman).
            "jitter": matrix[i, 1],                # Input jitter in ms.
            "failure": matrix[i, 2],               # Input failure fraction.
            "normalized_latency": normalized[i, 0],  # Unit-free latency.
            "normalized_jitter": normalized[i, 1],   # Unit-free jitter.
            "normalized_failure": normalized[i, 2],  # Unit-free failure.
            "weighted_latency": weighted[i, 0],    # Latency after weighting.
            "weighted_jitter": weighted[i, 1],     # Jitter after weighting.
            "weighted_failure": weighted[i, 2],    # Failure after weighting.
            "ideal_distance": distance_best[i],    # Distance from ideal best.
            "worst_distance": distance_worst[i],   # Distance from ideal worst.
            "closeness": closeness[i],             # Final TOPSIS score.
        }

    # Step 8: Highest closeness is best. Retain remaining ranks for failover.
    scores = {s: details[s]["closeness"] for s in SERVERS}
    ranking = sorted(scores, key=scores.get, reverse=True)
    return ranking, details         # Return both ranking and intermediate results.


def fixed_topsis(metrics):
    """Ordinary TOPSIS baseline: mean RTT and constant metric weights."""
    ranking, _ = topsis(metrics, "mean", FIXED)  # Use 50%, 20%, 30% weights.
    return ranking                  # Return the best resolver followed by backups.


# ==================== 4. KALMAN FILTER ====================
def update_kalman(previous, variance, observation):
    """Scalar random-walk Kalman prediction and measurement correction."""
    predicted_variance = variance + Q  # Prediction: uncertainty increases by Q.
    gain = 0.0                      # No correction unless a response arrives.
    if not observation["success"]:  # A failed query has no valid RTT measurement.
        return previous, predicted_variance, gain  # Keep estimate, grow uncertainty.

    measured = float(observation["latency_ms"])  # Actual measured RTT in ms.
    if previous is None:            # Initialize on the first successful observation.
        return measured, R, gain    # Initial estimate and measurement variance.

    # Prediction assumes next RTT is near the previous estimated RTT (A = 1).
    predicted_latency = previous
    gain = predicted_variance / (predicted_variance + R)  # Kalman gain.
    error = measured - predicted_latency  # Innovation: measured minus predicted.
    estimate = predicted_latency + gain * error  # Correct the latency estimate.
    new_variance = predicted_variance * (1 - gain)  # Correct the uncertainty.
    return estimate, new_variance, gain  # Save state for the next observation.


def kalman_filter_selection(metrics):
    """Rank resolvers using the Kalman latency estimate for the next query."""
    scores = {}                     # Store the Kalman estimate for each resolver.
    for server in SERVERS:          # Visit every resolver.
        scores[server] = metrics[server]["kalman"]  # Read its predicted latency.
    return sorted(scores, key=scores.get)  # Lowest predicted latency first.


# ==================== 5. AP-TOPSIS (PROPOSED) ====================
def adaptive_weights(metrics):
    """Automatically adjust latency, jitter and failure importance."""
    median_jitter = stats.median(v["jitter"] for v in metrics.values())  # Typical instability.
    max_failure = max(v["failure"] for v in metrics.values())  # Worst observed failure rate.
    j = min(median_jitter / 60, 1)   # Convert jitter to a bounded signal (0 to 1).
    f = min(max_failure / 0.35, 1)   # Convert failure to a bounded signal (0 to 1).
    latency_weight = 0.70           # Base importance of latency.
    jitter_weight = 0.10 + 0.35 * j  # Increase jitter importance under instability.
    failure_weight = 0.20 + 0.80 * f  # Increase reliability importance under failures.
    raw = (latency_weight, jitter_weight, failure_weight)  # Unnormalized weights.
    total = sum(raw)                 # Sum of the three weights.
    return tuple(x / total for x in raw)  # Normalize so the weights sum to one.


def ap_topsis(metrics, weights=None):
    """Proposed hybrid: Kalman prediction + adaptive weighting + TOPSIS."""
    if weights is None:             # Calculate weights unless already supplied.
        weights = adaptive_weights(metrics)  # Adapt to the current network history.
    # Use Kalman-predicted latency instead of the rolling average in TOPSIS.
    ranking, details = topsis(metrics, "kalman", weights)
    return ranking, details         # Best resolver first; other ranks are backups.


# ==================== STATIC DNS (REFERENCE) ====================
def static_dns():
    """Always prefer the first configured resolver (Google)."""
    return list(SERVERS)            # Fixed order; other resolvers are backups.


# ==================== SHARED MONITORING AND EXECUTION ====================
class Selector:
    """Maintain one common monitoring history for fair algorithm comparison."""
    def __init__(self):
        self.history = {s: deque(maxlen=WINDOW) for s in SERVERS}  # Recent attempts.
        self.ewma = {s: None for s in SERVERS}       # EWMA state per resolver.
        self.kalman = {s: None for s in SERVERS}     # Kalman state per resolver.
        self.variance = {s: R for s in SERVERS}     # Initial uncertainty per resolver.
        self.gain = {s: 0.0 for s in SERVERS}       # Latest Kalman correction gain.
        self.detail = {}                           # AP-TOPSIS intermediate results.

    def update(self, observations):
        for observation in observations:           # Process each new monitoring probe.
            server = observation["resolver"]       # Identify the measured resolver.
            self.history[server].append(observation)  # Add to its rolling window.
            if observation["success"]:             # EWMA only uses valid RTTs.
                measured = float(observation["latency_ms"])
                self.ewma[server] = update_ewma(self.ewma[server], measured)
            # Kalman updates uncertainty even if the measurement is missing.
            self.kalman[server], self.variance[server], self.gain[server] = update_kalman(
                self.kalman[server], self.variance[server], observation)

    def metrics(self):
        output = {}                               # Shared metrics for all algorithms.
        for server, history in self.history.items():
            ok = [r["latency_ms"] for r in history if r["success"]]  # Valid RTTs only.
            fallback = TIMEOUT * 1000              # Convert timeout seconds to ms.
            output[server] = {
                "mean": stats.mean(ok) if ok else fallback,  # Rolling average RTT.
                "ewma": self.ewma[server] if ok else fallback,  # Smoothed latency.
                "kalman": self.kalman[server] if ok else fallback,  # Predicted latency.
                "uncertainty": math.sqrt(self.variance[server] + Q),  # Next-step std dev.
                "gain": self.gain[server],        # Current Kalman gain.
                "jitter": stats.mean(abs(b-a) for a,b in zip(ok,ok[1:])) if len(ok)>1 else 0.,
                "failure": 1-len(ok)/len(history) if history else 1.,  # Failed fraction.
            }
        return output                             # Return metrics for every resolver.

    def rankings(self):
        metrics = self.metrics()                   # Same metrics for all algorithms.
        weights = adaptive_weights(metrics)        # Compute shared adaptive weights.
        self.timing = {}                           # Ranking-only time in microseconds.
        ranks = {}                                 # Store each algorithm's ranking.
        jobs = [                                   # Explicit named algorithm functions.
            ("Minimum RTT", minimum_rtt),
            ("EWMA", ewma_selection),
            ("TOPSIS", fixed_topsis),
            ("Kalman Filter", kalman_filter_selection),
        ]
        for name, algorithm in jobs:               # Execute each baseline algorithm.
            start = time.perf_counter_ns()          # Start ranking timer.
            ranks[name] = algorithm(metrics)       # Run the named algorithm.
            self.timing[name] = (time.perf_counter_ns()-start)/1000  # Convert ns to µs.
        start = time.perf_counter_ns()              # Time our proposed ranking.
        ranks["AP-TOPSIS"], self.detail = ap_topsis(metrics, weights)
        self.timing["AP-TOPSIS"] = (time.perf_counter_ns()-start)/1000
        start = time.perf_counter_ns()              # Time static reference ranking.
        ranks["Static DNS"] = static_dns()           # Always use the configured order.
        self.timing["Static DNS"] = (time.perf_counter_ns()-start)/1000
        return metrics, weights, ranks             # Keep existing dashboard interface.


# ==================== FINAL PERFORMANCE COMPARISON ====================
def summary(results):
    rows = []                                     # One comparison row per algorithm.
    for name in ALGORITHMS:                        # Include five algorithms and reference.
        g = sorted([r for r in results if r["algorithm"] == name], key=lambda r:r["batch"])
        if not g:                                 # Skip algorithms without results.
            continue
        ok = [r["latency_ms"] for r in g if r["success"]]  # Successful client resolutions.
        rows.append({
            "Algorithm": name,                    # Algorithm label.
            "Queries": len(g),                     # Number of client queries.
            "Avg resolution (ms)": stats.mean(ok) if ok else math.nan,  # Mean successful time.
            "P95 (ms)": float(pd.Series(ok).quantile(.95)) if ok else math.nan,  # 95th percentile.
            "Jitter (ms)": stats.mean(abs(b-a) for a,b in zip(ok,ok[1:])) if len(ok)>1 else math.nan,
            "Failure (%)": 100*(1-len(ok)/len(g)),  # Final failed queries.
            "Success (%)": 100*len(ok)/len(g),      # Final successful queries.
            "Primary failure (%)": 100*(1-stats.mean(r["primary_success"] for r in g)),
            "Mean cost (ms)": stats.mean(r["cost_ms"] for r in g),  # All attempts' time.
            "Switches": sum(a["primary"]!=b["primary"] for a,b in zip(g,g[1:])),
            "Failover attempts": sum(r["failovers"] for r in g),  # Backup attempts.
            "Recovered queries": sum(r["recovered"] for r in g),  # Successful failover.
            "Ranking time (µs)": stats.mean(r.get("ranking_us",0) for r in g)
                if all("ranking_us" in r for r in g) else math.nan,
        })
    return pd.DataFrame(rows)                     # Dashboard-ready comparison table.
