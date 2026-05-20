const EMPTY_STATUS = {
  statusClass: "result-neutral",
  statusLabel: "Awaiting Input",
  activeSegment: null,
  helper: "Enter water parameters and run a prediction to analyze BOD levels.",
  recommendation: "Submit a sample to receive a treatment recommendation.",
};

function normalizeStatusDetails(statusDetails) {
  if (!statusDetails) return EMPTY_STATUS;
  return {
    statusClass: statusDetails.status_class || EMPTY_STATUS.statusClass,
    statusLabel: statusDetails.status_label || EMPTY_STATUS.statusLabel,
    activeSegment: statusDetails.active_segment || EMPTY_STATUS.activeSegment,
    helper: statusDetails.helper || EMPTY_STATUS.helper,
    recommendation: statusDetails.recommendation || EMPTY_STATUS.recommendation,
    color: statusDetails.color,
  };
}

export default function ResultCard({ prediction, statusDetails, apiError, loading, progressPercent }) {
  const { statusClass, statusLabel, activeSegment, helper, recommendation, color } =
    normalizeStatusDetails(statusDetails);
  const displayValue = prediction !== null ? prediction.toFixed(2) : "--";
  const showEmptyState = prediction === null && !apiError && !loading;
  const scaleWidth = Number.isFinite(progressPercent) ? Math.min(100, Math.max(0, progressPercent)) : 0;

  return (
    <section
      className={`panel result-panel ${statusClass}`}
      data-value={prediction !== null ? prediction.toFixed(0) : ""}
      style={{ "--status-color": color }}
      aria-labelledby="result-title"
    >
      <div className="panel-header">
        <div className="panel-icon" aria-hidden="true">
          RD
        </div>
        <h2 id="result-title" className="panel-title">
          Prediction Result
        </h2>
        <span className="panel-index">02</span>
      </div>

      {showEmptyState ? (
        <div className="result-empty-state">
          <div className="empty-icon" aria-hidden="true">
            BOD
          </div>
          <p className="empty-message">
            Enter the measurements and click <strong>Run Prediction</strong>.
          </p>
        </div>
      ) : (
        <>
          <p className="result-kicker">{loading ? "Processing sample" : "Predicted BOD Level"}</p>

          <div className="result-value-container">
            <p className="result-value">{loading ? "..." : displayValue}</p>
            <p className="result-unit">mg/L</p>
          </div>

          <div className="status-scale-container">
            <div className="status-scale">
              <div
                className={`status-scale-fill status-scale-fill-${activeSegment || "neutral"}`}
                style={{ width: `${loading ? 0 : scaleWidth}%` }}
                aria-hidden="true"
              />
              <div className={`scale-segment scale-safe${activeSegment === "safe" ? " is-active" : ""}`}>Safe</div>
              <div className={`scale-segment scale-moderate${activeSegment === "moderate" ? " is-active" : ""}`}>
                Moderate
              </div>
              <div className={`scale-segment scale-polluted${activeSegment === "polluted" ? " is-active" : ""}`}>
                Polluted
              </div>
            </div>
          </div>

          <div className="status-badge">
            <span className="badge-dot" />
            {loading ? "Running model" : statusLabel}
          </div>

          <p className="result-helper">
            {loading ? "Calculating the latest prediction from your submitted values." : helper}
          </p>

          <div className="result-recommendation">
            <span>Recommendation</span>
            <strong>{loading ? "Waiting for the model response." : recommendation}</strong>
          </div>
        </>
      )}

      {apiError && (
        <div className="result-error" role="alert">
          <span className="error-icon" aria-hidden="true">
            !
          </span>
          <span className="error-text">{apiError}</span>
        </div>
      )}
    </section>
  );
}
