function fmtR2(value) {
  const numericValue = Number(value);
  return Number.isFinite(numericValue) ? `${(numericValue * 100).toFixed(2)}%` : "--";
}

function fmt2(value) {
  const numericValue = Number(value);
  return Number.isFinite(numericValue) ? numericValue.toFixed(2) : "--";
}

export default function MetricsCard({ metricsData, loading, error }) {
  return (
    <section className="panel metrics-panel" aria-labelledby="metrics-title">
      <div className="panel-header">
        <div className="panel-icon green" aria-hidden="true">
          ML
        </div>
        <h2 id="metrics-title" className="panel-title">
          Model Performance
        </h2>
        <span className="panel-index">03</span>
      </div>

      {loading && (
        <div className="metrics-loading">
          <span className="spinner-small" />
          <p className="metrics-message">Loading metrics...</p>
        </div>
      )}

      {error && !loading && (
        <p className="metrics-error" role="alert">
          {error}
        </p>
      )}

      {!loading && !error && metricsData && (
        <div className="metrics-stack">
          <div className="stat-card stat-card-accent">
            <span className="stat-label">Model</span>
            <strong className="stat-value stat-model">{metricsData.model_name || "--"}</strong>
          </div>
          <div className="stat-card">
            <span className="stat-label">R2 Score</span>
            <strong className="stat-value">{fmtR2(metricsData.r2_score)}</strong>
          </div>
          <div className="stat-card">
            <span className="stat-label">Mean Absolute Error</span>
            <strong className="stat-value">{fmt2(metricsData.mae)}</strong>
          </div>
          <div className="stat-card">
            <span className="stat-label">Root Mean Square Error</span>
            <strong className="stat-value">{fmt2(metricsData.rmse)}</strong>
          </div>
        </div>
      )}
    </section>
  );
}
