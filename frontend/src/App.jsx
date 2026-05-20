import { useEffect, useRef, useState } from "react";
import InputPanel from "./InputPanel";
import MetricsCard from "./MetricsCard";
import ResultCard from "./ResultCard";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:5000";
const API_VERSION_PREFIX = "/api/v1";
const API_URL = `${API_BASE}${API_VERSION_PREFIX}/predict`;
const METRICS_URL = `${API_BASE}${API_VERSION_PREFIX}/metrics`;
const API_KEY = import.meta.env.VITE_API_KEY || "default-dev-key";
const REQUEST_TIMEOUT_MS = Number(import.meta.env.VITE_REQUEST_TIMEOUT_MS || 10000);

const initialFormData = {
  pH: "",
  COD: "",
  DO: "",
  TSS: "",
  Temperature: "",
  Turbidity: "",
  FlowRate: "",
  NH3: "",
};

const formFieldNames = Object.keys(initialFormData);
const fieldRanges = {
  pH: [0, 14],
  COD: [0, 2000],
  DO: [0, 20],
  TSS: [0, 2000],
  Temperature: [0, 60],
  Turbidity: [0, 5000],
  FlowRate: [0, 100000],
  NH3: [0, 1000],
};

async function parseApiResponse(response) {
  const ct = response.headers.get("content-type") || "";
  if (ct.includes("application/json")) return response.json();
  return { message: await response.text() };
}

async function fetchWithTimeout(url, options = {}, timeoutMs = REQUEST_TIMEOUT_MS) {
  const controller = new AbortController();
  const timerId = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    window.clearTimeout(timerId);
  }
}

function createApiHeaders() {
  const headers = { "Content-Type": "application/json" };
  if (API_KEY) headers.Authorization = `Bearer ${API_KEY}`;
  return headers;
}

function getErrorMessage(data, fallback) {
  if (!data || typeof data !== "object") return fallback;
  return data.details || data.error || data.message || fallback;
}

function isAbortError(error) {
  return error instanceof DOMException && error.name === "AbortError";
}

function formatThreshold(value) {
  const numericValue = Number(value);
  return Number.isFinite(numericValue) ? `${numericValue.toFixed(2)} mg/L` : "backend threshold";
}

function isValidStatusDetails(details) {
  return (
    details &&
    typeof details === "object" &&
    typeof details.status_class === "string" &&
    typeof details.status_label === "string" &&
    typeof details.active_segment === "string" &&
    typeof details.helper === "string" &&
    typeof details.recommendation === "string"
  );
}

function isValidRangeGuide(rangeGuide) {
  return (
    Array.isArray(rangeGuide) &&
    rangeGuide.length === 3 &&
    rangeGuide.every(
      (item) =>
        item &&
        typeof item.status === "string" &&
        typeof item.status_label === "string" &&
        typeof item.active_segment === "string" &&
        typeof item.description === "string"
    )
  );
}

export default function App() {
  const [theme, setTheme] = useState(() => localStorage.getItem("theme") || "light");
  const [formData, setFormData] = useState(initialFormData);
  const [invalidFields, setInvalidFields] = useState({});
  const [formError, setFormError] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [predictionStatusDetails, setPredictionStatusDetails] = useState(null);
  const [predictionThresholds, setPredictionThresholds] = useState(null);
  const [predictionRangeGuide, setPredictionRangeGuide] = useState(null);
  const [predictionProgress, setPredictionProgress] = useState(0);
  const [resultVersion, setResultVersion] = useState(0);
  const [loading, setLoading] = useState(false);
  const [apiError, setApiError] = useState("");
  const [metricsData, setMetricsData] = useState(null);
  const [metricsLoading, setMetricsLoading] = useState(true);
  const [metricsError, setMetricsError] = useState("");
  const fieldRefs = useRef({});
  const activeRange = predictionStatusDetails?.active_segment || "";
  const safeThresholdLabel = formatThreshold(predictionThresholds?.safe_threshold ?? metricsData?.safe_threshold);
  const moderateThresholdLabel = formatThreshold(
    predictionThresholds?.moderate_threshold ?? metricsData?.moderate_threshold
  );
  const rangeGuide = predictionRangeGuide || metricsData?.range_guide || [];

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("theme", theme);
  }, [theme]);

  useEffect(() => {
    (async () => {
      setMetricsLoading(true);
      setMetricsError("");
      try {
        const res = await fetchWithTimeout(METRICS_URL, { headers: createApiHeaders() });
        const data = await parseApiResponse(res);
        if (!res.ok) {
          setMetricsError(getErrorMessage(data, "Failed to load metrics."));
          return;
        }
        setMetricsData(data);
      } catch (error) {
        setMetricsError(
          isAbortError(error)
            ? "Metrics request timed out. Please try again."
            : "Could not connect to the metrics service."
        );
      } finally {
        setMetricsLoading(false);
      }
    })();
  }, []);

  const registerFieldRef = (name, el) => {
    fieldRefs.current[name] = el;
  };

  const handleInputChange = (e) => {
    const { name, value } = e.target;
    setFormData((prev) => ({ ...prev, [name]: value }));
    if (formError || apiError) {
      setFormError("");
      setApiError("");
    }
    if (invalidFields[name]) {
      setInvalidFields((prev) => ({ ...prev, [name]: false }));
    }
  };

  const validateFormData = () => {
    const bad = {};

    for (const fieldName of formFieldNames) {
      const value = String(formData[fieldName]).trim();
      const numericValue = Number(value);
      const [min, max] = fieldRanges[fieldName];

      if (!value || !Number.isFinite(numericValue) || numericValue < min || numericValue > max) {
        bad[fieldName] = true;
      }
    }

    const invalidKeys = Object.keys(bad);
    if (invalidKeys.length) {
      setInvalidFields(bad);
      setFormError("Please enter numeric values within the allowed range for every field.");
      fieldRefs.current[invalidKeys[0]]?.focus();
      return false;
    }

    setInvalidFields({});
    setFormError("");
    return true;
  };

  const handleReset = () => {
    setFormData(initialFormData);
    setInvalidFields({});
    setFormError("");
    setApiError("");
    setPrediction(null);
    setPredictionStatusDetails(null);
    setPredictionThresholds(null);
    setPredictionRangeGuide(null);
    setPredictionProgress(0);
    setResultVersion((prev) => prev + 1);
  };

  const handleThemeToggle = () => {
    setTheme((currentTheme) => (currentTheme === "dark" ? "light" : "dark"));
  };

  const handlePredict = async (e) => {
    e.preventDefault();
    if (!validateFormData()) return;

    setLoading(true);
    setApiError("");

    try {
      const payload = Object.fromEntries(
        Object.entries(formData).map(([key, value]) => [key, parseFloat(String(value).trim())])
      );

      const res = await fetchWithTimeout(API_URL, {
        method: "POST",
        headers: createApiHeaders(),
        body: JSON.stringify(payload),
      });

      const data = await parseApiResponse(res);
      if (!res.ok) {
        setApiError(getErrorMessage(data, "Prediction failed."));
        return;
      }

      const bod = Number(data.predicted_bod);
      if (!Number.isFinite(bod)) {
        setApiError("Server returned an invalid prediction value.");
        return;
      }

      if (!["Safe", "Moderate", "Polluted"].includes(data.status)) {
        setApiError("Server returned an invalid prediction status.");
        return;
      }

      const safe_threshold = Number(data.safe_threshold);
      const moderate_threshold = Number(data.moderate_threshold);
      const progressPercent = Number(data.progress_percent);

      if (!isValidStatusDetails(data.status_details)) {
        setApiError("Server returned incomplete status metadata.");
        return;
      }

      if (!isValidRangeGuide(data.range_guide)) {
        setApiError("Server returned incomplete range guide metadata.");
        return;
      }

      setPrediction(bod);
      setPredictionStatusDetails(data.status_details);
      if (Number.isFinite(safe_threshold) && Number.isFinite(moderate_threshold)) {
        setPredictionThresholds({ safe_threshold, moderate_threshold });
      }
      setPredictionRangeGuide(data.range_guide);
      setPredictionProgress(Number.isFinite(progressPercent) ? Math.min(100, Math.max(0, progressPercent)) : 0);
      setResultVersion((prev) => prev + 1);
    } catch (error) {
      setApiError(
        isAbortError(error)
          ? "Prediction request timed out. Please try again."
          : "Could not connect to the prediction service."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page">
      <nav className="topbar">
        <div className="topbar-brand">
          <div className="brand-icon" aria-hidden="true">
            AQ
          </div>
          <span className="brand-name">AquaPredict</span>
          <span className="brand-sep">/</span>
          <span className="brand-sub">BOD Monitoring System</span>
        </div>
        <div className="topbar-actions">
          <button
            type="button"
            className="theme-toggle"
            onClick={handleThemeToggle}
            aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
          >
            {theme === "dark" ? "Light" : "Dark"}
          </button>
          <div className="topbar-badge">
            <span className="live-dot" />
            ML Model Active
          </div>
        </div>
      </nav>

      <main className="dashboard-shell">
        <header className="header-block">
          <div className="header-copy">
            <p className="eyebrow">Operational water quality monitoring</p>
            <h1>
              Wastewater <span>BOD Prediction</span> Dashboard
            </h1>
            <p className="subtitle">
              Estimate biochemical oxygen demand from eight key measurements and review
              model quality in the same workspace.
            </p>
          </div>

          <div className="hero-stats" aria-label="System overview">
            <div className="hero-stat">
              <span className="hero-stat-label">Inputs</span>
              <strong>8 sensors</strong>
            </div>
            <div className="hero-stat">
              <span className="hero-stat-label">Output</span>
              <strong>BOD mg/L</strong>
            </div>
            <div className="hero-stat">
              <span className="hero-stat-label">Status</span>
              <strong>{loading ? "Running" : prediction === null ? "Ready" : "Updated"}</strong>
            </div>
          </div>
        </header>

        <section className="dashboard-grid" aria-label="Prediction dashboard">
          <InputPanel
            formData={formData}
            invalidFields={invalidFields}
            formError={formError}
            loading={loading}
            onInputChange={handleInputChange}
            onSubmit={handlePredict}
            onReset={handleReset}
            registerFieldRef={registerFieldRef}
          />

          <div className="results-stack">
            <ResultCard
              key={resultVersion}
              prediction={prediction}
              statusDetails={predictionStatusDetails}
              apiError={apiError}
              loading={loading}
              progressPercent={predictionProgress}
            />

            <section className="panel range-guide-panel" aria-labelledby="range-guide-title">
              <div className="panel-header">
                <div className="panel-icon green" aria-hidden="true">
                  RG
                </div>
                <h2 id="range-guide-title" className="panel-title">
                  BOD Range Guide
                </h2>
                <span className="panel-index">04</span>
              </div>

              <p className="range-guide-caption">
                Status thresholds are provided by the backend model service.
              </p>

              <div className="range-guide-list">
                {isValidRangeGuide(rangeGuide) ? (
                  rangeGuide.map((item) => (
                    <div
                      key={item.status}
                      className={`range-guide-row range-${item.active_segment}${
                        activeRange === item.active_segment ? " is-active" : ""
                      }`}
                      style={{ "--status-color": item.color }}
                    >
                      <span className="range-dot" />
                      <div>
                        <strong>{item.status_label}</strong>
                        <span>{item.description}</span>
                      </div>
                    </div>
                  ))
                ) : (
                  <>
                    <div className="range-guide-row range-neutral">
                      <span className="range-dot" />
                      <div>
                        <strong>Safe</strong>
                        <span>Below {safeThresholdLabel}</span>
                      </div>
                    </div>
                    <div className="range-guide-row range-neutral">
                      <span className="range-dot" />
                      <div>
                        <strong>Moderate</strong>
                        <span>{safeThresholdLabel} to {moderateThresholdLabel}</span>
                      </div>
                    </div>
                    <div className="range-guide-row range-neutral">
                      <span className="range-dot" />
                      <div>
                        <strong>Polluted</strong>
                        <span>At or above {moderateThresholdLabel}</span>
                      </div>
                    </div>
                  </>
                )}
              </div>
            </section>
          </div>

          <div className="right-stack">
            <MetricsCard metricsData={metricsData} loading={metricsLoading} error={metricsError} />
          </div>
        </section>
      </main>
    </div>
  );
}
