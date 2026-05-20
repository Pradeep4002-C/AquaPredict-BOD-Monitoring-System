const fieldConfig = [
  { name: "pH", label: "pH", unit: "0-14", step: "0.1", min: "0", max: "14", placeholder: "e.g. 7.0" },
  { name: "COD", label: "COD", unit: "mg/L", step: "1", min: "0", max: "2000", placeholder: "e.g. 300" },
  { name: "DO", label: "Dissolved O2", unit: "mg/L", step: "0.1", min: "0", max: "20", placeholder: "e.g. 5.5" },
  { name: "TSS", label: "TSS", unit: "mg/L", step: "1", min: "0", max: "2000", placeholder: "Enter value" },
  { name: "Temperature", label: "Temperature", unit: "deg C", step: "0.1", min: "0", max: "60", placeholder: "e.g. 25" },
  { name: "Turbidity", label: "Turbidity", unit: "NTU", step: "1", min: "0", max: "5000", placeholder: "Enter value" },
  { name: "FlowRate", label: "Flow Rate", unit: "m3/h", step: "10", min: "0", max: "100000", placeholder: "Enter value" },
  { name: "NH3", label: "Ammonia NH3", unit: "mg/L", step: "0.1", min: "0", max: "1000", placeholder: "Enter value" },
];

export default function InputPanel({
  formData,
  invalidFields,
  formError,
  loading,
  onInputChange,
  onSubmit,
  onReset,
  registerFieldRef,
}) {
  return (
    <section className="panel input-panel" aria-labelledby="input-panel-title">
      <div className="panel-header">
        <div className="panel-icon blue" aria-hidden="true">
          IN
        </div>
        <h2 id="input-panel-title" className="panel-title">
          Water Parameters
        </h2>
        <span className="panel-index">01</span>
      </div>

      <form className="form-grid-2col" onSubmit={onSubmit} noValidate>
        {fieldConfig.map((field) => {
          const isInvalid = Boolean(invalidFields[field.name]);
          const id = `field-${field.name}`;

          return (
            <div className="field" key={field.name}>
              <label htmlFor={id}>
                <span className="field-label-text">{field.label}</span>
                <span className="field-label-unit">{field.unit}</span>
              </label>
              <input
                ref={(el) => registerFieldRef(field.name, el)}
                id={id}
                type="number"
                step={field.step}
                min={field.min}
                max={field.max}
                name={field.name}
                value={formData[field.name]}
                onChange={onInputChange}
                placeholder={field.placeholder}
                className={isInvalid ? "field-input input-invalid" : "field-input"}
                aria-invalid={isInvalid ? "true" : "false"}
                aria-describedby={formError ? "form-error" : undefined}
              />
              <span className="field-range">
                Range: {field.min} to {field.max}
              </span>
            </div>
          );
        })}

        <div className="button-row">
          <button type="submit" className="predict-button" disabled={loading}>
            {loading ? (
              <>
                <span className="spinner" />
                Predicting...
              </>
            ) : (
              <>
                <svg width="15" height="15" viewBox="0 0 15 15" fill="none" aria-hidden="true">
                  <path
                    d="M3 7.5h9M9 4l3.5 3.5L9 11"
                    stroke="currentColor"
                    strokeWidth="1.6"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                Run Prediction
              </>
            )}
          </button>
          <button type="button" className="reset-button" onClick={onReset} disabled={loading}>
            Reset
          </button>
        </div>
      </form>

      {formError && (
        <p id="form-error" className="form-error" role="alert">
          <svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true">
            <circle cx="7" cy="7" r="6.25" stroke="currentColor" strokeWidth="1.5" />
            <path
              d="M7 4.5v3M7 9.5h.01"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          </svg>
          {formError}
        </p>
      )}
    </section>
  );
}
