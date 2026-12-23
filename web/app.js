/* ChurnLens dashboard controller: vanilla JS, no build step required. */

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    modelInfo: null,
    result: null,
    activePreset: null,
    loading: false,
    requestId: 0,
    showAllDrivers: false,
    batchData: null,
    batchBusy: false,
    toastTimer: null,
  };

  const PRESETS = {
    new: {
      partner: false,
      dependents: false,
      tenure: 2,
      phone_service: true,
      multiple_lines: false,
      internet_service: "Fiber optic",
      online_security: false,
      online_backup: false,
      device_protection: false,
      tech_support: false,
      streaming_tv: true,
      streaming_movies: true,
      contract: "Month-to-month",
      paperless_billing: true,
      payment_method: "Electronic check",
      monthly_charges: 94.85,
      total_charges: 188.5,
    },
    loyal: {
      partner: true,
      dependents: true,
      tenure: 48,
      phone_service: true,
      multiple_lines: true,
      internet_service: "DSL",
      online_security: true,
      online_backup: true,
      device_protection: true,
      tech_support: true,
      streaming_tv: true,
      streaming_movies: true,
      contract: "Two year",
      paperless_billing: false,
      payment_method: "Bank transfer (automatic)",
      monthly_charges: 80.5,
      total_charges: 3864,
    },
    fiber: {
      partner: false,
      dependents: false,
      tenure: 8,
      phone_service: true,
      multiple_lines: false,
      internet_service: "Fiber optic",
      online_security: false,
      online_backup: true,
      device_protection: false,
      tech_support: false,
      streaming_tv: false,
      streaming_movies: false,
      contract: "Month-to-month",
      paperless_billing: true,
      payment_method: "Credit card (automatic)",
      monthly_charges: 79.99,
      total_charges: 639.92,
    },
  };

  const RANGE_PAIRS = [
    { range: "tenure", number: "tenure-number" },
    { range: "monthly_charges", number: "monthly-number" },
  ];

  const CHECKBOX_FIELDS = [
    "partner",
    "dependents",
    "phone_service",
    "multiple_lines",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
    "paperless_billing",
  ];

  // ------------------------------------------------------------------ helpers
  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (character) => {
      const entities = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
      return entities[character];
    });
  }

  function clamp(value, minimum, maximum) {
    return Math.min(maximum, Math.max(minimum, value));
  }

  function formatNumber(value, digits = 3) {
    const number = Number(value);
    return Number.isFinite(number) ? number.toFixed(digits) : "—";
  }

  function formatPercent(value, digits = 1) {
    const number = Number(value);
    return Number.isFinite(number) ? `${(number * 100).toFixed(digits)}%` : "—";
  }

  function formatInteger(value) {
    const number = Number(value);
    return Number.isFinite(number)
      ? new Intl.NumberFormat("en-US").format(Math.round(number))
      : "—";
  }

  function setText(id, text) {
    const node = $(id);
    if (node) node.textContent = text;
  }

  function signedPp(value) {
    const number = Number(value);
    if (!Number.isFinite(number) || Math.abs(number) < 0.05) return "0.0 pp";
    return `${number > 0 ? "+" : "−"}${Math.abs(number).toFixed(1)} pp`;
  }

  const STATIC_MODE =
    typeof window !== "undefined" &&
    window.CHURNLENS_STATIC === true &&
    Boolean(window.ChurnLensStatic);

  let staticClientPromise = null;

  function getStaticClient() {
    if (!staticClientPromise) {
      staticClientPromise = window.ChurnLensStatic.createClient().catch((error) => {
        staticClientPromise = null;
        throw error;
      });
    }
    return staticClientPromise;
  }

  async function staticApiRequest(url, options = {}) {
    const client = await getStaticClient();

    if (url === "/api/model-info") {
      return client.getModelInfo();
    }
    if (url === "/api/predict") {
      let payload = {};
      try {
        payload = JSON.parse(options.body || "{}");
      } catch (parseError) {
        throw new Error("The customer profile is not valid JSON.");
      }
      return client.predict(payload);
    }
    if (url === "/api/predict/batch") {
      const file = options.body && typeof options.body.get === "function" ? options.body.get("file") : null;
      if (!file) throw new Error("No CSV file was selected.");
      return client.predictBatch(file);
    }
    throw new Error("This endpoint is not available in the static demo.");
  }

  async function apiRequest(url, options = {}) {
    if (STATIC_MODE) return staticApiRequest(url, options);

    let response;
    try {
      response = await fetch(url, options);
    } catch (networkError) {
      throw new Error("The API is unreachable. Is the ChurnLens server running?");
    }

    let body = null;
    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      try {
        body = await response.json();
      } catch (parseError) {
        body = null;
      }
    } else {
      body = await response.text();
    }

    if (!response.ok) {
      let message = `Request failed with status ${response.status}.`;
      if (body && typeof body === "object" && body.detail) {
        if (Array.isArray(body.detail)) {
          message = body.detail
            .map((item) => {
              const location = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "";
              return location ? `${location}: ${item.msg}` : item.msg;
            })
            .join("; ");
        } else {
          message = String(body.detail);
        }
      } else if (typeof body === "string" && body.trim()) {
        message = body.trim();
      }
      throw new Error(message);
    }
    return body;
  }

  function showToast(message) {
    const toast = $("toast");
    if (!toast) return;
    toast.textContent = message;
    toast.hidden = false;
    window.clearTimeout(state.toastTimer);
    state.toastTimer = window.setTimeout(() => {
      toast.hidden = true;
    }, 2800);
  }

  // --------------------------------------------------------------- form helpers
  function getRadioValue(name) {
    const checked = document.querySelector(`input[name="${name}"]:checked`);
    return checked ? checked.value : "";
  }

  function setRadioValue(name, value) {
    document.querySelectorAll(`input[name="${name}"]`).forEach((radio) => {
      radio.checked = radio.value === value;
    });
  }

  function updateRangeFill(range) {
    const minimum = Number(range.min);
    const maximum = Number(range.max);
    const value = Number(range.value);
    const percent = maximum > minimum ? ((value - minimum) / (maximum - minimum)) * 100 : 0;
    range.style.setProperty("--fill", `${clamp(percent, 0, 100)}%`);
  }

  function syncAllRangeFills() {
    RANGE_PAIRS.forEach((pair) => updateRangeFill($(pair.range)));
  }

  function updateDependencies() {
    const internetOff = getRadioValue("internet_service") === "No";
    document.querySelectorAll(".addon-card").forEach((card) => {
      const input = card.querySelector("input");
      if (!input) return;
      input.disabled = internetOff;
      card.classList.toggle("is-disabled", internetOff);
    });
    const hint = $("addons-hint");
    if (hint) {
      hint.textContent = internetOff
        ? "Add-ons are unavailable without internet"
        : "Select everything included in the plan";
    }

    const phoneOff = !$("phone_service").checked;
    const multipleLines = $("multiple_lines");
    if (multipleLines) multipleLines.disabled = phoneOff;
    const multipleCard = $("multiple-lines-card");
    if (multipleCard) multipleCard.classList.toggle("is-disabled", phoneOff);
    const multipleHint = $("multiple-lines-hint");
    if (multipleHint) {
      multipleHint.textContent = phoneOff ? "Needs phone service" : "Two or more phone lines";
    }
  }

  function setActivePreset(name) {
    state.activePreset = name;
    document.querySelectorAll(".preset-chip").forEach((chip) => {
      const active = chip.dataset.preset === name;
      chip.classList.toggle("is-active", active);
      chip.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }

  function clearActivePreset() {
    if (state.activePreset !== null) setActivePreset(null);
  }

  function applyPreset(name) {
    const preset = PRESETS[name];
    if (!preset) return;

    CHECKBOX_FIELDS.forEach((field) => {
      $(field).checked = Boolean(preset[field]);
    });
    setRadioValue("contract", preset.contract);
    setRadioValue("internet_service", preset.internet_service);
    $("payment_method").value = preset.payment_method;

    $("tenure").value = String(preset.tenure);
    $("tenure-number").value = String(preset.tenure);
    $("monthly_charges").value = String(preset.monthly_charges);
    $("monthly-number").value = preset.monthly_charges.toFixed(2);
    $("total_charges").value = Number(preset.total_charges).toFixed(2);

    updateDependencies();
    syncAllRangeFills();
    setActivePreset(name);
    scoreCustomer();
  }

  function readFormPayload() {
    const tenureRaw = $("tenure-number").value.trim();
    const tenure = Number(tenureRaw);
    if (tenureRaw === "" || !Number.isFinite(tenure) || !Number.isInteger(tenure)) {
      throw new Error("Tenure must be a whole number of months.");
    }
    if (tenure < 0 || tenure > 120) {
      throw new Error("Tenure must be between 0 and 120 months.");
    }

    const monthlyRaw = $("monthly-number").value.trim();
    const monthly = Number(monthlyRaw);
    if (monthlyRaw === "" || !Number.isFinite(monthly)) {
      throw new Error("Monthly charges must be a number.");
    }
    if (monthly < 0 || monthly > 1000) {
      throw new Error("Monthly charges must be between $0 and $1,000.");
    }

    const totalRaw = $("total_charges").value.trim();
    const total = Number(totalRaw);
    if (totalRaw === "" || !Number.isFinite(total)) {
      throw new Error("Total charges must be a number.");
    }
    if (total < 0 || total > 200000) {
      throw new Error("Total charges must be between $0 and $200,000.");
    }

    const phoneService = $("phone_service").checked;
    return {
      partner: $("partner").checked,
      dependents: $("dependents").checked,
      tenure,
      phone_service: phoneService,
      multiple_lines: phoneService && $("multiple_lines").checked,
      internet_service: getRadioValue("internet_service"),
      online_security: $("online_security").checked,
      online_backup: $("online_backup").checked,
      device_protection: $("device_protection").checked,
      tech_support: $("tech_support").checked,
      streaming_tv: $("streaming_tv").checked,
      streaming_movies: $("streaming_movies").checked,
      contract: getRadioValue("contract"),
      paperless_billing: $("paperless_billing").checked,
      payment_method: $("payment_method").value,
      monthly_charges: Number(monthly.toFixed(2)),
      total_charges: Number(total.toFixed(2)),
    };
  }

  // ------------------------------------------------------------- single scoring
  function setScoreLoading(loading) {
    state.loading = loading;
    const button = $("score-button");
    const card = $("result-card");
    button.classList.toggle("is-loading", loading);
    button.disabled = loading;
    card.setAttribute("aria-busy", loading ? "true" : "false");
    card.classList.toggle("is-updating", loading && Boolean(state.result));

    if (loading && !state.result) {
      $("result-loading").hidden = false;
      $("result-content").hidden = true;
      $("result-error").hidden = true;
    }
  }

  function showResultError(message) {
    state.result = null;
    $("result-card").removeAttribute("data-tier");
    $("result-card").classList.remove("is-updating");
    $("result-loading").hidden = true;
    $("result-content").hidden = true;
    $("result-error").hidden = false;
    setText(
      "result-error-text",
      message || "Check that the API is running and try again."
    );
  }

  async function scoreCustomer() {
    if (state.loading) return;

    let payload;
    try {
      payload = readFormPayload();
    } catch (validationError) {
      showResultError(validationError.message);
      showToast(validationError.message);
      return;
    }

    const requestId = ++state.requestId;
    setScoreLoading(true);

    try {
      const result = await apiRequest("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (requestId !== state.requestId) return;
      state.result = result;
      state.showAllDrivers = false;
      renderResult(result);
      updateHeroPreview(result);
    } catch (error) {
      if (requestId !== state.requestId) return;
      showResultError(error.message);
    } finally {
      if (requestId === state.requestId) setScoreLoading(false);
    }
  }

  function renderDrivers(drivers) {
    const container = $("driver-list");
    const maximum = Math.max(...drivers.map((driver) => Math.abs(driver.impact_pp)), 0.1);
    const topCount = 7;

    container.innerHTML = drivers
      .map((driver, index) => {
        const impact = Number(driver.impact_pp) || 0;
        const isNeutral = Math.abs(impact) < 0.05;
        const directionClass = isNeutral
          ? "is-neutral"
          : impact > 0
            ? "is-positive"
            : "is-negative";
        const width = isNeutral ? 0 : Math.max(3, (Math.abs(impact) / maximum) * 50);
        const hiddenClass = index >= topCount && !state.showAllDrivers ? " is-hidden" : "";
        const extraClass = index >= topCount ? " is-extra" : "";
        return `
          <div class="driver-row${extraClass}${hiddenClass}" title="${escapeHtml(driver.label)}: ${escapeHtml(driver.value)} (${signedPp(impact)})">
            <div class="driver-meta">
              <span class="driver-label">${escapeHtml(driver.label)}</span>
              <span class="driver-value">${escapeHtml(driver.value)}</span>
            </div>
            <div class="driver-meter" aria-hidden="true">
              <span class="driver-fill ${directionClass}" style="width: ${width.toFixed(2)}%"></span>
            </div>
            <span class="driver-impact ${directionClass}">${signedPp(impact)}</span>
          </div>
        `;
      })
      .join("");

    const toggle = $("toggle-drivers");
    if (drivers.length > topCount) {
      toggle.hidden = false;
      updateDriverToggleLabel();
    } else {
      toggle.hidden = true;
    }
  }

  function updateDriverToggleLabel() {
    const drivers = state.result ? state.result.drivers : [];
    const toggle = $("toggle-drivers");
    toggle.setAttribute("aria-expanded", state.showAllDrivers ? "true" : "false");
    setText(
      "toggle-drivers-label",
      state.showAllDrivers ? "Show top 7 factors" : `Show all ${drivers.length} factors`
    );
  }

  function toggleAllDrivers() {
    if (!state.result) return;
    state.showAllDrivers = !state.showAllDrivers;
    document.querySelectorAll("#driver-list .driver-row.is-extra").forEach((row) => {
      row.classList.toggle("is-hidden", !state.showAllDrivers);
    });
    updateDriverToggleLabel();
  }

  function renderActions(actions) {
    const list = $("action-list");
    list.innerHTML = actions
      .map(
        (action, index) => `
          <li class="action-item">
            <span class="action-number" aria-hidden="true">${String(index + 1).padStart(2, "0")}</span>
            <div>
              <h5 class="action-title">${escapeHtml(action.title)}</h5>
              <p class="action-detail">${escapeHtml(action.detail)}</p>
            </div>
          </li>
        `
      )
      .join("");
  }

  function renderResult(result) {
    const card = $("result-card");
    card.dataset.tier = result.risk_tier;
    card.style.setProperty("--score", String(clamp(result.percent, 0, 100)));
    $("gauge-fill").style.strokeDashoffset = String(100 - clamp(result.percent, 0, 100));

    setText("result-percent", Number(result.percent).toFixed(1));
    const badge = $("result-badge");
    badge.className = `tier-badge ${result.risk_tier}`;
    setText("result-badge-text", result.risk_label);
    setText("result-threshold", `Flag threshold ${Number(result.threshold).toFixed(2)}`);
    setText("result-summary", result.summary);
    setText("model-version-pill", `v${result.model_version}`);

    renderDrivers(result.drivers);
    renderActions(result.actions);

    $("result-error").hidden = true;
    $("result-loading").hidden = true;
    $("result-content").hidden = false;
  }

  function updateHeroPreview(result) {
    const donut = $("hero-donut");
    donut.dataset.tier = result.risk_tier;
    donut.style.setProperty("--value", String(clamp(result.percent, 0, 100)));
    $("hero-score").textContent = `${Number(result.percent).toFixed(1)}%`;

    const badge = $("hero-tier-badge");
    badge.className = `tier-badge ${result.risk_tier}`;
    setText("hero-tier-text", result.risk_label);

    setText("hero-verdict", result.actions[0]?.title || result.risk_label);
    setText("hero-summary", result.summary);

    const top = [...result.drivers]
      .sort((a, b) => Math.abs(b.impact_pp) - Math.abs(a.impact_pp))
      .slice(0, 3);
    const maximum = Math.max(...top.map((driver) => Math.abs(driver.impact_pp)), 0.1);
    $("hero-drivers").innerHTML = top
      .map((driver) => {
        const impact = Number(driver.impact_pp) || 0;
        const protective = impact < 0;
        const label = driver.feature === "tenure" ? `${driver.label} · ${driver.value}` : driver.label;
        const width = Math.max(8, (Math.abs(impact) / maximum) * 100);
        return `
          <div class="preview-driver${protective ? " is-protective" : ""}">
            <span title="${escapeHtml(driver.label)}: ${escapeHtml(driver.value)}">${escapeHtml(label)}</span>
            <div class="preview-track"><span style="width: ${width.toFixed(1)}%"></span></div>
            <strong>${signedPp(impact)}</strong>
          </div>
        `;
      })
      .join("");
  }

  function bindFormEvents() {
    const form = $("score-form");

    form.addEventListener("submit", (event) => {
      event.preventDefault();
      scoreCustomer();
    });

    form.addEventListener("input", (event) => {
      const target = event.target;
      if (target.matches('input[type="range"]')) {
        const pair = RANGE_PAIRS.find((item) => item.range === target.id);
        if (pair) $(pair.number).value = target.value;
        updateRangeFill(target);
      } else if (RANGE_PAIRS.some((item) => item.number === target.id)) {
        const pair = RANGE_PAIRS.find((item) => item.number === target.id);
        const value = Number(target.value);
        const range = $(pair.range);
        if (Number.isFinite(value) && target.value.trim() !== "") {
          range.value = String(clamp(value, Number(range.min), Number(range.max)));
          updateRangeFill(range);
        }
      }
      clearActivePreset();
    });

    form.addEventListener("change", (event) => {
      const target = event.target;
      if (
        target.id === "phone_service" ||
        target.id === "internet_service" ||
        target.name === "internet_service"
      ) {
        updateDependencies();
      }
      clearActivePreset();
    });

    document.querySelectorAll(".preset-chip").forEach((chip) => {
      chip.addEventListener("click", () => applyPreset(chip.dataset.preset));
    });

    $("toggle-drivers").addEventListener("click", toggleAllDrivers);
    $("retry-button").addEventListener("click", scoreCustomer);
  }

  // ----------------------------------------------------------------- model info
  function renderModelInfo(card) {
    const mlp = card.metrics.mlp;
    const baseline = card.metrics.baseline_logistic_regression;
    const matrix = mlp.confusion_matrix || {};
    const architecture = card.architecture;

    setText("model-version-pill", `v${card.version}`);
    setText("stat-auc", formatNumber(mlp.roc_auc));
    setText("hero-auc", formatNumber(mlp.roc_auc));
    setText("stat-pr", formatNumber(mlp.pr_auc));
    setText("stat-recall", formatPercent(mlp.recall));
    setText("stat-rows", formatInteger(card.dataset.rows_used));

    setText("metric-auc", formatNumber(mlp.roc_auc));
    setText("metric-pr", formatNumber(mlp.pr_auc));
    setText("metric-recall", formatPercent(mlp.recall));
    setText("metric-threshold", Number(mlp.threshold).toFixed(2));
    setText("metric-f1", formatNumber(mlp.f1));
    setText("metric-precision", formatPercent(mlp.precision));
    setText("metric-accuracy", formatPercent(mlp.accuracy));

    setText("cmp-mlp-auc", formatNumber(mlp.roc_auc));
    setText("cmp-mlp-pr", formatNumber(mlp.pr_auc));
    setText("cmp-mlp-recall", formatPercent(mlp.recall));
    setText("cmp-mlp-f1", formatNumber(mlp.f1));
    setText("cmp-lr-auc", formatNumber(baseline.roc_auc));
    setText("cmp-lr-pr", formatNumber(baseline.pr_auc));
    setText("cmp-lr-recall", formatPercent(baseline.recall));
    setText("cmp-lr-f1", formatNumber(baseline.f1));

    setText("cm-threshold", Number(mlp.threshold).toFixed(2));
    setText("cm-tn", formatInteger(matrix.true_negative));
    setText("cm-fp", formatInteger(matrix.false_positive));
    setText("cm-fn", formatInteger(matrix.false_negative));
    setText("cm-tp", formatInteger(matrix.true_positive));

    setText(
      "fact-arch",
      `MLP ${architecture.input_dim} → ${architecture.hidden_dims.join(" → ")} → 1`
    );
    setText("fact-params", formatInteger(architecture.parameters));
    setText(
      "fact-epochs",
      `${card.training.epochs_run} epochs · best #${card.training.best_epoch}`
    );
    setText("fact-framework", String(card.framework).split("+")[0]);

    const drivers = [...(card.global_drivers || [])].slice(0, 8);
    const maximumImportance = Math.max(...drivers.map((driver) => Number(driver.importance)), 0.0001);
    $("global-drivers").innerHTML = drivers
      .map((driver) => {
        const importance = Number(driver.importance);
        const width = Math.max(3, (importance / maximumImportance) * 100);
        return `
          <div class="global-driver" title="Mean ROC-AUC drop: ${formatNumber(importance, 4)} ± ${formatNumber(driver.std, 4)}">
            <span>${escapeHtml(driver.label)}</span>
            <div class="global-track" aria-hidden="true"><span style="width: ${width.toFixed(1)}%"></span></div>
            <strong>${formatNumber(importance, 3)}</strong>
          </div>
        `;
      })
      .join("");

    setText("dataset-rows", formatInteger(card.dataset.rows_used));
    setText("dataset-churn", formatPercent(card.dataset.churn_rate));
    setText("dataset-features", formatInteger(card.dataset.features_used));
    setText("dataset-missing", formatInteger(card.dataset.missing_total_charges_imputed_with_zero));
  }

  async function loadModelInfo() {
    try {
      const card = await apiRequest("/api/model-info");
      state.modelInfo = card;
      renderModelInfo(card);
      await scoreCustomer();
    } catch (error) {
      showResultError(error.message);
    }
  }

  // --------------------------------------------------------------- batch scoring
  function setBatchBusy(busy) {
    state.batchBusy = busy;
    const fileInput = $("batch-file");
    fileInput.disabled = busy;
    $("upload-idle").hidden = busy;
    $("upload-progress").hidden = !busy;
  }

  function showBatchError(message) {
    setText("batch-error-text", message || "Please check the file and try again.");
    $("batch-error").hidden = false;
    $("batch-results").hidden = true;
    setBatchBusy(false);
  }

  function resetBatch() {
    state.batchData = null;
    setBatchBusy(false);
    $("batch-file").value = "";
    $("batch-error").hidden = true;
    $("batch-results").hidden = true;
    $("upload-zone").classList.remove("is-dragover");
    $("batch-tbody").innerHTML = "";
    $("batch-summary").innerHTML = "";
  }

  async function uploadBatch(file) {
    if (!file || state.batchBusy) return;

    $("batch-error").hidden = true;
    $("batch-results").hidden = true;
    $("batch-tbody").innerHTML = "";
    $("batch-summary").innerHTML = "";
    $("upload-zone").classList.remove("is-dragover");

    if (!file.name.toLowerCase().endsWith(".csv")) {
      showBatchError("Only .csv files are supported. Download the sample CSV to see the expected columns.");
      return;
    }
    if (file.size > 1000000) {
      showBatchError("That CSV is larger than 1 MB. Upload at most 500 rows per request.");
      return;
    }

    setText("upload-filename", file.name);
    setBatchBusy(true);

    const formData = new FormData();
    formData.append("file", file, file.name);

    try {
      const data = await apiRequest("/api/predict/batch", {
        method: "POST",
        body: formData,
      });
      state.batchData = data;
      renderBatch(data);
      setBatchBusy(false);
      $("batch-results").hidden = false;
    } catch (error) {
      showBatchError(error.message);
    }
  }

  function renderBatch(data) {
    const summary = data.summary;
    const tiles = [
      { label: "Rows", value: formatInteger(summary.total), className: "" },
      { label: "High risk", value: formatInteger(summary.high), className: "is-high" },
      { label: "Watch", value: formatInteger(summary.watch), className: "is-watch" },
      { label: "Low risk", value: formatInteger(summary.low), className: "is-low" },
      { label: "Avg risk", value: `${(Number(summary.average_probability) * 100).toFixed(1)}%`, className: "" },
    ];
    $("batch-summary").innerHTML = tiles
      .map(
        (tile) => `
          <div class="summary-tile ${tile.className}">
            <span>${escapeHtml(tile.label)}</span>
            <strong>${escapeHtml(tile.value)}</strong>
          </div>
        `
      )
      .join("");

    $("batch-tbody").innerHTML = data.rows
      .map((row) => {
        const percent = clamp(Number(row.percent) || 0, 0, 100);
        const driver = row.top_driver
          ? escapeHtml(row.top_driver)
          : '<span style="color: var(--muted); font-weight: 500;">No dominant positive driver</span>';
        return `
          <tr>
            <td>${escapeHtml(row.row)}</td>
            <td>
              <div class="risk-cell">
                <div class="risk-bar" aria-hidden="true"><span class="${escapeHtml(row.risk_tier)}" style="width: ${percent.toFixed(1)}%"></span></div>
                <span class="risk-value">${percent.toFixed(1)}%</span>
              </div>
            </td>
            <td><span class="tier-pill ${escapeHtml(row.risk_tier)}">${escapeHtml(row.risk_label)}</span></td>
            <td class="driver-cell">${driver}</td>
          </tr>
        `;
      })
      .join("");

    setText(
      "batch-note",
      `Showing all ${data.rows.length} scored row${data.rows.length === 1 ? "" : "s"} from ${data.filename}. Row numbers match the CSV, so the first data row is row 2.`
    );
  }

  function csvCell(value) {
    const text = value === null || value === undefined ? "" : String(value);
    return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  }

  function downloadBatchResults() {
    const data = state.batchData;
    if (!data) return;
    const header = ["row", "churn_probability", "churn_percent", "risk_tier", "risk_label", "top_risk_driver"];
    const lines = [header.join(",")];
    data.rows.forEach((row) => {
      lines.push(
        [
          row.row,
          Number(row.probability).toFixed(4),
          Number(row.percent).toFixed(1),
          row.risk_tier,
          row.risk_label,
          row.top_driver || "",
        ]
          .map(csvCell)
          .join(",")
      );
    });

    const blob = new Blob(["\uFEFF" + lines.join("\r\n") + "\r\n"], {
      type: "text/csv;charset=utf-8;",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    const baseName = String(data.filename || "churnlens").replace(/\.csv$/i, "");
    link.href = url;
    link.download = `${baseName}-scored.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1500);
    showToast("Scored CSV downloaded");
  }

  function bindBatchEvents() {
    const fileInput = $("batch-file");
    const uploadZone = $("upload-zone");
    const idle = $("upload-idle");

    idle.addEventListener("click", () => {
      if (!state.batchBusy) fileInput.click();
    });

    fileInput.addEventListener("change", () => {
      const file = fileInput.files && fileInput.files[0];
      if (file) uploadBatch(file);
    });

    ["dragenter", "dragover"].forEach((eventName) => {
      uploadZone.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (!state.batchBusy) uploadZone.classList.add("is-dragover");
      });
    });

    ["dragleave", "dragend"].forEach((eventName) => {
      uploadZone.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
        uploadZone.classList.remove("is-dragover");
      });
    });

    uploadZone.addEventListener("drop", (event) => {
      event.preventDefault();
      event.stopPropagation();
      uploadZone.classList.remove("is-dragover");
      if (state.batchBusy) return;
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) uploadBatch(file);
    });

    $("download-batch").addEventListener("click", downloadBatchResults);
    $("reset-batch").addEventListener("click", resetBatch);
  }

  // ------------------------------------------------------------------ navigation
  function bindScrollEffects() {
    const header = $("site-header");
    const navLinks = Array.from(document.querySelectorAll(".main-nav a"));
    const sections = ["scorer", "batch", "model", "how"]
      .map((id) => document.getElementById(id))
      .filter(Boolean);

    const onScroll = () => {
      header.classList.toggle("is-scrolled", window.scrollY > 8);
      let currentId = "";
      const marker = window.scrollY + 150;
      sections.forEach((section) => {
        const sectionTop = section.getBoundingClientRect().top + window.scrollY;
        if (sectionTop <= marker) currentId = section.id;
      });
      navLinks.forEach((link) => {
        const targetId = (link.getAttribute("href") || "").replace("#", "");
        link.classList.toggle("is-active", targetId === currentId);
      });
    };

    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  function init() {
    setText("footer-year", String(new Date().getFullYear()));
    bindFormEvents();
    bindBatchEvents();
    bindScrollEffects();
    updateDependencies();
    syncAllRangeFills();
    setActivePreset("new");
    loadModelInfo();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
