/* ChurnLens static browser runtime.
 *
 * Reimplements the trained PyTorch MLP, preprocessing, Integrated Gradients,
 * retention playbook and batch CSV validation in plain JavaScript so the live
 * demo can run on GitHub Pages without a backend. The FastAPI service remains
 * the reference implementation; tests compare both outputs for parity.
 */
(function () {
  "use strict";

  const BUNDLE_URL = "assets/model_bundle.json";
  const EXPLANATION_STEPS = 64;
  const BATCH_EXPLANATION_STEPS = 24;
  const NEUTRAL_IMPACT_PP = 0.05;
  const MAX_BATCH_ROWS = 500;
  const MAX_UPLOAD_BYTES = 1000000;
  const BN_EPS = 1e-5;

  const BOOL_FIELDS = [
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
  const FLOAT_FIELDS = ["monthly_charges", "total_charges"];
  const ADDON_FIELDS = [
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
  ];
  const FEATURE_TO_RAW_COLUMN = {
    partner: "Partner",
    dependents: "Dependents",
    tenure: "tenure",
    phone_service: "PhoneService",
    multiple_lines: "MultipleLines",
    internet_service: "InternetService",
    online_security: "OnlineSecurity",
    online_backup: "OnlineBackup",
    device_protection: "DeviceProtection",
    tech_support: "TechSupport",
    streaming_tv: "StreamingTV",
    streaming_movies: "StreamingMovies",
    contract: "Contract",
    paperless_billing: "PaperlessBilling",
    payment_method: "PaymentMethod",
    monthly_charges: "MonthlyCharges",
    total_charges: "TotalCharges",
  };
  const FEATURE_FOR_RAW_COLUMN = Object.fromEntries(
    Object.entries(FEATURE_TO_RAW_COLUMN).map(([feature, column]) => [column, feature])
  );

  const INTERNET_MAP = {
    dsl: "DSL",
    "fiber optic": "Fiber optic",
    fiber: "Fiber optic",
    "fibre optic": "Fiber optic",
    no: "No",
    none: "No",
    "no internet": "No",
    "no internet service": "No",
  };
  const CONTRACT_MAP = {
    "month-to-month": "Month-to-month",
    "month to month": "Month-to-month",
    monthly: "Month-to-month",
    "one year": "One year",
    "1 year": "One year",
    annual: "One year",
    "two year": "Two year",
    "2 year": "Two year",
    biennial: "Two year",
  };
  const PAYMENT_MAP = {
    "electronic check": "Electronic check",
    "mailed check": "Mailed check",
    "bank transfer (automatic)": "Bank transfer (automatic)",
    "bank transfer": "Bank transfer (automatic)",
    "credit card (automatic)": "Credit card (automatic)",
    "credit card": "Credit card (automatic)",
  };

  let bundlePromise = null;

  function loadBundle() {
    if (!bundlePromise) {
      bundlePromise = fetch(new URL(BUNDLE_URL, document.baseURI), { cache: "force-cache" })
        .then((response) => {
          if (!response.ok) throw new Error(`Could not load the browser model bundle (${response.status}).`);
          return response.json();
        })
        .catch((error) => {
          bundlePromise = null;
          throw error;
        });
    }
    return bundlePromise;
  }

  // ------------------------------------------------------------------ formatting
  function roundTo(value, digits) {
    const factor = 10 ** digits;
    return Math.round(value * factor) / factor;
  }

  function pythonRound0(value) {
    const floor = Math.floor(value);
    const fraction = value - floor;
    if (Math.abs(fraction - 0.5) < 1e-9) return floor % 2 === 0 ? floor : floor + 1;
    return Math.round(value);
  }

  function formatCommas(value, digits) {
    return Number(value).toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function formatMoney(value) {
    return `$${formatCommas(value, 2)}`;
  }

  function formatFeatureValue(feature, value) {
    if (feature === "tenure") {
      const months = Math.trunc(Number(value));
      return `${months} month${months === 1 ? "" : "s"}`;
    }
    if (feature === "monthly_charges" || feature === "total_charges") return formatMoney(value);
    if (feature === "internet_service") return value === "No" ? "No internet" : String(value);
    if (feature === "multiple_lines" && value === "No phone service") return "No phone service";
    if (value === "No internet service") return "Not included";
    return String(value);
  }

  function signedPp(value) {
    const number = Number(value);
    if (!Number.isFinite(number) || Math.abs(number) < 0.05) return "0.0 pp";
    return `${number > 0 ? "+" : "−"}${Math.abs(number).toFixed(1)} pp`;
  }

  // ------------------------------------------------------------------ preprocessing
  function buildCustomerState(customer, bundle) {
    const tenure = Math.trunc(Number(customer.tenure));
    const monthly = Number(customer.monthly_charges);
    const total = Number(customer.total_charges);
    const hasInternet = customer.internet_service !== "No";
    const avgPaid = tenure > 0 ? total / tenure : monthly;
    const gap = monthly - avgPaid;
    const yesNo = (value) => (value ? "Yes" : "No");
    const addon = (value) => {
      if (!hasInternet) return "No internet service";
      return yesNo(value);
    };

    const rawByFeature = {
      partner: yesNo(customer.partner),
      dependents: yesNo(customer.dependents),
      tenure,
      phone_service: yesNo(customer.phone_service),
      multiple_lines: customer.phone_service ? yesNo(customer.multiple_lines) : "No phone service",
      internet_service: customer.internet_service,
      online_security: addon(customer.online_security),
      online_backup: addon(customer.online_backup),
      device_protection: addon(customer.device_protection),
      tech_support: addon(customer.tech_support),
      streaming_tv: addon(customer.streaming_tv),
      streaming_movies: addon(customer.streaming_movies),
      contract: customer.contract,
      paperless_billing: yesNo(customer.paperless_billing),
      payment_method: customer.payment_method,
      monthly_charges: monthly,
      total_charges: total,
    };

    const display = {};
    for (const feature of Object.keys(FEATURE_TO_RAW_COLUMN)) {
      display[feature] = formatFeatureValue(feature, rawByFeature[feature]);
    }
    const activeAddons = ADDON_FIELDS.reduce((sum, feature) => sum + (customer[feature] ? 1 : 0), 0);
    display.billing_history = `Avg ${formatMoney(avgPaid)}/mo paid`;
    display.price_vs_history =
      gap >= 0
        ? `+${formatMoney(gap)}/mo vs. avg paid`
        : `-${formatMoney(Math.abs(gap))}/mo vs. avg paid`;
    display.addon_bundle = `${activeAddons} of 6 add-ons active`;

    // Engineered numeric features. Raw add-ons become "No internet service" when
    // internet_service is "No", so their model-side count is zero in that case.
    const engineeredAddonCount = hasInternet ? activeAddons : 0;
    const engineeredSupportCount = hasInternet
      ? (customer.online_security ? 1 : 0) + (customer.tech_support ? 1 : 0)
      : 0;
    const isAutopay =
      customer.payment_method === "Bank transfer (automatic)" ||
      customer.payment_method === "Credit card (automatic)";
    const numeric = [
      tenure,
      monthly,
      total,
      avgPaid,
      gap,
      tenure <= 6 ? 1 : 0,
      customer.contract === "Month-to-month" ? 1 : 0,
      customer.internet_service === "Fiber optic" ? 1 : 0,
      customer.payment_method === "Electronic check" ? 1 : 0,
      isAutopay ? 1 : 0,
      engineeredAddonCount,
      engineeredSupportCount,
    ];

    const pre = bundle.preprocessor;
    const vector = new Float64Array(bundle.architecture.input_dim);
    const numericCount = pre.numericCount;
    for (let index = 0; index < numericCount; index += 1) {
      vector[index] = (numeric[index] - pre.centers[index]) / pre.scales[index];
    }

    let offset = numericCount;
    for (const categorical of pre.categorical) {
      const feature = FEATURE_FOR_RAW_COLUMN[categorical.rawColumn];
      const rawValue = rawByFeature[feature];
      for (let index = 0; index < categorical.categories.length; index += 1) {
        vector[offset + index] = rawValue === categorical.categories[index] ? 1 : 0;
      }
      offset += categorical.categories.length;
    }

    return { vector, rawByFeature, display };
  }

  // ------------------------------------------------------------------ neural network
  function createNetwork(bundle) {
    const inputDim = bundle.architecture.input_dim;
    const weights = bundle.weights;
    const W1 = Float64Array.from(weights.w1);
    const b1 = Float64Array.from(weights.b1);
    const W2 = Float64Array.from(weights.w2);
    const b2 = Float64Array.from(weights.b2);
    const W3 = Float64Array.from(weights.w3);
    const b3 = Float64Array.from(weights.b3);
    const hidden1 = b1.length;
    const hidden2 = b2.length;

    function batchNormScale(gamma, variance) {
      const scale = new Float64Array(gamma.length);
      for (let index = 0; index < gamma.length; index += 1) {
        scale[index] = gamma[index] / Math.sqrt(variance[index] + BN_EPS);
      }
      return scale;
    }

    const bn1Scale = batchNormScale(Float64Array.from(weights.bn1Gamma), Float64Array.from(weights.bn1Var));
    const bn1Beta = Float64Array.from(weights.bn1Beta);
    const bn1Mean = Float64Array.from(weights.bn1Mean);
    const bn2Scale = batchNormScale(Float64Array.from(weights.bn2Gamma), Float64Array.from(weights.bn2Var));
    const bn2Beta = Float64Array.from(weights.bn2Beta);
    const bn2Mean = Float64Array.from(weights.bn2Mean);

    function forward(input) {
      const a1 = new Float64Array(hidden1);
      for (let row = 0; row < hidden1; row += 1) {
        const base = row * inputDim;
        let sum = b1[row];
        for (let column = 0; column < inputDim; column += 1) {
          sum += W1[base + column] * input[column];
        }
        const normalized = (sum - bn1Mean[row]) * bn1Scale[row] + bn1Beta[row];
        a1[row] = normalized > 0 ? normalized : 0;
      }

      const a2 = new Float64Array(hidden2);
      for (let row = 0; row < hidden2; row += 1) {
        const base = row * hidden1;
        let sum = b2[row];
        for (let column = 0; column < hidden1; column += 1) {
          sum += W2[base + column] * a1[column];
        }
        const normalized = (sum - bn2Mean[row]) * bn2Scale[row] + bn2Beta[row];
        a2[row] = normalized > 0 ? normalized : 0;
      }

      let logit = b3[0];
      for (let column = 0; column < hidden2; column += 1) {
        logit += W3[column] * a2[column];
      }
      const probability = logit >= 0 ? 1 / (1 + Math.exp(-logit)) : Math.exp(logit) / (1 + Math.exp(logit));
      return { probability, logit, a1, a2 };
    }

    function probabilityGradient(input) {
      const cache = forward(input);
      const upstream = cache.probability * (1 - cache.probability);

      const gradA2 = new Float64Array(hidden2);
      for (let row = 0; row < hidden2; row += 1) {
        gradA2[row] = cache.a2[row] > 0 ? upstream * W3[row] : 0;
      }
      const gradZ2 = new Float64Array(hidden2);
      for (let row = 0; row < hidden2; row += 1) {
        gradZ2[row] = gradA2[row] * bn2Scale[row];
      }

      const gradA1 = new Float64Array(hidden1);
      for (let row = 0; row < hidden2; row += 1) {
        const gradient = gradZ2[row];
        if (gradient === 0) continue;
        const base = row * hidden1;
        for (let column = 0; column < hidden1; column += 1) {
          gradA1[column] += gradient * W2[base + column];
        }
      }
      const gradZ1 = new Float64Array(hidden1);
      for (let row = 0; row < hidden1; row += 1) {
        gradZ1[row] = cache.a1[row] > 0 ? gradA1[row] * bn1Scale[row] : 0;
      }

      const gradInput = new Float64Array(inputDim);
      for (let row = 0; row < hidden1; row += 1) {
        const gradient = gradZ1[row];
        if (gradient === 0) continue;
        const base = row * inputDim;
        for (let column = 0; column < inputDim; column += 1) {
          gradInput[column] += gradient * W1[base + column];
        }
      }
      return gradInput;
    }

    return { inputDim, forward, probabilityGradient };
  }

  function integratedGradients(network, input, baseline, steps) {
    const difference = new Float64Array(network.inputDim);
    for (let index = 0; index < network.inputDim; index += 1) {
      difference[index] = input[index] - baseline[index];
    }
    const gradientSum = new Float64Array(network.inputDim);
    const interpolated = new Float64Array(network.inputDim);

    for (let step = 0; step < steps; step += 1) {
      const alpha = (step + 0.5) / steps;
      for (let index = 0; index < network.inputDim; index += 1) {
        interpolated[index] = baseline[index] + alpha * difference[index];
      }
      const gradient = network.probabilityGradient(interpolated);
      for (let index = 0; index < network.inputDim; index += 1) {
        gradientSum[index] += gradient[index];
      }
    }

    const attributions = new Float64Array(network.inputDim);
    for (let index = 0; index < network.inputDim; index += 1) {
      attributions[index] = difference[index] * (gradientSum[index] / steps);
    }
    return attributions;
  }

  // ------------------------------------------------------------------ explanations
  function buildDrivers(state, attributions, bundle) {
    const order = bundle.featureOrderIndex;
    const drivers = bundle.groups.map((group) => {
      let total = 0;
      for (const index of group.indices) total += attributions[index];
      const rawImpact = total * 100;
      let impact = Math.round(rawImpact * 10) / 10;
      if (Object.is(impact, -0)) impact = 0;

      let direction;
      if (Math.abs(rawImpact) < NEUTRAL_IMPACT_PP) {
        direction = "neutral";
        impact = 0;
      } else {
        direction = rawImpact > 0 ? "increases" : "reduces";
      }
      return {
        feature: group.name,
        label: bundle.featureLabels[group.name] || group.name,
        value: state.display[group.name] || "",
        impact_pp: impact,
        direction,
      };
    });

    drivers.sort((left, right) => {
      const difference = Math.abs(right.impact_pp) - Math.abs(left.impact_pp);
      if (Math.abs(difference) > 1e-12) return difference;
      return order[left.feature] - order[right.feature];
    });
    return drivers;
  }

  function summaryText(probability, tier, drivers) {
    const percent = pythonRound0(probability * 100);
    const positive = drivers.filter((driver) => driver.impact_pp > 0.2);
    const protective = drivers.filter((driver) => driver.impact_pp < -0.2);

    if (tier === "high") {
      const labels = positive.slice(0, 2).map((driver) => driver.label);
      let driversText;
      if (labels.length === 2) {
        driversText = `The largest risk drivers are ${labels[0]} and ${labels[1]}.`;
      } else if (labels.length === 1) {
        driversText = `The largest risk driver is ${labels[0]}.`;
      } else {
        driversText = "No single factor dominates, so review the full profile.";
      }
      return `High churn risk: ${percent}% probability. ${driversText}`;
    }
    if (tier === "watch") {
      if (positive.length) {
        return `Elevated churn risk: ${percent}% probability. The strongest signal to address is ${positive[0].label}.`;
      }
      return `Elevated churn risk: ${percent}% probability. No single driver stands out, so review the full profile.`;
    }
    if (protective.length) {
      return `Low churn risk: ${percent}% probability. The strongest protective factor is ${protective[0].label}.`;
    }
    return `Low churn risk: ${percent}% probability. No single factor dominates the score.`;
  }

  // ------------------------------------------------------------------ playbook
  function fixed1(value) {
    return Number(value).toFixed(1);
  }

  function ruleContract(driver, customer) {
    if (customer.contract !== "Month-to-month") return null;
    return {
      title: "Offer a term-plan incentive",
      detail: `A month-to-month contract adds ${fixed1(driver.impact_pp)} pp of risk versus the reference profile. Test a discounted 12-month plan or a loyalty rate before the next renewal window.`,
      based_on: "contract",
    };
  }

  function ruleTenure(driver, customer) {
    if (customer.tenure > 12) return null;
    return {
      title: "Strengthen early onboarding",
      detail: `With ${customer.tenure} month${customer.tenure === 1 ? "" : "s"} of tenure, habits are still forming. Schedule a 30-day setup review and confirm the customer is already getting value from the service.`,
      based_on: "tenure",
    };
  }

  function ruleInternet(driver, customer) {
    if (customer.internet_service !== "Fiber optic") return null;
    return {
      title: "Run a proactive service review",
      detail: `Fiber optic is contributing ${fixed1(driver.impact_pp)} pp of risk. Check speed, reliability and bill clarity before the customer starts comparing providers.`,
      based_on: "internet_service",
    };
  }

  function ruleMonthly(driver, customer) {
    if (customer.monthly_charges < 65) return null;
    return {
      title: "Revisit price-to-value",
      detail: `The current bill is pushing risk up by ${fixed1(driver.impact_pp)} pp. Review the plan and right-size the bundle instead of waiting for a cancellation call.`,
      based_on: "monthly_charges",
    };
  }

  function rulePayment(driver, customer) {
    if (customer.payment_method !== "Electronic check") return null;
    return {
      title: "Make autopay the easy choice",
      detail: `Electronic check adds ${fixed1(driver.impact_pp)} pp of risk. Offer a one-step switch to automatic payments, with a small incentive if needed.`,
      based_on: "payment_method",
    };
  }

  function ruleTechSupport(driver, customer) {
    if (customer.tech_support || customer.internet_service === "No") return null;
    return {
      title: "Bundle proactive support",
      detail: `Missing tech support is adding ${fixed1(driver.impact_pp)} pp of risk. Offer a free support trial and close any open service issues during the same call.`,
      based_on: "tech_support",
    };
  }

  function ruleSecurity(driver, customer) {
    if (customer.online_security || customer.internet_service === "No") return null;
    return {
      title: "Add a security bundle",
      detail: `Online security is absent and adds ${fixed1(driver.impact_pp)} pp of risk. Bundle security with the current plan so the customer sees more value per dollar.`,
      based_on: "online_security",
    };
  }

  function ruleBackup(driver, customer) {
    if (customer.online_backup || customer.internet_service === "No") return null;
    return {
      title: "Offer backup coverage",
      detail: `Missing online backup adds ${fixed1(driver.impact_pp)} pp of risk. A low-cost backup add-on can increase stickiness and protect the customer's data.`,
      based_on: "online_backup",
    };
  }

  function ruleDevice(driver, customer) {
    if (customer.device_protection || customer.internet_service === "No") return null;
    return {
      title: "Bundle device protection",
      detail: `Device protection is missing and adds ${fixed1(driver.impact_pp)} pp of risk. Offer a trial bundle that covers the devices already connected to the plan.`,
      based_on: "device_protection",
    };
  }

  function rulePaperless(driver, customer) {
    if (!customer.paperless_billing) return null;
    return {
      title: "Audit the digital billing experience",
      detail: `Paperless billing adds ${fixed1(driver.impact_pp)} pp of risk. Paperless customers see every charge, so make the next bill easy to understand or offer a paper-statement option.`,
      based_on: "paperless_billing",
    };
  }

  const RULES = {
    contract: ruleContract,
    tenure: ruleTenure,
    internet_service: ruleInternet,
    monthly_charges: ruleMonthly,
    payment_method: rulePayment,
    tech_support: ruleTechSupport,
    online_security: ruleSecurity,
    online_backup: ruleBackup,
    device_protection: ruleDevice,
    paperless_billing: rulePaperless,
  };

  function buildActions(customer, tier, drivers) {
    if (tier === "low") {
      const actions = [];
      const protective = drivers.filter((driver) => driver.impact_pp <= -0.5);
      if (protective.length) {
        const driver = protective[0];
        actions.push({
          title: "Reinforce what is working",
          detail: `${driver.label} is currently a protective factor, sitting ${Math.abs(driver.impact_pp).toFixed(1)} pp below the reference profile. Keep the experience consistent and acknowledge the customer's loyalty.`,
          based_on: driver.feature,
        });
      }
      actions.push({
        title: "Check in before renewal",
        detail:
          "Low risk does not mean no risk. Hold a short value review at least 30 days before the contract ends to protect the renewal.",
        based_on: null,
      });
      actions.push({
        title: "Watch for bill shocks",
        detail:
          "Re-run the score after a price change, plan downgrade or service issue. Those shifts can move a low-risk account quickly.",
        based_on: null,
      });
      return actions.slice(0, 3);
    }

    const actions = [];
    const used = new Set();
    const positiveDrivers = drivers
      .filter((driver) => driver.impact_pp > 0.2)
      .slice()
      .sort((left, right) => right.impact_pp - left.impact_pp);
    for (const driver of positiveDrivers) {
      const rule = RULES[driver.feature];
      if (!rule || used.has(driver.feature)) continue;
      const action = rule(driver, customer);
      if (action) {
        actions.push(action);
        used.add(driver.feature);
      }
      if (actions.length === 3) return actions;
    }

    const fallbacks = [
      {
        title: "Reach out before the renewal window",
        detail:
          "Open a conversation before the next billing or contract decision. Ask what would make the service a clear keep, then route the answer to retention.",
        based_on: null,
      },
      {
        title: "Assign a retention owner",
        detail:
          "Give the account a single owner for the next 30 days and re-score after the first follow-up so the intervention can be measured.",
        based_on: null,
      },
      {
        title: "Lead with value, not discount",
        detail:
          "Summarize the features the customer actually uses and pair any offer with a clear reason to stay.",
        based_on: null,
      },
    ];
    for (const fallback of fallbacks) {
      if (actions.length === 3) break;
      actions.push(fallback);
    }
    return actions.slice(0, 3);
  }

  // ------------------------------------------------------------------ CSV parsing and validation
  function parseCsv(text) {
    const rows = [];
    let row = [];
    let field = "";
    let inQuotes = false;
    let index = 0;

    while (index < text.length) {
      const character = text[index];
      if (inQuotes) {
        if (character === '"') {
          if (text[index + 1] === '"') {
            field += '"';
            index += 2;
            continue;
          }
          inQuotes = false;
          index += 1;
          continue;
        }
        field += character;
        index += 1;
        continue;
      }
      if (character === '"' && field === "") {
        inQuotes = true;
        index += 1;
        continue;
      }
      if (character === ",") {
        row.push(field);
        field = "";
        index += 1;
        continue;
      }
      if (character === "\r" || character === "\n") {
        if (character === "\r" && text[index + 1] === "\n") index += 1;
        row.push(field);
        field = "";
        rows.push(row);
        row = [];
        index += 1;
        continue;
      }
      field += character;
      index += 1;
    }
    if (field !== "" || row.length > 0) {
      row.push(field);
      rows.push(row);
    }
    return rows;
  }

  function parseBoolean(value) {
    if (typeof value === "boolean") return value;
    if (typeof value === "number" && (value === 0 || value === 1)) return Boolean(value);
    const text = String(value).trim().toLowerCase();
    if (["true", "1", "yes", "y", "on"].includes(text)) return true;
    if (["false", "0", "no", "n", "off", ""].includes(text)) return false;
    throw new Error(`expected a boolean, got '${String(value)}'`);
  }

  function normalizeBatchRow(rawRow) {
    const row = {};
    for (const [key, value] of Object.entries(rawRow)) {
      const normalizedKey = String(key).trim().toLowerCase().replace(/ /g, "_");
      if (normalizedKey) row[normalizedKey] = value;
    }

    const normalized = {};
    for (const field of BOOL_FIELDS) {
      if (!(field in row)) throw new Error(`missing column '${field}'`);
      normalized[field] = parseBoolean(row[field]);
    }

    if (!("tenure" in row)) throw new Error("missing column 'tenure'");
    const tenureText = String(row.tenure).trim();
    const tenureNumber = Number(tenureText);
    if (tenureText === "" || !Number.isFinite(tenureNumber)) {
      throw new Error("column 'tenure' must be an integer");
    }
    normalized.tenure = Math.trunc(tenureNumber);

    for (const field of FLOAT_FIELDS) {
      if (!(field in row)) throw new Error(`missing column '${field}'`);
      const text = String(row[field]).trim();
      const number = Number(text);
      if (text === "" || !Number.isFinite(number)) {
        throw new Error(`column '${field}' must be a number`);
      }
      normalized[field] = number;
    }

    const internet = String(row.internet_service ?? "").trim().toLowerCase();
    if (!(internet in INTERNET_MAP)) {
      throw new Error("column 'internet_service' must be DSL, Fiber optic or No");
    }
    normalized.internet_service = INTERNET_MAP[internet];

    const contract = String(row.contract ?? "").trim().toLowerCase();
    if (!(contract in CONTRACT_MAP)) {
      throw new Error("column 'contract' must be Month-to-month, One year or Two year");
    }
    normalized.contract = CONTRACT_MAP[contract];

    const payment = String(row.payment_method ?? "").trim().toLowerCase().split(/\s+/).join(" ");
    if (!(payment in PAYMENT_MAP)) {
      throw new Error(
        "column 'payment_method' must be Electronic check, Mailed check, Bank transfer (automatic) or Credit card (automatic)"
      );
    }
    normalized.payment_method = PAYMENT_MAP[payment];

    if (normalized.tenure < 0) throw new Error("tenure: Input should be greater than or equal to 0");
    if (normalized.tenure > 120) throw new Error("tenure: Input should be less than or equal to 120");
    if (normalized.monthly_charges < 0) {
      throw new Error("monthly_charges: Input should be greater than or equal to 0");
    }
    if (normalized.monthly_charges > 1000) {
      throw new Error("monthly_charges: Input should be less than or equal to 1000");
    }
    if (normalized.total_charges < 0) {
      throw new Error("total_charges: Input should be greater than or equal to 0");
    }
    if (normalized.total_charges > 200000) {
      throw new Error("total_charges: Input should be less than or equal to 200000");
    }
    return normalized;
  }

  function parseBatchRows(rawRows) {
    const customers = [];
    const errors = [];
    for (let index = 0; index < rawRows.length; index += 1) {
      try {
        customers.push(normalizeBatchRow(rawRows[index]));
      } catch (error) {
        errors.push(`Row ${index + 2}: ${error.message}`);
        if (errors.length >= 8) break;
      }
    }
    if (errors.length) throw new Error(errors.join("; "));
    return customers;
  }

  // ------------------------------------------------------------------ client
  class StaticChurnClient {
    constructor(bundle) {
      this.bundle = bundle;
      this.network = createNetwork(bundle);
      this.baseline = Float64Array.from(bundle.referenceVector);
      this.featureOrderIndex = {};
      bundle.featureOrder.forEach((feature, index) => {
        this.featureOrderIndex[feature] = index;
      });
      bundle.featureOrderIndex = this.featureOrderIndex;
      this.groupByName = {};
      bundle.groups.forEach((group) => {
        this.groupByName[group.name] = group;
      });
    }

    getModelInfo() {
      return this.bundle.modelCard;
    }

    tierFor(probability) {
      const tiers = this.bundle.riskTiers;
      if (probability < tiers.low.max) return "low";
      if (probability < tiers.watch.max) return "watch";
      return "high";
    }

    predict(customer) {
      const state = buildCustomerState(customer, this.bundle);
      const probability = this.network.forward(state.vector).probability;
      const tier = this.tierFor(probability);
      const attributions = integratedGradients(this.network, state.vector, this.baseline, EXPLANATION_STEPS);
      const drivers = buildDrivers(state, attributions, this.bundle);
      const actions = buildActions(customer, tier, drivers);
      return {
        probability: roundTo(probability, 4),
        percent: roundTo(probability * 100, 1),
        risk_tier: tier,
        risk_label: this.bundle.riskTiers[tier].label,
        threshold: this.bundle.threshold,
        predicted_churn: probability >= this.bundle.threshold,
        summary: summaryText(probability, tier, drivers),
        drivers,
        actions,
        model_version: this.bundle.version,
      };
    }

    async predictBatch(file) {
      const filename = (file && file.name) || "upload.csv";
      if (!filename.toLowerCase().endsWith(".csv")) {
        throw new Error("Only .csv files are supported.");
      }
      if (file.size > MAX_UPLOAD_BYTES) {
        throw new Error("CSV is larger than the 1 MB upload limit.");
      }

      let text;
      try {
        const buffer = await file.arrayBuffer();
        text = new TextDecoder("utf-8", { fatal: true }).decode(buffer);
      } catch (error) {
        throw new Error("The CSV must be UTF-8 encoded.");
      }
      text = text.replace(/^\uFEFF/, "");
      if (!text.trim()) throw new Error("The uploaded CSV is empty.");

      const parsedRows = parseCsv(text);
      if (!parsedRows.length || parsedRows[0].every((value) => String(value).trim() === "")) {
        throw new Error("The CSV needs a header row.");
      }
      const headers = parsedRows[0];
      const rawRows = [];
      for (let index = 1; index < parsedRows.length; index += 1) {
        const cells = parsedRows[index];
        if (!cells.some((value) => String(value).trim() !== "")) continue;
        const row = {};
        headers.forEach((header, columnIndex) => {
          row[header] = columnIndex < cells.length ? cells[columnIndex] : "";
        });
        rawRows.push(row);
      }

      if (!rawRows.length) throw new Error("The CSV contains no data rows.");
      if (rawRows.length > MAX_BATCH_ROWS) {
        throw new Error(`The CSV has ${rawRows.length} rows; the limit is ${MAX_BATCH_ROWS} per upload.`);
      }

      const customers = parseBatchRows(rawRows);
      const scores = [];
      const states = [];
      for (const customer of customers) {
        const state = buildCustomerState(customer, this.bundle);
        const probability = this.network.forward(state.vector).probability;
        states.push(state);
        scores.push(probability);
      }

      const counts = { low: 0, watch: 0, high: 0 };
      const rows = [];
      for (let index = 0; index < customers.length; index += 1) {
        const probability = scores[index];
        const tier = this.tierFor(probability);
        counts[tier] += 1;

        const attributions = integratedGradients(
          this.network,
          states[index].vector,
          this.baseline,
          BATCH_EXPLANATION_STEPS
        );
        let topDriver = null;
        let bestImpact = -Infinity;
        // Batch top drivers mirror the API: all 20 groups in preprocessor group order,
        // with np.argmax-style first-wins behavior on ties.
        for (const group of this.bundle.groups) {
          let total = 0;
          for (const column of group.indices) total += attributions[column];
          const impact = total * 100;
          if (impact > bestImpact) {
            bestImpact = impact;
            topDriver = `${this.bundle.featureLabels[group.name] || group.name} (+${fixed1(impact)} pp)`;
          }
        }
        if (bestImpact <= 0.2) topDriver = null;

        rows.push({
          row: index + 2,
          probability: roundTo(probability, 4),
          percent: roundTo(probability * 100, 1),
          risk_tier: tier,
          risk_label: this.bundle.riskTiers[tier].label,
          top_driver: topDriver,
        });
      }

      const total = customers.length;
      const average = scores.reduce((sum, value) => sum + value, 0) / total;
      return {
        filename,
        summary: {
          total,
          low: counts.low,
          watch: counts.watch,
          high: counts.high,
          average_probability: roundTo(average, 4),
          high_risk_share: roundTo(counts.high / total, 4),
        },
        rows,
        model_version: this.bundle.version,
      };
    }
  }

  window.ChurnLensStatic = {
    createClient: async function createClient() {
      const bundle = await loadBundle();
      return new StaticChurnClient(bundle);
    },
  };

  // Exposed for the static-parity test harness only; harmless in production.
  window.ChurnLensStaticInternals = {
    parseCsv,
    parseBatchRows,
    buildCustomerState,
    createNetwork,
    integratedGradients,
    buildDrivers,
    buildActions,
    summaryText,
    roundTo,
  };
})();
