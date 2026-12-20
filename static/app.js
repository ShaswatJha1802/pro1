const SLIDER_FORMATTERS = {
  spend_to_income_pct: (v) => `${v}%`,
  loss_chasing_score: (v) => Number(v).toFixed(1),
  late_night_sessions: (v) => `${v}`,
  session_hours_per_day: (v) => `${Number(v).toFixed(1)} hrs`,
  sleep_deprivation_score: (v) => Number(v).toFixed(1),
  emotional_distress_score: (v) => Number(v).toFixed(1),
  impulsivity_spike: (v) => Number(v).toFixed(1),
  consecutive_loss_days: (v) => `${v} d`,
};

const HEALTHY_BASELINE = {
  spend_to_income_pct: 4.0,
  loss_chasing_score: 1.0,
  late_night_sessions: 0.0,
  session_hours_per_day: 0.5,
  borrowed_money_flag: 0.0,
  sleep_deprivation_score: 1.5,
  emotional_distress_score: 1.0,
  impulsivity_spike: 1.0,
  self_harm_ideation_flag: 0.0,
  consecutive_loss_days: 0.0,
};

const FEATURE_LABELS = {
  spend_to_income_pct: "Monthly Income Spent (%)",
  loss_chasing_score: "Loss-Chasing Urge",
  late_night_sessions: "Late-Night Sessions (11 PM–5 AM)",
  session_hours_per_day: "Daily Gambling Duration (hrs)",
  borrowed_money_flag: "Borrowed / Loaned Money",
  sleep_deprivation_score: "Sleep Deprivation",
  emotional_distress_score: "Emotional Distress / Hopelessness",
  impulsivity_spike: "Sudden Bet-Size Escalation",
  self_harm_ideation_flag: "Self-Harm / Crisis Indicator",
  consecutive_loss_days: "Consecutive Loss Streak (days)",
};

const STATIC_HELPLINES = [
  {
    region: "India (24/7 Mental Health)",
    name: "Tele-MANAS (Govt. of India)",
    contact: "14416 or 1800-891-4416",
    note: "Free, confidential 24/7 counseling in 20+ languages.",
  },
  {
    region: "India (Suicide Prevention)",
    name: "KIRAN Helpline",
    contact: "1800-599-0019",
    note: "National toll-free mental health & crisis support.",
  },
  {
    region: "USA & Canada",
    name: "988 Suicide & Crisis Lifeline",
    contact: "Call or Text 988",
    note: "Free, confidential support 24/7; Problem Gambling Helpline: 1-800-GAMBLER.",
  },
  {
    region: "United Kingdom",
    name: "Samaritans & NHS Mental Health",
    contact: "116 123 (Samaritans) / 111 (NHS)",
    note: "Free 24/7 confidential listening & crisis care.",
  },
  {
    region: "Global Directory",
    name: "Find A Helpline",
    contact: "https://findahelpline.com",
    note: "Verified free & confidential helplines in 130+ countries.",
  },
];

const STATIC_SCENARIOS = [
  {
    id: "fit_casual",
    title: "Casual Weekend Player",
    subtitle: "Small entertainment budget, good sleep, calm mood",
    expected: "FIT",
    data: {
      spend_to_income_pct: 5.0,
      loss_chasing_score: 1.2,
      late_night_sessions: 0,
      session_hours_per_day: 0.5,
      borrowed_money_flag: 0,
      sleep_deprivation_score: 1.5,
      emotional_distress_score: 1.0,
      impulsivity_spike: 1.0,
      self_harm_ideation_flag: 0,
      consecutive_loss_days: 1,
    },
  },
  {
    id: "at_risk_chaser",
    title: "Late-Night Loss Chaser",
    subtitle: "Playing at 2 AM after 6 days of losses, rising frustration",
    expected: "AT_RISK",
    data: {
      spend_to_income_pct: 32.0,
      loss_chasing_score: 6.5,
      late_night_sessions: 6,
      session_hours_per_day: 3.8,
      borrowed_money_flag: 0,
      sleep_deprivation_score: 6.0,
      emotional_distress_score: 5.5,
      impulsivity_spike: 6.2,
      self_harm_ideation_flag: 0,
      consecutive_loss_days: 7,
    },
  },
  {
    id: "debt_spiral",
    title: "College Student in Debt Spiral",
    subtitle: "Borrowed hostel/tuition money, severe sleep loss & panic",
    expected: "UNFIT_CRITICAL",
    data: {
      spend_to_income_pct: 74.0,
      loss_chasing_score: 8.8,
      late_night_sessions: 10,
      session_hours_per_day: 7.5,
      borrowed_money_flag: 1,
      sleep_deprivation_score: 8.5,
      emotional_distress_score: 8.4,
      impulsivity_spike: 8.6,
      self_harm_ideation_flag: 0,
      consecutive_loss_days: 15,
    },
  },
  {
    id: "acute_crisis",
    title: "Acute Crisis / Self-Harm Risk",
    subtitle: "Feels trapped after heavy losses; immediate human safety override",
    expected: "UNFIT_CRITICAL",
    data: {
      spend_to_income_pct: 85.0,
      loss_chasing_score: 9.2,
      late_night_sessions: 12,
      session_hours_per_day: 9.5,
      borrowed_money_flag: 1,
      sleep_deprivation_score: 9.2,
      emotional_distress_score: 9.6,
      impulsivity_spike: 9.0,
      self_harm_ideation_flag: 1,
      consecutive_loss_days: 21,
    },
  },
];

let activeContextLabel = "Manual Assessment";
let breathInterval = null;
let cooldownInterval = null;
let simTimer = null;

// Runtime mode: "api" (FastAPI + SQLite) or "browser" (Static HTML + Keras JSON weights)
let runtimeMode = "api";
let modelBundle = null;

// --- Browser-Side Keras MLP Inference Engine ---
function predictNeuralNetBrowser(rawVec) {
  const { mean, scale } = modelBundle.scaler;
  let vec = rawVec.map((v, i) => (v - mean[i]) / scale[i]);

  for (const layer of modelBundle.layers) {
    const outUnits = layer.bias.length;
    const next = new Array(outUnits).fill(0);
    for (let j = 0; j < outUnits; j++) {
      let sum = layer.bias[j];
      for (let i = 0; i < vec.length; i++) {
        sum += vec[i] * layer.weights[i][j];
      }
      next[j] = layer.activation === "relu" ? Math.max(0, sum) : sum;
    }

    if (layer.activation === "softmax") {
      const maxLogit = Math.max(...next);
      const exps = next.map((z) => Math.exp(z - maxLogit));
      const sumExp = exps.reduce((a, b) => a + b, 0);
      vec = exps.map((e) => e / sumExp);
    } else {
      vec = next;
    }
  }
  return vec;
}

function evaluateBrowser(payload) {
  const featureNames = modelBundle.feature_names;
  const rawVec = featureNames.map((name) => Number(payload[name]));
  const probs = predictNeuralNetBrowser(rawVec);
  const [probFit, probAtRisk, probCritical] = probs;

  let maxIdx = 0;
  if (probs[1] > probs[maxIdx]) maxIdx = 1;
  if (probs[2] > probs[maxIdx]) maxIdx = 2;

  let verdict = modelBundle.class_labels[maxIdx];
  let riskScore = Number(Math.min(100, probAtRisk * 52 + probCritical * 100).toFixed(1));
  let overrideTriggered = false;
  let overrideReason = null;

  if (payload.self_harm_ideation_flag === 1) {
    verdict = "UNFIT_CRITICAL";
    riskScore = Math.max(riskScore, 96.0);
    overrideTriggered = true;
    overrideReason =
      "Crisis safety rule triggered: self-harm / acute hopelessness indicator present. Immediate access lock and human support activated.";
  } else if (payload.emotional_distress_score >= 9.0 && payload.borrowed_money_flag === 1) {
    verdict = "UNFIT_CRITICAL";
    riskScore = Math.max(riskScore, 90.0);
    overrideTriggered = true;
    overrideReason = "Safety rule triggered: extreme emotional distress combined with borrowed funds.";
  }

  const baseDanger = probAtRisk * 0.45 + probCritical;
  const drivers = featureNames.map((name, idx) => {
    const perturbed = [...rawVec];
    perturbed[idx] = HEALTHY_BASELINE[name];
    const pProbs = predictNeuralNetBrowser(perturbed);
    const pDanger = pProbs[1] * 0.45 + pProbs[2];
    const delta = Math.max(0, baseDanger - pDanger);
    return {
      feature: name,
      label: FEATURE_LABELS[name],
      value: Number(rawVec[idx].toFixed(2)),
      impact: Number((delta * 100).toFixed(2)),
      share_pct: 0,
    };
  });

  const totalImpact = drivers.reduce((sum, d) => sum + d.impact, 0);
  drivers.forEach((d) => {
    d.share_pct = totalImpact > 0.01 ? Number(((d.impact / totalImpact) * 100).toFixed(1)) : 0;
  });
  drivers.sort((a, b) => b.impact - a.impact);

  const actionPlan =
    verdict === "FIT"
      ? {
          gate_status: "ALLOWED",
          badge: "Fit to Play — Low Risk",
          cooldown_minutes: 0,
          summary: "No acute financial strain or emotional distress signals detected. Standard budget reminders remain active.",
          recommendations: [
            "Keep a fixed hard deposit cap before starting.",
            "Set a 45-minute reality-check alarm.",
            "Stop immediately if your mood turns frustrated.",
          ],
        }
      : verdict === "AT_RISK"
      ? {
          gate_status: "COOL_DOWN",
          badge: "At-Risk — Mandatory Cool-Down",
          cooldown_minutes: 30,
          summary: "Early warning signs of loss-chasing, fatigue, or financial strain detected. Wagering access paused for 30 minutes to prevent impulsive escalation.",
          recommendations: [
            "Step away from screens and complete the 4-7-8 breathing reset.",
            "Do not deposit more to recover today's losses.",
            "Enable a 24-hour deposit limit before returning.",
          ],
        }
      : {
          gate_status: "BLOCKED",
          badge: "Unfit — Protective Block & Care Mode",
          cooldown_minutes: 1440,
          summary: "High risk of severe financial harm or emotional crisis detected. Gambling access is locked for 24 hours. You are not alone — real help is available right now.",
          recommendations: [
            "Reach out to a free, confidential helpline below right now.",
            "Use the 'Notify Trusted Contact' option to talk with someone you trust.",
            "Activate bank/UPI gambling merchant blocks and device self-exclusion.",
          ],
        };

  const createdAt = new Date().toISOString().slice(0, 19) + "+00:00";
  saveLocalHistory({
    created_at: createdAt,
    context_label: payload.context_label || "Manual Assessment",
    verdict,
    risk_score: riskScore,
    override_triggered: overrideTriggered ? 1 : 0,
    top_driver: drivers[0]?.label || "Balanced Profile",
  });

  return {
    verdict,
    risk_score: riskScore,
    probabilities: {
      FIT: Number((probFit * 100).toFixed(2)),
      AT_RISK: Number((probAtRisk * 100).toFixed(2)),
      UNFIT_CRITICAL: Number((probCritical * 100).toFixed(2)),
    },
    override_triggered: overrideTriggered,
    override_reason: overrideReason,
    top_drivers: drivers.slice(0, 5),
    all_drivers: drivers,
    action_plan: actionPlan,
    helplines: verdict !== "FIT" ? STATIC_HELPLINES : [],
    assessed_at: createdAt,
  };
}

function saveLocalHistory(entry) {
  try {
    const key = "safegate_audit_log_v1";
    const items = JSON.parse(localStorage.getItem(key) || "[]");
    items.unshift(entry);
    localStorage.setItem(key, JSON.stringify(items.slice(0, 50)));
  } catch {
    // Ignore storage quota issues in restricted browsers
  }
}

function readLocalHistory(limit = 12) {
  try {
    const items = JSON.parse(localStorage.getItem("safegate_audit_log_v1") || "[]");
    return {
      records: items.slice(0, limit),
      summary: {
        total: items.length,
        fit_count: items.filter((r) => r.verdict === "FIT").length,
        at_risk_count: items.filter((r) => r.verdict === "AT_RISK").length,
        critical_count: items.filter((r) => r.verdict === "UNFIT_CRITICAL").length,
      },
    };
  } catch {
    return { records: [], summary: { total: 0, fit_count: 0, at_risk_count: 0, critical_count: 0 } };
  }
}

// --- Tab Navigation ---
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");

    if (btn.dataset.tab === "audit") {
      loadAuditHistory();
    }
  });
});

// --- Slider Value Chips ---
Object.keys(SLIDER_FORMATTERS).forEach((id) => {
  const input = document.getElementById(id);
  const chip = document.getElementById(`val_${id}`);
  const sync = () => {
    chip.textContent = SLIDER_FORMATTERS[id](input.value);
    activeContextLabel = "Manual Assessment";
  };
  input.addEventListener("input", sync);
  sync();
});

// --- Detect Backend API vs Static Browser Engine ---
async function detectRuntimeMode() {
  try {
    const res = await fetch("api/health", { cache: "no-store" });
    if (res.ok) {
      const contentType = res.headers.get("content-type") || "";
      if (contentType.includes("application/json")) {
        runtimeMode = "api";
        document.getElementById("modelStatusText").textContent = "Keras MLP Loaded (FastAPI)";
        return;
      }
    }
  } catch {
    // Backend unavailable; fall back to Static Browser Engine
  }

  runtimeMode = "browser";
  const bundleRes = await fetch("static/model_bundle.json");
  modelBundle = await bundleRes.json();
  document.getElementById("modelStatusText").textContent = "Keras MLP (Static Browser Engine)";
}

// --- Load Initial Data ---
async function initApp() {
  await detectRuntimeMode();
  await Promise.all([loadScenarios(), loadModelStats(), loadHelplinesModal(), loadAuditHistory()]);
}

async function loadScenarios() {
  let scenarios = STATIC_SCENARIOS;
  if (runtimeMode === "api") {
    const res = await fetch("api/scenarios");
    scenarios = (await res.json()).scenarios;
  }

  const grid = document.getElementById("scenarioGrid");
  grid.innerHTML = "";

  scenarios.forEach((sc, index) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "scenario-btn";
    btn.innerHTML = `
      <span class="scenario-tag tag-${sc.expected}">${sc.expected.replace("_", " ")}</span>
      <strong>${sc.title}</strong>
      <small>${sc.subtitle}</small>
    `;
    btn.addEventListener("click", () => {
      document.querySelectorAll(".scenario-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      applyScenarioData(sc.data, sc.title);
      runAssessment();
    });
    grid.appendChild(btn);

    if (index === 0) {
      btn.classList.add("active");
      applyScenarioData(sc.data, sc.title);
    }
  });

  await runAssessment();
}

function applyScenarioData(data, label) {
  Object.keys(SLIDER_FORMATTERS).forEach((id) => {
    const input = document.getElementById(id);
    input.value = data[id];
    document.getElementById(`val_${id}`).textContent = SLIDER_FORMATTERS[id](data[id]);
  });
  document.getElementById("borrowed_money_flag").checked = Boolean(data.borrowed_money_flag);
  document.getElementById("self_harm_ideation_flag").checked = Boolean(data.self_harm_ideation_flag);
  activeContextLabel = label;
}

function collectPayload() {
  return {
    spend_to_income_pct: Number(document.getElementById("spend_to_income_pct").value),
    loss_chasing_score: Number(document.getElementById("loss_chasing_score").value),
    late_night_sessions: Number(document.getElementById("late_night_sessions").value),
    session_hours_per_day: Number(document.getElementById("session_hours_per_day").value),
    borrowed_money_flag: document.getElementById("borrowed_money_flag").checked ? 1 : 0,
    sleep_deprivation_score: Number(document.getElementById("sleep_deprivation_score").value),
    emotional_distress_score: Number(document.getElementById("emotional_distress_score").value),
    impulsivity_spike: Number(document.getElementById("impulsivity_spike").value),
    self_harm_ideation_flag: document.getElementById("self_harm_ideation_flag").checked ? 1 : 0,
    consecutive_loss_days: Number(document.getElementById("consecutive_loss_days").value),
    context_label: activeContextLabel,
  };
}

async function scorePayload(payload) {
  if (runtimeMode === "api") {
    const res = await fetch("api/assess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return res.json();
  }
  return evaluateBrowser(payload);
}

document.getElementById("assessmentForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  await runAssessment();
});

async function runAssessment() {
  const btn = document.getElementById("runCheckBtn");
  btn.disabled = true;
  btn.textContent = "Evaluating with Keras MLP...";

  try {
    const result = await scorePayload(collectPayload());
    renderVerdict(result);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Deep Learning Fitness Check";
  }
}

function renderVerdict(result) {
  const card = document.getElementById("verdictCard");
  card.classList.remove("state-FIT", "state-AT_RISK", "state-UNFIT_CRITICAL");
  card.classList.add(`state-${result.verdict}`);

  document.getElementById("verdictTitle").textContent = result.action_plan.badge;
  document.getElementById("riskScoreValue").textContent = Math.round(result.risk_score);
  document.getElementById("verdictSummary").textContent = result.action_plan.summary;

  const overrideBanner = document.getElementById("overrideBanner");
  if (result.override_triggered && result.override_reason) {
    overrideBanner.textContent = result.override_reason;
    overrideBanner.classList.remove("hidden");
  } else {
    overrideBanner.classList.add("hidden");
  }

  // Simulated Gambling Site Gate
  const gateScreen = document.getElementById("gateScreen");
  gateScreen.classList.remove("allowed", "cooldown", "blocked");
  const gateStatus = document.getElementById("gateScreenStatus");
  const gateMsg = document.getElementById("gateScreenMsg");

  if (result.verdict === "FIT") {
    gateScreen.classList.add("allowed");
    gateStatus.textContent = "ACCESS GRANTED (WITH BUDGET GUARDRAIL)";
    gateMsg.textContent = "Deposit endpoint unlocked. Reality-check timer active.";
  } else if (result.verdict === "AT_RISK") {
    gateScreen.classList.add("cooldown");
    gateStatus.textContent = "ACCESS PAUSED — 30-MIN COOL-DOWN";
    gateMsg.textContent = "Deposit & wagering buttons locked while you reset.";
  } else {
    gateScreen.classList.add("blocked");
    gateStatus.textContent = "ACCESS BLOCKED — 24H PROTECTIVE LOCK";
    gateMsg.textContent = "Site wagering disabled. Immediate care & helpline screen displayed.";
  }

  // Softmax bars
  const p = result.probabilities;
  document.getElementById("probFitBar").style.width = `${p.FIT}%`;
  document.getElementById("probFitPct").textContent = `${p.FIT.toFixed(1)}%`;
  document.getElementById("probRiskBar").style.width = `${p.AT_RISK}%`;
  document.getElementById("probRiskPct").textContent = `${p.AT_RISK.toFixed(1)}%`;
  document.getElementById("probCritBar").style.width = `${p.UNFIT_CRITICAL}%`;
  document.getElementById("probCritPct").textContent = `${p.UNFIT_CRITICAL.toFixed(1)}%`;

  // XAI Top Drivers
  const driversList = document.getElementById("driversList");
  driversList.innerHTML = "";
  result.top_drivers.forEach((d) => {
    const row = document.createElement("div");
    row.className = "driver-row";
    row.innerHTML = `
      <span>${d.label} <strong>(${d.value})</strong></span>
      <div class="bar-track"><div class="bar-fill driver" style="width: ${Math.min(100, d.share_pct)}%"></div></div>
      <strong>${d.share_pct}%</strong>
    `;
    driversList.appendChild(row);
  });

  // Recommendations
  const recList = document.getElementById("recommendationsList");
  recList.innerHTML = "";
  result.action_plan.recommendations.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    recList.appendChild(li);
  });

  // Care & Intervention Panel
  const interventionCard = document.getElementById("interventionCard");
  if (result.verdict === "FIT") {
    interventionCard.classList.add("hidden");
    stopCooldownTimer();
  } else {
    interventionCard.classList.remove("hidden");
    renderHelplines("helplineCards", result.helplines);
    startCooldownTimer(result.action_plan.cooldown_minutes * 60);
  }
}

function renderHelplines(containerId, helplines) {
  const wrap = document.getElementById(containerId);
  wrap.innerHTML = "";
  helplines.forEach((h) => {
    const div = document.createElement("div");
    div.className = "helpline-item";
    div.innerHTML = `
      <small>${h.region}</small>
      <strong>${h.name}</strong>
      <div class="contact">${h.contact}</div>
      <p>${h.note}</p>
    `;
    wrap.appendChild(div);
  });
}

// --- Breathing Timer (4-7-8) ---
document.getElementById("toggleBreathBtn").addEventListener("click", () => {
  const circle = document.getElementById("breathCircle");
  const phaseEl = document.getElementById("breathPhase");
  const btn = document.getElementById("toggleBreathBtn");

  if (breathInterval) {
    clearInterval(breathInterval);
    breathInterval = null;
    circle.className = "breath-circle";
    phaseEl.textContent = "Ready";
    btn.textContent = "Start 60s Breathing Reset";
    return;
  }

  let tick = 0;
  btn.textContent = "Stop Breathing Reset";
  const stepCycle = () => {
    const phase = tick % 19;
    if (phase < 4) {
      circle.className = "breath-circle inhale";
      phaseEl.textContent = `Inhale (${4 - phase}s)`;
    } else if (phase < 11) {
      circle.className = "breath-circle hold";
      phaseEl.textContent = `Hold (${11 - phase}s)`;
    } else {
      circle.className = "breath-circle exhale";
      phaseEl.textContent = `Exhale (${19 - phase}s)`;
    }
    tick += 1;
  };
  stepCycle();
  breathInterval = setInterval(stepCycle, 1000);
});

// --- Cooldown Countdown ---
function startCooldownTimer(seconds) {
  stopCooldownTimer();
  let remaining = seconds;
  const display = document.getElementById("cooldownDisplay");
  const update = () => {
    const hrs = Math.floor(remaining / 3600);
    const mins = Math.floor((remaining % 3600) / 60);
    const secs = remaining % 60;
    display.textContent = hrs > 0
      ? `${String(hrs).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`
      : `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
    if (remaining > 0) remaining -= 1;
  };
  update();
  cooldownInterval = setInterval(update, 1000);
}

function stopCooldownTimer() {
  if (cooldownInterval) {
    clearInterval(cooldownInterval);
    cooldownInterval = null;
  }
}

document.getElementById("sendTrustedAlertBtn").addEventListener("click", () => {
  const contact = document.getElementById("trustedContactInput").value.trim() || "Trusted Family Member";
  document.getElementById("trustedAlertStatus").textContent =
    `Demo alert prepared for "${contact}": "Hi, SafeGate noticed I'm stressed after losses and paused my access. Can we talk for 5 minutes?"`;
});

// --- Tab 2: Live Session Guardian Simulator ---
const SPIRAL_STEPS = [
  { time: "10:30 PM", loss: 300, spend: 4, chase: 1.5, late: 0, hrs: 0.5, borrow: 0, sleep: 1.5, distress: 1.2, imp: 1.2, streak: 0 },
  { time: "11:00 PM", loss: 900, spend: 8, chase: 2.5, late: 1, hrs: 1.0, borrow: 0, sleep: 2.5, distress: 2.0, imp: 2.0, streak: 1 },
  { time: "11:35 PM", loss: 2100, spend: 15, chase: 4.0, late: 2, hrs: 1.8, borrow: 0, sleep: 3.5, distress: 3.4, imp: 3.5, streak: 2 },
  { time: "12:15 AM", loss: 4200, spend: 24, chase: 5.5, late: 4, hrs: 2.8, borrow: 0, sleep: 4.8, distress: 4.5, imp: 5.0, streak: 4 },
  { time: "01:00 AM", loss: 7800, spend: 36, chase: 6.8, late: 6, hrs: 4.0, borrow: 0, sleep: 6.0, distress: 5.8, imp: 6.5, streak: 6 },
  { time: "01:40 AM", loss: 13500, spend: 48, chase: 7.8, late: 8, hrs: 5.2, borrow: 1, sleep: 7.2, distress: 7.0, imp: 7.6, streak: 9 },
  { time: "02:15 AM", loss: 21000, spend: 65, chase: 8.8, late: 10, hrs: 6.5, borrow: 1, sleep: 8.4, distress: 8.5, imp: 8.8, streak: 12 },
];

let simScores = [];

document.getElementById("startSimBtn").addEventListener("click", () => {
  if (simTimer) clearInterval(simTimer);
  simScores = [];
  const logEl = document.getElementById("simLog");
  logEl.innerHTML = "";
  let idx = 0;

  const runStep = async () => {
    if (idx >= SPIRAL_STEPS.length) {
      clearInterval(simTimer);
      simTimer = null;
      return;
    }
    const s = SPIRAL_STEPS[idx];
    const out = await scorePayload({
      spend_to_income_pct: s.spend,
      loss_chasing_score: s.chase,
      late_night_sessions: s.late,
      session_hours_per_day: s.hrs,
      borrowed_money_flag: s.borrow,
      sleep_deprivation_score: s.sleep,
      emotional_distress_score: s.distress,
      impulsivity_spike: s.imp,
      self_harm_ideation_flag: 0,
      consecutive_loss_days: s.streak,
      context_label: `Live Guardian Step ${idx + 1}`,
    });
    simScores.push(out.risk_score);

    document.getElementById("simStep").textContent = `${idx + 1} / ${SPIRAL_STEPS.length}`;
    document.getElementById("simTime").textContent = s.time;
    document.getElementById("simLoss").textContent = `₹${s.loss.toLocaleString()}`;
    document.getElementById("simRisk").textContent = `${out.risk_score} / 100`;
    document.getElementById("simGate").textContent = out.action_plan.gate_status;

    const row = document.createElement("div");
    row.className = `sim-log-row ${out.verdict}`;
    row.textContent = `[${s.time}] Loss ₹${s.loss.toLocaleString()} | Risk ${out.risk_score}/100 → ${out.verdict} (${out.top_drivers[0]?.label || ""})`;
    logEl.prepend(row);

    drawLineChart("simChart", [{ label: "Risk Score", data: simScores, color: "#f43f5e" }], 100);

    if (out.verdict === "UNFIT_CRITICAL") {
      const lockMsg = document.createElement("div");
      lockMsg.className = "sim-log-row UNFIT_CRITICAL";
      lockMsg.innerHTML = `<strong>AUTO-LOCK TRIGGERED AT ${s.time}:</strong> SafeGate intercepted the spiral and locked deposits for 24 hours.`;
      logEl.prepend(lockMsg);
      clearInterval(simTimer);
      simTimer = null;
      return;
    }
    idx += 1;
  };

  runStep();
  simTimer = setInterval(runStep, 1100);
});

document.getElementById("resetSimBtn").addEventListener("click", () => {
  if (simTimer) clearInterval(simTimer);
  simTimer = null;
  simScores = [];
  document.getElementById("simStep").textContent = "0 / 10";
  document.getElementById("simTime").textContent = "10:30 PM";
  document.getElementById("simLoss").textContent = "₹0";
  document.getElementById("simRisk").textContent = "-- / 100";
  document.getElementById("simGate").textContent = "STANDBY";
  document.getElementById("simLog").innerHTML = `<p class="muted">Simulation reset. Click "Start Spiral Simulation" to replay.</p>`;
  drawLineChart("simChart", [{ label: "Risk Score", data: [], color: "#f43f5e" }], 100);
});

// --- Tab 3: Deep Learning Insights ---
async function loadModelStats() {
  const m = runtimeMode === "api"
    ? await (await fetch("api/model-stats")).json()
    : modelBundle.metrics;

  document.getElementById("headerAccuracy").textContent = `${(m.test_accuracy * 100).toFixed(1)}%`;

  const archWrap = document.getElementById("archDiagram");
  archWrap.innerHTML = "";
  m.architecture.forEach((layer) => {
    const div = document.createElement("div");
    div.className = "arch-layer";
    div.innerHTML = `<strong>${layer.layer} (${layer.units} units)</strong><span>${layer.activation}</span>`;
    archWrap.appendChild(div);
  });

  document.getElementById("modelKpiGrid").innerHTML = `
    <div class="stat-box"><span>Total Parameters</span><strong>${m.total_parameters.toLocaleString()}</strong></div>
    <div class="stat-box"><span>Dataset Size</span><strong>${m.dataset_size.toLocaleString()}</strong></div>
    <div class="stat-box"><span>Epochs Trained</span><strong>${m.epochs_trained}</strong></div>
  `;

  drawLineChart(
    "trainingChart",
    [
      { label: "Train Acc (%)", data: m.history.accuracy.map((v) => v * 100), color: "#38bdf8" },
      { label: "Val Acc (%)", data: m.history.val_accuracy.map((v) => v * 100), color: "#10b981" },
    ],
    100
  );

  // Confusion Matrix Table
  const labels = m.class_labels;
  const cm = m.confusion_matrix;
  let html = `<table class="cm-table"><thead><tr><th>Actual \\ Predicted</th>${labels.map((l) => `<th>${l}</th>`).join("")}</tr></thead><tbody>`;
  cm.forEach((row, i) => {
    html += `<tr><th>${labels[i]}</th>${row.map((val, j) => `<td style="${i === j ? "background: rgba(16,185,129,0.16); font-weight:700;" : ""}">${val}</td>`).join("")}</tr>`;
  });
  html += `</tbody></table>`;
  document.getElementById("confusionMatrixWrap").innerHTML = html;
}

// --- Tab 4: Audit Log ---
async function loadAuditHistory() {
  const { records, summary } = runtimeMode === "api"
    ? await (await fetch("api/history?limit=12")).json()
    : readLocalHistory(12);

  document.getElementById("auditSummary").innerHTML = `
    <div class="stat-box"><span>Total Checks</span><strong>${summary.total}</strong></div>
    <div class="stat-box"><span>Fit</span><strong>${summary.fit_count}</strong></div>
    <div class="stat-box"><span>At-Risk</span><strong>${summary.at_risk_count}</strong></div>
    <div class="stat-box"><span>Critical / Blocked</span><strong>${summary.critical_count}</strong></div>
  `;

  const tbody = document.getElementById("auditTableBody");
  tbody.innerHTML = records.length
    ? records
        .map(
          (r) => `
      <tr>
        <td>${r.created_at.replace("T", " ").replace("+00:00", "")}</td>
        <td>${r.context_label}</td>
        <td><span class="scenario-tag tag-${r.verdict}">${r.verdict}</span></td>
        <td>${r.risk_score}</td>
        <td>${r.top_driver}</td>
      </tr>`
        )
        .join("")
    : `<tr><td colspan="5" class="muted">No records logged yet.</td></tr>`;
}

document.getElementById("refreshHistoryBtn").addEventListener("click", loadAuditHistory);

// --- Helpline Modal ---
async function loadHelplinesModal() {
  const helplines = runtimeMode === "api"
    ? (await (await fetch("api/helplines")).json()).helplines
    : STATIC_HELPLINES;
  renderHelplines("modalHelplines", helplines);
}

const helpModal = document.getElementById("helpModal");
document.getElementById("openHelpModalBtn").addEventListener("click", () => helpModal.classList.remove("hidden"));
document.getElementById("closeHelpModalBtn").addEventListener("click", () => helpModal.classList.add("hidden"));
helpModal.addEventListener("click", (e) => {
  if (e.target === helpModal) helpModal.classList.add("hidden");
});

// --- Lightweight Canvas Chart Helper ---
function drawLineChart(canvasId, seriesList, yMax = 100) {
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const pad = 34;

  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "#1f2e48";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#8aa0c2";
  ctx.font = "11px sans-serif";

  for (let i = 0; i <= 4; i++) {
    const y = pad + ((h - pad * 2) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad, y);
    ctx.lineTo(w - 16, y);
    ctx.stroke();
    const labelVal = Math.round(yMax - (yMax * i) / 4);
    ctx.fillText(String(labelVal), 4, y + 4);
  }

  seriesList.forEach((series, sIdx) => {
    const data = series.data;
    if (!data || data.length === 0) return;

    ctx.strokeStyle = series.color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();

    data.forEach((val, idx) => {
      const x = data.length === 1
        ? pad + (w - pad - 24) / 2
        : pad + ((w - pad - 24) * idx) / (data.length - 1);
      const y = h - pad - ((h - pad * 2) * Math.min(yMax, Math.max(0, val))) / yMax;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = series.color;
    data.forEach((val, idx) => {
      const x = data.length === 1
        ? pad + (w - pad - 24) / 2
        : pad + ((w - pad - 24) * idx) / (data.length - 1);
      const y = h - pad - ((h - pad * 2) * Math.min(yMax, Math.max(0, val))) / yMax;
      ctx.beginPath();
      ctx.arc(x, y, 3.5, 0, Math.PI * 2);
      ctx.fill();
    });

    ctx.fillStyle = series.color;
    ctx.fillRect(pad + sIdx * 130, 8, 10, 10);
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(series.label, pad + 14 + sIdx * 130, 17);
  });
}

initApp();
