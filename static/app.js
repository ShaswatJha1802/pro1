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

let activeContextLabel = "Manual Assessment";
let breathInterval = null;
let cooldownInterval = null;
let simTimer = null;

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

// --- Load Initial Data ---
async function initApp() {
  await Promise.all([loadScenarios(), loadModelStats(), loadHelplinesModal(), loadAuditHistory()]);
}

async function loadScenarios() {
  const res = await fetch("/api/scenarios");
  const { scenarios } = await res.json();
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

document.getElementById("assessmentForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  await runAssessment();
});

async function runAssessment() {
  const btn = document.getElementById("runCheckBtn");
  btn.disabled = true;
  btn.textContent = "Evaluating with Keras MLP...";

  try {
    const res = await fetch("/api/assess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(collectPayload()),
    });
    const result = await res.json();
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
    const res = await fetch("/api/assess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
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
      }),
    });
    const out = await res.json();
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
  const res = await fetch("/api/model-stats");
  const m = await res.json();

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

// --- Tab 4: SQLite Audit Log ---
async function loadAuditHistory() {
  const res = await fetch("/api/history?limit=12");
  const { records, summary } = await res.json();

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
  const res = await fetch("/api/helplines");
  const { helplines } = await res.json();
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

  // Grid lines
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

  // Series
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

    // Points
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

    // Legend
    ctx.fillStyle = series.color;
    ctx.fillRect(pad + sIdx * 130, 8, 10, 10);
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(series.label, pad + 14 + sIdx * 130, 17);
  });
}

initApp();
