/* ================================================================
   EEG Stress & Emotion Detection Dashboard – Client Logic
   ================================================================
   • Polls /api/status every 2 seconds
   • Animates stress gauge needle and arc
   • Displays side-by-side SVM and XGBoost prediction panels
   • Updates Scientific Feature Evidence with status badges
   • Renders multi-channel live waveform telemetry on <canvas>
   • Loads model performance metrics and plots comparisons (Chart.js)
   • Renders confusion matrices heatmaps dynamically via CSS grid
   ================================================================ */

(() => {
  "use strict";

  /* ── Emotion config ── */
  const EMOTION_ICONS = {
    Relax:  "🧘",
    Stress: "⚡",
    Happy:  "😊",
    Sad:    "😢",
    Waiting: "🧠",
    Uncertain: "?",
  };

  /* ── DOM cache ── */
  const $ = (id) => document.getElementById(id);
  const escapeHTML = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[char]));

  const dom = {
    ambientBg:        $("ambient-bg"),
    connectionBadge:  $("connection-badge"),
    connectionText:   $("connection-text"),
    
    // Core details
    streamName:       $("stream-name"),
    samplingRate:     $("sampling-rate"),
    activeChannels:   $("active-channels"),
    bufferStatus:     $("buffer-status"),
    
    // Status metrics
    historyList:      $("history-list"),
    flaskDot:         $("flask-dot"),
    flaskStatus:      $("flask-status"),
    modelDot:         $("model-dot"),
    modelStatus:      $("model-status"),
    footerTime:       $("footer-time"),
    eegCanvas:        $("eeg-canvas"),
    waveformChannels: $("waveform-channels"),
    
    // Stress gauge
    gaugeFill:        $("gauge-fill"),
    gaugeNeedle:      $("gauge-needle"),
    stressValue:      $("stress-value"),
    stressLabel:      $("stress-label"),
    
    // Band power
    ratioTB:          $("ratio-tb"),
    ratioAB:          $("ratio-ab"),
  };

  /* ── Waveform state ── */
  let eegBuffer = [];
  let wavePhase = 0;
  const WAVE_COLORS = [
    "#0284c7","#059669","#7c3aed","#ea580c",
    "#db2777","#e11d48","#2563eb","#4f46e5",
    "#0891b2","#16a34a","#ca8a04","#2563eb"
  ];
  let displayBuffers = [];
  let incomingBuffers = [];
  const DISPLAY_LIMIT = 250;

  /* ── Gauge constants ── */
  const ARC_LENGTH = 251.3;

  /* ================================================================
     AMBIENT PARTICLES
     ================================================================ */
  function spawnParticles() {
    const container = dom.ambientBg;
    if (!container) return;
    for (let i = 0; i < 30; i++) {
      const p = document.createElement("div");
      p.className = "particle";
      p.style.left = `${Math.random() * 100}%`;
      p.style.animationDelay = `${Math.random() * 8}s`;
      p.style.animationDuration = `${6 + Math.random() * 6}s`;
      p.style.width = p.style.height = `${2 + Math.random() * 3}px`;
      container.appendChild(p);
    }
  }

  /* ================================================================
     HELPERS
     ================================================================ */
  function setConnection(connected) {
    dom.connectionBadge.className = connected
      ? "badge badge--connected"
      : "badge badge--disconnected";
    dom.connectionText.textContent = connected ? "CONNECTED" : "DISCONNECTED";
  }

  function updateModelCard(prefix, data) {
    const card = $(`${prefix}-card`);
    const name = $(`${prefix}-emotion-name`);
    const confVal = $(`${prefix}-confidence-value`);
    const icon = $(`${prefix}-icon`);
    
    const safeEmotion = data.emotion || "Waiting";
    const safeConfidence = Number.isFinite(Number(data.confidence)) ? Number(data.confidence) : 0;
    
    if (card) card.dataset.emotion = safeEmotion;
    if (name) name.textContent = safeEmotion;
    if (confVal) confVal.textContent = `${Math.round(safeConfidence * 100)}%`;
    if (icon) icon.textContent = EMOTION_ICONS[safeEmotion] || "🧠";
    
    // Update individual emotion probability fills
    const probs = data.confidences || {};
    for (const emotion of ["Relax", "Stress", "Happy", "Sad"]) {
      const key = emotion.toLowerCase();
      const fill = $(`${prefix}-bar-${key}`);
      const pct  = $(`${prefix}-pct-${key}`);
      const val = probs[emotion];
      const percent = Math.round((Number(val) || 0) * 100);
      if (fill) fill.style.width = `${percent}%`;
      if (pct)  pct.textContent  = `${percent}%`;
    }
  }

  /* ── Localized Stress Level Updates ── */
  function updateModelStress(prefix, level) {
    const pct = Math.max(0, Math.min(100, Number(level) || 0));
    const txt = $(`${prefix}-stress-level-text`);
    const badge = $(`${prefix}-stress-level-badge`);
    const fill = $(`${prefix}-stress-meter`);

    if (txt) txt.textContent = `${pct.toFixed(1)}%`;
    if (fill) fill.style.width = `${pct}%`;

    if (badge) {
      badge.className = "stress-meta-badge";
      if (pct < 33) {
        badge.classList.add("badge--low");
        badge.textContent = "Low";
      } else if (pct < 66) {
        badge.classList.add("badge--med");
        badge.textContent = "Medium";
      } else {
        badge.classList.add("badge--high");
        badge.textContent = "High";
      }
    }
  }

  /* ── Localized EEG Evidence Chips ── */
  function updateLocalChips(prefix, alphaStatus, betaStatus, ratioStatus) {
    const chips = {
      alpha: $(`${prefix}-chip-alpha`),
      beta:  $(`${prefix}-chip-beta`),
      ratio: $(`${prefix}-chip-ratio`),
    };
    
    const update = (el, status, text) => {
      if (!el) return;
      el.className = "evidence-chip-status";
      if (status === "Active") {
        el.classList.add("active");
      } else if (status === "Elevated" || status === "High") {
        el.classList.add("elevated");
      } else if (status === "Normal") {
        el.classList.add("normal");
      }
      el.textContent = `${text}: ${status}`;
    };

    update(chips.alpha, alphaStatus, "Alpha Suppression");
    update(chips.beta, betaStatus, "Beta Elevation");
    update(chips.ratio, ratioStatus, "θ/β Ratio");
  }

  /* ── Stress Gauge ── */
  function updateStressGauge(level, label) {
    const pct = Math.max(0, Math.min(100, level));
    const offset = ARC_LENGTH * (1 - pct / 100);
    
    if (dom.gaugeFill) dom.gaugeFill.setAttribute("stroke-dashoffset", offset);

    // Needle rotation: -90° (0%) to +90° (100%)
    const angle = -90 + (pct / 100) * 180;
    if (dom.gaugeNeedle) dom.gaugeNeedle.setAttribute("transform", `rotate(${angle},100,100)`);

    if (dom.stressValue) dom.stressValue.textContent = Math.round(pct);

    const lbl = label || (pct < 33 ? "Low" : pct < 66 ? "Medium" : "High");
    if (dom.stressLabel) {
      dom.stressLabel.textContent = lbl;
      dom.stressLabel.className = "gauge-label " + lbl.toLowerCase();
    }

    if (dom.stressValue) {
      if (pct < 33) {
        dom.stressValue.style.color = "var(--green)";
      } else if (pct < 66) {
        dom.stressValue.style.color = "var(--amber)";
      } else {
        dom.stressValue.style.color = "var(--red)";
      }
    }
  }

  /* ── Band Power Bars ── */
  function updateBandPower(bands) {
    const safeBands = bands || {};
    const maxPower = 60.0;
    for (const band of ["delta", "theta", "alpha", "beta", "gamma"]) {
      const fill = $(`band-${band}`);
      const val  = $(`val-${band}`);
      const v = safeBands[band] || 0;
      if (fill) fill.style.width = `${Math.min(100, (v / maxPower) * 100)}%`;
      if (val)  val.textContent = `${v.toFixed(1)}`;
    }
  }

  /* ── Scientific EEG Evidence ── */
  function updateScientificEvidence(evidence) {
    const container = $("evidence-status-container");
    const verdictReason = $("evidence-verdict");
    
    if (!evidence) return;
    
    if (verdictReason) {
      verdictReason.innerHTML = `
        <span class="verdict-icon" id="verdict-icon">${evidence.dominant_band === "Beta" ? "⚡" : evidence.dominant_band === "Alpha" ? "🧘" : "📡"}</span>
        <p class="verdict-text" id="verdict-reason">${escapeHTML(evidence.reason)}</p>
      `;
    }
    
    if (container && evidence.metrics && evidence.metrics.length) {
      container.innerHTML = evidence.metrics.map(m => {
        let badgeClass = "status-badge--normal";
        if (m.status === "Elevated" || m.status === "High") {
          badgeClass = "status-badge--warning";
        } else if (m.status === "Active") {
          badgeClass = "status-badge--active";
        }
        
        return `
          <div class="evidence-item">
            <div class="evidence-header">
              <span class="evidence-name">${escapeHTML(m.name)}</span>
              <span class="status-badge ${badgeClass}">${escapeHTML(m.status)}</span>
            </div>
            <p class="evidence-desc">${escapeHTML(m.description)} Telemetry: <strong>${escapeHTML(m.value)}</strong></p>
          </div>
        `;
      }).join("");
    }
  }

  /* ── History ── */
  function renderHistory(history) {
    if (!dom.historyList || !history || !history.length) return;
    dom.historyList.innerHTML = history.map(h => `
      <div class="history-item">
        <span class="history-dot history-dot--${escapeHTML(h.emotion)}"></span>
        <span class="history-emotion">${escapeHTML(h.emotion)}</span>
        <span class="history-conf">${Math.round(h.confidence * 100)}%</span>
        <span class="history-time">${escapeHTML(h.timestamp)}</span>
      </div>
    `).join("");
  }

  function updateStats(stats) {
    if (!stats) return;

    const setText = (id, value) => {
      const el = $(id);
      if (el) el.textContent = value;
    };

    setText("stat-total", stats.total ?? 0);
    setText("stat-dominant", stats.dominant || "—");
    setText("stat-uptime", stats.uptime || "00:00");
    setText("stat-avg-conf", `${stats.avg_confidence || 0}%`);

    const distribution = stats.distribution || {};
    for (const emotion of ["Relax", "Stress", "Happy", "Sad"]) {
      const key = emotion.toLowerCase();
      const pct = distribution[emotion] || 0;
      const fill = $(`dist-${key}`);
      const label = $(`dist-pct-${key}`);
      if (fill) fill.style.width = `${pct}%`;
      if (label) label.textContent = `${pct}%`;
    }
  }

  /* ================================================================
     EEG WAVEFORM RENDERER
     ================================================================ */
  function resizeCanvas() {
    const canvas = dom.eegCanvas;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.floor(rect.width * dpr);
    const targetH = Math.floor(rect.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
  }

  window.addEventListener("resize", resizeCanvas);

  function drawWaveform() {
    const canvas = dom.eegCanvas;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    
    const dpr = window.devicePixelRatio || 1;
    const W = canvas.width / dpr;
    const H = canvas.height / dpr;

    ctx.clearRect(0, 0, W, H);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const numCh = displayBuffers.length || 5;
    const rowH = H / numCh;

    // Consume samples dynamically for smooth scrolling with LSL-catchup
    if (displayBuffers.length > 0) {
      let consumeRate = 1;
      const bufferLen = incomingBuffers[0].length;
      if (bufferLen > 150) consumeRate = 4;
      else if (bufferLen > 80) consumeRate = 3;
      else if (bufferLen > 40) consumeRate = 2;
      else if (bufferLen < 15) consumeRate = 0.5;

      for (let step = 0; step < Math.floor(consumeRate); step++) {
        for (let ch = 0; ch < numCh; ch++) {
          if (incomingBuffers[ch].length > 0) {
            const val = incomingBuffers[ch].shift();
            displayBuffers[ch].push(val);
            if (displayBuffers[ch].length > DISPLAY_LIMIT) {
              displayBuffers[ch].shift();
            }
          }
        }
      }
      if (consumeRate === 0.5 && Math.random() < 0.5) {
        for (let ch = 0; ch < numCh; ch++) {
          if (incomingBuffers[ch].length > 0) {
            const val = incomingBuffers[ch].shift();
            displayBuffers[ch].push(val);
            if (displayBuffers[ch].length > DISPLAY_LIMIT) {
              displayBuffers[ch].shift();
            }
          }
        }
      }
    }

    // Elegant clean background grid guidelines
    ctx.strokeStyle = "rgba(0, 0, 0, 0.04)";
    ctx.lineWidth = 0.8;
    for (let ch = 1; ch < numCh; ch++) {
      ctx.beginPath();
      ctx.moveTo(0, rowH * ch);
      ctx.lineTo(W, rowH * ch);
      ctx.stroke();
    }

    for (let ch = 0; ch < numCh; ch++) {
      const data = displayBuffers[ch];
      const color = WAVE_COLORS[ch % WAVE_COLORS.length];

      ctx.strokeStyle = color;
      ctx.lineWidth = 1.3;
      ctx.beginPath();

      if (data && data.length > 0) {
        const samples = data.length;
        for (let i = 0; i < samples; i++) {
          const x = (i / (samples - 1)) * W;
          const y = rowH * ch + rowH / 2 - (data[i] / 60) * (rowH * 0.38);
          i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        }
      } else {
        const samples = DISPLAY_LIMIT;
        for (let i = 0; i < samples; i++) {
          const x = (i / (samples - 1)) * W;
          const y = rowH * ch + rowH / 2 +
                    Math.sin(wavePhase + i * 0.12 + ch * 1.1) * rowH * 0.22;
          i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        }
      }
      ctx.stroke();

      ctx.fillStyle = color;
      ctx.globalAlpha = 0.55;
      ctx.font = "bold 9px 'JetBrains Mono', monospace";
      ctx.fillText(`FNode ${ch + 1}`, 6, rowH * ch + 12);
      ctx.globalAlpha = 1.0;
    }
  }

  function animateWaveform() {
    wavePhase += 0.05;
    drawWaveform();
    requestAnimationFrame(animateWaveform);
  }

  /* ── Footer Clock ── */
  function tickClock() {
    if (dom.footerTime) dom.footerTime.textContent = new Date().toLocaleTimeString();
  }

  /* ================================================================
     MODEL PERFORMANCE METRICS LOAD AND RENDER
     ================================================================ */
  let comparisonChart = null;

  function renderHeatmap(containerId, matrix, isXgb) {
    const container = $(containerId);
    if (!container || !matrix) return;
    container.innerHTML = "";

    const labels = ["", "Rel", "Str", "Hap", "Sad"];
    const fullLabels = ["Relax", "Stress", "Happy", "Sad"];
    
    // 1. Column headers row
    for (let col = 0; col < 5; col++) {
      const cell = document.createElement("div");
      cell.className = "matrix-cell matrix-cell--header";
      cell.textContent = labels[col];
      container.appendChild(cell);
    }

    // 2. Rows
    for (let r = 0; r < 4; r++) {
      // Row header
      const rowHeader = document.createElement("div");
      rowHeader.className = "matrix-cell matrix-cell--header";
      rowHeader.textContent = labels[r + 1];
      container.appendChild(rowHeader);

      const rowMax = Math.max(...matrix[r], 1);

      for (let c = 0; c < 4; c++) {
        const val = matrix[r][c];
        const cell = document.createElement("div");
        cell.className = "matrix-cell matrix-cell--data";
        cell.textContent = val;

        const opacity = 0.08 + 0.82 * (val / rowMax);
        if (isXgb) {
          cell.style.background = `rgba(34, 211, 238, ${opacity})`;
          cell.style.setProperty("--cell-glow", "rgba(34, 211, 238, 0.35)");
        } else {
          cell.style.background = `rgba(59, 130, 246, ${opacity})`;
          cell.style.setProperty("--cell-glow", "rgba(59, 130, 246, 0.35)");
        }

        cell.title = `Actual: ${fullLabels[r]}, Predicted: ${fullLabels[c]} (${val} samples)`;
        container.appendChild(cell);
      }
    }
  }

  function initComparisonChart(svm, xgb) {
    const canvasEl = $("comparison-chart");
    if (!canvasEl) return;
    const ctx = canvasEl.getContext("2d");
    if (!ctx) return;

    Chart.defaults.color = "#475569";
    Chart.defaults.font.family = "'Inter', sans-serif";

    comparisonChart = new Chart(ctx, {
      type: "bar",
      data: {
        labels: ["Accuracy", "Precision", "Recall", "F1-Score"],
        datasets: [
          {
            label: "SVM Model (Baseline)",
            data: [svm.accuracy * 100, svm.precision * 100, svm.recall * 100, svm.f1 * 100],
            backgroundColor: "rgba(37, 99, 235, 0.6)",
            borderColor: "rgba(37, 99, 235, 0.95)",
            borderWidth: 1.5,
            borderRadius: 4
          },
          {
            label: "XGBoost Model (Upgraded)",
            data: [xgb.accuracy * 100, xgb.precision * 100, xgb.recall * 100, xgb.f1 * 100],
            backgroundColor: "rgba(15, 118, 110, 0.6)",
            borderColor: "rgba(15, 118, 110, 0.95)",
            borderWidth: 1.5,
            borderRadius: 4
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: "top",
            labels: {
              boxWidth: 12,
              font: { size: 10, weight: "600" }
            }
          },
          tooltip: {
            backgroundColor: "#ffffff",
            titleColor: "#0f172a",
            bodyColor: "#475569",
            borderColor: "#e2e8f0",
            borderWidth: 1,
            callbacks: {
              label: (context) => ` ${context.dataset.label}: ${context.raw.toFixed(1)}%`
            }
          }
        },
        scales: {
          x: {
            grid: { color: "rgba(0, 0, 0, 0.04)" }
          },
          y: {
            beginAtZero: true,
            max: 100,
            grid: { color: "rgba(0, 0, 0, 0.04)" },
            ticks: {
              callback: (value) => value + "%"
            }
          }
        }
      }
    });
  }

  async function loadPerformanceMetrics() {
    try {
      const res = await fetch("/api/metrics");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      const svm = data.svm;
      const xgb = data.xgboost;

      // Render numeric labels
      const renderVal = (id, decimalVal) => {
        const el = $(id);
        if (el) el.textContent = `${(decimalVal * 100).toFixed(1)}%`;
      };

      renderVal("metric-svm-accuracy", svm.accuracy);
      renderVal("metric-svm-precision", svm.precision);
      renderVal("metric-svm-recall", svm.recall);
      renderVal("metric-svm-f1", svm.f1);

      renderVal("metric-xgb-accuracy", xgb.accuracy);
      renderVal("metric-xgb-precision", xgb.precision);
      renderVal("metric-xgb-recall", xgb.recall);
      renderVal("metric-xgb-f1", xgb.f1);

      // Render Charts & Heatmaps
      initComparisonChart(svm, xgb);
      renderHeatmap("svm-heatmap", svm.confusion_matrix, false);
      renderHeatmap("xgb-heatmap", xgb.confusion_matrix, true);

    } catch (err) {
      console.error("Failed to load model evaluation metrics:", err);
    }
  }

  /* ================================================================
     MAIN POLL
     ================================================================ */
  async function fetchStatus() {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const d = await res.json();

      // Connection state
      setConnection(d.connected);

      // 1. Update side-by-side SVM and XGBoost, plus central Fused consensus
      if (d.svm) {
        updateModelCard("svm", d.svm);
        updateModelStress("svm", d.svm.stress_level);
      }
      if (d.xgboost) {
        updateModelCard("xgb", d.xgboost);
        updateModelStress("xgb", d.xgboost.stress_level);
      }
      if (d.fused) {
        updateModelCard("fused", d.fused);
        updateModelStress("fused", d.fused.stress_level);

        // Update Consensus Description
        const desc = $("fused-status-desc");
        if (desc) {
          if (d.fused.emotion === "Relax") {
            desc.textContent = "Multi-model consensus indicates a calm, relaxed state with prominent alpha activity.";
          } else if (d.fused.emotion === "Stress") {
            desc.textContent = "Decision fusion reports elevated cognitive load and beta power, indicating active stress response.";
          } else if (d.fused.emotion === "Happy") {
            desc.textContent = "Synchronized models show positive cognitive valence and balanced arousal parameters.";
          } else if (d.fused.emotion === "Sad") {
            desc.textContent = "Decision networks highlight lower cognitive arousal and elevated slow-wave indicators.";
          } else {
            desc.textContent = "Consensus prediction models are actively processing real-time telemetry...";
          }
        }
      }

      // 2. Stream details
      if (dom.streamName) dom.streamName.textContent     = d.stream_info.stream_name;
      if (dom.samplingRate) dom.samplingRate.textContent    = `${d.stream_info.sampling_rate} Hz`;
      if (dom.activeChannels) dom.activeChannels.textContent  = `${d.stream_info.active_channels} Channels`;
      if (dom.bufferStatus) dom.bufferStatus.textContent    = d.stream_info.buffer_status;

      // 3. Stress Meter gauge
      updateStressGauge(d.stress_level, d.stress_label);

      // 4. Band powers
      updateBandPower(d.band_power);
      if (dom.ratioTB) dom.ratioTB.textContent = d.ratios.theta_beta;
      if (dom.ratioAB) dom.ratioAB.textContent = d.ratios.alpha_beta;

      // 5. Scientific EEG Evidence List & Localized Chips
      updateScientificEvidence(d.evidence);
      if (d.evidence && d.evidence.metrics && d.evidence.metrics.length >= 3) {
        const alphaStatus = d.evidence.metrics[0].status;
        const betaStatus  = d.evidence.metrics[1].status;
        const ratioStatus = d.evidence.metrics[2].status;
        
        updateLocalChips("svm", alphaStatus, betaStatus, ratioStatus);
        updateLocalChips("xgb", alphaStatus, betaStatus, ratioStatus);
        updateLocalChips("fused", alphaStatus, betaStatus, ratioStatus);
      }

      // 6. Stats & history
      renderHistory(d.history);
      updateStats(d.stats);

      // 7. Live EEG data
      if (d.eeg_data && d.eeg_data.length) {
        const numCh = d.eeg_data.length;
        if (displayBuffers.length !== numCh) {
          displayBuffers = Array.from({ length: numCh }, () => new Array(DISPLAY_LIMIT).fill(0));
          incomingBuffers = Array.from({ length: numCh }, () => []);
        }
        for (let ch = 0; ch < numCh; ch++) {
          incomingBuffers[ch].push(...d.eeg_data[ch]);
        }
        if (dom.waveformChannels) dom.waveformChannels.textContent = `${numCh} Nodes`;
      }

      // 8. Footer indicators
      if (dom.flaskDot) dom.flaskDot.className = "footer-dot active";
      if (dom.flaskStatus) dom.flaskStatus.textContent = "Running";
      if (dom.modelDot) dom.modelDot.className = d.model_loaded ? "footer-dot active" : "footer-dot inactive";
      if (dom.modelStatus) dom.modelStatus.textContent = d.model_loaded ? "Loaded" : "Not Loaded";

    } catch (err) {
      setConnection(false);
      if (dom.flaskDot) dom.flaskDot.className = "footer-dot inactive";
      if (dom.flaskStatus) dom.flaskStatus.textContent = "Offline";
      console.error("Dashboard poll error:", err);
    }
  }

  /* ================================================================
     BOOTSTRAP
     ================================================================ */
  spawnParticles();
  tickClock();
  setInterval(tickClock, 1000);
  
  // Set up canvas initially
  resizeCanvas();

  // Load static metrics once, then start polling status
  loadPerformanceMetrics();
  fetchStatus();
  setInterval(fetchStatus, 2000);
  
  animateWaveform();

})();
