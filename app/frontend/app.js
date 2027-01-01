const state = {
  apiKey: sessionStorage.getItem("sentinelrx_api_key") || "",
  models: [],
  perDrug: [],
  reliability: null,
  explainability: null,
  cells: [],
  compounds: [],
  lastPassport: null,
  concordanceSamples: [],
  lastConcordance: null,
  lastPatientProfile: null,
  validationSuite: null,
  filmMolecule: null,
  ptMode: "text",
  concMode: "text",
  ptPdfBase64: null,
  concPdfBase64: null,
  molCache: new Map(),
};

const VIEW_META = {
  benchmark: [
    "Model benchmark",
    "Five-fold leave-cell-line-out validation and untouched CTRPv2 generalization on lung cell lines",
  ],
  reliability: [
    "Reliability and OOD",
    "Calibrated aleatoric and epistemic uncertainty paired with PCA and Tanimoto domain checks",
  ],
  explainability: [
    "Explainability",
    "Model-associated molecular features, Reactome pathways, and cross-run stability",
  ],
  patient: [
    "Patient profile · Module A",
    "Standardized patient/sample molecular schemas, HGNC resolution, variant preservation, and missing-vs-negative audit",
  ],
  passport: [
    "Evidence passport",
    "Inspectable cell-line × 3D compound assessment with fail-closed security and OOD abstention",
  ],
  concordance: [
    "Drug concordance",
    "Prescribed-drug molecular evidence, Reactome pathways, 3D compound structure, and experimental-to-patient gap analysis",
  ],
  security: [
    "Security and audit",
    "Cryptographic manifest verification, verified unit test suites, and hash-chained audit trail",
  ],
};

function esc(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtVal(val, digits = 4) {
  if (val === null || val === undefined || val === "") {
    return "n/a";
  }
  const n = Number(val);
  return Number.isFinite(n) ? n.toFixed(digits) : String(val);
}

async function apiFetch(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (state.apiKey) {
    headers["X-API-Key"] = state.apiKey;
  }
  const resp = await fetch(path, { ...options, headers });
  if (!resp.ok) {
    const body = await resp.text();
    throw new Error(`${resp.status}: ${body}`);
  }
  const ct = resp.headers.get("content-type") || "";
  return ct.includes("application/json") ? resp.json() : resp.text();
}

/* ---------- Motion & Scroll Choreography ---------- */
let revealObserver = null;

function setupRevealObserver() {
  if (revealObserver) {
    revealObserver.disconnect();
  }
  const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const targets = document.querySelectorAll(".view.active .card, .view.active .stat-card, .view.active .philosophy-band, .view.active .editorial-spotlight");

  targets.forEach((el, idx) => {
    el.classList.add("reveal-block");
    el.style.setProperty("--reveal-delay", `${Math.min(idx % 5, 4) * 35}ms`);
    const rect = el.getBoundingClientRect();
    if (prefersReduced || (rect.height > 0 && rect.top < window.innerHeight + 60 && rect.bottom > -40)) {
      el.classList.add("is-visible");
      el.querySelectorAll(".chart-host").forEach((ch) => ch.classList.add("is-drawn"));
      el.querySelectorAll("[data-count-target]").forEach((numEl) => animateCountOnce(numEl));
    }
  });

  if (prefersReduced || !("IntersectionObserver" in window)) {
    targets.forEach((el) => el.classList.add("is-visible"));
    document.querySelectorAll(".chart-host").forEach((el) => el.classList.add("is-drawn"));
    return;
  }

  // Bi-directional scroll observer: cards shrink softly outside viewport and expand smoothly back to position on scroll up/down
  revealObserver = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          entry.target.querySelectorAll(".chart-host").forEach((ch) => ch.classList.add("is-drawn"));
          entry.target.querySelectorAll("[data-count-target]").forEach((numEl) => animateCountOnce(numEl));
        } else {
          entry.target.classList.remove("is-visible");
        }
      });
    },
    { threshold: 0.04, rootMargin: "20px 0px 20px 0px" }
  );

  targets.forEach((el) => revealObserver.observe(el));
}

function animateCountOnce(el) {
  if (el.dataset.counted === "1") return;
  el.dataset.counted = "1";
  const target = Number(el.dataset.countTarget);
  const decimals = Number(el.dataset.countDecimals || 0);
  const prefix = el.dataset.countPrefix || "";
  const suffix = el.dataset.countSuffix || "";
  if (!Number.isFinite(target)) return;

  const duration = 520;
  const start = performance.now();
  const step = (now) => {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    const val = target * eased;
    const formatted = decimals > 0 ? val.toFixed(decimals) : Math.round(val).toLocaleString();
    el.textContent = `${prefix}${formatted}${suffix}`;
    if (t < 1) {
      requestAnimationFrame(step);
    } else {
      const finalFmt = decimals > 0 ? target.toFixed(decimals) : target.toLocaleString();
      el.textContent = `${prefix}${finalFmt}${suffix}`;
    }
  };
  requestAnimationFrame(step);
}

function setupScrollTelemetry() {
  const bar = document.getElementById("scroll-progress");
  const topbar = document.getElementById("topbar");
  const heroCard = document.getElementById("hero-film-section");
  const geoStar = document.getElementById("geo-star-motif");
  const glideTrack = document.getElementById("philosophy-glide-track");
  const floatingCta = document.getElementById("floating-cta-btn");
  let ticking = false;

  const update = () => {
    ticking = false;
    const doc = document.documentElement;
    const sy = window.scrollY;
    const maxScroll = Math.max(1, doc.scrollHeight - window.innerHeight);
    const ratio = Math.min(1, Math.max(0, sy / maxScroll));
    if (bar) {
      bar.style.transform = `scaleX(${ratio.toFixed(4)})`;
    }
    if (topbar) {
      topbar.classList.toggle("is-scrolled", sy > 42);
    }
    if (floatingCta) {
      const nearBottom = sy + window.innerHeight > doc.scrollHeight - 240;
      floatingCta.classList.toggle("is-visible", sy > 260 && !nearBottom);
    }
    if (heroCard && !heroCard.classList.contains("is-collapsed")) {
      const heroRatio = Math.min(1, Math.max(0, sy / 540));
      const scale = 1 - heroRatio * 0.14;
      const rad = Math.round(heroRatio * 28);
      heroCard.style.transform = `scale(${scale.toFixed(4)})`;
      heroCard.style.borderRadius = `${rad}px`;
      heroCard.style.boxShadow = heroRatio > 0.02 ? `0 28px 72px rgba(10, 18, 16, ${(heroRatio * 0.24).toFixed(3)})` : "none";
    } else if (heroCard) {
      heroCard.style.transform = "none";
      heroCard.style.borderRadius = "0px";
      heroCard.style.boxShadow = "none";
    }
    if (geoStar) {
      geoStar.style.transform = `rotate(${(ratio * 420).toFixed(1)}deg)`;
    }
    if (glideTrack) {
      const rect = glideTrack.getBoundingClientRect();
      const viewCenter = window.innerHeight * 0.5;
      const norm = Math.max(-1, Math.min(1, (rect.top - viewCenter) / window.innerHeight));
      glideTrack.style.transform = `translate3d(${(-norm * 12).toFixed(1)}px, 0, 0)`;
    }
  };

  window.addEventListener(
    "scroll",
    () => {
      if (!ticking) {
        ticking = true;
        requestAnimationFrame(update);
      }
    },
    { passive: true }
  );
  update();
}

function setupScrollytelling() {
  const railBtns = document.querySelectorAll("#scrolly-rail .rail-step");
  const steps = document.querySelectorAll(".scrolly-steps .story-step");
  if (!railBtns.length || !steps.length) return;
  let lastActiveStep = 0;
  const scrollStages = [
    { pose: "sweep", label: "Stage 01 · Datasets & Quarantine" },
    { pose: "inspect", label: "Stage 02 · Multi-Modal Encoders" },
    { pose: "point", label: "Stage 03 · 9-Model AUC Benchmark" },
    { pose: "balance", label: "Stage 04 · Reactome & IG Drivers" },
    { pose: "shield", label: "Stage 05 · OOD Gate & Passport" },
  ];

  const activateStep = (idx, notify = false) => {
    railBtns.forEach((b) => b.classList.toggle("active", Number(b.dataset.step) === idx));
    steps.forEach((s) => s.classList.toggle("is-active", Number(s.dataset.step) === idx));
    if (notify && idx !== lastActiveStep) {
      lastActiveStep = idx;
      const st = scrollStages[idx];
      if (st) {
        triggerSystemEvent({
          kind: "scroll",
          pose: st.pose,
          label: st.label,
          detail: "Scroll-synced pipeline inspection",
          color: "#14b8a6",
          durationMs: 2200,
        });
      }
    }
  };

  railBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.step);
      activateStep(idx, true);
      const target = document.querySelector(`.story-step[data-step="${idx}"]`);
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    });
  });

  if ("IntersectionObserver" in window) {
    let primed = false;
    const stepObs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            activateStep(Number(entry.target.dataset.step), primed);
          }
        });
        primed = true;
      },
      { threshold: 0.45, rootMargin: "-15% 0px -30% 0px" }
    );
    steps.forEach((s) => stepObs.observe(s));
  }
}

function setActiveView(viewId) {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewId);
  });
  document.querySelectorAll(".drawer-nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.drawerView === viewId);
  });
  document.querySelectorAll(".view").forEach((el) => {
    const isMatch = el.id === `view-${viewId}`;
    el.classList.toggle("active", isMatch);
    el.classList.remove("is-entering");
    if (isMatch) {
      void el.offsetWidth;
      el.classList.add("is-entering");
    }
  });
  const [title, sub] = VIEW_META[viewId] || ["SentinelRX", ""];
  document.getElementById("page-title").textContent = title;
  document.getElementById("page-subtitle").textContent = sub;
  const viewReactions = {
    benchmark: { pose: "point", label: "Reviewing 9-model benchmark", chapter: 2, color: "#14b8a6" },
    reliability: { pose: "balance", label: "Checking OOD & 90% coverage", chapter: 4, color: "#38bdf8" },
    explainability: { pose: "inspect", label: "Tracing SHAP & Reactome", chapter: 3, color: "#14b8a6" },
    patient: { pose: "inspect", label: "Validating Patient Schema (Module A)", chapter: 1, color: "#38bdf8" },
    passport: { pose: "shield", label: "Ready to score cell × 3D compound", chapter: 4, color: "#14b8a6" },
    concordance: { pose: "balance", label: "Comparing drug & molecular evidence", chapter: 3, color: "#14b8a6" },
    security: { pose: "shield", label: "Inspecting SHA-256 & audit log", chapter: 4, color: "#22c55e" },
  };
  const rx = viewReactions[viewId];
  if (rx) {
    triggerSystemEvent({ kind: "nav", pose: rx.pose, label: rx.label, color: rx.color, chapter: rx.chapter, durationMs: 2600 });
  }
  requestAnimationFrame(() => setupRevealObserver());
}

/* ---------- Live Articulated Stick Researcher & Telemetry Bus ---------- */
const operatorState = {
  xFrac: 0.86,
  targetXFrac: 0.86,
  mouseX: null,
  mouseY: null,
  activeEvent: null,
  clickBoostUntil: 0,
};

function triggerSystemEvent({ kind = "info", pose = "inspect", label = "Monitoring", detail = "", color = "#14b8a6", chapter = null, durationMs = 3400 }) {
  const now = performance.now();
  operatorState.activeEvent = {
    kind,
    pose,
    label,
    detail,
    color,
    startedAt: now,
    until: now + durationMs,
  };
  const hudLabel = document.getElementById("stick-hud-label");
  if (hudLabel) {
    hudLabel.textContent = label;
    hudLabel.style.color = color === "#ef4444" ? "#fca5a5" : color === "#f59e0b" ? "#fcd34d" : "#94a3b8";
  }
  if (chapter !== null && typeof window.__jumpFilmChapter === "function") {
    window.__jumpFilmChapter(chapter);
  }
}

function drawStickOperator(ctx, opts) {
  const {
    x,
    footY,
    scale = 1,
    t = 0,
    pose = "walk",
    walkDir = 0,
    gazeX = null,
    gazeY = null,
    accent = "#5eead4",
    tag = "",
    tagY = null,
  } = opts;

  ctx.save();
  const s = scale;
  const bounce = pose === "celebrate"
    ? -Math.abs(Math.sin(t * 7)) * 6 * s
    : Math.abs(walkDir) > 0.05
      ? -Math.abs(Math.sin(t * 8)) * 2.5 * s
      : Math.sin(t * 2.4) * 1.2 * s;

  const hipY = footY - 24 * s + bounce;
  const shoulderY = hipY - 22 * s;
  const headY = shoulderY - 11 * s;

  // Ground shadow
  ctx.fillStyle = "rgba(2, 6, 23, 0.55)";
  ctx.beginPath();
  ctx.ellipse(x, footY + 2 * s, 14 * s, 3.2 * s, 0, 0, Math.PI * 2);
  ctx.fill();

  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#f1f5f9";
  ctx.lineWidth = Math.max(1.8, 2.5 * s);

  // Legs
  const stride = Math.abs(walkDir) > 0.05 ? Math.sin(t * 8) * 10 * s : 0;
  const stance = pose === "block" || pose === "shield" ? 9 * s : 6 * s;
  ctx.beginPath();
  ctx.moveTo(x, hipY);
  ctx.lineTo(x - stance * 0.6 + stride * 0.5, hipY + 12 * s);
  ctx.lineTo(x - stance + stride, footY);
  ctx.moveTo(x, hipY);
  ctx.lineTo(x + stance * 0.6 - stride * 0.5, hipY + 12 * s);
  ctx.lineTo(x + stance - stride, footY);
  ctx.stroke();

  // Torso
  ctx.beginPath();
  ctx.moveTo(x, hipY);
  ctx.lineTo(x, shoulderY);
  ctx.stroke();

  // Arms by pose
  let lElbowX = x - 9 * s;
  let lElbowY = shoulderY + 8 * s;
  let lHandX = x - 14 * s;
  let lHandY = shoulderY + 15 * s;

  let rElbowX = x + 9 * s;
  let rElbowY = shoulderY + 8 * s;
  let rHandX = x + 15 * s;
  let rHandY = shoulderY + 14 * s;

  if (pose === "walk") {
    const sw = Math.sin(t * 8) * 8 * s;
    lHandX = x - 10 * s - sw;
    rHandX = x + 10 * s + sw;
  } else if (pose === "wave") {
    lHandX = x - 12 * s;
    lHandY = shoulderY + 15 * s;
    rElbowX = x + 11 * s;
    rElbowY = shoulderY - 3 * s;
    rHandX = x + 17 * s + Math.sin(t * 10) * 5 * s;
    rHandY = shoulderY - 14 * s;
  } else if (pose === "point") {
    rElbowX = x - 10 * s;
    rElbowY = shoulderY + 2 * s;
    rHandX = x - 22 * s;
    rHandY = shoulderY - 3 * s;
    lElbowX = x + 8 * s;
    lElbowY = shoulderY + 7 * s;
    lHandX = x + 11 * s;
    lHandY = shoulderY + 13 * s;
  } else if (pose === "inspect") {
    lElbowX = x - 10 * s;
    lElbowY = shoulderY + 5 * s;
    lHandX = x - 15 * s;
    lHandY = shoulderY - 1 * s;
    rElbowX = x + 8 * s;
    rElbowY = shoulderY + 8 * s;
    rHandX = x + 4 * s;
    rHandY = shoulderY + 12 * s;
  } else if (pose === "sweep") {
    const sw = Math.sin(t * 6) * 8 * s;
    lElbowX = x - 11 * s;
    lElbowY = shoulderY + 4 * s;
    lHandX = x - 20 * s + sw;
    lHandY = shoulderY + 11 * s;
    rElbowX = x + 9 * s;
    rElbowY = shoulderY + 6 * s;
    rHandX = x + 14 * s;
    rHandY = shoulderY + 12 * s;
  } else if (pose === "balance") {
    const tilt = Math.sin(t * 2.8) * 3 * s;
    lElbowX = x - 11 * s;
    lElbowY = shoulderY + 1 * s + tilt;
    lHandX = x - 20 * s;
    lHandY = shoulderY - 2 * s + tilt;
    rElbowX = x + 11 * s;
    rElbowY = shoulderY + 1 * s - tilt;
    rHandX = x + 20 * s;
    rHandY = shoulderY - 2 * s - tilt;
  } else if (pose === "shield" || pose === "block") {
    lElbowX = x - 11 * s;
    lElbowY = shoulderY + 2 * s;
    lHandX = x - 17 * s;
    lHandY = shoulderY - 2 * s;
    rElbowX = x + 9 * s;
    rElbowY = shoulderY + 6 * s;
    rHandX = x + 13 * s;
    rHandY = shoulderY + 12 * s;
  } else if (pose === "celebrate") {
    lElbowX = x - 10 * s;
    lElbowY = shoulderY - 4 * s;
    lHandX = x - 15 * s;
    lHandY = shoulderY - 15 * s;
    rElbowX = x + 10 * s;
    rElbowY = shoulderY - 4 * s;
    rHandX = x + 15 * s;
    rHandY = shoulderY - 15 * s;
  }

  ctx.beginPath();
  ctx.moveTo(x, shoulderY + 2 * s);
  ctx.lineTo(lElbowX, lElbowY);
  ctx.lineTo(lHandX, lHandY);
  ctx.moveTo(x, shoulderY + 2 * s);
  ctx.lineTo(rElbowX, rElbowY);
  ctx.lineTo(rHandX, rHandY);
  ctx.stroke();

  // Head + directional visor gaze
  ctx.fillStyle = "#0f172a";
  ctx.beginPath();
  ctx.arc(x, headY, 8 * s, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  let dx = 0;
  let dy = 0;
  if (gazeX !== null && gazeY !== null) {
    const ang = Math.atan2(gazeY - headY, gazeX - x);
    dx = Math.cos(ang) * 2.5 * s;
    dy = Math.sin(ang) * 1.8 * s;
  }
  ctx.fillStyle = accent;
  ctx.beginPath();
  ctx.arc(x - 2.3 * s + dx, headY - 0.5 * s + dy, 1.3 * s, 0, Math.PI * 2);
  ctx.arc(x + 2.3 * s + dx, headY - 0.5 * s + dy, 1.3 * s, 0, Math.PI * 2);
  ctx.fill();

  // Props matching system behavior
  if (pose === "inspect") {
    ctx.strokeStyle = accent;
    ctx.lineWidth = Math.max(1.4, 1.8 * s);
    ctx.beginPath();
    ctx.arc(lHandX - 3 * s, lHandY - 3 * s, 5.5 * s, 0, Math.PI * 2);
    ctx.stroke();
  } else if (pose === "point") {
    ctx.strokeStyle = accent;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(rHandX, rHandY);
    ctx.lineTo(rHandX - 24 * s, rHandY - 6 * s);
    ctx.stroke();
    ctx.setLineDash([]);
  } else if (pose === "shield" || pose === "block") {
    const sx = lHandX - 4 * s;
    const sy = lHandY + 2 * s;
    ctx.fillStyle = pose === "block" ? "rgba(239, 68, 68, 0.24)" : "rgba(20, 184, 166, 0.22)";
    ctx.strokeStyle = pose === "block" ? "#f87171" : "#5eead4";
    ctx.lineWidth = Math.max(1.6, 2 * s);
    ctx.beginPath();
    ctx.moveTo(sx, sy - 11 * s);
    ctx.lineTo(sx + 9 * s, sy - 6 * s);
    ctx.lineTo(sx + 8 * s, sy + 5 * s);
    ctx.lineTo(sx, sy + 11 * s);
    ctx.lineTo(sx - 8 * s, sy + 5 * s);
    ctx.lineTo(sx - 9 * s, sy - 6 * s);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  // Context status label above stick researcher
  if (tag) {
    ctx.font = `500 ${Math.round(10 * Math.max(0.9, s))}px "IBM Plex Mono", monospace`;
    const tw = ctx.measureText(tag).width + 12;
    const tx = Math.max(10, Math.min(ctx.canvas.width / (window.devicePixelRatio || 1) - tw - 10, x - tw / 2));
    const ty = tagY !== null ? tagY : Math.max(8, headY - 29 * s);
    if (tagY !== null && ty + 18 < headY - 12 * s) {
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(x, ty + 18);
      ctx.lineTo(x, headY - 12 * s);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.beginPath();
    ctx.roundRect(tx, ty, tw, 18, 5);
    ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
    ctx.fill();
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = "#e2e8f0";
    ctx.fillText(tag, tx + 6, ty + 12.5);
  }

  ctx.restore();
}

function initMiniStickHud() {
  const canvas = document.getElementById("stick-hud-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  const renderMini = (now) => {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(160, Math.floor(rect.width));
    const h = Math.max(60, Math.floor(rect.height));
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, w, h);

    // Horizon line
    ctx.strokeStyle = "rgba(148, 163, 184, 0.2)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(8, h - 10);
    ctx.lineTo(w - 8, h - 10);
    ctx.stroke();

    const t = now / 1000;
    const ev = operatorState.activeEvent && now < operatorState.activeEvent.until
      ? operatorState.activeEvent
      : null;

    const pose = ev ? ev.pose : "inspect";
    const accent = ev ? ev.color : "#14b8a6";

    // Live data pulse waveform on right side of mini HUD
    ctx.beginPath();
    for (let i = 0; i <= 26; i++) {
      const px = 68 + (i / 26) * (w - 82);
      const amp = ev?.kind === "blocked"
        ? Math.sin(i * 1.4 + t * 14) * 9
        : Math.sin(i * 0.55 + t * 3.5) * 7;
      const py = h * 0.44 + amp;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = accent;
    ctx.lineWidth = 1.6;
    ctx.stroke();

    // Animated mini packet heading toward stick figure on block/predict
    if (ev && (ev.kind === "blocked" || ev.kind === "predict" || ev.kind === "abstain")) {
      const prog = ((now - ev.startedAt) % 1400) / 1400;
      const px = w - 16 - prog * (w - 72);
      ctx.fillStyle = ev.kind === "predict" ? "#22c55e" : ev.kind === "abstain" ? "#f59e0b" : "#ef4444";
      ctx.beginPath();
      ctx.arc(px, h * 0.48, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }

    drawStickOperator(ctx, {
      x: 34,
      footY: h - 11,
      scale: 0.72,
      t,
      pose,
      accent,
    });
    requestAnimationFrame(renderMini);
  };

  requestAnimationFrame(renderMini);
}

/* ---------- Live RDKit 3D Conformer Renderer & Interactive Animators ---------- */
const ELEMENT_PALETTE = {
  C: { core: "#64748b", hi: "#94a3b8", text: "#e2e8f0", r: 4.6, showLabel: false },
  N: { core: "#0284c7", hi: "#7dd3fc", text: "#f0f9ff", r: 6.4, showLabel: true },
  O: { core: "#dc2626", hi: "#fca5a5", text: "#fef2f2", r: 6.4, showLabel: true },
  S: { core: "#ca8a04", hi: "#fde047", text: "#fefce8", r: 7.4, showLabel: true },
  F: { core: "#16a34a", hi: "#86efac", text: "#f0fdf4", r: 6.0, showLabel: true },
  Cl: { core: "#0d9488", hi: "#5eead4", text: "#f0fdfa", r: 7.2, showLabel: true },
  Br: { core: "#9a3412", hi: "#fdba74", text: "#fff7ed", r: 7.8, showLabel: true },
  P: { core: "#ea580c", hi: "#fdba74", text: "#fff7ed", r: 7.2, showLabel: true },
};

async function fetchMolecule3D({ smiles = null, drugName = null }) {
  const cleanSmi = smiles ? String(smiles).trim() : "";
  const cleanName = drugName ? String(drugName).trim() : "";
  const cacheKey = cleanSmi ? `smi:${cleanSmi}` : `name:${cleanName.toLowerCase()}`;
  if (!cleanSmi && !cleanName) return { valid: false, error: "Empty compound query." };
  if (state.molCache.has(cacheKey)) return state.molCache.get(cacheKey);
  try {
    const qs = cleanSmi
      ? `smiles=${encodeURIComponent(cleanSmi)}`
      : `drug_name=${encodeURIComponent(cleanName)}`;
    const data = await apiFetch(`/v1/chemistry/molecule?${qs}`);
    state.molCache.set(cacheKey, data);
    return data;
  } catch (err) {
    return { valid: false, error: err.message };
  }
}

function projectAndDraw3DMolecule(ctx, mol, opts = {}) {
  const {
    cx,
    cy,
    radius,
    rotY = 0,
    rotX = 0.42,
    nowSec = 0,
    showHud = true,
  } = opts;

  if (!mol || !mol.valid || !mol.atoms || !mol.atoms.length) return;

  const cosY = Math.cos(rotY);
  const sinY = Math.sin(rotY);
  const cosX = Math.cos(rotX);
  const sinX = Math.sin(rotX);
  const focal = 3.2;

  const proj = mol.atoms.map((a) => {
    const ax = a.x || 0;
    const ay = a.y || 0;
    const az = a.z || 0;
    // Rotate around Y then X
    const x1 = ax * cosY + az * sinY;
    const z1 = -ax * sinY + az * cosY;
    const y2 = ay * cosX - z1 * sinX;
    const z2 = ay * sinX + z1 * cosX;
    const depth = Math.max(0.45, focal / (focal - z2 * 0.95));
    return {
      ...a,
      sx: cx + x1 * radius * depth,
      sy: cy + y2 * radius * depth,
      pz: z2,
      scale: depth,
    };
  });

  // Subtle spatial orbit ellipses behind molecule
  ctx.save();
  ctx.strokeStyle = "rgba(94, 234, 212, 0.08)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.ellipse(cx, cy, radius * 1.12, radius * 0.36, 0.14, 0, Math.PI * 2);
  ctx.stroke();

  // Sort bonds back-to-front by midpoint rotated z
  const sortedBonds = (mol.bonds || [])
    .map((b, idx) => {
      const p1 = proj[b.begin];
      const p2 = proj[b.end];
      if (!p1 || !p2) return null;
      return { ...b, idx, p1, p2, midZ: 0.5 * (p1.pz + p2.pz) };
    })
    .filter(Boolean)
    .sort((a, b) => a.midZ - b.midZ);

  sortedBonds.forEach((b) => {
    const { p1, p2, midZ, order, aromatic, idx } = b;
    const depthAlpha = Math.max(0.28, Math.min(0.95, 0.62 + midZ * 0.32));
    const dx = p2.sx - p1.sx;
    const dy = p2.sy - p1.sy;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    const lw = (2.1 + Math.max(0, midZ) * 0.9);

    ctx.lineCap = "round";
    if (order >= 2 && !aromatic) {
      const off = order >= 3 ? 2.8 : 2.2;
      ctx.strokeStyle = `rgba(148, 163, 184, ${depthAlpha.toFixed(2)})`;
      ctx.lineWidth = Math.max(1.4, lw * 0.72);
      ctx.beginPath();
      ctx.moveTo(p1.sx + nx * off, p1.sy + ny * off);
      ctx.lineTo(p2.sx + nx * off, p2.sy + ny * off);
      ctx.moveTo(p1.sx - nx * off, p1.sy - ny * off);
      ctx.lineTo(p2.sx - nx * off, p2.sy - ny * off);
      ctx.stroke();
      if (order >= 3) {
        ctx.beginPath();
        ctx.moveTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
        ctx.stroke();
      }
    } else {
      ctx.strokeStyle = aromatic
        ? `rgba(45, 212, 191, ${(depthAlpha * 0.88).toFixed(2)})`
        : `rgba(148, 163, 184, ${depthAlpha.toFixed(2)})`;
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(p1.sx, p1.sy);
      ctx.lineTo(p2.sx, p2.sy);
      ctx.stroke();

      if (aromatic) {
        ctx.save();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = `rgba(94, 234, 212, ${(depthAlpha * 0.55).toFixed(2)})`;
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(p1.sx + nx * 2.2, p1.sy + ny * 2.2);
        ctx.lineTo(p2.sx + nx * 2.2, p2.sy + ny * 2.2);
        ctx.stroke();
        ctx.restore();
      }
    }

    // Animated traveling pharmacophore electron pulse along selected bonds
    if (idx % 3 === 0 || aromatic) {
      const pulseT = (nowSec * 0.65 + idx * 0.19) % 1;
      const px = p1.sx + dx * pulseT;
      const py = p1.sy + dy * pulseT;
      ctx.fillStyle = aromatic
        ? `rgba(94, 234, 212, ${(0.55 * depthAlpha).toFixed(2)})`
        : `rgba(56, 189, 248, ${(0.45 * depthAlpha).toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(px, py, 1.65 * Math.min(p1.scale, 1.3), 0, Math.PI * 2);
      ctx.fill();
    }
  });

  // Sort atoms back-to-front by z-depth for authentic 3D occlusion
  const sortedAtoms = [...proj].sort((a, b) => a.pz - b.pz);
  const sparseCarbonLabels = proj.length <= 10;

  sortedAtoms.forEach((a) => {
    const pal = ELEMENT_PALETTE[a.symbol] || { core: "#8b5cf6", hi: "#ddd6fe", text: "#faf5ff", r: 6.2, showLabel: true };
    const r = pal.r * Math.min(1.38, Math.max(0.68, a.scale * 0.92));
    const depthFade = Math.max(0.45, Math.min(1, 0.72 + a.pz * 0.28));

    ctx.globalAlpha = depthFade;
    const grad = ctx.createRadialGradient(a.sx - r * 0.35, a.sy - r * 0.35, r * 0.12, a.sx, a.sy, r);
    grad.addColorStop(0, pal.hi);
    grad.addColorStop(0.55, pal.core);
    grad.addColorStop(1, "#0f172a");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(a.sx, a.sy, r, 0, Math.PI * 2);
    ctx.fill();

    if (pal.showLabel || sparseCarbonLabels) {
      ctx.font = `600 ${Math.max(8, Math.round(r * 1.15))}px "IBM Plex Mono", monospace`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillStyle = pal.text;
      ctx.fillText(a.symbol, a.sx, a.sy + 0.5);
    }
  });
  ctx.globalAlpha = 1;
  ctx.textAlign = "start";
  ctx.textBaseline = "alphabetic";

  if (showHud) {
    const yawDeg = Math.round(((rotY * 180) / Math.PI) % 360);
    const pitchDeg = Math.round(((rotX * 180) / Math.PI) % 360);
    ctx.fillStyle = "rgba(148, 163, 184, 0.72)";
    ctx.font = '400 10px "IBM Plex Mono", monospace';
    ctx.fillText(
      `${mol.is_3d ? "ETKDGv3 3D" : "2D"} · yaw ${yawDeg}° · pitch ${pitchDeg}° · drag to rotate`,
      12,
      ctx.canvas.height / (window.devicePixelRatio || 1) - 10
    );
  }
  ctx.restore();
}

class Molecule3DAnimator {
  constructor({ canvasId, metaId, titleId, badgeId, spinBtnId, resetBtnId }) {
    this.canvas = document.getElementById(canvasId);
    this.metaEl = document.getElementById(metaId);
    this.titleEl = document.getElementById(titleId);
    this.badgeEl = document.getElementById(badgeId);
    this.spinBtn = document.getElementById(spinBtnId);
    this.resetBtn = document.getElementById(resetBtnId);

    this.mol = null;
    this.error = null;
    this.spinning = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.rotY = 0.55;
    this.rotX = 0.42;
    this.velY = 0;
    this.velX = 0;
    this.dragging = false;
    this.lastX = 0;
    this.lastY = 0;
    this.lastTs = performance.now();
    this.reqToken = 0;

    if (this.canvas) {
      this._bindEvents();
      requestAnimationFrame((ts) => this._loop(ts));
    }
  }

  _bindEvents() {
    this.canvas.addEventListener("pointerdown", (e) => {
      this.dragging = true;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.velX = 0;
      this.velY = 0;
      this.canvas.setPointerCapture?.(e.pointerId);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.dragging) return;
      const dx = e.clientX - this.lastX;
      const dy = e.clientY - this.lastY;
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.rotY += dx * 0.012;
      this.rotX = Math.max(-1.45, Math.min(1.45, this.rotX + dy * 0.012));
      this.velY = dx * 0.012;
      this.velX = dy * 0.012;
    });
    const endDrag = () => {
      this.dragging = false;
    };
    this.canvas.addEventListener("pointerup", endDrag);
    this.canvas.addEventListener("pointercancel", endDrag);

    if (this.spinBtn) {
      this.spinBtn.addEventListener("click", () => {
        this.spinning = !this.spinning;
        this.spinBtn.textContent = this.spinning ? "Pause 3D Spin" : "Resume 3D Spin";
      });
    }
    if (this.resetBtn) {
      this.resetBtn.addEventListener("click", () => {
        this.rotY = 0.55;
        this.rotX = 0.42;
        this.velY = 0;
        this.velX = 0;
      });
    }
  }

  async load({ smiles = null, drugName = null, label = null }) {
    if (!this.canvas) return;
    const token = ++this.reqToken;
    if (this.titleEl && label) this.titleEl.textContent = label;
    if (this.badgeEl) {
      this.badgeEl.className = "badge badge-neutral";
      this.badgeEl.textContent = "Computing 3D…";
    }
    const data = await fetchMolecule3D({ smiles, drugName });
    if (token !== this.reqToken) return;
    if (data && data.valid) {
      this.mol = data;
      this.error = null;
      if (this.titleEl) {
        this.titleEl.textContent = label || data.drug_name || data.canonical_smiles;
      }
      if (this.badgeEl) {
        this.badgeEl.className = "badge badge-info";
        this.badgeEl.textContent = data.is_3d ? "RDKit 3D Conformer" : "RDKit 2D Fallback";
      }
      if (this.metaEl) {
        this.metaEl.innerHTML = `
          <div class="mol-kv"><span>Formula</span><strong>${esc(data.formula)}</strong></div>
          <div class="mol-kv"><span>Mol Weight</span><strong>${esc(data.molecular_weight)} Da</strong></div>
          <div class="mol-kv"><span>Rings</span><strong>${esc(data.ring_count)}</strong></div>
          <div class="mol-kv"><span>Heavy Atoms</span><strong>${esc(data.heavy_atom_count)}</strong></div>
        `;
      }
    } else {
      this.mol = null;
      this.error = (data && data.error) || "Invalid SMILES / compound";
      if (this.badgeEl) {
        this.badgeEl.className = "badge badge-err";
        this.badgeEl.textContent = "Structure Rejected";
      }
      if (this.metaEl) {
        this.metaEl.innerHTML = `<div class="mol-kv" style="grid-column:span 4"><span>Verification</span><strong style="color:#fca5a5">${esc(this.error)}</strong></div>`;
      }
    }
  }

  _loop(now) {
    const dt = Math.max(0, Math.min(0.1, (now - this.lastTs) / 1000));
    this.lastTs = now;

    if (!this.dragging) {
      if (this.spinning) {
        this.rotY += dt * 0.58;
        this.rotX = 0.36 + Math.sin(now * 0.00055) * 0.16;
      } else if (Math.abs(this.velY) > 1e-4 || Math.abs(this.velX) > 1e-4) {
        this.rotY += this.velY;
        this.rotX = Math.max(-1.45, Math.min(1.45, this.rotX + this.velX));
        this.velY *= 0.92;
        this.velX *= 0.92;
      }
    }

    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      const targetW = Math.round(rect.width * dpr);
      const targetH = Math.round(rect.height * dpr);
      if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
        this.canvas.width = targetW;
        this.canvas.height = targetH;
      }
      const ctx = this.canvas.getContext("2d");
      ctx.save();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const w = rect.width;
      const h = rect.height;
      ctx.clearRect(0, 0, w, h);

      if (this.mol) {
        projectAndDraw3DMolecule(ctx, this.mol, {
          cx: w * 0.5,
          cy: h * 0.48,
          radius: Math.min(w, h) * 0.34,
          rotY: this.rotY,
          rotX: this.rotX,
          nowSec: now / 1000,
          showHud: true,
        });
      } else {
        ctx.fillStyle = this.error ? "#fca5a5" : "#94a3b8";
        ctx.font = '400 12px "IBM Plex Mono", monospace';
        ctx.textAlign = "center";
        ctx.fillText(this.error || "Waiting for compound SMILES…", w * 0.5, h * 0.52);
        ctx.textAlign = "start";
      }
      ctx.restore();
    }

    requestAnimationFrame((ts) => this._loop(ts));
  }
}

const moleculeStages = {
  passport: null,
  concordance: null,
  modal: null,
};

function showChartTooltip(html, clientX, clientY) {
  const tip = document.getElementById("chart-tooltip");
  if (!tip) return;
  tip.innerHTML = html;
  tip.classList.add("visible");
  const pad = 16;
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const rect = tip.getBoundingClientRect();
  const left = Math.min(vw - rect.width - pad, Math.max(pad, clientX + 16));
  const top = Math.min(vh - rect.height - pad, Math.max(pad, clientY - rect.height - 12));
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
}

function hideChartTooltip() {
  const tip = document.getElementById("chart-tooltip");
  if (tip) tip.classList.remove("visible");
}

function closeDrugPopupModal() {
  const bd = document.getElementById("drug-modal-backdrop");
  if (bd) {
    bd.classList.remove("open");
    bd.setAttribute("aria-hidden", "true");
  }
}

function openDrugPopupModal({ drugId = "", drugName = "", perfRow = null }) {
  const bd = document.getElementById("drug-modal-backdrop");
  if (!bd) return;
  const comp =
    state.compounds.find((c) => drugId && c.drug_id === drugId) ||
    state.compounds.find((c) => drugName && c.drug_name.toLowerCase() === drugName.toLowerCase());

  const resolvedName = comp?.drug_name || drugName || drugId || "Compound";
  const resolvedId = comp?.drug_id || drugId || "Registry";
  const smi = comp?.canonical_smiles || "";

  document.getElementById("drug-modal-title").textContent = resolvedName;
  document.getElementById("drug-modal-sub").textContent =
    `${resolvedId}${comp?.target ? ` · Target: ${comp.target}` : ""}${comp?.target_pathway ? ` · Pathway: ${comp.target_pathway}` : ""}`;

  const rows = [];
  if (comp?.target_mechanism) {
    rows.push(`<div class="kv-row"><span>Mechanism</span><span class="mono">${esc(comp.target_mechanism)}</span></div>`);
  }
  if (smi) {
    rows.push(`<div class="kv-row"><span>Canonical SMILES</span><span class="mono" style="word-break:break-all">${esc(smi)}</span></div>`);
  }
  if (comp?.inchikey) {
    rows.push(`<div class="kv-row"><span>Verified InChIKey</span><span class="mono">${esc(comp.inchikey)}</span></div>`);
  }
  if (perfRow) {
    rows.push(
      `<div class="kv-row"><span>${esc(perfRow.model)} performance (${esc(perfRow.n_samples)} cells)</span><span class="mono">RMSE ${Number(perfRow.rmse).toFixed(5)} · Pearson ${perfRow.pearson !== "" ? Number(perfRow.pearson).toFixed(4) : "—"}</span></div>`
    );
  }
  document.getElementById("drug-modal-details").innerHTML =
    rows.join("") || `<div class="card-desc">Resolving structure descriptors via RDKit...</div>`;

  bd.dataset.drugId = resolvedId;
  bd.dataset.drugName = resolvedName;
  bd.classList.add("open");
  bd.setAttribute("aria-hidden", "false");

  if (moleculeStages.modal) {
    moleculeStages.modal.load({
      smiles: smi || null,
      drugName: resolvedName,
      label: `${resolvedName} (${resolvedId})`,
    });
  }
}

/* ---------- Header Architecture Explainer Motion Film ---------- */
const FILM_DURATION_SEC = 35.0;
const FILM_CHAPTERS = [
  {
    id: 0,
    badge: "01 · Datasets",
    caption: "Four curated biomedical sources locked with SHA-256 manifests and 14,693 quarantined rows isolated",
  },
  {
    id: 1,
    badge: "02 · Encoders",
    caption: "Leakage-free top-512 RNA expression, top-128 damaging mutations, RDKit 512-bit Morgan fingerprints, and Reactome graphs",
  },
  {
    id: 2,
    badge: "03 · Models & AUC",
    caption: "Nine models predict in-vitro viability AUC (0 = sensitive, 1 = resistant); M4_GaussNNEns leads per-drug signal (+0.1841)",
  },
  {
    id: 3,
    badge: "04 · Pathways",
    caption: "TreeSHAP and Integrated Gradients separate AUC response drivers from uncertainty drivers across Reactome pathways",
  },
  {
    id: 4,
    badge: "05 · Security & PEP",
    caption: "SHA-256 integrity, InChIKey lock, and PCA + Tanimoto OOD gating (78.4% unseen scaffolds flagged) issue or abstain PEPs",
  },
];

function initArchitectureFilm() {
  const canvas = document.getElementById("hero-film-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const playBtn = document.getElementById("film-play-btn");
  const restartBtn = document.getElementById("film-restart-btn");
  const scrubber = document.getElementById("film-scrubber");
  const timeLabel = document.getElementById("film-time");
  const badgeEl = document.getElementById("film-chapter-badge");
  const captionEl = document.getElementById("film-chapter-caption");
  const chapBtns = document.querySelectorAll(".film-chap");
  const toggleBtn = document.getElementById("film-toggle-btn");
  const filmCard = document.getElementById("hero-film-section");
  const exportBtn = document.getElementById("film-export-btn");

  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const film = {
    playing: !reduced,
    t: 0,
    lastTs: performance.now(),
    lastChap: -1,
  };

  const clamp01 = (v) => Math.max(0, Math.min(1, v));
  const ease = (v) => 1 - Math.pow(1 - clamp01(v), 3);

  const fmtTime = (sec) => {
    const s = Math.floor(sec);
    return `00:${String(s).padStart(2, "0")} / 00:${String(Math.floor(FILM_DURATION_SEC)).padStart(2, "0")}`;
  };

  const drawPill = (x, y, w, h, fill, stroke, radius = 8) => {
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, radius);
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  };

  const drawScene0Datasets = (w, h, p, nowSec) => {
    ctx.fillStyle = "#94a3b8";
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText("CHAPTER 01 / DATA INGESTION & QUARANTINE SHIELD", 28, 32);
    ctx.fillStyle = "#f8fafc";
    ctx.font = '500 20px "IBM Plex Sans", sans-serif';
    ctx.fillText("Verified multi-omics & compound screens feed the lung pilot", 28, 58);

    const sources = [
      { name: "GDSC2 Drug Screens", meta: "26,211 clean pairs · 138 cells · 216 drugs", color: "#14b8a6" },
      { name: "DepMap 26Q3 Omics", meta: "19,218 RNA genes · 19,732 damaging muts", color: "#38bdf8" },
      { name: "Reactome Pathways", meta: "157,638 human gene-pathway edges", color: "#cbd5e1" },
      { name: "CTRPv2 External", meta: "46,089 untouched pairs · 24 unseen cells", color: "#f59e0b" },
    ];

    const leftX = 28;
    const cardW = Math.min(340, w * 0.36);
    const cardH = 44;
    const startY = 82;

    sources.forEach((src, i) => {
      const enter = ease((p - i * 0.08) * 3.2);
      const cy = startY + i * 52 + (1 - enter) * 10;
      ctx.save();
      ctx.globalAlpha = enter;
      drawPill(leftX, cy, cardW, cardH, "rgba(30, 41, 59, 0.9)", "rgba(148, 163, 184, 0.25)", 8);
      ctx.fillStyle = src.color;
      ctx.fillRect(leftX + 12, cy + 12, 4, 20);
      ctx.fillStyle = "#f8fafc";
      ctx.font = '500 13px "IBM Plex Sans", sans-serif';
      ctx.fillText(src.name, leftX + 24, cy + 19);
      ctx.fillStyle = "#94a3b8";
      ctx.font = '400 11px "IBM Plex Mono", monospace';
      ctx.fillText(src.meta, leftX + 24, cy + 35);

      const flowX1 = leftX + cardW + 8;
      const flowX2 = w * 0.52;
      const midY = cy + cardH / 2;
      ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(flowX1, midY);
      ctx.lineTo(flowX2, h * 0.52);
      ctx.stroke();

      const dotT = (nowSec * 0.6 + i * 0.22) % 1;
      const dx = flowX1 + (flowX2 - flowX1) * dotT;
      const dy = midY + (h * 0.52 - midY) * dotT;
      ctx.fillStyle = src.color;
      ctx.beginPath();
      ctx.arc(dx, dy, 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    });

    const gateX = w * 0.52;
    const gateW = Math.min(220, w * 0.21);
    drawPill(gateX, h * 0.34, gateW, 96, "rgba(15, 118, 110, 0.16)", "#14b8a6", 10);
    ctx.fillStyle = "#5eead4";
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText("SECURITY SHIELD", gateX + 14, h * 0.34 + 24);
    ctx.fillStyle = "#f8fafc";
    ctx.font = '500 14px "IBM Plex Sans", sans-serif';
    ctx.fillText("SHA-256 + InChIKey Gate", gateX + 14, h * 0.34 + 46);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = '400 11px "IBM Plex Mono", monospace';
    ctx.fillText("16/16 raw files verified", gateX + 14, h * 0.34 + 68);
    ctx.fillText("No leakage before splitting", gateX + 14, h * 0.34 + 84);

    const outX = gateX + gateW + 22;
    const outW = Math.max(150, w - outX - 28);
    drawPill(outX, h * 0.24, outW, 66, "rgba(22, 163, 74, 0.14)", "rgba(34, 197, 94, 0.45)", 9);
    ctx.fillStyle = "#86efac";
    ctx.font = '500 11px "IBM Plex Mono", monospace';
    ctx.fillText("CLEAN COHORT", outX + 12, h * 0.24 + 22);
    ctx.fillStyle = "#f8fafc";
    ctx.font = '500 16px "IBM Plex Mono", monospace';
    ctx.fillText("26,211 pairs", outX + 12, h * 0.24 + 46);

    drawPill(outX, h * 0.54, outW, 66, "rgba(220, 38, 38, 0.14)", "rgba(248, 113, 113, 0.45)", 9);
    ctx.fillStyle = "#fca5a5";
    ctx.font = '500 11px "IBM Plex Mono", monospace';
    ctx.fillText("ISOLATED QUARANTINE", outX + 12, h * 0.54 + 22);
    ctx.fillStyle = "#f8fafc";
    ctx.font = '500 16px "IBM Plex Mono", monospace';
    ctx.fillText("14,693 rows", outX + 12, h * 0.54 + 46);
  };

  const drawScene1Encoders = (w, h, p, nowSec) => {
    ctx.fillStyle = "#94a3b8";
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText("CHAPTER 02 / MULTI-MODAL REPRESENTATION", 28, 32);
    ctx.fillStyle = "#f8fafc";
    ctx.font = '500 20px "IBM Plex Sans", sans-serif';
    ctx.fillText("Cell-line biology + canonical drug chemistry enter unified encoders", 28, 58);

    const colW = (w - 96) / 3;
    const topY = 86;
    const boxH = h - 112;

    // 1. Cell line multi-omics waveform
    drawPill(28, topY, colW, boxH, "rgba(30, 41, 59, 0.86)", "rgba(148, 163, 184, 0.22)", 10);
    ctx.fillStyle = "#38bdf8";
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText("CELL: HCC-827 (LUAD)", 42, topY + 24);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = '400 11px "IBM Plex Mono", monospace';
    ctx.fillText("Top-512 RNA + Top-128 Mut", 42, topY + 42);

    ctx.beginPath();
    for (let i = 0; i <= 40; i++) {
      const rx = 42 + (i / 40) * (colW - 28);
      const amp = Math.sin(i * 0.55 + nowSec * 2.5) * 16 + Math.cos(i * 1.1) * 9;
      const ry = topY + boxH * 0.62 + amp * ease(p * 2.5);
      if (i === 0) ctx.moveTo(rx, ry);
      else ctx.lineTo(rx, ry);
    }
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.stroke();

    // 2. Drug 3D RDKit Conformer & Morgan Fingerprint
    const c2x = 28 + colW + 20;
    drawPill(c2x, topY, colW, boxH, "rgba(30, 41, 59, 0.86)", "rgba(148, 163, 184, 0.22)", 10);
    ctx.fillStyle = "#14b8a6";
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText(
      `DRUG: ${(state.filmMolecule && state.filmMolecule.drug_name) || "Osimertinib"} · 3D + 512b`,
      c2x + 14,
      topY + 24
    );
    ctx.fillStyle = "#cbd5e1";
    ctx.font = '400 11px "IBM Plex Mono", monospace';
    ctx.fillText("RDKit ETKDGv3 3D + InChIKey", c2x + 14, topY + 42);

    const cx = c2x + colW * 0.5;
    const cy = topY + boxH * 0.52;
    if (state.filmMolecule && state.filmMolecule.valid) {
      projectAndDraw3DMolecule(ctx, state.filmMolecule, {
        cx,
        cy,
        radius: Math.min(colW * 0.28, boxH * 0.27),
        rotY: nowSec * 0.72,
        rotX: 0.38 + Math.sin(nowSec * 0.6) * 0.16,
        nowSec,
        showHud: false,
      });
    } else {
      const r = 28;
      const rot = nowSec * 0.45;
      ctx.beginPath();
      for (let k = 0; k < 6; k++) {
        const ang = rot + (k * Math.PI) / 3;
        const px = cx + Math.cos(ang) * r;
        const py = cy + Math.sin(ang) * r;
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.strokeStyle = "#14b8a6";
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    const bits = 24;
    const bw = (colW - 28) / bits;
    for (let b = 0; b < bits; b++) {
      const on = ((b * 7 + Math.floor(nowSec * 2)) % 5) < 2;
      ctx.fillStyle = on ? "#14b8a6" : "rgba(148, 163, 184, 0.2)";
      ctx.fillRect(c2x + 14 + b * bw, topY + boxH - 24, bw - 2, 9);
    }

    // 3. Biological priors & Fusion
    const c3x = c2x + colW + 20;
    drawPill(c3x, topY, colW, boxH, "rgba(15, 118, 110, 0.16)", "#14b8a6", 10);
    ctx.fillStyle = "#5eead4";
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText("PATHWAYS & FUSION", c3x + 14, topY + 24);
    ctx.fillStyle = "#f8fafc";
    ctx.font = '400 12px "IBM Plex Sans", sans-serif';
    ctx.fillText("Strict per-fold fitting", c3x + 14, topY + 46);
    ctx.fillText("• XGB / LightGBM tabular", c3x + 14, topY + 74);
    ctx.fillText("• TGSA / GraphDRP 2D graphs", c3x + 14, topY + 96);
    ctx.fillText("• DrugCell Reactome VNN (64)", c3x + 14, topY + 118);
    ctx.fillText("• M4_GaussNNEns (5 members)", c3x + 14, topY + 140);
  };

  const drawScene2Models = (w, h, p) => {
    ctx.fillStyle = "#94a3b8";
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText("CHAPTER 03 / WHAT THE MODELS PREDICT (AUC) & 9-MODEL BENCHMARK", 28, 32);
    ctx.fillStyle = "#f8fafc";
    ctx.font = '500 20px "IBM Plex Sans", sans-serif';
    ctx.fillText("Per-drug Pearson ranking separates biology from drug-mean baselines", 28, 58);

    // Left: Dose-Response AUC curve
    const leftW = w * 0.36;
    drawPill(28, 82, leftW, h - 104, "rgba(30, 41, 59, 0.86)", "rgba(148, 163, 184, 0.22)", 10);
    ctx.fillStyle = "#5eead4";
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText("PREDICTION TARGET: AUC", 42, 106);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = '400 11px "IBM Plex Sans", sans-serif';
    ctx.fillText("0.00 = sensitive · 1.00 = resistant", 42, 124);

    const gx = 48;
    const gw = leftW - 40;
    const gy = h - 46;
    const gh = Math.max(54, h - 196);
    const drawProg = ease(p * 1.9);

    ctx.beginPath();
    ctx.moveTo(gx, gy);
    for (let i = 0; i <= 40; i++) {
      const u = (i / 40) * drawProg;
      const px = gx + u * gw;
      const py = gy - (1 / (1 + Math.exp(-(u - 0.5) * 8))) * gh;
      ctx.lineTo(px, py);
    }
    ctx.lineTo(gx + drawProg * gw, gy);
    ctx.closePath();
    ctx.fillStyle = "rgba(20, 184, 166, 0.22)";
    ctx.fill();

    ctx.beginPath();
    for (let i = 0; i <= 40; i++) {
      const u = (i / 40) * drawProg;
      const px = gx + u * gw;
      const py = gy - (1 / (1 + Math.exp(-(u - 0.5) * 8))) * gh;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = "#14b8a6";
    ctx.lineWidth = 2.5;
    ctx.stroke();

    // Right: Real benchmark bars
    const rx = 28 + leftW + 18;
    const rw = w - rx - 28;
    drawPill(rx, 82, rw, h - 104, "rgba(30, 41, 59, 0.86)", "rgba(148, 163, 184, 0.22)", 10);
    ctx.fillStyle = "#f8fafc";
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText("CV PER-DRUG MEDIAN PEARSON (HIGHER = STRONGER BIOLOGY)", rx + 16, 106);

    const featured = ["M4_GaussNNEns", "M1_LightGBM", "M3_UNO", "M3_GraphDRP", "M2_TGSA", "M5_DrugCell", "M0_PerDrugMean"];
    const fallbackVals = {
      M4_GaussNNEns: 0.18407,
      M1_LightGBM: 0.1404,
      M3_UNO: 0.1381,
      M3_GraphDRP: 0.0982,
      M2_TGSA: 0.0678,
      M5_DrugCell: 0.0260,
      M0_PerDrugMean: -0.1646,
    };
    const byName = new Map((state.models || []).map((m) => [m.model, Number(m.cv_per_drug_summary?.pearson?.median)]));
    const bars = featured.map((name) => ({
      name,
      val: Number.isFinite(byName.get(name)) ? byName.get(name) : fallbackVals[name],
      highlight: name === "M4_GaussNNEns",
    }));
    const barBaseX = rx + 152;
    const barSpan = Math.max(80, rw - 230);
    const zeroX = barBaseX + barSpan * 0.42;

    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(zeroX, 118);
    ctx.lineTo(zeroX, h - 34);
    ctx.stroke();
    ctx.setLineDash([]);

    bars.forEach((b, idx) => {
      const by = 122 + idx * 24;
      const bProg = ease((p - idx * 0.06) * 2.6);
      const pxLen = (b.val / 0.22) * (barSpan * 0.56) * bProg;
      ctx.fillStyle = b.highlight ? "#5eead4" : "#cbd5e1";
      ctx.font = '400 11px "IBM Plex Mono", monospace';
      ctx.fillText(b.name, rx + 16, by + 11);

      ctx.fillStyle = b.highlight ? "#14b8a6" : b.val >= 0 ? "#64748b" : "#475569";
      const bx = pxLen >= 0 ? zeroX : zeroX + pxLen;
      ctx.fillRect(bx, by + 2, Math.max(2, Math.abs(pxLen)), 12);

      ctx.fillStyle = "#94a3b8";
      ctx.fillText(`${b.val >= 0 ? "+" : ""}${b.val.toFixed(4)}`, pxLen >= 0 ? zeroX + pxLen + 6 : zeroX + 6, by + 11);
    });
  };

  const drawScene3Explainability = (w, h, p) => {
    ctx.fillStyle = "#94a3b8";
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText("CHAPTER 04 / SEPARATE EXPLAINABILITY & REACTOME PATHWAYS", 28, 32);
    ctx.fillStyle = "#f8fafc";
    ctx.font = '500 20px "IBM Plex Sans", sans-serif';
    ctx.fillText("Attributing AUC drivers separately from ensemble uncertainty (non-causal)", 28, 58);

    const halfW = (w - 76) / 2;
    const panels = [
      {
        title: "RESPONSE IG DRIVERS (ACH-000729 × ABT737)",
        color: "#14b8a6",
        items: [
          ["RNA::EGFR (1956)", +0.0139],
          ["RNA::G0S2 (50486)", -0.01068],
          ["RNA::UCHL1 (7345)", +0.01037],
          ["RNA::CXCL5 (6374)", +0.00929],
        ],
      },
      {
        title: "UNCERTAINTY IG DRIVERS + REACTOME MAP",
        color: "#f59e0b",
        items: [
          ["RNA::UCHL1 (7345)", -0.00678],
          ["RNA::EGFR (1956)", -0.00574],
          ["MUT::TP53 (7157)", +0.00504],
          ["Reactome: Signal Transduction", +0.0112],
        ],
      },
    ];

    panels.forEach((panel, pi) => {
      const px = 28 + pi * (halfW + 20);
      drawPill(px, 84, halfW, h - 108, "rgba(30, 41, 59, 0.86)", "rgba(148, 163, 184, 0.22)", 10);
      ctx.fillStyle = panel.color;
      ctx.font = '500 12px "IBM Plex Mono", monospace';
      ctx.fillText(panel.title, px + 16, 108);

      panel.items.forEach(([label, val], idx) => {
        const iy = 128 + idx * 36;
        const prog = ease((p - idx * 0.1) * 2.5);
        ctx.fillStyle = "#e2e8f0";
        ctx.font = '400 12px "IBM Plex Mono", monospace';
        ctx.fillText(label, px + 16, iy);
        const bw = Math.min(halfW - 140, (Math.abs(val) / 0.015) * (halfW - 140)) * prog;
        ctx.fillStyle = val >= 0 ? panel.color : "#64748b";
        ctx.fillRect(px + 16, iy + 8, Math.max(4, bw), 8);
        ctx.fillStyle = "#94a3b8";
        ctx.fillText(`${val >= 0 ? "+" : ""}${val.toFixed(5)}`, px + halfW - 76, iy + 12);
      });
    });
  };

  const drawScene4Security = (w, h, p) => {
    ctx.fillStyle = "#94a3b8";
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText("CHAPTER 05 / CALIBRATION, OOD GATES & PREDICTION EVIDENCE PASSPORT", 28, 32);
    ctx.fillStyle = "#f8fafc";
    ctx.font = '500 18px "IBM Plex Sans", sans-serif';
    ctx.fillText("Fail-closed governance abstains on compound swaps and unseen scaffolds", 28, 56, w - 370);

    const gates = [
      { title: "1. SHA-256 Checksums", detail: "Data & M4 weights verified", pass: true },
      { title: "2. InChIKey Compound Lock", detail: "Rejects swapped SMILES", pass: true },
      { title: "3. PCA + Tanimoto OOD Gate", detail: "78.4% CTRPv2 unseen flagged", pass: true },
    ];
    const gw = (w - 96) / 3;
    gates.forEach((g, i) => {
      const gx = 28 + i * (gw + 20);
      const enter = ease((p - i * 0.12) * 3.0);
      ctx.save();
      ctx.globalAlpha = enter;
      drawPill(gx, 78, gw, 68, "rgba(30, 41, 59, 0.9)", "rgba(20, 184, 166, 0.55)", 10);
      ctx.fillStyle = "#5eead4";
      ctx.font = '500 12px "IBM Plex Mono", monospace';
      ctx.fillText(g.title, gx + 14, 100, gw - 28);
      ctx.fillStyle = "#e2e8f0";
      ctx.font = '400 12px "IBM Plex Sans", sans-serif';
      ctx.fillText(g.detail, gx + 14, 120, gw - 28);
      ctx.fillStyle = "#86efac";
      ctx.font = '500 11px "IBM Plex Mono", monospace';
      ctx.fillText("GATE ACTIVE", gx + 14, 137);
      ctx.restore();
    });

    const outY = 186;
    const outW = (w - 136) / 2;
    drawPill(28, outY, outW, h - outY - 18, "rgba(22, 163, 74, 0.14)", "rgba(34, 197, 94, 0.5)", 10);
    ctx.fillStyle = "#86efac";
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText("IN-DOMAIN VERIFIED QUERY → ISSUED PEP", 44, outY + 24, outW - 28);
    ctx.fillStyle = "#f8fafc";
    ctx.font = '500 13px "IBM Plex Mono", monospace';
    ctx.fillText("Predicted AUC 0.8529 · 90% CI [0.6904, 1.0155]", 44, outY + 48, outW - 28);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = '400 11px "IBM Plex Mono", monospace';
    ctx.fillText("Calibrated coverage: 89.6% · Top-10% MSE drop: 97.9%", 44, outY + 68, outW - 28);

    const rx = 28 + outW + 80;
    drawPill(rx, outY, outW, h - outY - 18, "rgba(220, 38, 38, 0.14)", "rgba(248, 113, 113, 0.5)", 10);
    ctx.fillStyle = "#fca5a5";
    ctx.font = '500 12px "IBM Plex Mono", monospace';
    ctx.fillText("SWAP / NOVEL SCAFFOLD → ABSTAINED PEP", rx + 16, outY + 24, outW - 28);
    ctx.fillStyle = "#f8fafc";
    ctx.font = '500 13px "IBM Plex Mono", monospace';
    ctx.fillText("Predicted AUC: null (outside validated domain)", rx + 16, outY + 48, outW - 28);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = '400 11px "IBM Plex Mono", monospace';
    ctx.fillText("Immutable SHA-256 hash-chained audit record written", rx + 16, outY + 68, outW - 28);
  };

  const renderFrame = (now) => {
    const dt = Math.max(0, Math.min(0.1, (now - film.lastTs) / 1000));
    film.lastTs = now;
    if (film.playing) {
      film.t = ((film.t + dt) % FILM_DURATION_SEC + FILM_DURATION_SEC) % FILM_DURATION_SEC;
    }

    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const cw = Math.max(320, Math.floor(rect.width));
    const ch = Math.max(220, Math.floor(rect.height));
    if (canvas.width !== cw * dpr || canvas.height !== ch * dpr) {
      canvas.width = cw * dpr;
      canvas.height = ch * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Subtle dark slate background + faint technical grid
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, cw, ch);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.06)";
    ctx.lineWidth = 1;
    for (let x = 0; x < cw; x += 36) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, ch);
      ctx.stroke();
    }
    for (let y = 0; y < ch; y += 36) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(cw, y);
      ctx.stroke();
    }

    const chapLen = FILM_DURATION_SEC / 5;
    const chapIdx = Math.max(0, Math.min(4, Math.floor(film.t / chapLen)));
    const localP = Math.max(0, Math.min(1, (film.t - chapIdx * chapLen) / chapLen));
    const nowSec = now / 1000;

    if (chapIdx === 0) drawScene0Datasets(cw, ch, localP, nowSec);
    else if (chapIdx === 1) drawScene1Encoders(cw, ch, localP, nowSec);
    else if (chapIdx === 2) drawScene2Models(cw, ch, localP);
    else if (chapIdx === 3) drawScene3Explainability(cw, ch, localP);
    else drawScene4Security(cw, ch, localP);

    // Real-time interactive Stick Researcher inside the active stage
    const liveEv = operatorState.activeEvent && now < operatorState.activeEvent.until
      ? operatorState.activeEvent
      : null;

    const chapterDefaults = [
      { targetX: 0.47, pose: "sweep", tag: "Quarantining 14,693 noisy rows", accent: "#5eead4" },
      { targetX: 0.56, pose: "inspect", tag: "Checking SMILES & 512 RNA genes", accent: "#38bdf8" },
      { targetX: 0.36, pose: "point", tag: "M4_GaussNNEns leads (+0.1841)", accent: "#14b8a6" },
      { targetX: 0.50, pose: "balance", tag: "Non-causal IG: AUC vs Uncertainty", accent: "#f59e0b" },
      { targetX: 0.50, pose: "shield", tag: "Enforcing InChIKey + OOD gates", accent: "#86efac" },
    ];
    const chapCfg = chapterDefaults[chapIdx] || chapterDefaults[0];
    const desiredX = now < operatorState.clickBoostUntil
      ? operatorState.targetXFrac
      : chapCfg.targetX;

    const deltaX = desiredX - operatorState.xFrac;
    operatorState.xFrac += deltaX * Math.min(1, dt * 3.8);
    const walking = Math.abs(deltaX) > 0.012;

    const opPose = now < operatorState.clickBoostUntil
      ? "wave"
      : liveEv
        ? liveEv.pose
        : walking
          ? "walk"
          : chapCfg.pose;
    const opAccent = liveEv ? liveEv.color : chapCfg.accent;
    const opTag = liveEv ? liveEv.label : chapCfg.tag;

    // If a live Security/Predict action happened, animate a real-time packet + status strip
    if (liveEv) {
      const boxW = Math.min(310, cw * 0.34);
      const bx = cw - boxW - 22;
      const by = 16;
      drawPill(bx, by, boxW, 44, "rgba(15, 23, 42, 0.92)", opAccent, 8);
      ctx.fillStyle = opAccent;
      ctx.font = '500 11px "IBM Plex Mono", monospace';
      ctx.fillText(`LIVE TELEMETRY · ${liveEv.kind.toUpperCase()}`, bx + 12, by + 17, boxW - 24);
      ctx.fillStyle = "#f8fafc";
      ctx.font = '400 12px "IBM Plex Sans", sans-serif';
      ctx.fillText(liveEv.detail || liveEv.label, bx + 12, by + 35, boxW - 24);

      if (liveEv.kind === "blocked" || liveEv.kind === "abstain" || liveEv.kind === "predict") {
        const flyP = ((now - liveEv.startedAt) % 1500) / 1500;
        const px = cw - 36 - flyP * (cw * (1 - operatorState.xFrac) - 18);
        const py = ch - 54;
        ctx.fillStyle = opAccent;
        ctx.beginPath();
        ctx.arc(px, py, 5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    drawStickOperator(ctx, {
      x: operatorState.xFrac * cw,
      footY: ch - 18,
      scale: 1.04,
      t: nowSec,
      pose: opPose,
      walkDir: walking ? Math.sign(deltaX) : 0,
      gazeX: operatorState.mouseX,
      gazeY: operatorState.mouseY,
      accent: opAccent,
      tag: opTag,
      tagY: chapIdx === 4 ? 156 : null,
    });

    if (chapIdx !== film.lastChap) {
      film.lastChap = chapIdx;
      const meta = FILM_CHAPTERS[chapIdx];
      badgeEl.textContent = meta.badge;
      captionEl.textContent = meta.caption;
      chapBtns.forEach((b) => b.classList.toggle("active", Number(b.dataset.chapter) === chapIdx));
    }
    scrubber.value = String(Math.round(film.t * 100));
    timeLabel.textContent = fmtTime(film.t);
    requestAnimationFrame(renderFrame);
  };

  window.__jumpFilmChapter = (idx) => {
    film.t = Math.max(0, Math.min(4, idx)) * (FILM_DURATION_SEC / 5) + 0.08;
  };

  canvas.addEventListener("mousemove", (ev) => {
    const r = canvas.getBoundingClientRect();
    operatorState.mouseX = ev.clientX - r.left;
    operatorState.mouseY = ev.clientY - r.top;
  });
  canvas.addEventListener("mouseleave", () => {
    operatorState.mouseX = null;
    operatorState.mouseY = null;
  });
  canvas.addEventListener("click", (ev) => {
    const r = canvas.getBoundingClientRect();
    const frac = Math.max(0.08, Math.min(0.92, (ev.clientX - r.left) / Math.max(1, r.width)));
    operatorState.targetXFrac = frac;
    operatorState.clickBoostUntil = performance.now() + 2000;
    const chapIdx = Math.min(4, Math.floor(film.t / (FILM_DURATION_SEC / 5)));
    triggerSystemEvent({
      kind: "click",
      pose: "wave",
      label: `Inspecting ${FILM_CHAPTERS[chapIdx].badge}`,
      detail: "Cursor-tracked operator inspecting stage telemetry",
      color: "#5eead4",
      durationMs: 2200,
    });
  });

  playBtn.addEventListener("click", () => {
    film.playing = !film.playing;
    playBtn.textContent = film.playing ? "Pause" : "Play";
  });

  restartBtn.addEventListener("click", () => {
    film.t = 0;
    film.playing = true;
    playBtn.textContent = "Pause";
  });

  scrubber.addEventListener("input", () => {
    film.t = Number(scrubber.value) / 100;
  });

  chapBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.chapter);
      film.t = idx * (FILM_DURATION_SEC / 5) + 0.05;
    });
  });

  toggleBtn.addEventListener("click", () => {
    const collapsed = filmCard.classList.toggle("is-collapsed");
    toggleBtn.textContent = collapsed ? "Expand reel" : "Collapse";
    toggleBtn.setAttribute("aria-expanded", String(!collapsed));
  });

  if (exportBtn) {
    if (typeof canvas.captureStream !== "function" || typeof MediaRecorder === "undefined") {
      exportBtn.disabled = true;
      exportBtn.title = "MediaRecorder canvas capture not supported in this browser";
    } else {
      exportBtn.addEventListener("click", () => {
        if (exportBtn.dataset.recording === "1") return;
        exportBtn.dataset.recording = "1";
        exportBtn.textContent = "Recording 8s...";
        const stream = canvas.captureStream(30);
        const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
          ? "video/webm;codecs=vp9"
          : "video/webm";
        const recorder = new MediaRecorder(stream, { mimeType: mime });
        const chunks = [];
        recorder.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) chunks.push(ev.data);
        };
        recorder.onstop = () => {
          const blob = new Blob(chunks, { type: "video/webm" });
          const a = document.createElement("a");
          a.href = URL.createObjectURL(blob);
          a.download = "sentinelrx_architecture_reel.webm";
          a.click();
          exportBtn.dataset.recording = "0";
          exportBtn.textContent = "Save WebM";
        };
        recorder.start();
        setTimeout(() => recorder.stop(), 8000);
      });
    }
  }

  requestAnimationFrame(renderFrame);
}

/* ---------- Views Rendering ---------- */
function renderBenchmarkChart(models) {
  const host = document.getElementById("bench-chart");
  const w = 740;
  const h = 290;
  const padL = 165;
  const padR = 68;
  const padT = 18;
  const padB = 28;
  const plotW = w - padL - padR;
  const rowH = (h - padT - padB) / models.length;

  const vals = models.map((m) => Number(m.cv_per_drug_summary?.pearson?.median ?? 0));
  const minV = Math.min(-0.28, ...vals);
  const maxV = Math.max(0.22, ...vals);
  const xPos = (v) => padL + ((v - minV) / (maxV - minV)) * plotW;
  const zeroX = xPos(0);

  let bars = "";
  models.forEach((m, i) => {
    const v = Number(m.cv_per_drug_summary?.pearson?.median ?? 0);
    const y = padT + i * rowH + 4;
    const bh = Math.max(10, rowH - 10);
    const x1 = Math.min(zeroX, xPos(v));
    const bw = Math.max(2, Math.abs(xPos(v) - zeroX));
    const origin = v >= 0 ? "left center" : "right center";
    const isBest = m.model === "M4_GaussNNEns" || m.model === "M1_LightGBM";
    const fill = v >= 0 ? (m.model === "M4_GaussNNEns" ? "#0f766e" : "#525e57") : "#94a3b8";
    const labelColor = isBest ? "#0f1512" : "#28332d";
    bars += `
      <g class="bench-hover-row" data-midx="${i}" style="cursor:pointer">
        <rect x="0" y="${(y - 2).toFixed(1)}" width="${w}" height="${rowH.toFixed(1)}" fill="transparent" />
        <text x="${padL - 10}" y="${y + bh / 2 + 4}" text-anchor="end" font-size="11.5" font-weight="${isBest ? 600 : 500}" font-family="IBM Plex Mono, monospace" fill="${labelColor}">${esc(m.model)}</text>
        <rect class="bench-bar" style="transform-origin:${origin};--bar-delay:${i * 45}ms" x="${x1.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${fill}" />
        <text x="${(v >= 0 ? x1 + bw + 6 : x1 - 6).toFixed(1)}" y="${y + bh / 2 + 4}" text-anchor="${v >= 0 ? "start" : "end"}" font-size="11.5" font-family="IBM Plex Mono, monospace" fill="#28332d">${v >= 0 ? "+" : ""}${v.toFixed(4)}</text>
      </g>
    `;
  });

  host.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="290" role="img" aria-label="Per-drug median Pearson by model">
      <line x1="${zeroX.toFixed(1)}" y1="${padT}" x2="${zeroX.toFixed(1)}" y2="${h - padB}" stroke="rgba(15,21,18,0.28)" stroke-dasharray="3,3" />
      ${bars}
      <text x="${zeroX.toFixed(1)}" y="${h - 8}" text-anchor="middle" font-size="11.5" font-family="IBM Plex Mono, monospace" fill="#3e4a44">0.00 (no cell-line signal)</text>
    </svg>
  `;
  host.querySelectorAll(".bench-hover-row").forEach((g) => {
    const m = models[Number(g.dataset.midx)];
    g.addEventListener("mousemove", (ev) => {
      const pds = m.cv_per_drug_summary || {};
      const html = `
        <div class="ct-title">${esc(m.model)}</div>
        <div class="ct-row"><span>OOF RMSE / R²</span><span>${m.cv_global_oof.rmse.toFixed(5)} / ${m.cv_global_oof.r2.toFixed(4)}</span></div>
        <div class="ct-row"><span>Per-drug Pearson</span><span>${Number(pds.pearson?.median ?? 0).toFixed(4)}</span></div>
        <div class="ct-row"><span>CTRPv2 Unseen RMSE</span><span>${m.external_ctrpv2.shared_drugs_unseen_cells.rmse.toFixed(5)}</span></div>
        <div class="ct-note">Contract: ${esc(m.input_contract || "Standard")}</div>
      `;
      showChartTooltip(html, ev.clientX, ev.clientY);
    });
    g.addEventListener("mouseleave", hideChartTooltip);
  });
  requestAnimationFrame(() => host.classList.add("is-drawn"));
}

function renderCalibrationChart(rel) {
  const host = document.getElementById("cal-chart");
  const raw = rel.cv_uncertainty_quality.raw_calibration.curve;
  const cal = rel.cv_uncertainty_quality.calibrated_calibration.curve;
  const w = 640;
  const h = 290;
  const pad = 46;
  const pw = w - pad * 2;
  const ph = h - pad * 2;
  const sx = (v) => pad + ((v - 0.45) / 0.55) * pw;
  const sy = (v) => h - pad - ((v - 0.4) / 0.6) * ph;

  const toPath = (pts) =>
    pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.nominal).toFixed(1)},${sy(p.observed).toFixed(1)}`).join(" ");

  const ticks = [0.5, 0.8, 0.9, 0.95]
    .map(
      (t) => `
      <line x1="${pad}" y1="${sy(t).toFixed(1)}" x2="${w - pad}" y2="${sy(t).toFixed(1)}" stroke="rgba(15,21,18,0.08)" />
      <text x="${pad - 8}" y="${sy(t) + 4}" text-anchor="end" font-size="11.5" font-family="IBM Plex Mono, monospace" fill="#3e4a44">${(t * 100).toFixed(0)}%</text>
      <text x="${sx(t).toFixed(1)}" y="${h - pad + 18}" text-anchor="middle" font-size="11.5" font-family="IBM Plex Mono, monospace" fill="#3e4a44">${(t * 100).toFixed(0)}%</text>
    `
    )
    .join("");

  const dotsRaw = raw
    .map(
      (p) =>
        `<circle cx="${sx(p.nominal).toFixed(1)}" cy="${sy(p.observed).toFixed(1)}" r="3.5" fill="#64748b" />`
    )
    .join("");

  const dotsCal = cal
    .map(
      (p) =>
        `<circle cx="${sx(p.nominal).toFixed(1)}" cy="${sy(p.observed).toFixed(1)}" r="4.8" fill="#0f766e" stroke="#ffffff" stroke-width="1.5" />`
    )
    .join("");

  host.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="290" role="img" aria-label="Prediction interval calibration curve">
      ${ticks}
      <line x1="${sx(0.5)}" y1="${sy(0.5)}" x2="${sx(0.95)}" y2="${sy(0.95)}" stroke="#64748b" stroke-dasharray="4,4" stroke-width="1.5" />
      <path d="${toPath(raw)}" fill="none" stroke="#64748b" stroke-width="2" />
      <path class="cal-curve-path" d="${toPath(cal)}" fill="none" stroke="#0f766e" stroke-width="2.7" />
      ${dotsRaw}
      ${dotsCal}
      <line id="cal-hover-guide" x1="0" y1="${pad}" x2="0" y2="${h - pad}" stroke="#0f766e" stroke-width="1.2" stroke-dasharray="3,3" style="opacity:0" />
      <circle id="cal-hover-ring-cal" cx="0" cy="0" r="8" fill="none" stroke="#14b8a6" stroke-width="2" style="opacity:0" />
      <circle id="cal-hover-ring-raw" cx="0" cy="0" r="6" fill="none" stroke="#64748b" stroke-width="1.8" style="opacity:0" />
      <text x="${w - pad}" y="${pad + 10}" text-anchor="end" font-size="11.5" font-weight="500" fill="#0f766e">Calibrated (solid teal) vs. Raw (grey) — hover points for details</text>
      <rect id="cal-hover-zone" x="${pad - 12}" y="${pad - 10}" width="${pw + 24}" height="${ph + 20}" fill="transparent" style="cursor:crosshair" />
    </svg>
  `;

  const svgEl = host.querySelector("svg");
  const guide = host.querySelector("#cal-hover-guide");
  const ringCal = host.querySelector("#cal-hover-ring-cal");
  const ringRaw = host.querySelector("#cal-hover-ring-raw");
  const zone = host.querySelector("#cal-hover-zone");

  if (svgEl && zone && cal.length) {
    zone.addEventListener("mousemove", (ev) => {
      const rect = svgEl.getBoundingClientRect();
      const svgX = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * w;
      let bestIdx = 0;
      let bestDist = Infinity;
      cal.forEach((p, idx) => {
        const d = Math.abs(sx(p.nominal) - svgX);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = idx;
        }
      });
      const cp = cal[bestIdx];
      const rp = raw[bestIdx] || raw.find((r) => Math.abs(r.nominal - cp.nominal) < 0.01);
      const px = sx(cp.nominal);
      const cy = sy(cp.observed);
      if (guide) {
        guide.setAttribute("x1", px.toFixed(1));
        guide.setAttribute("x2", px.toFixed(1));
        guide.style.opacity = "1";
      }
      if (ringCal) {
        ringCal.setAttribute("cx", px.toFixed(1));
        ringCal.setAttribute("cy", cy.toFixed(1));
        ringCal.style.opacity = "1";
      }
      if (ringRaw && rp) {
        ringRaw.setAttribute("cx", sx(rp.nominal).toFixed(1));
        ringRaw.setAttribute("cy", sy(rp.observed).toFixed(1));
        ringRaw.style.opacity = "1";
      }
      const diffCal = ((cp.observed - cp.nominal) * 100).toFixed(1);
      const diffRaw = rp ? ((rp.observed - rp.nominal) * 100).toFixed(1) : null;
      const html = `
        <div class="ct-title">${(cp.nominal * 100).toFixed(0)}% NOMINAL PREDICTION INTERVAL</div>
        <div class="ct-row"><span>Calibrated coverage</span><span>${(cp.observed * 100).toFixed(1)}% (${Number(diffCal) >= 0 ? "+" : ""}${diffCal}%)</span></div>
        ${cp.mean_width != null ? `<div class="ct-row"><span>Calibrated AUC width</span><span>±${(cp.mean_width / 2).toFixed(4)} (${cp.mean_width.toFixed(4)} full)</span></div>` : ""}
        ${rp ? `<div class="ct-row"><span>Raw uncalibrated</span><span>${(rp.observed * 100).toFixed(1)}% (${Number(diffRaw) >= 0 ? "+" : ""}${diffRaw}%)</span></div>` : ""}
        ${rp && rp.mean_width != null ? `<div class="ct-row"><span>Raw AUC width</span><span>${rp.mean_width.toFixed(4)}</span></div>` : ""}
        <div class="ct-note">Residual scaling aligns empirical 90% coverage from ${(rp ? rp.observed * 100 : 92.9).toFixed(1)}% → ${(cp.observed * 100).toFixed(1)}% with tighter intervals (RMSCE 0.02665).</div>
      `;
      showChartTooltip(html, ev.clientX, ev.clientY);
    });
    zone.addEventListener("mouseleave", () => {
      if (guide) guide.style.opacity = "0";
      if (ringCal) ringCal.style.opacity = "0";
      if (ringRaw) ringRaw.style.opacity = "0";
      hideChartTooltip();
    });
  }

  const pathEl = host.querySelector(".cal-curve-path");
  if (pathEl && typeof pathEl.getTotalLength === "function") {
    const len = pathEl.getTotalLength();
    pathEl.style.strokeDasharray = `${len}`;
    pathEl.style.strokeDashoffset = `${len}`;
    requestAnimationFrame(() => {
      pathEl.style.strokeDashoffset = "0";
    });
  }
}

function renderBenchmarkView() {
  const models = state.models;
  const lgb = models.find((m) => m.model === "M1_LightGBM") || models[0];
  const gnn = models.find((m) => m.model === "M4_GaussNNEns") || lgb;
  const drugMean = models.find((m) => m.model === "M0_PerDrugMean") || lgb;

  document.getElementById("bench-stats").innerHTML = `
    <div class="stat-card">
      <div class="stat-label">Lowest OOF RMSE</div>
      <div class="stat-value accent" data-count-target="${lgb.cv_global_oof.rmse}" data-count-decimals="5">${lgb.cv_global_oof.rmse.toFixed(5)}</div>
      <div class="stat-meta">M1_LightGBM vs. ${drugMean.cv_global_oof.rmse.toFixed(5)} drug mean</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Best per-drug Pearson</div>
      <div class="stat-value accent" data-count-target="${Number(gnn.cv_per_drug_summary.pearson.median)}" data-count-decimals="4" data-count-prefix="+">+${Number(gnn.cv_per_drug_summary.pearson.median).toFixed(4)}</div>
      <div class="stat-meta">M4_GaussNNEns vs. ${Number(drugMean.cv_per_drug_summary.pearson.median).toFixed(4)} drug mean</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Drugs beating drug mean</div>
      <div class="stat-value">${gnn.cv_per_drug_summary.drugs_beating_per_drug_mean_rmse} / ${gnn.cv_per_drug_summary.n_drugs_evaluated}</div>
      <div class="stat-meta">M4_GaussNNEns (60.2% of compounds)</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">CTRPv2 shared unseen RMSE</div>
      <div class="stat-value" data-count-target="${lgb.external_ctrpv2.shared_drugs_unseen_cells.rmse}" data-count-decimals="5">${lgb.external_ctrpv2.shared_drugs_unseen_cells.rmse.toFixed(5)}</div>
      <div class="stat-meta">24 unseen external lung cell lines</div>
    </div>
  `;

  renderBenchmarkChart(models);

  document.getElementById("bench-findings").innerHTML = `
    <div class="finding-item">
      <div class="finding-title">Drug averages explain 54.7% global variance alone</div>
      <div class="finding-body">M0_PerDrugMean reaches R² 0.5465 with zero cell-line biology (per-drug Pearson -0.1646), proving why per-drug evaluation is mandatory.</div>
    </div>
    <div class="finding-item">
      <div class="finding-title">Tabular &amp; residual neural models lead TGSA/GraphDRP</div>
      <div class="finding-body">On 138 lung cell lines, LightGBM (RMSE 0.08873) and GaussNNEns (+0.1841 per-drug Pearson) outperform TGSA (0.10297) and GraphDRP (0.09876).</div>
    </div>
    <div class="finding-item">
      <div class="finding-title">Unseen chemical scaffolds fail cross-dataset transfer</div>
      <div class="finding-body">Across all CTRPv2 compounds (dominated by novel scaffolds), every model shows negative R² (-0.094 to -0.298), motivating OOD abstention.</div>
    </div>
  `;

  const tbody = document.querySelector("#models-table tbody");
  tbody.innerHTML = models
    .map((m) => {
      const g = m.cv_global_oof;
      const pds = m.cv_per_drug_summary || {};
      const beat = pds.drugs_beating_per_drug_mean_rmse != null
        ? `${pds.drugs_beating_per_drug_mean_rmse}/${pds.n_drugs_evaluated}`
        : "baseline";
      const extS = m.external_ctrpv2.shared_drugs_unseen_cells;
      const extA = m.external_ctrpv2.all_ctrpv2;
      return `
        <tr>
          <td class="mono">${esc(m.model)}</td>
          <td>${esc(m.input_contract || "Standard")}</td>
          <td class="num">${g.rmse.toFixed(5)}</td>
          <td class="num">${g.r2.toFixed(4)}</td>
          <td class="num">${Number(pds.pearson?.median ?? 0).toFixed(4)}</td>
          <td class="num">${beat}</td>
          <td class="num">${extS.rmse.toFixed(5)}</td>
          <td class="num">${extA.r2.toFixed(4)}</td>
          <td class="num">${Number(m.compute.cv_total_fit_sec).toFixed(1)}s</td>
        </tr>
      `;
    })
    .join("");
}

function renderPerDrugTable() {
  const modelFilter = document.getElementById("pd-model-select").value;
  const q = document.getElementById("pd-search").value.trim().toLowerCase();
  const rows = state.perDrug
    .filter((r) => (!modelFilter || r.model === modelFilter))
    .filter((r) => !q || String(r.drug_name).toLowerCase().includes(q) || String(r.drug_id).toLowerCase().includes(q))
    .sort((a, b) => Number(b.pearson || -9) - Number(a.pearson || -9))
    .slice(0, 60);

  const tbody = document.querySelector("#per-drug-table tbody");
  tbody.innerHTML = rows
    .map(
      (r, idx) => `
      <tr>
        <td>
          <button type="button" class="drug-link-btn pd-drug-trigger" data-ridx="${idx}" title="Inspect 3D chemical structure of ${esc(r.drug_name)}">
            <strong>${esc(r.drug_name)}</strong>
            <span class="mono" style="color:var(--text-muted)">${esc(r.drug_id)}</span>
            <span class="drug-pop-hint">3D</span>
          </button>
        </td>
        <td class="num">${esc(r.n_samples)}</td>
        <td class="num">${Number(r.rmse).toFixed(5)}</td>
        <td class="num">${r.baseline_rmse !== "" ? Number(r.baseline_rmse).toFixed(5) : "—"}</td>
        <td class="num">${r.r2 !== "" ? Number(r.r2).toFixed(4) : "—"}</td>
        <td class="num">${r.pearson !== "" ? Number(r.pearson).toFixed(4) : "—"}</td>
        <td><span class="badge ${r.beats_baseline_rmse ? "badge-ok" : "badge-neutral"}">${r.beats_baseline_rmse ? "Yes" : "No"}</span></td>
      </tr>
    `
    )
    .join("");
  tbody.querySelectorAll(".pd-drug-trigger").forEach((btn) => {
    btn.addEventListener("click", () => {
      const r = rows[Number(btn.dataset.ridx)];
      if (r) openDrugPopupModal({ drugId: r.drug_id, drugName: r.drug_name, perfRow: r });
    });
  });
}

function renderReliabilityView() {
  const rel = state.reliability;
  const uq = rel.cv_uncertainty_quality;
  const ood = rel.ood_shift_evaluation_fold0;
  document.getElementById("rel-stats").innerHTML = `
    <div class="stat-card">
      <div class="stat-label">Calibrated 90% coverage</div>
      <div class="stat-value accent" data-count-target="${uq.calibrated_calibration.coverage_90 * 100}" data-count-decimals="1" data-count-suffix="%">${(uq.calibrated_calibration.coverage_90 * 100).toFixed(1)}%</div>
      <div class="stat-meta">Mean width ${uq.calibrated_calibration.mean_width_90.toFixed(4)}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Uncertainty-error Spearman</div>
      <div class="stat-value" data-count-target="${uq.uncertainty_error_spearman}" data-count-decimals="4">${uq.uncertainty_error_spearman.toFixed(4)}</div>
      <div class="stat-meta">Epistemic only: ${uq.epistemic_error_spearman.toFixed(4)}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Top-10% selective MSE drop</div>
      <div class="stat-value" data-count-target="${uq.selective_risk.relative_mse_reduction_top10pct * 100}" data-count-decimals="1" data-count-suffix="%">${(uq.selective_risk.relative_mse_reduction_top10pct * 100).toFixed(1)}%</div>
      <div class="stat-meta">AUURC ${uq.selective_risk.auurc.toFixed(6)}</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">CTRPv2 unseen-drug OOD flagged</div>
      <div class="stat-value" data-count-target="${ood.ctrpv2_unseen_drugs_ood_rate * 100}" data-count-decimals="1" data-count-suffix="%">${(ood.ctrpv2_unseen_drugs_ood_rate * 100).toFixed(1)}%</div>
      <div class="stat-meta">In-domain false alarms: ${(ood.in_dist_false_alarm_rate * 100).toFixed(1)}%</div>
    </div>
  `;
  renderCalibrationChart(rel);

  document.getElementById("ood-metrics").innerHTML = `
    <div class="kv-row"><span>In-distribution false-alarm rate</span><span class="mono">${(ood.in_dist_false_alarm_rate * 100).toFixed(1)}%</span></div>
    <div class="kv-row"><span>+3 SD RNA expression shift AUROC</span><span class="mono">${ood.omics_shift_auroc.toFixed(4)}</span></div>
    <div class="kv-row"><span>CTRPv2 shared drugs OOD rate</span><span class="mono">${(ood.ctrpv2_shared_drugs_ood_rate * 100).toFixed(1)}%</span></div>
    <div class="kv-row"><span>CTRPv2 unseen drugs OOD rate</span><span class="mono">${(ood.ctrpv2_unseen_drugs_ood_rate * 100).toFixed(1)}%</span></div>
    <div class="kv-row"><span>Epistemic std (shared vs. unseen drugs)</span><span class="mono">${ood.ctrpv2_shared_mean_epistemic_std} → ${ood.ctrpv2_unseen_mean_epistemic_std}</span></div>
    <div class="kv-row"><span>External CTRPv2 90% coverage (all)</span><span class="mono">${(rel.external_ctrpv2_uncertainty_all.calibrated_calibration.coverage_90 * 100).toFixed(1)}% (requires OOD gate)</span></div>
  `;
}

function renderExplainabilityView() {
  const exp = state.explainability;
  document.getElementById("exp-caveat").textContent = exp.caveat;
  const stabBody = document.querySelector("#stab-table tbody");
  stabBody.innerHTML = Object.entries(exp.stability)
    .map(([scope, s]) => {
      const cls = s.stability_tier === "high" ? "badge-ok" : s.stability_tier === "moderate" ? "badge-warn" : "badge-err";
      return `
        <tr>
          <td class="mono">${esc(scope)}</td>
          <td class="num">${esc(s.n_runs)}</td>
          <td class="num">${esc(s.top_k)}</td>
          <td class="num">${esc(s.spearman_mean)}</td>
          <td class="num">${esc(s.top_k_jaccard_mean)}</td>
          <td><span class="badge ${cls}">${esc(s.stability_tier)}</span></td>
        </tr>
      `;
    })
    .join("");

  const renderBars = (hostId, rows, valKey) => {
    const maxV = Math.max(1e-6, ...rows.map((r) => Number(r[valKey])));
    document.getElementById(hostId).innerHTML = rows
      .map((r) => {
        const pct = (Number(r[valKey]) / maxV) * 100;
        return `
          <div class="bar-row">
            <div class="bar-meta">
              <span>${esc(r.pathway_name)} <span class="mono" style="color:var(--text-muted)">(${esc(r.pathway_id)})</span></span>
              <span class="mono">${Number(r[valKey]).toFixed(5)}</span>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
          </div>
        `;
      })
      .join("");
  };

  renderBars("lgb-pathways", exp.top_summaries.lightgbm_top_5_pathways, "mean_gene_abs_attr");
  renderBars("dc-pathways", exp.top_summaries.drugcell_top_5_native_pathways, "mean_abs_attribution");

  const cs = exp.case_study_separate_response_vs_uncertainty;
  document.getElementById("case-study-sub").textContent =
    `Separate Integrated Gradients on ${cs.cell_line_id} + ${cs.drug_name} (true AUC ${cs.true_auc})`;
  const renderList = (title, items) => `
    <div class="status-panel">
      <div class="finding-title" style="margin-bottom:6px">${esc(title)}</div>
      ${items
        .map(
          (x) =>
            `<div class="kv-row"><span class="mono">${esc(x.feature)}</span><span class="mono">${x.attribution >= 0 ? "+" : ""}${x.attribution.toFixed(5)}</span></div>`
        )
        .join("")}
    </div>
  `;
  document.getElementById("case-study-cols").innerHTML =
    renderList("Predicted response drivers", cs.response_top_model_associated_genes) +
    renderList("Predictive uncertainty drivers", cs.uncertainty_top_model_associated_genes);
}

function populateCatalogControls() {
  const cellSel = document.getElementById("cell-select");
  const cellQuery = document.getElementById("cell-search").value.trim().toLowerCase();
  const filteredCells = state.cells.filter((c) => c.display_label.toLowerCase().includes(cellQuery));
  const prevCell = cellSel.value || "ACH-000012";
  cellSel.innerHTML = filteredCells
    .map((c) => `<option value="${esc(c.cell_line_id)}">${esc(c.display_label)}</option>`)
    .join("");
  if (filteredCells.some((c) => c.cell_line_id === prevCell)) {
    cellSel.value = prevCell;
  } else if (filteredCells.length > 0) {
    cellSel.selectedIndex = 0;
  }

  const drugSel = document.getElementById("drug-select");
  const drugQuery = document.getElementById("drug-search").value.trim().toLowerCase();
  const filteredDrugs = state.compounds.filter((d) =>
    `${d.drug_name} ${d.drug_id} ${d.target} ${d.target_pathway}`.toLowerCase().includes(drugQuery)
  );
  const prevDrug = drugSel.value || "GDSC2:1910";
  drugSel.innerHTML = filteredDrugs
    .map(
      (d) =>
        `<option value="${esc(d.drug_id)}">${esc(d.drug_name)} (${esc(d.drug_id)})${d.target ? " · " + esc(d.target) : ""}</option>`
    )
    .join("");
  if (filteredDrugs.some((d) => d.drug_id === prevDrug)) {
    drugSel.value = prevDrug;
  } else if (filteredDrugs.length > 0) {
    drugSel.selectedIndex = 0;
  }
  updateSpecimenStrip();
}

function updateSpecimenStrip() {
  const cid = document.getElementById("cell-select").value;
  const did = document.getElementById("drug-select").value;
  const cell = state.cells.find((c) => c.cell_line_id === cid);
  const drug = state.compounds.find((d) => d.drug_id === did);
  if (drug) {
    document.getElementById("smiles-input").value = drug.canonical_smiles || "";
  }
  document.getElementById("specimen-strip").innerHTML = `
    <div>
      <div class="field-label">Selected cell line</div>
      ${
        cell
          ? `<div><strong>${esc(cell.cell_line_name)}</strong> <span class="mono">(${esc(cell.cell_line_id)})</span></div>
             <div style="color:var(--text-secondary)">${esc(cell.primary_disease)} · ${esc(cell.subtype)} (${esc(cell.oncotree_code)}, ${esc(cell.primary_or_metastasis)})</div>`
          : "<div>No cell line selected</div>"
      }
    </div>
    <div>
      <div class="field-label">Selected compound</div>
      ${
        drug
          ? `<div><strong>${esc(drug.drug_name)}</strong> <span class="mono">(${esc(drug.drug_id)})</span></div>
             <div style="color:var(--text-secondary)">Target: ${esc(drug.target || "Not annotated")} · Pathway: ${esc(drug.target_pathway || "Not annotated")}</div>`
          : "<div>No compound selected</div>"
      }
    </div>
  `;
  if (cell && drug) {
    if (moleculeStages.passport) {
      moleculeStages.passport.load({
        smiles: drug.canonical_smiles,
        drugName: drug.drug_name,
        label: `${drug.drug_name} (${drug.drug_id})`,
      });
    }
    triggerSystemEvent({
      kind: "select",
      pose: "inspect",
      label: `Queued ${cell.cell_line_name} × ${drug.drug_name}`,
      detail: `${cell.oncotree_code} specimen paired with ${drug.drug_id}`,
      color: "#38bdf8",
      durationMs: 2400,
    });
  }
}

function renderPassportResult(pep) {
  state.lastPassport = pep;
  const card = document.getElementById("pep-result-card");
  card.style.display = "block";
  const action = pep.limitations_and_action.action;
  const cls = pep.abstained ? "err" : action === "use_caution" ? "warn" : "ok";
  const pred = pep.prediction;
  const pi = pep.prediction_interval;

  document.getElementById("pep-result-title").textContent = `Passport ${pep.passport_id}`;
  document.getElementById("pep-result-meta").textContent =
    `${pred.cell_line_id} × ${pred.drug_name} (${pred.compound_id}) · ${pep.timestamp_utc}`;

  const bannerText = pep.abstained
    ? `ABSTAINED (${action}): ${pep.abstention_reasons.join("; ")}`
    : `${action.replaceAll("_", " ")} — Predicted AUC ${pred.predicted_value.toFixed(4)} (90% interval ${pi.low.toFixed(4)} to ${pi.high.toFixed(4)})`;

  const respList = (pep.explanation.response_top_features || [])
    .map((x) => `<div class="kv-row"><span class="mono">${esc(x.feature)}</span><span class="mono">${x.attribution >= 0 ? "+" : ""}${x.attribution.toFixed(5)}</span></div>`)
    .join("");
  const uncList = (pep.explanation.uncertainty_top_features || [])
    .map((x) => `<div class="kv-row"><span class="mono">${esc(x.feature)}</span><span class="mono">${x.attribution >= 0 ? "+" : ""}${x.attribution.toFixed(5)}</span></div>`)
    .join("");

  document.getElementById("pep-result-body").innerHTML = `
    <div class="pep-banner ${cls}">${esc(bannerText)}</div>
    <div class="two-col">
      <div class="status-panel">
        <div class="finding-title">Uncertainty &amp; Domain Fit</div>
        <div class="kv-row"><span>Aleatoric std</span><span class="mono">${esc(fmtVal(pep.aleatoric_uncertainty.std))} (${esc(pep.aleatoric_uncertainty.calibration_status)})</span></div>
        <div class="kv-row"><span>Epistemic std</span><span class="mono">${esc(fmtVal(pep.epistemic_uncertainty.std))}</span></div>
        <div class="kv-row"><span>Cell OOD distance</span><span class="mono">${esc(fmtVal(pep.domain_fit.cell_ood_distance))} / ${esc(fmtVal(pep.domain_fit.cell_ood_threshold))}</span></div>
        <div class="kv-row"><span>Drug max Tanimoto</span><span class="mono">${esc(fmtVal(pep.domain_fit.drug_max_tanimoto))} (min ${esc(fmtVal(pep.domain_fit.drug_max_tanimoto_min, 2))})</span></div>
      </div>
      <div class="status-panel">
        <div class="finding-title">Security &amp; Provenance</div>
        <div class="kv-row"><span>Compound check</span><span class="mono">${esc(pep.security_state.compound_identity_status)}</span></div>
        <div class="kv-row"><span>Dataset / Model hashes</span><span class="mono">${pep.security_state.dataset_integrity_ok} / ${pep.security_state.model_integrity_ok}</span></div>
        <div class="kv-row"><span>Model version &amp; commit</span><span class="mono">${esc(pep.model_provenance.model_name)} @ ${esc(pep.model_provenance.code_commit)}</span></div>
        <div class="kv-row"><span>Quarantine status</span><span class="mono">${esc(pep.security_state.quarantine_status)}</span></div>
      </div>
    </div>
    ${
      !pep.abstained
        ? `<div class="two-col" style="margin-top:16px">
             <div class="status-panel"><div class="finding-title">Response IG features (non-causal)</div>${respList}</div>
             <div class="status-panel"><div class="finding-title">Uncertainty IG features (non-causal)</div>${uncList}</div>
           </div>`
        : ""
    }
    <p class="card-desc" style="margin-top:12px">${esc(pep.limitations_and_action.preclinical_disclaimer)}</p>
  `;
}

async function refreshHistory() {
  const hist = await apiFetch("/v1/passports/history?limit=20");
  const host = document.getElementById("pep-history-list");
  if (!hist.records.length) {
    host.innerHTML = `<div class="card-desc">No passports persisted yet</div>`;
    return;
  }
  host.innerHTML = hist.records
    .map((r) => {
      const cls = r.abstained ? "badge-err" : r.action === "use_caution" ? "badge-warn" : "badge-ok";
      const val = r.predicted_auc != null ? `AUC ${Number(r.predicted_auc).toFixed(4)}` : "ABSTAINED";
      return `
        <button class="history-item" data-pid="${esc(r.passport_id)}">
          <div style="display:flex;justify-content:space-between;align-items:center">
            <strong class="mono">${esc(r.passport_id)}</strong>
            <span class="badge ${cls}">${val}</span>
          </div>
          <div style="font-size:12px;color:var(--text-secondary);margin-top:4px">${esc(r.cell_line_name)} (${esc(r.cell_line_id)}) × ${esc(r.drug_name)}</div>
        </button>
      `;
    })
    .join("");
  host.querySelectorAll(".history-item").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const full = await apiFetch(`/v1/passports/${encodeURIComponent(btn.dataset.pid)}`);
      renderPassportResult(full);
    });
  });
}

async function refreshSecurityView(includeRaw = false) {
  const sec = await apiFetch(`/v1/security/status?include_raw=${includeRaw}`);
  const aud = await apiFetch("/v1/audit/events?limit=25");
  document.getElementById("sb-audit").textContent = sec.audit_chain_ok ? "VERIFIED" : "FAILED";
  const ic = sec.integrity_checks;
  const qs = sec.quarantine_summary;
  document.getElementById("sec-stats").innerHTML = `
    <div class="stat-card">
      <div class="stat-label">Processed manifest</div>
      <div class="stat-value ${ic.processed_data?.ok ? "accent" : ""}">${ic.processed_data?.ok ? `${ic.processed_data.verified_files} OK` : "FAIL"}</div>
      <div class="stat-meta">SHA-256 verified</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Phase 5 model artifact</div>
      <div class="stat-value ${ic.phase5_models?.ok ? "accent" : ""}">${ic.phase5_models?.ok ? "VERIFIED" : "FAIL"}</div>
      <div class="stat-meta">M4_GaussNNEns bundle</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Raw data manifest</div>
      <div class="stat-value">${ic.raw_data ? (ic.raw_data.ok ? `${ic.raw_data.verified_files} OK` : "FAIL") : "On demand"}</div>
      <div class="stat-meta">1.67 GB immutable originals</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Quarantined rows</div>
      <div class="stat-value" data-count-target="${Number(qs.record_count || 0)}" data-count-decimals="0">${Number(qs.record_count || 0).toLocaleString()}</div>
      <div class="stat-meta">Excluded from training</div>
    </div>
  `;

  document.querySelector("#audit-table tbody").innerHTML = aud.events
    .map((e) => {
      const cls = e.outcome === "ALLOWED" ? "badge-ok" : "badge-err";
      return `
        <tr>
          <td class="mono">${esc(e.timestamp_utc)}</td>
          <td>${esc(e.actor)} <span class="mono" style="color:var(--text-muted)">(${esc(e.role)})</span></td>
          <td class="mono">${esc(e.action)}</td>
          <td class="mono">${esc(e.object_id)}</td>
          <td><span class="badge ${cls}">${esc(e.outcome)}</span></td>
          <td>${esc(e.reason)}</td>
        </tr>
      `;
    })
    .join("");
}

async function loadAllData() {
  const [comp, pd, rel, exp, cat] = await Promise.all([
    apiFetch("/v1/models/comparison"),
    apiFetch("/v1/models/per-drug?limit=2000"),
    apiFetch("/v1/reliability"),
    apiFetch("/v1/explainability"),
    apiFetch("/v1/catalog"),
  ]);
  state.models = comp.models;
  state.perDrug = pd.records;
  state.reliability = rel;
  state.explainability = exp;
  state.cells = cat.cell_lines;
  state.compounds = cat.verified_compounds;

  const modelOpts = [...new Set(state.perDrug.map((r) => r.model))];
  document.getElementById("pd-model-select").innerHTML = modelOpts
    .map((m) => `<option value="${esc(m)}">${esc(m)}</option>`)
    .join("");
  if (modelOpts.includes("M4_GaussNNEns")) {
    document.getElementById("pd-model-select").value = "M4_GaussNNEns";
  }

  renderBenchmarkView();
  renderPerDrugTable();
  renderReliabilityView();
  renderExplainabilityView();
  populateCatalogControls();
  fetchMolecule3D({ drugName: "Osimertinib" }).then((m) => {
    if (m && m.valid) state.filmMolecule = m;
  });
  if (moleculeStages.concordance) {
    const cdn = document.getElementById("conc-drug-name")?.value.trim() || "Osimertinib";
    moleculeStages.concordance.load({ drugName: cdn, label: `${cdn} · Prescribed Compound` });
  }
  await Promise.all([
    refreshHistory(),
    refreshConcordanceSamples(),
    refreshConcordanceHistory(),
    refreshSecurityView(false),
    refreshValidationSuite(),
    runHgncLookup("ERBB1"),
  ]);
  setupRevealObserver();
}

/* ---------- Validation Suite Inventory + Patient Profile · Module A ---------- */
async function refreshValidationSuite() {
  try {
    state.validationSuite = await apiFetch("/v1/validation/suite");
  } catch {
    state.validationSuite = null;
  }
  const suite = state.validationSuite;
  const targets = ["mod-a-test-suite", "sec-test-suite"];
  targets.forEach((id) => {
    const host = document.getElementById(id);
    if (!host) return;
    if (!suite || !suite.files) {
      host.innerHTML = `<div class="card-desc">Connect with API key to inspect test suite inventory</div>`;
      return;
    }
    const header = `
      <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:14px">
        <span class="badge badge-ok">${suite.total_files} test modules verified</span>
        <span class="badge badge-info">${suite.total_test_functions} automated test cases (AST indexed)</span>
      </div>
    `;
    const rows = suite.files
      .map(
        (f) => `
        <details class="status-panel" style="margin-bottom:8px" ${f.file.includes("stage2") ? "open" : ""}>
          <summary style="cursor:pointer;display:flex;justify-content:space-between;align-items:center;gap:10px">
            <span><strong class="mono">${esc(f.file)}</strong> — <span style="color:var(--text-secondary)">${esc(f.summary)}</span></span>
            <span class="badge badge-ok">${esc(f.count)} tests</span>
          </summary>
          <div class="pill-list" style="margin-top:10px">
            ${f.test_cases.map((tc) => `<span class="data-chip mono">${esc(tc)}</span>`).join("")}
          </div>
        </details>
      `
      )
      .join("");
    host.innerHTML = header + rows;
  });
}

async function runHgncLookup(sym) {
  const host = document.getElementById("hgnc-lookup-result");
  const clean = String(sym || "").trim();
  if (!host || !clean) return;
  host.innerHTML = `<div class="card-desc">Querying local HGNC registry…</div>`;
  try {
    const res = await apiFetch(`/v1/concordance/module-a/gene/${encodeURIComponent(clean)}`);
    const cls =
      res.status === "approved"
        ? "badge-ok"
        : res.status === "alias_mapped" || res.status === "prev_symbol_mapped"
          ? "badge-info"
          : res.status === "ambiguous_symbol"
            ? "badge-warn"
            : "badge-err";
    host.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center">
        <strong class="mono">${esc(res.raw_symbol)} → ${esc(res.gene_symbol || "UNRESOLVED")}</strong>
        <span class="badge ${cls}">${esc(res.status)}</span>
      </div>
      <div class="kv-row"><span>HGNC ID</span><span class="mono">${esc(res.hgnc_id || "—")}</span></div>
      <div class="kv-row"><span>Entrez / Ensembl</span><span class="mono">${esc(res.entrez_id || "—")} / ${esc(res.ensembl_gene_id || "—")}</span></div>
      <div class="card-desc" style="margin-top:4px">${esc(res.message || "")}</div>
    `;
  } catch (err) {
    host.innerHTML = `<div class="badge badge-err">${esc(err.message)}</div>`;
  }
}

function formatModuleAItem(x) {
  if (x === null || x === undefined) return "";
  if (typeof x === "string") return x;
  if (x.code || x.field_path || x.message) {
    const sev = String(x.severity || "info").toUpperCase();
    const loc = x.field_path || x.code || "schema";
    return `[${sev}] ${loc}: ${x.raw_value ? `${x.raw_value} — ` : ""}${x.message || ""}`.trim();
  }
  if (x.gene || x.gene_symbol || x.name || x.modality) {
    const who = x.gene || x.gene_symbol || x.raw_gene_symbol || x.name || "item";
    const mod = x.modality ? `${x.modality} · ` : "";
    const detail = x.finding || x.detail || x.raw_variant || x.alteration || x.value || x.measurement_status || "confirmed_negative";
    return `${mod}${who} (${detail})`.trim();
  }
  return Object.entries(x)
    .filter(([, v]) => v !== null && v !== undefined && v !== "")
    .map(([k, v]) => `${k}=${v}`)
    .join(" · ");
}

function renderPatientValidationResult(p) {
  state.lastPatientProfile = p;
  const card = document.getElementById("pt-result-card");
  if (!card) return;
  card.style.display = "block";
  const provLabels = (p.provenance_sources || [])
    .map((pr) => (typeof pr === "string" ? pr : `${pr.source_type}: ${pr.source_id}`))
    .filter(Boolean);
  document.getElementById("pt-result-title").textContent =
    `ValidatedMolecularProfile · ${p.sample_id} (${p.profile_id})`;
  document.getElementById("pt-result-meta").textContent =
    `Drug: ${p.prescribed_drug?.drug_name || "Unspecified"} · Provenance: ${provLabels.join(", ") || "manual"} · ${p.extracted_at_utc || ""}`;

  const negList = (p.confirmed_negatives || []).map(formatModuleAItem).filter(Boolean);
  const missList = (p.missing_measurements || []).map(formatModuleAItem).filter(Boolean);
  const flagSet = new Set([
    ...(p.validation_issues || []).map(formatModuleAItem).filter(Boolean),
    ...(p.unsupported_or_ambiguous_inputs || []).map(formatModuleAItem).filter(Boolean),
  ]);
  const allFlagged = [...flagSet];

  document.getElementById("pt-kpi-grid").innerHTML = `
    <div class="stat-card">
      <div class="stat-label">Mutations evaluated</div>
      <div class="stat-value accent">${p.mutations.length}</div>
      <div class="stat-meta">Variants &amp; wild-type calls</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Confirmed negatives</div>
      <div class="stat-value">${negList.length}</div>
      <div class="stat-meta">Tested negative (not missing)</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Missing (not measured)</div>
      <div class="stat-value">${missList.length}</div>
      <div class="stat-meta">Explicitly tracked gaps</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Malformed / ambiguous</div>
      <div class="stat-value">${allFlagged.length}</div>
      <div class="stat-meta">Flagged by Module A gate</div>
    </div>
  `;

  const renderChipCol = (title, badgeCls, items, emptyText) => `
    <div class="status-panel">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <div class="finding-title">${esc(title)}</div>
        <span class="badge ${badgeCls}">${items.length}</span>
      </div>
      ${
        items.length
          ? `<div class="pill-list" style="margin-top:6px">${items.map((x) => `<span class="data-chip mono">${esc(x)}</span>`).join("")}</div>`
          : `<div class="card-desc">${esc(emptyText)}</div>`
      }
    </div>
  `;

  document.getElementById("pt-three-col").innerHTML =
    renderChipCol("Confirmed Negative (Explicit WT/Neutral)", "badge-info", negList, "No confirmed negatives recorded") +
    renderChipCol("Missing Measurements (Never Invented)", "badge-warn", missList, "No missing analytes reported") +
    renderChipCol("Malformed / Ambiguous / Rejected", "badge-err", allFlagged, "No malformed or ambiguous inputs detected");

  const statusBadge = (st) => {
    const map = {
      detected: "badge-ok",
      confirmed_negative: "badge-info",
      not_measured: "badge-warn",
      invalid_or_ambiguous: "badge-err",
    };
    return `<span class="badge ${map[st] || "badge-neutral"}">${esc(st)}</span>`;
  };

  const mutBody = document.querySelector("#pt-mut-table tbody");
  mutBody.innerHTML = p.mutations.length
    ? p.mutations
        .map(
          (m) => `
        <tr>
          <td class="mono">${esc(m.raw_gene_symbol)}</td>
          <td><strong>${esc(m.gene_symbol || "—")}</strong> <span class="badge ${m.gene_resolution_status === "approved" ? "badge-ok" : "badge-info"}">${esc(m.gene_resolution_status)}</span></td>
          <td class="mono">${esc(m.hgnc_id || "—")}</td>
          <td class="mono">${esc(m.raw_variant || (m.measurement_status === "confirmed_negative" ? "wild-type" : "—"))}</td>
          <td class="mono">${esc(m.protein_change || m.dna_change || "—")} <span style="color:var(--text-muted)">(${esc(m.variant_nomenclature_status)})</span></td>
          <td class="num">${m.allele_frequency != null ? Number(m.allele_frequency).toFixed(3) : "—"}</td>
          <td>${statusBadge(m.measurement_status)}</td>
        </tr>
      `
        )
        .join("")
    : `<tr><td colspan="7" style="color:var(--text-muted)">No mutation rows parsed</td></tr>`;

  const otherRows = [
    ...(p.expression || []).map((e) => ({
      mod: "Expression",
      sym: `${e.raw_gene_symbol} → ${e.gene_symbol || "—"}`,
      val: e.value != null ? `${e.value} ${e.unit || ""}`.trim() : (e.qualitative_call || "not_measured"),
      st: e.measurement_status,
      src: e.provenance ? `${e.provenance.source_type}: ${e.provenance.source_id}` : "manual",
    })),
    ...(p.copy_number || []).map((cn) => ({
      mod: "Copy Number",
      sym: `${cn.raw_gene_symbol} → ${cn.gene_symbol || "—"}`,
      val: `${cn.alteration || cn.measurement_status}${cn.copy_number_value != null ? ` (CN=${cn.copy_number_value})` : ""}`,
      st: cn.measurement_status,
      src: cn.provenance ? `${cn.provenance.source_type}: ${cn.provenance.source_id}` : "manual",
    })),
    ...(p.biomarkers || []).map((bm) => ({
      mod: "Biomarker",
      sym: bm.name,
      val: bm.value != null ? `${bm.value}${bm.unit ? ` ${bm.unit}` : ""}` : "not_measured",
      st: bm.measurement_status,
      src: bm.provenance ? `${bm.provenance.source_type}: ${bm.provenance.source_id}` : "manual",
    })),
  ];

  const otherBody = document.querySelector("#pt-other-table tbody");
  otherBody.innerHTML = otherRows.length
    ? otherRows
        .map(
          (r) => `
        <tr>
          <td><strong>${esc(r.mod)}</strong></td>
          <td class="mono">${esc(r.sym)}</td>
          <td class="mono">${esc(r.val)}</td>
          <td>${statusBadge(r.st)}</td>
          <td class="mono">${esc(r.src)}</td>
        </tr>
      `
        )
        .join("")
    : `<tr><td colspan="5" style="color:var(--text-muted)">No expression, copy-number, or biomarker rows parsed</td></tr>`;

  document.getElementById("pt-raw-json").textContent = JSON.stringify(p, null, 2);
}

function setProfileMode(prefix, mode) {
  if (prefix === "pt") state.ptMode = mode;
  else state.concMode = mode;
  document.querySelectorAll(`[data-${prefix}-mode]`).forEach((b) => {
    const key = prefix === "pt" ? b.dataset.ptMode : b.dataset.concMode;
    b.classList.toggle("active", key === mode);
  });
  ["text", "maf", "vcf", "csv"].forEach((m) => {
    const panel = document.getElementById(`${prefix}-panel-${m}`);
    if (panel) panel.style.display = m === mode ? "block" : "none";
  });
}

function clearProfileChannelBoxes(prefix, keepStatus = false) {
  const ids = [`${prefix}-report-text`, `${prefix}-maf-text`, `${prefix}-vcf-text`, `${prefix}-csv-text`];
  ids.forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.value = "";
  });
  if (prefix === "pt") state.ptPdfBase64 = null;
  else state.concPdfBase64 = null;
  if (!keepStatus) {
    const stEl = document.getElementById(`${prefix}-file-status`);
    if (stEl) stEl.textContent = "Using manual editor text";
    const lblEl = document.getElementById(`${prefix}-file-name-label`);
    if (lblEl) lblEl.textContent = "Drop patient NGS report or browse";
  }
}

function classifyUploadedDocument(filename, text) {
  const ext = (filename.split(".").pop() || "").toLowerCase();
  const sample = String(text || "").trimStart().slice(0, 1500);
  const firstLine = (sample.split(/\r?\n/).find((ln) => ln.trim() && !ln.trim().startsWith("#")) || "").toLowerCase();

  if (ext === "pdf") return "pdf";
  if (ext === "vcf" || sample.startsWith("##fileformat=VCF") || /^#CHROM\b/im.test(sample)) return "vcf";
  if (ext === "maf") return "maf";

  // Content-aware detection for .csv / .tsv / .txt: inspect headers for mutation/variant columns vs expression
  if (ext === "csv" || ext === "tsv" || /\t/.test(firstLine) || /,/.test(firstLine)) {
    const isMutHeader = /(hugo_symbol|hgvsp|hgvsc|variant_classification|protein_change|variants|molecular_profile|alteration|\bmutation\b)/.test(
      firstLine
    );
    const isExprHeader = /(expression_value|log2_tpm|\btpm\b|z_score|\bexpression\b)/.test(firstLine);
    if (isMutHeader) return "maf";
    if (isExprHeader || ext === "csv" || ext === "tsv") return "csv";
  }
  return "text";
}

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function handleProfileFileUpload(file, prefix) {
  if (!file) return;
  const stem = file.name.replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9._-]+/g, "-").slice(0, 64) || "UPLOAD-SAMPLE";
  const smpEl = document.getElementById(`${prefix}-sample-id`);
  if (smpEl) smpEl.value = stem;

  const stEl = document.getElementById(`${prefix}-file-status`);
  const lblEl = document.getElementById(`${prefix}-file-name-label`);
  if (lblEl) lblEl.textContent = `Selected: ${file.name}`;
  const ext = (file.name.split(".").pop() || "").toLowerCase();
  if (ext === "pdf") {
    const reader = new FileReader();
    reader.onload = () => {
      clearProfileChannelBoxes(prefix, true);
      const b64 = arrayBufferToBase64(reader.result);
      if (prefix === "pt") state.ptPdfBase64 = b64;
      else state.concPdfBase64 = b64;
      setProfileMode(prefix, "text");
      if (stEl) stEl.textContent = `Loaded PDF: ${file.name} (${stem}) — stale text cleared`;
      if (prefix === "pt") validatePatientProfile();
      else runConcordanceAnalysis();
    };
    reader.readAsArrayBuffer(file);
    return;
  }

  const reader = new FileReader();
  reader.onload = () => {
    const text = String(reader.result || "");
    const mode = classifyUploadedDocument(file.name, text);
    clearProfileChannelBoxes(prefix, true);
    setProfileMode(prefix, mode);
    const mapEl = {
      text: `${prefix}-report-text`,
      maf: `${prefix}-maf-text`,
      vcf: `${prefix}-vcf-text`,
      csv: `${prefix}-csv-text`,
    }[mode];
    if (mapEl) document.getElementById(mapEl).value = text;
    if (stEl) stEl.textContent = `Loaded ${mode.toUpperCase()}: ${file.name} (${stem}) — stale fields cleared`;
    if (prefix === "pt") validatePatientProfile();
    else runConcordanceAnalysis();
  };
  reader.readAsText(file);
}

async function validatePatientProfile() {
  const payload = {
    sample_id: document.getElementById("pt-sample-id").value.trim() || "PT-CUSTOM-01",
    cancer_type: document.getElementById("pt-cancer-type").value.trim() || null,
    cancer_subtype: document.getElementById("pt-cancer-subtype").value.trim() || null,
    cancer_stage: document.getElementById("pt-cancer-stage").value.trim() || null,
    drug_name: document.getElementById("pt-drug-name").value.trim() || "",
    text_report: document.getElementById("pt-report-text").value.trim() || null,
    maf_text: document.getElementById("pt-maf-text").value.trim() || null,
    vcf_text: document.getElementById("pt-vcf-text").value.trim() || null,
    expression_csv_text: document.getElementById("pt-csv-text").value.trim() || null,
    pdf_base64: state.ptPdfBase64 || null,
  };
  triggerSystemEvent({
    kind: "select",
    pose: "inspect",
    label: `Module A: ${payload.sample_id}`,
    detail: "Checking HGNC symbols, variants & missing vs negative states",
    color: "#38bdf8",
    chapter: 1,
    durationMs: 2400,
  });
  const validated = await apiFetch("/v1/concordance/module-a/validate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  renderPatientValidationResult(validated);
  const issues = (validated.validation_issues || []).length;
  triggerSystemEvent({
    kind: issues ? "abstain" : "predict",
    pose: issues ? "shield" : "celebrate",
    label: `${validated.profile_id} (${issues} issues)`,
    detail: `${validated.mutations.length} muts · ${validated.confirmed_negatives.length} neg · ${validated.missing_measurements.length} missing`,
    color: issues ? "#f59e0b" : "#22c55e",
    durationMs: 3200,
  });
}

async function runConcordanceAnalysis() {
  const sampleId = document.getElementById("conc-sample-id").value.trim() || "SYN-CUSTOM-01";
  const drugName = document.getElementById("conc-drug-name").value.trim();
  const cType = document.getElementById("conc-cancer-type").value.trim();
  const cSub = document.getElementById("conc-cancer-subtype").value.trim();
  const cStage = document.getElementById("conc-cancer-stage").value.trim();
  const repText = document.getElementById("conc-report-text")?.value.trim() || "";
  const mafText = document.getElementById("conc-maf-text")?.value.trim() || "";
  const vcfText = document.getElementById("conc-vcf-text")?.value.trim() || "";
  const csvText = document.getElementById("conc-csv-text")?.value.trim() || "";
  const runLive = document.getElementById("conc-live-pred-chk").checked;

  triggerSystemEvent({
    kind: "select",
    pose: "inspect",
    label: `Concordance: ${sampleId} × ${drugName || "?"}`,
    detail: "Running Modules A→F concordance pipeline",
    color: "#38bdf8",
    chapter: 3,
    durationMs: 3200,
  });

  const rep = await apiFetch("/v1/concordance/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      drug_name: drugName || undefined,
      text_report: repText || undefined,
      maf_text: mafText || undefined,
      vcf_text: vcfText || undefined,
      expression_csv_text: csvText || undefined,
      pdf_base64: state.concPdfBase64 || undefined,
      run_live_prediction: runLive,
      profile: {
        sample_id: sampleId,
        cancer_type: cType || null,
        cancer_subtype: cSub || null,
        cancer_stage: cStage || null,
        drug_name: drugName || "",
      },
    }),
  });
  renderConcordanceReport(rep);
  const status = rep.concordance_summary.evidence_sufficiency_status;
  triggerSystemEvent({
    kind: status === "conflicting_evidence_identified" ? "blocked" : status === "insufficient_for_concordance" ? "abstain" : "predict",
    pose: status === "conflicting_evidence_identified" ? "block" : "celebrate",
    label: `${rep.run_id} · ${drugName}`,
    detail: status.replaceAll("_", " "),
    color: status === "conflicting_evidence_identified" ? "#ef4444" : status === "insufficient_for_concordance" ? "#f59e0b" : "#22c55e",
    chapter: 4,
    durationMs: 4200,
  });
  await Promise.all([refreshConcordanceHistory(), refreshSecurityView(false)]);
}

function formatSampleTextReport(sample) {
  const lines = [];
  if (sample.mutations?.length) {
    lines.push("Mutations:");
    sample.mutations.forEach((m) => {
      const af = m.allele_frequency != null ? ` (VAF=${m.allele_frequency})` : "";
      const st = m.status === "negative" && !m.raw_variant ? "wild-type" : (m.raw_variant || "");
      lines.push(`- ${m.gene_symbol} ${st}${af}`.trim());
    });
  }
  if (sample.expression?.length) {
    lines.push("Expression:");
    sample.expression.forEach((e) => {
      lines.push(`- ${e.gene_symbol}: ${e.value} ${e.unit || ""}`.trim());
    });
  }
  if (sample.copy_number?.length) {
    lines.push("Copy Number:");
    sample.copy_number.forEach((c) => {
      const cn = c.copy_number_value != null ? ` (CN=${c.copy_number_value})` : "";
      lines.push(`- ${c.gene_symbol} ${c.alteration}${cn}`);
    });
  }
  if (sample.biomarkers?.length) {
    lines.push("Biomarkers:");
    sample.biomarkers.forEach((b) => {
      lines.push(`- ${b.name}: ${b.value}`);
    });
  }
  return lines.join("\n");
}

async function refreshConcordanceSamples() {
  try {
    const res = await apiFetch("/v1/concordance/module-a/samples");
    state.concordanceSamples = res.samples || [];
  } catch {
    state.concordanceSamples = [];
  }
  const applyPresetToPatient = (s) => {
    if (!s) return;
    clearProfileChannelBoxes("pt");
    setProfileMode("pt", "text");
    document.getElementById("pt-sample-id").value = s.sample_id || "";
    document.getElementById("pt-drug-name").value = s.prescribed_drug?.drug_name || "";
    document.getElementById("pt-cancer-type").value = s.cancer?.cancer_type || "";
    document.getElementById("pt-cancer-subtype").value = s.cancer?.cancer_subtype || "";
    document.getElementById("pt-cancer-stage").value = s.cancer?.cancer_stage || "";
    document.getElementById("pt-report-text").value = formatSampleTextReport(s);
    validatePatientProfile();
  };

  const ptHost = document.getElementById("pt-preset-row");
  if (ptHost) {
    ptHost.innerHTML = state.concordanceSamples
      .map((s, idx) => `<button class="btn btn-secondary btn-sm pt-preset-btn" type="button" data-sidx="${idx}">${esc(s.sample_id)} · ${esc(s.prescribed_drug?.drug_name || "")}</button>`)
      .join("");
    ptHost.querySelectorAll(".pt-preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => applyPresetToPatient(state.concordanceSamples[Number(btn.dataset.sidx)]));
    });
  }

  const host = document.getElementById("conc-preset-row");
  if (!host) return;
  host.innerHTML = state.concordanceSamples
    .map((s, idx) => `<button class="btn btn-secondary btn-sm conc-preset-btn" type="button" data-sidx="${idx}">${esc(s.sample_id)} · ${esc(s.prescribed_drug?.drug_name || "")}</button>`)
    .join("");
  host.querySelectorAll(".conc-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const s = state.concordanceSamples[Number(btn.dataset.sidx)];
      if (!s) return;
      clearProfileChannelBoxes("conc");
      setProfileMode("conc", "text");
      const dname = s.prescribed_drug?.drug_name || "";
      document.getElementById("conc-sample-id").value = s.sample_id || "";
      document.getElementById("conc-drug-name").value = dname;
      document.getElementById("conc-cancer-type").value = s.cancer?.cancer_type || "";
      document.getElementById("conc-cancer-subtype").value = s.cancer?.cancer_subtype || "";
      document.getElementById("conc-cancer-stage").value = s.cancer?.cancer_stage || "";
      document.getElementById("conc-report-text").value = formatSampleTextReport(s);
      if (moleculeStages.concordance && dname) {
        moleculeStages.concordance.load({ drugName: dname, label: `${dname} · Prescribed Compound` });
      }
      runConcordanceAnalysis();
    });
  });
}

function renderConcordanceReport(rep) {
  state.lastConcordance = rep;
  const card = document.getElementById("conc-result-card");
  if (!card) return;
  card.style.display = "block";

  const conc = rep.concordance_summary;
  const drug = rep.specified_prescribed_drug;
  if (moleculeStages.concordance && drug) {
    moleculeStages.concordance.load({
      smiles: drug.canonical_smiles || null,
      drugName: drug.prescribed_drug_name || null,
      label: `${drug.prescribed_drug_name || "Compound"} · ${drug.chemical_identity_status || ""}`,
    });
  }
  const de = rep.drug_target_evidence;
  const pw = rep.relevant_biological_pathways;
  const exp = rep.experimental_sentinelrx_findings;
  const st = conc.evidence_sufficiency_status;
  const cls = st === "conflicting_evidence_identified" || st === "insufficient_for_concordance"
    ? "err"
    : st === "partial_support_with_gaps"
      ? "warn"
      : "ok";

  document.getElementById("conc-result-title").textContent =
    `Concordance Report ${rep.run_id} — ${drug.prescribed_drug_name}`;
  document.getElementById("conc-result-meta").textContent =
    `${rep.available_molecular_findings.sample_id} · ${rep.submitted_cancer_information.cancer_type || "Unspecified cancer"} · ${rep.generated_at_utc}`;

  const renderItems = (items, emptyMsg) =>
    items && items.length
      ? items
          .map(
            (x) =>
              `<div class="finding-item"><div class="finding-title">[${esc(x.source_module)}] ${esc(x.title)}</div><div class="finding-body">${esc(x.detail)}</div></div>`
          )
          .join("")
      : `<div class="card-desc">${esc(emptyMsg)}</div>`;

  const gdsc = exp.gdsc2_evidence;
  const ctrp = exp.ctrpv2_independent_validation;
  const rp = exp.representative_prediction;
  const mf = rep.available_molecular_findings || {};
  const prioritizedMuts = [...(mf.mutations || [])].sort((a, b) => {
    const score = (m) => {
      const sym = String(m.gene_symbol || "").toUpperCase();
      const drivers = new Set(["EGFR", "KRAS", "TP53", "BRAF", "ALK", "MET", "ERBB2", "PIK3CA", "STK11", "KEAP1", "ROS1", "RET", "RB1"]);
      const isDriver = drivers.has(sym) ? 4 : 0;
      const isNonSilent = String(m.variant_classification || "").toLowerCase() !== "silent" ? 2 : 0;
      const hasProt = m.protein_change ? 1 : 0;
      return isDriver + isNonSilent + hasProt;
    };
    return score(b) - score(a);
  });
  const mutChips = prioritizedMuts.slice(0, 18).map((m) => {
    const clsBadge = m.measurement_status === "detected" ? "badge-ok" : m.measurement_status === "confirmed_negative" ? "badge-info" : "badge-err";
    const call = m.protein_change || m.dna_change || m.raw_variant || m.variant_classification || m.measurement_status;
    return `<span class="badge ${clsBadge}" style="font-size:11px">${esc(m.gene_symbol || m.raw_gene_symbol)} · ${esc(call)}</span>`;
  });
  const extraMutCount = Math.max(0, prioritizedMuts.length - 18);
  const otherChips = [
    ...(mf.expression || []).slice(0, 12).map((e) => `<span class="data-chip mono">EXPR ${esc(e.gene_symbol || e.raw_gene_symbol)}=${esc(e.value != null ? e.value : e.measurement_status)}</span>`),
    ...(mf.copy_number || []).slice(0, 12).map((cn) => `<span class="data-chip mono">CNA ${esc(cn.gene_symbol || cn.raw_gene_symbol)}=${esc(cn.alteration || cn.measurement_status)}</span>`),
    ...(mf.biomarkers || []).slice(0, 12).map((bm) => `<span class="data-chip mono">${esc(bm.name)}=${esc(bm.value != null ? bm.value : bm.measurement_status)}</span>`),
  ];
  const provSet = new Set();
  [...(mf.mutations || []), ...(mf.expression || []), ...(mf.copy_number || []), ...(mf.biomarkers || [])].forEach((rec) => {
    if (rec.provenance) provSet.add(`${rec.provenance.source_type}: ${rec.provenance.source_id}`);
  });
  const provText = [...provSet].slice(0, 3).join(", ") || "manual input";
  const resolvedPct = (((mf.completeness_summary && mf.completeness_summary.resolved_gene_fraction) ?? 1) * 100).toFixed(1);

  document.getElementById("conc-result-body").innerHTML = `
    <div class="pep-banner ${cls}">
      <strong>${esc(st.replaceAll("_", " "))}</strong> — ${esc(conc.sufficiency_explanation)}
    </div>

    <div class="status-panel" style="margin-bottom:16px">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
        <div class="finding-title">Extracted Patient Molecular Findings — ${esc(mf.sample_id || "")}</div>
        <span class="card-desc" style="margin:0">${prioritizedMuts.length} mutation(s) · ${resolvedPct}% HGNC-resolved · Source: <span class="mono">${esc(provText)}</span></span>
      </div>
      <div class="pill-list" style="margin-top:8px">
        ${mutChips.length ? mutChips.join("") : `<span class="card-desc">No mutation entries parsed</span>`}
        ${extraMutCount > 0 ? `<span class="data-chip mono">+${extraMutCount} more somatic rows (export JSON for full list)</span>` : ""}
        ${otherChips.join("")}
      </div>
    </div>

    <div class="two-col">
      <div class="status-panel">
        <div class="finding-title" style="margin-bottom:8px">Supporting evidence (${rep.supporting_evidence.length})</div>
        ${renderItems(rep.supporting_evidence, "No supporting evidence identified")}
      </div>
      <div class="status-panel">
        <div class="finding-title" style="margin-bottom:8px">Conflicting evidence (${rep.conflicting_evidence.length})</div>
        ${renderItems(rep.conflicting_evidence, "No conflicting evidence detected")}
      </div>
    </div>

    <div class="two-col" style="margin-top:16px">
      <div class="status-panel">
        <div class="finding-title" style="margin-bottom:8px">Missing information (${rep.missing_information.length})</div>
        ${renderItems(rep.missing_information, "No missing items recorded")}
      </div>
      <div class="status-panel">
        <div class="finding-title" style="margin-bottom:8px">Translational limitations &amp; uncertainty (${rep.translational_limitations.length})</div>
        ${renderItems(rep.translational_limitations, "None recorded")}
      </div>
    </div>

    <div class="two-col" style="margin-top:16px">
      <div class="status-panel">
        <div class="finding-title">Drug targets &amp; Reactome pathways (non-causal)</div>
        <div class="kv-row"><span>Chemical status</span><span class="mono">${esc(drug.chemical_identity_status)}</span></div>
        <div class="kv-row"><span>Targets</span><span class="mono">${esc((de.targets || []).map((t) => t.gene_symbol).join(", ") || "None resolved")}</span></div>
        <div class="kv-row"><span>Mechanism pathways</span><span class="mono">${esc((pw.mechanism_associated_pathways || []).slice(0, 3).map((p) => p.pathway_name).join("; ") || "None")}</span></div>
        <div class="kv-row"><span>Bypass pathways</span><span class="mono">${esc((pw.potential_resistance_pathways || []).slice(0, 3).map((p) => p.pathway_name).join("; ") || "None")}</span></div>
      </div>

      <div class="status-panel">
        <div class="finding-title">Experimental SentinelRX (Preclinical Only)</div>
        <div class="kv-row"><span>GDSC2 Lung cohort</span><span class="mono">${gdsc.found ? `${gdsc.n_unique_cell_lines} lines · median AUC ${gdsc.auc_median}` : "Absent"}</span></div>
        <div class="kv-row"><span>Independent CTRPv2</span><span class="mono">${ctrp.found ? `${ctrp.n_unique_cell_lines} lines · median AUC ${ctrp.auc_median}` : "No shared overlap"}</span></div>
        <div class="kv-row"><span>Preclinical cell run</span><span class="mono">${rp ? `${rp.cell_line_name}: AUC ${fmtVal(rp.predicted_auc)} (OOD=${rp.is_ood})` : "Not executed"}</span></div>
        <div class="kv-row"><span>Citations logged</span><span class="mono">${rep.evidence_sources_and_references.length} dated reference(s)</span></div>
      </div>
    </div>

    <p class="card-desc" style="margin-top:14px">${esc(rep.prominent_notice)}</p>
  `;
}

async function refreshConcordanceHistory() {
  const host = document.getElementById("conc-history-list");
  if (!host) return;
  try {
    const hist = await apiFetch("/v1/concordance/runs?limit=20");
    if (!hist.records.length) {
      host.innerHTML = `<div class="card-desc">No concordance runs persisted yet</div>`;
      return;
    }
    host.innerHTML = hist.records
      .map((r) => {
        const cls = r.evidence_status === "conflicting_evidence_identified" || r.evidence_status === "insufficient_for_concordance"
          ? "badge-err"
          : "badge-warn";
        return `
          <button class="history-item" data-runid="${esc(r.run_id)}">
            <div style="display:flex;justify-content:space-between;align-items:center">
              <strong class="mono">${esc(r.run_id)}</strong>
              <span class="badge ${cls}">${esc(r.prescribed_drug)}</span>
            </div>
            <div style="font-size:12px;color:var(--text-secondary);margin-top:4px">${esc(r.cancer_type)} · +${r.n_supporting} / !${r.n_conflicting} / ?${r.n_missing}</div>
          </button>
        `;
      })
      .join("");
    host.querySelectorAll(".history-item").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const full = await apiFetch(`/v1/concordance/runs/${encodeURIComponent(btn.dataset.runid)}`);
        renderConcordanceReport(full);
        const st = full.concordance_summary?.evidence_sufficiency_status || "";
        const dname = full.specified_prescribed_drug?.prescribed_drug_name || "";
        triggerSystemEvent({
          kind: st === "conflicting_evidence_identified" ? "blocked" : "predict",
          pose: st === "conflicting_evidence_identified" ? "block" : "inspect",
          label: `${full.run_id} · ${dname}`,
          detail: st.replaceAll("_", " "),
          color: st === "conflicting_evidence_identified" ? "#ef4444" : "#14b8a6",
          durationMs: 3200,
        });
      });
    });
  } catch {
    host.innerHTML = `<div class="card-desc">Connect with valid API key to view history</div>`;
  }
}

async function init() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => setActiveView(btn.dataset.view));
  });

  // Add class on <header class="topbar"> for sticky scroll elevation
  const topbarEl = document.querySelector(".topbar");
  if (topbarEl) topbarEl.id = "topbar";

  initArchitectureFilm();
  initMiniStickHud();
  setupScrollTelemetry();
  setupScrollytelling();

  // Editorial Drawer, Hero CTAs, and Spotlight Findings Carousel
  const drawer = document.getElementById("editorial-drawer");
  const backdrop = document.getElementById("drawer-backdrop");
  const toggleDrawer = (open) => {
    drawer?.classList.toggle("open", open);
    backdrop?.classList.toggle("open", open);
  };
  document.getElementById("drawer-open-btn")?.addEventListener("click", () => toggleDrawer(true));
  document.getElementById("drawer-close-btn")?.addEventListener("click", () => toggleDrawer(false));
  backdrop?.addEventListener("click", () => toggleDrawer(false));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") toggleDrawer(false);
  });

  const scrollToWorkbench = () => {
    const navBar = document.getElementById("workbench-nav");
    if (navBar) {
      const y = navBar.getBoundingClientRect().top + window.scrollY - 72;
      window.scrollTo({ top: Math.max(0, y), behavior: "smooth" });
    }
  };

  document.querySelectorAll("[data-drawer-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setActiveView(btn.dataset.drawerView);
      toggleDrawer(false);
      scrollToWorkbench();
    });
  });

  document.getElementById("brand-top-btn")?.addEventListener("click", () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
  document.getElementById("hero-explore-btn")?.addEventListener("click", scrollToWorkbench);
  const jumpConc = () => {
    setActiveView("concordance");
    scrollToWorkbench();
  };
  document.getElementById("hero-concordance-btn")?.addEventListener("click", jumpConc);
  document.getElementById("floating-cta-btn")?.addEventListener("click", jumpConc);

  const spotlightItems = [
    {
      kicker: "VERIFIED FINDING 01 / 03",
      quote: "“Drug averages alone explain 54.7% of global variance—making per-drug ranking mandatory to measure real cellular biology.”",
      detail: "M0_PerDrugMean reaches OOF R² 0.5465 with zero cell-line biology (per-drug Pearson -0.1646), while M4_GaussNNEns achieves +0.1841 per-drug Pearson across 216 compounds.",
      counter: "01 · GDSC2 / CTRPv2 Benchmark",
    },
    {
      kicker: "VERIFIED FINDING 02 / 03",
      quote: "“Calibrated deep ensembles + OOD gates cut top-decile error by 97.9% while isolating 78.4% of novel scaffolds.”",
      detail: "M4_GaussNNEns reaches 89.6% empirical 90%-interval coverage in-domain and abstains fail-closed when PCA distance or Tanimoto similarity exits validated chemical space.",
      counter: "02 · Uncertainty & Domain Fit",
    },
    {
      kicker: "VERIFIED FINDING 03 / 03",
      quote: "“Patient NGS files are never forced to match: missing analytes stay unmeasured, and bypass pathways surface beside support.”",
      detail: "Tested on real TCGA/GDC WXS .maf cohorts, Modules A–F preserve HGVS nomenclature, match EGFR p.E746_A750del to Osimertinib, and report explicit translational gaps.",
      counter: "03 · Patient Concordance Scope",
    },
  ];
  let spotIdx = 0;
  const renderSpotlight = (idx) => {
    spotIdx = (idx + spotlightItems.length) % spotlightItems.length;
    const item = spotlightItems[spotIdx];
    const kEl = document.getElementById("spotlight-kicker");
    const qEl = document.getElementById("spotlight-quote");
    const dEl = document.getElementById("spotlight-detail");
    const cEl = document.getElementById("spotlight-counter");
    if (kEl) kEl.textContent = item.kicker;
    if (qEl) qEl.textContent = item.quote;
    if (dEl) dEl.textContent = item.detail;
    if (cEl) cEl.textContent = item.counter;
  };
  document.getElementById("spotlight-prev")?.addEventListener("click", () => renderSpotlight(spotIdx - 1));
  document.getElementById("spotlight-next")?.addEventListener("click", () => renderSpotlight(spotIdx + 1));

  moleculeStages.passport = new Molecule3DAnimator({
    canvasId: "passport-mol-canvas",
    metaId: "passport-mol-meta",
    titleId: "passport-mol-title",
    badgeId: "passport-mol-badge",
    spinBtnId: "passport-mol-spin",
    resetBtnId: "passport-mol-reset",
  });
  moleculeStages.concordance = new Molecule3DAnimator({
    canvasId: "conc-mol-canvas",
    metaId: "conc-mol-meta",
    titleId: "conc-mol-title",
    badgeId: "conc-mol-badge",
    spinBtnId: "conc-mol-spin",
    resetBtnId: "conc-mol-reset",
  });
  moleculeStages.modal = new Molecule3DAnimator({
    canvasId: "modal-mol-canvas",
    metaId: "modal-mol-meta",
    titleId: "modal-mol-title",
    badgeId: "modal-mol-badge",
    spinBtnId: "modal-mol-spin",
    resetBtnId: "modal-mol-reset",
  });

  // Drug 3D Modal Controls & Escape handler
  const modalBd = document.getElementById("drug-modal-backdrop");
  document.getElementById("drug-modal-close")?.addEventListener("click", closeDrugPopupModal);
  modalBd?.addEventListener("click", (ev) => {
    if (ev.target === modalBd) closeDrugPopupModal();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") closeDrugPopupModal();
  });
  document.getElementById("drug-modal-passport-btn")?.addEventListener("click", () => {
    const did = modalBd?.dataset.drugId || "";
    const dname = modalBd?.dataset.drugName || "";
    closeDrugPopupModal();
    setActiveView("passport");
    const ds = document.getElementById("drug-search");
    if (ds) {
      ds.value = dname;
      populateCatalogControls();
      const sel = document.getElementById("drug-select");
      if (sel && did && [...sel.options].some((o) => o.value === did)) {
        sel.value = did;
        updateSpecimenStrip();
      }
    }
    scrollToWorkbench();
  });
  document.getElementById("drug-modal-conc-btn")?.addEventListener("click", () => {
    const dname = modalBd?.dataset.drugName || "";
    closeDrugPopupModal();
    setActiveView("concordance");
    const cd = document.getElementById("conc-drug-name");
    if (cd && dname) {
      cd.value = dname;
      moleculeStages.concordance?.load({ drugName: dname, label: `${dname} · Prescribed Compound` });
    }
    scrollToWorkbench();
  });

  // Styled Dropzone drag-over affordance
  [
    ["pt-dropzone", "pt"],
    ["conc-dropzone", "conc"],
  ].forEach(([dzId, prefix]) => {
    const dz = document.getElementById(dzId);
    if (!dz) return;
    dz.addEventListener("dragover", (ev) => {
      ev.preventDefault();
      dz.classList.add("is-dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("is-dragover"));
    dz.addEventListener("drop", (ev) => {
      ev.preventDefault();
      dz.classList.remove("is-dragover");
      const file = ev.dataTransfer?.files?.[0];
      if (file) handleProfileFileUpload(file, prefix);
    });
  });

  const health = await fetch("/health").then((r) => r.json());
  const auditTxt = health.audit_chain_ok ? "VERIFIED" : "FAILED";
  document.getElementById("sb-audit").textContent = auditTxt;
  const hdrAudit = document.getElementById("hdr-audit");
  if (hdrAudit) hdrAudit.textContent = auditTxt;
  document.getElementById("sb-db").textContent = health.database_backend || "sqlite";

  if (!state.apiKey) {
    const dev = await fetch("/v1/session/local-dev").then((r) => r.json());
    if (dev.enabled && dev.api_key) {
      state.apiKey = dev.api_key;
      sessionStorage.setItem("sentinelrx_api_key", state.apiKey);
    }
  }
  document.getElementById("api-key-input").value = state.apiKey;

  if (state.apiKey) {
    try {
      await loadAllData();
      document.getElementById("auth-status").textContent = "Connected";
    } catch (err) {
      document.getElementById("auth-status").textContent = err.message;
    }
  }

  document.getElementById("connect-btn").addEventListener("click", async () => {
    state.apiKey = document.getElementById("api-key-input").value.trim();
    sessionStorage.setItem("sentinelrx_api_key", state.apiKey);
    try {
      await loadAllData();
      document.getElementById("auth-status").textContent = "Connected";
    } catch (err) {
      document.getElementById("auth-status").textContent = err.message;
    }
  });

  document.getElementById("pd-model-select").addEventListener("change", renderPerDrugTable);
  document.getElementById("pd-search").addEventListener("input", renderPerDrugTable);
  document.getElementById("pd-export-btn").addEventListener("click", () => {
    const m = document.getElementById("pd-model-select").value;
    const rows = state.perDrug.filter((r) => !m || r.model === m);
    const cols = Object.keys(rows[0] || {});
    const csv = [cols.join(","), ...rows.map((r) => cols.map((c) => JSON.stringify(r[c] ?? "")).join(","))].join("\n");
    const blob = new Blob([csv], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `sentinelrx_per_drug_${m}.csv`;
    a.click();
  });

  document.getElementById("cell-search").addEventListener("input", populateCatalogControls);
  document.getElementById("drug-search").addEventListener("input", populateCatalogControls);
  document.getElementById("cell-select").addEventListener("change", updateSpecimenStrip);
  document.getElementById("drug-select").addEventListener("change", updateSpecimenStrip);

  const submitPassport = async (overrideDrugId = null, overrideSmiles = null) => {
    const cid = document.getElementById("cell-select").value;
    const did = overrideDrugId || document.getElementById("drug-select").value;
    const smi = overrideSmiles ?? document.getElementById("smiles-input").value;
    const drug = state.compounds.find((d) => d.drug_id === did);
    triggerSystemEvent({
      kind: "select",
      pose: "shield",
      label: `Verifying ${cid} × ${did}`,
      detail: "Running SHA-256, InChIKey lock & OOD gates...",
      color: "#38bdf8",
      durationMs: 2500,
    });
    const pep = await apiFetch("/v1/predict/passport", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        cell_line_id: cid,
        drug_id: did,
        drug_name: drug ? drug.drug_name : did,
        smiles: smi,
        allow_unregistered_novel_smiles: document.getElementById("allow-novel-chk").checked,
      }),
    });
    renderPassportResult(pep);
    const predVal = pep.prediction?.predicted_value;
    const isSwapBlocked = pep.security_state?.compound_identity_status === "MISMATCH_STRUCTURE";
    if (isSwapBlocked) {
      triggerSystemEvent({
        kind: "blocked",
        pose: "block",
        label: `Blocked swap on ${did}`,
        detail: "InChIKey mismatch stopped at Security Shield",
        color: "#ef4444",
        chapter: 4,
        durationMs: 4200,
      });
    } else if (pep.abstained) {
      triggerSystemEvent({
        kind: "abstain",
        pose: "block",
        label: `Abstained on ${did}`,
        detail: (pep.abstention_reasons || ["Outside domain"])[0].slice(0, 48),
        color: "#f59e0b",
        chapter: 4,
        durationMs: 4200,
      });
    } else {
      triggerSystemEvent({
        kind: "predict",
        pose: "celebrate",
        label: `AUC ${Number(predVal).toFixed(4)} · ${pep.passport_id}`,
        detail: `${cid} × ${pep.prediction.drug_name} verified in-domain`,
        color: "#22c55e",
        chapter: 4,
        durationMs: 4200,
      });
    }
    await Promise.all([refreshHistory(), refreshSecurityView(false)]);
  };

  document.getElementById("run-pep-btn").addEventListener("click", () => submitPassport());
  document.getElementById("test-swap-btn").addEventListener("click", () => {
    document.getElementById("smiles-input").value = "CCO";
    moleculeStages.passport?.load({ smiles: "CCO", label: "Ethanol (Simulated Swap · CCO)" });
    submitPassport(null, "CCO");
  });
  document.getElementById("test-ood-btn").addEventListener("click", () => {
    const nov = "BrC1=CC=C2C=CC=CC2=C1";
    document.getElementById("smiles-input").value = nov;
    moleculeStages.passport?.load({ smiles: nov, label: "2-Bromonaphthalene (Novel OOD Scaffold)" });
    submitPassport("EXT:NOVEL_TEST", nov);
  });

  let smilesDebounce = null;
  document.getElementById("smiles-input").addEventListener("input", (e) => {
    clearTimeout(smilesDebounce);
    const val = e.target.value.trim();
    smilesDebounce = setTimeout(() => {
      if (val && moleculeStages.passport) {
        moleculeStages.passport.load({ smiles: val, label: `Custom SMILES · ${val.slice(0, 28)}` });
      }
    }, 240);
  });

  let concDrugDebounce = null;
  document.getElementById("conc-drug-name")?.addEventListener("input", (e) => {
    clearTimeout(concDrugDebounce);
    const val = e.target.value.trim();
    concDrugDebounce = setTimeout(() => {
      if (val && moleculeStages.concordance) {
        moleculeStages.concordance.load({ drugName: val, label: `${val} · Prescribed Compound` });
      }
    }, 280);
  });

  // Patient Profile · Module A & Concordance multi-format interactive wiring
  document.querySelectorAll("[data-pt-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setProfileMode("pt", btn.dataset.ptMode));
  });
  document.querySelectorAll("[data-conc-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setProfileMode("conc", btn.dataset.concMode));
  });

  document.getElementById("pt-file-input")?.addEventListener("change", (ev) => {
    handleProfileFileUpload(ev.target.files?.[0], "pt");
  });
  document.getElementById("conc-file-input")?.addEventListener("change", (ev) => {
    handleProfileFileUpload(ev.target.files?.[0], "conc");
  });
  document.getElementById("conc-clear-inputs-btn")?.addEventListener("click", () => {
    clearProfileChannelBoxes("conc");
    const fi = document.getElementById("conc-file-input");
    if (fi) fi.value = "";
    const st = document.getElementById("conc-file-status");
    if (st) st.textContent = "Cleared — enter structured notes, MAF, VCF, or upload a file";
  });

  document.getElementById("pt-malformed-btn")?.addEventListener("click", () => {
    clearProfileChannelBoxes("pt");
    setProfileMode("pt", "text");
    document.getElementById("pt-sample-id").value = "SYN-MALFORMED-TEST";
    document.getElementById("pt-drug-name").value = "Osimertinib";
    document.getElementById("pt-report-text").value = [
      "Mutations:",
      "- ERBB1 p.L858R (VAF=0.39)",
      "- INVALID_GENE_!! bad_variant_syntax (VAF=1.45)",
      "- KRAS wild-type",
      "Expression:",
      "- EGFR: not_a_number log2(TPM+1)",
      "- MET: 0.0 log2(TPM+1)",
      "- ALK: N/A",
    ].join("\n");
    validatePatientProfile();
  });

  document.getElementById("pt-zero-missing-btn")?.addEventListener("click", () => {
    clearProfileChannelBoxes("pt");
    setProfileMode("pt", "text");
    document.getElementById("pt-sample-id").value = "SYN-ZERO-VS-MISSING";
    document.getElementById("pt-report-text").value = [
      "Mutations:",
      "- EGFR p.T790M (VAF=0.22)",
      "- BRAF wild-type",
      "Expression:",
      "- MET: 0.0 log2(TPM+1)",
      "- ALK: N/A",
      "Copy Number:",
      "- ERBB2 neutral (CN=2.0)",
      "Biomarkers:",
      "- PD-L1: not tested",
    ].join("\n");
    validatePatientProfile();
  });

  document.getElementById("run-pt-validate-btn")?.addEventListener("click", validatePatientProfile);

  document.getElementById("send-to-conc-btn")?.addEventListener("click", () => {
    const dname = document.getElementById("pt-drug-name").value.trim();
    document.getElementById("conc-sample-id").value = document.getElementById("pt-sample-id").value.trim();
    document.getElementById("conc-drug-name").value = dname;
    document.getElementById("conc-cancer-type").value = document.getElementById("pt-cancer-type").value.trim();
    document.getElementById("conc-cancer-subtype").value = document.getElementById("pt-cancer-subtype").value.trim();
    document.getElementById("conc-cancer-stage").value = document.getElementById("pt-cancer-stage").value.trim();
    document.getElementById("conc-report-text").value = document.getElementById("pt-report-text")?.value || "";
    document.getElementById("conc-maf-text").value = document.getElementById("pt-maf-text")?.value || "";
    document.getElementById("conc-vcf-text").value = document.getElementById("pt-vcf-text")?.value || "";
    document.getElementById("conc-csv-text").value = document.getElementById("pt-csv-text")?.value || "";
    state.concPdfBase64 = state.ptPdfBase64;
    const ptStatus = document.getElementById("pt-file-status")?.textContent || "";
    const concStatus = document.getElementById("conc-file-status");
    if (concStatus && ptStatus) concStatus.textContent = `Transferred from Module A (${ptStatus})`;
    setProfileMode("conc", state.ptMode || "text");
    setActiveView("concordance");
    if (moleculeStages.concordance && dname) {
      moleculeStages.concordance.load({ drugName: dname, label: `${dname} · Prescribed Compound` });
    }
    runConcordanceAnalysis();
  });

  document.getElementById("export-pt-json")?.addEventListener("click", () => {
    if (!state.lastPatientProfile) return;
    const blob = new Blob([JSON.stringify(state.lastPatientProfile, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${state.lastPatientProfile.sample_id}_module_a.json`;
    a.click();
  });

  document.getElementById("hgnc-lookup-btn")?.addEventListener("click", () => {
    runHgncLookup(document.getElementById("hgnc-lookup-input")?.value);
  });
  document.getElementById("hgnc-lookup-input")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      runHgncLookup(e.target.value);
    }
  });
  document.querySelectorAll(".hgnc-quick-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sym = btn.dataset.sym || "";
      const inp = document.getElementById("hgnc-lookup-input");
      if (inp) inp.value = sym;
      runHgncLookup(sym);
    });
  });

  document.getElementById("export-pep-json").addEventListener("click", () => {
    if (!state.lastPassport) return;
    const blob = new Blob([JSON.stringify(state.lastPassport, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${state.lastPassport.passport_id}.json`;
    a.click();
  });
  document.getElementById("export-pep-md").addEventListener("click", async () => {
    if (!state.lastPassport) return;
    const md = await apiFetch(`/v1/passports/${encodeURIComponent(state.lastPassport.passport_id)}?format=markdown`);
    const blob = new Blob([md], { type: "text/markdown" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${state.lastPassport.passport_id}.md`;
    a.click();
  });

  document.getElementById("verify-full-btn").addEventListener("click", () => {
    triggerSystemEvent({
      kind: "security",
      pose: "shield",
      label: "Verifying 16 raw + 8 processed hashes",
      detail: "Full SHA-256 manifest verification triggered",
      color: "#22c55e",
      chapter: 4,
      durationMs: 3800,
    });
    refreshSecurityView(true);
  });

  const runConcBtn = document.getElementById("run-conc-btn");
  if (runConcBtn) {
    runConcBtn.addEventListener("click", runConcordanceAnalysis);
  }

  const expConcJson = document.getElementById("export-conc-json");
  if (expConcJson) {
    expConcJson.addEventListener("click", () => {
      if (!state.lastConcordance) return;
      const blob = new Blob([JSON.stringify(state.lastConcordance, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${state.lastConcordance.run_id}.json`;
      a.click();
    });
  }

  const expConcMd = document.getElementById("export-conc-md");
  if (expConcMd) {
    expConcMd.addEventListener("click", async () => {
      if (!state.lastConcordance) return;
      const md = await apiFetch(`/v1/concordance/runs/${encodeURIComponent(state.lastConcordance.run_id)}?format=markdown`);
      const blob = new Blob([md], { type: "text/markdown" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${state.lastConcordance.run_id}.md`;
      a.click();
    });
  }
}

init();
