/* Soko Insights dashboard front-end.
   Talks to the Flask API and renders interactive Chart.js charts. */

(() => {
  "use strict";

  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const SERIES = () => [1, 2, 3, 4, 5, 6, 7, 8].map((i) => css(`--series-${i}`));
  const NOISE_COLOR = () => css("--muted");
  const INK = () => css("--text-secondary");
  const GRID = () => css("--gridline");

  const KES = new Intl.NumberFormat("en-KE", {
    style: "currency", currency: "KES", maximumFractionDigits: 0,
  });
  const NUM = new Intl.NumberFormat("en-KE");

  const clusterColor = (id) => (id === -1 ? NOISE_COLOR() : SERIES()[id % 8]);
  const $ = (sel) => document.querySelector(sel);
  const debounce = (fn, ms = 200) => {
    let t;
    return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
  };

  let CATEGORIES = [];
  let charts = { scatter: null, profiles: null, elbow: null };

  // --- Theme (light / dark) ----------------------------------------------
  const themeToggle = $("#theme-toggle");

  const effectiveTheme = () => {
    const explicit = document.documentElement.dataset.theme;
    if (explicit) return explicit;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  };

  const paintToggle = () => {
    // Show the icon for the theme you'd switch TO.
    themeToggle.textContent = effectiveTheme() === "dark" ? "☀️" : "🌙";
  };

  const applyStoredTheme = () => {
    const stored = localStorage.getItem("theme");
    if (stored === "dark" || stored === "light") {
      document.documentElement.dataset.theme = stored;
    }
    paintToggle();
  };

  themeToggle.addEventListener("click", () => {
    const next = effectiveTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("theme", next);
    paintToggle();
    // Charts read colours from CSS variables at render time, so re-render them.
    loadCluster();
    if (charts.elbow) loadComparison();
  });

  // --- Tabs ---------------------------------------------------------------
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("is-active"));
      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("is-active"));
      btn.classList.add("is-active");
      const panel = document.getElementById(btn.dataset.tab);
      panel.classList.add("is-active");
      // Charts sized while hidden need a resize when revealed.
      Object.values(charts).forEach((c) => c && c.resize());
      if (btn.dataset.tab === "method" && !charts.elbow) loadComparison();
    });
  });

  // --- Overview -----------------------------------------------------------
  async function loadOverview() {
    const d = await fetch("/api/overview").then((r) => r.json());
    CATEGORIES = d.categories;
    $("#kpi-customers").textContent = NUM.format(d.n_customers);
    $("#kpi-revenue").textContent = KES.format(d.total_spend);
    $("#kpi-avg").textContent = KES.format(d.avg_spend);
    $("#kpi-segments").textContent = d.n_segments;

    if (d.top_segment) {
      const s = d.top_segment;
      $("#top-segment-body").innerHTML =
        `<strong>${s.name}</strong> - ${(s.revenue_share * 100).toFixed(0)}% of annual revenue ` +
        `from ${(s.size_share * 100).toFixed(0)}% of customers ` +
        `(${NUM.format(s.size)} businesses, avg ${KES.format(s.avg_spend_kes)} each). ${s.description}`;
    }

    buildSpendForm();
    // Default explorer view uses the recommended K.
    $("#k").value = d.default_k;
    $("#k-value").textContent = d.default_k;
    loadCluster();
  }

  // --- Explorer controls --------------------------------------------------
  const algSel = $("#algorithm");
  const kInput = $("#k");
  const epsInput = $("#eps");

  algSel.addEventListener("change", () => {
    const isDb = algSel.value === "DBSCAN";
    $("#k-control").classList.toggle("is-hidden", isDb);
    $("#eps-control").classList.toggle("is-hidden", !isDb);
    loadCluster();
  });
  kInput.addEventListener("input", () => { $("#k-value").textContent = kInput.value; });
  kInput.addEventListener("change", loadCluster);
  epsInput.addEventListener("input", () => { $("#eps-value").textContent = Number(epsInput.value).toFixed(1); });
  epsInput.addEventListener("change", loadCluster);

  async function loadCluster() {
    const params = new URLSearchParams({
      algorithm: algSel.value,
      k: kInput.value,
      eps: epsInput.value,
    });
    const d = await fetch(`/api/cluster?${params}`).then((r) => r.json());
    renderMetricChips(d);
    renderScatter(d);
    renderProfiles(d);
    renderPersonas(d);
  }

  function renderMetricChips(d) {
    const chips = [];
    if (d.metrics) {
      chips.push(`<span class="chip">Silhouette <b>${d.metrics.silhouette.toFixed(3)}</b></span>`);
      chips.push(`<span class="chip">Davies-Bouldin <b>${d.metrics.davies_bouldin.toFixed(2)}</b></span>`);
      chips.push(`<span class="chip">Calinski-Harabasz <b>${Math.round(d.metrics.calinski_harabasz)}</b></span>`);
    } else {
      chips.push(`<span class="chip warn">Fewer than 2 segments - metrics n/a</span>`);
    }
    chips.push(`<span class="chip">Segments <b>${d.n_clusters}</b></span>`);
    if (d.noise_fraction !== null && d.noise_fraction !== undefined) {
      const cls = d.noise_fraction > 0.3 ? "chip warn" : "chip";
      chips.push(`<span class="${cls}">Noise <b>${(d.noise_fraction * 100).toFixed(0)}%</b></span>`);
    }
    $("#metric-chips").innerHTML = chips.join("");
  }

  function renderScatter(d) {
    const byCluster = new Map();
    d.points.forEach((p) => {
      if (!byCluster.has(p.cluster)) byCluster.set(p.cluster, []);
      byCluster.get(p.cluster).push(p);
    });
    const ids = [...byCluster.keys()].sort((a, b) => a - b);
    const datasets = ids.map((id) => ({
      label: id === -1 ? "Noise" : `Segment ${id}`,
      data: byCluster.get(id).map((p) => ({ x: p.x, y: p.y, spend: p.spend })),
      backgroundColor: clusterColor(id),
      pointRadius: 4,
      pointHoverRadius: 6,
    }));

    const cfg = {
      type: "scatter",
      data: { datasets },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: INK(), boxWidth: 10, usePointStyle: true } },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label} · ${KES.format(ctx.raw.spend)} total spend`,
            },
          },
        },
        scales: {
          x: { title: { display: true, text: "Spending pattern (PC1)", color: INK() }, grid: { color: GRID() }, ticks: { color: INK() } },
          y: { title: { display: true, text: "PC2", color: INK() }, grid: { color: GRID() }, ticks: { color: INK() } },
        },
      },
    };
    charts.scatter = swap(charts.scatter, "scatter", cfg);
  }

  function renderProfiles(d) {
    const personas = d.personas.slice().sort((a, b) => a.cluster_id - b.cluster_id);
    const datasets = personas.map((p) => ({
      label: p.name,
      data: CATEGORIES.map((c) => p.profile[c]),
      backgroundColor: clusterColor(p.cluster_id),
      borderRadius: 4,
    }));
    const cfg = {
      type: "bar",
      data: { labels: CATEGORIES, datasets },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: INK(), boxWidth: 10 } },
          tooltip: { callbacks: { label: (ctx) => `${ctx.dataset.label}: ${KES.format(ctx.raw)}` } },
        },
        scales: {
          x: { grid: { display: false }, ticks: { color: INK() } },
          y: { grid: { color: GRID() }, ticks: { color: INK(), callback: (v) => NUM.format(v) } },
        },
      },
    };
    charts.profiles = swap(charts.profiles, "profiles", cfg);
  }

  function renderPersonas(d) {
    if (!d.personas.length) {
      $("#persona-grid").innerHTML = `<p class="placeholder">This setting produced no usable segments. Try a different method or value.</p>`;
      return;
    }
    $("#persona-grid").innerHTML = d.personas.map((p) => {
      const color = clusterColor(p.cluster_id);
      const actions = p.actions.map((a) => `<li>${a}</li>`).join("");
      return `
        <article class="persona" style="--seg-color:${color}">
          <div class="persona-head">
            <span class="persona-dot"></span>
            <span class="persona-name">${p.name}</span>
          </div>
          <p class="persona-desc">${p.description}</p>
          <div class="persona-stats">
            <span>Customers <b>${NUM.format(p.size)}</b> (${(p.size_share * 100).toFixed(0)}%)</span>
            <span>Revenue share <b>${(p.revenue_share * 100).toFixed(0)}%</b></span>
            <span>Avg spend <b>${KES.format(p.avg_spend_kes)}</b></span>
          </div>
          <ul class="persona-actions">${actions}</ul>
        </article>`;
    }).join("");
  }

  // --- Score a customer ---------------------------------------------------
  const EXAMPLE = {
    Fresh: 30000, Milk: 2000, Grocery: 2500, Frozen: 4000, Detergents_Paper: 300, Delicassen: 1200,
  };

  function buildSpendForm() {
    $("#spend-grid").innerHTML = CATEGORIES.map((c) => `
      <div class="spend-field">
        <label for="sp-${c}">${c.replace("_", " / ")}</label>
        <input type="number" id="sp-${c}" name="${c}" min="0" step="1" value="0" />
      </div>`).join("");
  }

  $("#fill-example").addEventListener("click", () => {
    CATEGORIES.forEach((c) => { const el = $(`#sp-${c}`); if (el) el.value = EXAMPLE[c] ?? 0; });
  });

  $("#score-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("#score-error").textContent = "";
    const spend = {};
    CATEGORIES.forEach((c) => { spend[c] = Number($(`#sp-${c}`).value || 0); });

    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(spend),
    });
    const d = await res.json();
    if (!res.ok) { $("#score-error").textContent = d.error || "Could not score this customer."; return; }
    renderScoreResult(d);
  });

  function renderScoreResult(d) {
    const color = clusterColor(d.label);
    const actions = d.actions.map((a) => `<li>${a}</li>`).join("");
    $("#score-result").classList.remove("is-empty");
    $("#score-result").innerHTML = `
      <div class="result-seg" style="--seg-color:${color}">
        <h3>${d.segment}</h3>
        <p>${d.description}</p>
      </div>
      <div class="result-figs">
        <div class="result-fig"><div class="rf-value">${KES.format(d.customer_total)}</div><div class="rf-label">Customer annual spend</div></div>
        <div class="result-fig"><div class="rf-value">${KES.format(d.suggested_credit_kes)}</div><div class="rf-label">Suggested M-Pesa credit float</div></div>
      </div>
      <h4 style="margin:0 0 .4rem">Recommended next actions</h4>
      <ul class="result-actions">${actions}</ul>`;
  }

  // --- Method / comparison ------------------------------------------------
  async function loadComparison() {
    const d = await fetch("/api/comparison").then((r) => r.json());
    renderElbow(d);
    renderTable(d);
  }

  function renderElbow(d) {
    const cfg = {
      type: "line",
      data: {
        labels: d.k_values,
        datasets: [{
          label: "Inertia", data: d.inertias,
          borderColor: css("--series-1"), backgroundColor: css("--series-1"),
          borderWidth: 2, tension: 0.25, pointRadius: 4,
        }],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { title: { display: true, text: "Number of segments (K)", color: INK() }, grid: { color: GRID() }, ticks: { color: INK() } },
          y: { title: { display: true, text: "Inertia (lower = tighter)", color: INK() }, grid: { color: GRID() }, ticks: { color: INK() } },
        },
      },
    };
    charts.elbow = swap(charts.elbow, "elbow", cfg);
  }

  function renderTable(d) {
    const best = d.best_kmeans;
    const fmt = (v, dp) => (v === null || v === undefined ? "-" : Number(v).toFixed(dp));
    const rows = d.rows.map((r) => {
      const isBest = r.algorithm === "K-Means" && r.params === best;
      const noise = r.noise_fraction === null || r.noise_fraction === undefined
        ? "" : `${(r.noise_fraction * 100).toFixed(0)}%`;
      return `<tr class="${isBest ? "is-best" : ""}">
        <td>${r.algorithm}</td><td>${r.params}</td>
        <td>${fmt(r.silhouette, 3)}</td>
        <td>${fmt(r.davies_bouldin, 2)}</td>
        <td>${r.calinski_harabasz == null ? "-" : Math.round(r.calinski_harabasz)}</td>
        <td class="dim">${noise}</td>
      </tr>`;
    }).join("");
    $("#comparison-table tbody").innerHTML = rows;
  }

  // --- Chart lifecycle helper --------------------------------------------
  function swap(existing, canvasId, cfg) {
    if (existing) existing.destroy();
    return new Chart(document.getElementById(canvasId).getContext("2d"), cfg);
  }

  // --- Boot ---------------------------------------------------------------
  applyStoredTheme();
  loadOverview();
})();
