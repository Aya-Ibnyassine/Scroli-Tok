document.addEventListener("DOMContentLoaded", async () => {
  const kpiGrid = document.getElementById("kpi-grid");
  const canvas = document.getElementById("metrics-chart");
  if (!kpiGrid || !canvas) return;

  let metrics = null;
  try {
    const res = await fetch("http://127.0.0.1:8000/api/evaluation/metrics");
    if (res.ok) metrics = await res.json();
  } catch {
    metrics = null;
  }

  if (!metrics) {
    kpiGrid.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Statut des métriques d'évaluation</div>
        <div class="kpi-value" style="font-size:1.1rem;color:#ff0050;">En attente des résultats modèles</div>
      </div>
    `;
    return;
  }

  kpiGrid.innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Precision@10</div><div class="kpi-value">${metrics.precision_at_10 ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Recall@10</div><div class="kpi-value">${metrics.recall_at_10 ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">NDCG@10</div><div class="kpi-value">${metrics.ndcg_at_10 ?? "—"}</div></div>
  `;

  if (window.Chart && metrics.models) {
    new Chart(canvas, {
      type: "bar",
      data: {
        labels: metrics.models.map((m) => m.name),
        datasets: [
          {
            label: "NDCG@10",
            data: metrics.models.map((m) => m.ndcg),
            backgroundColor: "#00f2ea"
          },
          {
            label: "Recall@10",
            data: metrics.models.map((m) => m.recall),
            backgroundColor: "#ff0050"
          }
        ]
      },
      options: {
        responsive: true,
        plugins: { legend: { labels: { color: "#ffffff" } } },
        scales: {
          x: { ticks: { color: "#a1a1aa" } },
          y: { ticks: { color: "#a1a1aa" }, beginAtZero: true }
        }
      }
    });
  }
});