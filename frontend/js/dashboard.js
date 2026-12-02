document.addEventListener("DOMContentLoaded", async () => {
  const kpiGrid = document.getElementById("kpi-grid");
  const canvas = document.getElementById("metrics-chart");
  const offlineBox = document.getElementById("offline-metrics-section");
  const onlineListBox = document.getElementById("online-rankings");
  if (!kpiGrid || !canvas) return;

  if (!window.ScroliAPI?.getToken()) {
    window.location.href = "login.html";
    return;
  }

  let metrics = null;
  try {
    metrics = await window.ScroliAPI.getDashboardMetrics(7, 5);
  } catch {
    metrics = null;
  }

  if (offlineBox) {
    offlineBox.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Évaluation scientifique Offline (KuaiRec Big Matrix)</div>
        <div class="kpi-value" style="font-size:1rem;color:#ff0050;">Résultats indisponibles</div>
        <p class="grid-meta" style="margin-top:0.4rem;">
          Les métriques offline (Precision@K, Recall@K, NDCG@K, F1@K, Coverage, RMSE/MAE) proviennent exclusivement des expérimentations vérifiées.
        </p>
      </div>
    `;
  }

  if (!metrics || !metrics.summary) {
    kpiGrid.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Statistiques Online (Application ScroliTok)</div>
        <div class="kpi-value" style="font-size:1.1rem;color:#ff0050;">Résultats indisponibles</div>
      </div>
    `;
    return;
  }

  const s = metrics.summary;
  const fmt = (val, digits = 2) =>
    typeof val === "number" && Number.isFinite(val) ? val.toFixed(digits) : "Résultats indisponibles";

  kpiGrid.innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Utilisateurs (Online)</div><div class="kpi-value">${s.total_users ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Vidéos catalogue</div><div class="kpi-value">${s.total_videos ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Interactions totales</div><div class="kpi-value">${s.total_interactions ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Vues + Replays</div><div class="kpi-value">${s.total_views ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Skips</div><div class="kpi-value">${s.total_skips ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Likes actifs</div><div class="kpi-value">${s.total_likes ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Favoris actifs</div><div class="kpi-value">${s.total_favorites ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Watch ratio moyen</div><div class="kpi-value">${fmt(s.avg_watch_ratio, 4)}</div></div>
  `;

  if (onlineListBox) {
    const topCats = Array.isArray(metrics.top_categories) ? metrics.top_categories : [];
    const topVids = Array.isArray(metrics.top_videos) ? metrics.top_videos : [];

    onlineListBox.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Top catégories (Online — vues)</div>
        <ul style="margin-top:0.5rem;padding-left:1.1rem;">
          ${
            topCats.length
              ? topCats.map((c) => `<li>${c.category} : ${c.views}</li>`).join("")
              : "<li>Résultats indisponibles</li>"
          }
        </ul>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Top vidéos (Online — vues)</div>
        <ul style="margin-top:0.5rem;padding-left:1.1rem;">
          ${
            topVids.length
              ? topVids.map((v) => `<li>${v.title} (${v.video_id}) : ${v.views}</li>`).join("")
              : "<li>Résultats indisponibles</li>"
          }
        </ul>
      </div>
    `;
  }

  const daily = Array.isArray(metrics.daily_interactions) ? metrics.daily_interactions : [];
  if (window.Chart && daily.length > 0) {
    new Chart(canvas, {
      type: "line",
      data: {
        labels: daily.map((d) => d.day),
        datasets: [
          {
            label: "Vues",
            data: daily.map((d) => d.views ?? 0),
            borderColor: "#00f2ea",
            backgroundColor: "rgba(0, 242, 234, 0.2)",
            tension: 0.25
          },
          {
            label: "Skips",
            data: daily.map((d) => d.skips ?? 0),
            borderColor: "#ff0050",
            backgroundColor: "rgba(255, 0, 80, 0.2)",
            tension: 0.25
          },
          {
            label: "Likes",
            data: daily.map((d) => d.likes ?? 0),
            borderColor: "#ffffff",
            backgroundColor: "rgba(255, 255, 255, 0.2)",
            tension: 0.25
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