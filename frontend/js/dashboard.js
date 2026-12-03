document.addEventListener("DOMContentLoaded", async () => {
  const personalGrid = document.getElementById("personal-activity-grid");
  const offlineBox = document.getElementById("offline-metrics-section");
  const kpiGrid = document.getElementById("kpi-grid");
  const canvas = document.getElementById("metrics-chart");
  const onlineListBox = document.getElementById("online-rankings");
  if (!kpiGrid || !canvas) return;

  if (!window.ScroliAPI?.getToken()) {
    window.location.href = "login.html";
    return;
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // Chargement parallèle : données personnelles + métriques globales online
  const [meRes, interestsRes, likesRes, favsRes, historyRes, metricsRes] = await Promise.allSettled([
    window.ScroliAPI.getMe(),
    window.ScroliAPI.getInterests(),
    window.ScroliAPI.getLikes(100, 0),
    window.ScroliAPI.getFavorites(100, 0),
    window.ScroliAPI.getHistory(100, 0),
    window.ScroliAPI.getDashboardMetrics(7, 5)
  ]);

  // 1. Bloc "Mon activité personnelle"
  if (personalGrid) {
    const user = meRes.status === "fulfilled" ? meRes.value : null;
    const interests =
      interestsRes.status === "fulfilled" && Array.isArray(interestsRes.value?.interests)
        ? interestsRes.value.interests
        : [];
    const likes = likesRes.status === "fulfilled" && Array.isArray(likesRes.value) ? likesRes.value : [];
    const favorites = favsRes.status === "fulfilled" && Array.isArray(favsRes.value) ? favsRes.value : [];
    const history = historyRes.status === "fulfilled" && Array.isArray(historyRes.value) ? historyRes.value : [];

    const totalPersonalWatchSec = history.reduce(
      (acc, item) => acc + (Number(item.watch_time) || 0),
      0
    );
    const avgPersonalRatio = history.length
      ? history.reduce((acc, item) => acc + (Number(item.watch_ratio) || 0), 0) / history.length
      : null;

    const interestsText = interests.length
      ? interests.map((c) => escapeHtml(c)).join(", ")
      : "Aucune préférence enregistrée";

    personalGrid.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Compte connecté</div>
        <div class="kpi-value" style="font-size:1.15rem;">${escapeHtml(user?.username || "Utilisateur")}</div>
        <div class="grid-meta">${escapeHtml(user?.email || "")}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Mes vidéos visionnées</div>
        <div class="kpi-value">${history.length}</div>
        <div class="grid-meta">Temps cumulé : ${totalPersonalWatchSec.toFixed(1)} s</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Mes Likes / Favoris</div>
        <div class="kpi-value">${likes.length} ♥ · ${favorites.length} ★</div>
        <div class="grid-meta">Ratio moyen : ${avgPersonalRatio !== null ? avgPersonalRatio.toFixed(2) : "—"}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Mes catégories préférées (${interests.length})</div>
        <div class="grid-meta" style="margin-top:0.4rem;color:#ffffff;">${interestsText}</div>
      </div>
    `;
  }

  // 2. Bloc "Évaluation scientifique Offline" (aucune métrique inventée)
  if (offlineBox) {
    offlineBox.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">KuaiRec Big Matrix — Modèles Offline</div>
        <div class="kpi-value" style="font-size:1rem;color:#ff0050;">Résultats indisponibles</div>
        <p class="grid-meta" style="margin-top:0.4rem;">
          Les métriques scientifiques offline (Precision@K, Recall@K, NDCG@K, F1@K, Coverage, RMSE/MAE) proviennent exclusivement des évaluations expérimentales vérifiées.
        </p>
      </div>
    `;
  }

  // 3. Bloc "Statistiques globales Online" (GET /api/dashboard/metrics)
  const metrics = metricsRes.status === "fulfilled" ? metricsRes.value : null;

  if (!metrics || !metrics.summary) {
    kpiGrid.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Statistiques globales Online</div>
        <div class="kpi-value" style="font-size:1.1rem;color:#ff0050;">Résultats indisponibles</div>
      </div>
    `;
    return;
  }

  const s = metrics.summary;
  const fmt = (val, digits = 2) =>
    typeof val === "number" && Number.isFinite(val) ? val.toFixed(digits) : "Résultats indisponibles";

  kpiGrid.innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Utilisateurs (Total)</div><div class="kpi-value">${s.total_users ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Vidéos catalogue</div><div class="kpi-value">${s.total_videos ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Interactions totales</div><div class="kpi-value">${s.total_interactions ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Vues + Replays</div><div class="kpi-value">${s.total_views ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Skips</div><div class="kpi-value">${s.total_skips ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Likes actifs (Global)</div><div class="kpi-value">${s.total_likes ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Favoris actifs (Global)</div><div class="kpi-value">${s.total_favorites ?? "—"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Watch ratio moyen</div><div class="kpi-value">${fmt(s.avg_watch_ratio, 4)}</div></div>
  `;

  if (onlineListBox) {
    const topCats = Array.isArray(metrics.top_categories) ? metrics.top_categories : [];
    const topVids = Array.isArray(metrics.top_videos) ? metrics.top_videos : [];

    onlineListBox.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Top catégories (Global — vues)</div>
        <ul style="margin-top:0.5rem;padding-left:1.1rem;">
          ${
            topCats.length
              ? topCats.map((c) => `<li>${escapeHtml(c.category)} : ${c.views}</li>`).join("")
              : "<li>Résultats indisponibles</li>"
          }
        </ul>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Top vidéos (Global — vues)</div>
        <ul style="margin-top:0.5rem;padding-left:1.1rem;">
          ${
            topVids.length
              ? topVids.map((v) => `<li>${escapeHtml(v.title)} (${escapeHtml(v.video_id)}) : ${v.views}</li>`).join("")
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