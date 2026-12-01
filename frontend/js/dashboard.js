document.addEventListener("DOMContentLoaded", async () => {
  const container = document.getElementById("kpi-grid");
  if (!container) return;

  const token = localStorage.getItem("token");
  const headers = token ? { Authorization: `Bearer ${token}` } : {};

  try {
    const res = await fetch("http://127.0.0.1:8000/api/dashboard/metrics", { headers });
    if (!res.ok) throw new Error("API indisponible");
    const data = await res.json();

    const metrics = [
      { label: "Watch ratio moyen", value: data.avg_watch_ratio ?? "—" },
      { label: "Vidéos vues", value: data.total_views ?? "—" },
      { label: "Utilisateurs actifs", value: data.active_users ?? "—" },
    ];

    container.innerHTML = metrics
      .map((m) => `<div class="card"><h3>${m.label}</h3><p>${m.value}</p></div>`)
      .join("");
  } catch {
    container.innerHTML = `<div class="card"><p>Métriques en attente du backend FastAPI.</p></div>`;
  }
});