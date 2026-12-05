document.addEventListener("DOMContentLoaded", async () => {
  const personalGrid = document.getElementById("personal-activity-grid");
  if (!personalGrid) return;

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

  const [meRes, interestsRes, likesRes, favsRes, historyRes] = await Promise.allSettled([
    window.ScroliAPI.getMe(),
    window.ScroliAPI.getInterests(),
    window.ScroliAPI.getLikes(100, 0),
    window.ScroliAPI.getFavorites(100, 0),
    window.ScroliAPI.getHistory(100, 0)
  ]);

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
});