document.addEventListener("DOMContentLoaded", async () => {
  const page = document.body.dataset.page;
  const fallbackCats =
    window.CATALOG_CATEGORIES_31 ||
    window.AVAILABLE_CATEGORIES || [
      "Technology",
      "Cooking",
      "Sport",
      "Football",
      "Travel",
      "Music",
      "Comedy",
      "Cinema",
      "Education",
      "Gaming",
      "Nature",
      "Animals",
      "Fashion",
      "Beauty",
      "Fitness",
      "Health",
      "Science",
      "Finance",
      "Automotive",
      "Art",
      "Photography",
      "Dance",
      "Books",
      "DIY",
      "Parenting",
      "Home",
      "News",
      "Lifestyle",
      "Animation",
      "Culture",
      "History"
    ];

  async function resolveCategories() {
    if (typeof window.fetchCatalogCategories === "function") {
      return window.fetchCatalogCategories();
    }
    try {
      if (window.ScroliAPI?.getCategories) {
        const cats = await window.ScroliAPI.getCategories();
        if (Array.isArray(cats) && cats.length > 0) return cats;
      }
    } catch {}
    return fallbackCats;
  }

  function renderCards(container, items, emptyText) {
    if (!container) return;
    if (!items || items.length === 0) {
      container.innerHTML = `<p class="grid-meta">${emptyText}</p>`;
      return;
    }
    container.innerHTML = items
      .map((v) => {
        const videoObj = v.video || v;
        const title = videoObj.title || videoObj.caption || `Vidéo ${videoObj.video_id || ""}`;
        const category = videoObj.category || "Général";
        const rawPath = videoObj.video_path || videoObj.src || "";
        const src =
          rawPath && window.ScroliAPI?.resolveMediaUrl
            ? window.ScroliAPI.resolveMediaUrl(rawPath)
            : rawPath;
        const ratioText =
          v.watch_ratio !== undefined ? ` · Watch ratio: ${Number(v.watch_ratio).toFixed(2)}` : "";
        const timeText =
          v.watch_time !== undefined ? ` · Temps: ${Number(v.watch_time).toFixed(1)}s` : "";

        return `
          <article class="grid-card">
            <div class="grid-thumb">
              ${src ? `<video src="${src}" muted preload="metadata"></video>` : ""}
            </div>
            <div class="grid-body">
              <div class="grid-title">${title}</div>
              <div class="grid-meta">${category}${timeText}${ratioText}</div>
            </div>
          </article>
        `;
      })
      .join("");
  }

  if (page === "explore") {
    const filters = document.getElementById("explore-filters");
    const grid = document.getElementById("explore-grid");
    const categories = await resolveCategories();
    const cats = ["Tout", ...categories];

    let activeCat = "Tout";

    async function updateExplore() {
      if (!grid) return;
      try {
        if (window.ScroliAPI?.getToken() && typeof window.ScroliAPI.exploreVideos === "function") {
          const apiVideos = await window.ScroliAPI.exploreVideos({
            category: activeCat === "Tout" ? "" : activeCat,
            limit: 50,
            offset: 0
          });
          renderCards(grid, apiVideos, "Aucune vidéo dans cette catégorie pour le moment.");
          return;
        }
      } catch {}

      const localCatalog = Array.isArray(window.DEMO_CATALOG) ? window.DEMO_CATALOG : [];
      const list =
        activeCat === "Tout"
          ? localCatalog
          : localCatalog.filter((v) => v.category === activeCat);
      renderCards(grid, list, "Aucune vidéo dans cette catégorie pour le moment.");
    }

    if (filters) {
      filters.innerHTML = cats
        .map(
          (c) =>
            `<button type="button" class="cat-chip ${c === activeCat ? "selected" : ""}" data-cat="${c}">${c}</button>`
        )
        .join("");

      filters.querySelectorAll(".cat-chip").forEach((btn) => {
        btn.addEventListener("click", () => {
          activeCat = btn.dataset.cat;
          filters
            .querySelectorAll(".cat-chip")
            .forEach((b) => b.classList.toggle("selected", b.dataset.cat === activeCat));
          updateExplore();
        });
      });
    }

    await updateExplore();
  }

  if (page === "favorites") {
    const grid = document.getElementById("favorites-grid");
    try {
      if (window.ScroliAPI?.getToken() && typeof window.ScroliAPI.getFavorites === "function") {
        const favs = await window.ScroliAPI.getFavorites(100, 0);
        renderCards(grid, favs, "Aucune vidéo en favori. Clique sur ★ dans le fil Pour toi.");
        return;
      }
    } catch {}

    const favIds = new Set(JSON.parse(sessionStorage.getItem("scrolitok_favorites") || "[]"));
    const history = JSON.parse(sessionStorage.getItem("scrolitok_history") || "[]");
    const favItems = history.filter((v) => favIds.has(String(v.video_id)));
    renderCards(grid, favItems, "Aucune vidéo en favori. Clique sur ★ dans le fil Pour toi.");
  }

  if (page === "history") {
    const grid = document.getElementById("history-grid");
    try {
      if (window.ScroliAPI?.getToken() && typeof window.ScroliAPI.getHistory === "function") {
        const hist = await window.ScroliAPI.getHistory(100, 0);
        renderCards(grid, hist, "Ton historique de visionnage est vide.");
        return;
      }
    } catch {}

    const history = JSON.parse(sessionStorage.getItem("scrolitok_history") || "[]");
    renderCards(grid, history, "Ton historique de visionnage est vide.");

    document.getElementById("clear-history-btn")?.addEventListener("click", () => {
      sessionStorage.removeItem("scrolitok_history");
      renderCards(grid, [], "Ton historique de visionnage est vide.");
    });
  }

  if (page === "profile") {
    const rawUser =
      sessionStorage.getItem("scrolitok_user") ||
      localStorage.getItem("scrolitok_user") ||
      '{"username":"Invité"}';
    let user = { username: "Invité" };
    try {
      user = JSON.parse(rawUser);
    } catch {}

    const usernameEl = document.getElementById("profile-username");
    const emailEl = document.getElementById("profile-email");
    if (usernameEl) usernameEl.textContent = user.username || "@utilisateur";
    if (emailEl) emailEl.textContent = user.email || "Session locale";

    const catContainer = document.getElementById("profile-categories");
    const prefsMsg = document.getElementById("prefs-msg");
    const allCats = await resolveCategories();

    let initialInterests = [];
    try {
      if (window.ScroliAPI?.getToken() && typeof window.ScroliAPI.getInterests === "function") {
        const res = await window.ScroliAPI.getInterests();
        if (Array.isArray(res?.interests)) initialInterests = res.interests;
      }
    } catch {}

    if (!initialInterests.length) {
      try {
        initialInterests = JSON.parse(sessionStorage.getItem("scrolitok_interests") || "[]");
      } catch {
        initialInterests = [];
      }
    }

    const savedCats = new Set(initialInterests);

    if (catContainer) {
      catContainer.innerHTML = "";
      allCats.forEach((cat) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = `cat-chip ${savedCats.has(cat) ? "selected" : ""}`;
        chip.textContent = cat;
        chip.addEventListener("click", () => {
          if (savedCats.has(cat)) {
            savedCats.delete(cat);
            chip.classList.remove("selected");
          } else {
            savedCats.add(cat);
            chip.classList.add("selected");
          }
        });
        catContainer.appendChild(chip);
      });
    }

    document.getElementById("save-prefs-btn")?.addEventListener("click", async () => {
      const list = Array.from(savedCats);
      sessionStorage.setItem("scrolitok_interests", JSON.stringify(list));

      try {
        if (window.ScroliAPI?.getToken() && typeof window.ScroliAPI.updateInterests === "function") {
          const updated = await window.ScroliAPI.updateInterests(list);
          const finalList = Array.isArray(updated?.interests) ? updated.interests : list;
          sessionStorage.setItem("scrolitok_interests", JSON.stringify(finalList));
          if (prefsMsg) prefsMsg.textContent = "Préférences enregistrées sur le serveur.";
          return;
        }
      } catch (err) {
        if (prefsMsg) prefsMsg.textContent = err.message;
        return;
      }

      if (prefsMsg) prefsMsg.textContent = "Préférences enregistrées localement.";
    });

    document.getElementById("logout-btn")?.addEventListener("click", () => {
      window.ScroliAPI?.setToken?.(null);
      sessionStorage.removeItem("scrolitok_user");
      sessionStorage.removeItem("scrolitok_interests");
      localStorage.removeItem("token");
      localStorage.removeItem("scrolitok_user");
      window.location.href = "login.html";
    });
  }
});