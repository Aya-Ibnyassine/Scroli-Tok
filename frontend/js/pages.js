document.addEventListener("DOMContentLoaded", () => {
  const page = document.body.dataset.page;

  function renderCards(container, items, emptyText) {
    if (!container) return;
    if (!items || items.length === 0) {
      container.innerHTML = `<p class="grid-meta">${emptyText}</p>`;
      return;
    }
    container.innerHTML = items
      .map(
        (v) => `
        <article class="grid-card">
          <div class="grid-thumb">
            <video src="${v.src}" muted preload="metadata"></video>
          </div>
          <div class="grid-body">
            <div class="grid-title">${v.caption || "Vidéo #" + v.video_id}</div>
            <div class="grid-meta">${v.author || "@createur"} · ${v.category || "Général"}${
          v.watch_ratio !== undefined ? ` · Watch ratio: ${v.watch_ratio}` : ""
        }</div>
          </div>
        </article>
      `
      )
      .join("");
  }

  if (page === "explore") {
    const filters = document.getElementById("explore-filters");
    const grid = document.getElementById("explore-grid");
    const cats = ["Tout", ...(window.AVAILABLE_CATEGORIES || ["Tech & IA", "Cuisine", "Voyage", "Sport", "Comédie"])];
    const sample = [
      { video_id: "101", author: "@aya_ai", category: "Tech & IA", caption: "Recommandation hybride", src: "assets/videos/sample1.mp4" },
      { video_id: "102", author: "@chef_fes", category: "Cuisine", caption: "Tajine express", src: "assets/videos/sample2.mp4" },
      { video_id: "103", author: "@atlas_vibes", category: "Voyage", caption: "Escapade nord", src: "assets/videos/sample3.mp4" }
    ];

    let activeCat = "Tout";
    function updateExplore() {
      const list = activeCat === "Tout" ? sample : sample.filter((v) => v.category === activeCat);
      renderCards(grid, list, "Aucune vidéo dans cette catégorie pour le moment.");
    }

    filters.innerHTML = cats
      .map((c) => `<button type="button" class="cat-chip ${c === activeCat ? "selected" : ""}" data-cat="${c}">${c}</button>`)
      .join("");

    filters.querySelectorAll(".cat-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeCat = btn.dataset.cat;
        filters.querySelectorAll(".cat-chip").forEach((b) => b.classList.toggle("selected", b.dataset.cat === activeCat));
        updateExplore();
      });
    });

    updateExplore();
  }

  if (page === "favorites") {
    const favIds = new Set(JSON.parse(localStorage.getItem("scrolitok_favorites") || "[]"));
    const history = JSON.parse(localStorage.getItem("scrolitok_history") || "[]");
    const favItems = history.filter((v) => favIds.has(String(v.video_id)));
    renderCards(
      document.getElementById("favorites-grid"),
      favItems,
      "Aucune vidéo en favori. Clique sur ★ dans le fil Pour toi."
    );
  }

  if (page === "history") {
    const grid = document.getElementById("history-grid");
    const history = JSON.parse(localStorage.getItem("scrolitok_history") || "[]");
    renderCards(grid, history, "Ton historique de visionnage est vide.");

    document.getElementById("clear-history-btn")?.addEventListener("click", () => {
      localStorage.removeItem("scrolitok_history");
      renderCards(grid, [], "Ton historique de visionnage est vide.");
    });
  }

  if (page === "profile") {
    const user = JSON.parse(localStorage.getItem("scrolitok_user") || '{"username":"Invité"}');
    document.getElementById("profile-username").textContent = user.username || "@utilisateur";
    document.getElementById("profile-email").textContent = user.email || "Session locale";

    const catContainer = document.getElementById("profile-categories");
    const savedCats = new Set(JSON.parse(localStorage.getItem("scrolitok_categories") || "[]"));
    const allCats = window.AVAILABLE_CATEGORIES || ["Tech & IA", "Cuisine", "Voyage", "Sport", "Comédie", "Musique"];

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

    document.getElementById("save-prefs-btn")?.addEventListener("click", () => {
      localStorage.setItem("scrolitok_categories", JSON.stringify(Array.from(savedCats)));
      document.getElementById("prefs-msg").textContent = "Préférences enregistrées.";
    });

    document.getElementById("logout-btn")?.addEventListener("click", () => {
      localStorage.removeItem("token");
      localStorage.removeItem("scrolitok_user");
      window.location.href = "login.html";
    });
  }
});