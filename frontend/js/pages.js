(() => {
  const CATEGORIES = [
    "cinéma",
    "humour",
    "sport",
    "football",
    "cuisine",
    "voyage",
    "technologie",
    "animaux",
    "nature",
    "mode",
    "éducation",
  ];

  function showFeedback(message, isError = false) {
    const el = document.getElementById("auth-feedback") || document.getElementById("page-feedback");
    if (!el) return;
    el.style.display = "block";
    el.textContent = message;
    el.style.borderLeftColor = isError ? "var(--accent-pink)" : "var(--accent-cyan)";
  }

  function renderCategoryChips(containerId, selectedList = []) {
    const wrap = document.getElementById(containerId);
    if (!wrap) return;
    wrap.innerHTML = "";
    const selectedSet = new Set(selectedList.map((c) => String(c).toLowerCase()));

    CATEGORIES.forEach((cat) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn-secondary";
      btn.dataset.category = cat;
      const active = selectedSet.has(cat.toLowerCase());
      btn.textContent = active ? `✓ ${cat}` : cat;
      if (active) {
        btn.style.borderColor = "var(--accent-cyan)";
        btn.style.color = "var(--accent-cyan)";
      }

      btn.addEventListener("click", () => {
        const nowActive = btn.dataset.selected === "true" || active;
        const next = !nowActive;
        btn.dataset.selected = String(next);
        btn.textContent = next ? `✓ ${cat}` : cat;
        btn.style.borderColor = next ? "var(--accent-cyan)" : "rgba(255,255,255,0.1)";
        btn.style.color = next ? "var(--accent-cyan)" : "var(--text-primary)";
      });

      btn.dataset.selected = String(active);
      wrap.appendChild(btn);
    });
  }

  function getSelectedCategories(containerId) {
    const wrap = document.getElementById(containerId);
    if (!wrap) return [];
    return Array.from(wrap.querySelectorAll("button[data-category]"))
      .filter((btn) => btn.dataset.selected === "true")
      .map((btn) => btn.dataset.category);
  }

  // Connexion
  const loginForm = document.getElementById("login-form");
  if (loginForm) {
    loginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const identifier = document.getElementById("login-email").value.trim();
      const password = document.getElementById("login-password").value;

      try {
        const res = await ScroliAPI.request("/api/auth/login", {
          method: "POST",
          auth: false,
          body: {
            email: identifier,
            username: identifier,
            password,
          },
        });
        const token = res.access_token || res.token || "";
        if (token) ScroliAPI.setToken(token);
        ScroliAPI.setCurrentUser(res.user || { username: identifier, email: identifier });
        ScroliAuth.syncHeaderUI();
        showFeedback("Connexion réussie. Redirection vers For You...", false);
        setTimeout(() => {
          window.location.href = "index.html";
        }, 600);
      } catch (err) {
        showFeedback(err.message || "Impossible de se connecter pour le moment.", true);
      }
    });
  }

  // Inscription
  const registerForm = document.getElementById("register-form");
  if (registerForm) {
    renderCategoryChips("register-categories", []);

    registerForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const username = document.getElementById("register-username").value.trim();
      const email = document.getElementById("register-email").value.trim();
      const password = document.getElementById("register-password").value;
      const preferences = getSelectedCategories("register-categories");

      try {
        const res = await ScroliAPI.request("/api/auth/register", {
          method: "POST",
          auth: false,
          body: {
            username,
            email,
            password,
            preferences,
          },
        });
        const token = res.access_token || res.token || "";
        if (token) ScroliAPI.setToken(token);
        ScroliAPI.setCurrentUser(res.user || { username, email, preferences });
        ScroliAuth.syncHeaderUI();
        showFeedback("Compte créé avec succès. Redirection vers For You...", false);
        setTimeout(() => {
          window.location.href = "index.html";
        }, 600);
      } catch (err) {
        showFeedback(err.message || "Inscription impossible pour le moment.", true);
      }
    });
  }

  // Explorer par catégories
  const exploreGrid = document.getElementById("explore-videos-grid");
  const exploreChips = document.getElementById("explore-category-chips");
  if (exploreGrid || exploreChips) {
    let activeCategory = "all";

    async function loadExploreVideos(category = "all") {
      try {
        const query = category && category !== "all" ? `?category=${encodeURIComponent(category)}` : "";
        const data = await ScroliAPI.request(`/api/videos${query}`, { method: "GET" });
        const list = Array.isArray(data) ? data : data.items || data.videos || [];
        exploreGrid.innerHTML = "";
        if (!list.length) {
          exploreGrid.innerHTML = `<div class="card">Aucune vidéo trouvée pour cette catégorie.</div>`;
          return;
        }
        list.forEach((v) => {
          const card = document.createElement("article");
          card.className = "card";
          card.innerHTML = `
            <span class="category-badge">${v.category || "général"}</span>
            <h3 style="margin-top: 10px; font-size: 1.02rem;">${v.title || v.video_id}</h3>
            <p style="margin-top: 6px; color: var(--text-secondary); font-size: 0.86rem;">${v.description || ""}</p>
          `;
          exploreGrid.appendChild(card);
        });
      } catch {
        exploreGrid.innerHTML = `<div class="status-banner">Catalogue indisponible tant que l'API /api/videos n'est pas connectée.</div>`;
      }
    }

    if (exploreChips) {
      const allBtn = document.createElement("button");
      allBtn.type = "button";
      allBtn.className = "btn-primary";
      allBtn.textContent = "Toutes";
      allBtn.addEventListener("click", () => {
        activeCategory = "all";
        loadExploreVideos("all");
      });
      exploreChips.appendChild(allBtn);

      CATEGORIES.forEach((cat) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn-secondary";
        btn.textContent = cat;
        btn.addEventListener("click", () => {
          activeCategory = cat;
          loadExploreVideos(cat);
        });
        exploreChips.appendChild(btn);
      });
    }

    if (exploreGrid) loadExploreVideos(activeCategory);
  }

  // Favoris & Historique
  const favoritesListEl = document.getElementById("favorites-list");
  if (favoritesListEl) {
    ScroliAPI.request("/api/favorites", { method: "GET" })
      .then((data) => {
        const items = Array.isArray(data) ? data : data.items || [];
        if (!items.length) {
          favoritesListEl.innerHTML = `<div class="status-banner">Aucun favori enregistré pour l'instant.</div>`;
          return;
        }
        favoritesListEl.innerHTML = items
          .map(
            (v) => `
          <div class="card" style="margin-bottom: 12px;">
            <span class="category-badge">${v.category || "général"}</span>
            <h3 style="margin-top: 8px;">${v.title || v.video_id}</h3>
            <p style="color: var(--text-secondary); font-size: 0.86rem; margin-top: 4px;">${v.description || ""}</p>
          </div>`
          )
          .join("");
      })
      .catch(() => {
        favoritesListEl.innerHTML = `<div class="status-banner">Favoris indisponibles (connexion requise ou API /api/favorites non démarrée).</div>`;
      });
  }

  const historyListEl = document.getElementById("history-list");
  if (historyListEl) {
    ScroliAPI.request("/api/history", { method: "GET" })
      .then((data) => {
        const items = Array.isArray(data) ? data : data.items || [];
        if (!items.length) {
          historyListEl.innerHTML = `<div class="status-banner">Aucune vidéo visionnée pour l'instant.</div>`;
          return;
        }
        historyListEl.innerHTML = items
          .map(
            (h) => `
          <div class="card" style="margin-bottom: 12px;">
            <div style="display: flex; justify-content: space-between; gap: 10px;">
              <strong>${h.title || h.video_id}</strong>
              <span class="category-badge">${h.category || "général"}</span>
            </div>
            <p style="color: var(--text-secondary); font-size: 0.84rem; margin-top: 6px;">
              Temps visionné : ${h.play_duration ?? 0}s • Watch ratio : ${h.watch_ratio ?? 0}
            </p>
          </div>`
          )
          .join("");
      })
      .catch(() => {
        historyListEl.innerHTML = `<div class="status-banner">Historique indisponible (connexion requise ou API /api/history non démarrée).</div>`;
      });
  }

  // Profil & Préférences
  const profileContainer = document.getElementById("profile-preferences-box");
  if (profileContainer) {
    const user = ScroliAPI.getCurrentUser();
    const currentPrefs = (user && user.preferences) || [];
    renderCategoryChips("profile-category-chips", currentPrefs);

    const savePrefsBtn = document.getElementById("save-preferences-btn");
    if (savePrefsBtn) {
      savePrefsBtn.addEventListener("click", async () => {
        const prefs = getSelectedCategories("profile-category-chips");
        try {
          await ScroliAPI.request("/api/users/me/preferences", {
            method: "PUT",
            body: { preferences: prefs },
          });
          if (user) {
            user.preferences = prefs;
            ScroliAPI.setCurrentUser(user);
          }
          showFeedback("Préférences enregistrées avec succès.", false);
        } catch (err) {
          showFeedback(err.message || "Mise à jour des préférences indisponible via l'API.", true);
        }
      });
    }
  }
})();