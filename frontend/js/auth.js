const AVAILABLE_CATEGORIES = [
  "Comédie",
  "Tech & IA",
  "Cuisine",
  "Sport",
  "Voyage",
  "Musique",
  "Gaming",
  "Éducation",
  "Mode & Style",
  "Animaux",
  "Art & Design",
  "Cinéma"
];

document.addEventListener("DOMContentLoaded", () => {
  const tabs = document.querySelectorAll(".auth-tab");
  const loginForm = document.getElementById("login-form");
  const registerForm = document.getElementById("register-form");
  const categoryPicker = document.getElementById("category-picker");
  const msgEl = document.getElementById("auth-message");
  const guestBtn = document.getElementById("guest-btn");

  const selectedCategories = new Set();

  function switchTab(mode) {
    tabs.forEach((t) => t.classList.toggle("active", t.dataset.tab === mode));
    if (loginForm && registerForm) {
      loginForm.classList.toggle("hidden", mode !== "login");
      registerForm.classList.toggle("hidden", mode !== "register");
    }
    if (msgEl) msgEl.textContent = "";
  }

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => switchTab(tab.dataset.tab));
  });

  const params = new URLSearchParams(window.location.search);
  if (params.get("mode") === "register") {
    switchTab("register");
  }

  // Génération des puces de catégories
  if (categoryPicker) {
    AVAILABLE_CATEGORIES.forEach((cat) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "cat-chip";
      chip.textContent = cat;
      chip.addEventListener("click", () => {
        if (selectedCategories.has(cat)) {
          selectedCategories.delete(cat);
          chip.classList.remove("selected");
        } else {
          selectedCategories.add(cat);
          chip.classList.add("selected");
        }
      });
      categoryPicker.appendChild(chip);
    });
  }

  // Soumission Connexion
  if (loginForm) {
    loginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const identifier = document.getElementById("login-email").value.trim();
      const password = document.getElementById("login-password").value;

      try {
        if (window.ScroliAPI?.login) {
          const res = await window.ScroliAPI.login({ identifier, password });
          localStorage.setItem("token", res.access_token || "local-session");
          localStorage.setItem("scrolitok_user", JSON.stringify(res.user || { username: identifier }));
        } else {
          localStorage.setItem("token", "local-session");
          localStorage.setItem("scrolitok_user", JSON.stringify({ username: identifier }));
        }
        window.location.href = "index.html";
      } catch (err) {
        msgEl.textContent = err.message || "Identifiants invalides.";
      }
    });
  }

  // Soumission Inscription avec préférences de catégories
  if (registerForm) {
    registerForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const username = document.getElementById("reg-username").value.trim();
      const email = document.getElementById("reg-email").value.trim();
      const password = document.getElementById("reg-password").value;

      if (selectedCategories.size < 3) {
        msgEl.textContent = "Sélectionne au moins 3 catégories pour personnaliser ton fil.";
        return;
      }

      const categories = Array.from(selectedCategories);
      const payload = { username, email, password, categories };

      try {
        if (window.ScroliAPI?.register) {
          const res = await window.ScroliAPI.register(payload);
          localStorage.setItem("token", res.access_token || "local-session");
          localStorage.setItem("scrolitok_user", JSON.stringify(res.user || payload));
        } else {
          localStorage.setItem("token", "local-session");
          localStorage.setItem("scrolitok_user", JSON.stringify(payload));
        }
        localStorage.setItem("scrolitok_categories", JSON.stringify(categories));
        window.location.href = "index.html";
      } catch (err) {
        msgEl.textContent = err.message || "Impossible de créer le compte.";
      }
    });
  }

  if (guestBtn) {
    guestBtn.addEventListener("click", () => {
      localStorage.setItem("scrolitok_user", JSON.stringify({ username: "Invité", guest: true }));
      window.location.href = "index.html";
    });
  }
});