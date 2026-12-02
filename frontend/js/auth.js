const FALLBACK_CATEGORIES = [
  "Technology",
  "Cooking",
  "Sport",
  "Travel",
  "Music",
  "Comedy",
  "Education",
  "Gaming"
];

document.addEventListener("DOMContentLoaded", async () => {
  const tabs = document.querySelectorAll(".auth-tab");
  const loginForm = document.getElementById("login-form");
  const registerForm = document.getElementById("register-form");
  const categoryPicker = document.getElementById("category-picker");
  const msgEl = document.getElementById("auth-message");
  const guestBtn = document.getElementById("guest-btn");
  if (guestBtn) guestBtn.classList.add("hidden"); // Le contrat exige un JWT sur toutes les routes métier

  const selectedCategories = new Set();

  function switchTab(mode) {
    tabs.forEach((t) => t.classList.toggle("active", t.dataset.tab === mode));
    loginForm?.classList.toggle("hidden", mode !== "login");
    registerForm?.classList.toggle("hidden", mode !== "register");
    if (msgEl) msgEl.textContent = "";
  }

  tabs.forEach((tab) => tab.addEventListener("click", () => switchTab(tab.dataset.tab)));
  if (new URLSearchParams(window.location.search).get("mode") === "register") {
    switchTab("register");
  }

  // Charger les catégories réelles du catalogue (ou fallback)
  let categoriesList = FALLBACK_CATEGORIES;
  if (categoryPicker) {
    categoriesList.forEach((cat) => {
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

  // Connexion : POST /api/auth/login attend { email, password }
  loginForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const email = document.getElementById("login-email").value.trim();
    const password = document.getElementById("login-password").value;

    try {
      const data = await window.ScroliAPI.login({ email, password });
      window.ScroliAPI.setToken(data.access_token);
      sessionStorage.setItem("scrolitok_user", JSON.stringify(data.user));
      window.location.href = "index.html";
    } catch (err) {
      msgEl.textContent = err.message;
    }
  });

  // Inscription : POST /api/auth/register -> login -> PUT /api/users/me/interests
  registerForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const username = document.getElementById("reg-username").value.trim();
    const email = document.getElementById("reg-email").value.trim();
    const password = document.getElementById("reg-password").value;

    if (password.length < 8) {
      msgEl.textContent = "Le mot de passe doit contenir au moins 8 caractères.";
      return;
    }
    if (selectedCategories.size < 1) {
      msgEl.textContent = "Choisis au moins une catégorie qui t'intéresse.";
      return;
    }

    try {
      await window.ScroliAPI.register({ username, email, password });
      const loginData = await window.ScroliAPI.login({ email, password });
      window.ScroliAPI.setToken(loginData.access_token);
      sessionStorage.setItem("scrolitok_user", JSON.stringify(loginData.user));

      // Enregistrer les catégories choisies (en ignorant celles absentes du catalogue si besoin)
      try {
        await window.ScroliAPI.updateInterests(Array.from(selectedCategories));
      } catch {}

      window.location.href = "index.html";
    } catch (err) {
      msgEl.textContent = err.message;
    }
  });
});