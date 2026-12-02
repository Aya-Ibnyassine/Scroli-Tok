const CATALOG_CATEGORIES_31 = [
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

async function fetchCatalogCategories() {
  try {
    if (window.ScroliAPI && typeof window.ScroliAPI.getCategories === "function") {
      const cats = await window.ScroliAPI.getCategories();
      if (Array.isArray(cats) && cats.length > 0) {
        window.AVAILABLE_CATEGORIES = cats;
        return cats;
      }
    }
  } catch {
    // Repli sur la liste de 31 catégories si l'API n'est pas disponible
  }
  window.AVAILABLE_CATEGORIES = CATALOG_CATEGORIES_31;
  return CATALOG_CATEGORIES_31;
}

window.CATALOG_CATEGORIES_31 = CATALOG_CATEGORIES_31;
window.fetchCatalogCategories = fetchCatalogCategories;

document.addEventListener("DOMContentLoaded", async () => {
  const tabs = document.querySelectorAll(".auth-tab");
  const loginForm = document.getElementById("login-form");
  const registerForm = document.getElementById("register-form");
  const categoryPicker = document.getElementById("category-picker");
  const msgEl = document.getElementById("auth-message");
  const guestBtn = document.getElementById("guest-btn");
  if (guestBtn) guestBtn.classList.add("hidden");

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

  if (categoryPicker) {
    const categoriesList = await fetchCatalogCategories();
    categoryPicker.innerHTML = "";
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
      if (msgEl) msgEl.textContent = err.message;
    }
  });

  // Inscription : POST /api/auth/register -> login -> PUT /api/users/me/interests
  registerForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const username = document.getElementById("reg-username").value.trim();
    const email = document.getElementById("reg-email").value.trim();
    const password = document.getElementById("reg-password").value;

    if (password.length < 8) {
      if (msgEl) msgEl.textContent = "Le mot de passe doit contenir au moins 8 caractères.";
      return;
    }

    try {
      await window.ScroliAPI.register({ username, email, password });
      const loginData = await window.ScroliAPI.login({ email, password });
      window.ScroliAPI.setToken(loginData.access_token);
      sessionStorage.setItem("scrolitok_user", JSON.stringify(loginData.user));

      const interests = Array.from(selectedCategories);
      if (interests.length > 0) {
        const res = await window.ScroliAPI.updateInterests(interests);
        sessionStorage.setItem("scrolitok_interests", JSON.stringify(res.interests || interests));
      } else {
        sessionStorage.setItem("scrolitok_interests", JSON.stringify([]));
      }

      window.location.href = "index.html";
    } catch (err) {
      if (msgEl) msgEl.textContent = err.message;
    }
  });
});