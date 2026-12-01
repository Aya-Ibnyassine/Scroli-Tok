const ScroliAuth = (() => {
  function logout() {
    ScroliAPI.setToken("");
    ScroliAPI.setCurrentUser(null);
    window.location.href = "login.html";
  }

  function syncHeaderUI() {
    const user = ScroliAPI.getCurrentUser();
    const token = ScroliAPI.getToken();
    const isAuthenticated = Boolean(token || user);

    const statusEl = document.getElementById("sidebar-user-status");
    const loginBtn = document.getElementById("nav-login-btn");
    const registerBtn = document.getElementById("nav-register-btn");
    const logoutBtn = document.getElementById("nav-logout-btn");
    const mobileAuthLink = document.getElementById("mobile-auth-link");

    if (statusEl) {
      if (isAuthenticated && user) {
        statusEl.textContent = `Connecté : ${user.username || user.email || "Utilisateur"}`;
      } else if (isAuthenticated) {
        statusEl.textContent = "Session active";
      } else {
        statusEl.textContent = "Mode invité • Scrolli 3la goustek";
      }
    }

    if (loginBtn) loginBtn.style.display = isAuthenticated ? "none" : "inline-block";
    if (registerBtn) registerBtn.style.display = isAuthenticated ? "none" : "inline-block";
    if (logoutBtn) logoutBtn.style.display = isAuthenticated ? "inline-block" : "none";

    if (mobileAuthLink) {
      if (isAuthenticated) {
        mobileAuthLink.textContent = "Profil";
        mobileAuthLink.href = "profile.html";
      } else {
        mobileAuthLink.textContent = "Connexion";
        mobileAuthLink.href = "login.html";
      }
    }

    if (logoutBtn && !logoutBtn.dataset.bound) {
      logoutBtn.dataset.bound = "true";
      logoutBtn.addEventListener("click", logout);
    }
  }

  document.addEventListener("DOMContentLoaded", syncHeaderUI);

  return {
    logout,
    syncHeaderUI,
  };
})();