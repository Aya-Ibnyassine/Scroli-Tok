const API_BASE = window.location.port === "5500"
  ? "http://127.0.0.1:8000"
  : window.location.origin;

function getToken() {
  return sessionStorage.getItem("access_token");
}

function setToken(token) {
  if (token) sessionStorage.setItem("access_token", token);
  else sessionStorage.removeItem("access_token");
}

async function apiRequest(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (options.body && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  const token = getToken();
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }

  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });

  if (res.status === 401) {
    setToken(null);
    sessionStorage.removeItem("scrolitok_user");
    if (!window.location.pathname.endsWith("login.html")) {
      window.location.href = "login.html";
    }
    throw new Error("Session expirée ou non authentifiée.");
  }

  if (!res.ok) {
    let errMsg = `Erreur HTTP ${res.status}`;
    try {
      const errData = await res.json();
      if (typeof errData.detail === "string") errMsg = errData.detail;
      else if (Array.isArray(errData.detail)) errMsg = errData.detail.map((d) => d.msg).join(", ");
    } catch {}
    throw new Error(errMsg);
  }

  return res.json();
}

window.ScroliAPI = {
  API_BASE,
  getToken,
  setToken,
  resolveMediaUrl(path) {
    if (!path) return "";
    return new URL(path, API_BASE).href;
  },
  register(payload) {
    return apiRequest("/api/auth/register", { method: "POST", body: JSON.stringify(payload) });
  },
  login(payload) {
    return apiRequest("/api/auth/login", { method: "POST", body: JSON.stringify(payload) });
  },
  getMe() {
    return apiRequest("/api/users/me");
  },
  getCategories() {
    return apiRequest("/api/videos/categories");
  },
  getFeed(limit = 20, offset = 0) {
    return apiRequest(`/api/videos/feed?limit=${limit}&offset=${offset}`);
  },
  exploreVideos({ category = "", search = "", limit = 20, offset = 0 } = {}) {
    const params = new URLSearchParams({ limit, offset });
    if (category && category !== "Tout") params.set("category", category);
    if (search) params.set("search", search);
    return apiRequest(`/api/videos/explore?${params.toString()}`);
  },
  sendInteraction(payload) {
    return apiRequest("/api/interactions", { method: "POST", body: JSON.stringify(payload) });
  },
  getFavorites(limit = 50, offset = 0) {
    return apiRequest(`/api/users/me/favorites?limit=${limit}&offset=${offset}`);
  },
  getLikes(limit = 50, offset = 0) {
    return apiRequest(`/api/users/me/likes?limit=${limit}&offset=${offset}`);
  },
  getHistory(limit = 50, offset = 0) {
    return apiRequest(`/api/users/me/history?limit=${limit}&offset=${offset}`);
  },
  getInterests() {
    return apiRequest("/api/users/me/interests");
  },
  updateInterests(interests) {
    return apiRequest("/api/users/me/interests", {
      method: "PUT",
      body: JSON.stringify({ interests })
    });
  },
  getDashboardMetrics(days = 7, topLimit = 5) {
    return apiRequest(`/api/dashboard/metrics?days=${days}&top_limit=${topLimit}`);
  }
};