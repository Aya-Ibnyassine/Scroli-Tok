const ScroliAPI = (() => {
  const DEFAULT_BASE_URL = "http://127.0.0.1:8000";
  const TOKEN_KEY = "scrolitok_token";
  const USER_KEY = "scrolitok_user";

  function getBaseUrl() {
    if (window.SCROLITOK_API_URL) {
      return window.SCROLITOK_API_URL.replace(/\/+$/, "");
    }
    if (window.location.protocol.startsWith("http") && window.location.port && window.location.port !== "5500") {
      return window.location.origin;
    }
    return DEFAULT_BASE_URL;
  }

  function getToken() {
    return localStorage.getItem(TOKEN_KEY) || "";
  }

  function setToken(token) {
    if (token) {
      localStorage.setItem(TOKEN_KEY, token);
    } else {
      localStorage.removeItem(TOKEN_KEY);
    }
  }

  function getCurrentUser() {
    const raw = localStorage.getItem(USER_KEY);
    if (!raw) return null;
    try {
      return JSON.parse(raw);
    } catch {
      return null;
    }
  }

  function setCurrentUser(user) {
    if (user) {
      localStorage.setItem(USER_KEY, JSON.stringify(user));
    } else {
      localStorage.removeItem(USER_KEY);
    }
  }

  async function request(path, { method = "GET", body = null, auth = true } = {}) {
    const headers = {
      "Content-Type": "application/json",
    };

    const token = getToken();
    if (auth && token) {
      headers["Authorization"] = `Bearer ${token}`;
    }

    const options = { method, headers };
    if (body !== null && method !== "GET") {
      options.body = JSON.stringify(body);
    }

    const url = `${getBaseUrl()}${path}`;
    const response = await fetch(url, options);

    let data = null;
    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
      data = await response.json();
    } else {
      const text = await response.text();
      data = text ? { detail: text } : null;
    }

    if (!response.ok) {
      const message = (data && (data.detail || data.message)) || `Erreur HTTP ${response.status}`;
      const error = new Error(message);
      error.status = response.status;
      error.data = data;
      throw error;
    }

    return data;
  }

  // Catalogue de secours local uniquement quand l'API n'est pas encore démarrée
  function getFallbackFeed() {
    return [
      {
        video_id: "demo_001",
        title: "Coup franc en pleine lucarne",
        description: "Action rapide sur terrain synthétique avec ralenti dynamique.",
        category: "football",
        tags: ["#football", "#sport", "#but"],
        duration: 14,
        video_path: "assets/videos/demo_001.mp4",
        thumbnail_path: "assets/thumbnails/demo_001.jpg",
        reason: "Démo locale (API non connectée)",
        liked: false,
        favorited: false,
      },
      {
        video_id: "demo_002",
        title: "Pâtes crémeuses express en 10 min",
        description: "Recette rapide et gourmande filmée en format vertical.",
        category: "cuisine",
        tags: ["#cuisine", "#recette", "#rapide"],
        duration: 18,
        video_path: "assets/videos/demo_002.mp4",
        thumbnail_path: "assets/thumbnails/demo_002.jpg",
        reason: "Démo locale (API non connectée)",
        liked: false,
        favorited: false,
      },
      {
        video_id: "demo_003",
        title: "Coucher de soleil sur les dunes",
        description: "Lumière dorée et vent doux en fin de journée.",
        category: "voyage",
        tags: ["#voyage", "#nature", "#maroc"],
        duration: 15,
        video_path: "assets/videos/demo_003.mp4",
        thumbnail_path: "assets/thumbnails/demo_003.jpg",
        reason: "Démo locale (API non connectée)",
        liked: false,
        favorited: false,
      },
    ];
  }

  async function fetchFeed({ limit = 15, offset = 0 } = {}) {
    try {
      return await request(`/api/feed?limit=${limit}&offset=${offset}`, { method: "GET" });
    } catch {
      return {
        items: getFallbackFeed(),
        source: "fallback_local",
      };
    }
  }

  async function sendInteraction(payload) {
    try {
      return await request("/api/interactions", {
        method: "POST",
        body: payload,
      });
    } catch {
      return { ok: false, offline: true };
    }
  }

  async function toggleLike(videoId) {
    return request(`/api/videos/${encodeURIComponent(videoId)}/like`, {
      method: "POST",
    });
  }

  async function toggleFavorite(videoId) {
    return request(`/api/videos/${encodeURIComponent(videoId)}/favorite`, {
      method: "POST",
    });
  }

  return {
    getBaseUrl,
    getToken,
    setToken,
    getCurrentUser,
    setCurrentUser,
    request,
    fetchFeed,
    sendInteraction,
    toggleLike,
    toggleFavorite,
  };
})();