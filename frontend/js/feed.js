document.addEventListener("DOMContentLoaded", async () => {
  const viewport = document.getElementById("feed-viewport");
  if (!viewport) return;

  let isMuted = true;
  const preferredCats = JSON.parse(localStorage.getItem("scrolitok_categories") || "[]");
  const favorites = new Set(JSON.parse(localStorage.getItem("scrolitok_favorites") || "[]"));
  const liked = new Set(JSON.parse(localStorage.getItem("scrolitok_likes") || "[]"));

  // Récupération des vidéos depuis l'API ou fallback local
  let videos = [];
  try {
    if (window.ScroliAPI?.getRecommendations) {
      videos = await window.ScroliAPI.getRecommendations(preferredCats);
    }
  } catch {
    videos = [];
  }

  if (!videos || videos.length === 0) {
    videos = [
      {
        video_id: "101",
        author: "@aya_ai",
        category: preferredCats[0] || "Tech & IA",
        caption: "Comment fonctionne un système de recommandation vidéo en temps réel.",
        src: "assets/videos/sample1.mp4",
        likes: 1240
      },
      {
        video_id: "102",
        author: "@chef_fes",
        category: preferredCats[1] || "Cuisine",
        caption: "Recette rapide en 30 secondes chrono.",
        src: "assets/videos/sample2.mp4",
        likes: 890
      },
      {
        video_id: "103",
        author: "@atlas_vibes",
        category: preferredCats[2] || "Voyage",
        caption: "Coucher de soleil sur la côte méditerranéenne.",
        src: "assets/videos/sample3.mp4",
        likes: 2150
      }
    ];
  }

  function saveState() {
    localStorage.setItem("scrolitok_favorites", JSON.stringify(Array.from(favorites)));
    localStorage.setItem("scrolitok_likes", JSON.stringify(Array.from(liked)));
  }

  function recordHistory(video, watchRatio) {
    const history = JSON.parse(localStorage.getItem("scrolitok_history") || "[]");
    const filtered = history.filter((item) => item.video_id !== video.video_id);
    filtered.unshift({
      ...video,
      watch_ratio: Number(watchRatio.toFixed(2)),
      watched_at: new Date().toISOString()
    });
    localStorage.setItem("scrolitok_history", JSON.stringify(filtered.slice(0, 50)));

    if (window.ScroliAPI?.logInteraction) {
      window.ScroliAPI.logInteraction({
        video_id: video.video_id,
        watch_ratio: Number(watchRatio.toFixed(2))
      }).catch(() => {});
    }
  }

  viewport.innerHTML = videos
    .map((v) => {
      const isLiked = liked.has(String(v.video_id));
      const isSaved = favorites.has(String(v.video_id));
      return `
        <section class="video-slide" data-video-id="${v.video_id}">
          <div class="player-card">
            <div class="player-top-bar">
              <span class="pill-badge"># ${v.category || "Tendance"}</span>
              <button type="button" class="mute-btn" title="Son">${isMuted ? "🔇" : "🔊"}</button>
            </div>

            <video src="${v.src}" loop playsinline ${isMuted ? "muted" : ""}></video>

            <div class="player-overlay">
              <div class="video-author">${v.author || "@createur"}</div>
              <p class="video-caption">${v.caption || ""}</p>
            </div>

            <div class="progress-track">
              <div class="progress-fill"></div>
            </div>
          </div>

          <div class="action-rail">
            <div class="action-item">
              <button type="button" class="action-btn like-btn ${isLiked ? "liked" : ""}" data-id="${v.video_id}">♥</button>
              <span class="action-count">${(v.likes || 0) + (isLiked ? 1 : 0)}</span>
            </div>
            <div class="action-item">
              <button type="button" class="action-btn save-btn ${isSaved ? "saved" : ""}" data-id="${v.video_id}">★</button>
              <span class="action-count">Favori</span>
            </div>
          </div>
        </section>
      `;
    })
    .join("");

  // Gestion lecture automatique, barre de progression et suivi du watch_ratio
  const slides = document.querySelectorAll(".video-slide");
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        const slide = entry.target;
        const videoEl = slide.querySelector("video");
        const videoObj = videos.find((item) => String(item.video_id) === slide.dataset.videoId);
        if (!videoEl || !videoObj) return;

        if (entry.isIntersecting) {
          videoEl.muted = isMuted;
          videoEl.play().catch(() => {});
        } else {
          if (!videoEl.paused && videoEl.duration > 0) {
            recordHistory(videoObj, videoEl.currentTime / videoEl.duration);
          }
          videoEl.pause();
        }
      });
    },
    { threshold: 0.7 }
  );

  slides.forEach((slide) => {
    observer.observe(slide);
    const videoEl = slide.querySelector("video");
    const fill = slide.querySelector(".progress-fill");
    const muteBtn = slide.querySelector(".mute-btn");
    const likeBtn = slide.querySelector(".like-btn");
    const saveBtn = slide.querySelector(".save-btn");

    videoEl.addEventListener("click", () => {
      if (videoEl.paused) videoEl.play().catch(() => {});
      else videoEl.pause();
    });

    videoEl.addEventListener("timeupdate", () => {
      if (videoEl.duration > 0) {
        fill.style.width = `${(videoEl.currentTime / videoEl.duration) * 100}%`;
      }
    });

    muteBtn.addEventListener("click", () => {
      isMuted = !isMuted;
      document.querySelectorAll("video").forEach((v) => (v.muted = isMuted));
      document.querySelectorAll(".mute-btn").forEach((b) => (b.textContent = isMuted ? "🔇" : "🔊"));
    });

    likeBtn.addEventListener("click", () => {
      const id = likeBtn.dataset.id;
      const countEl = likeBtn.nextElementSibling;
      let count = parseInt(countEl.textContent, 10) || 0;
      if (liked.has(id)) {
        liked.delete(id);
        likeBtn.classList.remove("liked");
        countEl.textContent = Math.max(0, count - 1);
      } else {
        liked.add(id);
        likeBtn.classList.add("liked");
        countEl.textContent = count + 1;
      }
      saveState();
    });

    saveBtn.addEventListener("click", () => {
      const id = saveBtn.dataset.id;
      if (favorites.has(id)) {
        favorites.delete(id);
        saveBtn.classList.remove("saved");
      } else {
        favorites.add(id);
        saveBtn.classList.add("saved");
      }
      saveState();
    });
  });
});