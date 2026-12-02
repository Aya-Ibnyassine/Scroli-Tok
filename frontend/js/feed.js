document.addEventListener("DOMContentLoaded", async () => {
  const viewport = document.getElementById("feed-viewport");
  if (!viewport) return;

  if (!window.ScroliAPI?.getToken()) {
    window.location.href = "login.html";
    return;
  }

  let isMuted = true;
  let videos = [];
  let likedIds = new Set();
  let favIds = new Set();

  try {
    const [feedData, likesData, favsData] = await Promise.all([
      window.ScroliAPI.getFeed(20, 0),
      window.ScroliAPI.getLikes(100, 0).catch(() => []),
      window.ScroliAPI.getFavorites(100, 0).catch(() => [])
    ]);
    videos = feedData;
    likedIds = new Set(likesData.map((v) => v.video_id));
    favIds = new Set(favsData.map((v) => v.video_id));
  } catch (err) {
    viewport.innerHTML = `<div class="video-slide"><div class="kpi-card"><p>${err.message}</p></div></div>`;
    return;
  }

  if (!videos.length) {
    viewport.innerHTML = `
      <div class="video-slide">
        <div class="kpi-card" style="max-width:420px;text-align:center;">
          <h3>Catalogue vide</h3>
          <p class="grid-meta" style="margin-top:0.5rem;">
            Ajoute des vidéos dans <code>data/demo/videos.csv</code> et exécute <code>python -m scripts.seed_database</code>.
          </p>
        </div>
      </div>`;
    return;
  }

  async function postEvent(video, eventType, watchTime = 0) {
    const payload = {
      event_id: crypto.randomUUID(),
      video_id: video.video_id,
      event_type: eventType,
      watch_time: Number(watchTime.toFixed(2)),
      video_duration: Number(video.duration || 1),
      timestamp: new Date().toISOString()
    };
    return window.ScroliAPI.sendInteraction(payload);
  }

  viewport.innerHTML = videos
    .map((v) => {
      const videoUrl = window.ScroliAPI.resolveMediaUrl(v.video_path);
      const isLiked = likedIds.has(v.video_id);
      const isSaved = favIds.has(v.video_id);
      return `
        <section class="video-slide" data-video-id="${v.video_id}">
          <div class="player-card">
            <div class="player-top-bar">
              <span class="pill-badge"># ${v.category}</span>
              <button type="button" class="mute-btn" title="Son">${isMuted ? "🔇" : "🔊"}</button>
            </div>

            <video src="${videoUrl}" loop playsinline ${isMuted ? "muted" : ""}></video>

            <div class="player-overlay">
              <div class="video-author">${v.title}</div>
              <p class="video-caption">${v.description || ""}</p>
              <span class="grid-meta" style="color:#00f2ea;">${v.reason || ""}</span>
            </div>

            <div class="progress-track"><div class="progress-fill"></div></div>
          </div>

          <div class="action-rail">
            <div class="action-item">
              <button type="button" class="action-btn like-btn ${isLiked ? "liked" : ""}" data-id="${v.video_id}">♥</button>
              <span class="action-count">Like</span>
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

  const activeWatchStart = new Map();

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        const slide = entry.target;
        const videoEl = slide.querySelector("video");
        const videoObj = videos.find((item) => item.video_id === slide.dataset.videoId);
        if (!videoEl || !videoObj) return;

        if (entry.isIntersecting) {
          videoEl.muted = isMuted;
          videoEl.play().catch(() => {});
          activeWatchStart.set(videoObj.video_id, performance.now());
        } else {
          videoEl.pause();
          const start = activeWatchStart.get(videoObj.video_id);
          if (start) {
            const elapsedSec = (performance.now() - start) / 1000;
            activeWatchStart.delete(videoObj.video_id);
            if (elapsedSec > 0.3) {
              const eventType = elapsedSec < 2.0 ? "skip" : "view";
              postEvent(videoObj, eventType, elapsedSec).catch(() => {});
            }
          }
        }
      });
    },
    { threshold: 0.7 }
  );

  document.querySelectorAll(".video-slide").forEach((slide) => {
    observer.observe(slide);
    const videoEl = slide.querySelector("video");
    const fill = slide.querySelector(".progress-fill");
    const muteBtn = slide.querySelector(".mute-btn");
    const likeBtn = slide.querySelector(".like-btn");
    const saveBtn = slide.querySelector(".save-btn");
    const videoObj = videos.find((item) => item.video_id === slide.dataset.videoId);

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

    likeBtn.addEventListener("click", async () => {
      const willLike = !likedIds.has(videoObj.video_id);
      try {
        await postEvent(videoObj, willLike ? "like" : "unlike", 0);
        if (willLike) likedIds.add(videoObj.video_id);
        else likedIds.delete(videoObj.video_id);
        likeBtn.classList.toggle("liked", willLike);
      } catch {}
    });

    saveBtn.addEventListener("click", async () => {
      const willSave = !favIds.has(videoObj.video_id);
      try {
        await postEvent(videoObj, willSave ? "favorite" : "unfavorite", 0);
        if (willSave) favIds.add(videoObj.video_id);
        else favIds.delete(videoObj.video_id);
        saveBtn.classList.toggle("saved", willSave);
      } catch {}
    });
  });
});