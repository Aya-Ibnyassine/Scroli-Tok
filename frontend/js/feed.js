document.addEventListener("DOMContentLoaded", async () => {
  const viewport = document.getElementById("feed-viewport");
  if (!viewport) return;

  if (!window.ScroliAPI?.getToken()) {
    window.location.href = "login.html";
    return;
  }

  let isMuted = true;
  let activeVideoId = null;
  let isFetchingMore = false;
  let hasMoreVideos = true;

  const videosById = new Map();
  const seenVideoIds = new Set();
  const likedIds = new Set();
  const favIds = new Set();
  const watchStates = new Map();

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function getWatchState(video) {
    const id = video.video_id;
    if (!watchStates.has(id)) {
      watchStates.set(id, {
        activeMs: 0,
        lastTick: null,
        isVisible: false,
        isPaused: true,
        isBuffering: false,
        lastLoopTime: 0,
        replayEmittedInLoop: false
      });
    }
    return watchStates.get(id);
  }

  function canCountWatchTime(state) {
    return (
      state.isVisible &&
      !state.isPaused &&
      !state.isBuffering &&
      document.visibilityState === "visible" &&
      state.lastTick !== null
    );
  }

  function syncWatchAccumulator(state, now = performance.now()) {
    if (canCountWatchTime(state)) {
      state.activeMs += Math.max(0, now - state.lastTick);
    }
    const shouldTick =
      state.isVisible &&
      !state.isPaused &&
      !state.isBuffering &&
      document.visibilityState === "visible";
    state.lastTick = shouldTick ? now : null;
  }

  function consumeWatchSeconds(video, now = performance.now()) {
    const state = getWatchState(video);
    syncWatchAccumulator(state, now);
    const seconds = Number((state.activeMs / 1000).toFixed(2));
    state.activeMs = 0;
    return seconds;
  }

  async function postEvent(video, eventType, watchTime = 0) {
    const isStateAction =
      eventType === "like" ||
      eventType === "unlike" ||
      eventType === "favorite" ||
      eventType === "unfavorite";
    const cleanWatchTime = isStateAction ? 0 : Number(Math.max(0, watchTime).toFixed(2));
    const duration = Number(video.duration) > 0 ? Number(video.duration) : 1;

    const payload = {
      event_id: crypto.randomUUID(),
      video_id: video.video_id,
      event_type: eventType,
      watch_time: cleanWatchTime,
      video_duration: duration,
      timestamp: new Date().toISOString()
    };

    return window.ScroliAPI.sendInteraction(payload);
  }

  function flushSegmentIfNeeded(video) {
    const watchedSec = consumeWatchSeconds(video);
    if (watchedSec >= 0.3) {
      const eventType = watchedSec < 2.0 ? "skip" : "view";
      return postEvent(video, eventType, watchedSec).catch(() => {});
    }
    return Promise.resolve();
  }

  function normalizeTags(tags) {
    if (!Array.isArray(tags) || tags.length === 0) return "";
    return tags
      .map((t) => String(t).trim())
      .filter(Boolean)
      .map((t) => (t.startsWith("#") ? t : `#${t}`))
      .join(" ");
  }

  function createSlideElement(v) {
    const videoUrl = window.ScroliAPI.resolveMediaUrl(v.video_path);
    const posterUrl = v.thumbnail_path ? window.ScroliAPI.resolveMediaUrl(v.thumbnail_path) : "";
    const isLiked = likedIds.has(v.video_id);
    const isSaved = favIds.has(v.video_id);
    const tagsText = normalizeTags(v.tags);

    const slide = document.createElement("section");
    slide.className = "video-slide";
    slide.dataset.videoId = v.video_id;

    slide.innerHTML = `
      <div class="player-card">
        <div class="player-top-bar">
          <span class="pill-badge"># ${escapeHtml(v.category)}</span>
          <button type="button" class="mute-btn" title="Son">${isMuted ? "🔇" : "🔊"}</button>
        </div>

        <video
          src="${escapeHtml(videoUrl)}"
          ${posterUrl ? `poster="${escapeHtml(posterUrl)}"` : ""}
          loop
          playsinline
          preload="metadata"
          ${isMuted ? "muted" : ""}
        ></video>

        <div class="player-overlay">
          <div class="video-author">${escapeHtml(v.title)}</div>
          <p class="video-caption">${escapeHtml(v.description || "")}</p>
          ${tagsText ? `<p class="grid-meta" style="color:#ffffff;opacity:0.85;">${escapeHtml(tagsText)}</p>` : ""}
          ${v.reason ? `<span class="grid-meta" style="color:#00f2ea;">${escapeHtml(v.reason)}</span>` : ""}
        </div>

        <div class="progress-track"><div class="progress-fill"></div></div>
      </div>

      <div class="action-rail">
        <div class="action-item">
          <button type="button" class="action-btn like-btn ${isLiked ? "liked" : ""}" data-id="${escapeHtml(v.video_id)}">♥</button>
          <span class="action-count">Like</span>
        </div>
        <div class="action-item">
          <button type="button" class="action-btn save-btn ${isSaved ? "saved" : ""}" data-id="${escapeHtml(v.video_id)}">★</button>
          <span class="action-count">Favori</span>
        </div>
      </div>
    `;

    return slide;
  }

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        const slide = entry.target;
        const videoEl = slide.querySelector("video");
        const videoObj = videosById.get(slide.dataset.videoId);
        if (!videoEl || !videoObj) return;

        const state = getWatchState(videoObj);

        if (entry.isIntersecting && entry.intersectionRatio >= 0.7) {
          activeVideoId = videoObj.video_id;
          state.isVisible = true;
          state.isPaused = videoEl.paused;
          state.lastTick = performance.now();
          videoEl.muted = isMuted;
          videoEl.play().catch(() => {});
        } else {
          if (state.isVisible) {
            flushSegmentIfNeeded(videoObj);
          }
          if (activeVideoId === videoObj.video_id) {
            activeVideoId = null;
          }
          state.isVisible = false;
          state.isPaused = true;
          state.lastTick = null;
          videoEl.pause();
        }
      });
    },
    { threshold: 0.7 }
  );

  function attachSlideEvents(slide, videoObj) {
    observer.observe(slide);
    const videoEl = slide.querySelector("video");
    const fill = slide.querySelector(".progress-fill");
    const muteBtn = slide.querySelector(".mute-btn");
    const likeBtn = slide.querySelector(".like-btn");
    const saveBtn = slide.querySelector(".save-btn");
    const state = getWatchState(videoObj);

    videoEl.addEventListener("click", () => {
      if (videoEl.paused) {
        videoEl.play().catch(() => {});
      } else {
        videoEl.pause();
      }
    });

    videoEl.addEventListener("play", () => {
      syncWatchAccumulator(state);
      state.isPaused = false;
      if (state.isVisible && !state.isBuffering && document.visibilityState === "visible") {
        state.lastTick = performance.now();
      }
    });

    videoEl.addEventListener("pause", () => {
      syncWatchAccumulator(state);
      state.isPaused = true;
      state.lastTick = null;
    });

    videoEl.addEventListener("waiting", () => {
      syncWatchAccumulator(state);
      state.isBuffering = true;
      state.lastTick = null;
    });

    videoEl.addEventListener("playing", () => {
      syncWatchAccumulator(state);
      state.isBuffering = false;
      if (state.isVisible && !state.isPaused && document.visibilityState === "visible") {
        state.lastTick = performance.now();
      }
    });

    videoEl.addEventListener("timeupdate", () => {
      if (videoEl.duration > 0) {
        fill.style.width = `${Math.min(100, (videoEl.currentTime / videoEl.duration) * 100)}%`;

        // Détection d'une boucle complète (replay) lorsque la vidéo repart depuis le début
        if (
          state.isVisible &&
          state.lastLoopTime > videoEl.duration * 0.75 &&
          videoEl.currentTime < 1.0 &&
          !state.replayEmittedInLoop
        ) {
          state.replayEmittedInLoop = true;
          const watchedSec = consumeWatchSeconds(videoObj);
          const replayWatchTime = watchedSec > 0 ? watchedSec : Number(videoEl.duration.toFixed(2));
          postEvent(videoObj, "replay", replayWatchTime).catch(() => {});
        } else if (videoEl.currentTime >= 1.0) {
          state.replayEmittedInLoop = false;
        }
        state.lastLoopTime = videoEl.currentTime;
      }
    });

    muteBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      isMuted = !isMuted;
      document.querySelectorAll("video").forEach((v) => {
        v.muted = isMuted;
      });
      document.querySelectorAll(".mute-btn").forEach((b) => {
        b.textContent = isMuted ? "🔇" : "🔊";
      });
    });

    likeBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const willLike = !likedIds.has(videoObj.video_id);
      const eventType = willLike ? "like" : "unlike";
      try {
        await postEvent(videoObj, eventType, 0);
        if (willLike) likedIds.add(videoObj.video_id);
        else likedIds.delete(videoObj.video_id);
        likeBtn.classList.toggle("liked", willLike);
        requestFreshRecommendations();
      } catch {}
    });

    saveBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const willSave = !favIds.has(videoObj.video_id);
      const eventType = willSave ? "favorite" : "unfavorite";
      try {
        await postEvent(videoObj, eventType, 0);
        if (willSave) favIds.add(videoObj.video_id);
        else favIds.delete(videoObj.video_id);
        saveBtn.classList.toggle("saved", willSave);
        requestFreshRecommendations();
      } catch {}
    });
  }

  async function appendRecommendations(batchSize = 15, offset = 0) {
    if (isFetchingMore || !hasMoreVideos) return;
    isFetchingMore = true;

    try {
      const items = await window.ScroliAPI.getFeed(batchSize, offset);
      if (!Array.isArray(items) || items.length === 0) {
        hasMoreVideos = false;
        return;
      }

      let addedCount = 0;
      items.forEach((v) => {
        if (!v || !v.video_id || seenVideoIds.has(v.video_id)) return;
        seenVideoIds.add(v.video_id);
        videosById.set(v.video_id, v);
        const slide = createSlideElement(v);
        viewport.appendChild(slide);
        attachSlideEvents(slide, v);
        addedCount += 1;
      });

      if (addedCount === 0 && offset > 0) {
        hasMoreVideos = false;
      }
    } finally {
      isFetchingMore = false;
    }
  }

  // Demande de nouvelles recommandations sans interrompre la vidéo en cours
  let refreshTimer = null;
  function requestFreshRecommendations() {
    if (refreshTimer) clearTimeout(refreshTimer);
    refreshTimer = setTimeout(async () => {
      hasMoreVideos = true;
      await appendRecommendations(10, 0);
    }, 350);
  }

  document.addEventListener("visibilitychange", () => {
    if (!activeVideoId) return;
    const activeVideo = videosById.get(activeVideoId);
    if (!activeVideo) return;
    const state = getWatchState(activeVideo);
    syncWatchAccumulator(state);
  });

  viewport.addEventListener("scroll", () => {
    const remaining = viewport.scrollHeight - (viewport.scrollTop + viewport.clientHeight);
    if (remaining < 400 && hasMoreVideos && !isFetchingMore) {
      appendRecommendations(15, seenVideoIds.size).catch(() => {});
    }
  });

  try {
    const [likesData, favsData] = await Promise.all([
      window.ScroliAPI.getLikes(100, 0).catch(() => []),
      window.ScroliAPI.getFavorites(100, 0).catch(() => [])
    ]);
    if (Array.isArray(likesData)) likesData.forEach((v) => likedIds.add(v.video_id));
    if (Array.isArray(favsData)) favsData.forEach((v) => favIds.add(v.video_id));

    await appendRecommendations(20, 0);

    if (seenVideoIds.size === 0) {
      viewport.innerHTML = `
        <div class="video-slide">
          <div class="kpi-card" style="max-width:420px;text-align:center;">
            <h3>Catalogue vide</h3>
            <p class="grid-meta" style="margin-top:0.5rem;">
              Ajoute des vidéos dans <code>data/demo/videos.csv</code> et exécute <code>python -m scripts.seed_database</code>.
            </p>
          </div>
        </div>`;
    }
  } catch (err) {
    viewport.innerHTML = `<div class="video-slide"><div class="kpi-card"><p>${escapeHtml(err.message)}</p></div></div>`;
  }
});