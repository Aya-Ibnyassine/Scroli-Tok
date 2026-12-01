(() => {
  const container = document.getElementById("feed-container");
  const modeBadge = document.getElementById("feed-mode-badge");
  const refreshBtn = document.getElementById("refresh-feed-btn");

  if (!container) return;

  let isMuted = true;
  let activeVideoId = null;
  let currentOffset = 0;
  let isLoadingFeed = false;

  // Suivi d'engagement par vidéo (uniquement lorsque visible, non en pause et onglet actif)
  const watchState = new Map();

  function getOrCreateWatchState(videoId, videoDurationSec) {
    if (!watchState.has(videoId)) {
      watchState.set(videoId, {
        videoId,
        activeWatchMs: 0,
        lastTickTime: null,
        isVisible: false,
        isPaused: true,
        replayCount: 0,
        lastLoopTime: 0,
        videoDurationSec: Number(videoDurationSec) || 15,
        flushed: false,
      });
    }
    return watchState.get(videoId);
  }

  function accumulateWatchTime(state, now = performance.now()) {
    const tabVisible = document.visibilityState === "visible";
    if (state.isVisible && !state.isPaused && tabVisible && state.lastTickTime !== null) {
      const delta = Math.max(0, now - state.lastTickTime);
      state.activeWatchMs += delta;
    }
    state.lastTickTime = state.isVisible && !state.isPaused && tabVisible ? now : null;
  }

  function flushWatchInteraction(videoId, eventType = "watch_end") {
    const state = watchState.get(videoId);
    if (!state) return;

    accumulateWatchTime(state);
    const playDurationSec = Number((state.activeWatchMs / 1000).toFixed(2));
    const durationSec = state.videoDurationSec > 0 ? state.videoDurationSec : 15;
    const watchRatio = Number((playDurationSec / durationSec).toFixed(3));
    const quickSkip = playDurationSec < 2.0 && watchRatio < 0.25;

    if (playDurationSec >= 0.25 || eventType === "skip" || eventType === "replay") {
      ScroliAPI.sendInteraction({
        video_id: videoId,
        event_type: eventType,
        play_duration: playDurationSec,
        video_duration: durationSec,
        watch_ratio: watchRatio,
        replay_count: state.replayCount,
        quick_skip: quickSkip,
        client_timestamp: new Date().toISOString(),
      });
    }

    state.activeWatchMs = 0;
    state.lastTickTime = null;
  }

  function normalizeTags(tags) {
    if (!tags) return [];
    const list = Array.isArray(tags) ? tags : String(tags).split(/[,|#\s]+/);
    return list
      .map((t) => t.trim())
      .filter(Boolean)
      .map((t) => (t.startsWith("#") ? t : `#${t}`));
  }

  function normalizeItems(payload) {
    if (!payload) return [];
    if (Array.isArray(payload)) return payload;
    if (Array.isArray(payload.items)) return payload.items;
    if (Array.isArray(payload.videos)) return payload.videos;
    return [];
  }

  function buildReelCard(item) {
    const videoId = item.video_id || item.id;
    const title = item.title || "Vidéo courte ScroliTok";
    const description = item.description || "";
    const category = item.category || "général";
    const tags = normalizeTags(item.tags);
    const durationSec = Number(item.duration || item.video_duration || 15);
    const videoSrc = item.video_path || item.video_url || `assets/videos/${videoId}.mp4`;
    const posterSrc = item.thumbnail_path || item.thumbnail_url || "";
    const reasonText = item.reason || item.explanation || "";
    const isLiked = Boolean(item.liked);
    const isFavorited = Boolean(item.favorited);

    getOrCreateWatchState(videoId, durationSec);

    const card = document.createElement("article");
    card.className = "reel-card is-paused";
    card.dataset.videoId = videoId;

    const videoEl = document.createElement("video");
    videoEl.className = "reel-video";
    videoEl.src = videoSrc;
    if (posterSrc) videoEl.poster = posterSrc;
    videoEl.loop = true;
    videoEl.playsInline = true;
    videoEl.preload = "metadata";
    videoEl.muted = isMuted;

    const gradientEl = document.createElement("div");
    gradientEl.className = "reel-overlay-gradient";

    const centerPlayEl = document.createElement("div");
    centerPlayEl.className = "reel-center-play";
    centerPlayEl.textContent = "▶";

    const progressBarEl = document.createElement("div");
    progressBarEl.className = "reel-progress-bar";
    const progressFillEl = document.createElement("div");
    progressFillEl.className = "reel-progress-fill";
    progressBarEl.appendChild(progressFillEl);

    // Barre d'actions à droite
    const actionsEl = document.createElement("div");
    actionsEl.className = "reel-actions";

    const playPauseBtn = document.createElement("button");
    playPauseBtn.type = "button";
    playPauseBtn.className = "action-btn";
    playPauseBtn.setAttribute("aria-label", "Lecture ou pause");
    playPauseBtn.innerHTML = `<span class="action-circle">❚❚</span><span>Pause</span>`;

    const muteBtn = document.createElement("button");
    muteBtn.type = "button";
    muteBtn.className = "action-btn";
    muteBtn.setAttribute("aria-label", "Activer ou couper le son");
    muteBtn.innerHTML = `<span class="action-circle">${isMuted ? "🔇" : "🔊"}</span><span>${isMuted ? "Muet" : "Son"}</span>`;

    const likeBtn = document.createElement("button");
    likeBtn.type = "button";
    likeBtn.className = `action-btn ${isLiked ? "liked" : ""}`;
    likeBtn.setAttribute("aria-label", "Aimer la vidéo");
    likeBtn.innerHTML = `<span class="action-circle">♥</span><span>Like</span>`;

    const favBtn = document.createElement("button");
    favBtn.type = "button";
    favBtn.className = `action-btn ${isFavorited ? "favorited" : ""}`;
    favBtn.setAttribute("aria-label", "Ajouter aux favoris");
    favBtn.innerHTML = `<span class="action-circle">★</span><span>Favori</span>`;

    actionsEl.append(playPauseBtn, muteBtn, likeBtn, favBtn);

    // Métadonnées en bas à gauche
    const metaEl = document.createElement("div");
    metaEl.className = "reel-meta";

    const badgesEl = document.createElement("div");
    badgesEl.className = "reel-badges";

    const catBadge = document.createElement("span");
    catBadge.className = "category-badge";
    catBadge.textContent = category;
    badgesEl.appendChild(catBadge);

    if (reasonText) {
      const reasonBadge = document.createElement("span");
      reasonBadge.className = "reason-badge";
      reasonBadge.textContent = reasonText;
      badgesEl.appendChild(reasonBadge);
    }

    const titleEl = document.createElement("h2");
    titleEl.className = "reel-title";
    titleEl.textContent = title;

    metaEl.append(badgesEl, titleEl);

    if (description) {
      const descEl = document.createElement("p");
      descEl.className = "reel-description";
      descEl.textContent = description;
      metaEl.appendChild(descEl);
    }

    if (tags.length > 0) {
      const tagsEl = document.createElement("div");
      tagsEl.className = "reel-tags";
      tagsEl.textContent = tags.join(" ");
      metaEl.appendChild(tagsEl);
    }

    function updatePlayPauseUI() {
      const paused = videoEl.paused;
      const st = getOrCreateWatchState(videoId, durationSec);
      accumulateWatchTime(st);
      st.isPaused = paused;
      if (!paused && st.isVisible) {
        st.lastTickTime = performance.now();
      }
      card.classList.toggle("is-paused", paused);
      playPauseBtn.innerHTML = paused
        ? `<span class="action-circle">▶</span><span>Lecture</span>`
        : `<span class="action-circle">❚❚</span><span>Pause</span>`;
    }

    async function togglePlay() {
      if (videoEl.paused) {
        try {
          await videoEl.play();
        } catch {
          // Lecture bloquée par le navigateur si interaction utilisateur requise
        }
      } else {
        videoEl.pause();
      }
      updatePlayPauseUI();
    }

    // Clic sur la vidéo pour Play/Pause
    videoEl.addEventListener("click", togglePlay);
    playPauseBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      togglePlay();
    });

    // Gestion du son globale sur le flux
    muteBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      isMuted = !isMuted;
      container.querySelectorAll("video.reel-video").forEach((v) => {
        v.muted = isMuted;
      });
      container.querySelectorAll("button[aria-label='Activer ou couper le son']").forEach((btn) => {
        btn.innerHTML = `<span class="action-circle">${isMuted ? "🔇" : "🔊"}</span><span>${isMuted ? "Muet" : "Son"}</span>`;
      });
    });

    // Like / retrait du Like
    likeBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const nextLiked = !likeBtn.classList.contains("liked");
      likeBtn.classList.toggle("liked", nextLiked);

      const st = getOrCreateWatchState(videoId, durationSec);
      accumulateWatchTime(st);
      await ScroliAPI.sendInteraction({
        video_id: videoId,
        event_type: nextLiked ? "like" : "unlike",
        play_duration: Number((st.activeWatchMs / 1000).toFixed(2)),
        video_duration: durationSec,
        watch_ratio: Number(((st.activeWatchMs / 1000) / durationSec).toFixed(3)),
        client_timestamp: new Date().toISOString(),
      });
      ScroliAPI.toggleLike(videoId).catch(() => {});
    });

    // Favoris / retrait des favoris
    favBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const nextFav = !favBtn.classList.contains("favorited");
      favBtn.classList.toggle("favorited", nextFav);

      const st = getOrCreateWatchState(videoId, durationSec);
      accumulateWatchTime(st);
      await ScroliAPI.sendInteraction({
        video_id: videoId,
        event_type: nextFav ? "favorite" : "unfavorite",
        play_duration: Number((st.activeWatchMs / 1000).toFixed(2)),
        video_duration: durationSec,
        watch_ratio: Number(((st.activeWatchMs / 1000) / durationSec).toFixed(3)),
        client_timestamp: new Date().toISOString(),
      });
      ScroliAPI.toggleFavorite(videoId).catch(() => {});
    });

    // Barre de progression et détection du visionnage répété (boucle)
    videoEl.addEventListener("timeupdate", () => {
      if (!videoEl.duration || Number.isNaN(videoEl.duration)) return;
      const pct = Math.min(100, Math.max(0, (videoEl.currentTime / videoEl.duration) * 100));
      progressFillEl.style.width = `${pct}%`;

      const st = getOrCreateWatchState(videoId, videoEl.duration);
      if (
        st.isVisible &&
        videoEl.currentTime < st.lastLoopTime - 0.5 &&
        st.lastLoopTime > videoEl.duration * 0.65
      ) {
        st.replayCount += 1;
        flushWatchInteraction(videoId, "replay");
      }
      st.lastLoopTime = videoEl.currentTime;
    });

    videoEl.addEventListener("play", updatePlayPauseUI);
    videoEl.addEventListener("pause", updatePlayPauseUI);

    card.append(videoEl, gradientEl, centerPlayEl, actionsEl, metaEl, progressBarEl);
    return card;
  }

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        const card = entry.target;
        const videoEl = card.querySelector("video.reel-video");
        const videoId = card.dataset.videoId;
        if (!videoEl || !videoId) return;

        const durationSec = videoEl.duration && !Number.isNaN(videoEl.duration) ? videoEl.duration : 15;
        const st = getOrCreateWatchState(videoId, durationSec);

        if (entry.isIntersecting && entry.intersectionRatio >= 0.65) {
          if (activeVideoId && activeVideoId !== videoId) {
            flushWatchInteraction(activeVideoId, "scroll_next");
          }
          activeVideoId = videoId;
          st.isVisible = true;
          st.lastTickTime = performance.now();
          videoEl.muted = isMuted;
          videoEl.play().catch(() => {
            card.classList.add("is-paused");
          });
        } else {
          if (st.isVisible) {
            accumulateWatchTime(st);
            const watchedSec = st.activeWatchMs / 1000;
            const eventName = watchedSec < 2.0 ? "skip" : "watch_end";
            flushWatchInteraction(videoId, eventName);
          }
          st.isVisible = false;
          st.isPaused = true;
          st.lastTickTime = null;
          if (!videoEl.paused) {
            videoEl.pause();
          }
        }
      });
    },
    {
      root: container,
      threshold: [0.65],
    }
  );

  async function loadFeed({ reset = false } = {}) {
    if (isLoadingFeed) return;
    isLoadingFeed = true;

    if (reset) {
      if (activeVideoId) {
        flushWatchInteraction(activeVideoId, "refresh");
        activeVideoId = null;
      }
      container.innerHTML = "";
      currentOffset = 0;
    }

    const data = await ScroliAPI.fetchFeed({ limit: 12, offset: currentOffset });
    const items = normalizeItems(data);

    if (modeBadge) {
      const isLive = data && data.source !== "fallback_local";
      modeBadge.textContent = isLive
        ? "Flux For You • Personnalisé en direct"
        : "Flux For You • Aperçu local (en attente API)";
    }

    if (items.length === 0 && container.children.length === 0) {
      container.innerHTML = `
        <div style="padding: 32px; text-align: center; color: var(--text-secondary);">
          Aucune vidéo disponible pour le moment.
        </div>
      `;
      isLoadingFeed = false;
      return;
    }

    items.forEach((item) => {
      const card = buildReelCard(item);
      container.appendChild(card);
      observer.observe(card);
    });

    currentOffset += items.length;
    isLoadingFeed = false;
  }

  // Chargement incrémental lorsque l'utilisateur approche de la fin du flux
  container.addEventListener("scroll", () => {
    const nearBottom = container.scrollTop + container.clientHeight >= container.scrollHeight - 250;
    if (nearBottom) {
      loadFeed({ reset: false });
    }
  });

  // Pause automatique si l'utilisateur change d'onglet navigateur
  document.addEventListener("visibilitychange", () => {
    if (!activeVideoId) return;
    const st = watchState.get(activeVideoId);
    if (!st) return;

    if (document.visibilityState !== "visible") {
      accumulateWatchTime(st);
      st.lastTickTime = null;
    } else if (st.isVisible && !st.isPaused) {
      st.lastTickTime = performance.now();
    }
  });

  window.addEventListener("beforeunload", () => {
    if (activeVideoId) {
      flushWatchInteraction(activeVideoId, "page_unload");
    }
  });

  if (refreshBtn) {
    refreshBtn.addEventListener("click", () => loadFeed({ reset: true }));
  }

  loadFeed({ reset: true });
})();