(() => {
  "use strict";

  const CLASS_COLORS = {
    bus: "#f59e0b",
    construction: "#ef4444",
    cyclist: "#10b981",
    pedestrian: "#a855f7",
    vehicle: "#3b82f6",
  };
  const CLASSES = ["bus", "construction", "cyclist", "pedestrian", "vehicle"];

  const state = {
    models: [],
    defaultModel: "yolo11s_pt",
    benchmarks: null,

    // Image state
    imgMode: "annotated",
    imgFilterClass: "all",
    imgSourceUrl: null,
    imgSourceBlob: null,
    imgFilename: "",
    imgAnnotatedUrl: null,
    imgDetections: [],
    imgSummary: null,
    comparePct: 50,

    // Video state
    vidSource: "sample",
    vidUploadedFile: null,
    vidFrameImg: null,
    vidMeta: { width: 1920, height: 1080, fps: 25, frames: 0 },
    line: { x1: 0.1, y1: 0.6, x2: 0.9, y2: 0.6 },
    draggingHandle: null,
    vidJobId: null,
    vidPollTimer: null,
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function toast(msg, kind = "info") {
    const region = $("#toast-region");
    const el = document.createElement("div");
    el.className = `toast ${kind === "error" ? "is-error" : kind === "ok" ? "is-ok" : ""}`;
    el.textContent = msg;
    region.appendChild(el);
    setTimeout(() => el.remove(), 4000);
  }

  function showTooltip(evt, html) {
    const tip = $("#chart-tooltip");
    tip.innerHTML = html;
    tip.classList.remove("hidden");
    const x = Math.min(window.innerWidth - 220, evt.clientX + 12);
    const y = Math.max(12, evt.clientY - 36);
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }

  function hideTooltip() {
    $("#chart-tooltip").classList.add("hidden");
  }

  /* ---------------- Theme & Navigation ---------------- */
  function initTheme() {
    const saved = localStorage.getItem("stv_theme") || "dark";
    applyTheme(saved);
    $("#theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      applyTheme(next);
      localStorage.setItem("stv_theme", next);
    });
  }

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    $("#theme-icon-sun").classList.toggle("hidden", theme === "light");
    $("#theme-icon-moon").classList.toggle("hidden", theme === "dark");
    if (state.benchmarks) renderBenchmarks();
    drawLineEditor();
  }

  function switchView(viewName) {
    $$(".nav-tab").forEach((btn) => {
      const active = btn.dataset.view === viewName;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    $$(".view").forEach((v) => v.classList.toggle("is-active", v.id === `view-${viewName}`));
    if (viewName === "video") drawLineEditor();
    if (viewName === "benchmark" && state.benchmarks) renderBenchmarks();
  }

  function initNavigation() {
    $$(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });
    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
      if (e.key === "1") switchView("image");
      if (e.key === "2") switchView("video");
      if (e.key === "3") switchView("benchmark");
    });
  }

  /* ---------------- Initial Bootstrap ---------------- */
  async function bootstrap() {
    try {
      const [healthRes, modelsRes, benchRes] = await Promise.all([
        fetch("/health"),
        fetch("/models"),
        fetch("/benchmarks"),
      ]);
      const health = await healthRes.json();
      const modelsData = await modelsRes.json();
      state.benchmarks = await benchRes.json();

      const dot = $("#gpu-dot");
      const label = $("#gpu-label");
      const badge = $("#gpu-badge");
      if (health.cuda_available) {
        dot.className = "status-dot is-ok";
        const shortGpu = (health.gpu_name || health.device)
          .replace(/^NVIDIA GeForce\s+/i, "")
          .replace(/\s+Laptop GPU$/i, "");
        label.textContent = `${shortGpu} · CUDA`;
        badge.title = health.gpu_name || health.device;
      } else {
        dot.className = "status-dot is-warn";
        label.textContent = `CPU (${health.device})`;
      }

      state.models = (modelsData.models || []).filter((m) => m.exists);
      state.defaultModel = modelsData.default_model || "yolo11s_pt";
      populateModelSelect($("#img-model-select"));
      populateModelSelect($("#vid-model-select"));

      renderBenchmarks();
      await Promise.all([loadSampleImages(), loadSampleVideoFrame(), loadInitialDemoResult()]);
    } catch (err) {
      toast(`Không thể kết nối API: ${err.message}`, "error");
    }
  }

  function populateModelSelect(selectEl) {
    selectEl.innerHTML = "";
    state.models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.key;
      opt.textContent = m.display_name;
      if (m.key === state.defaultModel) opt.selected = true;
      selectEl.appendChild(opt);
    });
  }

  /* ---------------- View 1: Image Inspection ---------------- */
  async function loadSampleImages() {
    const res = await fetch("/samples/images");
    const data = await res.json();
    const strip = $("#img-sample-strip");
    strip.innerHTML = "";
    const names = data.images || [];
    names.forEach((name, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-thumb";
      btn.title = name;
      btn.dataset.filename = name;
      const img = document.createElement("img");
      img.src = `/samples/images/${encodeURIComponent(name)}`;
      img.alt = name;
      img.loading = "lazy";
      btn.appendChild(img);
      btn.addEventListener("click", () => selectSampleImage(name, btn));
      strip.appendChild(btn);
      if (idx === 0) selectSampleImage(name, btn);
    });
  }

  async function selectSampleImage(filename, thumbEl) {
    $$(".sample-thumb").forEach((b) => b.classList.remove("is-active"));
    if (thumbEl) thumbEl.classList.add("is-active");
    const url = `/samples/images/${encodeURIComponent(filename)}`;
    const resp = await fetch(url);
    const blob = await resp.blob();
    setSelectedImage(blob, filename);
    await runImageDetection();
  }

  function setSelectedImage(blob, filename) {
    if (state.imgSourceUrl) URL.revokeObjectURL(state.imgSourceUrl);
    state.imgSourceBlob = blob;
    state.imgFilename = filename;
    state.imgSourceUrl = URL.createObjectURL(blob);
    state.imgAnnotatedUrl = null;
    state.imgDetections = [];
    state.imgSummary = null;

    $("#img-empty").classList.add("hidden");
    $("#img-stage-wrap").classList.remove("hidden");
    $("#img-filename").textContent = filename;
    const baseImg = $("#img-base");
    baseImg.onload = () => {
      $("#img-dims").textContent = `${baseImg.naturalWidth} × ${baseImg.naturalHeight} px`;
      drawImageOverlayBoxes();
    };
    baseImg.src = state.imgSourceUrl;
  }

  async function runImageDetection() {
    if (!state.imgSourceBlob) {
      toast("Hãy chọn hoặc tải một ảnh trước.", "error");
      return;
    }
    const btn = $("#img-run-btn");
    btn.disabled = true;
    try {
      const fd = new FormData();
      fd.append("file", state.imgSourceBlob, state.imgFilename || "image.jpg");
      fd.append("model_key", $("#img-model-select").value);
      fd.append("conf", $("#img-conf").value);
      fd.append("iou", $("#img-iou").value);
      fd.append("return_image_base64", "true");

      const res = await fetch("/detect/image", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Detection failed");
      }
      const data = await res.json();
      state.imgDetections = data.detections || [];
      state.imgSummary = data.summary;
      state.imgAnnotatedUrl = data.image_base64
        ? `data:image/jpeg;base64,${data.image_base64}`
        : null;

      $("#img-compare-top").src = state.imgAnnotatedUrl || state.imgSourceUrl;
      $("#img-dl-jpg").disabled = !state.imgAnnotatedUrl;
      $("#img-dl-json").disabled = false;

      renderImageTelemetry();
      renderImageViewMode();
    } catch (err) {
      toast(`Lỗi nhận diện ảnh: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
    }
  }

  function filteredDetections() {
    if (state.imgFilterClass === "all") return state.imgDetections;
    return state.imgDetections.filter((d) => d.class_name === state.imgFilterClass);
  }

  function renderImageViewMode() {
    const mode = state.imgMode;
    const baseImg = $("#img-base");
    const canvas = $("#img-overlay-canvas");
    const curtain = $("#img-compare-curtain");
    const divider = $("#img-compare-divider");

    curtain.classList.add("hidden");
    divider.classList.add("hidden");
    canvas.classList.add("hidden");

    if (mode === "original") {
      baseImg.src = state.imgSourceUrl;
      return;
    }

    if (mode === "compare") {
      baseImg.src = state.imgSourceUrl;
      if (state.imgAnnotatedUrl) {
        $("#img-compare-top").src = state.imgAnnotatedUrl;
        curtain.classList.remove("hidden");
        divider.classList.remove("hidden");
        updateCompareCurtain(state.comparePct);
      }
      return;
    }

    // Annotated mode: show clean base + crisp dynamic vector overlay filtered by class
    baseImg.src = state.imgSourceUrl;
    canvas.classList.remove("hidden");
    drawImageOverlayBoxes();
  }

  function drawImageOverlayBoxes() {
    const baseImg = $("#img-base");
    const canvas = $("#img-overlay-canvas");
    if (!baseImg.naturalWidth || state.imgMode !== "annotated") return;

    const rect = baseImg.getBoundingClientRect();
    const wrapRect = $("#img-stage-wrap").getBoundingClientRect();
    const w = Math.round(rect.width);
    const h = Math.round(rect.height);
    if (!w || !h) return;

    canvas.width = w;
    canvas.height = h;
    canvas.style.left = `${Math.round(rect.left - wrapRect.left)}px`;
    canvas.style.top = `${Math.round(rect.top - wrapRect.top)}px`;
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;

    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    const sx = w / baseImg.naturalWidth;
    const sy = h / baseImg.naturalHeight;
    const dets = filteredDetections();
    ctx.font = '600 11px "IBM Plex Mono", monospace';

    dets.forEach((d) => {
      const [x1, y1, x2, y2] = d.xyxy;
      const rx = x1 * sx;
      const ry = y1 * sy;
      const rw = (x2 - x1) * sx;
      const rh = (y2 - y1) * sy;
      const color = CLASS_COLORS[d.class_name] || "#f59e0b";

      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(rx, ry, rw, rh);

      const label = `${d.class_name} ${d.confidence.toFixed(2)}`;
      const tw = ctx.measureText(label).width + 10;
      const ly = Math.max(0, ry - 18);
      ctx.fillStyle = color;
      ctx.fillRect(rx, ly, tw, 18);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, rx + 5, ly + 13);
    });
  }

  function updateCompareCurtain(pct) {
    state.comparePct = Math.max(0, Math.min(100, pct));
    $("#img-compare-curtain").style.clipPath = `inset(0 ${100 - state.comparePct}% 0 0)`;
    $("#img-compare-divider").style.left = `${state.comparePct}%`;
    $("#img-compare-divider").setAttribute("aria-valuenow", String(Math.round(state.comparePct)));
  }

  function renderImageTelemetry() {
    const sum = state.imgSummary;
    const filtered = filteredDetections();
    if (!sum) return;

    $("#img-total-val").textContent = String(sum.total_objects);
    $("#img-latency-val").textContent = `${sum.latency_ms} ms`;
    $("#img-filtered-val").textContent = String(filtered.length);
    $("#img-device-tag").textContent = sum.device;

    const alertsEl = $("#img-alerts");
    alertsEl.innerHTML = "";
    if (sum.construction_detected) {
      alertsEl.innerHTML += `<div class="alert-banner is-warn">Phát hiện khu vực thi công (<code>construction</code>) trong khung hình.</div>`;
    }
    if (sum.high_density_alert) {
      alertsEl.innerHTML += `<div class="alert-banner is-danger">Cảnh báo mật độ cao: ${sum.total_objects} đối tượng đồng thời.</div>`;
    }

    const barsEl = $("#img-class-bars");
    const counts = sum.counts_by_class || {};
    const maxCount = Math.max(1, ...Object.values(counts));
    barsEl.innerHTML = CLASSES.map((cname) => {
      const val = counts[cname] || 0;
      const pct = Math.round((val / maxCount) * 100);
      return `
        <div class="bar-row">
          <span class="bar-label"><span class="swatch" style="--c:${CLASS_COLORS[cname]}"></span>${cname}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${CLASS_COLORS[cname]}"></div></div>
          <span class="bar-count mono">${val}</span>
        </div>`;
    }).join("");

    const tbody = $("#img-det-tbody");
    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">Không có đối tượng khớp bộ lọc</td></tr>`;
    } else {
      tbody.innerHTML = filtered
        .map(
          (d, idx) => `
          <tr>
            <td class="mono">${idx + 1}</td>
            <td><span class="swatch" style="--c:${CLASS_COLORS[d.class_name]}"></span> ${d.class_name}</td>
            <td class="num">${(d.confidence * 100).toFixed(1)}%</td>
            <td class="num">${d.xyxy.map((v) => Math.round(v)).join(", ")}</td>
          </tr>`
        )
        .join("");
    }
  }

  function initImageControls() {
    $("#img-conf").addEventListener("input", (e) => {
      $("#img-conf-val").textContent = Number(e.target.value).toFixed(2);
    });
    $("#img-iou").addEventListener("input", (e) => {
      $("#img-iou-val").textContent = Number(e.target.value).toFixed(2);
    });
    $("#img-run-btn").addEventListener("click", runImageDetection);

    $("#img-file-input").addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      $$(".sample-thumb").forEach((b) => b.classList.remove("is-active"));
      setSelectedImage(f, f.name);
      runImageDetection();
    });

    const dz = $("#img-dropzone");
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("is-dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("is-dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("is-dragover");
      const f = e.dataTransfer?.files?.[0];
      if (!f || !f.type.startsWith("image/")) return;
      $$(".sample-thumb").forEach((b) => b.classList.remove("is-active"));
      setSelectedImage(f, f.name);
      runImageDetection();
    });

    $$("#img-mode-group .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#img-mode-group .seg-btn").forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        state.imgMode = btn.dataset.mode;
        renderImageViewMode();
      });
    });

    $$("#img-class-filters .pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#img-class-filters .pill").forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        state.imgFilterClass = btn.dataset.class;
        renderImageTelemetry();
        drawImageOverlayBoxes();
      });
    });

    // Split curtain drag
    let draggingCompare = false;
    const divider = $("#img-compare-divider");
    divider.addEventListener("pointerdown", (e) => {
      draggingCompare = true;
      divider.setPointerCapture(e.pointerId);
    });
    divider.addEventListener("pointermove", (e) => {
      if (!draggingCompare) return;
      const rect = $("#img-stage-wrap").getBoundingClientRect();
      const pct = ((e.clientX - rect.left) / rect.width) * 100;
      updateCompareCurtain(pct);
    });
    divider.addEventListener("pointerup", () => {
      draggingCompare = false;
    });

    window.addEventListener("resize", drawImageOverlayBoxes);

    $("#img-dl-jpg").addEventListener("click", () => {
      if (!state.imgAnnotatedUrl) return;
      const a = document.createElement("a");
      a.href = state.imgAnnotatedUrl;
      a.download = `${state.imgFilename.replace(/\.[^.]+$/, "")}_detected.jpg`;
      a.click();
    });

    $("#img-dl-json").addEventListener("click", () => {
      if (!state.imgSummary) return;
      const blob = new Blob(
        [JSON.stringify({ summary: state.imgSummary, detections: state.imgDetections }, null, 2)],
        { type: "application/json" }
      );
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${state.imgFilename.replace(/\.[^.]+$/, "")}_detections.json`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }

  /* ---------------- View 2: Video Line Editor & Counting ---------------- */
  async function loadSampleVideoFrame() {
    try {
      const res = await fetch("/samples/video/frame");
      if (!res.ok) return;
      await applyPreviewFrameResponse(res);
    } catch {
      /* sample video optional */
    }
  }

  async function applyPreviewFrameResponse(res) {
    state.vidMeta = {
      width: Number(res.headers.get("X-Video-Width") || 1920),
      height: Number(res.headers.get("X-Video-Height") || 1080),
      fps: Number(res.headers.get("X-Video-Fps") || 25),
      frames: Number(res.headers.get("X-Video-Frames") || 0),
    };
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      state.vidFrameImg = img;
      drawLineEditor();
      URL.revokeObjectURL(url);
    };
    img.src = url;
  }

  function drawLineEditor() {
    const canvas = $("#line-editor-canvas");
    const img = state.vidFrameImg;
    if (!canvas || !img) return;

    const maxW = canvas.parentElement?.clientWidth || 860;
    const aspect = img.naturalWidth / Math.max(1, img.naturalHeight);
    const w = Math.min(maxW, 960);
    const h = Math.round(w / aspect);
    if (w <= 0 || h <= 0) return;

    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);

    // Subtle dark scrim so line & arrows read cleanly over bright roads
    ctx.fillStyle = "rgba(11, 13, 17, 0.22)";
    ctx.fillRect(0, 0, w, h);

    const p1x = state.line.x1 * w;
    const p1y = state.line.y1 * h;
    const p2x = state.line.x2 * w;
    const p2y = state.line.y2 * h;

    // Counting line
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(p1x, p1y);
    ctx.lineTo(p2x, p2y);
    ctx.stroke();

    // Directional IN / OUT perpendicular indicators matching counter.py CCW math
    const dx = p2x - p1x;
    const dy = p2y - p1y;
    const len = Math.hypot(dx, dy) || 1;
    const nxIn = -dy / len;
    const nyIn = dx / len;
    const mx = (p1x + p2x) / 2;
    const my = (p1y + p2y) / 2;

    drawDirArrow(ctx, mx, my, mx + nxIn * 36, my + nyIn * 36, "#10b981", "IN");
    drawDirArrow(ctx, mx, my, mx - nxIn * 36, my - nyIn * 36, "#ef4444", "OUT");

    // Draggable endpoint handles
    drawHandle(ctx, p1x, p1y, "P1");
    drawHandle(ctx, p2x, p2y, "P2");

    $("#line-coord-readout").textContent =
      `P1(${state.line.x1.toFixed(2)}, ${state.line.y1.toFixed(2)}) → P2(${state.line.x2.toFixed(2)}, ${state.line.y2.toFixed(2)})`;
  }

  function drawDirArrow(ctx, x1, y1, x2, y2, color, text) {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();

    const angle = Math.atan2(y2 - y1, x2 - x1);
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - 8 * Math.cos(angle - 0.5), y2 - 8 * Math.sin(angle - 0.5));
    ctx.lineTo(x2 - 8 * Math.cos(angle + 0.5), y2 - 8 * Math.sin(angle + 0.5));
    ctx.closePath();
    ctx.fill();

    ctx.font = '600 11px "IBM Plex Mono", monospace';
    ctx.fillText(text, x2 + 6, y2 + 4);
  }

  function drawHandle(ctx, x, y, label) {
    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.arc(x, y, 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#0b0d11";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.font = '600 11px "IBM Plex Mono", monospace';
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, x - 7, y - 13);
  }

  async function loadInitialDemoResult() {
    try {
      const res = await fetch("/demo/sample-result");
      const data = await res.json();
      if (!data.available || !data.summary) return;
      renderVideoSummary(data.summary, data.timeline || [], "/demo/sample-result");
      $("#vid-player-empty").classList.add("hidden");
      $("#vid-result-player").classList.remove("hidden");
      $("#vid-result-player").src = "/demo/sample-result/video";
    } catch {
      /* ignore if sample_demo missing */
    }
  }

  function renderVideoSummary(summary, timeline, downloadBaseUrl) {
    $("#vid-total-crossings").textContent = String(summary.total_crossings ?? 0);
    $("#vid-total-in").textContent = String(summary.total_in ?? 0);
    $("#vid-total-out").textContent = String(summary.total_out ?? 0);
    $("#vid-tracks").textContent = String(summary.unique_tracks ?? 0);
    $("#vid-peak").textContent = String(summary.peak_simultaneous_objects ?? 0);
    $("#vid-duration").textContent = `${summary.duration_sec ?? 0}s`;
    $("#vid-fps-tag").textContent = `${summary.processing_fps ?? 0} FPS`;

    const alertsEl = $("#vid-alerts");
    alertsEl.innerHTML = (summary.alerts || [])
      .map((msg) => `<div class="alert-banner is-warn">${msg}</div>`)
      .join("");

    const tbody = $("#vid-class-tbody");
    tbody.innerHTML = CLASSES.map((cname) => {
      const cin = summary.in_by_class?.[cname] ?? 0;
      const cout = summary.out_by_class?.[cname] ?? 0;
      const ctot = summary.total_by_class?.[cname] ?? 0;
      return `
        <tr>
          <td><span class="swatch" style="--c:${CLASS_COLORS[cname]}"></span> ${cname}</td>
          <td class="num">${cin}</td>
          <td class="num">${cout}</td>
          <td class="num"><strong>${ctot}</strong></td>
        </tr>`;
    }).join("");

    const map = [
      ["#dl-video", "video"],
      ["#dl-events", "events"],
      ["#dl-timeline", "timeline"],
      ["#dl-summary", "summary"],
    ];
    map.forEach(([sel, key]) => {
      const el = $(sel);
      el.href = `${downloadBaseUrl}/${key}`;
      el.classList.remove("is-disabled");
    });

    renderTimelineChart(timeline || []);
  }

  function renderTimelineChart(rows) {
    const wrap = $("#vid-timeline-chart");
    if (!rows.length) {
      wrap.innerHTML = `<div class="empty-cell">Chưa có dữ liệu lưu lượng theo thời gian</div>`;
      return;
    }

    const W = 760;
    const H = 190;
    const pad = { l: 38, r: 16, t: 14, b: 28 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;
    const maxY = Math.max(1, ...rows.map((r) => Math.max(r.crossings_in, r.crossings_out)));
    const groupW = iw / rows.length;
    const barW = Math.max(6, Math.min(24, groupW * 0.34));

    let barsSvg = "";
    let labelsSvg = "";
    rows.forEach((r, i) => {
      const cx = pad.l + i * groupW + groupW / 2;
      const hIn = (r.crossings_in / maxY) * ih;
      const hOut = (r.crossings_out / maxY) * ih;
      const tip = `${r.start_sec}s – ${r.end_sec}s<br>IN: <b>${r.crossings_in}</b> | OUT: <b>${r.crossings_out}</b><br>TB đối tượng/frame: ${r.avg_objects}`;
      barsSvg += `
        <rect class="tl-bar" x="${(cx - barW - 1.5).toFixed(1)}" y="${(pad.t + ih - hIn).toFixed(1)}" width="${barW.toFixed(1)}" height="${hIn.toFixed(1)}" rx="2" fill="#10b981" data-tip="${tip.replace(/"/g, "&quot;")}" />
        <rect class="tl-bar" x="${(cx + 1.5).toFixed(1)}" y="${(pad.t + ih - hOut).toFixed(1)}" width="${barW.toFixed(1)}" height="${hOut.toFixed(1)}" rx="2" fill="#ef4444" data-tip="${tip.replace(/"/g, "&quot;")}" />`;
      labelsSvg += `<text x="${cx.toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="var(--ink-tertiary)" font-size="10" font-family="IBM Plex Mono, monospace">${r.start_sec}s</text>`;
    });

    const gridLines = [0, 0.5, 1]
      .map((f) => {
        const y = pad.t + ih * (1 - f);
        const val = Math.round(maxY * f);
        return `
          <line x1="${pad.l}" y1="${y.toFixed(1)}" x2="${W - pad.r}" y2="${y.toFixed(1)}" stroke="var(--border-hair)" />
          <text x="${pad.l - 6}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="var(--ink-tertiary)" font-size="10" font-family="IBM Plex Mono, monospace">${val}</text>`;
      })
      .join("");

    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">${gridLines}${barsSvg}${labelsSvg}</svg>`;
    wrap.querySelectorAll(".tl-bar").forEach((bar) => {
      bar.addEventListener("mousemove", (e) => showTooltip(e, bar.dataset.tip));
      bar.addEventListener("mouseleave", hideTooltip);
    });
  }

  async function startVideoAnalysis() {
    if (state.vidSource === "upload" && !state.vidUploadedFile) {
      toast("Hãy chọn file video .mp4 trước khi chạy.", "error");
      return;
    }

    const btn = $("#vid-run-btn");
    btn.disabled = true;
    $("#vid-progress-wrap").classList.remove("hidden");
    $("#vid-progress-fill").style.width = "2%";
    $("#vid-progress-pct").textContent = "0%";
    $("#vid-progress-text").textContent = "Đang gửi tác vụ...";

    try {
      const fd = new FormData();
      fd.append("use_sample", String(state.vidSource === "sample"));
      if (state.vidSource === "upload" && state.vidUploadedFile) {
        fd.append("file", state.vidUploadedFile, state.vidUploadedFile.name);
      }
      fd.append("model_key", $("#vid-model-select").value);
      fd.append("conf", $("#vid-conf").value);
      fd.append("iou", "0.45");
      fd.append("sample_stride", $("#vid-stride").value);
      fd.append("x1_ratio", String(state.line.x1));
      fd.append("y1_ratio", String(state.line.y1));
      fd.append("x2_ratio", String(state.line.x2));
      fd.append("y2_ratio", String(state.line.y2));

      const res = await fetch("/analyze/video", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || "Không thể khởi chạy phân tích video");
      }
      const { job_id } = await res.json();
      state.vidJobId = job_id;
      pollVideoJob(job_id);
    } catch (err) {
      toast(`Lỗi phân tích video: ${err.message}`, "error");
      btn.disabled = false;
    }
  }

  function pollVideoJob(jobId) {
    if (state.vidPollTimer) clearInterval(state.vidPollTimer);
    state.vidPollTimer = setInterval(async () => {
      try {
        const res = await fetch(`/jobs/${jobId}`);
        const job = await res.json();
        $("#vid-progress-fill").style.width = `${job.progress || 0}%`;
        $("#vid-progress-pct").textContent = `${job.progress || 0}%`;
        $("#vid-progress-text").textContent =
          job.status === "running"
            ? `Đang xử lý ${job.processed_frames}/${job.total_frames} frames`
            : "Đang hoàn tất mã hóa H.264...";

        if (job.status === "completed") {
          clearInterval(state.vidPollTimer);
          $("#vid-run-btn").disabled = false;
          toast("Phân tích video hoàn tất.", "ok");
          renderVideoSummary(job.summary, job.timeline || [], `/jobs/${jobId}/download`);

          const player = $("#vid-result-player");
          player.src = `/jobs/${jobId}/download/video`;
          $("#vid-player-empty").classList.add("hidden");
          player.classList.remove("hidden");
          switchVideoStage("player");
        } else if (job.status === "failed") {
          clearInterval(state.vidPollTimer);
          $("#vid-run-btn").disabled = false;
          toast(`Job thất bại: ${job.error || "Unknown error"}`, "error");
        }
      } catch (err) {
        clearInterval(state.vidPollTimer);
        $("#vid-run-btn").disabled = false;
        toast(`Mất kết nối theo dõi job: ${err.message}`, "error");
      }
    }, 800);
  }

  function switchVideoStage(stage) {
    $$("#vid-stage-tabs .seg-btn").forEach((b) =>
      b.classList.toggle("is-active", b.dataset.stage === stage)
    );
    $("#vid-line-pane").classList.toggle("hidden", stage !== "line");
    $("#vid-player-pane").classList.toggle("hidden", stage !== "player");
    if (stage === "line") drawLineEditor();
  }

  function initVideoControls() {
    $("#vid-conf").addEventListener("input", (e) => {
      $("#vid-conf-val").textContent = Number(e.target.value).toFixed(2);
    });
    $("#vid-run-btn").addEventListener("click", startVideoAnalysis);

    $$("#vid-stage-tabs .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchVideoStage(btn.dataset.stage));
    });

    $$("#vid-source-toggle .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#vid-source-toggle .seg-btn").forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        state.vidSource = btn.dataset.source;
        $("#vid-upload-box").classList.toggle("hidden", state.vidSource !== "upload");
        if (state.vidSource === "sample") loadSampleVideoFrame();
      });
    });

    $("#vid-file-input").addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      state.vidUploadedFile = f;
      $("#vid-upload-name").textContent = f.name;
      const fd = new FormData();
      fd.append("file", f, f.name);
      const res = await fetch("/video/preview-frame", { method: "POST", body: fd });
      if (res.ok) {
        await applyPreviewFrameResponse(res);
        switchVideoStage("line");
      } else {
        toast("Không đọc được frame đầu của video này.", "error");
      }
    });

    const presets = {
      low: { x1: 0.1, y1: 0.6, x2: 0.9, y2: 0.6 },
      mid: { x1: 0.1, y1: 0.45, x2: 0.9, y2: 0.45 },
      diag: { x1: 0.12, y1: 0.72, x2: 0.88, y2: 0.42 },
    };
    $$("#line-presets .pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.line = { ...presets[btn.dataset.preset] };
        drawLineEditor();
      });
    });

    // Interactive pointer dragging on counting-line canvas
    const canvas = $("#line-editor-canvas");
    canvas.addEventListener("pointerdown", (e) => {
      const rect = canvas.getBoundingClientRect();
      const nx = (e.clientX - rect.left) / rect.width;
      const ny = (e.clientY - rect.top) / rect.height;
      const d1 = Math.hypot(nx - state.line.x1, ny - state.line.y1);
      const d2 = Math.hypot(nx - state.line.x2, ny - state.line.y2);
      state.draggingHandle = d1 <= d2 ? "p1" : "p2";
      canvas.setPointerCapture(e.pointerId);
      updateDraggedPoint(nx, ny);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!state.draggingHandle) return;
      const rect = canvas.getBoundingClientRect();
      const nx = (e.clientX - rect.left) / rect.width;
      const ny = (e.clientY - rect.top) / rect.height;
      updateDraggedPoint(nx, ny);
    });
    canvas.addEventListener("pointerup", () => {
      state.draggingHandle = null;
    });

    window.addEventListener("resize", drawLineEditor);
  }

  function updateDraggedPoint(nx, ny) {
    const x = Math.round(Math.max(0.02, Math.min(0.98, nx)) * 100) / 100;
    const y = Math.round(Math.max(0.02, Math.min(0.98, ny)) * 100) / 100;
    if (state.draggingHandle === "p1") {
      state.line.x1 = x;
      state.line.y1 = y;
    } else if (state.draggingHandle === "p2") {
      state.line.x2 = x;
      state.line.y2 = y;
    }
    drawLineEditor();
  }

  /* ---------------- View 3: Model Benchmarks ---------------- */
  function renderBenchmarks() {
    const modelsObj = state.benchmarks?.models || {};
    const rows = Object.values(modelsObj);
    if (!rows.length) {
      $("#bench-tbody").innerHTML = `<tr><td colspan="11" class="empty-cell">Chưa có dữ liệu benchmark</td></tr>`;
      return;
    }

    const bestAcc = rows.reduce((a, b) => (b.mAP50 > a.mAP50 ? b : a));
    const fastest = rows.reduce((a, b) => (b.fps > a.fps ? b : a));
    const onnxRow = rows.find((r) => r.model_key === "yolo11s_onnx") || rows[0];

    $("#bench-highlights").innerHTML = `
      <div class="bench-stat">
        <span class="eyebrow">Độ chính xác cao nhất</span>
        <span class="bench-stat-value mono">${bestAcc.mAP50.toFixed(4)} mAP@50</span>
        <span class="bench-stat-sub">${bestAcc.display_name} • mAP@50-95: ${bestAcc.mAP50_95.toFixed(4)}</span>
      </div>
      <div class="bench-stat">
        <span class="eyebrow">Tốc độ suy luận nhanh nhất</span>
        <span class="bench-stat-value mono">${fastest.fps.toFixed(2)} FPS</span>
        <span class="bench-stat-sub">${fastest.display_name} (${fastest.latency_ms.toFixed(2)} ms/ảnh)</span>
      </div>
      <div class="bench-stat">
        <span class="eyebrow">Triển khai không cần GPU (ONNX)</span>
        <span class="bench-stat-value mono">${onnxRow.fps.toFixed(2)} FPS CPU</span>
        <span class="bench-stat-sub">${onnxRow.display_name} • Giữ nguyên ${onnxRow.mAP50.toFixed(4)} mAP@50</span>
      </div>`;

    // Table
    $("#bench-tbody").innerHTML = rows
      .sort((a, b) => b.mAP50 - a.mAP50)
      .map((r) => {
        const isTop = r.model_key === bestAcc.model_key;
        return `
          <tr>
            <td><strong>${r.display_name}</strong>${isTop ? '<span class="leader-badge">Production</span>' : ""}</td>
            <td class="mono">${r.backend}</td>
            <td class="mono">${r.device}</td>
            <td class="num"><div class="inline-meter"><span>${r.mAP50.toFixed(4)}</span><div class="inline-meter-track"><div class="inline-meter-fill" style="width:${r.mAP50 * 100}%"></div></div></div></td>
            <td class="num">${r.mAP50_95.toFixed(4)}</td>
            <td class="num">${r.macro_precision.toFixed(4)}</td>
            <td class="num">${r.macro_recall.toFixed(4)}</td>
            <td class="num">${r.macro_f1.toFixed(4)}</td>
            <td class="num">${r.latency_ms.toFixed(2)}</td>
            <td class="num"><strong>${r.fps.toFixed(2)}</strong></td>
            <td class="num">${r.size_mb.toFixed(2)}</td>
          </tr>`;
      })
      .join("");

    renderScatterChart(rows);
    renderPerClassChart(rows);
  }

  function renderScatterChart(rows) {
    const W = 540;
    const H = 300;
    const pad = { l: 48, r: 28, t: 24, b: 44 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;
    const maxFps = Math.ceil(Math.max(60, ...rows.map((r) => r.fps * 1.15)) / 15) * 15;
    const palette = ["#f59e0b", "#10b981", "#3b82f6", "#ef4444"];

    let grid = "";
    [0, 0.25, 0.5, 0.75, 1].forEach((f) => {
      const y = pad.t + ih * (1 - f);
      grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="var(--border-hair)" />`;
      grid += `<text x="${pad.l - 8}" y="${y + 3}" text-anchor="end" fill="var(--ink-tertiary)" font-size="10" font-family="IBM Plex Mono, monospace">${f.toFixed(2)}</text>`;
    });

    for (let tick = 0; tick <= maxFps; tick += 15) {
      const x = pad.l + (tick / maxFps) * iw;
      grid += `<text x="${x.toFixed(1)}" y="${H - 22}" text-anchor="middle" fill="var(--ink-tertiary)" font-size="10" font-family="IBM Plex Mono, monospace">${tick}</text>`;
    }

    let dots = "";
    rows.forEach((r, idx) => {
      const cx = pad.l + (r.fps / maxFps) * iw;
      const cy = pad.t + (1 - r.mAP50) * ih;
      const rad = Math.max(7, Math.min(20, Math.sqrt(r.size_mb) * 1.6));
      const color = palette[idx % palette.length];
      const tip = `<b>${r.display_name}</b><br>mAP@50: ${r.mAP50.toFixed(4)}<br>FPS: ${r.fps.toFixed(2)} (${r.device})<br>Size: ${r.size_mb} MB`;
      const anchor = cx > W - 170 ? "end" : "start";
      const dx = anchor === "end" ? -rad - 6 : rad + 6;
      dots += `
        <circle class="sc-dot" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${rad.toFixed(1)}" fill="${color}" fill-opacity="0.72" stroke="${color}" stroke-width="2" data-tip="${tip.replace(/"/g, "&quot;")}" />
        <text x="${(cx + dx).toFixed(1)}" y="${(cy + 4).toFixed(1)}" text-anchor="${anchor}" fill="var(--ink-primary)" font-size="11" font-weight="500">${r.display_name}</text>`;
    });

    const axisLabel = `<text x="${W / 2}" y="${H - 5}" text-anchor="middle" fill="var(--ink-tertiary)" font-size="11">Tốc độ suy luận (FPS)</text>`;
    const wrap = $("#bench-scatter-chart");
    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}${dots}${axisLabel}</svg>`;
    wrap.querySelectorAll(".sc-dot").forEach((el) => {
      el.addEventListener("mousemove", (e) => showTooltip(e, el.dataset.tip));
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  function renderPerClassChart(rows) {
    const validRows = rows.filter((r) => r.mAP50 > 0);
    const W = 480;
    const H = 290;
    const pad = { l: 42, r: 16, t: 28, b: 36 };
    const iw = W - pad.l - pad.r;
    const ih = H - pad.t - pad.b;
    const palette = ["#f59e0b", "#10b981", "#3b82f6"];
    const groupW = iw / CLASSES.length;
    const barW = Math.min(20, (groupW * 0.7) / Math.max(1, validRows.length));

    let grid = "";
    [0, 0.25, 0.5, 0.75, 1].forEach((f) => {
      const y = pad.t + ih * (1 - f);
      grid += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="var(--border-hair)" />`;
      grid += `<text x="${pad.l - 6}" y="${y + 3}" text-anchor="end" fill="var(--ink-tertiary)" font-size="10" font-family="IBM Plex Mono, monospace">${f.toFixed(2)}</text>`;
    });

    let bars = "";
    let labels = "";
    CLASSES.forEach((cname, ci) => {
      const startX = pad.l + ci * groupW + (groupW - validRows.length * (barW + 2)) / 2;
      validRows.forEach((r, ri) => {
        const ap = r.per_class?.[cname]?.ap50 || 0;
        const bh = ap * ih;
        const x = startX + ri * (barW + 2);
        const y = pad.t + ih - bh;
        const tip = `<b>${r.display_name}</b><br>${cname}: <b>${ap.toFixed(4)}</b> AP@50`;
        bars += `<rect class="pc-bar" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="2" fill="${palette[ri % palette.length]}" data-tip="${tip.replace(/"/g, "&quot;")}" />`;
      });
      labels += `<text x="${(pad.l + ci * groupW + groupW / 2).toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="var(--ink-secondary)" font-size="11">${cname}</text>`;
    });

    let legend = "";
    validRows.forEach((r, ri) => {
      const lx = pad.l + ri * 145;
      legend += `<rect x="${lx}" y="6" width="9" height="9" rx="2" fill="${palette[ri % palette.length]}" /><text x="${lx + 14}" y="14" fill="var(--ink-secondary)" font-size="10">${r.display_name}</text>`;
    });

    const wrap = $("#bench-perclass-chart");
    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${legend}${grid}${bars}${labels}</svg>`;
    wrap.querySelectorAll(".pc-bar").forEach((el) => {
      el.addEventListener("mousemove", (e) => showTooltip(e, el.dataset.tip));
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initNavigation();
    initImageControls();
    initVideoControls();
    bootstrap();
  });
})();
