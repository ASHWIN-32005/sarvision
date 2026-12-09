// app.js — drives the Review-1 SAR classification UI.
// Talks to the Flask backend: POST /classify, POST /chat.

// ---------------------------------------------------------------------
// Scroll reveal (progressive enhancement)
// .reveal elements are hidden only once this runs (see the `html.js`
// selector in style.css) and are unveiled as they enter the viewport via
// IntersectionObserver. Respects prefers-reduced-motion and falls back to
// "show everything immediately" if IntersectionObserver isn't supported.
// `window.revealNow(el)` lets other code (e.g. renderResults) reveal a
// panel the instant it's un-hidden, rather than waiting for a scroll.
// ---------------------------------------------------------------------
(function setupScrollReveal() {
  const prefersReducedMotion = window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const revealEls = document.querySelectorAll(".reveal");

  if (prefersReducedMotion || typeof IntersectionObserver === "undefined") {
    revealEls.forEach((el) => el.classList.add("is-visible"));
    window.revealNow = () => {};
    return;
  }

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.12, rootMargin: "0px 0px -40px 0px" }
  );

  revealEls.forEach((el) => observer.observe(el));

  // Reveal an element immediately (used when JS un-hides a panel that was
  // display:none -- it may already be in the viewport, so don't make the
  // user scroll to trigger its fade-in).
  window.revealNow = (el) => {
    if (!el) return;
    el.classList.add("is-visible");
    observer.unobserve(el);
  };
})();

// ---------------------------------------------------------------------
// Navigation: mobile menu toggle, sticky-nav scroll shadow, scroll-spy
// active link highlighting.
// ---------------------------------------------------------------------
(function setupNav() {
  const nav = document.getElementById("siteNav");
  const navToggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");
  if (!nav || !navToggle || !navLinks) return;

  navToggle.addEventListener("click", () => {
    const isOpen = nav.classList.toggle("is-menu-open");
    navToggle.setAttribute("aria-expanded", isOpen ? "true" : "false");
  });
  navLinks.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => {
      nav.classList.remove("is-menu-open");
      navToggle.setAttribute("aria-expanded", "false");
    });
  });

  const onScroll = () => {
    nav.classList.toggle("is-scrolled", window.scrollY > 8);
  };
  onScroll();
  window.addEventListener("scroll", onScroll, { passive: true });

  const navLinkEls = document.querySelectorAll("[data-nav-link]");
  if (navLinkEls.length && typeof IntersectionObserver !== "undefined") {
    const sectionMap = new Map();
    navLinkEls.forEach((link) => {
      const id = link.getAttribute("href").replace("#", "");
      const section = document.getElementById(id);
      if (section) sectionMap.set(section, link);
    });
    const spy = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          const link = sectionMap.get(entry.target);
          if (!link) return;
          if (entry.isIntersecting) {
            navLinkEls.forEach((l) => l.classList.remove("is-active"));
            link.classList.add("is-active");
          }
        });
      },
      { rootMargin: "-45% 0px -45% 0px" }
    );
    sectionMap.forEach((_, section) => spy.observe(section));
  }
})();

// ---------------------------------------------------------------------
// "Try it live" tabs (Classify, Match, Inspect, Contribute, Disaster).
// Standard ARIA tabs pattern: one tab selected at a time, arrow-key
// navigation between tabs, corresponding panel shown via the native
// `hidden` attribute (CSS handles the fade-in automatically since a
// CSS animation restarts whenever an element goes from display:none
// to displayed).
// ---------------------------------------------------------------------
(function setupTabs() {
  const tabs = Array.from(document.querySelectorAll(".tab[data-tab]"));
  if (!tabs.length) return;

  function activate(tab, { focus = false } = {}) {
    tabs.forEach((t) => {
      const selected = t === tab;
      t.setAttribute("aria-selected", selected ? "true" : "false");
      t.tabIndex = selected ? 0 : -1;
      const panel = document.getElementById("panel-" + t.dataset.tab);
      if (panel) panel.hidden = !selected;
    });
    if (focus) tab.focus();
  }

  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => activate(tab));
    tab.addEventListener("keydown", (e) => {
      let targetIndex = null;
      if (e.key === "ArrowRight" || e.key === "ArrowDown") targetIndex = (i + 1) % tabs.length;
      else if (e.key === "ArrowLeft" || e.key === "ArrowUp") targetIndex = (i - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") targetIndex = 0;
      else if (e.key === "End") targetIndex = tabs.length - 1;
      if (targetIndex !== null) {
        e.preventDefault();
        activate(tabs[targetIndex], { focus: true });
      }
    });
  });
})();

// ---------------------------------------------------------------------
// Result <img> fade-in helper: keeps the image invisible (over a neutral
// placeholder background, see .image-card img in style.css) until it has
// actually loaded, instead of popping in mid-paint.
// ---------------------------------------------------------------------
function setResultImage(img, src) {
  if (!img) return;
  img.classList.remove("is-loaded");
  img.addEventListener("load", () => img.classList.add("is-loaded"), { once: true });
  img.src = src;
}

let sessionId = null;

const fileInput = document.getElementById("fileInput");
const sampleSelect = document.getElementById("sampleSelect");
const classifyBtn = document.getElementById("classifyBtn");
const statusMsg = document.getElementById("statusMsg");
const dropzone = document.getElementById("dropzone");
const dzFilename = document.getElementById("dzFilename");

const CLASS_COLORS = window.CLASS_COLORS || {};
function colorFor(className) {
  return CLASS_COLORS[className] || "#4f8cff";
}

const uploadPreviewBox = document.getElementById("uploadPreviewBox");
const uploadPreview = document.getElementById("uploadPreview");
let uploadPreviewObjectUrl = null;

function showUploadPreview(url) {
  uploadPreview.style.display = "block";
  uploadPreview.onerror = () => {
    // Some browsers (notably Chrome/Firefox) cannot render raw TIFF in an
    // <img> tag -- fall back to a text note instead of a broken-image icon.
    // Classification and GeoTIFF tag reading still work normally either
    // way; this only affects this immediate browser-side preview.
    uploadPreview.style.display = "none";
    uploadPreviewBox.querySelector(".preview-fallback")?.remove();
    const note = document.createElement("p");
    note.className = "hint preview-fallback";
    note.textContent = "Preview not available for this file type in your browser (common for .tif/.tiff) -- classification will still run normally on Classify.";
    uploadPreviewBox.appendChild(note);
  };
  uploadPreview.onload = () => {
    uploadPreviewBox.querySelector(".preview-fallback")?.remove();
  };
  uploadPreview.src = url;
  uploadPreviewBox.style.display = "block";
  window.revealNow && window.revealNow(uploadPreviewBox);
}

function hideUploadPreview() {
  uploadPreviewBox.style.display = "none";
  uploadPreview.style.display = "none";
  uploadPreview.removeAttribute("src");
  uploadPreviewBox.querySelector(".preview-fallback")?.remove();
  if (uploadPreviewObjectUrl) {
    URL.revokeObjectURL(uploadPreviewObjectUrl);
    uploadPreviewObjectUrl = null;
  }
}

function updateClassifyEnabled() {
  const hasFile = fileInput.files && fileInput.files.length > 0;
  const hasSample = sampleSelect.value !== "";
  classifyBtn.disabled = !(hasFile || hasSample);
  dzFilename.textContent = hasFile ? "✓ " + fileInput.files[0].name : "";

  if (hasFile) {
    if (uploadPreviewObjectUrl) URL.revokeObjectURL(uploadPreviewObjectUrl);
    uploadPreviewObjectUrl = URL.createObjectURL(fileInput.files[0]);
    showUploadPreview(uploadPreviewObjectUrl);
  } else if (hasSample) {
    showUploadPreview("/sample_image/" + encodeURIComponent(sampleSelect.value));
  } else {
    hideUploadPreview();
  }
}

fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) sampleSelect.value = "";
  updateClassifyEnabled();
});
sampleSelect.addEventListener("change", () => {
  if (sampleSelect.value !== "") fileInput.value = "";
  updateClassifyEnabled();
});

["dragenter", "dragover"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  });
});
dropzone.addEventListener("drop", (e) => {
  const files = e.dataTransfer.files;
  if (files && files.length > 0) {
    fileInput.files = files;
    sampleSelect.value = "";
    updateClassifyEnabled();
  }
});

classifyBtn.addEventListener("click", async () => {
  classifyBtn.disabled = true;
  classifyBtn.classList.add("loading");
  statusMsg.textContent = "Running ResNet50 classification + Grad-CAM...";

  try {
    let response;
    if (fileInput.files && fileInput.files.length > 0) {
      const formData = new FormData();
      formData.append("image", fileInput.files[0]);
      response = await fetch("/classify", { method: "POST", body: formData });
    } else {
      response = await fetch("/classify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample: sampleSelect.value }),
      });
    }

    const data = await response.json();
    if (!response.ok) {
      statusMsg.textContent = "Error: " + (data.error || "classification failed.");
      updateClassifyEnabled();
      return;
    }

    sessionId = data.session_id;
    renderResults(data);
    statusMsg.textContent = "Done.";
    document.getElementById("chatLog").innerHTML = "";
  } catch (err) {
    statusMsg.textContent = "Error: " + err;
  } finally {
    classifyBtn.classList.remove("loading");
    updateClassifyEnabled();
  }
});

function renderResults(data) {
  const resultsPanel = document.getElementById("resultsPanel");
  const gradcamPanel = document.getElementById("gradcamPanel");
  const chatPanel = document.getElementById("chatPanel");
  resultsPanel.style.display = "block";
  gradcamPanel.style.display = "block";
  chatPanel.style.display = "block";
  window.revealNow && [resultsPanel, gradcamPanel, chatPanel].forEach(window.revealNow);

  const predictedColor = colorFor(data.predicted_class);
  const predictedEl = document.getElementById("predictedClass");
  predictedEl.innerHTML = `<span class="swatch" style="background:${predictedColor}; --swatch-color:${predictedColor}"></span>${data.predicted_class}`;
  document.getElementById("confidenceValue").innerHTML =
    `<strong>${data.confidence.toFixed(2)}%</strong> confidence` +
    (data.is_trained ? "" : ' — <span class="untrained-flag">⚠️ untrained model</span>') +
    (data.is_trained && data.is_dual_modality ? ' — <span class="dual-modality-flag">trained on SAR + optical</span>' : "");

  const contributionNote = document.getElementById("contributionNote");
  if (data.contribution) {
    const decisionText = {
      auto_accepted: "🗂️ Added to the community dataset pool automatically (confidence met the 50% bar).",
      needs_review: "🕒 Added to the community pool's manual-review queue (confidence below the 50% bar).",
      rejected: "Not added to the community pool.",
    }[data.contribution.decision] || data.contribution.decision;
    contributionNote.textContent = decisionText;
  } else {
    contributionNote.textContent = "";
  }

  const probBars = document.getElementById("probBars");
  probBars.innerHTML = "";
  data.probabilities.forEach((row) => {
    const color = colorFor(row.class);
    const rowEl = document.createElement("div");
    rowEl.className = "prob-row";
    rowEl.innerHTML = `
      <div class="prob-label"><span class="dot" style="background:${color}"></span>${row.class}</div>
      <div class="prob-track"><div class="prob-fill" style="background:${color}"></div></div>
      <div class="prob-pct">${row.percent.toFixed(2)}%</div>
    `;
    probBars.appendChild(rowEl);
    // animate the fill in on the next frame so the CSS transition triggers
    requestAnimationFrame(() => {
      rowEl.querySelector(".prob-fill").style.width = Math.min(row.percent, 100) + "%";
    });
  });

  document.getElementById("targetLayer").textContent = data.target_layer;
  setResultImage(document.getElementById("imgOriginal"), data.images.original);
  setResultImage(document.getElementById("imgHeatmap"), data.images.heatmap_overlay);
  setResultImage(document.getElementById("imgHighlighted"), data.images.highlighted_region);
  document.getElementById("structuredContext").textContent = data.structured_context;
}

async function sendQuestion(question) {
  if (!sessionId) return;
  appendChatMessage("user", question);
  const chatInput = document.getElementById("chatInput");
  chatInput.value = "";

  const thinkingEl = appendChatMessage("assistant", "Thinking...");
  thinkingEl.classList.add("thinking");

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, question }),
    });
    const data = await response.json();
    thinkingEl.remove();
    if (!response.ok) {
      appendChatMessage("error", "⚠️ " + (data.error || "chatbot error."));
      return;
    }
    appendChatMessage("assistant", data.reply);
  } catch (err) {
    thinkingEl.remove();
    appendChatMessage("error", "⚠️ " + err);
  }
}

function appendChatMessage(role, text) {
  const log = document.getElementById("chatLog");
  const el = document.createElement("div");
  el.className = "chat-msg " + role;
  el.textContent = text;
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
  return el;
}

document.getElementById("chatForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const chatInput = document.getElementById("chatInput");
  const q = chatInput.value.trim();
  if (q) sendQuestion(q);
});

document.querySelectorAll(".example-btn").forEach((btn) => {
  btn.addEventListener("click", () => sendQuestion(btn.dataset.q));
});

// ---------------------------------------------------------------------
// Multi-Source Image Matching (Future Work item — implemented)
// Talks to the Flask backend: POST /match.
// ---------------------------------------------------------------------
const fileInputA = document.getElementById("fileInputA");
const fileInputB = document.getElementById("fileInputB");
const sampleSelectA = document.getElementById("sampleSelectA");
const sampleSelectB = document.getElementById("sampleSelectB");
const matchBtn = document.getElementById("matchBtn");
const matchStatusMsg = document.getElementById("matchStatusMsg");
const dropzoneA = document.getElementById("dropzoneA");
const dropzoneB = document.getElementById("dropzoneB");
const dzFilenameA = document.getElementById("dzFilenameA");
const dzFilenameB = document.getElementById("dzFilenameB");

function updateMatchEnabled() {
  const hasA = (fileInputA.files && fileInputA.files.length > 0) || sampleSelectA.value !== "";
  const hasB = (fileInputB.files && fileInputB.files.length > 0) || sampleSelectB.value !== "";
  matchBtn.disabled = !(hasA && hasB);
  dzFilenameA.textContent = fileInputA.files && fileInputA.files.length > 0 ? "✓ " + fileInputA.files[0].name : "";
  dzFilenameB.textContent = fileInputB.files && fileInputB.files.length > 0 ? "✓ " + fileInputB.files[0].name : "";
}

function wireMatchDropzone(dropzone, fileInput, otherSelect) {
  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer.files;
    if (files && files.length > 0) {
      fileInput.files = files;
      otherSelect.value = "";
      updateMatchEnabled();
    }
  });
}

fileInputA.addEventListener("change", () => {
  if (fileInputA.files.length > 0) sampleSelectA.value = "";
  updateMatchEnabled();
});
fileInputB.addEventListener("change", () => {
  if (fileInputB.files.length > 0) sampleSelectB.value = "";
  updateMatchEnabled();
});
sampleSelectA.addEventListener("change", () => {
  if (sampleSelectA.value !== "") fileInputA.value = "";
  updateMatchEnabled();
});
sampleSelectB.addEventListener("change", () => {
  if (sampleSelectB.value !== "") fileInputB.value = "";
  updateMatchEnabled();
});

wireMatchDropzone(dropzoneA, fileInputA, sampleSelectA);
wireMatchDropzone(dropzoneB, fileInputB, sampleSelectB);

matchBtn.addEventListener("click", async () => {
  matchBtn.disabled = true;
  matchBtn.classList.add("loading");
  matchStatusMsg.textContent = "Extracting deep feature embeddings and comparing...";

  try {
    const formData = new FormData();
    if (fileInputA.files && fileInputA.files.length > 0) {
      formData.append("image_a", fileInputA.files[0]);
    } else {
      formData.append("sample_a", sampleSelectA.value);
    }
    if (fileInputB.files && fileInputB.files.length > 0) {
      formData.append("image_b", fileInputB.files[0]);
    } else {
      formData.append("sample_b", sampleSelectB.value);
    }

    const response = await fetch("/match", { method: "POST", body: formData });
    const data = await response.json();
    if (!response.ok) {
      matchStatusMsg.textContent = "Error: " + (data.error || "matching failed.");
      updateMatchEnabled();
      return;
    }
    renderMatchResults(data);
    matchStatusMsg.textContent = "Done.";
  } catch (err) {
    matchStatusMsg.textContent = "Error: " + err;
  } finally {
    matchBtn.classList.remove("loading");
    updateMatchEnabled();
  }
});

function renderMatchResults(data) {
  const matchResults = document.getElementById("matchResults");
  matchResults.style.display = "block";
  window.revealNow && window.revealNow(matchResults);
  setResultImage(document.getElementById("imgMatchA"), data.images.a);
  setResultImage(document.getElementById("imgMatchB"), data.images.b);
  document.getElementById("matchClassA").textContent =
    `Image A — ${data.class_a} (${data.confidence_a.toFixed(2)}%)`;
  document.getElementById("matchClassB").textContent =
    `Image B — ${data.class_b} (${data.confidence_b.toFixed(2)}%)`;
  document.getElementById("matchSimPct").textContent = data.similarity_percent.toFixed(2) + "%";
  document.getElementById("matchVerdict").textContent =
    data.verdict + (data.is_trained ? "" : " ⚠️ Untrained model — embeddings are ImageNet-only, not fine-tuned.");
  const fill = document.getElementById("matchSimFill");
  fill.style.width = "0%";
  requestAnimationFrame(() => {
    fill.style.width = Math.min(data.similarity_percent, 100) + "%";
  });
}

// ---------------------------------------------------------------------
// Modality & GeoTIFF Inspector (Future Work items — implemented)
// Talks to the Flask backend: POST /inspect.
// ---------------------------------------------------------------------
const fileInputInspect = document.getElementById("fileInputInspect");
const sampleSelectInspect = document.getElementById("sampleSelectInspect");
const inspectBtn = document.getElementById("inspectBtn");
const inspectStatusMsg = document.getElementById("inspectStatusMsg");
const dropzoneInspect = document.getElementById("dropzoneInspect");
const dzFilenameInspect = document.getElementById("dzFilenameInspect");

function updateInspectEnabled() {
  const hasFile = fileInputInspect.files && fileInputInspect.files.length > 0;
  const hasSample = sampleSelectInspect.value !== "";
  inspectBtn.disabled = !(hasFile || hasSample);
  dzFilenameInspect.textContent = hasFile ? "✓ " + fileInputInspect.files[0].name : "";
}

fileInputInspect.addEventListener("change", () => {
  if (fileInputInspect.files.length > 0) sampleSelectInspect.value = "";
  updateInspectEnabled();
});
sampleSelectInspect.addEventListener("change", () => {
  if (sampleSelectInspect.value !== "") fileInputInspect.value = "";
  updateInspectEnabled();
});

["dragenter", "dragover"].forEach((evt) => {
  dropzoneInspect.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzoneInspect.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((evt) => {
  dropzoneInspect.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzoneInspect.classList.remove("dragover");
  });
});
dropzoneInspect.addEventListener("drop", (e) => {
  const files = e.dataTransfer.files;
  if (files && files.length > 0) {
    fileInputInspect.files = files;
    sampleSelectInspect.value = "";
    updateInspectEnabled();
  }
});

inspectBtn.addEventListener("click", async () => {
  inspectBtn.disabled = true;
  inspectBtn.classList.add("loading");
  inspectStatusMsg.textContent = "Reading file tags and computing image statistics...";

  try {
    let response;
    if (fileInputInspect.files && fileInputInspect.files.length > 0) {
      const formData = new FormData();
      formData.append("image", fileInputInspect.files[0]);
      response = await fetch("/inspect", { method: "POST", body: formData });
    } else {
      response = await fetch("/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample: sampleSelectInspect.value }),
      });
    }

    const data = await response.json();
    if (!response.ok) {
      inspectStatusMsg.textContent = "Error: " + (data.error || "inspection failed.");
      updateInspectEnabled();
      return;
    }
    renderInspectResults(data);
    inspectStatusMsg.textContent = "Done.";
  } catch (err) {
    inspectStatusMsg.textContent = "Error: " + err;
  } finally {
    inspectBtn.classList.remove("loading");
    updateInspectEnabled();
  }
});

// --- Inspector result rendering -------------------------------------
// The inspector reports real metadata read out of the uploaded file. It is
// presented as labelled fields rather than a raw JSON dump so a reviewer can
// read it without parsing braces.

const CROP_MARKER = /\s*\[AppClassifyCropBottomPx=(\d+)\]\s*/;

function splitCropMarker(text) {
  if (!text) return { text: text || "", cropPx: null };
  const m = text.match(CROP_MARKER);
  if (!m) return { text: text, cropPx: null };
  return { text: text.replace(CROP_MARKER, " ").trim(), cropPx: parseInt(m[1], 10) };
}

function fmtCoord(lat, lon) {
  if (lat === null || lat === undefined || lon === null || lon === undefined) return null;
  const ns = lat >= 0 ? "N" : "S";
  const ew = lon >= 0 ? "E" : "W";
  return Math.abs(lat).toFixed(6) + "° " + ns + ", " + Math.abs(lon).toFixed(6) + "° " + ew;
}

function leadSentence(text, max) {
  if (!text) return "";
  const limit = max || 130;
  const cut = text.indexOf(". ");
  let s = cut > 0 && cut < limit ? text.slice(0, cut + 1) : text;
  if (s.length > limit) s = s.slice(0, limit - 1).trim() + "\u2026";
  return s.trim();
}

function fmtNumberList(v, unit) {
  if (!Array.isArray(v) || v.length === 0) return null;
  const body = v.map((n) => (typeof n === "number" ? (Number.isInteger(n) ? n : +n.toFixed(6)) : n)).join(" · ");
  return unit ? body + " " + unit : body;
}

// rows: [label, value, {wide, mono}]
function renderMetaGrid(el, rows) {
  el.innerHTML = "";
  rows.forEach(([label, value, opts]) => {
    if (value === null || value === undefined || value === "") return;
    const row = document.createElement("div");
    row.className = "meta-row" + (opts && opts.wide ? " meta-row-wide" : "");
    const k = document.createElement("span");
    k.className = "meta-key";
    k.textContent = label;
    const v = document.createElement("span");
    v.className = "meta-val" + (opts && opts.mono ? " meta-mono" : "");
    v.textContent = String(value);
    row.appendChild(k);
    row.appendChild(v);
    el.appendChild(row);
  });
  if (!el.children.length) {
    const row = document.createElement("div");
    row.className = "meta-row meta-row-wide";
    row.innerHTML = '<span class="meta-val">Nothing of this kind is embedded in the file.</span>';
    el.appendChild(row);
  }
}

function renderInspectResults(data) {
  const inspectResults = document.getElementById("inspectResults");
  inspectResults.style.display = "block";
  window.revealNow && window.revealNow(inspectResults);
  document.getElementById("inspectFormat").textContent = data.detected_format;
  document.getElementById("inspectRouting").textContent = data.routing_recommendation;

  // ---- GeoTIFF GIS tags
  const geoBlock = document.getElementById("geotiffBlock");
  if (data.geotiff && data.geotiff.is_geotiff) {
    geoBlock.style.display = "block";
    const g = data.geotiff;
    const desc = splitCropMarker(g.place_description);

    const parts = [];
    if (desc.text) parts.push("📍 " + leadSentence(desc.text));
    if (g.capture_datetime) parts.push("🕐 Captured " + g.capture_datetime + " UTC, per the file's own DateTime tag");
    if (g.crs) parts.push("🗺️ " + g.crs);
    document.getElementById("geotiffSummary").textContent =
      parts.join("  —  ") || "No place name or capture time embedded in this file.";

    const size = g.width && g.height ? g.width + " × " + g.height + " px" : null;
    renderMetaGrid(document.getElementById("geotiffMeta"), [
      ["Raster size", size],
      ["Bands", g.band_count],
      ["Pixel data type", g.dtype, { mono: true }],
      ["Coordinate system", g.crs, { mono: true }],
      ["Ground sample distance", fmtNumberList(g.pixel_scale, "m/px"), { mono: true }],
      ["Model tie point", fmtNumberList(g.tie_point), { mono: true }],
      ["Bounding box", fmtNumberList(g.bounding_box), { mono: true, wide: true }],
      ["Capture time", g.capture_datetime ? g.capture_datetime + " UTC" : null, { mono: true }],
      ["Caption band", desc.cropPx ? "Bottom " + desc.cropPx + " px is a burned-in location card — cropped off before the image reaches the classifier" : null, { wide: true }],
      ["Where this came from", desc.text, { wide: true }],
      ["Note", g.note, { wide: true }],
    ]);
  } else {
    geoBlock.style.display = "none";
  }

  // ---- Consumer EXIF GPS tags
  const exifBlock = document.getElementById("exifBlock");
  if (data.exif && data.exif.has_gps) {
    exifBlock.style.display = "block";
    const e = data.exif;
    const desc = splitCropMarker(e.place_description);

    const exifParts = [];
    if (desc.text) exifParts.push("📍 " + leadSentence(desc.text));
    if (e.capture_datetime) exifParts.push("🕐 Captured " + e.capture_datetime);
    const coord = fmtCoord(e.latitude, e.longitude);
    if (coord) exifParts.push("🌐 " + coord);
    document.getElementById("exifSummary").textContent = exifParts.join("  —  ");

    renderMetaGrid(document.getElementById("exifMeta"), [
      ["GPS tag present", e.has_gps ? "Yes — real EXIF GPSLatitude / GPSLongitude rationals" : null],
      ["Coordinates", coord, { mono: true }],
      ["Decimal degrees", coord ? e.latitude.toFixed(6) + ", " + e.longitude.toFixed(6) + "   (signed, WGS 84)" : null, { mono: true }],
      ["Capture time", e.capture_datetime, { mono: true }],
      ["Caption band", desc.cropPx ? "Bottom " + desc.cropPx + " px is a burned-in location card — cropped off before the image reaches the classifier" : null, { wide: true }],
      ["Where this came from", desc.text, { wide: true }],
      ["Note", e.note, { wide: true }],
    ]);
  } else {
    exifBlock.style.display = "none";
  }

  // ---- Raw pixel statistics
  const s = data.signals || {};
  renderMetaGrid(document.getElementById("imageSignals"), [
    ["Channel correlation", typeof s.channel_correlation === "number" ? s.channel_correlation.toFixed(4) : s.channel_correlation, { mono: true }],
    ["Mean saturation", typeof s.mean_saturation === "number" ? s.mean_saturation.toFixed(4) : s.mean_saturation, { mono: true }],
    ["Note", s.note, { wide: true }],
  ]);
}


// Contribution pool counts, as a small table rather than a JSON dump.
function renderPoolStats(el, stats) {
  el.innerHTML = "";
  if (!stats) return;
  const accepted = stats.accepted || {};
  const pending = stats.pending_review || {};
  const classes = Array.from(new Set(Object.keys(accepted).concat(Object.keys(pending)))).sort();
  if (!classes.length) {
    el.innerHTML = '<p class="hint" style="margin:8px 0 0;">No contributions in the pool yet \u2014 yours would be the first.</p>';
    return;
  }
  const head = document.createElement("div");
  head.className = "pool-row pool-head";
  head.innerHTML = "<span>Class</span><span>Accepted</span><span>Pending review</span>";
  el.appendChild(head);
  let ta = 0, tp = 0;
  classes.forEach((c) => {
    const a = accepted[c] || 0, pn = pending[c] || 0;
    ta += a; tp += pn;
    const row = document.createElement("div");
    row.className = "pool-row";
    row.innerHTML =
      "<span>" + c.replace(/_/g, " ") + "</span>" +
      '<span class="pool-num">' + a + "</span>" +
      '<span class="pool-num">' + pn + "</span>";
    el.appendChild(row);
  });
  const foot = document.createElement("div");
  foot.className = "pool-row pool-foot";
  foot.innerHTML = "<span>Total</span><span class=\"pool-num\">" + ta + "</span><span class=\"pool-num\">" + tp + "</span>";
  el.appendChild(foot);
}

// ---------------------------------------------------------------------
// Community Dataset Contribution (Future Work item — implemented)
// Talks to the Flask backend: POST /contribute.
// ---------------------------------------------------------------------
const fileInputContribute = document.getElementById("fileInputContribute");
const labelSelectContribute = document.getElementById("labelSelectContribute");
const contributeBtn = document.getElementById("contributeBtn");
const contributeStatusMsg = document.getElementById("contributeStatusMsg");
const dropzoneContribute = document.getElementById("dropzoneContribute");
const dzFilenameContribute = document.getElementById("dzFilenameContribute");

function updateContributeEnabled() {
  const hasFile = fileInputContribute.files && fileInputContribute.files.length > 0;
  const hasLabel = labelSelectContribute.value !== "";
  contributeBtn.disabled = !(hasFile && hasLabel);
  dzFilenameContribute.textContent = hasFile ? "✓ " + fileInputContribute.files[0].name : "";
}

fileInputContribute.addEventListener("change", updateContributeEnabled);
labelSelectContribute.addEventListener("change", updateContributeEnabled);

["dragenter", "dragover"].forEach((evt) => {
  dropzoneContribute.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzoneContribute.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((evt) => {
  dropzoneContribute.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzoneContribute.classList.remove("dragover");
  });
});
dropzoneContribute.addEventListener("drop", (e) => {
  const files = e.dataTransfer.files;
  if (files && files.length > 0) {
    fileInputContribute.files = files;
    updateContributeEnabled();
  }
});

contributeBtn.addEventListener("click", async () => {
  contributeBtn.disabled = true;
  contributeBtn.classList.add("loading");
  contributeStatusMsg.textContent = "Running your image through the classifier...";

  try {
    const formData = new FormData();
    formData.append("image", fileInputContribute.files[0]);
    formData.append("label", labelSelectContribute.value);

    const response = await fetch("/contribute", { method: "POST", body: formData });
    const data = await response.json();
    if (!response.ok) {
      contributeStatusMsg.textContent = "Error: " + (data.error || "contribution failed.");
      updateContributeEnabled();
      return;
    }
    renderContributeResults(data);
    contributeStatusMsg.textContent = "Done.";
  } catch (err) {
    contributeStatusMsg.textContent = "Error: " + err;
  } finally {
    contributeBtn.classList.remove("loading");
    updateContributeEnabled();
  }
});

function renderContributeResults(data) {
  const contributeResults = document.getElementById("contributeResults");
  contributeResults.style.display = "block";
  window.revealNow && window.revealNow(contributeResults);

  const decisionEl = document.getElementById("contributeDecision");
  const decisionLabels = {
    auto_accepted: "✅ Accepted automatically",
    needs_review: "🕒 Queued for manual review",
    rejected: "❌ Rejected",
  };
  decisionEl.textContent = decisionLabels[data.decision] || data.decision;

  document.getElementById("contributeReason").textContent = data.reason;

  const probBars = document.getElementById("contributeProbBars");
  probBars.innerHTML = "";
  data.probabilities.forEach((row) => {
    const color = colorFor(row.class);
    const rowEl = document.createElement("div");
    rowEl.className = "prob-row";
    rowEl.innerHTML = `
      <div class="prob-label"><span class="dot" style="background:${color}"></span>${row.class}</div>
      <div class="prob-track"><div class="prob-fill" style="background:${color}"></div></div>
      <div class="prob-pct">${row.percent.toFixed(2)}%</div>
    `;
    probBars.appendChild(rowEl);
    requestAnimationFrame(() => {
      rowEl.querySelector(".prob-fill").style.width = Math.min(row.percent, 100) + "%";
    });
  });

  renderPoolStats(document.getElementById("contributePoolStats"), data.pool_stats);
  if (typeof fetchGallery === "function") fetchGallery();
}

// ---------------------------------------------------------------------
// Contribution gallery: browse the images actually stored on disk under
// models/contributions/{accepted,pending_review}/<ClassName>/*.png.
// Talks to the Flask backend: GET /contributions/gallery.
// ---------------------------------------------------------------------
let _galleryBucket = "accepted";
let _galleryCache = null;

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

function renderGalleryBucket() {
  const grid = document.getElementById("galleryGrid");
  if (!grid || !_galleryCache) return;

  const byClass = _galleryCache[_galleryBucket] || {};
  const classNames = Object.keys(byClass).sort();

  if (classNames.length === 0) {
    grid.innerHTML = '<p class="gallery-empty">No images in this bucket yet.</p>';
    return;
  }

  grid.innerHTML = classNames.map((className) => {
    const images = byClass[className];
    const thumbs = images.map((img) => `
      <div class="gallery-thumb">
        <img src="${img.url}" alt="${escapeHtml(className)} contribution" loading="lazy">
      </div>
    `).join("");
    return `
      <div class="gallery-class-group">
        <p class="gallery-class-title">${escapeHtml(className)} (${images.length})</p>
        <div class="gallery-class-grid">${thumbs}</div>
      </div>
    `;
  }).join("");
}

async function fetchGallery() {
  const statusMsg = document.getElementById("galleryStatusMsg");
  if (statusMsg) statusMsg.textContent = "Loading submitted images...";
  try {
    const response = await fetch("/contributions/gallery");
    const data = await response.json();
    if (!response.ok) {
      if (statusMsg) statusMsg.textContent = "Error: " + (data.error || "could not load gallery.");
      return;
    }
    _galleryCache = data;
    renderGalleryBucket();
    if (statusMsg) statusMsg.textContent = "";
  } catch (err) {
    if (statusMsg) statusMsg.textContent = "Error: " + err;
  }
}

(function setupGallery() {
  const grid = document.getElementById("galleryGrid");
  if (!grid) return; // contribute panel/gallery not present on this page

  document.querySelectorAll(".gallery-bucket-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".gallery-bucket-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      _galleryBucket = btn.dataset.bucket;
      renderGalleryBucket();
    });
  });

  const refreshBtn = document.getElementById("galleryRefreshBtn");
  if (refreshBtn) refreshBtn.addEventListener("click", fetchGallery);

  fetchGallery();
})();

// ---------------------------------------------------------------------
// Disaster Management: Before/After Flood Proxy — FUTURE WORK, not implemented.
// No live UI controls exist for this on the page (see templates/index.html);
// intentionally no JS wiring here. See src/disaster.py for why: the classifier
// was trained for static per-image labeling, not change detection, so a reliable
// flood signal from differencing its probabilities has proven difficult to produce.
// ---------------------------------------------------------------------

// ---------------------------------------------------------------------
// Flood Extent: Before / After  (POST /disaster_compare)
// Water is segmented from low SAR backscatter, not from the classifier.
// ---------------------------------------------------------------------
const fileInputBefore = document.getElementById("fileInputBefore");
const fileInputAfter = document.getElementById("fileInputAfter");
const floodBtn = document.getElementById("floodBtn");
const floodStatusMsg = document.getElementById("floodStatusMsg");

if (floodBtn) {
  let floodRunning = false;

  const wire = (dzId, inputId, nameId) => {
    const dz = document.getElementById(dzId);
    const input = document.getElementById(inputId);
    const name = document.getElementById(nameId);
    if (!dz) return;
    ["dragenter", "dragover"].forEach((e) =>
      dz.addEventListener(e, (ev) => { ev.preventDefault(); dz.classList.add("dragover"); }));
    ["dragleave", "drop"].forEach((e) =>
      dz.addEventListener(e, (ev) => { ev.preventDefault(); dz.classList.remove("dragover"); }));
    dz.addEventListener("drop", (ev) => {
      if (ev.dataTransfer.files && ev.dataTransfer.files.length) {
        input.files = ev.dataTransfer.files;
        if (name) name.textContent = "\u2713 " + ev.dataTransfer.files[0].name;
        updateFloodEnabled(true);
      }
    });
    input.addEventListener("change", () => {
      name.textContent = input.files && input.files[0] ? "✓ " + input.files[0].name : "";
      updateFloodEnabled(true);
    });
  };

  function updateFloodEnabled(autoRun) {
    const a = fileInputBefore.files && fileInputBefore.files.length;
    const b = fileInputAfter.files && fileInputAfter.files.length;
    // SAR mode differences two images, so it needs both. Photograph mode
    // segments each photo on its own, so a single "after" photo is enough --
    // most real flood photographs have no matching before shot.
    const ready = floodMode() === "photo" ? !!b : !!(a && b);
    floodBtn.disabled = !ready;
    // Label automatically the moment both images are in. The user asked for
    // one upload step, not upload-then-click.
    if (autoRun && ready && !floodRunning) runFloodAnalysis();
  }

  wire("dropzoneBefore", "fileInputBefore", "dzFilenameBefore");
  wire("dropzoneAfter", "fileInputAfter", "dzFilenameAfter");

  async function runFloodAnalysis() {
    // Both images are present, so label without waiting for a click. The
    // button stays as an explicit re-run.
    if (floodRunning) return;
    floodRunning = true;
    floodBtn.disabled = true;
    floodBtn.classList.add("loading");
    floodStatusMsg.textContent = "Segmenting water in both images...";
    try {
      const photoMode = floodMode() === "photo";
      const fd = new FormData();
      if (fileInputBefore.files && fileInputBefore.files.length)
        fd.append("before", fileInputBefore.files[0]);
      if (fileInputAfter.files && fileInputAfter.files.length)
        fd.append("after", fileInputAfter.files[0]);
      const res = await fetch(photoMode ? "/flood_photo" : "/disaster_compare",
                              { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        floodStatusMsg.textContent = "Error: " + (data.error || "comparison failed.");
        return;
      }
      if (photoMode) renderPhotoResults(data);
      else renderFloodResults(data);
      floodStatusMsg.textContent = "Done.";
    } catch (err) {
      floodStatusMsg.textContent = "Error: " + err;
    } finally {
      floodRunning = false;
      floodBtn.classList.remove("loading");
      updateFloodEnabled();
    }
  }


  function floodMode() {
    const sel = document.querySelector('input[name="floodMode"]:checked');
    return sel ? sel.value : "sar";
  }

  // Photograph mode. Each photo is segmented on its own -- ground photos are
  // not aligned, so nothing is differenced. See src/flood_photo.py.
  function renderPhotoResults(d) {
    const sar = document.getElementById("floodResults");
    if (sar) sar.style.display = "none";
    const box = document.getElementById("photoResults");
    if (!box) return;
    box.innerHTML = "";
    const v = document.createElement("p");
    v.className = "hint";
    v.textContent = d.verdict || "";
    box.appendChild(v);

    const row = document.createElement("div");
    row.className = "image-row";
    row.style.cssText = "display:flex; gap:14px; flex-wrap:wrap;";
    ["before", "after"].forEach((k) => {
      const src = d.images && d.images[k + "_labelled"];
      if (!src) return;
      const st = (d.stats && d.stats[k]) || {};
      const card = document.createElement("div");
      card.className = "image-card";
      card.style.cssText = "flex:1 1 300px; min-width:260px;";
      const h = document.createElement("strong");
      h.textContent = k === "before" ? "Before" : "After (flooded area in red)";
      const img = document.createElement("img");
      img.alt = k + " photo with segmented water highlighted";
      const cap = document.createElement("div");
      cap.className = "hint";
      cap.textContent = `water ${st.water_percent_of_frame}% of frame, ` +
                        `${st.region_count} region(s)`;
      card.appendChild(h); card.appendChild(img); card.appendChild(cap);
      row.appendChild(card);
      setResultImage(img, src);
    });
    box.appendChild(row);

    if (d.limitations && d.limitations.length) {
      const det = document.createElement("details");
      det.style.marginTop = "14px";
      const sum = document.createElement("summary");
      sum.textContent = "What this does and does not measure";
      det.appendChild(sum);
      const ul = document.createElement("ul");
      ul.className = "hint";
      d.limitations.forEach((t) => {
        const li = document.createElement("li"); li.textContent = t; ul.appendChild(li);
      });
      det.appendChild(ul);
      box.appendChild(det);
    }
    box.style.display = "";
  }

  document.querySelectorAll('input[name="floodMode"]').forEach((r) => {
    r.addEventListener("change", () => {
      const opt = document.getElementById("beforeOptional");
      if (opt) {
        // SAR mode differences the two images, so Before is required there.
        opt.textContent = floodMode() === "photo" ? "(optional)" : "(required)";
      }
      const hint = document.getElementById("floodModeHint");
      if (hint) {
        hint.textContent = floodMode() === "photo"
          ? "Each photo is segmented on its own; photos are not aligned, so nothing is differenced."
          : "Water is radar-dark, so the flood is what turned dark between the two.";
      }
      const sar = document.getElementById("floodResults");
      const ph = document.getElementById("photoResults");
      if (sar) sar.style.display = "none";
      if (ph) ph.style.display = "none";
      updateFloodEnabled(false);
    });
  });

  floodBtn.addEventListener("click", runFloodAnalysis);

  function renderFloodResults(d) {
    const ph = document.getElementById("photoResults");
    if (ph) ph.style.display = "none";
    const box = document.getElementById("floodResults");
    box.style.display = "block";
    window.revealNow && window.revealNow(box);

    document.getElementById("floodVerdict").textContent = d.verdict;

    const ha = (v) => (v || v === 0) ? "  (" + v + " ha)" : "";
    renderMetaGrid(document.getElementById("floodStats"), [
      ["\u25a0 FLOODED AREA",
       d.flooded_fraction + "% of the scene" + ha(d.flooded_hectares) +
       "  \u2014 dry before, under water after", { mono: true }],
      ["\u25a0 Water already there",
       Math.min(d.water_fraction_before, d.water_fraction_after) +
       "%  \u2014 the river or lake, not flooding", { mono: true }],
      ["Scene area", d.scene_area_ha + " ha  (" + d.width + " \u00d7 " + d.height +
       " px at " + d.pixel_size_m + " m)", { mono: true }],
      ["Water threshold", d.threshold_db + " dB  \u2014 open water is radar-dark", { mono: true }],
      ["Pair check", d.consistency_note, { wide: true }],
      ["Geometry warning", d.geometry_warning || null, { wide: true }],
    ]);

    setResultImage(document.getElementById("imgFloodBefore"), d.images.before);
    setResultImage(document.getElementById("imgFloodAfter"), d.images.after);
    setResultImage(document.getElementById("imgFloodOverlay"), d.images.overlay);

    const zw = document.getElementById("floodZoomWrap");
    if (d.zoom && d.images.flood_zoom) {
      zw.style.display = "block";
      setResultImage(document.getElementById("imgFloodZoom"), d.images.flood_zoom);
      document.getElementById("floodZoomCaption").textContent =
        "Cropped to the flooded region: a " + d.zoom.side_m + " m window, " +
        d.zoom.flooded_pct_of_crop + "% of it under new water. Red is the flooding; " +
        "blue is water that was already there.";
    } else {
      zw.style.display = "none";
    }

    document.getElementById("floodMethod").textContent = d.method;
    const ul = document.getElementById("floodLimits");
    ul.innerHTML = "";
    (d.limitations || []).forEach((l) => {
      const li = document.createElement("li");
      li.textContent = l;
      ul.appendChild(li);
    });
  }
}

/* ------------------------------------------------------------------ theme
   Light/dark switch. The theme is already applied by an inline script in
   <head> before first paint; this only handles clicks and keeps the button's
   label in step. */
(function () {
  const btn = document.getElementById("themeToggle");
  if (!btn) return;
  const root = document.documentElement;

  function sync() {
    const dark = root.getAttribute("data-theme") !== "light";
    btn.setAttribute("aria-pressed", dark ? "true" : "false");
    btn.setAttribute("aria-label",
      dark ? "Switch to light theme" : "Switch to dark theme");
    btn.title = dark ? "Light theme" : "Dark theme";
  }

  btn.addEventListener("click", () => {
    const next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
    root.setAttribute("data-theme", next);
    // Private mode can refuse storage; the theme still switches for this visit.
    try { localStorage.setItem("sarvision-theme", next); } catch (e) {}
    sync();
  });

  // Follow the OS only while the user has not chosen for themselves.
  if (window.matchMedia) {
    const mq = window.matchMedia("(prefers-color-scheme: light)");
    const onChange = (e) => {
      let stored = null;
      try { stored = localStorage.getItem("sarvision-theme"); } catch (err) {}
      if (stored !== "light" && stored !== "dark") {
        root.setAttribute("data-theme", e.matches ? "light" : "dark");
        sync();
      }
    };
    if (mq.addEventListener) mq.addEventListener("change", onChange);
    else if (mq.addListener) mq.addListener(onChange);
  }

  sync();
})();

// Reflect the initial flood mode in the Before label on first load.
(function () {
  const opt = document.getElementById("beforeOptional");
  const sel = document.querySelector('input[name="floodMode"]:checked');
  if (opt && sel) opt.textContent = sel.value === "photo" ? "(optional)" : "(required)";
})();
