/* =====================================================================
   motion.js -- presentation-only motion layer.
   Everything here is progressive enhancement: remove the <script> tag in
   index.html and the page still works exactly as before. All effects are
   disabled when the visitor prefers reduced motion.
   ===================================================================== */
(() => {
  "use strict";
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ---------- 1. scroll progress bar ---------- */
  const bar = document.createElement("div");
  bar.className = "scroll-progress";
  bar.innerHTML = '<span></span>';
  document.body.appendChild(bar);
  const fill = bar.firstElementChild;
  const onScroll = () => {
    const max = document.documentElement.scrollHeight - window.innerHeight;
    fill.style.transform = `scaleX(${max > 0 ? window.scrollY / max : 0})`;
  };
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  if (reduce) return;

  /* ---------- 2. staggered reveals ---------- */
  // Children of a revealed container come in one after another.
  document.querySelectorAll("[data-stagger]").forEach((group) => {
    [...group.children].forEach((child, i) => {
      child.style.setProperty("--stagger-delay", `${i * 70}ms`);
      child.classList.add("stagger-item");
    });
  });

  /* ---------- 3. count-up numbers ---------- */
  const countEls = document.querySelectorAll("[data-count]");
  if (countEls.length && "IntersectionObserver" in window) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (!e.isIntersecting) return;
        io.unobserve(e.target);
        const el = e.target;
        const target = parseFloat(el.dataset.count);
        const dp = (el.dataset.count.split(".")[1] || "").length;
        const dur = 1100;
        const t0 = performance.now();
        const tick = (now) => {
          const p = Math.min(1, (now - t0) / dur);
          const eased = 1 - Math.pow(1 - p, 3);
          el.textContent = (target * eased).toFixed(dp);
          if (p < 1) requestAnimationFrame(tick);
          else el.textContent = target.toFixed(dp);
        };
        requestAnimationFrame(tick);
      });
    }, { threshold: 0.4 });
    countEls.forEach((el) => io.observe(el));
  }

  /* ---------- 4. rotating word in the hero ---------- */
  const rot = document.querySelector("[data-rotate]");
  if (rot) {
    const words = rot.dataset.rotate.split("|");
    let i = 0;
    rot.textContent = words[0];
    setInterval(() => {
      rot.classList.add("is-out");
      setTimeout(() => {
        i = (i + 1) % words.length;
        rot.textContent = words[i];
        rot.classList.remove("is-out");
      }, 320);
    }, 2800);
  }

  /* ---------- 5. cursor spotlight on cards ---------- */
  const spotlightSel = ".feature-card, .step, .result-card, .panel";
  document.querySelectorAll(spotlightSel).forEach((card) => {
    card.classList.add("has-spotlight");
    card.addEventListener("pointermove", (ev) => {
      const r = card.getBoundingClientRect();
      card.style.setProperty("--mx", `${ev.clientX - r.left}px`);
      card.style.setProperty("--my", `${ev.clientY - r.top}px`);
    });
  });

  /* ---------- 5b. hero compare slider (drag / keyboard) ---------- */
  document.querySelectorAll("[data-compare]").forEach((fig) => {
    const handle = fig.querySelector(".shot-handle");
    const reveal = fig.querySelector(".shot-reveal");
    const setSplit = (pct) => {
      const v = Math.max(0, Math.min(100, pct));
      fig.style.setProperty("--split", v + "%");
      if (handle) handle.setAttribute("aria-valuenow", Math.round(v));
    };
    const fromEvent = (ev) => {
      const r = fig.getBoundingClientRect();
      setSplit(((ev.clientX - r.left) / r.width) * 100);
    };
    let dragging = false;
    fig.addEventListener("pointerdown", (ev) => {
      dragging = true; fig.setPointerCapture(ev.pointerId); fromEvent(ev);
    });
    fig.addEventListener("pointermove", (ev) => { if (dragging) fromEvent(ev); });
    ["pointerup", "pointercancel"].forEach((e) =>
      fig.addEventListener(e, () => { dragging = false; }));
    if (handle) {
      handle.setAttribute("role", "slider");
      handle.setAttribute("aria-valuemin", "0");
      handle.setAttribute("aria-valuemax", "100");
      handle.setAttribute("aria-valuenow", "50");
      handle.addEventListener("keydown", (ev) => {
        const cur = parseFloat(getComputedStyle(fig).getPropertyValue("--split")) || 50;
        if (ev.key === "ArrowLeft") { setSplit(cur - 4); ev.preventDefault(); }
        if (ev.key === "ArrowRight") { setSplit(cur + 4); ev.preventDefault(); }
      });
    }
    // a slow sweep the first time it scrolls into view, so the control
    // announces itself without the visitor having to guess
    if ("IntersectionObserver" in window) {
      const io = new IntersectionObserver((entries) => {
        entries.forEach((e) => {
          if (!e.isIntersecting) return;
          io.unobserve(e.target);
          const t0 = performance.now();
          const run = (now) => {
            const p = Math.min(1, (now - t0) / 1600);
            const eased = 0.5 + 0.34 * Math.sin(p * Math.PI * 2);
            if (!dragging) setSplit(eased * 100);
            if (p < 1) requestAnimationFrame(run);
          };
          setTimeout(() => requestAnimationFrame(run), 500);
        });
      }, { threshold: 0.5 });
      io.observe(fig);
    }
  });

  /* ---------- 6. hero mockup parallax ---------- */
  const mock = document.querySelector(".mockup-card, .shot");
  const hero = document.querySelector(".hero");
  if (mock && hero && matchMedia("(pointer: fine)").matches) {
    hero.addEventListener("pointermove", (ev) => {
      const r = hero.getBoundingClientRect();
      const x = (ev.clientX - r.left) / r.width - 0.5;
      const y = (ev.clientY - r.top) / r.height - 0.5;
      mock.style.setProperty("--tilt-y", `${x * 9 - 3.5}deg`);
      mock.style.setProperty("--tilt-x", `${-y * 7 + 1.5}deg`);
      mock.style.setProperty("--float-y", `${y * -8}px`);
    });
    hero.addEventListener("pointerleave", () => {
      mock.style.setProperty("--tilt-y", "-3.5deg");
      mock.style.setProperty("--tilt-x", "1.5deg");
      mock.style.setProperty("--float-y", "0px");
    });
  }

  /* ---------- 6b. pinned pipeline: the stage follows the active step ---------- */
  const psteps = [...document.querySelectorAll(".pstep")];
  const frames = [...document.querySelectorAll(".pframe")];
  const caption = document.querySelector("[data-caption]");
  const CAPTIONS = [
    "Raw SAR input",
    "Resized to 224 x 224",
    "ResNet50 inference",
    "Grad-CAM over conv5_block3_out",
    "Explained result",
  ];
  if (psteps.length && frames.length && "IntersectionObserver" in window) {
    const show = (i) => {
      psteps.forEach((s, k) => s.classList.toggle("is-active", k === i));
      frames.forEach((f, k) => f.classList.toggle("is-on", k === i));
      if (caption && CAPTIONS[i]) caption.textContent = CAPTIONS[i];
    };
    const io = new IntersectionObserver((entries) => {
      // pick the entry nearest the middle of the viewport
      const vis = entries.filter((e) => e.isIntersecting);
      if (!vis.length) return;
      const mid = innerHeight / 2;
      let best = null, bestD = Infinity;
      psteps.forEach((s, k) => {
        const r = s.getBoundingClientRect();
        const d = Math.abs(r.top + r.height / 2 - mid);
        if (r.bottom > 0 && r.top < innerHeight && d < bestD) { bestD = d; best = k; }
      });
      if (best !== null) show(best);
    }, { threshold: [0, 0.25, 0.5, 0.75, 1], rootMargin: "-20% 0px -20% 0px" });
    psteps.forEach((s) => io.observe(s));
    addEventListener("scroll", () => {
      const mid = innerHeight / 2;
      let best = null, bestD = Infinity;
      psteps.forEach((s, k) => {
        const r = s.getBoundingClientRect();
        const d = Math.abs(r.top + r.height / 2 - mid);
        if (r.bottom > 0 && r.top < innerHeight && d < bestD) { bestD = d; best = k; }
      });
      if (best !== null) show(best);
    }, { passive: true });
  }

  /* ---------- 6c. gallery filter chips ---------- */
  const chips = [...document.querySelectorAll(".gchip")];
  const tiles = [...document.querySelectorAll(".gtile")];
  if (chips.length && tiles.length) {
    chips.forEach((chip) => {
      chip.addEventListener("click", () => {
        const want = chip.dataset.filter;
        chips.forEach((c) => c.classList.toggle("is-on", c === chip));
        tiles.forEach((t) => {
          const show = want === "all" || t.dataset.class === want;
          t.classList.toggle("is-hidden", !show);
        });
      });
    });
  }

  /* ---------- 6d. unlock the assistant once a classification exists ---------- */
  const chatPanel = document.getElementById("chatPanel");
  if (chatPanel && "MutationObserver" in window) {
    // app.js sets chatPanel.style.display = "block" after rendering results.
    // Watch for that rather than patching app.js.
    const mo = new MutationObserver(() => {
      if (chatPanel.style.display === "block" && chatPanel.classList.contains("is-waiting")) {
        chatPanel.classList.remove("is-waiting");
      }
    });
    mo.observe(chatPanel, { attributes: true, attributeFilter: ["style"] });
    // belt and braces: a rendered answer also means it is live
    const log = document.getElementById("chatLog");
    if (log) new MutationObserver(() => {
      if (log.children.length) chatPanel.classList.remove("is-waiting");
    }).observe(log, { childList: true });
  }

  /* ---------- 7. marquee: duplicate the track so the loop is seamless ---------- */
  document.querySelectorAll(".marquee-track").forEach((track) => {
    track.append(...[...track.children].map((n) => {
      const c = n.cloneNode(true);
      c.setAttribute("aria-hidden", "true");
      return c;
    }));
  });
})();
