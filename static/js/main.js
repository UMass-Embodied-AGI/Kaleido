(function () {
  const pnav = document.getElementById("pnav");
  if (pnav) {
    const links = Array.from(pnav.querySelectorAll("a"));
    const sections = links.map((a) => document.querySelector(a.getAttribute("href")));
    const fill = pnav.querySelector(".pnav-fill");
    const hero = document.querySelector(".hero");

    const css = getComputedStyle(document.documentElement);
    const ca = hexToRgb(css.getPropertyValue("--c-a"));
    const cb = hexToRgb(css.getPropertyValue("--c-b"));
    links.forEach((a, i) => {
      const t = links.length > 1 ? i / (links.length - 1) : 0;
      const c = ca.map((v, k) => Math.round(v + (cb[k] - v) * t));
      a.style.setProperty("--c", `rgb(${c.join(",")})`);
    });

    function update() {
      const probe = window.scrollY + window.innerHeight * 0.3;
      const tops = sections.map((s) => s.getBoundingClientRect().top + window.scrollY);
      let i = 0;
      while (i + 1 < tops.length && tops[i + 1] <= probe) i++;
      const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2;
      if (atBottom) i = links.length - 1;

      let frac = 0;
      if (!atBottom && i + 1 < tops.length) {
        frac = Math.min(1, Math.max(0, (probe - tops[i]) / (tops[i + 1] - tops[i])));
      }
      const pos = (i + frac) / (links.length - 1);
      fill.style.setProperty("--hide", `${(1 - pos) * 100}%`);

      links.forEach((a, k) => {
        a.classList.toggle("active", k === i);
        a.classList.toggle("done", k < i);
      });
      pnav.classList.toggle("visible", window.scrollY > hero.offsetHeight * 0.35);
    }

    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update);
    update();
  }

  function hexToRgb(hex) {
    const h = hex.trim().replace("#", "");
    return [0, 2, 4].map((o) => parseInt(h.slice(o, o + 2), 16));
  }

  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-btn");
  const systemDark = window.matchMedia("(prefers-color-scheme: dark)");
  const isDark = () => root.getAttribute("data-theme") === "dark" || (!root.hasAttribute("data-theme") && systemDark.matches);

  function syncThemeBtn() {
    const dark = isDark();
    themeBtn.querySelector(".i-moon").toggleAttribute("hidden", dark);
    themeBtn.querySelector(".i-sun").toggleAttribute("hidden", !dark);
    themeBtn.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
  }

  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = isDark() ? "light" : "dark";
      root.classList.add("theme-anim");
      root.setAttribute("data-theme", next);
      try {
        localStorage.setItem("theme", next);
      } catch (e) {}
      syncThemeBtn();
      setTimeout(() => root.classList.remove("theme-anim"), 400);
    });
    systemDark.addEventListener("change", syncThemeBtn);
    syncThemeBtn();
  }

  document.querySelectorAll(".tabs").forEach((list) => {
    const tabs = Array.from(list.querySelectorAll(".tab"));
    const panels = tabs.map((t) => document.getElementById(t.getAttribute("aria-controls")));
    function select(i, focus) {
      tabs.forEach((t, k) => {
        t.setAttribute("aria-selected", k === i ? "true" : "false");
        t.tabIndex = k === i ? 0 : -1;
        panels[k].hidden = k !== i;
      });
      if (focus) tabs[i].focus();
    }
    tabs.forEach((t, i) => {
      t.addEventListener("click", () => select(i, false));
      t.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") select((i + 1) % tabs.length, true);
        if (e.key === "ArrowLeft") select((i - 1 + tabs.length) % tabs.length, true);
      });
    });
    list.parentElement.classList.add("tabs-ready");
    select(0, false);
  });

  document.querySelectorAll(".copy-btn").forEach((btn) => {
    const label = btn.querySelector("span");
    btn.addEventListener("click", async () => {
      const text = document.getElementById(btn.dataset.copyTarget).innerText;
      try {
        await navigator.clipboard.writeText(text);
      } catch (err) {
        const area = document.createElement("textarea");
        area.value = text;
        document.body.appendChild(area);
        area.select();
        document.execCommand("copy");
        area.remove();
      }
      btn.classList.add("copied");
      label.textContent = "Copied!";
      setTimeout(() => {
        btn.classList.remove("copied");
        label.textContent = "Copy";
      }, 1600);
    });
  });

  const layer = document.createElement("div");
  layer.className = "hl-layer";
  layer.setAttribute("aria-hidden", "true");
  document.body.appendChild(layer);
  document.documentElement.classList.add("hl-ready");

  const marks = [];
  let queued = false;

  function visibleBox(el) {
    let box = { left: -Infinity, top: -Infinity, right: Infinity, bottom: Infinity };
    for (; el && el !== document.body; el = el.parentElement) {
      const cs = getComputedStyle(el);
      if (cs.overflowX !== "visible" || cs.overflowY !== "visible") {
        const r = el.getBoundingClientRect();
        box = {
          left: Math.max(box.left, r.left + el.clientLeft),
          top: Math.max(box.top, r.top + el.clientTop),
          right: Math.min(box.right, r.left + el.clientLeft + el.clientWidth),
          bottom: Math.min(box.bottom, r.top + el.clientTop + el.clientHeight),
        };
      }
    }
    return box;
  }

  function textRects(range) {
    const root = range.commonAncestorContainer;
    const rects = [];
    const addNode = (node) => {
      const r = document.createRange();
      r.selectNodeContents(node);
      if (node === range.startContainer) r.setStart(node, range.startOffset);
      if (node === range.endContainer) r.setEnd(node, range.endOffset);
      const box = visibleBox(node.parentElement);
      for (const rect of r.getClientRects()) {
        const c = {
          left: Math.max(rect.left, box.left),
          right: Math.min(rect.right, box.right),
          top: Math.max(rect.top, box.top),
          bottom: Math.min(rect.bottom, box.bottom),
        };
        c.width = c.right - c.left;
        c.height = c.bottom - c.top;
        if (c.width > 1 && c.height > 1) rects.push(c);
      }
    };
    if (root.nodeType === Node.TEXT_NODE) {
      addNode(root);
      return rects;
    }
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode: (n) =>
        n.textContent.trim() && range.intersectsNode(n) && !n.parentElement.closest(".hl-layer")
          ? NodeFilter.FILTER_ACCEPT
          : NodeFilter.FILTER_REJECT,
    });
    let n;
    let count = 0;
    while ((n = walker.nextNode()) && count++ < 2000) addNode(n);
    return rects;
  }

  function sameLine(a, b) {
    const overlap = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
    return overlap > Math.min(a.bottom - a.top, b.bottom - b.top) * 0.3;
  }

  function mergeLines(rects) {
    let lines = rects.map((r) => ({ left: r.left, right: r.right, top: r.top, bottom: r.bottom }));
    let merged = true;
    while (merged) {
      merged = false;
      const out = [];
      for (const r of lines) {
        const line = out.find((l) => sameLine(l, r));
        if (line) {
          line.left = Math.min(line.left, r.left);
          line.right = Math.max(line.right, r.right);
          line.top = Math.min(line.top, r.top);
          line.bottom = Math.max(line.bottom, r.bottom);
          merged = true;
        } else {
          out.push({ ...r });
        }
      }
      lines = out;
    }
    return lines.sort((a, b) => a.top - b.top);
  }

  function render() {
    queued = false;
    const sel = window.getSelection();
    let lines = [];
    if (sel && sel.rangeCount && !sel.isCollapsed) {
      for (let i = 0; i < sel.rangeCount; i++) lines = lines.concat(mergeLines(textRects(sel.getRangeAt(i))));
    }
    const sx = window.scrollX;
    const sy = window.scrollY;
    lines.forEach((l, i) => {
      let m = marks[i];
      if (!m) {
        m = document.createElement("i");
        m.style.animationDelay = `${Math.min(i, 8) * 40}ms`;
        layer.appendChild(m);
        marks.push(m);
      }
      const pad = (l.bottom - l.top) * 0.08;
      m.style.left = `${l.left + sx - 2}px`;
      m.style.top = `${l.top + sy - pad}px`;
      m.style.width = `${l.right - l.left + 4}px`;
      m.style.height = `${l.bottom - l.top + pad * 2}px`;
      m.style.backgroundPosition = `${-(l.left + sx - 2)}px 0`;
    });
    while (marks.length > lines.length) marks.pop().remove();
  }

  function queue() {
    if (!queued) {
      queued = true;
      requestAnimationFrame(render);
    }
  }

  document.addEventListener("selectionchange", queue);
  window.addEventListener("resize", queue);
  document.addEventListener(
    "scroll",
    (e) => {
      if (e.target !== document) queue();
    },
    { capture: true, passive: true }
  );
})();
