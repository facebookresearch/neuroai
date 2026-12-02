// Shared page chrome for the report and index shells: theme toggle, TOC
// scrollspy, code copy-buttons, and the figure toolbar download/copy-image
// handlers. Imported for its side effect by both entry modules; all setup is
// gated on `onReady` so it runs after the body is parsed (the entry modules load
// in <head>, ahead of the deferred Alpine bundle).

import { onReady } from "./dom_utils.js";

onReady(() => {
  const KEY = "validation-report-theme";
  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");

  const systemTheme = window.matchMedia?.("(prefers-color-scheme: dark)");

  const effectiveTheme = () => {
    const t = root.getAttribute("data-theme");
    if (t === "dark" || t === "light") return t;
    return systemTheme?.matches ? "dark" : "light";
  };

  const updateIcon = () => {
    if (!themeBtn) return;
    const dark = effectiveTheme() === "dark";
    themeBtn.textContent = dark ? "\u2600\ufe0f" : "\u{1F319}";
    themeBtn.setAttribute(
      "aria-label",
      dark ? "Switch to light theme" : "Switch to dark theme"
    );
  };

  try {
    const saved = localStorage.getItem(KEY);
    if (saved === "dark" || saved === "light") root.setAttribute("data-theme", saved);
  } catch (e) {
    /* localStorage unavailable (private mode / disabled cookies) */
  }
  updateIcon();
  if (themeBtn) {
    systemTheme?.addEventListener("change", () => {
      if (!root.hasAttribute("data-theme")) updateIcon();
    });
    themeBtn.addEventListener("click", () => {
      const next = effectiveTheme() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try {
        localStorage.setItem(KEY, next);
      } catch (e) {
        /* ignore persistence failure */
      }
      updateIcon();
    });
  }

  document.querySelectorAll(".content table").forEach((table) => {
    if (table.closest(".table-scroll, .events-browser")) return;
    const scroller = document.createElement("div");
    scroller.className = "table-scroll";
    scroller.tabIndex = 0;
    scroller.setAttribute("role", "region");
    const title = table.caption?.textContent?.trim()
      || table.closest("section")?.querySelector("h2, h3")?.firstChild?.textContent?.trim()
      || "Report";
    scroller.setAttribute("aria-label", `${title} table`);
    table.before(scroller);
    scroller.append(table);
  });

  const contents = document.querySelector(".toc-details");
  if (contents) {
    const narrow = window.matchMedia("(max-width: 56rem)");
    const updateContents = () => { contents.open = !narrow.matches; };
    updateContents();
    narrow.addEventListener("change", updateContents);
    contents.addEventListener("click", (event) => {
      if (narrow.matches && event.target.closest("a[data-target]")) contents.open = false;
    });
  }

  // Scrollspy: highlight the TOC entry for the section currently in view.
  const links = {};
  document.querySelectorAll(".toc a[data-target]").forEach((a) => {
    links[a.getAttribute("data-target")] = a;
  });
  const sections = document.querySelectorAll("section.report-section");
  if ("IntersectionObserver" in window && sections.length) {
    const visible = {};
    const sectionById = new Map(Array.from(sections, (s) => [s.id, s]));
    const highlight = () => {
      let bestId = null;
      let best = 0;
      Object.keys(visible).forEach((id) => {
        const section = sectionById.get(id);
        // A tab switch can precede the observer's next callback. Never let a
        // stale intersection ratio highlight a section in an inactive task.
        if (!section || section.closest('[hidden], [aria-hidden="true"]')) return;
        if (visible[id] > best) {
          best = visible[id];
          bestId = id;
        }
      });
      Object.keys(links).forEach((id) => {
        links[id].classList.toggle("active", id === bestId && !links[id].closest("[hidden]"));
      });
    };
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          visible[entry.target.id] = entry.isIntersecting ? entry.intersectionRatio : 0;
        });
        highlight();
      },
      { rootMargin: "-20% 0px -70% 0px", threshold: [0, 0.25, 0.5, 1] }
    );
    sections.forEach((s) => observer.observe(s));
    document.addEventListener("task-tabs:change", highlight);
  }

  // Copy-to-clipboard buttons for code blocks.
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.getAttribute("data-copy-target");
      const el = id && document.getElementById(id);
      if (!el) return;
      const text = el.textContent;
      const flash = () => {
        const prev = btn.textContent;
        btn.textContent = "Copied!";
        btn.classList.add("copied");
        setTimeout(() => {
          btn.textContent = prev;
          btn.classList.remove("copied");
        }, 1500);
      };
      // No async Clipboard API (e.g. an insecure context): select the code so
      // the user can copy it with the keyboard, rather than relying on the
      // long-deprecated synchronous copy command.
      const selectFallback = () => {
        const selection = window.getSelection && window.getSelection();
        if (!selection) return;
        const range = document.createRange();
        range.selectNodeContents(el);
        selection.removeAllRanges();
        selection.addRange(range);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(flash, selectFallback);
      } else {
        selectFallback();
      }
    });
  });

  // Download / copy-image buttons on figure toolbars. Delegated so the
  // participant dropdowns can rewrite a button's data-src without re-binding.
  const triggerDownload = (src, filename) => {
    const a = document.createElement("a");
    a.href = src;
    a.download = filename || "figure";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  document.addEventListener("click", (ev) => {
    const dl = ev.target.closest && ev.target.closest(".download-img-btn");
    if (dl) {
      triggerDownload(dl.getAttribute("data-src"), dl.getAttribute("data-filename"));
      return;
    }
    const copy = ev.target.closest && ev.target.closest(".copy-img-btn");
    if (!copy) return;
    const src = copy.getAttribute("data-src");
    if (!src) return;
    const flash = () => {
      const prev = copy.textContent;
      copy.textContent = "Copied!";
      copy.classList.add("copied");
      setTimeout(() => {
        copy.textContent = prev;
        copy.classList.remove("copied");
      }, 1500);
    };
    const fallback = () => {
      triggerDownload(src, copy.getAttribute("data-filename"));
    };
    const canCopyImage =
      navigator.clipboard && window.ClipboardItem && navigator.clipboard.write;
    if (!canCopyImage) {
      fallback();
      return;
    }
    // Rasterize the (static) SVG to a PNG and write it to the clipboard as an
    // image. SVGs can't be placed on the clipboard as a raster directly, so we
    // draw them onto a canvas first.
    fetch(src)
      .then((r) => r.text())
      .then(
        (svgText) =>
          new Promise((resolve, reject) => {
            const svgBlob = new Blob([svgText], {
              type: "image/svg+xml;charset=utf-8",
            });
            const url = URL.createObjectURL(svgBlob);
            const img = new Image();
            img.onload = () => {
              const scale = 2; // upscale for a crisper raster
              const w = img.naturalWidth || img.width || 800;
              const h = img.naturalHeight || img.height || 600;
              const canvas = document.createElement("canvas");
              canvas.width = w * scale;
              canvas.height = h * scale;
              const ctx = canvas.getContext("2d");
              ctx.fillStyle = "#ffffff";
              ctx.fillRect(0, 0, canvas.width, canvas.height);
              ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
              URL.revokeObjectURL(url);
              canvas.toBlob((blob) => {
                if (blob) resolve(blob);
                else reject(new Error("toBlob failed"));
              }, "image/png");
            };
            img.onerror = () => {
              URL.revokeObjectURL(url);
              reject(new Error("SVG image load failed"));
            };
            img.src = url;
          })
      )
      .then((pngBlob) =>
        navigator.clipboard.write([new ClipboardItem({ "image/png": pngBlob })])
      )
      .then(flash, fallback);
  });
});
