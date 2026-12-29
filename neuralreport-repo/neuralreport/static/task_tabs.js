// Native, manually activated task tabs. Task markup stays in the document so
// Alpine/widget state survives switches; only generated image URLs are lazy.
import { isLocalAssetUrl, onReady, resizeFigures, visible } from "./dom_utils.js";

const initialized = new WeakSet();
const embeddedImage = /^data:image\/(?:png|jpeg|gif|webp|avif|svg\+xml|x-icon|vnd\.microsoft\.icon)[;,]/i;

function hashId() {
  try {
    return decodeURIComponent(location.hash.slice(1));
  } catch (err) {
    return "";
  }
}

export function initTaskTabs(root) {
  if (initialized.has(root)) return;
  const tablist = root.querySelector('[role="tablist"]');
  if (!tablist) return;
  const tabs = Array.from(tablist.querySelectorAll('[role="tab"][data-task]'));
  const panels = new Map();
  root.querySelectorAll("[data-task-panel]").forEach((panel) => {
    panels.set(panel.getAttribute("data-task-panel"), panel);
  });
  const usableTabs = tabs.filter((tab) => panels.has(tab.getAttribute("data-task")));
  if (!usableTabs.length) return;
  initialized.add(root);

  const owner = (id) => {
    const target = id && document.getElementById(id);
    const panel = target && target.closest("[data-task-panel]");
    if (!panel || !root.contains(panel)) return "";
    const key = panel.getAttribute("data-task-panel");
    return usableTabs.some((tab) => tab.getAttribute("data-task") === key) ? key : "";
  };

  const activate = (key, updateHash = false) => {
    const panel = panels.get(key);
    if (!panel || !usableTabs.some((tab) => tab.getAttribute("data-task") === key)) return;
    usableTabs.forEach((tab) => {
      const selected = tab.getAttribute("data-task") === key;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    });
    panels.forEach((item, itemKey) => {
      item.hidden = itemKey !== key;
      item.setAttribute("aria-hidden", String(itemKey !== key));
    });
    document.querySelectorAll("[data-task-toc]").forEach((list) => {
      const listKey = list.getAttribute("data-task-toc");
      if (panels.has(listKey)) list.hidden = listKey !== key;
    });
    // Removing the marker is important: revisiting a task must not overwrite a
    // participant dropdown's newer src with the original default participant.
    panel.querySelectorAll("img[data-task-src]").forEach((el) => {
      const src = el.getAttribute("data-task-src");
      if (isLocalAssetUrl(src) || embeddedImage.test(src)) el.setAttribute("src", src);
      el.removeAttribute("data-task-src");
    });
    if (updateHash && hashId() !== panel.id) {
      history.pushState(null, "", `#${encodeURIComponent(panel.id)}`);
    }
    root.dispatchEvent(new CustomEvent("task-tabs:change", {
      bubbles: true,
      detail: { task: key },
    }));
    // Notify the page's existing responsive figures, then refit visible frames.
    window.dispatchEvent(new Event("resize"));
    requestAnimationFrame(() => resizeFigures(panel));
  };

  usableTabs.forEach((tab, index) => {
    tab.addEventListener("click", () => activate(tab.getAttribute("data-task"), true));
    tab.addEventListener("keydown", (ev) => {
      let next = index;
      if (ev.key === "ArrowRight") next = (index + 1) % usableTabs.length;
      else if (ev.key === "ArrowLeft") next = (index + usableTabs.length - 1) % usableTabs.length;
      else if (ev.key === "Home") next = 0;
      else if (ev.key === "End") next = usableTabs.length - 1;
      else if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        activate(tab.getAttribute("data-task"), true);
        return;
      } else return;
      ev.preventDefault();
      // Manual activation: arrows move focus without fetching another task.
      usableTabs.forEach((item, i) => { item.tabIndex = i === next ? 0 : -1; });
      usableTabs[next].focus();
    });
  });

  const followHash = () => {
    const id = hashId();
    const key = owner(id);
    if (!key) return;
    activate(key);
    requestAnimationFrame(() => {
      const target = document.getElementById(id);
      if (target && visible(target)) target.scrollIntoView({ block: "start" });
    });
  };
  window.addEventListener("hashchange", followHash);
  window.addEventListener("popstate", followHash);
  document.addEventListener("click", (ev) => {
    if (ev.defaultPrevented || ev.button !== 0 || ev.ctrlKey || ev.metaKey || ev.shiftKey || ev.altKey) return;
    const link = ev.target.closest && ev.target.closest('a[href^="#"]');
    if (!link) return;
    let id;
    try { id = decodeURIComponent(link.getAttribute("href").slice(1)); }
    catch (err) { return; }
    const key = owner(id);
    if (key) activate(key); // Reveal before the browser's native anchor scroll.
  });

  root.classList.add("task-tabs-ready");
  const initial = usableTabs.find((tab) => tab.getAttribute("aria-selected") === "true")
    || usableTabs.find((tab) => !panels.get(tab.getAttribute("data-task")).hidden)
    || usableTabs[0];
  // Resolve the initial deep link before assigning any default-task asset URLs.
  activate(owner(hashId()) || initial.getAttribute("data-task"));
  if (owner(hashId())) followHash();
}

onReady(() => {
  document.querySelectorAll("[data-task-tabs]").forEach(initTaskTabs);
});
