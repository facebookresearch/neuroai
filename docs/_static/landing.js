(() => {
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (still) document.querySelectorAll("video[autoplay]").forEach((v) => v.pause());
  /* top bar: a section of this page scrolls in place, no reload */
  for (const a of document.querySelectorAll(".landing-topbar nav a")) {
    if (a.hash && document.getElementById(a.hash.slice(1))) a.setAttribute("href", a.hash);
    else if (!a.hash && a.pathname === location.pathname) a.setAttribute("aria-current", "page");
  }
  const poster = (v) => { if (!v.poster) v.poster = v.dataset.poster; };
  const play = (v) => { poster(v); if (!still) v.play().catch(() => {}); };
  /* card previews: poster when near, loop while on screen (the mp4 loads on first play) */
  const cards = document.querySelectorAll('video[data-play="screen"]');
  if ("IntersectionObserver" in window) {
    const near = new IntersectionObserver((entries) => {
      for (const { target, isIntersecting } of entries) if (isIntersecting) { poster(target); near.unobserve(target); }
    }, { rootMargin: "800px 0px" });
    const vo = new IntersectionObserver((entries) => {
      for (const { target, isIntersecting } of entries) isIntersecting ? play(target) : target.pause();
    }, { rootMargin: "200px 0px", threshold: 0.1 });
    cards.forEach((v) => { near.observe(v); vo.observe(v); });
  } else cards.forEach(poster);
  /* blog row: Newer / Older page through the posts, disabled at either end */
  const blog = document.querySelector(".landing-blog");
  if (blog) {
    const nav = document.querySelector(".landing-blog-nav");
    const [newer, older] = nav.querySelectorAll("button");
    const update = () => {
      newer.disabled = blog.scrollLeft <= 4;
      older.disabled = blog.scrollLeft + blog.clientWidth >= blog.scrollWidth - 4;
    };
    const page = (dir) => blog.scrollBy({ left: dir * blog.clientWidth, behavior: still ? "auto" : "smooth" });
    newer.addEventListener("click", () => page(-1));
    older.addEventListener("click", () => page(1));
    blog.addEventListener("scroll", update, { passive: true });
    addEventListener("resize", update);
    nav.hidden = false;
    update();
  }
  /* key-papers strip: Earlier / Later, hover peeks */
  const wrap = document.querySelector(".landing-strip");
  if (!wrap) return;
  const strip = wrap.querySelector("ol");
  const [prev, next] = wrap.querySelectorAll(".landing-strip-nav");
  wrap.classList.add("landing-js");
  const update = () => {
    const back = strip.scrollWidth - strip.clientWidth + strip.scrollLeft; /* row-reverse: scrollLeft <= 0 */
    prev.hidden = back <= 4;
    next.hidden = strip.scrollLeft >= -4;
    wrap.classList.toggle("landing-more-earlier", !prev.hidden);
    wrap.classList.toggle("landing-more-later", !next.hidden);
  };
  const step = (dir) => strip.scrollBy({ left: dir * Math.max(strip.clientWidth * 0.75, 160), behavior: still ? "auto" : "smooth" });
  prev.addEventListener("click", () => step(-1));
  next.addEventListener("click", () => step(1));
  strip.addEventListener("scroll", update, { passive: true });
  addEventListener("resize", update);
  update();
  const close = () => {
    const li = wrap.querySelector(".landing-peeking");
    li?.classList.remove("landing-peeking");
    li?.querySelector("video")?.pause();
  };
  strip.querySelectorAll("li").forEach((li) => {
    const peek = li.querySelector(".landing-peek");
    const show = () => {
      close();
      const r = li.getBoundingClientRect(), b = wrap.getBoundingClientRect();
      peek.style.top = `${r.bottom + 10}px`;
      peek.style.left = `${Math.max(Math.min(r.left - 10, b.right - peek.offsetWidth), b.left)}px`;
      li.classList.add("landing-peeking");
      const v = peek.querySelector("video");
      if (v) play(v);
    };
    li.addEventListener("mouseenter", show);
    li.addEventListener("focusin", show);
    li.addEventListener("mouseleave", close);
    li.addEventListener("focusout", close);
  });
  addEventListener("scroll", close, { passive: true });
  strip.addEventListener("scroll", close, { passive: true });
  /* the strip follows the list: the paper at the reading line is current, slid into view */
  const pubs = [...document.querySelectorAll(".landing-years .landing-pub")];
  const stops = new Map(pubs.map((p) => [p, strip.querySelector(`a[href="#${p.id}"]`).parentElement]));
  let current, ticking = false;
  const follow = () => {
    ticking = false;
    const line = wrap.getBoundingClientRect().bottom + 24;
    const li = stops.get(pubs.findLast((p) => p.getBoundingClientRect().top <= line) ?? pubs[0]);
    if (li === current) return;
    current?.classList.remove("landing-strip-current");
    li.classList.add("landing-strip-current");
    current = li;
    const r = li.getBoundingClientRect(), s = strip.getBoundingClientRect();
    strip.scrollBy({ left: r.left + r.width / 2 - s.left - s.width / 2, behavior: still ? "auto" : "smooth" });
  };
  addEventListener("scroll", () => { if (!ticking) { ticking = true; requestAnimationFrame(follow); } }, { passive: true });
  follow();
})();
