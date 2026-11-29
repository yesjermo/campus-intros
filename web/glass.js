/* Glass effects shared by every page: a soft light that follows the pointer
   across panes, and a one-time reveal as sections scroll in. Both are
   decoration only; pages render fully without this file. */
(() => {
  const fine = matchMedia("(hover: hover) and (pointer: fine)").matches;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

  if (fine) {
    document.addEventListener("pointermove", (e) => {
      const pane = e.target.closest && e.target.closest(".panel, .glass");
      if (!pane) return;
      const r = pane.getBoundingClientRect();
      pane.style.setProperty("--mx", `${e.clientX - r.left}px`);
      pane.style.setProperty("--my", `${e.clientY - r.top}px`);
    }, { passive: true });
  }

  const wrap = document.querySelector(".wrap");
  if (still || !wrap || !("IntersectionObserver" in window)) return;
  const items = [...wrap.children].filter((el) => el.matches("section, .grid, .grid2"));
  const io = new IntersectionObserver((entries) => {
    for (const en of entries) {
      if (!en.isIntersecting) continue;
      en.target.classList.add("in");
      io.unobserve(en.target);
    }
  }, { rootMargin: "0px 0px -6% 0px" });
  document.documentElement.classList.add("reveal-on");
  items.forEach((el) => io.observe(el));
  // never leave content hidden: reveal everything for printing or after a while
  addEventListener("beforeprint", () => items.forEach((el) => el.classList.add("in")));
  setTimeout(() => items.forEach((el) => el.classList.add("in")), 6000);
})();
