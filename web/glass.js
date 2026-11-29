/* The one glass effect shared by every page: a soft light that follows the
   pointer across panes (mouse and trackpad only). Pages render fully without it. */
(() => {
  const fine = matchMedia("(hover: hover) and (pointer: fine)").matches;

  if (!fine) return;
  {
    document.addEventListener("pointermove", (e) => {
      const pane = e.target.closest && e.target.closest(".panel, .glass");
      if (!pane) return;
      const r = pane.getBoundingClientRect();
      pane.style.setProperty("--mx", `${e.clientX - r.left}px`);
      pane.style.setProperty("--my", `${e.clientY - r.top}px`);
    }, { passive: true });
  }
})();
