/* Tabs: one group of sections visible at a time. Hidden sections are moved off-screen (not display:none) so charts keep their width. */
(function () {
  const bar = document.getElementById("tabs"); if (!bar) return;
  const btns = [...bar.querySelectorAll("button")];
  const secs = id => id.split(" ").map(i => document.getElementById(i)).filter(Boolean);
  function show(tab, push) {
    const b = btns.find(x => x.dataset.tab === tab) || btns[0];
    document.body.classList.add("tabbed");
    btns.forEach(x => { x.setAttribute("aria-selected", x === b); x.classList.toggle("on", x === b); });
    btns.forEach(x => secs(x.dataset.sec).forEach(s => s.classList.toggle("off", x !== b)));
    secs(b.dataset.sec).forEach(s => s.classList.add("in"));
    if (push) history.replaceState(null, "", "#" + b.dataset.tab);
    if (push) window.scrollTo({ top: Math.max(0, bar.offsetTop), behavior: "smooth" });
    window.dispatchEvent(new Event("resize"));
    fit(b.dataset.tab);
  }
  // Tabs 1 and 2 are meant to be presented: no scrolling. The header shrinks and the panel is scaled down only if it is taller than the window.
  const FIT = ["idea", "model", "results"]; let cur = "idea", busy = false;
  function fit(tab) {
    if (tab) cur = tab;
    document.body.classList.toggle("fit", FIT.includes(cur));
    const b = btns.find(x => x.dataset.tab === cur) || btns[0];
    secs(b.dataset.sec).forEach(s => {
      busy = true; s.style.zoom = 1;
      if (FIT.includes(cur)) {
        const room = window.innerHeight - s.getBoundingClientRect().top - 14, need = s.getBoundingClientRect().height;
        if (need > room && need > 0) s.style.zoom = Math.max(0.55, room / need).toFixed(3);
      }
      setTimeout(() => { busy = false; }, 0);
    });
  }
  window.addEventListener("resize", () => { if (!busy) fit(); });
  new MutationObserver(() => { if (!busy) fit(); }).observe(document.querySelector("main") || document.body, { childList: true, subtree: true });
  btns.forEach(b => b.addEventListener("click", () => show(b.dataset.tab, true)));
  window.addEventListener("hashchange", () => show(location.hash.slice(1), false));
  show(location.hash.slice(1), false); window.scrollTo(0, 0);
})();
