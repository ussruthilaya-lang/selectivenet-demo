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
  }
  btns.forEach(b => b.addEventListener("click", () => show(b.dataset.tab, true)));
  window.addEventListener("hashchange", () => show(location.hash.slice(1), false));
  show(location.hash.slice(1), false); window.scrollTo(0, 0);
})();
