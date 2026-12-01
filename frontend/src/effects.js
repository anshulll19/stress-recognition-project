if (window.matchMedia('(hover: hover)').matches) {
  const sel = 'a:has(> svg)';
  document.addEventListener('mousemove', (e) => {
    const el = e.target.closest && e.target.closest(sel);
    if (!el) return;
    const r = el.getBoundingClientRect();
    const dx = (e.clientX - (r.left + r.width / 2)) * 0.25;
    const dy = (e.clientY - (r.top + r.height / 2)) * 0.25;
    el.style.transform = 'translate(' + dx + 'px,' + dy + 'px) scale(1.08)';
  });
  document.addEventListener('mouseout', (e) => {
    const el = e.target.closest && e.target.closest(sel);
    if (el) el.style.transform = '';
  });
}
