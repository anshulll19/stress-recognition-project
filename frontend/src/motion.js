const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const counted = new WeakSet();
function countUp(el) {
  if (reduce || counted.has(el) || !el.firstChild) return;
  const node = el.firstChild;
  if (node.nodeType !== 3) return;
  const m = /^([^0-9-]*)(-?[0-9]+(?:\.[0-9]+)?)(.*)$/.exec(node.nodeValue.trim());
  if (!m) return;
  counted.add(el);
  const end = parseFloat(m[2]);
  const dec = (m[2].split('.')[1] || '').length;
  const final = node.nodeValue;
  const t0 = performance.now();
  const step = (t) => {
    const k = Math.min((t - t0) / 1100, 1);
    const v = end * (1 - Math.pow(1 - k, 3));
    node.nodeValue = m[1] + v.toFixed(dec) + m[3];
    if (k < 1) requestAnimationFrame(step);
    else node.nodeValue = final;
  };
  requestAnimationFrame(step);
}
function scan(root) {
  root.querySelectorAll('[class*="_statValue_"]').forEach(countUp);
  if (root.matches('[class*="_statValue_"]')) countUp(root);
}
new MutationObserver((list) => {
  list.forEach((m) => m.addedNodes.forEach((n) => { if (n.nodeType === 1) scan(n); }));
}).observe(document.body, { childList: true, subtree: true });
scan(document.body);
