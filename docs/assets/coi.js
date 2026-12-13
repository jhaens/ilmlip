// Registers coi-sw.js and reloads once, so the page is cross-origin isolated (threaded engine).
// Without service workers, or where COEP credentialless is unsupported (Safari), the page stays as it is.
(() => {
  if (self.crossOriginIsolated || !('serviceWorker' in navigator) || !self.isSecureContext) return;
  const key = 'coi-reloaded';
  navigator.serviceWorker.register(new URL('../coi-sw.js', document.currentScript.src).href).then((reg) => {
    const reload = () => {
      try { if (sessionStorage.getItem(key)) return; sessionStorage.setItem(key, '1'); } catch (e) { return; }
      location.reload();
    };
    if (reg.active && !navigator.serviceWorker.controller) reload();
    else navigator.serviceWorker.addEventListener('controllerchange', reload);
  }).catch(() => {});
})();
