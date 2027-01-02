// Cross-origin isolation for static hosting: pages get COOP/COEP headers from this service worker,
// which SharedArrayBuffer (the threaded engine) needs.
'use strict';
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', (e) => {
  const r = e.request;
  if (r.cache === 'only-if-cached' && r.mode !== 'same-origin') return;
  // ask the server again for our own files (a 304 if unchanged): http.server sends no lifetime, so browsers guess one
  const own = new URL(r.url).origin === self.location.origin;
  e.respondWith(fetch(r, own ? {cache: 'no-cache'} : undefined).then((res) => {
    if (res.status === 0) return res;
    const h = new Headers(res.headers);
    h.set('Cross-Origin-Opener-Policy', 'same-origin');
    h.set('Cross-Origin-Embedder-Policy', 'credentialless');
    h.set('Cross-Origin-Resource-Policy', 'cross-origin');
    return new Response(res.body, {status: res.status, statusText: res.statusText, headers: h});
  }).catch(() => Response.error()));
});
