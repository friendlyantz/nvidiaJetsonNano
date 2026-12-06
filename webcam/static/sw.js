// OnlyCams as an app (Add to Home Screen). The service worker steps in only
// when the page itself can't be loaded: no signal, or the camera's server is
// down and Cloudflare answers with an error. Then it shows a short page that
// keeps trying, instead of the browser's own error page. Pictures, clips and
// everything else go to the network untouched, so they're cached by
// Cloudflare exactly as before.

const OFFLINE_PAGE = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#17141F">
<title>OnlyCams</title>
<style>
  body { margin: 0; min-height: 100vh; box-sizing: border-box; padding: 0 16px;
         display: flex; flex-direction: column; align-items: center; justify-content: center;
         background: #111; color: #aaa; font-family: system-ui, sans-serif; text-align: center; }
  h1 { margin: 0; font-size: 1.1em; font-weight: 600; color: #ddd; }
  p { margin: 8px 0 20px; font-size: 0.9em; }
  button { padding: 0.7em 1.4em; border: 0; border-radius: 8px; background: #ff5e5b; color: #fff;
           font: 600 1.1em system-ui, sans-serif; cursor: pointer; }
  button:hover, button:focus-visible { background: #e64a47; }
</style>
</head>
<body>
<h1>The camera can't be reached</h1>
<p>You're offline, or the camera is. Trying again every 30 seconds.</p>
<button onclick="location.reload()">Try again</button>
<script>
  addEventListener('online', function () { location.reload(); });
  document.addEventListener('visibilitychange', function () { if (!document.hidden) location.reload(); });
  setInterval(function () { if (!document.hidden) location.reload(); }, 30000);
</script>
</body>
</html>`;

self.addEventListener('install', () => self.skipWaiting());

self.addEventListener('activate', (event) => {
  event.waitUntil(Promise.all([
    // Fetch the page while the service worker starts, not after.
    self.registration.navigationPreload && self.registration.navigationPreload.enable(),
    self.clients.claim(),
  ]));
});

self.addEventListener('fetch', (event) => {
  if (event.request.mode !== 'navigate') return;
  event.respondWith((async () => {
    try {
      const response = (await event.preloadResponse) || (await fetch(event.request));
      if (response.status < 500) return response;
    } catch (e) {
      // No connection: fall through to the offline page.
    }
    return new Response(OFFLINE_PAGE, { headers: { 'Content-Type': 'text/html; charset=utf-8' } });
  })());
});
