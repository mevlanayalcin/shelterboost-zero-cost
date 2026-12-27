/**
 * ShelterBoost Zero-Cost — lightweight offline cache service worker.
 *
 * Precaches only the static shell and preview data. ONNX files are stored
 * on first use in Shelter Studio. Versioned script and style URLs prevent
 * older cache-first workers from pairing a new page with obsolete code.
 */

const CACHE_PREFIX = "shelterboost-zero-cost-";
const CACHE_NAME = CACHE_PREFIX + "v3";
const SHELL_ASSETS = [
  "./",
  "./styles.css?v=3",
  "./js/app.js?v=3",
  "./js/shelterboost-core.js?v=3",
  "./js/keepsake-canvas.js?v=3",
  "./data/demo_listings.json",
  "./models/shelterboost_meta.json",
  "./assets/demo/sample_personal_pet.webp",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) =>
        Promise.all(
          SHELL_ASSETS.map((asset) =>
            cache.add(new Request(asset, { cache: "force-cache" })).catch(() => undefined),
          ),
        ),
      )
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((key) => key.startsWith(CACHE_PREFIX) && key !== CACHE_NAME).map((key) => caches.delete(key))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET") {
    return;
  }
  const url = new URL(request.url);
  if (url.origin !== self.location.origin || !url.href.startsWith(self.registration.scope)) {
    return;
  }

  if (request.mode === "navigate") {
    event.respondWith(
      fetch(request)
        .then((response) => {
          const copy = response.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(request, copy)).catch(() => undefined);
          return response;
        })
        .catch(() =>
          caches.match(request).then((cached) => cached || caches.match("./")),
        ),
    );
    return;
  }

  event.respondWith(
    caches.match(request).then((cached) => {
      if (cached) {
        return cached;
      }
      return fetch(request)
        .then((response) => {
          if (response && response.ok) {
            const copy = response.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(request, copy)).catch(() => undefined);
          }
          return response;
        })
        .catch(() => cached || Response.error());
    }),
  );
});
