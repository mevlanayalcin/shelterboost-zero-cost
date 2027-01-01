/**
 * ShelterBoost Zero-Cost — lightweight offline cache service worker.
 *
 * Precaches the static shell, preview data, demo portraits, reference QR codes
 * and the 16.8 KB tabular ONNX. Only the 9.3 MB vision ONNX and pinned ONNX
 * Runtime files are stored on first use. Versioned script and style URLs
 * prevent older cache-first workers from pairing a new page with obsolete code.
 */

const CACHE_PREFIX = "shelterboost-zero-cost-";
const CACHE_NAME = CACHE_PREFIX + "v6";
const ORT_CDN_PREFIX = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const SHELL_ASSETS = [
  "./",
  "./styles.css?v=6",
  "./js/app.js?v=6",
  "./js/shelterboost-core.js?v=6",
  "./js/keepsake-canvas.js?v=6",
  "./data/demo_listings.json?v=6",
  "./models/shelterboost_meta.json?v=6",
  "./models/shelterboost_adoption_int8.onnx?v=6",
  "./assets/og-cover.svg",
  "./assets/ATTRIBUTION.md",
  "./assets/demo/SB-0001.webp",
  "./assets/demo/SB-0002.webp",
  "./assets/demo/SB-0003.webp",
  "./assets/demo/SB-0004.webp",
  "./assets/demo/SB-0005.webp",
  "./assets/demo/SB-0006.webp",
  "./assets/demo/SB-0007.webp",
  "./assets/demo/SB-0008.webp",
  "./assets/demo/SB-0009.webp",
  "./assets/demo/SB-0010.webp",
  "./assets/demo/SB-0011.webp",
  "./assets/demo/SB-0012.webp",
  "./assets/references/SB-0001.svg",
  "./assets/references/SB-0002.svg",
  "./assets/references/SB-0003.svg",
  "./assets/references/SB-0004.svg",
  "./assets/references/SB-0005.svg",
  "./assets/references/SB-0006.svg",
  "./assets/references/SB-0007.svg",
  "./assets/references/SB-0008.svg",
  "./assets/references/SB-0009.svg",
  "./assets/references/SB-0010.svg",
  "./assets/references/SB-0011.svg",
  "./assets/references/SB-0012.svg",
];

function cacheResponse(request, response) {
  if (!response || !response.ok) {
    return Promise.resolve();
  }
  const copy = response.clone();
  return caches.open(CACHE_NAME)
    .then((cache) => cache.put(request, copy))
    .catch(() => undefined);
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) =>
        cache.addAll(SHELL_ASSETS.map((asset) => new Request(asset, { cache: "no-cache" }))),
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
  const sameOriginInScope = url.origin === self.location.origin && url.href.startsWith(self.registration.scope);
  const onnxRuntimeCdn = url.href.startsWith(ORT_CDN_PREFIX);
  if (!sameOriginInScope && !onnxRuntimeCdn) {
    return;
  }

  if (request.mode === "navigate") {
    let cacheWrite = Promise.resolve();
    const network = fetch(request).then((response) => {
      cacheWrite = cacheResponse(request, response);
      return response;
    });
    event.waitUntil(network.then(() => cacheWrite).catch(() => undefined));
    event.respondWith(
      network.catch(() =>
        caches.match(request).then((cached) => cached || caches.match("./")),
      ),
    );
    return;
  }

  let cacheWrite = Promise.resolve();
  const responsePromise = caches.match(request).then((cached) => {
    if (cached) {
      return cached;
    }
    return fetch(request).then((response) => {
      cacheWrite = cacheResponse(request, response);
      return response;
    });
  });
  event.waitUntil(responsePromise.then(() => cacheWrite).catch(() => undefined));
  event.respondWith(responsePromise.catch(() => Response.error()));
});
