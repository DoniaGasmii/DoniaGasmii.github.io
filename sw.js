---
layout: null
---
// Service worker: makes the site readable offline.
// Jekyll fills in the page list at build time, and the cache name changes
// on every build, so a new deploy replaces the old cache automatically.

const CACHE = 'site-{{ site.time | date: "%s" }}';
const OFFLINE = '{{ "/offline/" | relative_url }}';

const PRECACHE = [
  '{{ "/" | relative_url }}',
  '{{ "/style.css" | relative_url }}',
  OFFLINE,
{%- for p in site.pages %}{% unless p.url contains 'sw.js' or p.url contains '.pages.yml' %}
  '{{ p.url | relative_url }}',{% endunless %}{% endfor %}
{%- for p in site.posts %}
  '{{ p.url | relative_url }}',{% endfor %}
{%- for p in site.demos %}
  '{{ p.url | relative_url }}',{% endfor %}
{%- for f in site.static_files %}{% if f.path contains '/assets/' %}
  '{{ f.path | relative_url }}',{% endif %}{% endfor %}
  'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css',
  'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js',
  'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js',
];

// Third-party hosts worth caching as they are used (fonts, KaTeX fonts).
const RUNTIME_HOSTS = ['cdn.jsdelivr.net', 'fonts.googleapis.com', 'fonts.gstatic.com'];

self.addEventListener('install', (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    // Cache one by one so a single missing file doesn't break the install.
    await Promise.all([...new Set(PRECACHE)].map((url) =>
      cache.add(url).catch(() => {})));
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)));
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  const sameOrigin = url.origin === self.location.origin;

  // Pages: try the network first so readers get fresh content,
  // fall back to the cached copy, then to the offline page.
  if (req.mode === 'navigate') {
    event.respondWith((async () => {
      const cache = await caches.open(CACHE);
      try {
        const res = await fetch(req);
        if (res.ok) cache.put(req, res.clone());
        return res;
      } catch (e) {
        return (await cache.match(req, { ignoreSearch: true }))
          || (await cache.match(OFFLINE));
      }
    })());
    return;
  }

  // Everything else (css, images, fonts, KaTeX): cache first, then network.
  if (sameOrigin || RUNTIME_HOSTS.includes(url.hostname)) {
    event.respondWith((async () => {
      const cache = await caches.open(CACHE);
      const hit = await cache.match(req);
      if (hit) return hit;
      try {
        const res = await fetch(req);
        if (res.ok || res.type === 'opaque') cache.put(req, res.clone());
        return res;
      } catch (e) {
        return Response.error();
      }
    })());
  }
});
