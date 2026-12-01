// Service Worker for FloraScan PWA - On-Device Plant & Crop Disease Diagnostics
// Version: 2.2.0
const CACHE_NAME = 'florascan-cache-v2.2.0';

// Core assets to pre-cache on install
const PRECACHE_ASSETS = [
  './',
  './index.html',
  './styles.css',
  './app.js',
  './manifest.json',
  './models/pwa_plant_metadata.json',
  './models/model_comparison_report.csv',
  './models/comparison_chart.png',
  './test_images/sample_tomato_healthy.jpg',
  './test_images/sample_corn_common_rust.jpg',
  './test_images/sample_potato_early_blight.jpg',
  './flora_test_images/01_Apple___Black_rot_1.png',
  './flora_test_images/08_Corn___Common_rust_1.png',
  './flora_test_images/09_Corn___healthy_1.png',
  './flora_test_images/15_Orange___Haunglongbing_(Citrus_greening)_1.png',
  './flora_test_images/15_Orange___Haunglongbing_(Citrus_greening)_2.png',
  './flora_test_images/16_Peach___Bacterial_spot_1.png',
  './flora_test_images/16_Peach___Bacterial_spot_2.png',
  './flora_test_images/19_Pepper,_bell___healthy_1.png',
  './flora_test_images/20_Potato___Early_blight_1.png',
  './flora_test_images/22_Potato___Late_blight_1.png',
  './flora_test_images/25_Squash___Powdery_mildew_1.png',
  './flora_test_images/28_Tomato___Bacterial_spot_1.png',
  './flora_test_images/29_Tomato___Early_blight_1.png',
  './flora_test_images/29_Tomato___Early_blight_2.png',
  './flora_test_images/30_Tomato___healthy_1.png',
  './flora_test_images/33_Tomato___Septoria_leaf_spot_1.png',
  './flora_test_images/34_Tomato___Spider_mites Two-spotted_spider_mite_1.png',
  './flora_test_images/35_Tomato___Target_Spot_1.png',
  './flora_test_images/36_Tomato___Tomato_mosaic_virus_1.png',
  './flora_test_images/37_Tomato___Tomato_Yellow_Leaf_Curl_Virus_1.png',
  './flora_test_images_set2/set2_00_Apple___Apple_scab.png',
  './flora_test_images_set2/set2_02_Apple___Cedar_apple_rust.png',
  './flora_test_images_set2/set2_03_Apple___healthy.png',
  './flora_test_images_set2/set2_04_Blueberry___healthy.png',
  './flora_test_images_set2/set2_05_Cherry___healthy.png',
  './flora_test_images_set2/set2_06_Cherry___Powdery_mildew.png',
  './flora_test_images_set2/set2_07_Corn___Cercospora_leaf_spot_Gray_leaf_spot.png',
  './flora_test_images_set2/set2_08_Corn___Common_rust.png',
  './flora_test_images_set2/set2_09_Corn___healthy.png',
  './flora_test_images_set2/set2_10_Corn___Northern_Leaf_Blight.png',
  './flora_test_images_set2/set2_11_Grape___Black_rot.png',
  './flora_test_images_set2/set2_12_Grape___Esca_(Black_Measles).png',
  './flora_test_images_set2/set2_13_Grape___healthy.png',
  './flora_test_images_set2/set2_14_Grape___Leaf_blight_(Isariopsis_Leaf_Spot).png',
  './flora_test_images_set2/set2_17_Peach___healthy.png',
  './flora_test_images_set2/set2_18_Pepper_bell___Bacterial_spot.png',
  './flora_test_images_set2/set2_21_Potato___healthy.png',
  './flora_test_images_set2/set2_23_Raspberry___healthy.png',
  './flora_test_images_set2/set2_24_Soybean___healthy.png',
  './flora_test_images_set2/set2_26_Strawberry___healthy.png',
  './flora_test_images_set2/set2_27_Strawberry___Leaf_scorch.png',
  './flora_test_images_set2/set2_31_Tomato___Late_blight.png',
  './flora_test_images_set2/set2_32_Tomato___Leaf_Mold.png',
  './plantdoc_test_images/plantdoc_Apple_leaf_1.png',
  './plantdoc_test_images/plantdoc_Apple_leaf_2.png',
  './plantdoc_test_images/plantdoc_Apple_rust_leaf_1.png',
  './plantdoc_test_images/plantdoc_Apple_rust_leaf_2.png',
  './plantdoc_test_images/plantdoc_Apple_Scab_Leaf_1.png',
  './plantdoc_test_images/plantdoc_Apple_Scab_Leaf_2.png',
  './plantdoc_test_images/plantdoc_Bell_pepper_leaf_1.png',
  './plantdoc_test_images/plantdoc_Bell_pepper_leaf_2.png',
  './plantdoc_test_images/plantdoc_Bell_pepper_leaf_spot_1.png',
  './plantdoc_test_images/plantdoc_Bell_pepper_leaf_spot_2.png',
  './plantdoc_test_images/plantdoc_Blueberry_leaf_1.png',
  './plantdoc_test_images/plantdoc_Blueberry_leaf_2.png',
  './plantdoc_test_images/plantdoc_Cherry_leaf_1.png',
  './plantdoc_test_images/plantdoc_Cherry_leaf_2.png',
  './plantdoc_test_images/plantdoc_Corn_Gray_leaf_spot_1.png',
  './plantdoc_test_images/plantdoc_Corn_Gray_leaf_spot_2.png',
  './plantdoc_test_images/plantdoc_Corn_leaf_blight_1.png',
  './plantdoc_test_images/plantdoc_Corn_leaf_blight_2.png',
  './plantdoc_test_images/plantdoc_Corn_rust_leaf_1.png',
  './plantdoc_test_images/plantdoc_Corn_rust_leaf_2.png',
  './plantdoc_test_images/plantdoc_Peach_leaf_1.png',
  './plantdoc_test_images/plantdoc_Peach_leaf_2.png',
  './plantdoc_test_images/plantdoc_Potato_leaf_early_blight_1.png',
  './plantdoc_test_images/plantdoc_Potato_leaf_early_blight_2.png',
  './plantdoc_test_images/plantdoc_Potato_leaf_late_blight_1.png',
  './plantdoc_test_images/plantdoc_Potato_leaf_late_blight_2.png',
  './plantdoc_test_images/plantdoc_Raspberry_leaf_1.png',
  './plantdoc_test_images/plantdoc_Raspberry_leaf_2.png',
  './plantdoc_test_images/plantdoc_Soyabean_leaf_1.png',
  './plantdoc_test_images/plantdoc_Soyabean_leaf_2.png',
  './icons/icon-192x192.png',
  './icons/icon-512x512.png',
  './icons/apple-touch-icon.png',
  './icons/favicon-64x64.png',
  './icons/icon.svg'
];

// External library CDNs to cache on demand (TFLite WASM, TFJS, jsPDF)
const RUNTIME_CACHE_URLS = [
  'cdn.jsdelivr.net',
  'cdnjs.cloudflare.com',
  'unpkg.com'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => {
      console.log('[ServiceWorker] Pre-caching offline shell, metadata, and flora test specimens...');
      return cache.addAll(PRECACHE_ASSETS).catch((err) => {
        console.warn('[ServiceWorker] Some pre-cache assets failed to cache:', err);
      });
    }).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((cacheNames) => {
      return Promise.all(
        cacheNames.map((cache) => {
          if (cache !== CACHE_NAME) {
            console.log('[ServiceWorker] Purging stale cache:', cache);
            return caches.delete(cache);
          }
        })
      );
    }).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;

  const url = new URL(event.request.url);

  // Strategy 1: Cache-First for binary files (.tflite, .png, .jpg)
  if (url.pathname.endsWith('.tflite') || url.pathname.endsWith('.png') || url.pathname.endsWith('.jpg')) {
    event.respondWith(
      caches.open(CACHE_NAME).then(async (cache) => {
        const cachedResponse = await cache.match(event.request);
        if (cachedResponse) {
          return cachedResponse;
        }
        try {
          const networkResponse = await fetch(event.request);
          if (networkResponse && networkResponse.status === 200) {
            cache.put(event.request, networkResponse.clone());
          }
          return networkResponse;
        } catch (err) {
          console.warn('[ServiceWorker] Offline binary asset fetch failed:', event.request.url);
          throw err;
        }
      })
    );
    return;
  }

  // Strategy 2: Stale-While-Revalidate for app code (HTML, CSS, JS, JSON)
  if (url.origin === self.location.origin) {
    event.respondWith(
      caches.open(CACHE_NAME).then(async (cache) => {
        const cachedResponse = await cache.match(event.request);
        const fetchPromise = fetch(event.request).then((networkResponse) => {
          if (networkResponse && networkResponse.status === 200) {
            cache.put(event.request, networkResponse.clone());
          }
          return networkResponse;
        }).catch(() => cachedResponse);

        return cachedResponse || fetchPromise;
      })
    );
    return;
  }

  // Strategy 3: Cache-First for CDN libraries & WASM binaries (TFLite, TFJS, jsPDF)
  const isCdnResource = RUNTIME_CACHE_URLS.some((domain) => url.hostname.includes(domain));
  if (isCdnResource) {
    event.respondWith(
      caches.open(CACHE_NAME).then(async (cache) => {
        const cachedResponse = await cache.match(event.request);
        if (cachedResponse) {
          return cachedResponse;
        }

        try {
          const networkResponse = await fetch(event.request);
          if (networkResponse && (networkResponse.status === 200 || networkResponse.type === 'opaque')) {
            cache.put(event.request, networkResponse.clone());
          }
          return networkResponse;
        } catch (fetchErr) {
          console.warn('[ServiceWorker] Offline CDN fetch failed:', event.request.url);
          throw fetchErr;
        }
      })
    );
    return;
  }

  // Strategy 4: Standard network with cache fallback
  event.respondWith(
    caches.match(event.request).then((cachedResponse) => {
      return cachedResponse || fetch(event.request);
    })
  );
});
