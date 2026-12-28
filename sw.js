const C='flra-my-v5.00',O='flra-ocr-1';   /* O = the dispatch sheet reader (45 MB), kept across app updates. Change its name only when a file in ocr/ other than scan.js changes */
const FILES=['./','./index.html','./manifest.webmanifest','./icon-180.png','./icon-192.png','./icon-512.png','./map-synbp.jpg','./ocr/scan.js','./page.js','./fonts/barlow-400.woff2','./fonts/barlow-500.woff2','./fonts/barlow-600.woff2','./fonts/barlow-condensed-600.woff2'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(C).then(c=>c.addAll(FILES.map(f=>new Request(f,{cache:'reload'})))).then(()=>self.skipWaiting()))});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x!==C&&x!==O).map(x=>caches.delete(x)))).then(()=>self.clients.claim()))});
self.addEventListener('fetch',e=>{if(e.request.method!=='GET'||/[?&]u=\d/.test(e.request.url))return;
  const same=new URL(e.request.url).origin===self.location.origin;if(!same)return;
  if(/\/ocr\/(?!scan\.js)/.test(e.request.url)){e.respondWith(caches.open(O).then(c=>c.match(e.request.url).then(h=>h||fetch(e.request.url).then(r=>{if(r.ok){const cp=r.clone();e.waitUntil(c.put(e.request.url,cp).catch(()=>{}))}return r}))));return}
  e.respondWith(fetch(same?new Request(e.request.url,{cache:'no-cache',credentials:'same-origin'}):e.request).then(r=>{const cp=r.clone();caches.open(C).then(c=>c.put(e.request,cp));return r}).catch(()=>caches.match(e.request,{ignoreSearch:true}).then(r=>r||caches.match('./index.html'))))});
