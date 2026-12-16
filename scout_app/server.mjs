import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';

const publicFile = name => readFile(new URL(`./public/${name}`, import.meta.url));
try {
  await publicFile('reports.json');
} catch {
  console.error('public/reports.json is missing. Build it first from the repository root: python -m scout_app.build');
  process.exit(1);
}

const routes = await Promise.all([
  ['/', 'text/html; charset=utf-8', publicFile('index.html')],
  ['/styles.css', 'text/css; charset=utf-8', publicFile('styles.css')],
  ['/examples.mjs', 'text/javascript; charset=utf-8', publicFile('examples.mjs')],
  ['/scout.mjs', 'text/javascript; charset=utf-8', publicFile('scout.mjs')],
  ['/reports.json', 'application/json; charset=utf-8', publicFile('reports.json')],
  ['/health', 'text/plain; charset=utf-8', Buffer.from('ok\n')],
].map(async ([path, type, content]) => [path, { type, content: await content }]));
const files = new Map(routes);
if (!JSON.parse(files.get('/reports.json').content).teams.length) throw new Error('No scouting reports available');

const port = Number(process.env.PORT ?? 3000);
createServer(async (request, response) => {
  if (request.method !== 'GET' && request.method !== 'HEAD') {
    response.writeHead(405, { Allow: 'GET, HEAD' }).end();
    return;
  }
  const path = request.url?.split('?')[0];
  let file = files.get(path);
  if (/^\/examples\/\d+\.json$/.test(path)) {
    try {
      file = { type: 'application/json; charset=utf-8', content: await publicFile(path.slice(1)) };
    } catch (error) {
      if (error.code !== 'ENOENT') {
        response.writeHead(500).end('Replay unavailable');
        return;
      }
    }
  }
  if (!file) {
    response.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' }).end('Not found');
    return;
  }
  response.writeHead(200, {
    'Content-Type': file.type,
    'Content-Length': file.content.length,
    'Cache-Control': 'no-cache',
    'X-Content-Type-Options': 'nosniff',
  }).end(request.method === 'HEAD' ? undefined : file.content);
}).listen(port, '0.0.0.0', () => console.log(`Opposition Scout listening on port ${port}`));
