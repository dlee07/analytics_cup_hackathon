const SHAPES = {
  high_block: '#e8b16e', medium_block: '#8bbde8', low_block: '#b8a2e0',
  chaotic: '#e8956e', defending_direct: '#92cfbe', defending_set_play: '#d9a7c6',
  defending_transition: '#ead38b', defending_quick_break: '#a6ce7c',
};
const FALLBACK = ['#92cfbe', '#e8ba91', '#adb9e1', '#d5b2dc'];
const nameOf = shape => shape ? shape.replaceAll('_', ' ') : 'Mixed';
function colorOf(shape) {
  if (!shape) return '#697876';
  const index = [...shape].reduce((sum, letter) => sum + letter.charCodeAt(0), 0);
  return SHAPES[shape] ?? FALLBACK[index % FALLBACK.length];
}

function replayFrame(samples, time) {
  const index = Math.max(0, samples.findLastIndex(sample => sample.t <= time));
  const frame = samples[index];
  const next = samples[index + 1];
  if (!next || time === frame.t || frame.players.some(player => player.length < 4)) return frame;
  const byId = new Map(next.players.map(player => [player[3], player]));
  const duration = next.t - frame.t;
  const fraction = (time - frame.t) / duration;
  return { ...frame, players: frame.players.flatMap(([x, y, attacking, id]) => {
    const destination = byId.get(id);
    if (!destination) return [[x, y, attacking]];
    const dx = destination[0] - x;
    const dy = destination[1] - y;
    return Math.hypot(dx, dy) <= 12 * duration + 0.02
      ? [[x + dx * fraction, y + dy * fraction, attacking]] : [];
  }) };
}

function drawPitch(canvas, frame, pitch) {
  const ctx = canvas.getContext('2d');
  const halfLength = pitch.length / 2;
  const halfWidth = pitch.width / 2;
  const scale = Math.min(canvas.width / (pitch.length + 22), canvas.height / (pitch.width + 14));
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#0f211d';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.setTransform(scale, 0, 0, scale, canvas.width / 2, canvas.height / 2);
  ctx.fillStyle = '#142b27';
  ctx.fillRect(-halfLength, -halfWidth, pitch.length, pitch.width);
  ctx.strokeStyle = '#61857a';
  ctx.lineWidth = 0.23;
  ctx.strokeRect(-halfLength, -halfWidth, pitch.length, pitch.width);
  ctx.strokeRect(-halfLength, -20.16, 16.5, 40.32);
  ctx.strokeRect(halfLength - 16.5, -20.16, 16.5, 40.32);
  ctx.strokeRect(-halfLength - 2, -3.66, 2, 7.32);
  ctx.strokeRect(halfLength, -3.66, 2, 7.32);
  ctx.beginPath();
  ctx.moveTo(0, -halfWidth);
  ctx.lineTo(0, halfWidth);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(0, 0, 9.15, 0, Math.PI * 2);
  ctx.stroke();
  for (const [x, y, attacking] of frame.players) {
    ctx.fillStyle = attacking ? '#f1bc85' : '#9ae1cd';
    ctx.beginPath();
    ctx.arc(x, -y, 0.95, 0, Math.PI * 2);
    ctx.fill();
  }
  if (!frame.ball) return 'Ball location unavailable';
  const [x, y] = frame.ball;
  const outside = Math.abs(x) > halfLength || Math.abs(y) > halfWidth;
  if (outside && frame.ballDetected !== true) return 'Ball not detected beyond the pitch';
  ctx.beginPath();
  ctx.arc(x, -y, 0.65, 0, Math.PI * 2);
  ctx.lineWidth = 0.25;
  if (frame.ballDetected === true) {
    ctx.fillStyle = '#fff';
    ctx.fill();
  } else {
    ctx.strokeStyle = '#e2e8df';
    ctx.stroke();
  }
  return outside ? 'Ball beyond the pitch' : '';
}

function drawChart(canvas, clip, frame, metric, color) {
  const ctx = canvas.getContext('2d');
  const { width, height } = canvas;
  const samples = clip.frames;
  const duration = samples.at(-1).t || 1;
  const values = samples.flatMap(sample => sample.scores ? [sample.scores[metric]] : []);
  const low = Math.min(...values);
  const high = Math.max(...values);
  ctx.clearRect(0, 0, width, height);
  const x = t => 12 + (width - 24) * t / duration;
  const y = v => height - 12 - (height - 24) * (high > low ? (v - low) / (high - low) : 0.5);
  if (clip.exactWindow) {
    ctx.fillStyle = '#7fb8a228';
    ctx.fillRect(x(clip.start), 0, x(clip.end) - x(clip.start), height);
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  let connected = false;
  for (const sample of samples) {
    if (!('scores' in sample)) continue;
    if (!sample.scores) { connected = false; continue; }
    if (connected) ctx.lineTo(x(sample.t), y(sample.scores[metric]));
    else ctx.moveTo(x(sample.t), y(sample.scores[metric]));
    connected = true;
  }
  ctx.stroke();
  ctx.strokeStyle = '#81938d';
  ctx.beginPath();
  ctx.moveTo(x(frame.t), 0);
  ctx.lineTo(x(frame.t), height);
  ctx.stroke();
}

export function showExamples(pattern, trigger) {
  const dialog = document.createElement('dialog');
  dialog.className = 'examples-dialog';
  dialog.innerHTML = `
    <header><div><p class="eyebrow">Tracking replay</p><h2 id="replay-title"></h2></div>
      <div class="replay-nav">
        <button class="replay-icon" data-prev aria-label="Previous clip"><svg aria-hidden="true" width="20" height="20" viewBox="0 0 20 20"><path d="M16 10H4m5-5-5 5 5 5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg></button>
        <span data-counter></span>
        <button class="replay-icon" data-next aria-label="Next clip"><svg aria-hidden="true" width="20" height="20" viewBox="0 0 20 20"><path d="M4 10h12m-5-5 5 5-5 5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg></button>
      </div>
      <button class="jump" data-close aria-label="Close examples">Close</button></header>
    <p data-status role="status"></p>
    <div data-view hidden>
      <div class="replay-media">
        <div class="replay-pitch">
          <span class="replay-team left-team" data-left-team><span></span></span>
          <canvas width="840" height="570" data-pitch aria-label="Player and ball positions"></canvas>
          <span class="replay-team right-team" data-right-team><span></span></span>
        </div>
        <p class="replay-tracking-status" data-ball-status></p>
        <div class="replay-controls">
          <button class="replay-icon" data-play aria-label="Play"><span aria-hidden="true">▶</span></button>
          <div class="replay-progress">
            <p data-shape></p>
            <div class="replay-scrubber">
              <div data-shapes class="shape-timeline" aria-hidden="true"></div>
              <input data-seek type="range" min="0" value="0" step="0.05" aria-label="Replay progress">
            </div>
          </div>
        </div>
      </div>
      <div class="replay-charts">
        <figure><figcaption data-danger>Danger</figcaption><canvas width="420" height="100" data-d-chart aria-label="Danger across the replay"></canvas></figure>
        <figure><figcaption data-integrity>Integrity</figcaption><canvas width="420" height="100" data-i-chart aria-label="Integrity across the replay"></canvas></figure>
      </div>
    </div>`;
  const el = selector => dialog.querySelector(selector);
  const seek = el('[data-seek]');
  const play = el('[data-play]');
  const status = el('[data-status]');
  const view = el('[data-view]');
  const teamLabels = [...dialog.querySelectorAll('.replay-team')];
  function fitTeamLabels() {
    for (const label of teamLabels) {
      const text = label.firstElementChild;
      if (label.clientWidth && text.offsetWidth) {
        text.style.setProperty('--fit', Math.min(1, label.clientWidth / text.offsetWidth));
      }
    }
  }
  const labelObserver = new ResizeObserver(fitTeamLabels);
  teamLabels.forEach(label => labelObserver.observe(label));
  let index = 0, clip, timer, request, playbackStart;
  dialog.setAttribute('aria-labelledby', 'replay-title');
  el('h2').textContent = pattern.name;

  function render() {
    const time = Number(seek.value);
    const frame = replayFrame(clip.frames, time);
    el('[data-shape]').textContent = nameOf(frame.shape);
    el('[data-shape]').style.color = colorOf(frame.shape);
    el('[data-ball-status]').textContent = drawPitch(el('[data-pitch]'), frame, clip.pitch);
    const measured = clip.frames.findLast(sample => sample.t <= time && 'scores' in sample);
    for (const [metric, label, selector, color] of [
      [0, 'Danger', 'd', '#f1bc85'], [1, 'Integrity', 'i', '#9ae1cd'],
    ]) {
      el(`[data-${label.toLowerCase()}]`).textContent = measured?.scores
        ? `${label} · ${measured.scores[metric].toFixed(3)}` : `${label} · unavailable`;
      drawChart(el(`[data-${selector}-chart]`), clip, frame, metric, color);
    }
  }

  function playbackIcon(playing) {
    play.setAttribute('aria-label', playing ? 'Pause' : 'Play');
    play.firstElementChild.textContent = playing ? 'Ⅱ' : '▶';
  }

  function pause() {
    clearInterval(timer);
    timer = undefined;
    playbackIcon(false);
  }

  async function load() {
    pause();
    request?.abort();
    request = new AbortController();
    const { signal } = request;
    el('[data-counter]').textContent = `${index + 1}/${pattern.examples.length}`;
    el('[data-prev]').disabled = el('[data-next]').disabled = pattern.examples.length < 2;
    view.hidden = true;
    status.textContent = 'Loading replay…';
    try {
      const response = await fetch(`/examples/${pattern.examples[index]}.json`, { signal });
      if (!response.ok) throw new Error('Replay unavailable');
      const loaded = await response.json();
      if (signal.aborted) return;
      clip = loaded;
      seek.max = clip.frames.at(-1).t;
      seek.value = 0;
      el('[data-left-team] span').textContent = clip.attack;
      el('[data-right-team] span').textContent = clip.defense;
      el('[data-shapes]').replaceChildren(...clip.frames.slice(0, -1).map((sample, i) => {
        const segment = document.createElement('span');
        segment.style.background = colorOf(sample.shape);
        segment.style.flexGrow = clip.frames[i + 1].t - sample.t;
        segment.title = nameOf(sample.shape);
        return segment;
      }));
      status.textContent = '';
      view.hidden = false;
      fitTeamLabels();
      render();
    } catch (error) {
      if (!signal.aborted) status.textContent = 'This replay could not load.';
    }
  }

  seek.addEventListener('input', () => {
    if (timer) playbackStart = performance.now() - Number(seek.value) * 1000;
    render();
  });
  play.addEventListener('click', () => {
    if (timer) { pause(); return; }
    if (Number(seek.value) >= Number(seek.max)) seek.value = 0;
    playbackStart = performance.now() - Number(seek.value) * 1000;
    playbackIcon(true);
    timer = setInterval(() => {
      seek.value = Math.min((performance.now() - playbackStart) / 1000, Number(seek.max));
      render();
      if (Number(seek.value) >= Number(seek.max)) pause();
    }, 50);
  });
  for (const [selector, step] of [['[data-prev]', -1], ['[data-next]', 1]]) {
    el(selector).addEventListener('click', () => {
      index = (index + step + pattern.examples.length) % pattern.examples.length;
      load();
    });
  }
  el('[data-close]').addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', () => {
    pause();
    request?.abort();
    labelObserver.disconnect();
    dialog.remove();
    if (trigger.isConnected) trigger.focus();
  });
  document.body.append(dialog);
  dialog.showModal();
  load();
}
