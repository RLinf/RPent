const el = (id) => document.getElementById(id);
const effects = el('effects');
function setEffects(on) {
  document.body.classList.toggle('fx', on);
  effects.setAttribute('aria-pressed', String(on));
}
try {
  setEffects(localStorage.getItem('colorEffects') !== 'off');
} catch {
  setEffects(true);
}
effects.onclick = () => {
  const on = !document.body.classList.contains('fx');
  setEffects(on);
  try {
    localStorage.setItem('colorEffects', on ? 'on' : 'off');
  } catch {}
};

// Presentation only. No synthetic clicks and no connection to the command queue.
const layer = el('gestures'),
  reduced = matchMedia('(prefers-reduced-motion: reduce)');
const animatePointer = () =>
  document.body.classList.contains('fx') && !reduced.matches && !document.hidden;
// A small, transparent drawing surface follows the pointer. Limit arc length
// as well as age so even a fast sweep never draws a line across the video.
const trail = el('trail'),
  ink = trail.getContext('2d');
const samples = [],
  trailLife = 155,
  trailLength = 128,
  half = trailLength + 9;
const scale = Math.min(window.devicePixelRatio || 1, 3);
trail.width = trail.height = Math.ceil(half * 2 * scale);
trail.style.width = trail.style.height = half * 2 + 'px';
ink.scale(scale, scale);
// Precompute soft brushes. Distance, rather than time, moves the palette
// so the trail never flashes when the pointer pauses.
const hues = [
  [50, 118, 218],
  [129, 94, 202],
  [184, 124, 190],
  [219, 161, 64],
  [95, 171, 97],
  [28, 173, 155],
];
const brushes = hues.flatMap((from, i) =>
  Array.from({ length: 12 }, (_, step) => {
    const to = hues[(i + 1) % hues.length];
    const rgb = from.map((v, c) => Math.round(v + ((to[c] - v) * step) / 12));
    const nib = document.createElement('canvas');
    nib.width = nib.height = 64;
    const pen = nib.getContext('2d'),
      wash = pen.createRadialGradient(32, 32, 0, 32, 32, 32);
    for (const [radius, alpha] of [
      [0, 0.65],
      [0.095, 0.53],
      [0.18, 0.33],
      [0.26, 0.08],
      [0.55, 0.025],
      [1, 0],
    ]) {
      wash.addColorStop(radius, 'rgba(' + rgb.join(',') + ',' + alpha + ')');
    }
    pen.fillStyle = wash;
    pen.fillRect(0, 0, 64, 64);
    return nib;
  }),
);
const cycle = 480;
let travel = 0;
let trailFrame = 0;
function resetTrail() {
  cancelAnimationFrame(trailFrame);
  trailFrame = 0;
  samples.length = 0;
  ink.clearRect(0, 0, half * 2, half * 2);
}
function drawTrail() {
  trailFrame = 0;
  if (!animatePointer() || !samples.length) return resetTrail();
  const t = performance.now(),
    head = samples[samples.length - 1];
  if (head.t + trailLife <= t) return resetTrail();
  const ox = head.x - half,
    oy = head.y - half;
  trail.style.transform = 'translate3d(' + ox + 'px,' + oy + 'px,0)';
  ink.clearRect(0, 0, half * 2, half * 2);
  // Walk backwards along a smoothed path, sampling at a fixed spatial
  // interval for an even glow independent of the mouse reporting rate.
  let distance = 0,
    next = 0,
    a = head;
  function segment(b) {
    const length = Math.hypot(b.x - a.x, b.y - a.y);
    if (!length) {
      a = b;
      return;
    }
    for (; next < Math.min(trailLength, distance + length); next += 0.55) {
      const u = (next - distance) / length,
        age = t - (a.t + (b.t - a.t) * u);
      const strength =
        Math.max(0, 1 - next / trailLength) * Math.max(0, 1 - Math.max(0, age) / trailLife);
      if (strength <= 0) continue;
      const r = 7.7 * Math.sqrt(strength);
      ink.globalAlpha = 0.68 * strength;
      const nib = brushes[Math.floor((((travel - next + cycle) % cycle) * brushes.length) / cycle)];
      ink.drawImage(
        nib,
        a.x + (b.x - a.x) * u - ox - r,
        a.y + (b.y - a.y) * u - oy - r,
        2 * r,
        2 * r,
      );
    }
    distance += length;
    a = b;
  }
  for (let i = samples.length - 2; i >= 0 && distance < trailLength && a.t > t - trailLife; i--) {
    const p = samples[i];
    if (i === 0) {
      segment(p);
      break;
    }
    const q = samples[i - 1],
      start = a;
    const end = { x: (p.x + q.x) / 2, y: (p.y + q.y) / 2, t: (p.t + q.t) / 2 };
    const count = Math.min(16, 1 + Math.ceil(Math.hypot(end.x - start.x, end.y - start.y) / 4));
    for (let j = 1; j <= count && distance < trailLength; j++) {
      const u = j / count,
        v = 1 - u;
      segment({
        x: v * v * start.x + 2 * u * v * p.x + u * u * end.x,
        y: v * v * start.y + 2 * u * v * p.y + u * u * end.y,
        t: v * v * start.t + 2 * u * v * p.t + u * u * end.t,
      });
    }
  }
  trailFrame = requestAnimationFrame(drawTrail);
}
function trackPointer(e) {
  if (e.pointerType === 'touch' || !e.isPrimary || !animatePointer()) return;
  const batch = e.getCoalescedEvents?.();
  for (const point of batch?.length ? batch : [e]) {
    const x = point.clientX,
      y = point.clientY,
      t = point.timeStamp;
    const prev = samples[samples.length - 1];
    if (prev && t - prev.t > trailLife) samples.length = 0;
    else if (prev && prev.x === x && prev.y === y) continue;
    if (prev && samples.length) travel = (travel + Math.hypot(x - prev.x, y - prev.y)) % cycle;
    samples.push({ x, y, t });
  }
  if (samples.length > 512) samples.splice(0, samples.length - 512);
  if (!trailFrame && samples.length > 1) trailFrame = requestAnimationFrame(drawTrail);
}
document.addEventListener('pointermove', trackPointer, { capture: true, passive: true });
document.documentElement.addEventListener('pointerleave', resetTrail);
window.addEventListener('blur', resetTrail);
document.addEventListener('visibilitychange', resetTrail);
effects.addEventListener('click', resetTrail);
function mark(kind, x, y, ink, style) {
  const item = document.createElement('i');
  item.className = kind;
  item.style.cssText = 'left:' + x + 'px;top:' + y + 'px;--ink:' + ink + ';' + style;
  item.onanimationend = () => item.remove();
  layer.append(item);
  setTimeout(() => item.remove(), 850);
}
document.addEventListener(
  'click',
  (e) => {
    if (
      !animatePointer() ||
      !e.detail ||
      !e.target.closest('button:enabled,textarea,input,#views img') ||
      e.target.closest('#effects')
    )
      return;
    const color =
      getComputedStyle(e.target).getPropertyValue('--gesture').trim() || 'var(--accent)';
    for (const delay of [0, 105])
      mark('pulse', e.clientX, e.clientY, color, 'animation-delay:' + delay + 'ms');
  },
  true,
);
// The browser sees interactions, not who generated them. Keep this log local.
const historyBar = el('history');
new ResizeObserver(() => {
  historyBar.scrollLeft = 0;
}).observe(historyBar);
function actionFor(node) {
  if (node.closest('#views')) return 'camera';
  if (node.closest('#turnGrid')) return 'rotate';
  if (node.closest('#moveGrid')) return 'jog';
  if (node.closest('#jawBox')) return 'grip';
  if (node.closest('#poseBox')) return 'pose';
  return 'system';
}
function logAction(kind, detail, action = 'system', field = '') {
  let row = historyBar.firstElementChild;
  if (!field || !row || row.dataset.field !== field) {
    row = document.createElement('span');
    row.className = 'entry';
    row.dataset.field = field;
    row.append(document.createElement('b'), document.createElement('code'));
    historyBar.prepend(row);
    if (historyBar.children.length > 8) historyBar.lastElementChild.remove();
  }
  clearTimeout(row.expiry);
  row.expiry = setTimeout(() => row.remove(), 12000);
  row.dataset.action = action;
  row.dataset.kind = kind;
  row.firstElementChild.textContent = kind;
  row.lastElementChild.textContent = detail;
  historyBar.scrollLeft = 0;
  return row;
}
const fieldNames = {
  poseInput: 'Pose',
  jogShort: 'Move 1',
  jogLong: 'Move 2',
  turnShort: 'Rotate 1',
  turnLong: 'Rotate 2',
};
document.addEventListener('input', (e) => {
  const id = e.target.id,
    name = fieldNames[id];
  if (!name) return;
  const value = e.target.value.trim().replace(/\s+/g, ' ');
  const unit = id === 'poseInput' ? '' : id.startsWith('turn') ? '°' : ' mm';
  logAction(
    e.inputType === 'insertFromPaste' ? 'Paste' : 'Type',
    name + ' ' + (value ? value.slice(0, 140) + unit : '—'),
    actionFor(e.target),
    id,
  );
});
document.addEventListener(
  'click',
  (e) => {
    const b = e.target.closest('button:enabled');
    if (!b) return;
    let detail = b.textContent.trim();
    if (b.dataset.step !== undefined)
      detail = b.title.split(' · Viewed')[0].replace(/[+-]$/, '') + ' ' + detail;
    if (b.closest('.camera'))
      detail =
        (b.closest('.camera').querySelector('img').id === 'wristFeed' ? 'Wrist' : 'Global') +
        ' · ' +
        detail;
    if (b.id === 'goPose') detail = 'Move · ' + poseValues()?.join(' ');
    logAction(e.detail ? 'Click' : 'Key', detail, actionFor(b));
  },
  true,
);
historyBar.addEventListener(
  'wheel',
  (e) => {
    if (
      Math.abs(e.deltaY) > Math.abs(e.deltaX) &&
      historyBar.scrollWidth > historyBar.clientWidth
    ) {
      e.preventDefault();
      historyBar.scrollLeft += e.deltaY;
    }
  },
  { passive: false },
);
const say = (msg, bad = false) => {
  el('nowAction').textContent = msg;
  el('nowAction').classList.toggle('bad', bad);
};
const poseInput = el('poseInput');
const steps = ['jogShort', 'jogLong', 'turnShort', 'turnLong'].map(el);
const valid = (input) =>
  input.value !== '' && input.validity.valid && Number.isFinite(input.valueAsNumber);
const positive = (input) => valid(input) && input.valueAsNumber > 0;
function poseValues() {
  const text = poseInput.value.trim();
  if (!text) return null;
  let v;
  try {
    if (text.startsWith('[') || text.startsWith('{')) {
      v = JSON.parse(text);
      if (!Array.isArray(v)) {
        const keys = Object.keys(v).sort().join(',');
        if (keys === 'xyz' && Array.isArray(v.xyz) && v.xyz.length === 3) v = v.xyz;
        else if (keys === 'x,y,z') v = [v.x, v.y, v.z];
        else if (
          keys === 'rpy,xyz' &&
          [v.xyz, v.rpy].every((a) => Array.isArray(a) && a.length === 3)
        )
          v = [...v.xyz, ...v.rpy];
        else if (keys === 'pitch,roll,x,y,yaw,z') v = [v.x, v.y, v.z, v.roll, v.pitch, v.yaw];
        else if (keys === 'rx,ry,rz,x,y,z') v = [v.x, v.y, v.z, v.rx, v.ry, v.rz];
        else return null;
      }
    } else {
      const tokens = text.split(/\s+/);
      if (!tokens.every((t) => /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(t))) return null;
      v = tokens.map(Number);
    }
  } catch {
    return null;
  }
  return (v.length === 3 || v.length === 6) && v.every(Number.isFinite) ? v : null;
}
for (const splitter of document.querySelectorAll('.gutter')) {
  const vertical = splitter.classList.contains('gutter-v');
  splitter.ondblclick = () =>
    vertical
      ? el('views').style.removeProperty('--globalWidth')
      : document.querySelector('main').style.removeProperty('--videoHeight');
  splitter.onpointerdown = (e) => {
    if (e.button !== 0) return;
    splitter.setPointerCapture(e.pointerId);
    splitter.classList.add('dragging');
    document.body.classList.add('resizing');
  };
  splitter.onpointermove = (e) => {
    if (!splitter.hasPointerCapture(e.pointerId)) return;
    const main = document.querySelector('main'),
      box = el('views').getBoundingClientRect();
    if (vertical) {
      const ratio = Math.min(0.76, Math.max(0.24, (e.clientX - box.left) / (box.width - 18)));
      el('views').style.setProperty('--globalWidth', (3 * ratio) / (1 - ratio) + 'fr');
    } else {
      main.style.setProperty(
        '--videoHeight',
        Math.min(main.clientHeight - 48, Math.max(210, e.clientY - box.top - 9)) + 'px',
      );
    }
  };
  splitter.onlostpointercapture = () => {
    splitter.classList.remove('dragging');
    document.body.classList.remove('resizing');
  };
}
const rotations = ['Roll', 'Pitch', 'Yaw'];
const axisColors = ['#ad4634', '#19765d', '#245db7'];
function rotationGlyph(i) {
  // Project the three local axes and their perpendicular rotation planes.
  const angle = [155, 25, -90][i];
  return (
    '<svg aria-hidden="true" viewBox="-17 -17 34 34" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><g transform="rotate(' +
    angle +
    ')"><ellipse rx="5" ry="12"/><path d="M-14 0H15M11 -3L15 0L11 3"/></g></svg>'
  );
}
function directionGlyph(positive) {
  const path = 'M5 17A8.5 8.5 0 1 0 4 9M4 3V9H10';
  const mirror = !positive;
  return (
    '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path transform="' +
    (mirror ? 'translate(24 0) scale(-1 1)' : '') +
    '" d="' +
    path +
    '"/></svg>'
  );
}
for (const turn of [false, true])
  for (let i = 0; i < 3; i++) {
    const grid = el(turn ? 'turnGrid' : 'moveGrid'),
      axis = 'XYZ'[i];
    const name = turn ? rotations[i] : axis;
    const center = document.createElement('strong');
    center.style.color = axisColors[i];
    center.innerHTML = (turn ? rotationGlyph(i) : '') + name;
    if (turn) center.title = name + ' · ' + axis;
    for (const offset of [-2, -1, 0, 1, 2]) {
      if (!offset) {
        grid.append(center);
        continue;
      }
      const positive = offset > 0,
        sign = positive ? '+' : '-',
        index = (turn ? 2 : 0) + Math.abs(offset) - 1;
      const field = steps[index],
        b = document.createElement('button');
      b.disabled = true;
      b.dataset.step = index;
      b.dataset.sign = positive ? '+' : '−';
      b.classList.toggle('turn', turn);
      b.innerHTML = (turn ? directionGlyph(positive) : '') + '<span></span>';
      const action = turn ? name + ' · ' + axis + sign : 'Move · ' + axis + sign;
      b.title = action + (turn ? ' · Viewed from +' + axis + ' toward the origin' : '');
      b.setAttribute('aria-label', action + ' ' + (index % 2 ? 'long' : 'short'));
      b.onclick = (e) => {
        if (b.disabled) return;
        const args = { direction: axis + sign, step: field.valueAsNumber };
        if (turn) command('rotate', args);
        else command('jog', args);
      };
      grid.append(b);
    }
  }

const views = el('views'),
  feeds = [el('globalFeed'), el('wristFeed')];
let state = {},
  tools = {},
  busy = false,
  point = null,
  epoch = 0,
  ready = false;
function angles(pose) {
  const [x, y, z, w] = pose.slice(3);
  return [
    Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
    Math.asin(Math.max(-1, Math.min(1, 2 * (w * y - z * x)))),
    Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
  ].map((v) => ((v * 180) / Math.PI).toFixed(1));
}
const mm = (v) => v.slice(0, 3).map((n) => Number((n * 1000).toFixed(2)));
const has = (name, field) => !!tools[name]?.[field];
function render() {
  const enabled = ready && state.idle && !!state.frame && !busy;
  const turn = has('rotate_delta', 'delta_rpy');
  el('phase').textContent = busy ? 'Executing' : enabled ? 'Live control' : 'Monitor';
  el('turnGrid').hidden = !!state.session && !turn;
  el('moveGrid').hidden = !!state.session && !has('move_delta', 'delta_xyz');
  el('poseBox').hidden = !!state.session && !has('move_pose', 'position_xyz');
  el('jawBox').hidden = !!state.session && !has('set_gripper', 'open');
  el('turnGrid').querySelector('h3').textContent = 'Rotate · ' + (state.frame || '');
  el('moveGrid').querySelector('h3').textContent = 'Move · ' + (state.frame || '');
  for (const b of document.querySelectorAll('[data-step]')) {
    const i = Number(b.dataset.step),
      field = steps[i];
    b.disabled = !enabled || !positive(field);
    b.querySelector('span').textContent = b.dataset.sign + field.value + (i < 2 ? ' mm' : '°');
  }
  const pose = poseValues();
  el('goPose').disabled =
    !enabled || !pose || (pose.length === 6 && !has('move_pose', 'quaternion_xyzw'));
  el('fillTCP').disabled = !enabled || !state.pose;
  el('usePoint').disabled = !enabled || !point?.xyz;
  el('open').disabled = el('close').disabled = !enabled;
}
function clearPoint() {
  point = null;
  document.querySelectorAll('.pin').forEach((n) => n.remove());
  el('selection').textContent = '';
}
function displayPoint() {
  if (!point) return;
  const { img, x, y, pin } = point,
    r = img.getBoundingClientRect();
  const scale = Math.min(r.width / img.naturalWidth, r.height / img.naturalHeight);
  pin.style.left = r.width / 2 + (x + 0.5 - img.naturalWidth / 2) * scale + 'px';
  pin.style.top = r.height / 2 + (y + 0.5 - img.naturalHeight / 2) * scale + 'px';
}
async function api(path, body) {
  const response = await fetch(
    '/api/session/' + path,
    body
      ? {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        }
      : { cache: 'no-store' },
  );
  const data = await response.json();
  if (!response.ok) throw Error(data.error || response.statusText);
  return data;
}
for (const img of feeds) {
  new ResizeObserver(displayPoint).observe(img);
  const box = img.closest('.camera'),
    expand = box.querySelector('.expand');
  const label = document.createElement('span');
  label.className = 'viewName';
  img.parentNode.append(label);
  expand.onclick = () => {
    expand.textContent = views.classList.toggle('single') ? 'Restore' : 'Expand';
    box.classList.toggle('chosen');
  };
  img.onclick = async (e) => {
    if (!ready || busy || !state.idle || !state.frame || !img.complete || !img.naturalWidth) return;
    const r = img.getBoundingClientRect(),
      w = img.naturalWidth,
      h = img.naturalHeight;
    const k = Math.min(r.width / w, r.height / h);
    const x = Math.floor((e.clientX - r.left - r.width / 2) / k + w / 2);
    const y = Math.floor((e.clientY - r.top - r.height / 2) / k + h / 2);
    if (x < 0 || x >= w || y < 0 || y >= h) return;
    clearPoint();
    const pin = document.createElement('i');
    pin.className = 'pin';
    img.parentNode.append(pin);
    const selection = { img, x, y, pin };
    point = selection;
    displayPoint();
    el('usePoint').disabled = true;
    const camera = img.dataset.camera;
    logAction('Point', camera + ' · ' + x + ', ' + y, 'camera');
    try {
      const data = await api(
        'panel?' +
          new URLSearchParams({ session: state.session, previous: state.id, camera, x, y }),
      );
      if (point !== selection) return;
      point.xyz = mm(data.xyz);
      el('selection').textContent = state.frame + ' XYZ · ' + point.xyz.join('  ') + ' mm';
      say('Point selected');
    } catch (e) {
      if (point === selection) {
        clearPoint();
        say(e.message, true);
      }
    }
    render();
  };
}
el('fillTCP').onclick = () => {
  poseInput.value = [...mm(state.pose), ...angles(state.pose)].join(' ');
  render();
};
el('usePoint').onclick = () => {
  poseInput.value = point.xyz.join(' ');
  render();
};
for (const input of [...steps, poseInput]) input.oninput = render;
function quaternion(degrees) {
  const half = degrees.map((v) => (v * Math.PI) / 360);
  const [a, b, c] = half.map(Math.cos),
    [x, y, z] = half.map(Math.sin);
  return [
    x * b * c - a * y * z,
    a * y * c + x * b * z,
    a * b * z - x * y * c,
    a * b * c + x * y * z,
  ];
}
el('goPose').onclick = () => {
  const v = poseValues(),
    args = { position_xyz: v.slice(0, 3).map((n) => n / 1000) };
  if (v.length === 6) args.quaternion_xyzw = quaternion(v.slice(3));
  send('move_pose', args);
};
for (const open of [true, false])
  el(open ? 'open' : 'close').onclick = () => {
    send('set_gripper', { open });
  };
function command(op, { direction, step }) {
  const v = [0, 0, 0],
    axis = 'XYZ'.indexOf(direction[0]);
  v[axis] = (direction[1] === '+' ? 1 : -1) * step * (op === 'jog' ? 0.001 : Math.PI / 180);
  if (op === 'jog') return send('move_delta', { delta_xyz: v });
  return send('rotate_delta', { delta_rpy: v });
}
async function send(name, args) {
  if (!ready || busy || !state.idle || !tools[name]) return;
  busy = true;
  ready = false;
  epoch++;
  clearPoint();
  render();
  say(name);
  try {
    await api('primitive', { name, arguments: args, panel_session: state.session });
    say('Returned · ' + name);
  } catch (e) {
    say(e.message, true);
  } finally {
    busy = false;
    epoch++;
    ready = false;
    render();
  }
}
async function poll() {
  const ticket = epoch;
  try {
    const data = await api(
      'panel?' + new URLSearchParams({ session: state.session || '', previous: state.id || '' }),
    );
    if (ticket !== epoch) return;
    const changed = data.session !== state.session;
    if (changed || data.id !== state.id || !data.idle) {
      clearPoint();
      poseInput.value = '';
    }
    if (changed) {
      feeds.forEach((img) => img.removeAttribute('src'));
      tools = {};
      poseInput.value = '';
      historyBar.replaceChildren();
      say('Connected');
    }
    if (data.frame && data.idle && (!ready || changed)) {
      const result = await api('primitives');
      if (ticket !== epoch) return;
      tools = Object.fromEntries(
        result.primitives.map((p) => [p.name, p.input_schema.properties || {}]),
      );
    }
    if (data.images && Object.keys(data.images).length) {
      const names = Object.keys(data.images).sort(
        (a, b) => Number(a === 'wrist') - Number(b === 'wrist'),
      );
      feeds.forEach((img, i) => {
        const name = names[i];
        if (!name) {
          img.removeAttribute('src');
          img.parentNode.querySelector('.viewName').textContent = '';
          return;
        }
        img.dataset.camera = name;
        img.parentNode.querySelector('.viewName').textContent = name;
        img.src = 'data:image/png;base64,' + data.images[name];
      });
    }
    state = data;
    ready = data.idle;
    el('scene').textContent = data.idle ? 'Observation · ' + data.id.slice(-6) : 'Live preview';
    el('xyz').textContent = data.pose
      ? 'TCP · ' +
        data.frame +
        ' XYZ   ' +
        mm(data.pose).join('   ') +
        ' mm    ·    RPY ' +
        angles(data.pose).join('   ') +
        '°'
      : '';
    el('jawValue').textContent = data.open == null ? '' : data.open ? 'Open' : 'Not fully open';
  } catch (e) {
    if (ticket === epoch) {
      ready = false;
      clearPoint();
      el('scene').textContent = 'Waiting for session';
      say(e.message, true);
      if (!busy) {
        state = {};
        tools = {};
        feeds.forEach((img) => img.removeAttribute('src'));
        el('xyz').textContent = '';
      }
    }
  } finally {
    render();
    setTimeout(poll, document.hidden || !state.session ? 1200 : busy || !state.idle ? 100 : 350);
  }
}
render();
poll();
