// Small DOM + API helpers. No framework, no build step.

export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

export function h(tag, props, ...children) {
  const el = document.createElement(tag);
  let deferredValue;
  if (props) {
    for (const [key, value] of Object.entries(props)) {
      if (value === null || value === undefined || value === false) continue;
      if (key === 'value') deferredValue = value; // after children, so <select> options exist
      else if (key === 'class') el.className = value;
      else if (key === 'style' && typeof value === 'object') Object.assign(el.style, value);
      else if (key === 'dataset') Object.assign(el.dataset, value);
      else if (key === 'html') el.innerHTML = value;
      else if (key.startsWith('on') && typeof value === 'function') el.addEventListener(key.slice(2).toLowerCase(), value);
      else if (key in el && typeof value !== 'string' && key !== 'list') el[key] = value;
      else el.setAttribute(key, value === true ? '' : value);
    }
  }
  append(el, children);
  if (deferredValue !== undefined) el.value = deferredValue;
  return el;
}

function append(el, children) {
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    if (Array.isArray(child)) append(el, child);
    else el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

export function clear(el, ...children) {
  el.replaceChildren();
  append(el, children);
  return el;
}

export class ApiError extends Error {}

export async function api(path, { method = 'GET', body, form, signal } = {}) {
  const options = { method, signal, headers: {} };
  if (form) options.body = form;
  else if (body !== undefined) {
    options.body = JSON.stringify(body);
    options.headers['Content-Type'] = 'application/json';
  }
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new ApiError('AutoLoRA is not responding. Is ./run.sh still running?');
  }
  const text = await response.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!response.ok) {
    const detail = data && data.detail ? data.detail : `Request failed (${response.status})`;
    throw new ApiError(Array.isArray(detail) ? detail.map(d => d.msg).join('; ') : detail);
  }
  return data;
}

// --- feedback ------------------------------------------------------------

export function toast(message, kind = 'info', timeout = 4200) {
  const host = kind === 'error' ? ($('dialog[open]:last-of-type .modal-body') || $('#toasts')) : $('#toasts');
  const el = h('div', { class: `toast ${kind}`, role: kind === 'error' ? 'alert' : 'status' },
    h('span', { class: 'toast-dot' }), h('span', null, message),
    h('button', { class: 'toast-x', 'aria-label': 'Dismiss', onclick: () => el.remove() }, '×'));
  host.append(el);
  if (timeout) setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 250); }, kind === 'error' ? timeout * 2 : timeout);
  return el;
}

export function guard(fn) {
  return async (...args) => {
    try { return await fn(...args); } catch (error) {
      if (error.name !== 'AbortError') toast(error.message || String(error), 'error');
    }
  };
}

export function modal({ title, body, actions = [], wide = false, onClose, canDismiss } = {}) {
  const dialog = h('dialog', { class: `modal ${wide ? 'wide' : ''}`, 'aria-label': title });
  const close = (value) => { dialog.close(); dialog.remove(); onClose?.(value); };
  let busy = false;
  const dismiss = () => { if (!busy && (!canDismiss || canDismiss())) close(); };
  const footer = actions.length ? h('footer', { class: 'modal-actions' }, actions.map(a =>
    h('button', { class: `btn ${a.kind || ''}`, type: 'button', disabled: a.disabled, autofocus: a.autofocus,
      onclick: async (e) => {
        if (busy || (a.submit && !body.reportValidity())) return;
        const button = e.currentTarget;
        busy = button.disabled = true;
        try {
          if (a.onClick && await a.onClick(e, close) === false) return;
          close(a.value);
        } catch (error) { toast(error.message, 'error'); }
        finally { busy = button.disabled = false; }
      } }, a.label))) : null;
  if (body instanceof HTMLFormElement) {
    const submit = footer.children[actions.findIndex(a => a.submit)];
    body.append(h('button', { type: 'submit', hidden: true }));
    body.onsubmit = (e) => { e.preventDefault(); submit?.click(); };
  }
  dialog.append(h('header', { class: 'modal-head' }, h('h2', null, title),
    h('button', { class: 'icon-btn', 'aria-label': 'Close', onclick: dismiss }, icon('x'))),
  h('div', { class: 'modal-body' }, body), footer);
  dialog.addEventListener('cancel', (e) => { e.preventDefault(); dismiss(); });
  dialog.addEventListener('click', (e) => { if (e.target === dialog) dismiss(); });
  document.body.append(dialog);
  dialog.showModal();
  return { dialog, close };
}

export function confirmDialog(text, { ok = 'Continue', danger = false, title = 'Are you sure?' } = {}) {
  return new Promise(resolve => {
    modal({ title, body: h('p', { class: 'muted' }, text), onClose: (v) => resolve(v === true),
      actions: [{ label: 'Cancel', kind: 'ghost', value: false }, { label: ok, kind: danger ? 'danger' : 'primary', value: true }] });
  });
}

// --- formatting ------------------------------------------------------------

export const plural = (n, word, many = word + 's') => `${n} ${n === 1 ? word : many}`;
export const pct = (v) => `${Math.round(v * 100)}%`;
export function bytes(n) {
  if (!n && n !== 0) return '';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(n >= 10 || i === 0 ? 0 : 1)} ${units[i]}`;
}
export function ago(ts) {
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 60) return 'just now';
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(ts * 1000).toLocaleDateString();
}
export function debounce(fn, wait = 300) {
  let timer;
  const wrapped = (...args) => { clearTimeout(timer); timer = setTimeout(() => fn(...args), wait); };
  wrapped.flush = (...args) => { clearTimeout(timer); return fn(...args); };
  return wrapped;
}

// --- images ------------------------------------------------------------------

export function imageUrl(pid, image, kind = 'thumb') {
  return `/api/projects/${pid}/images/${image.id}/${kind}?v=${image.v}`;
}

/** Show a normalized crop using CSS positioning for instant dragging.
 */
export function cropView(el, pid, image, crop = image.crop) {
  if (!crop) { el.replaceChildren(); return el; }
  el.style.aspectRatio = `${crop.tw} / ${crop.th}`;
  // A native lazy image avoids observing detached cards indefinitely.
  const photo = el.firstElementChild || lazyImg('');
  photo.style.width = `${100 / crop.w}%`;
  photo.style.height = `${100 / crop.h}%`;
  photo.style.left = `${-100 * crop.x / crop.w}%`;
  photo.style.top = `${-100 * crop.y / crop.h}%`;
  // The thumbnail is enough unless the crop zooms into a small region.
  const needed = 180 / crop.w;
  const thumbWidth = 384 * Math.min(1, image.width / image.height);
  const url = imageUrl(pid, image, thumbWidth >= needed ? 'thumb' : 'preview');
  if (photo.getAttribute('src') !== url) photo.src = url;
  if (!photo.parentNode) el.append(photo);
  return el;
}

export function lazyImg(src, alt = '') {
  return h('img', { src: src || null, alt, loading: 'lazy', decoding: 'async', draggable: false });
}

/** Keep stable nodes across snapshots and build expensive contents on approach.
 * Shells preserve scroll extent and keyboard order. Once mounted, an editor
 * remains mounted while scrolling, so drafts, focus and undo survive updates. */
export function photoList(viewport, create, paint) {
  const nodes = new Map();
  const pending = new Map();
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) if (entry.isIntersecting) show(entry.target);
  }, { root: viewport, rootMargin: '600px' });

  function show(el) {
    const image = pending.get(el);
    if (!image) return;
    observer.unobserve(el);
    pending.delete(el);
    paint(el, image);
  }

  function update(image) {
    let el = nodes.get(image.id);
    if (!el) {
      el = create(image);
      nodes.set(image.id, el);
      if (nodes.size > 40) {
        pending.set(el, image);
        observer.observe(el);
      }
    }
    if (pending.has(el)) pending.set(el, image);
    else paint(el, image);
    return el;
  }

  function remove(id) {
    const el = nodes.get(id);
    if (!el) return;
    if (pending.delete(el)) observer.unobserve(el);
    nodes.delete(id);
    el.remove();
  }

  function sync(parent, images) {
    const keep = new Set(images.map(i => i.id));
    for (const id of nodes.keys()) if (!keep.has(id)) remove(id);
    let cursor = parent.firstElementChild;
    for (const image of images) {
      const el = update(image);
      if (cursor === el) cursor = cursor.nextElementSibling;
      else parent.insertBefore(el, cursor);
    }
  }

  function disconnect() {
    observer.disconnect();
    pending.clear();
    nodes.clear();
  }
  return { nodes, update, sync, remove, show, disconnect };
}

// --- icons (inline SVG, stroke-based) --------------------------------------------

const PATHS = {
  arrow: 'M4 12h16M14 6l6 6-6 6',
  focus: 'M8 3H5a2 2 0 00-2 2v3M16 3h3a2 2 0 012 2v3M21 16v3a2 2 0 01-2 2h-3M8 21H5a2 2 0 01-2-2v-3M16 12a4 4 0 11-8 0 4 4 0 118 0',
  photo: 'M5 4h14a2 2 0 012 2v12a2 2 0 01-2 2H5a2 2 0 01-2-2V6a2 2 0 012-2M3 16l5-5 4 4 4-4 5 5M16 8h.1',
  plus: 'M12 5v14M5 12h14', x: 'M6 6l12 12M18 6L6 18', check: 'M5 12.5l4.5 4.5L19 7',
  upload: 'M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3',
  folder: 'M3 7a2 2 0 012-2h4l2 2h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2z',
  crop: 'M6 2v14a2 2 0 002 2h14M2 6h14a2 2 0 012 2v14',
  text: 'M4 6h16M4 12h10M4 18h13', bolt: 'M13 2L4 14h7l-1 8 9-12h-7z',
  gear: 'M12 15a3 3 0 100-6 3 3 0 000 6zM19.4 15a1.7 1.7 0 00.3 1.8l.1.1a2 2 0 11-2.8 2.8l-.1-.1a1.7 1.7 0 00-1.8-.3 1.7 1.7 0 00-1 1.5V21a2 2 0 11-4 0v-.1a1.7 1.7 0 00-1.1-1.5 1.7 1.7 0 00-1.8.3l-.1.1a2 2 0 11-2.8-2.8l.1-.1a1.7 1.7 0 00.3-1.8 1.7 1.7 0 00-1.5-1H3a2 2 0 110-4h.1a1.7 1.7 0 001.5-1.1 1.7 1.7 0 00-.3-1.8l-.1-.1a2 2 0 112.8-2.8l.1.1a1.7 1.7 0 001.8.3H9a1.7 1.7 0 001-1.5V3a2 2 0 114 0v.1a1.7 1.7 0 001 1.5 1.7 1.7 0 001.8-.3l.1-.1a2 2 0 112.8 2.8l-.1.1a1.7 1.7 0 00-.3 1.8V9a1.7 1.7 0 001.5 1H21a2 2 0 110 4h-.1a1.7 1.7 0 00-1.5 1z',
  trash: 'M4 7h16M10 11v6M14 11v6M5 7l1 12a2 2 0 002 2h8a2 2 0 002-2l1-12M9 7V4h6v3',
  eye: 'M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12zM12 15a3 3 0 100-6 3 3 0 000 6z',
  eyeoff: 'M3 3l18 18M10.6 10.6a2 2 0 002.8 2.8M9.9 5.1A10 10 0 0112 5c6.5 0 10 7 10 7a17 17 0 01-3.2 4M6.6 6.6C3.9 8.4 2 12 2 12s3.5 7 10 7a9.7 9.7 0 005.4-1.6',
  refresh: 'M20 11a8 8 0 00-14.9-4M4 4v4h4M4 13a8 8 0 0014.9 4M20 20v-4h-4',
  sparkle: 'M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9zM19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z',
  wand: 'M15 4V2M15 16v-2M8 9h2M20 9h2M17.8 11.8L19 13M17.8 6.2L19 5M3 21l9-9M12.2 6.2L11 5',
  download: 'M12 4v12M7 11l5 5 5-5M4 20h16', send: 'M22 2L11 13M22 2l-7 20-4-9-9-4z',
  play: 'M7 4l13 8-13 8z', stop: 'M6 6h12v12H6z', chevl: 'M15 18l-6-6 6-6', chevr: 'M9 18l6-6-6-6',
  external: 'M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 01-1 1H5a1 1 0 01-1-1V7a1 1 0 011-1h5',
  warn: 'M12 9v4M12 17h.01M10.3 3.9L1.8 18a2 2 0 001.7 3h17a2 2 0 001.7-3L13.7 3.9a2 2 0 00-3.4 0z',
  info: 'M12 16v-4M12 8h.01M12 22a10 10 0 100-20 10 10 0 000 20z',
  copy: 'M9 9h10v10H9zM5 15V5h10',
  grid: 'M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z', cpu: 'M9 9h6v6H9zM4 9h2M4 15h2M18 9h2M18 15h2M9 4v2M15 4v2M9 18v2M15 18v2M6 6h12v12H6z',
  home: 'M3 11l9-8 9 8M5 9v11h14V9', undo: 'M9 14L4 9l5-5M4 9h11a5 5 0 010 10h-3',
};

export function icon(name, cls = '') {
  const span = document.createElement('span');
  span.className = `ico ${cls}`;
  span.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${PATHS[name] || PATHS.info}"/></svg>`;
  return span;
}

export function progressBar(value, total, label) {
  const ratio = total ? Math.min(1, value / total) : 0;
  return h('div', { class: 'progress', role: 'progressbar', 'aria-valuenow': Math.round(ratio * 100), 'aria-label': label || 'Progress' },
    h('div', { class: 'progress-fill', style: { width: `${ratio * 100}%` } }));
}

export function segmented(options, value, onChange, { size = '' } = {}) {
  const wrap = h('div', { class: `seg ${size}`, role: 'radiogroup' });
  for (const option of options) {
    const btn = h('button', { type: 'button', role: 'radio', class: option.value === value ? 'on' : '',
      'aria-checked': option.value === value ? 'true' : 'false', title: option.title || '',
      onclick: () => {
        for (const other of wrap.children) { other.classList.remove('on'); other.setAttribute('aria-checked', 'false'); }
        btn.classList.add('on'); btn.setAttribute('aria-checked', 'true');
        onChange(option.value);
      } }, option.label);
    wrap.append(btn);
  }
  return wrap;
}

export function field(label, control, hint) {
  return h('label', { class: 'field' }, h('span', { class: 'field-label' }, label), control,
    hint ? h('span', { class: 'field-hint' }, hint) : null);
}

export function toggle(checked, onChange, label) {
  const input = h('input', { type: 'checkbox', checked, onchange: () => onChange(input.checked) });
  return h('label', { class: 'switch' }, input, h('span', { class: 'switch-track' }), label ? h('span', null, label) : null);
}

export function scoreClass(score, threshold) {
  if (score === null || score === undefined) return 'none';
  if (score >= threshold + 0.12) return 'high';
  if (score >= threshold) return 'ok';
  if (score >= threshold - 0.08) return 'near';
  return 'low';
}
