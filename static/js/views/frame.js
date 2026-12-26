import { api, clear, confirmDialog, cropView, debounce, guard, h, icon, imageUrl, modal, photoList, plural, segmented, toast } from '../lib.js';
import { state, reviewImages } from '../state.js';

let root, strip, stage, side, cells, items;
let activeId = null;
let detail = null;
let showAll = false;
let drag = null;
let cropWrite = Promise.resolve();

const list = () => reviewImages().filter(i => showAll || i.included);
const ratio = (key) => { const [a, b] = key.split(':').map(Number); return a / b; };

function mount(container) {
  root = container;
  detail = null;
  items = list();
  if (!items.some(i => i.id === activeId)) activeId = items[0]?.id ?? null;
  strip = h('div', { class: 'strip', role: 'listbox', 'aria-label': 'Images' });
  cells = photoList(strip, cell, fillCell);
  stage = h('div', { class: 'stage' });
  side = h('div', { class: 'editor-side' });
  const project = state.project;
  clear(root,
    h('div', { class: 'view-head' },
      h('div', null, h('h1', null, 'Frame for training'),
        h('p', { class: 'muted' }, 'Drag the box or its corners to keep the whole object in frame.'))),
    h('div', { class: 'frame-top' },
      h('div', { class: 'field' }, h('span', { class: 'field-label' }, 'Resolution'),
        segmented(state.system.resolutions.map(r => ({ value: r, label: String(r) })), project.config.resolution, setResolution, { size: 'sm' })),
      !state.reviewIds && h('button', { class: 'btn sm ghost', onclick: resetAll,
        title: 'Reset every crop to automatic framing' }, icon('refresh'), 'Reset all crops')),
    h('div', { class: 'frame-layout' },
      h('div', { class: 'stack-sm', style: { minHeight: 0 } },
        h('div', { class: 'row between small' },
          h('span', { class: 'muted strip-count' }, plural(items.length, 'frame')),
          h('label', { class: 'check small' }, h('input', { type: 'checkbox', checked: showAll, onchange: (e) => { showAll = e.target.checked; refreshAll(); } }), 'Show excluded')),
        strip),
      h('div', { class: 'editor' }, stage, side)),
    h('div', { class: 'empty' }, h('p', null, 'No photos imported yet.'), h('a', { class: 'btn', href: `#/p/${state.pid}/import` }, 'Import photos')));
  stageObserver = new ResizeObserver(() => fitStage());
  stageObserver.observe(stage);
  renderStrip();
  loadDetail();
  document.addEventListener('keydown', onKey);
  return () => {
    commitWheel.flush();
    drag = null;
    document.removeEventListener('keydown', onKey);
    stageObserver?.disconnect();
    cells.disconnect();
    root = strip = stage = side = cells = items = detail = null;
    return cropWrite;
  };
}

// --- strip -----------------------------------------------------------------

function cell(image) {
  const id = image.id;
  return h('button', { class: `crop-cell${image.included ? '' : ' excluded'}`, role: 'option',
    title: image.filename, tabIndex: id === activeId ? 0 : -1,
    'aria-selected': String(id === activeId), onclick: () => select(id) });
}

function markActive(el, active) {
  el.tabIndex = active ? 0 : -1;
  el.classList.toggle('active', active);
  el.setAttribute('aria-selected', String(active));
}

function fitThumb(thumb, image, crop = image.crop) {
  cropView(thumb, state.pid, image, crop);
  if (!crop) return;
  const a = crop.tw / crop.th;
  thumb.style.width = a >= 1 ? '100%' : `${a * 100}%`;
  thumb.style.height = a >= 1 ? `${100 / a}%` : '100%';
}

function fillCell(el, image) {
  const crop = image.crop;
  const worst = image.warnings.find(w => w.level === 'bad') || image.warnings.find(w => w.level === 'warn');
  const key = [crop?.x, crop?.y, crop?.w, crop?.h, crop?.tw, crop?.th, image.included, worst?.level, worst?.text].join('/');
  if (el.dataset.frame === key) return;
  el.dataset.frame = key;
  if (!el.firstChild) el.append(h('div', { class: 'crop-thumb' }));
  fitThumb(el.firstChild, image);
  markActive(el, image.id === activeId);
  el.classList.toggle('excluded', !image.included);
  el.querySelector('.cell-flag')?.remove();
  if (worst) el.append(h('span', { class: `cell-flag ${worst.level}`, title: worst.text }, icon('warn')));
}

function renderStrip() {
  if (!strip) return;
  root.querySelector('.frame-layout').hidden = !state.images.length;
  root.querySelector('.empty').hidden = !!state.images.length;
  const count = root?.querySelector('.strip-count');
  if (count) count.textContent = plural(items.length, 'frame');
  cells.sync(strip, items);
  const active = cells.nodes.get(activeId);
  if (active) {
    cells.show(active);
    markActive(active, true);
    active.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
}

// --- editor ---------------------------------------------------------------

function select(id) {
  if (id === activeId) return;
  commitWheel.flush();
  const previousId = activeId;
  activeId = id;
  const previous = cells.nodes.get(previousId);
  if (previous) markActive(previous, false);
  const el = cells.nodes.get(id);
  if (el) {
    cells.show(el);
    markActive(el, true);
    if (strip.contains(document.activeElement)) el.focus({ preventScroll: true });
    el.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  }
  loadDetail();
}

function loadDetail() {
  detail = state.byId.get(activeId);
  if (!detail) {
    clear(stage, h('p', { class: 'muted' }, 'No included photos. Select “Show excluded” to restore a photo.'));
    clear(side);
    return;
  }
  renderStage(detail);
  renderSide();
}

function renderStage(image) {
  const img = h('img', { src: imageUrl(state.pid, image, 'preview'), alt: image.filename, draggable: false });
  const box = h('div', { class: 'crop-box' }, h('div', { class: 'thirds' }),
    ['nw', 'ne', 'sw', 'se'].map(c => h('div', { class: `handle ${c}`, dataset: { corner: c } })));
  const tag = h('div', { class: 'dims-tag' });
  const index = items.findIndex(i => i.id === image.id);
  const nav = [
    h('button', { class: 'stage-nav prev', 'aria-label': 'Previous photo (←)', disabled: index <= 0, onclick: () => step(-1) }, icon('chevl')),
    h('button', { class: 'stage-nav next', 'aria-label': 'Next photo (→)', disabled: index >= items.length - 1, onclick: () => step(1) }, icon('chevr')),
    h('div', { class: 'stage-label', title: image.filename }, `${index + 1} / ${items.length} · ${image.filename}`),
  ];
  const inner = h('div', { class: 'stage-inner' }, img, box, tag);
  inner.addEventListener('pointerdown', onPointerDown);
  inner.addEventListener('wheel', onWheel, { passive: false });
  clear(stage, inner, nav);
  fitStage(image);
  placeBox(image.crop);
}

// Size the photo to the stage explicitly; boxes are positioned in % of it.
let stageObserver = null;
function fitStage(image = detail || state.byId.get(activeId)) {
  const inner = stage?.querySelector('.stage-inner');
  if (!inner || !image) return;
  const style = getComputedStyle(stage);
  const availW = Math.max(40, stage.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight));
  const availH = Math.max(40, stage.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom));
  const scale = Math.min(availW / image.width, availH / image.height);
  inner.style.width = `${Math.floor(image.width * scale)}px`;
  inner.style.height = `${Math.floor(image.height * scale)}px`;

}

function placeBox(crop) {
  const box = stage?.querySelector('.crop-box');
  if (!box) return;
  box.hidden = !crop;
  if (!crop) return;
  Object.assign(box.style, { left: `${crop.x * 100}%`, top: `${crop.y * 100}%`, width: `${crop.w * 100}%`, height: `${crop.h * 100}%` });
  const image = detail || state.byId.get(activeId);
  const tag = stage.querySelector('.dims-tag');
  if (tag && image) {
    const sourceH = crop.h * image.height;
    const scale = crop.th / sourceH;
    tag.textContent = `${Math.round(crop.w * image.width)}×${Math.round(sourceH)} px → ${crop.tw}×${crop.th}  ·  ${scale > 1.02 ? `upscale ×${scale.toFixed(2)}` : `scale ${scale.toFixed(2)}`}`;
    tag.style.color = scale > 1.5 ? 'var(--bad)' : scale > 1.05 ? 'var(--warn)' : '';
  }
}

function renderSide() {
  if (!side || !detail) return;
  const image = detail;
  const crop = image.crop;
  const warnings = image.warnings;
  clear(side,
    crop ? h('div', { class: 'panel' },
      h('div', { class: 'panel-title' }, h('h3', null, 'Aspect ratio'), h('span', { class: 'spacer' }),
        h('span', { class: 'small muted' }, image.crop_mode === 'manual' ? 'Adjusted' : crop.subject ? 'Object detected' : 'Automatic')),
      h('div', { class: 'chips' }, state.system.aspects.map(a => h('button', { class: `chip ${crop.aspect === a ? 'on' : ''}`, onclick: () => setAspect(a) }, a)))) : null,
    crop ? h('div', { class: 'panel' },
      h('dl', { class: 'kv' },
        h('dt', null, 'Training image'), h('dd', null, `${crop.tw} × ${crop.th}`),
        h('dt', null, 'Source region'), h('dd', null, `${Math.round(crop.w * image.width)} × ${Math.round(crop.h * image.height)}`),
        h('dt', null, 'Object match'), h('dd', null, image.identity_score != null ? `${Math.round(image.identity_score * 100)}%` : '—'),
        h('dt', null, 'Sharpness'), h('dd', null, image.sharpness != null ? `${image.sharpness}/100` : '—'))) : null,
    h('div', { class: 'warnings' }, warnings.length ? warnings.map(w => h('div', { class: `warning ${w.level}` }, icon(w.level === 'info' ? 'info' : 'warn'), h('span', null, w.text)))
      : h('div', { class: 'warning good' }, icon('check'), h('span', null, crop ? 'Frame looks good.' : 'Waiting for an automatic crop.'))),
    h('div', { class: 'stack-sm' },
      h('button', { class: 'btn sm', disabled: !crop, onclick: showRender }, icon('eye'), 'View training image'),
      image.crop_mode === 'manual' ? h('button', { class: 'btn sm ghost', onclick: resetCrop }, icon('refresh'), 'Reset crop') : null,
      h('button', { class: 'btn sm ghost', onclick: toggleInclude }, icon(image.included ? 'eyeoff' : 'eye'),
        image.included ? 'Exclude from dataset' : 'Include in dataset')),
    h('p', { class: 'small faint' }, '← → to navigate · Scroll or + / − to zoom · X to include or exclude'));
}

function step(delta) {
  const index = items.findIndex(i => i.id === activeId);
  const next = items[Math.max(0, Math.min(items.length - 1, index + delta))];
  if (next) select(next.id);
}

function onKey(e) {
  if (drag || e.target.closest?.('input, textarea, select') || e.metaKey || e.ctrlKey || e.altKey || document.querySelector('dialog[open]')) return;
  if (e.key === '+' || e.key === '=' || e.key === '-') {
    e.preventDefault();
    adjustZoom(e.key === '-' ? 1.06 : 1 / 1.06);
  } else if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { e.preventDefault(); step(1); }
  else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { e.preventDefault(); step(-1); }
  else if (e.key.toLowerCase() === 'x') toggleInclude();
}

// --- crop interaction ----------------------------------------------------------

function current() { return detail && detail.id === activeId ? detail : null; }

function onPointerDown(e) {
  const image = current();
  if (!image?.crop || e.button !== 0 || drag) return;
  const inner = e.currentTarget;
  const rect = inner.getBoundingClientRect();
  const corner = e.target.dataset?.corner;
  const inBox = e.target.closest('.crop-box');
  if (!corner && !inBox) return;
  e.preventDefault();
  inner.setPointerCapture(e.pointerId);
  drag = { corner, rect, start: { ...image.crop }, px: e.clientX, py: e.clientY, crop: { ...image.crop } };
  const move = (ev) => {
    if (!drag) return;
    const dx = (ev.clientX - drag.px) / rect.width;
    const dy = (ev.clientY - drag.py) / rect.height;
    drag.crop = drag.corner ? resized(drag.start, drag.corner, dx, dy, image) : moved(drag.start, dx, dy);
    placeBox(drag.crop);
    const cellThumb = cells.nodes.get(activeId)?.querySelector('.crop-thumb');
    if (cellThumb) fitThumb(cellThumb, image, drag.crop);
  };
  const up = () => {
    inner.removeEventListener('pointermove', move);
    inner.removeEventListener('pointerup', up);
    inner.removeEventListener('pointercancel', up);
    if (!drag) return;
    const changed = Math.abs(drag.crop.x - drag.start.x) + Math.abs(drag.crop.y - drag.start.y) + Math.abs(drag.crop.w - drag.start.w) > 1e-4;
    if (changed) saveCrop(drag.crop, image.id);
    drag = null;
  };
  inner.addEventListener('pointermove', move);
  inner.addEventListener('pointerup', up);
  inner.addEventListener('pointercancel', up);
}

function moved(c, dx, dy) {
  return { ...c, x: Math.min(Math.max(c.x + dx, 0), 1 - c.w), y: Math.min(Math.max(c.y + dy, 0), 1 - c.h) };
}

function resized(c, corner, dx, dy, image) {
  // Keep the opposite corner fixed and the aspect ratio locked.
  const a = (c.tw / c.th) * image.height / image.width; // w_norm / h_norm
  const right = c.x + c.w, bottom = c.y + c.h;
  const west = corner.includes('w'), north = corner.includes('n');
  let w = Math.max(c.w + (west ? -dx : dx), (c.h + (north ? -dy : dy)) * a);
  const anchorX = west ? right : c.x, anchorY = north ? bottom : c.y;
  const maxW = west ? anchorX : 1 - anchorX;
  const maxH = north ? anchorY : 1 - anchorY;
  const minW = Math.max(64 / image.width, 0.04);
  w = Math.min(Math.max(minW, w), maxW, maxH * a);
  const hgt = w / a;
  return { ...c, w, h: hgt, x: west ? anchorX - w : anchorX, y: north ? anchorY - hgt : anchorY };
}

function zoomed(c, factor, image) {
  const a = (c.tw / c.th) * image.height / image.width;
  const w = Math.min(Math.max(c.w * factor, 64 / image.width, 0.04), 1, a);
  const hgt = w / a;
  const cx = c.x + c.w / 2, cy = c.y + c.h / 2;
  return { ...c, w, h: hgt, x: Math.min(Math.max(cx - w / 2, 0), 1 - w), y: Math.min(Math.max(cy - hgt / 2, 0), 1 - hgt) };
}

let wheelEdit = null;
const commitWheel = debounce(() => {
  const edit = wheelEdit;
  wheelEdit = null;
  if (edit) return saveCrop(edit.crop, edit.id, edit.pid);
  return cropWrite;
}, 350);
function onWheel(e) {
  if (!current()?.crop || drag || e.ctrlKey) return;
  e.preventDefault();
  adjustZoom(e.deltaY > 0 ? 1.06 : 1 / 1.06);
}
function adjustZoom(factor) {
  const image = current();
  if (!image?.crop) return;
  if (wheelEdit && wheelEdit.id !== image.id) commitWheel.flush();
  const crop = zoomed(wheelEdit?.crop || image.crop, factor, image);
  wheelEdit = { pid: state.pid, id: image.id, crop };
  placeBox(crop);
  commitWheel();
}

function saveCrop(crop, id = activeId, pid = state.pid) {
  cropWrite = cropWrite.then(() => persistCrop(crop, id, pid));
  return cropWrite;
}

const persistCrop = guard(async (crop, id, pid) => {
  const data = await api(`/api/projects/${pid}/images/${id}`, { method: 'PATCH',
    body: { crop: { x: crop.x, y: crop.y, w: crop.w, h: crop.h, aspect: crop.aspect } } });
  if (!wheelEdit && !drag && root && pid === state.pid && id === activeId) { detail = data; placeBox(data.crop); renderSide(); }
});

const resetCrop = guard(async () => {
  const image = current();
  const pid = state.pid;
  if (!image) return;
  await commitWheel.flush();
  await api(`/api/projects/${pid}/frame`, { method: 'POST', body: { ids: [image.id], reset: true } });
});

const setAspect = guard(async (aspect) => {
  const image = current();
  if (!image?.crop) return;
  const c = wheelEdit?.crop || image.crop;
  wheelEdit = null;
  // Same area and centre in source pixels, new shape; the server clamps it.
  const area = c.w * image.width * c.h * image.height;
  const r = ratio(aspect);
  const pw = Math.sqrt(area * r), ph = Math.sqrt(area / r);
  const w = pw / image.width, hgt = ph / image.height;
  await saveCrop({ ...c, aspect, w, h: hgt, x: c.x + c.w / 2 - w / 2, y: c.y + c.h / 2 - hgt / 2 });
});

const toggleInclude = guard(async () => {
  const image = current();
  if (!image) return;
  const data = await api(`/api/projects/${state.pid}/images/${image.id}`, { method: 'PATCH', body: { included: !image.included } });
  if (root && image.id === activeId) { detail = data; renderSide(); }
});

const resetAll = guard(async () => {
  if (!await confirmDialog('Re-frame every photo automatically? Crops you adjusted by hand will be replaced.', { ok: 'Reset all crops', danger: true })) return;
  await api(`/api/projects/${state.pid}/frame`, { method: 'POST', body: { reset: true } });
  toast('All photos re-framed.', 'ok');
});

const setResolution = guard(async (resolution) => {
  const pid = state.pid;
  await commitWheel.flush();
  const project = await api(`/api/projects/${pid}`, { method: 'PATCH', body: { config: { resolution } } });
  if (pid !== state.pid) return;
  state.project = project;
  toast(`Training resolution set to ${resolution}px.`, 'ok');
});

async function showRender() {
  await commitWheel.flush();
  if (!root) return;
  const image = current();
  if (!image?.crop) return;
  const img = h('img', { src: `/api/projects/${state.pid}/images/${image.id}/render?t=${Date.now()}`, alt: 'Training image',
    style: { maxWidth: '100%', maxHeight: '70vh', display: 'block', margin: '0 auto', borderRadius: '8px' } });
  modal({ title: `Training image · ${image.crop.tw}×${image.crop.th}`, wide: true,
    body: h('div', { class: 'stack' }, img, h('p', { class: 'small muted' }, 'Rendered from the original at full quality — exactly what the export will contain.')) });
}

// --- events -----------------------------------------------------------------------

const refreshAll = debounce(() => {
  if (!root) return;
  items = list();
  if (!items.some(i => i.id === activeId)) activeId = items[0]?.id ?? null;
  renderStrip();
  if (!detail || detail.id !== activeId) {
    drag = null;
    commitWheel.flush();
    loadDetail();
    return;
  }
  // A snapshot after a concurrent import must not break pointer capture.
  const index = items.findIndex(i => i.id === activeId);
  stage.querySelector('.prev').disabled = index <= 0;
  stage.querySelector('.next').disabled = index >= items.length - 1;
  stage.querySelector('.stage-label').textContent = `${index + 1} / ${items.length} · ${detail.filename}`;
  if (!drag && !wheelEdit) {
    detail = state.byId.get(activeId);
    placeBox(detail.crop);
    renderSide();
  }
}, 60);

function onEvent(type, payload) {
  if (!root) return;
  if (type === 'refresh') refreshAll();
  else if (type === 'images') {
    let structural = false;
    for (const row of payload) {
      if (state.reviewIds && !state.reviewIds.has(row.id)) continue;
      const el = cells.nodes.get(row.id);
      const visible = showAll || row.included;
      if (el && visible) cells.update(row);
      else if (el !== undefined || visible) structural = true;
      if (row.id === activeId && !drag && !wheelEdit) {
        if (detail) {
          detail = { ...detail, ...row };
          placeBox(row.crop);
          renderSide();
        }
      }
    }
    if (structural) refreshAll();
  }
}

export default { mount, onEvent };
