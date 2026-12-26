import { api, clear, confirmDialog, cropView, debounce, guard, h, icon, modal, photoList, plural, progressBar, toast } from '../lib.js';
import { projectTasks, reviewImages, state } from '../state.js';

const FILTERS = [
  { id: 'all', label: 'All', test: () => true },
  { id: 'missing', label: 'Missing', test: i => !i.caption },
  { id: 'unreviewed', label: 'Not reviewed', test: i => i.caption && !i.reviewed },
  { id: 'edited', label: 'Edited', test: i => i.caption_status === 'edited' },
];

let root, configEl, listEl, rowsEl, cards, filter = 'all', previewEl, runEl, previewResults = null, previewTaskId = null;

const images = () => reviewImages().filter(i => i.included);
const options = () => state.project.config.caption;

function mount(container) {
  root = container;
  filter = 'all';
  cards = photoList(root, card, fillCard);
  previewResults = null;
  previewTaskId = null;
  configEl = h('aside', { class: 'caption-config' });
  rowsEl = h('div', { class: 'caption-list' });
  listEl = h('div', { class: 'caption-list' }, toolbar(), rowsEl, h('p', { class: 'muted empty-inline' }, 'Nothing here.'));
  clear(root,
    h('div', { class: 'view-head' },
      h('div', null, h('h1', null, 'Caption the dataset'),
        h('p', { class: 'muted' }, 'Describe the angle, setting and light. Leave the object’s defining details to the trigger word.'))),
    h('div', { class: 'caption-layout' }, configEl, listEl),
    h('div', { class: 'empty' }, h('p', null, 'No photos in the dataset yet.'), h('a', { class: 'btn', href: `#/p/${state.pid}/import` }, 'Import photos')));
  renderConfig();
  renderList();
  return () => {
    const active = listEl.querySelector('textarea:focus');
    active?.blur();
    cards.disconnect();
    root = configEl = listEl = rowsEl = cards = previewEl = runEl = null;
    return Promise.allSettled([flushOptions.flush(), ...writes.values()]);
  };
}

// --- configuration panel -------------------------------------------------------

let pendingGuidance = null;
let guidanceSaved = Promise.resolve();
const flushOptions = debounce(() => {
  const edit = pendingGuidance;
  pendingGuidance = null;
  if (edit) {
    guidanceSaved = guidanceSaved.catch(() => {}).then(() => api(`/api/projects/${edit.pid}`, {
      method: 'PATCH', body: { config: { caption: { guidance: edit.guidance } } },
    }));
    guidanceSaved.catch(error => toast(error.message, 'error'));
  }
  return guidanceSaved;
}, 450);

function setGuidance(guidance) {
  options().guidance = guidance;
  pendingGuidance = { pid: state.pid, guidance };
  flushOptions();
}

let readiness = '';
function readinessKey() {
  const cap = state.system.caption, worker = state.worker || {};
  return `${cap.ready}|${cap.backend}|${cap.problem}|${worker.state}|${worker.quantization}`;
}

const captionLabel = missing => missing ? `Caption ${plural(missing, 'photo')}` : 'All photos captioned';

function renderConfig() {
  if (!configEl || !root) return;
  readiness = readinessKey();
  const sys = state.system;
  const cap = sys.caption;
  const worker = state.worker || {};
  const task = projectTasks('caption')[0];
  const missing = images().filter(i => !i.caption).length;
  runEl = h('div', { class: 'stack-sm' });
  previewEl = h('div', { class: 'preview-results' });
  const modelName = cap.backend === 'openai' ? (sys.settings.openai_model || 'server default') : (sys.settings.caption_model || '').split('/').pop();
  const sidecars = h('input', { type: 'file', accept: '.txt', multiple: true, hidden: true,
    onchange: () => { importSidecars([...sidecars.files]); sidecars.value = ''; } });
  clear(configEl,
    h('div', { class: 'panel stack' },
      h('div', { class: 'field' }, h('span', { class: 'field-label' }, 'Trigger and object type'),
        h('code', null, `${state.project.trigger} ${state.project.class_word}`)),
      h('p', { class: 'small muted' }, 'Use both in each caption. Press Ctrl or ⌘ + Enter to review and move to the next photo.')),
    missing ? h('div', { class: 'panel stack-sm' },
      h('strong', null, 'Write by hand'),
      h('p', { class: 'small muted' }, 'Start with the trigger and object type, or match .txt files by filename. Existing captions stay as they are.'),
      h('button', { class: `btn ${cap.ready ? '' : 'primary'}`, disabled: !!task, onclick: starterCaptions }, 'Fill blank captions'), sidecars,
      h('button', { class: 'btn', disabled: !!task, onclick: () => sidecars.click() }, icon('text'), 'Import .txt captions')) : null,
    cap.ready ? [
      h('div', { class: 'panel model-card' }, h('span', { class: 'dot ok' }),
        h('div', { class: 'grow' }, h('strong', null, modelName),
          h('small', { class: 'muted' }, cap.backend === 'openai' ? 'Vision server' : `Local · ${worker.state || 'idle'}`)),
        h('a', { class: 'btn sm ghost', href: '#/settings/captions' }, 'Change')),
      h('div', { class: 'panel stack' },
      h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Product caption instructions'),
        h('textarea', { rows: 3, placeholder: 'e.g. Mention which side is visible and the direction of the light.',
          value: options().guidance, oninput: (e) => setGuidance(e.target.value) }))),
    !state.reviewIds && h('div', { class: 'panel stack' },
      runEl,
      h('div', { class: 'caption-actions' },
        h('button', { class: 'btn primary', disabled: !!task || !missing || !cap.ready, onclick: () => run('missing') },
          icon('sparkle'), captionLabel(missing)),
        h('button', { class: 'btn sm', disabled: !!task || !cap.ready, onclick: preview, title: 'Try the current settings on 3 photos without saving' }, icon('eye'), 'Preview on 3'),
        h('button', { class: 'btn sm', disabled: !!task || !cap.ready, onclick: () => run('all') }, icon('refresh'), 'Recaption all')),
      previewEl)] : h('a', { class: 'btn', href: '#/settings/captions' }, icon('sparkle'), 'Set up auto-captioning'),
    !state.reviewIds && h('details', { class: 'panel disclosure' }, h('summary', null, 'Find & replace in all captions'),
      findReplace()));
  renderRun();
  renderPreview();
}

function renderRun() {
  if (!runEl) return;
  const task = projectTasks('caption')[0];
  if (!task) { clear(runEl); return; }
  clear(runEl,
    h('div', { class: 'row between' }, h('strong', null, task.label), h('button', { class: 'link-btn', onclick: guard(() => api(`/api/tasks/${task.id}/cancel`, { method: 'POST' })) }, 'Stop')),
    progressBar(task.progress, task.total), h('small', { class: 'muted' }, task.message));
}

function renderPreview() {
  if (!previewEl) return;
  if (!previewResults) { clear(previewEl); return; }
  clear(previewEl, h('div', { class: 'row between' }, h('h3', null, 'Preview'), h('button', { class: 'link-btn', onclick: () => { previewResults = null; renderPreview(); } }, 'Dismiss')),
    Object.entries(previewResults).map(([id, result]) => {
      const image = state.byId.get(id);
      const thumb = h('div', { class: 'crop-thumb' });
      if (image) cropView(thumb, state.pid, image);
      return h('div', { class: 'preview-item' }, thumb, h('div', null, result.error ? h('span', { class: 'bad-text' }, result.error) : result.caption,
        result.caption ? h('div', null, h('button', { class: 'link-btn small', onclick: guard(async () => {
          await api(`/api/projects/${state.pid}/images/${id}`, { method: 'PATCH', body: { caption: result.caption } });
          toast('Caption saved.', 'ok');
        }) }, 'Use this caption')) : null));
    }));
}

function findReplace() {
  const find = h('input', { placeholder: 'Find', 'aria-label': 'Find' });
  const replace = h('input', { placeholder: 'Replace with', 'aria-label': 'Replace with' });
  return h('div', { class: 'find-bar' }, find, replace,
    h('button', { class: 'btn sm', onclick: guard(async () => {
      if (!find.value) return;
      const matches = images().filter(i => i.caption.includes(find.value));
      if (!matches.length) return toast('No matching captions.');
      if (!await confirmDialog(`Replace “${find.value}” in ${plural(matches.length, 'caption')}? Each changed caption will need review.`,
        { ok: 'Replace', title: 'Replace text?' })) return;
      const result = await api(`/api/projects/${state.pid}/captions/bulk`, { method: 'POST',
        body: { find: find.value, replace: replace.value } });
      toast(`Changed ${plural(result.changed, 'caption')}.`, 'ok');
    }) }, 'Replace'));
}

// Only read user-selected text files with a unique photo match. Never
// upload unrelated files from a folder or guess between duplicate names.
const importSidecars = guard(async (files) => {
  const pid = state.pid;
  const byStem = (items, name) => {
    const map = new Map();
    for (const item of items) {
      const stem = name(item).split(/[\\/]/).pop().replace(/\.[^.]+$/, '').normalize().toLowerCase();
      map.set(stem, map.has(stem) ? null : item);
    }
    return map;
  };
  const photos = byStem(state.images, i => i.filename);
  const captions = {};
  const decoder = new TextDecoder('utf-8', { fatal: true });
  for (const [stem, file] of byStem(files, f => f.name)) {
    const photo = photos.get(stem);
    if (state.reviewIds && !state.reviewIds.has(photo?.id)) continue;
    if (!file || !/\.txt$/i.test(file.name) || !photo?.included || photo.caption || file.size > 16000) continue;
    try {
      const text = decoder.decode(await file.arrayBuffer()).trim();
      if (text.length && text.length <= 4000 && !text.includes('\0')) captions[photo.id] = text;
    } catch { /* unreadable file counted below */ }
  }
  if (pid !== state.pid || !root) return;
  const count = Object.keys(captions).length;
  if (!count) return toast('No matches. Choose UTF-8 .txt files named like blank photos, e.g. front.txt for front.jpg.', 'warn');
  if (!await confirmDialog(`Fill ${plural(count, 'blank caption')}? ${files.length - count} files skipped (unmatched, duplicate, already captioned or unreadable).`,
    { title: 'Import captions', ok: 'Import' })) return;
  const result = await api(`/api/projects/${pid}/captions/sidecars`, { method: 'POST', body: { captions } });
  toast(`Imported ${plural(result.changed, 'caption')}.`, 'ok');
});

const starterCaptions = guard(async () => {
  const pid = state.pid;
  await Promise.all(writes.values());
  if (state.pid !== pid || !root) return;
  const result = await api(`/api/projects/${pid}/captions/starter`, { method: 'POST',
    body: state.reviewIds ? { ids: [...state.reviewIds] } : undefined });
  if (state.pid !== pid || !root) return;
  filter = 'all';
  renderList();
  renderConfig();
  toast(`Started ${plural(result.changed, 'caption')}. Add details for each photo before training.`, 'ok');
});

const run = guard(async (scope) => {
  if (scope === 'all' && images().some(i => i.caption_status === 'edited')) {
    if (!await confirmDialog('Recaption every photo? Captions you edited by hand will be replaced.', { ok: 'Recaption all' })) return;
  }
  await flushOptions.flush();
  await api(`/api/projects/${state.pid}/captions/run`, { method: 'POST', body: { scope } });
  renderConfig();
});

const preview = guard(async () => {
  const pool = images();
  // Spread the sample across the set rather than the first three photos.
  const ids = [0, Math.floor(pool.length / 2), pool.length - 1].map(i => pool[i]?.id).filter((v, i, a) => v && a.indexOf(v) === i);
  await flushOptions.flush();
  const task = await api(`/api/projects/${state.pid}/captions/run`, { method: 'POST', body: { ids, preview: true } });
  previewTaskId = task.id;
  const completed = state.tasks.get(task.id);
  if (completed?.status === 'completed') {
    previewResults = completed.result?.results || null;
    previewTaskId = null;
  }
  renderConfig();
});

// --- caption list -----------------------------------------------------------------

function toolbar() {
  return h('div', { class: 'row between' },
    h('div', { class: 'chips' }, FILTERS.map(f => h('button', { class: 'chip', onclick: () => { filter = f.id; renderList(); } },
      f.label, h('span', { class: 'chip-count' })))),
    h('div', { class: 'row' }, h('span', { class: 'small muted' }),
      h('button', { class: 'btn sm ghost', onclick: guard(async () => {
        const ids = images().filter(i => i.caption && !i.reviewed).map(i => i.id);
        await api(`/api/projects/${state.pid}/bulk`, { method: 'POST', body: { ids, action: 'review' } });
      }) }, icon('check'), 'Mark all reviewed')));
}

function renderList() {
  if (!root || !listEl) return;
  const all = images();
  const test = FILTERS.find(f => f.id === filter).test;
  listEl.parentElement.hidden = !all.length;
  listEl.parentElement.nextElementSibling.hidden = !!all.length;
  const editing = document.activeElement.closest('.caption-card')?.dataset.id;
  const matches = all.filter(i => test(i) || i.id === editing);
  cards.sync(rowsEl, matches);
  rowsEl.hidden = !matches.length;
  rowsEl.nextElementSibling.hidden = !!matches.length;
  renderCounts(all);
}

function renderCounts(all = images()) {
  let missing = 0, reviewed = 0, unreviewed = 0, edited = 0;
  for (const image of all) {
    if (!image.caption) missing++;
    if (image.reviewed) reviewed++;
    else if (image.caption) unreviewed++;
    if (image.caption_status === 'edited') edited++;
  }
  const counts = { all: all.length, missing, unreviewed, edited };
  const chips = listEl.firstChild.querySelectorAll('.chip');
  FILTERS.forEach(({ id }, i) => {
    chips[i].classList.toggle('on', filter === id);
    const count = chips[i].lastChild;
    if (count.textContent !== String(counts[id])) count.textContent = counts[id];
  });
  const summary = listEl.firstChild.querySelector('.small.muted');
  const text = `${reviewed}/${all.length} reviewed`;
  if (summary.textContent !== text) summary.textContent = text;
  listEl.firstChild.querySelector('.btn').disabled = !unreviewed;
  const action = configEl.querySelector('.caption-actions .primary');
  if (action) {
    const label = captionLabel(missing);
    if (action.lastChild.textContent !== label) action.lastChild.textContent = label;
    action.disabled = !missing || !!projectTasks('caption').length;
  }
}

function card(image) {
  const el = h('article', { class: 'caption-card', dataset: { id: image.id }, tabindex: 0,
    onfocus: () => { cards.show(el); el.querySelector('textarea')?.focus(); },
    onfocusout: e => {
      // Keep a card that left the current filter until focus moves outside it.
      if (filter === 'all' || el.contains(e.relatedTarget)) return;
      queueMicrotask(() => {
        if (root && el.isConnected && !el.contains(document.activeElement)) renderList();
      });
    } });
  return el;
}

function fitBox(thumb, image) {
  cropView(thumb, state.pid, image);
  if (image.crop) thumb.style.setProperty('--ar', image.crop.tw / image.crop.th);
}

const writes = new Map();
const updates = new WeakMap();
function fillCard(el, image) {
  if (updates.has(el)) return updates.get(el)(image);
  el.removeAttribute('tabindex');
  const thumb = h('div', { class: 'crop-thumb', title: image.filename });
  const path = `/api/projects/${state.pid}/images/${image.id}`;
  let requested = image.caption;
  const status = h('span', { role: 'status' });
  const save = debounce((caption, reviewed) => {
    if (caption === requested && reviewed === undefined) return writes.get(path);
    requested = caption;
    status.textContent = 'Saving…';
    const write = Promise.resolve(writes.get(path)).then(async () => {
      const data = await api(path, { method: 'PATCH', body: { caption, reviewed } });
      if (writes.get(path) !== write) return;
      status.textContent = 'Saved';
      requested = data.caption;
      if (document.activeElement !== text && text.value === caption && text.value !== data.caption) {
        text.value = data.caption;
        count.textContent = words(text.value);
      }
    }).catch(error => {
      requested = null;
      status.textContent = 'Unsaved';
      toast(error.message, 'error');
    }).finally(() => { if (writes.get(path) === write) writes.delete(path); });
    writes.set(path, write);
    return write;
  }, 500);
  const text = h('textarea', { value: image.caption, rows: 3, maxlength: 4000, class: image.caption ? '' : 'blank', 'aria-label': `Caption for ${image.filename}`,
    placeholder: 'No caption yet — write one or let the captioner fill it.',
    oninput: (e) => { status.textContent = 'Editing'; save(e.target.value); count.textContent = words(e.target.value); },
    onblur: e => save.flush(e.target.value),
    onkeydown: async (e) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        if (!e.target.value.trim()) return;
        cards.show(el.nextElementSibling);
        const next = el.nextElementSibling?.querySelector('textarea');
        await save.flush(e.target.value, true);
        next?.focus();
      }
    } });
  const count = h('span', null, words(image.caption));
  const reviewed = h('input', { type: 'checkbox', checked: image.reviewed, onchange: guard(async (e) => {
    await save.flush(text.value, e.target.checked);
  }) });
  const badge = h('span', { class: 'badge soft' });
  const dims = h('span');
  clear(el, h('button', { class: 'caption-thumb-wrap', title: 'Inspect ' + image.filename,
    'aria-label': 'Inspect ' + image.filename, onclick: () => modal({ title: image.filename, wide: true,
      body: h('img', { class: 'inspect', src: path + '/render', alt: image.filename }) }) }, thumb),
    h('div', { class: 'caption-body' }, text,
      h('div', { class: 'caption-meta' },
        badge, count, status, dims,
        h('span', { class: 'spacer' }),
        state.system.caption.ready && h('button', { class: 'btn sm ghost', title: 'Regenerate this caption (optionally with an extra instruction)', onclick: () => regenerate(image) }, icon('refresh'), 'Redo'),
        h('label', { class: 'check small' }, reviewed, 'Reviewed'))));
  // Update metadata in place, keeping focus, selection and unsaved drafts.
  let cropKey, captionStatus;
  const update = row => {
    // Focus alone does not imply a local edit. A completed caption must
    // reach an untouched field before blur or Review can save its old value.
    if (text.value === requested && !writes.has(path) && text.value !== row.caption) {
      text.value = requested = row.caption;
      count.textContent = words(row.caption);
      status.textContent = '';
      el.classList.add('flash');
    }
    text.classList.toggle('blank', !row.caption);
    reviewed.checked = row.reviewed;
    el.classList.toggle('reviewed', row.reviewed);
    el.classList.remove('busy');
    if (captionStatus !== row.caption_status) {
      captionStatus = row.caption_status;
      badge.hidden = !['auto', 'edited'].includes(captionStatus);
      clear(badge, captionStatus === 'auto' ? icon('sparkle', 'sm') : null, captionStatus);
    }
    const key = JSON.stringify(row.crop);
    if (key !== cropKey) {
      cropKey = key;
      fitBox(thumb, row);
      dims.textContent = row.crop ? `${row.crop.tw}×${row.crop.th}` : '';
    }
  };
  el.addEventListener('animationend', () => el.classList.remove('flash'));
  updates.set(el, update);
  update(image);
}

function words(text) { const n = (text || '').trim() ? text.trim().split(/\s+/).length : 0; return n ? `${n} words` : ''; }

function regenerate(image) {
  const extra = h('input', { placeholder: 'Optional, e.g. “mention the open trunk”' });
  modal({ title: 'Regenerate caption', body: h('div', { class: 'stack' }, h('p', { class: 'muted' }, 'Uses your current caption settings, plus an optional note for this photo only.'), extra),
    actions: [{ label: 'Cancel', kind: 'ghost' }, { label: 'Regenerate', kind: 'primary', onClick: async () => {
      try {
        await flushOptions.flush();
        await api(`/api/projects/${state.pid}/captions/run`, { method: 'POST', body: { ids: [image.id], extra: extra.value } });
        cards?.nodes.get(image.id)?.classList.add('busy');
      } catch (error) { toast(error.message, 'error'); return false; }
    } }] });
  setTimeout(() => extra.focus(), 30);
}

// --- events -------------------------------------------------------------------------

function onEvent(type, payload) {
  if (!root) return;
  if (type === 'images') {
    const test = FILTERS.find(f => f.id === filter).test;
    let structural = false;
    for (const row of payload) {
      if (state.reviewIds && !state.reviewIds.has(row.id)) continue;
      const el = cards.nodes.get(row.id);
      const visible = row.included && (test(row) || el?.contains(document.activeElement));
      if (!!el !== !!visible) { structural = true; break; }
      if (el) cards.update(row);
    }
    if (structural) renderList(); else renderCounts();
    if (!projectTasks('caption').length && !configEl.contains(document.activeElement)
        && !!configEl.querySelector('input[type=file]') !== images().some(i => !i.caption)) renderConfig();
  } else if (type === 'project-meta') {
    renderConfig();
  } else if (type === 'refresh') {
    renderList();
    if (!configEl.contains(document.activeElement)) renderConfig();
  } else if (type === 'task' && payload.kind === 'caption' && payload.project_id === state.pid) {
    if (payload.id === previewTaskId && payload.status === 'completed') {
      previewResults = payload.result?.results || null;
      previewTaskId = null;
    }
    if (payload.status === 'failed') toast(payload.error, 'error');
    if (['completed', 'failed', 'cancelled'].includes(payload.status)) { renderConfig(); for (const el of cards.nodes.values()) el.classList.remove('busy'); }
    else renderRun();
  } else if (type === 'worker' || type === 'system') {
    if (readinessKey() !== readiness && !configEl?.contains(document.activeElement)) renderConfig();
  }
}

export default { mount, onEvent };
