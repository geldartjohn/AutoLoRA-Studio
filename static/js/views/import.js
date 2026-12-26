import { api, bytes, clear, confirmDialog, guard, h, icon, imageUrl, lazyImg, modal, photoList, plural, progressBar, toast } from '../lib.js';
import { on, projectTasks, reloadProject, reviewImages, state } from '../state.js';

const IMAGE_RE = /\.(jpe?g|jfif|png|webp|bmp|tiff?|gif|avif|heic|heif)$/i;
const FILTERS = [
  { id: 'all', label: 'All', test: () => true },
  { id: 'in', label: 'In dataset', test: i => i.included },
  { id: 'out', label: 'Excluded', test: i => !i.included },
  { id: 'issues', label: 'Quality issues', test: i => i.flags.length > 0 },
  { id: 'dupes', label: 'Near-duplicates', test: i => !!i.duplicate_of },
];

let root, grid, statsEl, selectionBar, uploadEl, issuesEl, filterEl;
let filter = 'all';
let selected = new Set();
let lastClicked = null;
let tiles;
const uploads = new Map();
const skippedFiles = new Map();

// Folder imports may finish while a different step is open.
on((type, payload) => {
  if (type === 'project-deleted') skippedFiles.delete(payload);
  if (type === 'task' && payload.kind === 'import' && payload.status === 'completed' && payload.result) {
    reportImport(payload.project_id, payload.result);
  }
});

function mount(container) {
  const pid = state.pid;
  root = container;
  filter = 'all';
  lastClicked = null;
  selected = new Set();
  tiles = photoList(root, tile, fillTile);
  const fileInput = h('input', { type: 'file', multiple: true, accept: 'image/*,.heic,.heif,.avif', hidden: true,
    onchange: () => { uploadFiles(pid, [...fileInput.files]); fileInput.value = ''; } });
  const folderInput = h('input', { type: 'file', multiple: true, hidden: true, webkitdirectory: true,
    onchange: () => { uploadFiles(pid, [...folderInput.files]); folderInput.value = ''; } });
  folderInput.setAttribute('webkitdirectory', '');
  statsEl = h('div', { class: 'stats' });
  filterEl = h('div', { class: 'chips' });
  selectionBar = h('div', { class: 'selection-bar', hidden: true });
  uploadEl = h('div', { class: 'upload-status', hidden: true });
  issuesEl = h('div', { class: 'upload-status', hidden: true, role: 'status' });
  grid = h('div', { class: 'grid tiles', role: 'group', 'aria-label': 'Select photos' });
  const drop = h('div', { class: 'dropzone' },
    icon('upload', 'xl'),
    h('div', null, h('strong', null, 'Drop photos or folders here'),
      h('p', { class: 'muted' }, 'Choose multiple photos at once or add a whole folder. AutoLoRA keeps local copies and skips exact duplicates.'),
      h('p', { class: 'muted small' }, 'JPEG, PNG, WebP, AVIF, HEIC')),
    h('div', { class: 'row' },
      h('button', { class: 'btn primary', onclick: () => fileInput.click() }, icon('plus'), 'Choose photos'),
      h('button', { class: 'btn', onclick: () => folderInput.click() }, icon('folder'), 'Choose folder'),
      h('button', { class: 'btn ghost', onclick: diskDialog, title: 'Read a folder directly from this computer — no upload' }, icon('folder'), 'Browse disk…')));
  clear(root,
    h('div', { class: 'view-head' },
      h('div', null, h('h1', null, 'Import photos'),
        h('p', { class: 'muted' }, 'Start with 15–40 clear photos of the same product. Vary the angles, backgrounds and lighting.'),
        h('p', { class: 'muted' }, state.project.class_word.toLowerCase() === 'car'
          ? 'For a car, include the front, rear, both sides and three-quarter views. Add a few close-ups of distinctive details.'
          : 'Show the whole product in most shots. Add a few close-ups of distinctive details.')),
      fileInput, folderInput),
    drop, uploadEl, issuesEl,
    h('div', { class: 'toolbar' }, statsEl, filterEl), selectionBar, grid);
  // Whole-view drag & drop.
  const enter = (e) => { if ([...e.dataTransfer.types].includes('Files')) { e.preventDefault(); drop.classList.add('over'); } };
  const leave = (e) => { if (!root.contains(e.relatedTarget)) drop.classList.remove('over'); };
  const dropped = guard(async (e) => {
    e.preventDefault();
    drop.classList.remove('over');
    const skipped = [];
    const files = await filesFromDrop(e.dataTransfer, skipped);
    await uploadFiles(pid, files, skipped);
  });
  root.addEventListener('dragover', enter);
  root.addEventListener('dragleave', leave);
  root.addEventListener('drop', dropped);
  const keys = (e) => {
    if (e.target.closest?.('input, textarea, select, dialog')) return;
    if (e.key === 'Escape') { selected.clear(); syncSelection(); }
    if ((e.key === 'a' || e.key === 'A') && (e.ctrlKey || e.metaKey)) { e.preventDefault(); visible().forEach(i => selected.add(i.id)); syncSelection(); }
    if (e.key === 'Delete' && selected.size) bulk('delete');
  };
  document.addEventListener('keydown', keys);
  render();
  renderUpload();
  renderIssues();
  return () => {
    container.removeEventListener('dragover', enter);
    container.removeEventListener('dragleave', leave);
    container.removeEventListener('drop', dropped);
    document.removeEventListener('keydown', keys);
    tiles.disconnect();
    root = grid = uploadEl = issuesEl = statsEl = filterEl = selectionBar = null;
  };
}

function visible() {
  const test = FILTERS.find(f => f.id === filter).test;
  return reviewImages().filter(test);
}

function render() {
  renderChips();
  renderStats();
  root.querySelector('.dropzone').classList.toggle('compact', state.images.length > 0);
  tiles.sync(grid, visible());
  for (const id of selected) if (!tiles.nodes.has(id)) selected.delete(id);
  if (!tiles.nodes.has(lastClicked)) lastClicked = null;
  syncEmpty();
  syncSelection();
}

function syncEmpty() {
  const empty = grid.lastElementChild?.classList.contains('empty-inline') && grid.lastElementChild;
  if (tiles.nodes.size || !state.images.length) {
    if (empty) empty.remove();
  } else if (!empty) grid.append(h('p', { class: 'muted empty-inline' }, 'Nothing matches this filter.'));
}

function renderChips() {
  const all = reviewImages();
  clear(filterEl, FILTERS.map(f => {
    const count = all.filter(f.test).length;
    if (f.id !== 'all' && (!count || count === all.length) && filter !== f.id) return null;
    return h('button', { class: `chip ${filter === f.id ? 'on' : ''}`, 'aria-pressed': String(filter === f.id), onclick: () => { filter = f.id; selected.clear(); lastClicked = null; render(); } },
      f.label, h('span', { class: 'chip-count' }, count));
  }));
}

function tile(image) {
  const id = image.id;
  return h('button', { class: `tile${selected.has(id) ? ' selected' : ''}`, dataset: { id }, title: image.filename,
    'aria-pressed': String(selected.has(id)), onclick: (e) => toggleSelect(id, e) });
}

function fillTile(el, image) {
  // File metadata and the thumbnail never change for an existing image ID.
  if (!el.firstChild) {
    const flags = image.flags.map(f => ({ blurry: 'Soft', dark: 'Dark', overexposed: 'Bright', low_contrast: 'Flat' }[f])).filter(Boolean);
    el.append(lazyImg(imageUrl(state.pid, image), image.filename),
      h('span', { class: 'tile-check' }, icon('check')),
      h('div', { class: 'tile-badges' }),
      h('div', { class: 'tile-foot' },
        h('span', { class: 'tile-meta', title: `${image.width}×${image.height}` }, `${image.width}×${image.height}`),
        h('span', { class: 'tile-meta' }, `${image.megapixels ?? ''} MP`),
        flags.length ? h('span', { class: 'tile-meta warn-text', title: flags.join(', ') }, icon('warn', 'sm'), flags[0]) : null));
  }
  const key = image.included + '/' + !!image.duplicate_of;
  if (el.dataset.badges === key) return;
  el.dataset.badges = key;
  el.classList.toggle('excluded', !image.included);
  clear(el.querySelector('.tile-badges'),
    !image.included ? h('span', { class: 'badge' }, 'Excluded') : null,
    image.duplicate_of ? h('span', { class: 'badge warn', title: 'Near-duplicate of another photo' }, 'Duplicate') : null);
}

function toggleSelect(id, event) {
  const ids = event.shiftKey ? visible().map(i => i.id) : null;
  if (event.shiftKey && lastClicked && ids.includes(lastClicked)) {
    const [a, b] = [ids.indexOf(lastClicked), ids.indexOf(id)].sort((x, y) => x - y);
    ids.slice(a, b + 1).forEach(i => selected.add(i));
  } else if (selected.has(id)) selected.delete(id);
  else selected.add(id);
  lastClicked = id;
  syncSelection(event.shiftKey ? null : id);
}

function syncSelection(changed = null) {
  for (const [id, el] of changed ? [[changed, tiles.nodes.get(changed)]] : tiles.nodes) {
    const active = selected.has(id);
    if (active === el.classList.contains('selected')) continue;
    el.classList.toggle('selected', active);
    el.setAttribute('aria-pressed', String(active));
  }
  selectionBar.hidden = selected.size === 0;
  if (!selected.size) return;
  clear(selectionBar,
    h('strong', null, `${selected.size} selected`),
    selected.size <= 2 ? h('button', { class: 'btn sm', onclick: inspect }, icon('eye'),
      selected.size === 2 ? 'Compare' : 'Inspect') : null,
    h('button', { class: 'btn sm', onclick: () => bulk('include') }, icon('eye'), 'Include'),
    h('button', { class: 'btn sm', onclick: () => bulk('exclude') }, icon('eyeoff'), 'Exclude'),
    h('button', { class: 'btn sm ghost', onclick: () => bulk('auto_include'), title: 'Include or exclude based on object matching' }, icon('undo'), 'Auto'),
    h('button', { class: 'btn sm danger ghost', onclick: () => bulk('delete') }, icon('trash'), 'Delete'),
    h('span', { class: 'spacer' }),
    h('button', { class: 'link-btn', onclick: () => { selected.clear(); syncSelection(); } }, 'Clear (Esc)'));
}

function inspect() {
  const photos = [...selected].map(id => state.byId.get(id)).filter(Boolean);
  if (photos.length === 1 && photos[0].duplicate_of) {
    const keeper = state.byId.get(photos[0].duplicate_of);
    if (keeper) photos.push(keeper);
  }
  const pid = state.pid;
  modal({ title: photos.length === 2 ? 'Compare photos' : 'Inspect photo', wide: true,
    body: h('div', { class: photos.length === 2 ? 'row-2' : 'stack' }, photos.map(image => {
      const button = h('button', { class: 'btn sm', onclick: guard(async () => {
        button.disabled = true;
        try {
          const result = await api(`/api/projects/${pid}/images/${image.id}`, {
            method: 'PATCH', body: { included: !kept },
          });
          kept = result.included;
          button.textContent = kept ? 'Exclude from dataset' : 'Include in dataset';
        } finally { button.disabled = false; }
      }) }, image.included ? 'Exclude from dataset' : 'Include in dataset');
      let kept = image.included;
      return h('div', { class: 'stack-sm compare-photo' },
        h('img', { src: imageUrl(pid, image, 'preview'), alt: image.filename }),
        h('strong', null, image.filename),
        h('p', { class: 'muted small' }, `${image.width} × ${image.height} · Sharpness ${image.sharpness ?? '—'}/100`),
        button);
    })),
  });
}

const bulk = guard(async (action) => {
  const pid = state.pid;
  const ids = [...selected];
  if (!ids.length) return;
  if (action === 'delete' && !await confirmDialog(`Remove ${plural(ids.length, 'photo')} from this project? The originals on your disk are not touched.`, { ok: 'Remove', danger: true })) return;
  await api(`/api/projects/${pid}/bulk`, { method: 'POST', body: { ids, action } });
  if (state.pid === pid && root) {
    selected.clear();
    syncSelection();
    if (action === 'delete') reloadProject();
  }
});

// --- uploads ---------------------------------------------------------------------

async function filesFromDrop(transfer, skipped) {
  const entries = [...transfer.items].map(item => item.webkitGetAsEntry?.()).filter(Boolean);
  if (!entries.length) return [...transfer.files];
  const files = [];
  const walk = async (entry) => {
    try {
      if (entry.name.startsWith('.')) return;
      if (entry.isFile) {
        if (IMAGE_RE.test(entry.name)) files.push(await new Promise((res, rej) => entry.file(res, rej)));
      } else if (entry.isDirectory) {
        const reader = entry.createReader();
        let batch;
        do {
          batch = await new Promise((res, rej) => reader.readEntries(res, rej));
          for (const child of batch) await walk(child);
        } while (batch.length);
      }
    } catch (error) {
      skipped.push({ filename: entry.fullPath || entry.name, error: error.message || 'Could not read this item.' });
    }
  };
  for (const entry of entries) await walk(entry);
  return files;
}

async function uploadFiles(pid, files, skipped = []) {
  files = files.filter(f => !(f.webkitRelativePath || f.name).split('/').some(part => part.startsWith('.'))
    && (IMAGE_RE.test(f.name) || f.type.startsWith('image/')));
  if (!files.length && !skipped.length) { toast('No supported images found.', 'warn'); return; }
  if (uploads.has(pid)) { toast('An upload is already running in this project. Wait for it to finish.', 'warn'); return; }
  // Batches of ≤6 files / ≤60 MB, three in flight: the server decodes and
  // processes them in parallel while the next batch streams in.
  const batches = [];
  let batch = [], size = 0;
  for (const file of files) {
    if (batch.length && (batch.length >= 6 || size + file.size > 60e6)) { batches.push(batch); batch = []; size = 0; }
    batch.push(file); size += file.size;
  }
  if (batch.length) batches.push(batch);
  const upload = { total: files.length, done: 0, bytes: files.reduce((n, f) => n + f.size, 0), imported: 0, duplicates: 0, skipped, started: performance.now() };
  uploads.set(pid, upload);
  renderUpload();
  let next = 0;
  const worker = async () => {
    while (next < batches.length) {
      const group = batches[next++];
      try {
        const form = new FormData();
        for (const file of group) form.append('files', file, file.webkitRelativePath || file.name);
        const result = await api(`/api/projects/${pid}/upload`, { method: 'POST', form });
        upload.imported += result.imported;
        upload.duplicates += result.duplicates;
        upload.skipped.push(...result.skipped);
      } catch (error) {
        upload.skipped.push(...group.map(f => ({ filename: f.name, error: error.message })));
      }
      upload.done += group.length;
      renderUpload();
    }
  };
  await Promise.all([worker(), worker(), worker()]);
  const seconds = (performance.now() - upload.started) / 1000;
  uploads.delete(pid);
  renderUpload();
  reportImport(pid, upload, seconds);
}

function reportImport(pid, result, seconds) {
  const { imported, duplicates, skipped } = result;
  if (skipped.length) skippedFiles.set(pid, skipped);
  else skippedFiles.delete(pid);
  if (state.pid === pid) renderIssues();
  const project = state.projects.find(p => p.id === pid);
  toast(`Imported ${plural(imported, 'photo')}` +
    (project && pid !== state.pid ? ` into ${project.name}` : '') +
    (seconds !== undefined ? ` in ${seconds.toFixed(1)} s` : '') +
    (duplicates ? ` · ${plural(duplicates, 'duplicate')} skipped` : '') +
    (skipped.length ? ` · ${skipped.length} unreadable` : ''), skipped.length ? 'warn' : 'ok');
}

function renderIssues() {
  if (!issuesEl) return;
  const pid = state.pid;
  const skipped = skippedFiles.get(pid);
  issuesEl.hidden = !skipped;
  if (!skipped) return;
  clear(issuesEl,
    h('div', { class: 'row between' },
      h('strong', { class: 'warn-text' }, `Could not import ${plural(skipped.length, 'file')}`),
      h('button', { class: 'link-btn', onclick: () => { skippedFiles.delete(pid); renderIssues(); } }, 'Dismiss')),
    skipped.some(f => /\.hei[cf]$/i.test(f.filename))
      ? h('p', { class: 'muted' }, 'For HEIC or HEIF photos, try exporting a JPEG copy from your phone or photo editor.') : null,
    h('div', { class: 'stack-sm small', style: { maxHeight: '180px', overflow: 'auto', overflowWrap: 'anywhere' } },
      skipped.map(f => h('div', null, h('strong', null, f.filename), ' · ',
        /^cannot identify image file/i.test(f.error) ? 'Unsupported or damaged image. Try a JPEG or PNG copy.' : f.error))));
}

function renderUpload() {
  if (!uploadEl) return;
  const upload = uploads.get(state.pid);
  const folderTask = projectTasks('import')[0];
  if (!upload && !folderTask) { uploadEl.hidden = true; return; }
  uploadEl.hidden = false;
  if (upload) {
    clear(uploadEl, h('div', { class: 'row between' },
      h('strong', null, `Uploading ${upload.done} / ${upload.total}`),
      h('span', { class: 'muted' }, `${bytes(upload.bytes)} · ${upload.imported} new · ${upload.duplicates} duplicates`)),
    progressBar(upload.done, upload.total, 'Upload'));
  } else {
    clear(uploadEl, h('div', { class: 'row between' }, h('strong', null, 'Importing from disk'), h('span', { class: 'muted' }, folderTask.message)),
      progressBar(folderTask.progress, folderTask.total, 'Import'));
  }
}

function diskDialog() {
  const pid = state.pid;
  const pathInput = h('input', { placeholder: '~/Pictures/my-car', spellcheck: false });
  const list = h('div', { class: 'fs-list' });
  const info = h('div', { class: 'muted' });
  const recursive = h('input', { type: 'checkbox', checked: true });
  const load = guard(async (path) => {
    const data = await api(`/api/fs?path=${encodeURIComponent(path || '')}`);
    pathInput.value = data.path;
    clear(info, data.images ? `${plural(data.images, 'image')} in this folder` : 'No images directly in this folder');
    clear(list,
      h('button', { class: 'fs-item up', onclick: () => load(data.parent) }, icon('chevl'), '..'),
      data.folders.map(name => h('button', { class: 'fs-item', ondblclick: () => load(`${data.path}/${name}`),
        onclick: () => load(`${data.path}/${name}`) }, icon('folder'), name)));
  });
  pathInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); load(pathInput.value); } });
  modal({ title: 'Import from this computer', wide: true, body: h('div', { class: 'stack' },
    h('p', { class: 'muted' }, 'Reads the folder in place — fast for large sets, nothing is uploaded. Originals are copied into the project so the source stays untouched.'),
    pathInput, list, h('div', { class: 'row between' }, info,
      h('label', { class: 'check' }, recursive, 'Include subfolders'))),
  actions: [{ label: 'Cancel', kind: 'ghost' }, { label: 'Import folder', kind: 'primary', onClick: async () => {
    try {
      await api(`/api/projects/${pid}/import-folder`, { method: 'POST', body: { path: pathInput.value, recursive: recursive.checked } });
      toast('Import started — photos appear as they are processed.', 'ok');
      renderUpload();
    } catch (error) { toast(error.message, 'error'); return false; }
  } }] });
  load('');
}

function onEvent(type, payload, changes) {
  if (!grid) return;
  if (type === 'images') {
    if (changes && !['id', 'position', 'included', 'duplicate_of'].some(key => changes.has(key))) return;
    const test = FILTERS.find(f => f.id === filter).test;
    let selectionChanged = false;
    for (const row of payload) {
      if (state.reviewIds && !state.reviewIds.has(row.id)) continue;
      if (!test(row)) {
        tiles.remove(row.id);
        if (selected.delete(row.id)) selectionChanged = true;
      } else if (tiles.nodes.has(row.id)) {
        tiles.update(row);
      } else {
        // Concurrent upload batches can finish out of order.
        const last = state.byId.get(grid.lastElementChild?.dataset.id);
        if (last && row.position < last.position) return render();
        if (!tiles.nodes.size) clear(grid);
        grid.append(tiles.update(row));
      }
    }
    if (selectionChanged) syncSelection();
    syncEmpty();
    root.querySelector('.dropzone').classList.toggle('compact', state.images.length > 0);
    renderChips();
    renderStats();
  } else if (type === 'refresh' || type === 'project') {
    render();
  } else if (type === 'task' && payload.kind === 'import') {
    renderUpload();
  }
}

function renderStats() {
  const all = reviewImages();
  clear(statsEl, all.length ? [
    h('strong', null, plural(all.length, 'photo')),
    h('span', null, ' · Click to select, Shift-click for a range'),
  ] : null);
}

export default { mount, onEvent };
