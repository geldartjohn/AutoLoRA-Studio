import { api, clear, debounce, guard, h, icon, imageUrl, lazyImg, photoList, plural, progressBar, scoreClass } from '../lib.js';
import { loadSystem, projectTasks, reloadProject, reviewImages, state } from '../state.js';

let root, body, summary, sections, matches = null, previewThreshold = null;

function mount(container) {
  root = container;
  previewThreshold = null;
  matches = null;
  const head = h('div', { class: 'view-head' }, h('div', null, h('h1', null, 'Review your product photos'),
    h('p', { class: 'muted' }, 'Click any photo to exclude or restore it. If every included photo shows your product, continue to Frame.')));
  body = h('div', { class: 'stack-lg' });
  summary = h('div', { class: 'stack-lg' });
  sections = ['In the dataset', 'Left out', 'Not scored'].map((title, index) => {
    const hint = h('span', { class: 'muted' });
    const grid = h('div', { class: index ? 'grid tiles dim' : 'grid tiles' });
    const el = h('section', { hidden: true }, h('div', { class: 'section-head' }, h('h2', null, title), hint), grid);
    return { el, hint, grid, tiles: photoList(root, tile, fillTile) };
  });
  clear(body, summary, sections.map(s => s.el));
  clear(root, head, body);
  load();
  return () => {
    for (const { tiles } of sections) tiles.disconnect();
    root = body = summary = sections = matches = null;
  };
}

const load = guard(async () => {
  const container = body;
  const data = await api(`/api/projects/${state.pid}/matches`);
  if (!root || body !== container) return;
  matches = data;
  render();
});

function render(progressOnly = false) {
  if (!root || !matches) return;
  const sources = reviewImages();
  const blocks = [];
  if (!matches.subjects_ready) {
    const task = [...state.tasks.values()].find(t => t.kind === 'download' && t.project_id === 'subject' && t.status === 'running');
    blocks.push(h('div', { class: 'row muted' }, icon('focus'),
      task ? 'Downloading object matching models…' : 'Select photos manually or',
      h('a', { href: '#/settings/matching' }, task ? 'View progress' : 'set up object matching')));
  }
  const unscanned = matches.unscanned;
  const scanning = projectTasks('subjects')[0];
  if (matches.subjects_ready && !state.system.settings.caption_python) {
    blocks.push(h('div', { class: 'callout warn' }, icon('warn'), h('div', null,
      h('strong', null, 'ML environment is missing'),
      h('p', { class: 'muted' }, 'Run ', h('code', null, './scripts/setup_ml.sh'), ' to enable object matching.'))));
  } else if (matches.subjects_ready && (unscanned || scanning)) {
    blocks.push(h('div', { class: 'callout' }, icon('grid'),
      h('div', null, h('strong', null, scanning ? 'Scanning photos…' : `${plural(unscanned, 'photo')} not scanned yet`),
        scanning ? progressBar(scanning.progress, scanning.total) : h('p', { class: 'muted' }, 'Compare the object across photos. If detection misses the item, the whole photo is compared.')),
      scanning ? null : h('button', { class: 'btn primary', onclick: () => scanSubjects(false) }, 'Scan photos')));
  }
  if (!sources.length) {
    blocks.push(h('div', { class: 'empty' }, h('p', null, 'Import photos first.'), h('a', { class: 'btn', href: `#/p/${state.pid}/import` }, 'Go to Import')));
  } else {
    if (matches.groups.length && !state.reviewIds) blocks.push(found());
    if (matches.references.length && !state.reviewIds) blocks.push(controls(sources));
  }
  summary.hidden = blocks.length === 0;
  clear(summary, blocks);
  if (!progressOnly) renderGroups(sources);
}

function found() {
  return h('section', null,
    h('div', { class: 'section-head' }, h('h2', null, 'Select all groups showing your object'),
      h('span', { class: 'muted' }, plural(matches.groups.length, 'group')),
      h('span', { class: 'spacer' }),
      h('button', { class: 'btn ghost sm', disabled: !!projectTasks('subjects')[0],
        onclick: () => scanSubjects(true), title: 'Check every photo again' }, icon('refresh'), 'Rescan')),
    h('div', { class: 'subject-groups' }, matches.groups.map(group => h('button', {
      class: `subject-group ${group.selected ? 'selected' : ''}`,
      disabled: !!projectTasks('subjects')[0], onclick: () => choose(group.cover),
      'aria-label': `Group ${group.cluster + 1} · ${plural(group.images, 'photo')}`, 'aria-pressed': String(group.selected),
    }, h('span', { class: 'subject-cover', style: { backgroundImage: `url(/api/projects/${state.pid}/images/${group.cover}/thumb)` } }),
    h('strong', null, plural(group.images, 'photo')),
    group.selected ? h('span', { class: 'badge ok' }, icon('check', 'sm'), 'Selected') : null))));
}

function controls(sources) {
  const threshold = previewThreshold ?? matches.threshold;
  const auto = sources.filter(i => i.include_mode === 'auto' && !i.duplicate_of);
  const wouldMatch = auto.filter(i => i.identity_score !== null && i.identity_score >= threshold).length;
  const manual = sources.filter(i => i.include_mode === 'manual').length;
  const count = h('strong', { class: 'big-number' }, wouldMatch);
  const slider = h('input', { type: 'range', min: 0.1, max: 0.9, step: 0.01, value: threshold, 'aria-label': 'Match strictness',
    oninput: () => {
      previewThreshold = Number(slider.value);
      const n = auto.filter(i => i.identity_score !== null && i.identity_score >= previewThreshold).length;
      count.textContent = n;
      label.textContent = slider.value;
      for (const el of body.querySelectorAll('[data-score]')) {
        el.classList.toggle('would-out', Number(el.dataset.score) < previewThreshold && el.dataset.mode === 'auto');
      }
    }, onchange: () => commit(state.pid, Number(slider.value)) });
  const label = h('code', null, Number(threshold).toFixed(2));
  return h('section', { class: 'panel match-controls' },
    h('div', { class: 'metric' }, count, h('span', { class: 'muted' }, 'photos match')),
    h('div', { class: 'grow' },
      h('div', { class: 'row between' }, h('strong', null, 'Match strictness'),
        h('span', null, Math.abs(matches.threshold - matches.default_threshold) > 0.001
          ? h('button', { class: 'link-btn small', title: 'Reset match strictness', onclick: () => commit(state.pid, matches.default_threshold) },
            `Default ${matches.default_threshold.toFixed(2)} · `) : null, label)),
      slider,
      h('div', { class: 'row between small muted' }, h('span', null, 'Looser — more photos'), h('span', null, 'Stricter — fewer false matches'))),
    h('div', { class: 'small muted', style: { maxWidth: '220px' } },
      manual ? `${plural(manual, 'photo')} set by hand keep their choice. ` : '',
      'Click a photo to include or exclude it yourself.',
      manual ? h('button', { class: 'link-btn', onclick: resetManual }, ' Reset all to automatic') : null));
}

const commit = guard(async (pid, value) => {
  const result = await api(`/api/projects/${pid}/matches`, { method: 'POST', body: { threshold: value } });
  if (!root || state.pid !== pid) return;
  matches = result;
  previewThreshold = null;
  render();
});

function renderGroups(sources) {
  const sorted = [...sources];
  if (state.reviewIds) sorted.sort((a, b) => (a.duplicate_of || a.id).localeCompare(b.duplicate_of || b.id));
  else if (matches.references.length) sorted.sort((a, b) => (b.identity_score ?? -1) - (a.identity_score ?? -1));
  const groups = [[], [], []];
  for (const image of sorted) {
    const scored = image.identity_score !== null || image.include_mode === 'manual' || image.duplicate_of;
    groups[image.included ? 0 : scored ? 1 : 2].push(image);
  }
  const hints = [
    plural(groups[0].length, 'photo') + (matches.references.length ? ' · best matches first' : ''),
    'Below the match threshold, duplicates, or excluded by you',
    'Scan these photos or include them by hand',
  ];
  sections.forEach(({ el, hint, grid, tiles }, i) => {
    if (hint.textContent !== hints[i]) hint.textContent = hints[i];
    el.hidden = !groups[i].length;
    tiles.sync(grid, groups[i]);
  });
}

function tile(image) {
  const id = image.id;
  return h('button', { class: image.included ? 'tile' : 'tile excluded', dataset: { id },
    'aria-pressed': String(image.included), 'aria-label': image.filename,
    title: image.included ? 'Click to exclude' : 'Click to include',
    onclick: () => toggle(state.byId.get(id)) });
}

function fillTile(el, image) {
  const score = image.identity_score;
  const key = [score, image.include_mode, !!image.duplicate_of, matches.threshold, matches.references.length].join('/');
  el.classList.toggle('would-out', previewThreshold !== null && (score ?? -1) < previewThreshold && image.include_mode === 'auto');
  if (el.dataset.badges === key) return;
  el.dataset.badges = key;
  el.dataset.score = score ?? -1;
  el.dataset.mode = image.include_mode;
  if (!el.firstChild) el.append(lazyImg(imageUrl(state.pid, image), image.filename),
    h('div', { class: 'tile-badges' }),
    h('span', { class: 'tile-action' }, icon(image.included ? 'eyeoff' : 'eye')));
  clear(el.querySelector('.tile-badges'),
    matches.references.length && score !== null ? h('span', { class: `score ${scoreClass(score, matches.threshold)}`, title: 'Similarity to the selected object' }, Math.round(score * 100)) : null,
    image.include_mode === 'manual' ? h('span', { class: 'badge', title: 'Set by you' }, image.included ? 'Kept' : 'Removed') : null,
    state.reviewIds ? h('span', { class: 'badge' }, `Sharpness ${image.sharpness ?? '—'}`) : null,
    image.duplicate_of ? h('span', { class: 'badge warn' }, 'Duplicate') : null);
}

const toggle = guard(async (image) => {
  await api(`/api/projects/${state.pid}/images/${image.id}`, { method: 'PATCH', body: { included: !image.included } });
});

const choose = guard(async (cover) => {
  const view = body;
  const covers = matches.groups.filter(g => g.cover === cover ? !g.selected : g.selected).map(g => g.cover);
  for (const button of view.querySelectorAll('.subject-group')) button.disabled = true;
  try {
    const result = await api(`/api/projects/${state.pid}/matches`, { method: 'POST', body: { covers } });
    if (root && body === view) matches = result;
  } finally {
    if (root && body === view) render();
  }
});

const scanSubjects = guard(async (all) => {
  await api(`/api/projects/${state.pid}/matches/scan`, { method: 'POST', body: { all } });
  render();
});

const resetManual = guard(async () => {
  const ids = state.images.filter(i => i.include_mode === 'manual').map(i => i.id);
  await api(`/api/projects/${state.pid}/bulk`, { method: 'POST', body: { ids, action: 'auto_include' } });
  reloadProject();
});

const refreshMatches = debounce(() => { if (root) load(); }, 300);

function onEvent(type, payload, changes) {
  if (!root) return;
  if (type === 'refresh') refreshMatches.flush();
  else if (type === 'images') {
    const fields = ['id', 'position', 'included', 'include_mode', 'duplicate_of', 'identity_score'];
    if (!changes || fields.some(key => changes.has(key))) render();
  } else if (type === 'task' && ['subjects', 'download'].includes(payload.kind)) {
    if (payload.status === 'completed') { loadSystem().then(() => refreshMatches()); }
    render(true);
  }
}

export default { mount, onEvent };
