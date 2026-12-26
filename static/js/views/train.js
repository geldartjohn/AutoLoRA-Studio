import { ago, api, bytes, clear, confirmDialog, debounce, guard, h, icon, modal, plural, progressBar, toast, toggle } from '../lib.js';
import { emit, loadSystem, projectTasks, state } from '../state.js';

let root, leftEl, rightEl, recipe = null, jobs = new Map(), pollTimer = null, loadToken = 0;

function mount(container) {
  root = container;
  recipe = null;
  saved = Promise.resolve();
  jobs = new Map();
  leftEl = h('div', { class: 'stack-lg' });
  rightEl = h('div', { class: 'stack-lg' });
  clear(root,
    h('div', { class: 'view-head' },
      h('div', null, h('h1', null, 'Recipe & training'),
        h('p', { class: 'muted' }, 'Export the dataset, then train locally with AI Toolkit or take the ZIP to another machine.'))),
    h('div', { class: 'train-layout' }, leftEl, rightEl));
  load();
  pollTimer = setInterval(pollJobs, 5000);
  return () => {
    clearInterval(pollTimer);
    root = null;
    return flushRecipe.flush().catch(() => {});
  };
}

const load = guard(async () => {
  const token = ++loadToken;
  const pid = state.pid;
  await saved.catch(() => {});
  if (token !== loadToken || !root || pid !== state.pid) return;
  const data = await api(`/api/projects/${pid}/recipe`);
  if (token !== loadToken || !root) return;
  recipe = data;
  state.exports = data.exports;
  emit('exports');
  renderLeft();
  renderRight();
  pollJobs();
});

// --- recipe editing --------------------------------------------------------------

let pending = {};
let saved = Promise.resolve();
const flushRecipe = debounce(() => {
  const patch = pending;
  const pid = state.pid;
  pending = {};
  if (Object.keys(patch).length) {
    const saving = saved.catch(() => {}).then(async () => {
      const project = await api(`/api/projects/${pid}`, { method: 'PATCH', body: { config: { recipe: patch } } });
      if (state.pid !== pid || saving !== saved || Object.keys(pending).length) return;
      state.project = project;
      if (root) load();
    });
    saved = saving;
    saved.catch(error => toast(error.message, 'error'));
  }
  return saved;
}, 500);
function setRecipe(key, value) {
  state.project.config.recipe[key] = value;
  pending[key] = value;
  flushRecipe();
}

function renderLeft() {
  if (!leftEl || !recipe) return;
  const p = recipe.params;
  const summary = h('section', { class: 'summary-grid' },
      stat(recipe.included, 'training images'),
      recipe.subject_match === null ? stat(state.project.config.resolution + ' px', 'base resolution')
        : stat(`${Math.round(100 * recipe.subject_match)}%`, 'match the object'),
      stat(p.steps.toLocaleString(), `steps · rank ${p.rank}`),
      stat(`~${recipe.estimate_minutes < 90 ? `${recipe.estimate_minutes} min` : `${(recipe.estimate_minutes / 60).toFixed(1)} h`}`, 'rough training time'));
  const focus = document.activeElement;
  if (leftEl.contains(focus) && focus.matches('input:not([type=checkbox]), textarea')) {
    leftEl.querySelector('.summary-grid')?.replaceWith(summary);
    leftEl.querySelector('.yaml pre').textContent = recipe.yaml;
    // Keep the native input, caret and undo stack while the autosave completes.
    focus.onblur = () => setTimeout(() => {
      if (root && leftEl.contains(focus) && !Object.keys(pending).length) renderLeft();
    }, 150);
    return;
  }
  const advanced = leftEl.querySelector('.advanced')?.open;
  const showYaml = leftEl.querySelector('.yaml')?.open;
  const options = state.project.config.recipe;
  const preset = recipe.preset;
  const num = (key, label, placeholder, attrs = {}) => h('label', { class: 'field' },
    h('span', { class: 'field-label' }, label, !options[key] ? h('span', { class: 'auto-tag' }, 'AUTO') : null),
    h('input', { type: 'number', value: options[key] || '', placeholder: String(placeholder), ...attrs,
      oninput: (e) => setRecipe(key, e.target.value === '' ? 0 : Number(e.target.value)) }));
  const select = (key, label, choices, value) => h('label', { class: 'field' }, h('span', { class: 'field-label' }, label),
    h('select', { value: String(value), onchange: (e) => setRecipe(key, isNaN(Number(e.target.value)) || e.target.value === '' ? e.target.value : Number(e.target.value)) },
      choices.map(([v, l]) => h('option', { value: String(v) }, l))));
  const yaml = h('pre', { class: 'code' }, recipe.yaml);
  clear(leftEl,
    h('section', { class: 'panel' },
      h('div', { class: 'panel-title' }, h('h2', null, 'Preflight')),
      h('div', { class: 'checks' }, recipe.checks.map(c => h('div', { class: `check-item ${c.level}` },
        icon(c.level === 'ok' ? 'check' : c.level === 'info' ? 'info' : 'warn'), h('span', null, c.text), checkLink(c))))),
    summary,
    h('section', { class: 'panel' },
      h('div', { class: 'panel-title' }, h('h2', null, 'Base model'), h('span', { class: 'spacer' }),
        h('span', { class: 'small muted' }, 'Approximate GPU memory')),
      h('div', { class: 'preset-grid' }, state.system.presets.map(item => h('button', {
        class: `preset-card ${item.key === p.preset ? 'on' : ''}`, 'aria-pressed': String(item.key === p.preset),
        onclick: () => { setRecipe('preset', item.key); flushRecipe.flush(); },
      }, h('strong', null, item.label),
      h('div', { class: 'row' }, h('span', { class: 'badge soft' }, `${item.params_b}B`), h('span', { class: 'badge soft' }, `${item.vram_gb} GB+`),
        item.gated ? h('span', { class: 'badge soft', title: 'Accept the license on Hugging Face first' }, 'gated') : null)))),
      h('p', { class: 'small muted', style: { marginTop: '10px' } }, preset.notes)),
    h('details', { class: 'panel disclosure advanced', open: advanced },
      h('summary', null, h('h2', null, 'Training parameters')),
      h('div', { class: 'stack' },
      h('p', { class: 'small muted' }, 'Leave steps and intervals blank for automatic values. Low-VRAM mode caches text embeddings on disk.'),
      h('div', { class: 'params' },
        num('steps', 'Steps', p.auto.steps, { min: 0, max: 20000 }),
        select('rank', 'LoRA rank', [[8, '8 · small'], [16, '16 · default'], [32, '32 · detailed'], [64, '64 · large']], p.rank),
        select('lr', 'Learning rate', [[0, `Auto (${p.auto.lr})`], [5e-5, '5e-5 · gentle'], [1e-4, '1e-4 · standard'], [2e-4, '2e-4 · fast'], [4e-4, '4e-4 · aggressive']], options.lr || 0),
        select('batch_size', 'Batch size', [[1, '1'], [2, '2'], [4, '4']], p.batch_size),
        num('save_every', 'Save every', p.auto.save_every, { min: 0, max: 20000 }),
        num('sample_every', 'Sample every', p.auto.sample_every, { min: 0, max: 20000 }),
        select('low_vram', 'Low-VRAM mode', [['auto', `Auto (${p.auto.low_vram ? 'on' : 'off'})`], [true, 'On'], [false, 'Off']].map(([v, l]) => [v, l]), String(options.low_vram ?? 'auto')),
        select('optimizer', 'Optimizer', [['adamw8bit', 'AdamW 8-bit'], ['adamw', 'AdamW']], p.optimizer),
        h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Caption dropout'),
          h('input', { type: 'number', min: 0, max: 0.5, step: 0.01, value: p.caption_dropout, oninput: (e) => setRecipe('caption_dropout', Number(e.target.value)) }))),
      h('div', { class: 'row', style: { gap: '22px' } },
        toggle(!!options.multires, (v) => setRecipe('multires', v), `Multi-resolution (${p.resolutions.join(' / ')})`)),
      h('div', { class: 'row-2' },
        h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Job name'),
          h('input', { value: options.name || '', placeholder: p.name, oninput: (e) => setRecipe('name', e.target.value) })),
        h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Model path override'),
          h('input', { value: options.model_path || '', placeholder: preset.path, oninput: (e) => setRecipe('model_path', e.target.value) }),
          h('span', { class: 'field-hint' }, 'Local folder, .safetensors or Hugging Face repo. Blank = preset.'))),
      )),
    h('section', { class: 'panel' },
      h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Sample prompts (one per line)', !options.sample_prompts?.length ? h('span', { class: 'auto-tag' }, 'AUTO') : null),
        h('textarea', { rows: 6, value: (options.sample_prompts || []).join('\n'), placeholder: p.sample_prompts.join('\n'),
          oninput: (e) => setRecipe('sample_prompts', e.target.value.split('\n').map(s => s.trim()).filter(Boolean)) }))),
    h('details', { class: 'panel disclosure yaml', open: showYaml },
      h('summary', null, 'AI Toolkit recipe (YAML)'),
      h('div', { class: 'stack-sm' },
        h('div', { class: 'row' }, h('button', { class: 'btn sm', onclick: guard(async () => { await navigator.clipboard.writeText(recipe.yaml); toast('Recipe copied.', 'ok'); }) }, icon('copy'), 'Copy'),
          h('span', { class: 'small muted' }, 'Dataset and output paths are filled in when you export or send.')),
        yaml)));
}

function stat(value, label) { return h('div', { class: 'stat' }, h('strong', null, value), h('small', null, label)); }

function checkLink({ code, image_ids: ids }) {
  const map = { captions: 'caption', trigger: 'caption', class_word: 'caption', variety: 'caption', review: 'caption',
    identity: 'select', duplicates: 'select', frames: 'frame', upscale: 'frame', subject_clipped: 'frame',
    quality: 'import', many: 'import', few: 'import', empty: 'import' };
  const step = map[code];
  if (!step) return null;
  const suffix = ids?.length ? '/' + code : '';
  return h('a', { class: 'link-btn small', style: { marginLeft: 'auto', whiteSpace: 'nowrap' },
    href: `#/p/${state.pid}/${step}${suffix}` }, (step === 'import' && !suffix ? 'Import' : 'Review') + ' →');
}

// --- export & toolkit ----------------------------------------------------------------

function renderRight() {
  if (!rightEl || !recipe) return;
  const tk = state.system.toolkit;
  const blocked = recipe.checks.some(c => c.level === 'error');
  const exportTask = projectTasks('export')[0];
  const handoffTask = projectTasks('handoff')[0];
  const exports = recipe.exports;
  const showHistory = rightEl.querySelector('.history')?.open;
  clear(rightEl,
    h('section', { class: 'panel stack' },
      h('div', { class: 'panel-title' }, h('h2', null, 'Export'), h('span', { class: 'spacer' }),
        h('span', { class: 'small muted' }, `${state.system.settings.export_format.toUpperCase()} + .txt captions`)),
      exportTask ? h('div', { class: 'stack-sm' }, h('small', { class: 'muted' }, exportTask.message), progressBar(exportTask.progress, exportTask.total)) : null,
      recipe.stale ? h('div', { class: 'callout warn' }, icon('warn'), h('div', null, 'Photos or settings changed. Export a new version to train with those changes.')) : null,
      h('button', { class: 'btn primary', disabled: blocked || !!exportTask, onclick: exportDataset }, icon('download'),
        exports.length ? 'Export new version' : 'Export dataset'),
      blocked ? h('small', { class: 'bad-text' }, 'Resolve the preflight errors first.') : null,
      exports.length ? exportCard(exports[0], true, tk, handoffTask) : null,
      exports.length > 1 ? h('details', { class: 'history disclosure', open: showHistory, ontoggle: pollJobs },
        h('summary', null, `Previous exports (${exports.length - 1})`),
        h('div', { class: 'stack' }, exports.slice(1).map(item => exportCard(item, false, tk, handoffTask)))) : null),
    toolkitPanel(tk));
}

function exportCard(item, latest, tk, handoffTask) {
  const s = item.summary;
  const job = item.toolkit;
  const card = h('div', { class: `export-item ${latest ? 'latest' : ''}` },
    h('div', { class: 'row between' }, h('strong', null, item.name), h('span', { class: 'small muted' }, ago(item.created_at))),
    h('div', { class: 'small muted' }, `${plural(s.count, 'image')} · ${bytes(s.bytes)} · ${s.preset_label} · ${s.steps} steps`),
    s.reused ? h('small', { class: 'muted' }, `Reused ${plural(s.reused, 'unchanged crop')}`) : null,
    h('button', { class: 'path link-btn', style: { textAlign: 'left' }, title: 'Copy folder path', onclick: guard(async () => { await navigator.clipboard.writeText(item.directory); toast('Path copied.', 'ok'); }) }, item.directory),
    h('div', { class: 'row' },
      h('a', { class: 'btn sm', href: `/api/projects/${state.pid}/exports/${item.id}/zip` }, icon('download'), 'ZIP'),
      h('button', { class: 'btn sm ghost', onclick: () => viewFile(item, 'recipe.yaml') }, 'recipe.yaml'),
      h('button', { class: 'btn sm ghost', onclick: () => viewFile(item, 'README.md') }, 'README')),
    !tk.online && !job ? h('p', { class: 'small muted' }, 'Extract the ZIP and follow its README on a machine with AI Toolkit, or connect Toolkit below to train here.') : null,
    job ? jobPanel(item) : !tk.online ? null : h('div', { class: 'row' },
      h('button', { class: 'btn sm primary', disabled: !tk.online || !!handoffTask, onclick: () => handoff(item, false),
        title: tk.online ? 'Copy the dataset into AI Toolkit and create a job (not started)' : 'Start AI Toolkit first' }, icon('send'), 'Send to AI Toolkit'),
      h('button', { class: 'btn sm', disabled: !tk.online || !!handoffTask, onclick: () => handoff(item, true) }, icon('play'), 'Send & train')),
    handoffTask && latest ? h('small', { class: 'muted' }, handoffTask.message) : null);
  return card;
}

function jobPanel(item) {
  const el = h('div', { class: 'job', dataset: { export: item.id } });
  fillJob(el, item, jobs.get(item.id));
  return el;
}

function fillJob(el, item, job) {
  const record = item.toolkit;
  if (!job) {
    clear(el, h('div', { class: 'row' }, h('span', { class: 'badge soft' }, 'In AI Toolkit'), h('span', { class: 'small muted' }, record.job_name)),
      h('a', { class: 'btn sm', href: `${record.url}/jobs/${record.job_id}`, target: '_blank', rel: 'noopener' }, icon('external'), 'Open in AI Toolkit'));
    return;
  }
  if (job.error) {
    clear(el, h('div', { class: 'warning warn' }, icon('warn'), h('span', null, job.error)));
    return;
  }
  const running = ['running', 'queued', 'stopping'].includes(job.status);
  const total = job.total || 0;
  const statusClass = job.status === 'completed' ? 'ok' : job.status === 'error' ? 'bad' : running ? 'warn' : 'soft';
  clear(el,
    h('div', { class: 'row between' },
      h('div', { class: 'row' }, h('span', { class: `badge ${statusClass}` }, job.status), h('span', { class: 'small muted' }, job.name)),
      h('span', { class: 'small muted' }, total ? `${job.step.toLocaleString()} / ${total.toLocaleString()}` : '')),
    total ? progressBar(job.step, total, 'Training progress') : null,
    job.info || job.speed ? h('small', { class: 'muted' }, [job.info, job.speed].filter(Boolean).join(' · ')) : null,
    job.loss?.length > 2 ? lossChart(job.loss) : null,
    job.samples?.length ? h('div', { class: 'samples' }, job.samples.slice(0, 8).map(name => {
      const url = `/api/projects/${state.pid}/exports/${item.id}/samples/${encodeURIComponent(name)}?job=${encodeURIComponent(job.name)}`;
      return h('a', { href: url, target: '_blank', title: name }, h('img', { src: url, loading: 'lazy', alt: name }));
    })) : null,
    job.status === 'completed' ? h('div', { class: 'stack-sm' },
      job.lora ? h('a', { class: 'btn primary', href: `/api/projects/${state.pid}/exports/${item.id}/lora` }, icon('download'), 'Download LoRA') : null,
      h('span', { class: 'path' }, job.output_dir),
      h('p', { class: 'small muted' }, 'Load the .safetensors LoRA with ', item.summary.preset_label, ' and include ',
        h('code', null, record.trigger || state.project.trigger), ' in your prompt.')) : null,
    h('div', { class: 'row' },
      job.status === 'queued' ? h('button', { class: 'btn sm', onclick: () => jobAction(item, 'start_queue') }, 'Start GPU queue') : null,
      job.status === 'completed' ? null : running ? h('button', { class: 'btn sm', onclick: () => jobAction(item, 'stop') }, icon('stop'), 'Stop')
        : h('button', { class: 'btn sm', onclick: () => jobAction(item, 'start') }, icon('play'), job.status === 'stopped' && !job.step ? 'Start training' : 'Resume'),
      job.status === 'running' ? h('button', { class: 'btn sm ghost', onclick: () => jobAction(item, 'sample_now') }, 'Sample now') : null,
      h('a', { class: 'btn sm ghost', href: job.link, target: '_blank', rel: 'noopener' }, icon('external'), 'Open')));
}

function lossChart(points) {
  const values = points.map(p => p[1]);
  // Smooth with an EMA so the trend reads through per-step noise.
  let ema = values[0];
  const smooth = values.map(v => (ema = ema * 0.9 + v * 0.1));
  const min = Math.min(...smooth), max = Math.max(...smooth);
  const range = max - min || 1;
  const n = smooth.length - 1;
  const d = smooth.map((v, i) => `${i === 0 ? 'M' : 'L'}${(i / n * 100).toFixed(2)},${(38 - (v - min) / range * 34).toFixed(2)}`).join(' ');
  const svg = `<svg class="loss" viewBox="0 0 100 40" preserveAspectRatio="none" role="img" aria-label="Loss curve"><path class="area" d="${d} L100,40 L0,40 Z"/><path d="${d}"/></svg>`;
  return h('div', null, h('div', { class: 'row between small muted' }, h('span', null, 'Loss (smoothed)'), h('span', null, smooth[n].toFixed(4))), h('div', { html: svg }));
}

function toolkitPanel(tk) {
  const startable = tk.startable && !tk.online;
  return h('section', { class: 'panel toolkit-card' },
    h('div', { class: 'panel-title' }, h('h2', null, 'Ostris AI Toolkit'), h('span', { class: 'spacer' }),
      h('span', { class: `dot ${tk.online ? 'ok' : 'warn'}` }), h('span', { class: 'small muted' }, tk.online ? 'Online' : 'Offline')),
    h('div', { class: 'small muted' }, tk.url),
    tk.online ? h('dl', { class: 'kv' },
      h('dt', null, 'Datasets'), h('dd', { class: 'path' }, tk.datasets_folder || '—'),
      h('dt', null, 'Training output'), h('dd', { class: 'path' }, tk.training_folder || '—'),
      h('dt', null, 'Active jobs'), h('dd', null, tk.active_jobs.length ? tk.active_jobs.map(j => `${j.name} (${j.status})`).join(', ') : 'none'))
      : h('p', { class: 'small muted' }, tk.startable ? `Installed at ${tk.root}.` : (tk.installed ? 'Found, but its web UI is not built yet (run npm run build in ai-toolkit/ui).' : tk.error || 'Connect a local installation in Settings.')),
    h('div', { class: 'row' },
      !tk.online ? h('a', { class: 'btn sm', href: 'https://github.com/ostris/ai-toolkit#installation', target: '_blank', rel: 'noopener noreferrer' }, icon('external'), 'Install AI Toolkit') : null,
      startable ? h('button', { class: 'btn sm primary', onclick: startToolkit }, icon('play'), 'Start AI Toolkit') : null,
      tk.online ? h('a', { class: 'btn sm', href: tk.url, target: '_blank', rel: 'noopener' }, icon('external'), 'Open AI Toolkit') : null,
      h('a', { class: 'btn sm ghost', href: '#/settings/toolkit' }, 'Settings')));
}

const startToolkit = guard(async () => {
  toast('Starting AI Toolkit — this can take ~20 s…');
  const status = await api('/api/toolkit/start', { method: 'POST' });
  state.system.toolkit = status;
  toast('AI Toolkit is running.', 'ok');
  renderRight();
});

const exportDataset = guard(async () => {
  const pid = state.pid;
  const invalid = leftEl.querySelector('input:invalid');
  if (invalid) {
    invalid.closest('details').open = true;
    invalid.reportValidity();
    return;
  }
  await flushRecipe.flush();
  if (!root || state.pid !== pid) return;
  await api(`/api/projects/${pid}/export`, { method: 'POST' });
  renderRight();
});

const queueNotice = 'This starts the GPU queue in AI Toolkit, including other jobs waiting on the same GPU. The trainer may download model weights.';

const handoff = guard(async (item, start) => {
  if (start && !await confirmDialog(`Send this export of ${item.summary.count} photos for training? ${queueNotice}`, { ok: 'Send & start training', title: 'Start training now?' })) return;
  await api(`/api/projects/${state.pid}/exports/${item.id}/handoff`, { method: 'POST', body: { start } });
  renderRight();
});

const jobAction = guard(async (item, action) => {
  if (action.startsWith('start') && !await confirmDialog(queueNotice, { ok: 'Start GPU queue', title: 'Start training?' })) return;
  const job = await api(`/api/projects/${state.pid}/exports/${item.id}/job/${action}`, { method: 'POST' });
  jobs.set(item.id, job);
  refreshJobCards();
});

async function viewFile(item, name) {
  try {
    const response = await fetch(`/api/projects/${state.pid}/exports/${item.id}/file/${name}`);
    if (!response.ok) throw new Error('Could not read ' + name);
    const text = await response.text();
    modal({ title: name, wide: true, body: h('pre', { class: 'code', style: { maxHeight: '60vh' } }, text) });
  } catch (error) { toast(error.message, 'error'); }
}

async function pollJobs() {
  if (!root || !recipe || document.hidden) return;
  const linked = recipe.exports.filter((e, i) => e.toolkit && (i === 0 || rightEl.querySelector('.history')?.open));
  if (!linked.length || !state.system.toolkit.online) return;
  const cache = jobs;
  await Promise.all(linked.map(async (item) => {
    const previous = cache.get(item.id);
    if (previous && !['running', 'queued', 'stopping'].includes(previous.status) && Date.now() - (previous._at || 0) < 30000) return;
    try {
      const job = await api(`/api/projects/${state.pid}/exports/${item.id}/job`);
      job._at = Date.now();
      cache.set(item.id, job);
    } catch (error) {
      cache.set(item.id, { error: error.message, _at: Date.now() });
    }
  }));
  refreshJobCards();
}

function refreshJobCards() {
  if (!rightEl || !recipe) return;
  for (const el of rightEl.querySelectorAll('.job')) {
    const item = recipe.exports.find(e => e.id === el.dataset.export);
    if (item) fillJob(el, item, jobs.get(item.id));
  }
}

const reload = debounce(() => { if (root) load(); }, 400);

function onEvent(type, payload) {
  if (!root) return;
  if (type === 'task' && payload.project_id === state.pid && ['export', 'handoff'].includes(payload.kind)) {
    if (payload.status === 'completed') {
      toast(payload.kind === 'export' ? `Exported ${plural(payload.result.count, 'image')}.` : `Created AI Toolkit job “${payload.result.job_name}”.`, 'ok');
      if (payload.kind === 'handoff') loadSystem().catch(() => {});
      reload();
    } else if (payload.status === 'failed') {
      toast(payload.error, 'error');
      reload();
    } else renderRight();
  } else if (type === 'refresh' || type === 'images' || type === 'project-meta') {
    reload();
  } else if (type === 'system') {
    renderRight();
  }
}

export default { mount, onEvent };
