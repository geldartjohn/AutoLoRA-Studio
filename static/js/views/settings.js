import { api, bytes, clear, confirmDialog, debounce, guard, h, icon, progressBar, segmented, toast } from '../lib.js';
import { loadSystem, state } from '../state.js';

let root, body, catalog = null;

const SERVERS = [
  { label: 'Ollama', url: 'http://127.0.0.1:11434/v1' },
  { label: 'LM Studio', url: 'http://127.0.0.1:1234/v1' },
  { label: 'llama.cpp', url: 'http://127.0.0.1:8080/v1' },
  { label: 'vLLM', url: 'http://127.0.0.1:8000/v1' },
];

function mount(container) {
  root = container;
  body = h('div', { class: 'settings' }, h('div', { class: 'loading' }, h('div', { class: 'spinner' })));
  clear(root, h('div', { class: 'view-head' }, h('div', null, h('h1', null, 'Settings & models'),
    h('p', { class: 'muted' }, 'The studio stores projects on this computer. Model downloads and vision servers use the connections you choose.'))), body);
  const anchor = location.hash.split('/')[2];
  const section = anchor === 'subjects' ? 'matching' : anchor;
  const view = body;
  load().then(() => {
    if (root && view === body && section) {
      document.getElementById('settings-' + section)?.scrollIntoView({ block: 'start' });
    }
  });
  const poll = setInterval(() => { if (catalog && hasDownloads()) loadCatalog(); }, 1500);
  return () => { clearInterval(poll); root = null; return flush.flush().catch(() => {}); };
}

const hasDownloads = () => catalog.caption.some(m => m.download) || catalog.subject.download;

const load = guard(async () => {
  await Promise.all([loadSystem(), loadCatalog(false)]);
  render();
});

async function loadCatalog(rerender = true) {
  catalog = await api('/api/models');
  if (rerender && root && !body.querySelector('input:focus, textarea:focus, select:focus')) render();
}

let pending = {};
let saving = Promise.resolve();
const queued = new Set();

// Older responses and periodic system refreshes must not roll back a newer
// endpoint edit. Keep drafts separate from the redacted system snapshot.
function formSettings() {
  const values = Object.assign({}, state.system.settings, ...queued, pending);
  if (values.openai_api_key) values.openai_api_key = '********';
  return values;
}

const flush = debounce(() => {
  const values = pending;
  pending = {};
  if (!Object.keys(values).length) return saving;
  queued.add(values);
  saving = saving.catch(() => {}).then(async () => {
    try {
      const saved = await api('/api/settings', { method: 'PUT', body: values });
      state.system.settings = saved;
      if (queued.size === 1) await loadSystem();
    } finally {
      queued.delete(values);
      if (root && !queued.size && !body.contains(document.activeElement)) render();
    }
  });
  saving.catch(e => toast(e.message, 'error'));
  return saving;
}, 500);

function set(key, value, immediate = false) {
  if (key === 'openai_url' && value !== formSettings().openai_url) {
    const input = body.querySelector('input[type=password]');
    if (input) input.value = '';
    pending.openai_api_key = '';
  }
  pending[key] = value;
  flush();
  if (immediate) return flush.flush();
}

function render() {
  if (!root || !catalog) return;
  const s = formSettings();
  const sys = state.system;
  const text = (key, attrs = {}) => h('input', { value: s[key] ?? '', spellcheck: false, ...attrs, oninput: (e) => set(key, e.target.value) });
  const number = (key, attrs = {}) => h('input', { type: 'number', value: s[key], ...attrs, oninput: (e) => e.target.value !== '' && set(key, Number(e.target.value)) });
  const select = (key, choices) => h('select', { value: String(s[key]), onchange: (e) => set(key, isNaN(Number(e.target.value)) ? e.target.value : Number(e.target.value), true) },
    choices.map(([v, l]) => h('option', { value: String(v) }, l)));
  const field = (label, control, hint) => h('label', { class: 'field' }, h('span', { class: 'field-label' }, label), control, hint ? h('span', { class: 'field-hint' }, hint) : null);
  const worker = state.worker || {};
  const generation = body.querySelector('.generation')?.open;
  clear(body,
    // --- captioning
    h('section', { id: 'settings-captions', class: 'panel stack' },
      h('div', { class: 'panel-title' }, h('h2', null, 'Captioning'), h('span', { class: 'spacer' }),
        h('span', { class: `dot ${sys.caption.ready ? 'ok' : 'warn'}` }), h('span', { class: 'small muted' }, sys.caption.ready ? 'Ready' : 'Needs setup')),
      segmented([{ value: 'local', label: 'Local model (built-in)' }, { value: 'openai', label: 'Vision server' }], s.caption_backend,
        (v) => { set('caption_backend', v, true); render(); }),
      s.caption_backend === 'local' ? localSection(s, worker, text, select, field) : serverSection(s, text, number, field),
      h('details', { class: 'disclosure generation', open: generation }, h('summary', null, 'Generation settings'),
        h('div', { class: 'settings-grid' },
          field('Image size sent to the model', select('caption_image_size', [[512, '512 px · fastest'], [768, '768 px · balanced'], [1024, '1024 px · most detail']])),
          field('Max new tokens', number('caption_max_tokens', { min: 16, max: 4096 })),
          field('Temperature', number('caption_temperature', { min: 0, max: 2, step: 0.05 }), '0.2–0.4 keeps captions factual.'),
          s.caption_backend === 'local' ? field('Batch size', select('caption_batch_size', [[1, '1'], [2, '2'], [4, '4'], [8, '8']]), 'Higher is faster if VRAM allows.') : null,
          s.caption_backend === 'local' ? field('Unload when idle after', select('caption_idle_unload', [[60, '1 minute'], [180, '3 minutes'], [600, '10 minutes'], [1800, '30 minutes'], [0, 'Never']]), 'Frees the GPU for training.') : null))),
    // --- subjects
    h('section', { id: 'settings-matching', class: 'panel stack' },
      h('div', { class: 'panel-title' }, h('h2', null, 'Object matching'), h('span', { class: 'spacer' }),
        h('span', { class: `dot ${catalog.subject.installed ? 'ok' : 'warn'}` }), h('span', { class: 'small muted' }, catalog.subject.installed ? 'Installed' : 'Not installed')),
      h('p', { class: 'small muted' }, `${catalog.subject.id} · ${catalog.subject.size_mb} MB · groups photos by object type and visual similarity · runs in the ML environment`),
      !s.caption_python ? h('p', { class: 'small muted' }, 'Run ', h('code', null, './scripts/setup_ml.sh'), ' before scanning. This works on the CPU.') : null,
      catalog.subject.download ? progressBar(catalog.subject.download.done, catalog.subject.download.total) : null,
      catalog.subject.installed ? null : h('div', null, h('button', { class: 'btn primary sm', disabled: !!catalog.subject.download, onclick: () => download('subject') }, icon('download'), 'Download matching models')),
      h('div', { class: 'settings-grid' },
        field('Grouping strictness', number('subject_cluster_threshold', { min: 0.1, max: 0.95, step: 0.01 }), 'Higher splits similar-looking items into separate groups.'))),
    // --- toolkit
    h('section', { id: 'settings-toolkit', class: 'panel stack' },
      h('div', { class: 'panel-title' }, h('h2', null, 'Ostris AI Toolkit'), h('span', { class: 'spacer' }),
        h('span', { class: `dot ${sys.toolkit.online ? 'ok' : 'warn'}` }), h('span', { class: 'small muted' }, sys.toolkit.online ? 'Online' : 'Offline')),
      h('div', { class: 'settings-grid' },
        field('Web UI address', text('toolkit_url'), 'Use the local Toolkit UI with shared dataset and output folders. For authentication, start both apps with AI_TOOLKIT_AUTH on localhost:8675.'),
        field('Install folder', text('toolkit_root'), 'Lets AutoLoRA start it for you.'),
        field('GPU ids', text('toolkit_gpu_ids'), 'e.g. 0 or 0,1')),
      h('div', { class: 'row' },
        !sys.toolkit.online && sys.toolkit.startable ? h('button', { class: 'btn sm primary', onclick: guard(async () => {
          toast('Starting AI Toolkit…');
          await api('/api/toolkit/start', { method: 'POST' });
          toast('AI Toolkit is running.', 'ok');
          load();
        }) }, icon('play'), 'Start') : null,
        sys.toolkit.managed ? h('button', { class: 'btn sm ghost', onclick: guard(async () => {
          if (!await confirmDialog('Stop the AI Toolkit instance AutoLoRA started? Running training jobs will stop too.', { ok: 'Stop', danger: true })) return;
          await api('/api/toolkit/stop', { method: 'POST' });
          load();
        }) }, icon('stop'), 'Stop') : null,
        sys.toolkit.online ? h('a', { class: 'btn sm', href: sys.toolkit.url, target: '_blank', rel: 'noopener' }, icon('external'), 'Open') : null,
        sys.toolkit.error && !sys.toolkit.online ? h('span', { class: 'small muted' }, sys.toolkit.error) : null)),
    // --- export & system
    h('section', { id: 'settings-export', class: 'panel stack' },
      h('div', { class: 'panel-title' }, h('h2', null, 'Export & system')),
      h('div', { class: 'settings-grid' },
        field('Training image format', select('export_format', [['png', 'PNG · lossless'], ['jpg', 'JPEG 95 · smaller'], ['webp', 'WebP · lossless']]))),
      h('dl', { class: 'kv', style: { maxWidth: '640px' } },
        h('dt', null, 'GPU'), h('dd', null, sys.hardware.gpus.length ? sys.hardware.gpus.map(g => `${g.name} · ${Math.round(g.memory_mb / 1024)} GB (${Math.round(g.used_mb / 1024)} GB in use)`).join(', ') : 'None detected'),
        h('dt', null, 'CPU threads'), h('dd', null, String(sys.hardware.cpu_count)),
        h('dt', null, 'Data folder'), h('dd', { class: 'path' }, sys.data_dir),
        h('dt', null, 'Version'), h('dd', null, sys.version))));
}

function localSection(s, worker, text, select, field) {
  const custom = h('input', { placeholder: 'organization/model-name', 'aria-label': 'Custom Hugging Face model', spellcheck: false });
  const visible = m => m.selected || m.installed || m.partial || m.download;
  const more = catalog.caption.filter(m => !visible(m));
  const open = body.querySelector('.other-models')?.open;
  return h('div', { class: 'stack' },
    !s.caption_python || !state.system.hardware.gpus.length ? h('p', { class: 'muted small' },
      'Local captioning needs a CUDA GPU and the ML environment. Run ', h('code', null, './scripts/setup_ml.sh'),
      ' before downloading weights, or use a vision server.') : null,
    h('div', { class: 'model-list' }, catalog.caption.filter(visible).map(modelRow)),
    h('details', { class: 'disclosure other-models', open }, h('summary', null, 'Other caption models'),
    h('div', { class: 'model-list' }, more.map(modelRow),
    h('div', { class: 'row' }, h('div', { class: 'grow' }, custom),
      h('button', { class: 'btn sm', onclick: guard(async () => {
        const id = custom.value.trim();
        if (!/^[\w.-]+\/[\w.-]+$/.test(id)) { toast('Enter a Hugging Face model id like Qwen/Qwen3-VL-4B-Instruct.', 'warn'); return; }
        set('caption_model', id, true);
        await download(id);
      }) }, icon('download'), 'Download other model')))),
    h('div', { class: 'settings-grid' },
      field('Quantization', select('caption_quantization', [['auto', 'Auto (fits your VRAM)'], ['none', 'None · bf16'], ['8bit', '8-bit'], ['4bit', '4-bit NF4']])),
      field('Model folder override', text('caption_model_path', { placeholder: 'Blank = selected model above' })),
      field('ML Python', text('caption_python', { placeholder: '.venv-ml/bin/python' }), s.caption_python ? 'torch + transformers environment' : 'Run ./scripts/setup_ml.sh to create it.')),
    h('div', { class: 'row' },
      h('span', { class: 'small muted' }, `Worker: ${worker.state || 'stopped'}${worker.model ? ` · ${worker.model}` : ''}${worker.quantization ? ` · ${worker.quantization}` : ''}${worker.vram_mb ? ` · ${(worker.vram_mb / 1024).toFixed(1)} GB VRAM` : ''}`),
      worker.state && worker.state !== 'stopped' ? h('button', { class: 'btn sm ghost', onclick: guard(async () => { await api('/api/caption/unload', { method: 'POST' }); toast('Caption model unloaded — VRAM freed.', 'ok'); }) }, 'Unload now') : null));
}

function modelRow(m) {
  const dl = m.download;
  return h('div', { class: `model-row ${m.selected ? 'selected' : ''}` },
    h('input', { type: 'radio', name: 'caption-model', checked: m.selected, 'aria-label': `Use ${m.label}`,
      onchange: guard(async () => { await set('caption_model', m.id, true); await loadCatalog(false); if (root) render(); }) }),
    h('div', { class: 'grow' },
      h('div', { class: 'row' }, h('strong', null, m.label), m.recommended ? h('span', { class: 'badge ok' }, 'Recommended') : null,
        m.installed ? h('span', { class: 'badge soft' }, icon('check', 'sm'), 'Installed') : null),
      h('small', null, [m.id, m.size_gb ? `${m.size_gb} GB download` : null, m.vram].filter(Boolean).join(' · ')),
      h('small', null, m.notes),
      dl ? h('div', { class: 'stack-sm', style: { marginTop: '6px' } }, progressBar(dl.done, dl.total),
        h('small', null, `${bytes(dl.done)} / ${bytes(dl.total)}${dl.rate ? ` · ${bytes(dl.rate)}/s` : ''}`)) : null),
    m.installed && !m.managed ? h('span', { class: 'small muted' }, 'HF cache') : m.installed ? h('button', { class: 'btn sm ghost danger', title: 'Delete downloaded files', 'aria-label': 'Delete ' + m.label, onclick: guard(async () => {
      if (!await confirmDialog(`Delete the downloaded files for ${m.label}? You can download it again later.`, { ok: 'Delete', danger: true })) return;
      catalog = (await api(`/api/models?id=${encodeURIComponent(m.id)}`, { method: 'DELETE' })).catalog;
      render();
    }) }, icon('trash')) : dl ? h('button', { class: 'btn sm ghost', onclick: () => cancelDownload(dl) }, 'Pause')
      : h('button', { class: 'btn sm', onclick: () => download(m.id) }, icon('download'), m.partial ? 'Resume' : 'Download'));
}

function serverSection(s, text, number, field) {
  const serverUrl = text('openai_url', { type: 'url' });
  const modelSelect = h('select', { 'aria-label': 'Server model', onchange: (e) => set('openai_model', e.target.value, true) }, h('option', { value: s.openai_model || '' }, s.openai_model || 'Detect models…'));
  const detect = guard(async () => {
    await flush.flush();
    const data = await api('/api/caption/endpoint-models', { method: 'POST' });
    clear(modelSelect, data.models.map(m => h('option', { value: m }, m)));
    if (data.models.includes(s.openai_model)) modelSelect.value = s.openai_model;
    else if (data.models.length) set('openai_model', modelSelect.value = data.models[0], true);
    toast(data.models.length ? `Found ${data.models.length} models.` : 'The server lists no models.', data.models.length ? 'ok' : 'warn');
  });
  return h('div', { class: 'stack' },
    h('p', { class: 'small muted' }, 'Use an OpenAI-compatible vision model. Each request sends one training crop and your caption instructions to the server. Only use a server you trust. Keys are stored in the local project database.'),
    h('div', { class: 'row' }, SERVERS.map(srv => h('button', { class: `chip ${s.openai_url === srv.url ? 'on' : ''}`, onclick: () => { set('openai_url', srv.url, true); render(); } }, srv.label))),
    h('div', { class: 'settings-grid' },
      field('Server URL', serverUrl, 'Changing the address clears your saved API key.'),
      field('Model', h('div', { class: 'row nowrap' }, modelSelect, h('button', { class: 'btn sm', onclick: detect }, 'Detect'))),
      field('API key (optional)', h('input', { type: 'password', value: s.openai_api_key || '', onfocus: e => e.target.select(), autocomplete: 'off', onchange: (e) => {
        // Send the displayed address and key together even if an earlier URL edit failed.
        pending.openai_url = serverUrl.value;
        set('openai_api_key', e.target.value, true);
      } })),
      field('Parallel requests', number('openai_concurrency', { min: 1, max: 16 }))));
}

const download = guard(async (id) => {
  await api('/api/models/download', { method: 'POST', body: { id } });
  toast('Download started — you can keep working.', 'ok');
  setTimeout(() => loadCatalog(), 400);
});

const cancelDownload = guard(async (dl) => {
  if (dl.task_id) await api(`/api/tasks/${dl.task_id}/cancel`, { method: 'POST' });
  setTimeout(() => loadCatalog(), 600);
});

function onEvent(type, payload) {
  if (!root) return;
  if (type === 'task' && payload.kind === 'download' && ['completed', 'failed', 'cancelled'].includes(payload.status)) {
    if (payload.status === 'failed') toast(payload.error, 'error');
    if (payload.status === 'completed') toast(`${payload.label} finished.`, 'ok');
    load();
  }
  if (type === 'worker' && !body.contains(document.activeElement)) render();
}

export default { mount, onEvent };
