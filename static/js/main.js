import { $, api, ago, clear, guard, h, icon, lazyImg, modal, plural, progressBar, toast } from './lib.js';
import { clearProject, connectEvents, forgetProject, loadProject, loadProjects, loadSystem, on, setProject, state } from './state.js';
import importView from './views/import.js';
import selectView from './views/select.js';
import frameView from './views/frame.js';
import captionView from './views/caption.js';
import trainView from './views/train.js';
import settingsView from './views/settings.js';

const STEPS = [
  { id: 'import', label: 'Import', icon: 'photo', view: importView },
  { id: 'select', label: 'Select', icon: 'focus', view: selectView },
  { id: 'frame', label: 'Frame', icon: 'crop', view: frameView },
  { id: 'caption', label: 'Caption', icon: 'text', view: captionView },
  { id: 'train', label: 'Train', icon: 'bolt', view: trainView },
];

let current = null; // { view, cleanup }

function shell() {
  const app = $('#app');
  clear(app,
    h('header', { class: 'masthead' },
      h('a', { class: 'brand', href: '#/', 'aria-label': 'AutoLoRA Studio home' },
        h('img', { src: '/static/mark.svg', alt: '', width: 32, height: 32 }),
        h('span', null, 'AutoLoRA', h('span', null, ' Studio'))),
      h('div', { id: 'project-list', class: 'project-list' }),
      h('div', { class: 'spacer' }),
      h('div', { class: 'status-line', id: 'status-line' }),
      h('a', { class: 'settings-link', href: '#/settings', id: 'settings-link', 'aria-label': 'Settings & models' },
        icon('gear'), h('span', null, 'Settings & models'))),
    h('main', { class: 'main' },
      h('header', { class: 'topbar', id: 'topbar' }),
      h('section', { class: 'view', id: 'view', tabindex: -1 })),
    h('div', { class: 'tray', id: 'tray', 'aria-live': 'polite' }));
}

// --- navigation ---------------------------------------------------------------

function renderProjects() {
  const list = $('#project-list');
  if (!list) return;
  const settings = $('#settings-link');
  const route = parseRoute();
  settings.classList.toggle('active', route.name === 'settings');
  if (route.name === 'home') return clear(list);
  const p = state.project;
  clear(list, h('a', { href: '#/', class: 'back-link', 'aria-label': 'All projects' }, icon('grid'), h('span', null, 'Projects')),
    p && route.name === 'project' ? [
      icon('chevr', 'sm'),
      h('button', { class: 'project-name', onclick: editProjectDialog, title: 'Project settings', 'aria-label': p.name + ' · Project settings' },
        h('strong', null, p.name), icon('gear')),
      h('code', { class: 'trigger' }, p.trigger),
    ] : null);
}

function renderStatus() {
  const line = $('#status-line');
  if (!line || !state.system) return;
  const worker = state.worker || {};
  const gpu = state.system.hardware.gpus[0];
  const device = gpu ? gpu.name.replace('NVIDIA GeForce ', '') : 'CPU';
  const status = state.connected ? 'Local' : 'Reconnecting…';
  clear(line, h('span', { class: 'dot ' + (state.connected ? 'ok' : 'bad') }),
    h('span', null, status), state.connected ? h('span', { class: 'device' }, device) : null,
    worker.state === 'busy' ? h('span', { class: 'pill' }, 'Captioning') : null);
  const setup = $('#setup');
  if (setup && !setup.contains(document.activeElement)) renderSetup(setup);
}

// --- topbar & steps -----------------------------------------------------------

function hasSelection(project) {
  return project?.config.identity?.reference_images?.length > 0;
}

function workflowProgress() {
  let count = 0, issues = 0, framed = 0, captioned = 0;
  for (const image of state.images) {
    if (!image.included) continue;
    count++;
    if (image.crop) framed++;
    if (image.caption) captioned++;
    if (image.warnings.some(w => w.level === 'bad')) issues++;
  }
  const matched = hasSelection(state.project);
  const latest = state.exports[0];
  return {
    import: [!!state.images.length, state.images.length ? plural(state.images.length, 'photo') : 'Add photos'],
    select: [matched, count + (matched ? ' matched' : ' included')],
    frame: [count > 0 && framed === count, issues ? plural(issues, 'issue') : framed + ' framed'],
    caption: [count > 0 && captioned === count, captioned + '/' + count],
    train: [!!latest, latest ? (latest.toolkit ? 'In Toolkit' : 'Exported') : 'Recipe'],
    count,
  };
}

function renderTopbar() {
  const bar = $('#topbar');
  if (!bar) return;
  const route = parseRoute();
  bar.hidden = !state.project || route.name !== 'project';
  if (bar.hidden) return clear(bar);
  const p = state.project;
  const stats = workflowProgress();
  const next = route.check ? STEPS.at(-1) : STEPS[STEPS.findIndex(step => step.id === route.step) + 1];
  const head = $('#view .view-head');
  if (head && next && route.step !== 'train') {
    const button = head.querySelector('.next-step') || h('a', { class: 'btn primary next-step', href: `#/p/${p.id}/${next.id}` },
      `Next · ${next.label}`, icon('chevr'));
    button.hidden = route.step === 'import' ? !state.images.length : !stats.count;
    if (!button.parentNode) head.append(button);
  }
  const key = p.id + '/' + route.step;
  let nav = bar.firstElementChild;
  if (nav?.dataset.key !== key) {
    nav = h('nav', { class: 'steps', 'aria-label': 'Workflow', dataset: { key } }, STEPS.map(step =>
      h('a', { href: `#/p/${p.id}/${step.id}`, class: `step ${route.step === step.id ? 'active' : ''}`,
        'aria-label': step.label, 'aria-current': route.step === step.id ? 'page' : null,
      }, h('span', { class: 'step-num' }),
      h('span', { class: 'step-text' }, h('span', null, step.label), h('small')))));
    clear(bar, nav);
  }
  STEPS.forEach(({ id, icon: glyph }, index) => {
    const [done, label] = stats[id];
    const link = nav.children[index];
    const number = link.firstElementChild;
    if (!number.firstChild || done !== link.classList.contains('done')) {
      link.classList.toggle('done', done);
      clear(number, icon(done && id !== route.step ? 'check' : glyph));
    }
    const status = link.querySelector('small');
    const text = state.images.length || id === 'import' ? label : '';
    if (status.textContent !== text) status.textContent = text;
  });
}

// --- task tray -----------------------------------------------------------------

function renderTray() {
  const tray = $('#tray');
  const tasks = [...state.tasks.values()].sort((a, b) => a.created_at - b.created_at);
  clear(tray, tasks.map(task => {
    const active = task.status === 'running' || task.status === 'queued';
    return h('div', { class: `task ${task.status}` },
      h('div', { class: 'task-head' },
        h('strong', null, task.label || task.kind),
        active ? h('button', { class: 'link-btn', onclick: guard(() => api(`/api/tasks/${task.id}/cancel`, { method: 'POST' })) }, 'Cancel')
          : h('button', { class: 'icon-btn sm', 'aria-label': 'Dismiss', onclick: () => { state.tasks.delete(task.id); renderTray(); } }, icon('x'))),
      active ? progressBar(task.progress, task.total, task.label) : null,
      h('small', { class: task.status === 'failed' ? 'bad-text' : 'muted' },
        task.status === 'failed' ? task.error : task.message));
  }));
}

// --- dialogs ---------------------------------------------------------------------

function triggerSuggestion(name) {
  const base = name.toLowerCase().normalize('NFKD').replace(/[^a-z0-9]+/g, '').slice(0, 10);
  return base ? `ohwx_${base}` : '';
}

function newProjectDialog() {
  const name = h('input', { placeholder: 'e.g. Trail pack', autofocus: true, required: true, autocomplete: 'off', maxlength: 120 });
  const trigger = h('input', { placeholder: 'ohwx_trailpack', autocomplete: 'off', maxlength: 60 });
  const cls = h('input', { placeholder: 'e.g. backpack', required: true, maxlength: 40 });
  const presets = state.system.presets;
  const preset = h('select', null, presets.map(p => h('option', { value: p.key }, `${p.label} — ${p.family}`)));
  preset.value = 'zimage:turbo';
  let edited = false;
  trigger.addEventListener('input', () => { edited = true; });
  name.addEventListener('input', () => { if (!edited) trigger.value = triggerSuggestion(name.value); });
  const form = h('form', { class: 'stack' },
    h('div', { class: 'row-2' },
      h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Name'), name),
      h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Trigger word'), trigger,
        h('span', { class: 'field-hint' }, 'Use this unique phrase in captions and prompts.'))),
    h('div', { class: 'row-2' },
      h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Object type'), cls,
        h('span', { class: 'field-hint' }, 'Use a concrete item, such as a coffee mug or car.')),
      h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Base model'), preset,
        h('span', { class: 'field-hint' }, 'Use the same model for generation. You can change it in Train.'))));
  const dialog = modal({ title: 'New project', body: form, actions: [
    { label: 'Cancel', kind: 'ghost' },
    { label: 'Create', kind: 'primary', submit: true, onClick: async () => {
      try {
        const project = await api('/api/projects', { method: 'POST', body: {
          name: name.value, trigger: trigger.value || triggerSuggestion(name.value), class_word: cls.value, preset: preset.value } });
        await loadProjects();
        location.hash = `#/p/${project.id}/import`;
      } catch (error) { toast(error.message, 'error'); return false; }
    } }] });
  return dialog;
}

function editProjectDialog() {
  const p = state.project;
  const name = h('input', { value: p.name, maxlength: 120 });
  const trigger = h('input', { value: p.trigger, maxlength: 60 });
  const cls = h('input', { value: p.class_word, required: true, maxlength: 40 });
  const settings = modal({ title: 'Project settings', body: h('div', { class: 'stack' },
    h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Name'), name),
    h('div', { class: 'row-2' },
      h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Trigger word'), trigger,
        h('span', { class: 'field-hint' }, 'Existing captions keep the old trigger — use Caption → Find & replace.')),
      h('label', { class: 'field' }, h('span', { class: 'field-label' }, 'Object type'), cls)),
    h('hr'),
    h('button', { class: 'btn danger ghost', onclick: () => deleteProjectDialog(p, settings.close) }, icon('trash'), 'Delete project…')),
  actions: [{ label: 'Cancel', kind: 'ghost' }, { label: 'Save', kind: 'primary', onClick: async () => {
    try {
      if (!cls.reportValidity()) return false;
      const updated = await api(`/api/projects/${p.id}`, { method: 'PATCH', body: { name: name.value, trigger: trigger.value, class_word: cls.value } });
      if (state.pid !== p.id) return;
      setProject(updated);
      renderTopbar(); renderProjects();
    } catch (error) { toast(error.message, 'error'); return false; }
  } }] });
}

function deleteProjectDialog(project, closeSettings) {
  const feedback = h('p', { class: 'bad-text', role: 'alert', hidden: true });
  let pending = false;
  const { dialog } = modal({
    title: 'Delete project?',
    body: h('div', { class: 'stack' },
      h('p', null, 'Permanently delete ', h('strong', { class: 'delete-project-name' }, project.name),
        ' and its photos, captions, and exports from AutoLoRA?'),
      feedback),
    canDismiss: () => !pending,
    actions: [
      { label: 'Cancel', kind: 'ghost', autofocus: true },
      { label: 'Delete project', kind: 'danger', onClick: async (event) => {
        pending = true;
        const confirm = event.currentTarget;
        const buttons = dialog.querySelectorAll('button');
        for (const button of buttons) button.disabled = true;
        feedback.hidden = true;
        try {
          await api(`/api/projects/${project.id}`, { method: 'DELETE' });
        } catch (error) {
          feedback.textContent = error.message;
          feedback.hidden = false;
          pending = false;
          for (const button of buttons) button.disabled = false;
          confirm.focus();
          return false;
        }
        closeSettings();
        forgetProject(project.id);
        toast('Project deleted.', 'ok');
      } },
    ],
  });
}

// --- home -------------------------------------------------------------------------

const createExample = guard(async event => {
  const button = event.currentTarget;
  button.disabled = true;
  try {
    const project = await api('/api/examples/car', { method: 'POST' });
    await loadProjects();
    location.hash = `#/p/${project.id}/import`;
    toast('Example ready. Review the three photos, then try exporting a dataset.', 'ok');
  } finally {
    button.disabled = false;
  }
});

function exampleGallery() {
  const shots = [['side', 'Side view at sunset'], ['front', 'Front three-quarter view'], ['rear', 'Rear three-quarter view']];
  const photo = h('img', { class: 'hero-photo', src: '/static/example/side.webp', alt: shots[0][1] });
  const controls = h('div', { class: 'shots', role: 'group', 'aria-label': 'Example photos' });
  for (const [name, label] of shots) {
    const src = `/static/example/${name}.webp`;
    const button = h('button', { 'aria-label': label, title: label, 'aria-pressed': String(name === 'side'),
      onclick: () => {
        photo.src = src;
        photo.alt = label;
        for (const other of controls.children) other.setAttribute('aria-pressed', String(other === button));
      } }, h('img', { src, alt: '' }));
    controls.append(button);
  }
  return h('div', { class: 'gallery' }, photo, controls);
}

function homeView(root) {
  const projects = state.projects;
  const setup = h('section', { id: 'setup', class: 'setup', 'aria-label': 'Local setup' });
  const create = h('button', { class: 'btn primary lg', onclick: newProjectDialog }, icon('plus'), 'New project');
  const example = h('button', { class: 'btn lg', onclick: createExample }, 'Try car example', icon('arrow'));
  const guide = ['Add 15–40 photos from different angles.', 'Keep only photos of the same object.',
    'Adjust crops to keep the object in view.', 'Describe the scene, angle and lighting.', 'Export a dataset or send it to AI Toolkit.'];
  clear(root, h('div', { class: 'home' },
    projects.length ? [
      h('div', { class: 'view-head' }, h('h1', null, 'Projects'), h('div', { class: 'row' }, example, create)),
      h('div', { class: 'project-cards' }, projects.map(projectCard)),
    ] : [
      h('section', { class: 'hero' }, exampleGallery(),
        h('div', { class: 'hero-copy' },
          h('h1', null, 'Train a LoRA for ', h('span', null, 'your product')),
          h('p', null, 'Start with photos of one item, from a coffee mug to a car. Review crops and captions locally, then train with AI Toolkit.'),
          h('div', { class: 'row' }, create, example))),
      h('section', { class: 'workflow' }, h('h2', null, 'How it works'),
        h('ol', null, STEPS.map((step, i) => h('li', null,
          h('div', { class: 'flow-icon' }, icon(step.icon)),
          h('h3', null, step.label), h('p', null, guide[i]))))),
    ], setup));
  renderSetup(setup);
}

function projectCard(p) {
  let step;
  try { step = localStorage.getItem('step-' + p.id); } catch { /* Storage may be disabled. */ }
  if (step === 'identity') step = 'select'; // Resume projects from earlier releases.
  if (!STEPS.some(s => s.id === step) || !p.image_count) step = 'import';
  return h('a', { class: 'project-card', href: `#/p/${p.id}/${step}` },
    h('div', { class: 'project-cover' }, p.cover_id
      ? lazyImg(`/api/projects/${p.id}/images/${p.cover_id}/thumb`) : icon('photo', 'xl')),
    h('div', { class: 'project-card-body' },
      h('div', { class: 'row between' }, h('strong', null, p.name), h('small', null, ago(p.updated_at))),
      h('p', { class: 'muted' }, `${plural(p.included_count, 'photo')} · ${p.captioned_count} captioned`)));
}

function renderSetup(el) {
  const sys = state.system;
  const ready = (glyph, label, value, section, ok) => h('a', { class: 'setup-item', href: '#/settings/' + section },
    icon(glyph), h('div', null, h('strong', null, label), h('small', { class: ok ? 'ok-text' : 'muted' }, value)), icon('chevr'));
  clear(el, h('div', { class: 'row' }, h('h2', null, 'Local setup'), h('span', { class: 'muted small' }, 'Optional')),
    h('div', { class: 'setup-list' },
      ready('focus', 'Object matching', sys.subjects_ready && sys.settings.caption_python ? 'Ready' : 'Manual selection', 'matching', sys.subjects_ready && sys.settings.caption_python),
      ready('sparkle', 'Auto-captioning', sys.caption.ready ? (sys.caption.backend === 'local' ? 'Local model' : 'Vision server') : 'Manual captions', 'captions', sys.caption.ready),
      ready('cpu', 'AI Toolkit', sys.toolkit.online ? 'Connected' : 'Export ZIP to train elsewhere', 'toolkit', sys.toolkit.online)));
}

function debounceFrame(fn) {
  let scheduled = false;
  return () => {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(() => { scheduled = false; fn(); });
  };
}

// --- routing ------------------------------------------------------------------------

function parseRoute() {
  const parts = location.hash.replace(/^#\/?/, '').split('/').filter(Boolean);
  if (parts[2] === 'identity') parts[2] = 'select';
  if (parts[0] === 'p' && /^[a-zA-Z0-9_-]{1,80}$/.test(parts[1] || '')) return { name: 'project', pid: parts[1], check: parts[3], step: STEPS.some(s => s.id === parts[2]) ? parts[2] : 'import' };
  if (parts[0] === 'settings') return { name: 'settings' };
  return { name: 'home' };
}
const currentStep = () => parseRoute().step || 'import';

let navigation = 0;
let leaving;
async function route() {
  const token = ++navigation;
  const r = parseRoute();
  const root = $('#view');
  if (current) leaving = current.cleanup?.();
  current = null;
  try {
    // Let pending edits finish before reading the next step's snapshot.
    if (leaving) await leaving;
    if (token !== navigation) return;
    state.reviewIds = null;
    if (r.name === 'project') {
      if (state.pid !== r.pid || !state.project) {
        clear(root, h('div', { class: 'loading' }, h('div', { class: 'spinner' })));
        const loaded = await loadProject(r.pid);
        if (!loaded) return;
      }
      const step = STEPS.find(s => s.id === r.step);
      try { localStorage.setItem('step-' + r.pid, r.step); } catch { /* Storage may be disabled. */ }
      document.title = `${step.label} · ${state.project.name} — AutoLoRA`;
      clear(root);
      root.dataset.view = step.id;
      let review;
      if (r.check) {
        const checks = await api(`/api/projects/${r.pid}/checks`);
        if (token !== navigation) return;
        review = checks.find(c => c.code === r.check && c.image_ids);
        if (review) state.reviewIds = new Set(review.image_ids);
      }
      current = { view: step.view, cleanup: step.view.mount(root) };
      if (review) root.querySelector('.view-head').after(
        h('div', { class: 'review-note row between' }, h('span', null, review.text),
          h('a', { href: `#/p/${r.pid}/${step.id}` }, 'Show all photos')));
    } else if (r.name === 'settings') {
      clearProject();
      document.title = 'Settings — AutoLoRA';
      clear(root); root.dataset.view = 'settings';
      current = { view: settingsView, cleanup: settingsView.mount(root) };
    } else {
      clearProject();
      document.title = 'AutoLoRA Studio · Object LoRAs';
      root.dataset.view = 'home';
      homeView(root);
    }
  } catch (error) {
    if (token !== navigation) return;
    clear(root, h('div', { class: 'empty' }, h('h2', null, 'Something went wrong'), h('p', { class: 'muted' }, error.message),
      h('a', { class: 'btn', href: '#/' }, 'Back to projects')));
  }
  renderTopbar();
  renderProjects();
  root.scrollTo({ top: 0, behavior: 'instant' });
}

async function boot() {
  shell();
  try {
    await Promise.all([loadSystem(), loadProjects()]);
  } catch (error) {
    clear($('#view'), h('div', { class: 'empty' }, h('h2', null, 'Cannot reach AutoLoRA'), h('p', { class: 'muted' }, error.message)));
    return;
  }
  connectEvents();
  const topbarUpdate = debounceFrame(renderTopbar);
  on((type, payload, changes) => {
    if (['project-meta', 'refresh'].includes(type)) renderProjects();
    if (type === 'project-deleted') {
      try { localStorage.removeItem('step-' + payload); } catch { /* Storage may be disabled. */ }
    }
    if (type === 'projects' && parseRoute().name === 'home' && (state.projects.length || !$('.hero'))) homeView($('#view'));
    if (type === 'project-deleted' && parseRoute().pid === payload) location.replace('#/');
    if (['images', 'refresh', 'project', 'project-meta', 'exports'].includes(type)) topbarUpdate();
    if (['task', 'tasks'].includes(type)) renderTray();
    if (['system', 'worker', 'connection'].includes(type)) renderStatus();
    if (current?.view.onEvent) current.view.onEvent(type, payload, changes);
  });
  renderStatus();
  renderTray();
  window.addEventListener('hashchange', route);
  route();
  // Keep runtime badges fresh (toolkit online, GPU) without hammering anything.
  setInterval(() => { if (!document.hidden) loadSystem().catch(() => {}); }, 15000);
}

export { STEPS, newProjectDialog, renderTopbar };
boot();
