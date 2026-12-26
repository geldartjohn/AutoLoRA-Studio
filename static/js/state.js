// Global app state + server-sent events. Views subscribe with on().
import { api, debounce } from './lib.js';

export const state = {
  system: null,
  projects: [],
  pid: null,
  project: null,
  images: [],          // ordered rows
  byId: new Map(),
  reviewIds: null,
  exports: [],
  tasks: new Map(),
  worker: null,
  connected: false,
};

const listeners = new Set();
export function on(fn) { listeners.add(fn); return () => listeners.delete(fn); }
export function emit(type, payload, changes) {
  for (const fn of [...listeners]) {
    try { fn(type, payload, changes); } catch (e) { console.error(e); }
  }
}

let systemToken = 0;
export async function loadSystem() {
  const token = ++systemToken;
  const data = await api('/api/system');
  if (token !== systemToken && state.system) return state.system;
  state.system = data;
  state.worker = state.system.caption.worker;
  for (const task of state.system.tasks) state.tasks.set(task.id, task);
  emit('system');
  return state.system;
}

let projectsToken = 0;
export async function loadProjects() {
  const token = ++projectsToken;
  const projects = await api('/api/projects');
  if (token === projectsToken) {
    state.projects = projects;
    emit('projects');
  }
  return state.projects;
}

let loadToken = 0;
export async function loadProject(pid) {
  const token = ++loadToken;
  const data = await api(`/api/projects/${pid}`);
  if (token !== loadToken) return null; // a newer navigation won
  state.pid = pid;
  state.project = data.project;
  setImages(data.images);
  state.exports = data.exports;
  for (const task of data.tasks) state.tasks.set(task.id, task);
  emit('project');
  return data;
}

export function clearProject() {
  ++loadToken;
  state.pid = null;
  state.project = null;
  setImages([]);
  state.exports = [];
}

export function forgetProject(pid) {
  ++projectsToken;
  state.projects = state.projects.filter(p => p.id !== pid);
  for (const [id, task] of state.tasks) {
    if (task.project_id === pid) state.tasks.delete(id);
  }
  emit('project-deleted', pid);
  emit('projects');
  emit('tasks');
  reloadProjects();
}

export function reviewImages() {
  return state.reviewIds ? state.images.filter(i => state.reviewIds.has(i.id)) : state.images;
}

let revision = 0;
function setImages(rows) {
  revision++;
  state.images = rows;
  state.byId = new Map(rows.map(r => [r.id, r]));
}

export function patchImages(rows) {
  revision++;
  // SSE supplies full rows, even for one checkbox. Track shallow differences
  // so views keyed by scalar fields can skip unrelated edits entirely.
  const changes = new Set();
  let reorder = false;
  for (const row of rows) {
    const current = state.byId.get(row.id);
    if (current) {
      for (const key in row) if (current[key] !== row[key]) changes.add(key);
      if (current.position !== row.position) reorder = true;
      Object.assign(current, row);
    } else {
      // Most upload batches append in order. Sort only when concurrent
      // batches arrive out of order or the server moves an existing row.
      if (row.position < state.images.at(-1)?.position) reorder = true;
      changes.add('id');
      state.images.push(row);
      state.byId.set(row.id, row);
    }
  }
  if (reorder) state.images.sort((a, b) => a.position - b.position);
  emit('images', rows, changes);
  reloadProjects();
}

export function setProject(project) {
  revision++;
  state.project = project;
  const summary = state.projects.find(p => p.id === project.id);
  if (summary) Object.assign(summary, { name: project.name, trigger: project.trigger });
  emit('project-meta');
}

const refresh = debounce(async () => {
  if (!state.pid) return;
  const start = revision;
  const data = await api(`/api/projects/${state.pid}`).catch(() => null);
  if (!data || data.project.id !== state.pid) return;
  if (revision !== start) return refresh();
  state.project = data.project;
  setImages(data.images);
  state.exports = data.exports;
  emit('refresh');
}, 120);

export const reloadProject = () => refresh();
export const reloadProjects = debounce(() => loadProjects().catch(() => {}), 400);

export function connectEvents() {
  let source;
  let retry = 500;
  const open = () => {
    source = new EventSource('/api/events');
    source.onopen = () => { state.connected = true; retry = 500; emit('connection', true); };
    source.onerror = () => {
      state.connected = false;
      emit('connection', false);
      source.close();
      setTimeout(open, retry);
      retry = Math.min(retry * 2, 8000);
    };
    source.onmessage = (event) => {
      const message = JSON.parse(event.data);
      switch (message.type) {
        case 'hello':
          state.worker = message.worker;
          for (const [id, task] of state.tasks) {
            if (task.status === 'queued' || task.status === 'running') state.tasks.delete(id);
          }
          for (const task of message.tasks) state.tasks.set(task.id, task);
          reloadProjects();
          if (state.pid) refresh(); // catch up on anything missed while disconnected
          emit('tasks');
          break;
        case 'task': {
          const task = message.task;
          state.tasks.set(task.id, task);
          emit('task', task);
          if (['completed', 'failed', 'cancelled'].includes(task.status)) {
            reloadProjects();
            setTimeout(() => {
              state.tasks.delete(task.id);
              emit('tasks');
            }, task.status === 'failed' ? 15000 : 4000);
          }
          break;
        }
        case 'images':
          if (message.project_id === state.pid) patchImages(message.images);
          break;
        case 'image':
          break; // superseded by 'images'
        case 'refresh':
          if (message.project_id === state.pid) {
            // User actions are already committed. Only debounce background batches.
            if (['identity', 'resolution'].includes(message.reason)) refresh.flush();
            else refresh();
          }
          reloadProjects();
          break;
        case 'project-deleted':
          forgetProject(message.project_id);
          break;
        case 'worker':
          state.worker = message.worker;
          emit('worker', message.worker);
          break;
      }
    };
  };
  open();
}

export function projectTasks(kind) {
  return [...state.tasks.values()].filter(t => t.project_id === state.pid && (!kind || t.kind === kind)
    && (t.status === 'queued' || t.status === 'running'));
}

export function included() { return state.images.filter(i => i.included); }
