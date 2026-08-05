const state = { data: null, selectedTask: null };

const esc = value => String(value ?? '').replace(/[&<>"']/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[char]));

const pretty = value => esc(JSON.stringify(value ?? null, null, 2));
const actionName = step => step.command?.action || (step.step_idx === 0 ? 'reset' : 'step');

function renderMedia(media) {
  if (!media?.length) return '<p class="empty">No image.</p>';
  return `<div class="media-grid">${media.map(item => `<figure>
    <a href="${esc(item.url)}" target="_blank" rel="noreferrer">
      <img src="${esc(item.url)}" alt="${esc(item.label)}" loading="lazy">
    </a>
    <figcaption>${esc(item.label)} · ${(Number(item.bytes) / 1024).toFixed(1)} KiB</figcaption>
  </figure>`).join('')}</div>`;
}

function renderStep(step, index) {
  const name = actionName(step);
  const signal = step.official_success ? 'success' : step.truncated ? 'truncated' : `${step.elapsed_s ?? '—'} s`;
  return `<details class="step" ${index === 0 ? 'open' : ''}>
    <summary>
      <span class="step-index">${String(step.step_idx).padStart(2, '0')}</span>
      <strong>${esc(name)}</strong>
      <small>${esc(signal)}</small>
    </summary>
    <div class="step-body">
      ${renderMedia(step.media)}
      <div class="evidence-grid">
        <section><h4>Command</h4><pre>${pretty(step.command)}</pre></section>
        <section><h4>Result</h4><pre>${pretty(step.result)}</pre></section>
        <section><h4>State</h4><pre>${pretty(step.robot_state)}</pre></section>
        <section><h4>Signals</h4><pre>${pretty({
          official_success: step.official_success,
          episode_truncated: step.truncated,
          task_language: step.task_language,
        })}</pre></section>
      </div>
    </div>
  </details>`;
}

function renderRun(run) {
  const panel = document.querySelector('#run-panel');
  const success = run.official_success;
  panel.innerHTML = `<header class="run-head">
    <div>
      <p class="kicker">TASK ${String(run.task).padStart(2, '0')} · SEED ${run.seed} · ATTEMPT 1/1 · ${run.driver_states} STEPS</p>
      <h2>${esc(run.task_language)}</h2>
      <p class="run-meta">NO MEMORY · NO RETRY · summary match: ${run.verdict_matches_summary ? 'yes' : 'no'}</p>
    </div>
    <span class="verdict ${success ? 'success' : ''}">${esc(run.verdict.replaceAll('_', ' '))}</span>
  </header>
  ${run.video_url ? `<div class="video-shell">
    <video controls preload="metadata" src="${esc(run.video_url)}"></video>
    <div class="video-label">${run.video_kind === 'step_replay' ? 'STEP REPLAY · SAVED STATES · NOT CONTINUOUS' : 'CONTINUOUS EPISODE'}</div>
  </div>` : '<p class="missing-video">No episode video.</p>'}
  <section class="timeline"><h3>STEPS</h3>${run.steps.map(renderStep).join('')}</section>
  <details class="audit"><summary>run JSON</summary><pre>${pretty(run.audit)}</pre></details>`;
}

function selectTask(task) {
  state.selectedTask = task;
  document.querySelectorAll('.task-button').forEach(button => {
    button.classList.toggle('active', Number(button.dataset.task) === task);
  });
  const run = state.data.runs.find(item => item.task === task);
  if (run) renderRun(run);
}

function renderCampaign(data) {
  state.data = data;
  document.querySelector('#claim').textContent = `ONE EPISODE PER TASK · NO CROSS-EPISODE MEMORY · NO EPISODE RETRY · ${data.official_successes}/${data.runs.length} SINGLE-PASS RESULT`;
  document.querySelector('#completed').textContent = data.completed_scenes;
  document.querySelector('#successes').textContent = data.official_successes;
  document.querySelector('#failures').textContent = data.official_failures;
  document.querySelector('#fraction').textContent = `${Math.round(data.diagnostic_success_fraction * 100)}%`;
  document.querySelector('#task-list').innerHTML = data.runs.map(run => `<button class="task-button" data-task="${run.task}" role="option">
    <span class="task-number">T${String(run.task).padStart(2, '0')}</span>
    <span class="task-title">${esc(run.task_language)}</span>
    <span class="task-dot ${run.official_success ? 'success' : ''}" aria-label="${esc(run.verdict)}"></span>
  </button>`).join('');
  document.querySelectorAll('.task-button').forEach(button => {
    button.addEventListener('click', () => selectTask(Number(button.dataset.task)));
  });
  const requested = Number(new URLSearchParams(location.search).get('task'));
  selectTask(data.runs.some(run => run.task === requested) ? requested : data.runs[0]?.task);
}

fetch('/api/exp00b')
  .then(response => {
    if (!response.ok) throw new Error(`Viewer API returned ${response.status}`);
    return response.json();
  })
  .then(renderCampaign)
  .catch(error => {
    document.querySelector('#run-panel').innerHTML = `<div class="empty">${esc(error.message)}<br>Check --summary.</div>`;
  });

window.addEventListener('keydown', event => {
  if (!state.data || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
  const index = state.data.runs.findIndex(run => run.task === state.selectedTask);
  const delta = event.key === 'ArrowRight' ? 1 : -1;
  const next = state.data.runs[(index + delta + state.data.runs.length) % state.data.runs.length];
  selectTask(next.task);
});
