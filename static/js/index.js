'use strict';
const content = window.CIVI_CONTENT;

// Camera controls use crops of the same recorded K4 frame.
document.querySelectorAll('[data-camera]').forEach(button => {
  button.addEventListener('click', () => {
    const camera = button.dataset.camera;
    document.querySelectorAll('[data-camera]').forEach(control => {
      control.setAttribute('aria-pressed', String(control === button));
    });
    const descriptions = { original: 'Original RGB', mask: 'Predicted response mask', residual: 'Signed RGB residual', rendered: 'Contact-informed RGB' };
    document.querySelectorAll('[data-render]').forEach(img => {
      img.src = `static/images/civi/k4-${camera}-${img.dataset.render}.webp`;
      img.alt = `${descriptions[img.dataset.render]} from the ${camera === 'side' ? 'external' : 'wrist'} camera`;
    });
  });
});

// Results support both mouse and keyboard navigation.
const tabs = [...document.querySelectorAll('[role="tab"]')];
function selectTab(selected, focus = false) {
  tabs.forEach(tab => {
    const active = selected === tab;
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
    document.getElementById(tab.getAttribute('aria-controls')).hidden = !active;
  });
  if (focus) selected.focus();
}
tabs.forEach((tab, index) => {
  tab.addEventListener('click', () => selectTab(tab));
  tab.addEventListener('keydown', event => {
    let next;
    if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
    else if (event.key === 'ArrowLeft') next = (index + tabs.length - 1) % tabs.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = tabs.length - 1;
    else return;
    event.preventDefault();
    selectTab(tabs[next], true);
  });
});

const table = document.getElementById('k4-table');
content.k4.forEach(result => {
  const row = document.createElement('tr');
  if (result.family === 'civi') row.className = 'civi-row';
  const name = document.createElement('th');
  name.scope = 'row';
  name.textContent = result.name;
  const score = document.createElement('td');
  score.textContent = result.score === null ? '—' : `${result.score.toFixed(2)}%`;
  const count = document.createElement('td');
  count.textContent = result.count || '—';
  row.append(name, score, count);
  table.append(row);
});

function updateChart() {
  const key = document.getElementById('backbone').value;
  const data = content.comparisons[key];
  const labels = { dino: ['DP DINO', 'CIVI-DP DINO'], imagenet: ['ImageNet DP-T', 'CIVI-DP ImageNet'], pi0: ['π₀', 'CIVI-π₀'] };
  ['baseline', 'civi'].forEach((name, index) => {
    document.getElementById(`${name}-label`).textContent = labels[key][index];
    document.getElementById(`${name}-score`).textContent = `${data[name].toFixed(2)}%`;
    document.getElementById(`${name}-bar`).style.width = `${data[name]}%`;
  });
  document.getElementById('chart-gain').textContent = `+${(data.civi - data.baseline).toFixed(2)} pp`;
}
document.getElementById('backbone').addEventListener('change', updateChart);
updateChart();

// Empty video paths keep the intentional covers. Add a path in content.js to activate.
document.querySelectorAll('[data-video-slot]').forEach(slot => {
  const source = content.videos[slot.dataset.videoSlot];
  if (!source) return;
  const video = document.createElement('video');
  const cover = slot.querySelector('img');
  video.controls = true;
  video.playsInline = true;
  video.preload = 'metadata';
  video.setAttribute('aria-label', `${slot.dataset.videoSlot} experiment video`);
  if (cover) video.poster = cover.src;
  video.src = source;
  slot.replaceChildren(video);
  slot.classList.add('has-video');
});
