'use strict';
const one = selector => document.querySelector(selector);
const all = selector => Array.from(document.querySelectorAll(selector));

function choose(attribute, update) {
  const buttons = all('[data-' + attribute + ']').filter(el => el.tagName === 'BUTTON');
  buttons.forEach(button => button.addEventListener('click', () => {
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b === button)));
    update(button.dataset[attribute]);
  }));
}

const header = one('.site');
const nav = one('#nav');
const menu = one('.menu');
function menuState(open) {
  menu.setAttribute('aria-expanded', String(open));
  nav.classList.toggle('open', open);
}
menu.addEventListener('click', () => menuState(!nav.classList.contains('open')));
document.addEventListener('click', e => {
  if (!menu.contains(e.target)) menuState(false);
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && nav.classList.contains('open')) {
    menuState(false);
    menu.focus();
  }
});
const links = all('#nav a');
function highlightSection() {
  const last = window.scrollY + window.innerHeight > document.documentElement.scrollHeight - 3;
  const active = links.filter(a => one(a.hash).getBoundingClientRect().top < header.offsetHeight + 140).pop();
  links.forEach(a => {
    const current = a === (last ? links[links.length - 1] : active);
    a.classList.toggle('active', current);
    if (current) a.setAttribute('aria-current', 'location');
    else a.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll', highlightSection, {passive: true});
window.addEventListener('resize', highlightSection);
highlightSection();

choose('cam', view => {
  all('.still').forEach(button => {
    const image = button.querySelector('img');
    image.src = 'assets/k4-' + view + '-' + button.dataset.asset + '.webp';
    image.alt = button.getAttribute('aria-label').replace('Enlarge ', '') + ' from the K4 ' + view + ' camera';
  });
});

const box = one('#lightbox');
const full = box.querySelector('img');
function enlarge(src, title, square) {
  full.classList.toggle('square', square);
  full.src = src;
  full.alt = title;
  one('#light-title').textContent = title;
  box.showModal();
}
all('.still').forEach(button => button.addEventListener('click', () => {
  const image = button.querySelector('img');
  enlarge(image.src, image.alt, true);
}));
all('[data-large]').forEach(link => link.addEventListener('click', e => {
  if (e.metaKey || e.ctrlKey || e.shiftKey) return;
  e.preventDefault();
  enlarge(link.href, link.dataset.large, false);
}));
box.querySelector('button').addEventListener('click', () => box.close());
box.addEventListener('click', e => {
  if (e.target === box) box.close();
});

const split = one('#split');
const slider = one('#split input');
function compare() {
  const n = Number(slider.value);
  split.style.setProperty('--pct', n + '%');
  slider.setAttribute('aria-valuetext', n + '% RGB, ' + (100 - n) + '% CIVI');
  one('#split .l').hidden = n < 22;
  one('#split .r').hidden = n > 78;
}
slider.addEventListener('input', compare);
choose('scene', scene => {
  split.dataset.scene = scene;
  one('#context').textContent = scene === 'k4'
    ? 'The earlier K4 renderer limits the size and extent of its edits. Compare the texture around the robot and drawer in the two camera views.'
    : 'The Weight Sort renderer can change the entire image during contact. It learns to match the teacher’s feature response, so the colors can change substantially.';
});
choose('view', view => { split.dataset.view = view; });
compare();

// Column order and pixel positions follow Figure 4. Read success counts from Table 2.
const goals = [
  'The robot must fully toggle the circuit breaker.',
  'The robot must remove all target markings from the board.',
  'The robot must peel more than 8 cm of cucumber skin.'
];
const columns = [35, 313, 591];
function showTask(id) {
  const name = one('button[data-task="' + id + '"]').textContent;
  const row = all('#real tbody tr').find(tr => tr.cells[0].textContent === name);
  const counts = Array.from(row.cells).slice(1,5).map(td => Number(td.textContent));
  one('.film').style.setProperty('--tx', 100 * columns[id] / (860 - 269) + '%');
  one('#task-name').textContent = name;
  one('#goal').textContent = goals[id];
  const plots = ['π₀', 'Diffusion Policy'].map((policy, index) => {
    const plot = document.createElement('div');
    plot.className = 'plot';
    const label = document.createElement('strong');
    label.textContent = policy;
    plot.append(label);
    ['RGB','CIVI'].forEach((setting, i) => {
      const n = counts[index * 2 + i];
      const bar = document.createElement('div');
      bar.className = 'bar';
      bar.setAttribute('role', 'img');
      bar.setAttribute('aria-label', setting + ', ' + n + ' successes out of 20');
      bar.style.setProperty('--w', n * 5 + '%');
      bar.append(document.createElement('i'), n + '/20');
      plot.append(bar);
    });
    return plot;
  });
  one('#bars').replaceChildren(...plots);
}
choose('task', showTask);
showTask('0');
choose('set', set => {
  one('#real').hidden = set !== 'real';
  one('#sim').hidden = set !== 'sim';
});

let reset;
one('#copy').addEventListener('click', async () => {
  const bib = one('#bib');
  const label = one('#copy span');
  clearTimeout(reset);
  try {
    await navigator.clipboard.writeText(bib.textContent);
    label.textContent = 'Copied';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(bib);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    label.textContent = 'Selected for copy';
  }
  reset = setTimeout(() => { label.textContent = 'Copy BibTeX'; }, 2600);
});
