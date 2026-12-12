// RealImpact reference player and blind listening test.
const $ = id => document.getElementById(id);

export function setupListening(acoustic) {
  const refs = acoustic.realRefs.refs;
  const grid = $('ab-cards');
  const titles = refs.map(ref => {
    const title = ref.title.replace(/ \(#\d+\)$/, '');
    return title[0].toUpperCase() + title.slice(1);
  });
  const labels = { real: 'Recorded', sim: 'Simulated', raw: 'Raw' };

  refs.forEach((ref, i) => {
    const row = document.createElement('div');
    row.className = 'row sample';
    const title = document.createElement('span');
    const swatch = document.createElement('i');
    swatch.className = ref.material;
    title.append(swatch, titles[i]);
    const clips = document.createElement('div');
    clips.className = 'clips';
    for (const [kind, label] of Object.entries(labels)) {
      const btn = document.createElement('button');
      btn.setAttribute('data-play-' + kind, i);
      btn.setAttribute('aria-label', label + ' ' + titles[i].toLowerCase());
      btn.innerHTML = '<svg><use href="#play"/></svg>' + label;
      btn.addEventListener('click', () => play(i, kind, btn));
      clips.append(btn);
    }
    row.append(title, clips);
    grid.append(row);
    const score = $('scores').insertRow();
    score.insertCell().textContent = ref.title[0].toUpperCase() + ref.title.slice(1);
    for (const metric of ['mr_stft', 'log_gamma']) {
      score.insertCell().textContent = ref[metric + '_base'].toFixed(2) + ' → ' + ref[metric + '_neural'].toFixed(2);
    }
  });

  const status = $('blind-status');
  const playButton = $('blind-play');
  const guesses = [$('blind-real'), $('blind-sim')];
  let mystery = null;
  let total = 0, right = 0;
  let activeClip = null;
  let request = 0;

  function clearIndicator() {
    activeClip?.classList.remove('playing');
    activeClip = null;
  }

  async function play(index, kind, button) {
    if (acoustic.muted) {
      $('listen-unmute').focus();
      return false;
    }
    const id = ++request;
    clearIndicator();
    try {
      const played = await (kind === 'real'
        ? acoustic.playRealRef(index)
        : acoustic.playSimRef(index, kind === 'sim'));
      if (!played || id !== request) return false;
      button.classList.add('playing');
      activeClip = button;
      acoustic._refSource.addEventListener('ended', () => {
        if (id === request) clearIndicator();
      }, { once: true });
      return true;
    } catch (error) {
      console.error('Reference playback failed', error);
      status.textContent = 'Audio couldn’t start. Try playing the sound again.';
      return false;
    }
  }

  playButton.addEventListener('click', async () => {
    if (!mystery) {
      mystery = {
        index: Math.floor(Math.random() * refs.length),
        kind: Math.random() < 0.5 ? 'real' : 'sim',
      };
    }
    const hit = mystery;
    if (!await play(hit.index, hit.kind, playButton) || hit !== mystery) return;
    for (const button of guesses) button.disabled = false;
    status.textContent = titles[hit.index] + ' · Was that a recording or a simulation?';
    playButton.querySelector('span').textContent = 'Replay';
  });

  guesses.forEach((button, i) => button.addEventListener('click', () => {
    if (!mystery) return;
    total++;
    const real = mystery.kind === 'real';
    const correct = real === (i === 0);
    if (correct) right++;
    const answer = real ? 'a recording' : 'a simulation';
    status.textContent = (correct ? 'Correct! ' : '') + 'That was ' + answer + ' of the ' + titles[mystery.index].toLowerCase() + '.';
    $('blind-score').textContent = right + ' / ' + total + ' correct';
    mystery = null;
    for (const guess of guesses) guess.disabled = true;
    playButton.querySelector('span').textContent = 'Next sound';
    playButton.focus({ preventScroll: true });
  }));

  $('real-vs-sim').addEventListener('close', () => {
    request++;
    clearIndicator();
    acoustic.clearAll();
  });
}
