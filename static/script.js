const form = document.getElementById('predictForm');
const resultArea = document.getElementById('resultArea');
const analyzeBtn = document.getElementById('analyzeBtn');

function renderResult(data) {
  const isEdible = data.label === 'edible';
  const pct = data.poisonous_probability; // gauge always shows poison risk
  const color = isEdible ? 'var(--success)' : 'var(--danger)';
  const verdictClass = isEdible ? 'positive' : 'negative';
  const verdictText = isEdible ? 'Likely Edible' : 'Likely Poisonous';

  resultArea.innerHTML = `
    <div class="gauge-wrap">
      <div class="gauge" style="--pct:${pct}; --gauge-color:${color};">
        <div class="gauge-inner">
          <div class="gauge-value">${pct}%</div>
          <div class="gauge-label">Poison risk</div>
        </div>
      </div>
      <div class="verdict ${verdictClass}">${verdictText}</div>
      <div class="result-detail">
        <div class="result-row"><span>P(edible)</span><span>${data.edible_probability}%</span></div>
        <div class="result-row"><span>P(poisonous)</span><span>${data.poisonous_probability}%</span></div>
      </div>
    </div>
  `;
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = '<span class="spinner"></span>Checking...';

  const formData = new FormData(form);
  const payload = {};
  for (const [key, value] of formData.entries()) {
    payload[key] = value;
  }

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    renderResult(data);
  } catch (err) {
    resultArea.innerHTML = `<div class="result-empty">Something went wrong reaching the model: ${err}</div>`;
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = 'Check Mushroom';
  }
});

async function loadSample(kind) {
  const res = await fetch(`/sample/${kind}`);
  const data = await res.json();
  for (const [key, value] of Object.entries(data)) {
    const select = document.getElementById(key);
    if (select) select.value = value;
  }
}

document.getElementById('loadEdible').addEventListener('click', () => loadSample('edible'));
document.getElementById('loadPoisonous').addEventListener('click', () => loadSample('poisonous'));
