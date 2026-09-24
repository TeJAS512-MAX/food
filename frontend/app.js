const API = 'http://127.0.0.1:8001';
const form = document.querySelector('#predict-form');
const fileInput = document.querySelector('#image-file');
const dropzone = document.querySelector('.dropzone');
const fileName = document.querySelector('#file-name');
const statusBox = document.querySelector('#status');
const result = document.querySelector('#result');
const submitButton = form.querySelector('button');
const previewWrap = document.querySelector('#preview-wrap');
const preview = document.querySelector('#preview');
const confidenceBar = document.querySelector('#confidence-bar');
const predictionNote = document.querySelector('#prediction-note');
const fakeProbabilityBar = document.querySelector('#fake-probability-bar');
const realProbabilityBar = document.querySelector('#real-probability-bar');
const fakeProbability = document.querySelector('#fake-probability');
const realProbability = document.querySelector('#real-probability');
const metricTotal = document.querySelector('#metric-total');
const metricReal = document.querySelector('#metric-real');
const metricFake = document.querySelector('#metric-fake');
const metricConfidence = document.querySelector('#metric-confidence');
function showSelectedFile(file) {
  fileName.textContent = file?.name || 'Drop a face image here';
  if (!file) { previewWrap.classList.add('hidden'); return; }
  preview.src = URL.createObjectURL(file);
  previewWrap.classList.remove('hidden');
}
fileInput.addEventListener('change', () => showSelectedFile(fileInput.files[0]));
['dragenter', 'dragover'].forEach(name => dropzone.addEventListener(name, event => { event.preventDefault(); dropzone.classList.add('dragging'); }));
['dragleave', 'drop'].forEach(name => dropzone.addEventListener(name, event => { event.preventDefault(); dropzone.classList.remove('dragging'); }));
dropzone.addEventListener('drop', event => { fileInput.files = event.dataTransfer.files; showSelectedFile(fileInput.files[0]); });
form.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!fileInput.files[0]) return;
  statusBox.textContent = 'Analyzing on CPU...'; result.classList.add('hidden'); submitButton.disabled = true;
  const body = new FormData(); body.append('file', fileInput.files[0]);
  try {
    const response = await fetch(`${API}/predict`, { method: 'POST', body });
    const responseText = await response.text();
    let data;
    try { data = JSON.parse(responseText); }
    catch { throw new Error(`Server error (${response.status}). Restart the API and check its terminal.`); }
    if (!response.ok) throw new Error(data.detail || 'Prediction failed');
    document.querySelector('#label').textContent = data.uncertain ? 'UNCERTAIN' : data.label;
    document.querySelector('#label').className = data.uncertain ? 'uncertain' : data.label.toLowerCase();
    const confidencePercent = data.confidence * 100;
    document.querySelector('#confidence').textContent = `${confidencePercent.toFixed(1)}%`;
    confidenceBar.style.width = `${confidencePercent}%`;
    confidenceBar.className = data.label.toLowerCase();
    const fakePercent = data.fake_probability * 100;
    const realPercent = data.real_probability * 100;
    fakeProbability.textContent = `${fakePercent.toFixed(1)}%`;
    realProbability.textContent = `${realPercent.toFixed(1)}%`;
    fakeProbabilityBar.style.width = `${fakePercent}%`;
    realProbabilityBar.style.width = `${realPercent}%`;
    predictionNote.textContent = data.uncertain ? `Best signal: ${data.label}. Needs review below 60%.` : `Fake threshold: ${(data.fake_threshold * 100).toFixed(0)}%.`;
    document.querySelector('#heatmap').src = `data:image/jpeg;base64,${data.heatmap}`;
    result.classList.remove('hidden'); statusBox.textContent = data.logged_to_mongodb ? 'Prediction logged to MongoDB.' : 'Prediction complete. MongoDB is not configured.';
    loadHistory();
    loadStats();
  } catch (error) { statusBox.textContent = error.message; }
  finally { submitButton.disabled = false; }
});
async function loadHistory() {
  const body = document.querySelector('#history-body');
  try {
    const data = await (await fetch(`${API}/history?limit=20`)).json();
    body.innerHTML = data.items.length ? data.items.map(item => {
      const timestamp = new Date(item.timestamp);
      const imageName = item.filename || 'Unnamed upload';
      return `<tr><td class="image-name" title="${escapeHtml(imageName)}">${escapeHtml(imageName)}</td><td class="timestamp"><span>${timestamp.toLocaleDateString()}</span><small>${timestamp.toLocaleTimeString()}</small></td><td class="${item.predicted_label.toLowerCase()}">${item.predicted_label}</td><td>${(item.confidence_score * 100).toFixed(1)}%</td></tr>`;
    }).join('') : '<tr><td colspan="4">No predictions loaded.</td></tr>';
  } catch { body.innerHTML = '<tr><td colspan="4">Start the API to load history.</td></tr>'; }
}
function escapeHtml(value) {
  return String(value).replace(/[&<>'"]/g, character => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[character]));
}
async function loadStats() {
  try {
    const data = await (await fetch(`${API}/stats`)).json();
    metricTotal.textContent = data.total_predictions ?? '0';
    metricReal.textContent = data.real_count ?? '0';
    metricFake.textContent = data.fake_count ?? '0';
    const averages = Object.values(data.avg_confidence_by_class || {}).filter(value => typeof value === 'number');
    metricConfidence.textContent = averages.length ? `${(averages.reduce((sum, value) => sum + value, 0) / averages.length * 100).toFixed(1)}%` : '—';
  } catch {
    metricTotal.textContent = '—';
    metricReal.textContent = '—';
    metricFake.textContent = '—';
    metricConfidence.textContent = '—';
  }
}
async function loadModelMetrics() {
  try {
    const data = await (await fetch(`${API}/metrics`)).json();
    if (!data.available) return;
    for (const key of ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']) {
      const target = document.querySelector(`#quality-${key.replace('_', '-')}`);
      if (target && typeof data[key] === 'number') target.textContent = `${(data[key] * 100).toFixed(1)}%`;
    }
  } catch { }
}
document.querySelector('#refresh').addEventListener('click', () => { loadHistory(); loadStats(); loadModelMetrics(); }); loadHistory(); loadStats(); loadModelMetrics();
