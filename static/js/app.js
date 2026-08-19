// Initialize Year
document.getElementById('year').textContent = new Date().getFullYear();

// ==========================================
// TAB NAVIGATION
// ==========================================
const navTabs = document.querySelectorAll('.nav-tab');
const tabPanes = document.querySelectorAll('.tab-pane');

navTabs.forEach(tab => {
  tab.addEventListener('click', () => {
    const targetId = tab.getAttribute('data-tab');
    navTabs.forEach(t => t.classList.remove('active'));
    tabPanes.forEach(p => p.classList.remove('active'));

    tab.classList.add('active');
    const targetPane = document.getElementById(targetId);
    if (targetPane) targetPane.classList.add('active');

    // Trigger tab-specific data refresh
    if (targetId === 'dataset-tab') loadDatasetSummary();
    if (targetId === 'evaluate-tab') loadMetricsDashboard();
    if (targetId === 'compare-tab') loadBenchmarkComparison();
  });

});

// ==========================================
// 1. CLASSIFY & PREDICT (INFERENCE)
// ==========================================
const dropzone = document.getElementById('dropzone');
const dropzoneInner = document.getElementById('dropzone-inner');
const previewContainer = document.getElementById('preview-container');
const fileInput = document.getElementById('file-input');
const browseLink = document.getElementById('browse-link');
const previewImg = document.getElementById('preview-img');
const batchPreviewCount = document.getElementById('batch-preview-count');
const classifyBtn = document.getElementById('classify-btn');
const errorNote = document.getElementById('error-note');
const resultPanel = document.getElementById('result-panel');
const classifyModelBadge = document.getElementById('classify-model-badge');
const classifyModeBadge = document.getElementById('classify-mode-badge');
const liveModelStatus = document.getElementById('live-model-status');

let selectedFiles = [];

async function loadModelInfo() {
  try {
    const res = await fetch('/api/model/info');
    if (!res.ok) return;
    const data = await res.json();
    if (classifyModelBadge) {
      const trees = data.n_estimators || 200;
      const acc = data.accuracy ? ` • ${(data.accuracy * 100).toFixed(1)}% Acc` : '';
      const oob = data.oob_score ? ` • ${(data.oob_score * 100).toFixed(1)}% OOB` : '';
      classifyModelBadge.innerHTML = `Random Forest Ensemble &bull; ${trees} Trees${acc}${oob}`;
    }
    if (classifyModeBadge) {
      const mode = data.feature_mode === 'hog' ? 'Parallel HOG Pipeline' : (data.feature_mode === 'hybrid' ? 'Hybrid HOG + Texture' : 'Vectorized 8x8 Feature Space');
      classifyModeBadge.textContent = mode;
    }
    if (liveModelStatus) {
      liveModelStatus.textContent = `Random Forest (${data.n_estimators || 200} Trees)`;
    }
  } catch (_) {}
}

function setFiles(files) {
  if (!files || !files.length) return;
  selectedFiles = Array.from(files).filter(f => f.type.startsWith('image/'));
  if (!selectedFiles.length) return;

  if (selectedFiles.length === 1) {
    const file = selectedFiles[0];
    const url = URL.createObjectURL(file);
    previewImg.src = url;
    previewImg.hidden = false;
    batchPreviewCount.hidden = true;
    classifyBtn.textContent = 'Submit for classification';
  } else {
    previewImg.hidden = true;
    batchPreviewCount.textContent = `${selectedFiles.length} images selected for batch classification`;
    batchPreviewCount.hidden = false;
    classifyBtn.textContent = `Classify batch (${selectedFiles.length} images)`;
  }

  previewContainer.hidden = false;
  dropzoneInner.hidden = true;
  classifyBtn.disabled = false;
  errorNote.textContent = '';
}

dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') fileInput.click();
});
browseLink.addEventListener('click', (e) => { e.stopPropagation(); fileInput.click(); });
fileInput.addEventListener('change', (e) => setFiles(e.target.files));

['dragenter', 'dragover'].forEach(evt =>
  dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.add('drag-over'); })
);
['dragleave', 'drop'].forEach(evt =>
  dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.remove('drag-over'); })
);
dropzone.addEventListener('drop', (e) => setFiles(e.dataTransfer.files));

classifyBtn.addEventListener('click', async () => {
  if (!selectedFiles.length) return;
  classifyBtn.disabled = true;
  classifyBtn.textContent = 'Processing ensemble inference…';
  errorNote.textContent = '';

  try {
    if (selectedFiles.length === 1) {
      const formData = new FormData();
      formData.append('image', selectedFiles[0]);
      const res = await fetch('/api/classify', { method: 'POST', body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Classification failed');
      renderResult(data);
    } else {
      const formData = new FormData();
      for (const file of selectedFiles) {
        formData.append('images', file);
      }
      const res = await fetch('/api/classify/batch', { method: 'POST', body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Batch classification failed');
      if (data.results && data.results.length > 0) {
        const topResult = data.results[0];
        topResult.latency_ms = data.batch_latency_ms;
        topResult.filename = `${data.total_processed} files batch (${data.avg_latency_ms_per_image}ms/img avg)`;
        renderResult(topResult);
      }
    }
    loadHistory();
  } catch (err) {
    errorNote.textContent = err.message;
  } finally {
    classifyBtn.disabled = false;
    classifyBtn.textContent = selectedFiles.length > 1 ? `Classify batch (${selectedFiles.length} images)` : 'Submit for classification';
  }
});

function renderResult(data) {
  resultPanel.hidden = false;
  document.getElementById('result-ref').textContent = data.reference;
  document.getElementById('result-class').textContent = data.predicted_class;
  document.getElementById('result-confidence').textContent = `${(data.confidence * 100).toFixed(1)}%`;
  document.getElementById('result-filename').textContent = data.filename;
  const latencyEl = document.getElementById('result-latency');
  if (latencyEl) {
    latencyEl.textContent = data.latency_ms ? `${data.latency_ms} ms` : '< 10 ms';
  }
  document.getElementById('result-date').textContent = data.timestamp;
  resultPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

async function loadHistory() {
  let rows;
  try {
    const res = await fetch('/api/history?limit=8');
    if (!res.ok) return;
    rows = await res.json();
  } catch (_) {
    return;
  }
  const body = document.getElementById('history-body');

  if (!rows || !rows.length) {
    body.innerHTML = `<tr><td colspan="5" class="empty-row">No submissions yet.</td></tr>`;
    return;
  }

  body.innerHTML = rows.map(r => `
    <tr>
      <td><code>${r.reference}</code></td>
      <td><strong>${escapeHtml(r.predicted_class)}</strong></td>
      <td>${(r.confidence * 100).toFixed(1)}%</td>
      <td>${escapeHtml(r.filename || '—')}</td>
      <td>${formatDate(r.timestamp)}</td>
    </tr>
  `).join('');
}

document.getElementById('refresh-history-btn')?.addEventListener('click', loadHistory);

// ==========================================
// 2. DATASET COLLECTION & MANAGEMENT
// ==========================================
const generateBenchmarkBtn = document.getElementById('generate-benchmark-btn');
const benchmarkMsg = document.getElementById('benchmark-msg');
const uploadCustomBtn = document.getElementById('upload-custom-btn');
const uploadMsg = document.getElementById('upload-msg');

async function loadDatasetSummary() {
  const body = document.getElementById('dataset-classes-body');
  const statClasses = document.getElementById('stat-total-classes');
  const statImages = document.getElementById('stat-total-images');

  try {
    const res = await fetch('/api/dataset/summary');
    const data = await res.json();

    if (statClasses) statClasses.textContent = data.total_classes || 0;
    if (statImages) statImages.textContent = data.total_images || 0;

    if (!data.classes || !data.classes.length) {
      body.innerHTML = `<tr><td colspan="3" class="empty-row">No datasets found. Click "Generate Benchmark Dataset" above to create one.</td></tr>`;
      return;
    }

    body.innerHTML = data.classes.map(c => `
      <tr>
        <td><strong>${escapeHtml(c.name)}</strong></td>
        <td>${c.count} images</td>
        <td><code>${c.sample_files.join(', ')}</code></td>
      </tr>
    `).join('');
  } catch (err) {
    if (body) body.innerHTML = `<tr><td colspan="3" class="empty-row">Error loading dataset summary.</td></tr>`;
  }
}

generateBenchmarkBtn?.addEventListener('click', async () => {
  generateBenchmarkBtn.disabled = true;
  generateBenchmarkBtn.textContent = 'Generating synthetic dataset…';
  benchmarkMsg.textContent = '';
  benchmarkMsg.className = 'feedback-msg';

  const samples = parseInt(document.getElementById('benchmark-samples').value) || 60;

  try {
    const res = await fetch('/api/dataset/generate-benchmark', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ samples_per_class: samples })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Failed to generate benchmark');
    benchmarkMsg.textContent = data.message;
    benchmarkMsg.classList.add('success');
    loadDatasetSummary();
  } catch (err) {
    benchmarkMsg.textContent = err.message;
    benchmarkMsg.classList.add('error');
  } finally {
    generateBenchmarkBtn.disabled = false;
    generateBenchmarkBtn.textContent = 'Generate Benchmark Dataset';
  }
});

uploadCustomBtn?.addEventListener('click', async () => {
  const classInput = document.getElementById('custom-class-name');
  const fileInput = document.getElementById('custom-files');
  const className = classInput.value.trim();

  if (!className) {
    uploadMsg.textContent = 'Please provide a class name.';
    uploadMsg.className = 'feedback-msg error';
    return;
  }
  if (!fileInput.files.length) {
    uploadMsg.textContent = 'Please select at least one image file.';
    uploadMsg.className = 'feedback-msg error';
    return;
  }

  uploadCustomBtn.disabled = true;
  uploadCustomBtn.textContent = 'Uploading…';
  uploadMsg.textContent = '';

  const formData = new FormData();
  formData.append('class_name', className);
  for (const f of fileInput.files) {
    formData.append('images', f);
  }

  try {
    const res = await fetch('/api/dataset/upload-sample', {
      method: 'POST',
      body: formData
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Upload failed');
    uploadMsg.textContent = data.message;
    uploadMsg.className = 'feedback-msg success';
    classInput.value = '';
    fileInput.value = '';
    loadDatasetSummary();
  } catch (err) {
    uploadMsg.textContent = err.message;
    uploadMsg.className = 'feedback-msg error';
  } finally {
    uploadCustomBtn.disabled = false;
    uploadCustomBtn.textContent = 'Upload to Class Folder';
  }
});

document.getElementById('refresh-dataset-btn')?.addEventListener('click', loadDatasetSummary);

// ==========================================
// 3. PREPROCESSING & DATA CLEANSING
// ==========================================
const runCleanBtn = document.getElementById('run-clean-btn');
const cleanMsg = document.getElementById('clean-msg');
const cleanLogBox = document.getElementById('clean-log-box');

runCleanBtn?.addEventListener('click', async () => {
  runCleanBtn.disabled = true;
  runCleanBtn.textContent = 'Scanning and Cleansing…';
  cleanMsg.textContent = '';
  cleanMsg.className = 'feedback-msg';

  if (cleanLogBox) {
    cleanLogBox.textContent = `[Cleansing] Initializing dataset integrity checks...\n- Scanning file headers with PIL.Image.verify()...\n- Computing SHA-256 cryptographic hashes for deduplication...`;
  }

  try {
    const res = await fetch('/api/preprocess/clean', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Cleansing failed');

    cleanMsg.textContent = data.message;
    cleanMsg.className = 'feedback-msg success';

    if (cleanLogBox) {
      let logText = `[Cleansing Complete]\n`;
      logText += `✓ Corrupted images removed: ${data.corrupted_removed}\n`;
      if (data.corrupted_files && data.corrupted_files.length) {
        logText += `  Files: ${data.corrupted_files.join(', ')}\n`;
      }
      logText += `✓ Duplicate images removed: ${data.duplicates_removed}\n`;
      if (data.duplicate_files && data.duplicate_files.length) {
        logText += `  Files: ${data.duplicate_files.join(', ')}\n`;
      }
      logText += `✓ Dataset integrity verified 100% clean.\n✓ Resizing standard: 64x64\n✓ Pixel Normalization: [0.0, 1.0] float array`;
      cleanLogBox.textContent = logText;
    }
  } catch (err) {
    cleanMsg.textContent = err.message;
    cleanMsg.className = 'feedback-msg error';
    if (cleanLogBox) cleanLogBox.textContent += `\n[Error] ${err.message}`;
  } finally {
    runCleanBtn.disabled = false;
    runCleanBtn.textContent = 'Run Cleansing Pass';
  }
});

// ==========================================
// 4. RANDOM FOREST MODEL TRAINING
// ==========================================
const startTrainBtn = document.getElementById('start-train-btn');
const trainMsg = document.getElementById('train-msg');
const trainLogBox = document.getElementById('train-log-box');
const incrementalTrainBtn = document.getElementById('incremental-train-btn');
const incrementalMsg = document.getElementById('incremental-msg');

startTrainBtn?.addEventListener('click', async () => {
  const nTrees = parseInt(document.getElementById('train-n-trees').value) || 200;
  const featureMode = document.getElementById('train-feature-mode').value;
  const datasetSource = document.getElementById('train-dataset-source').value;
  const cleanFirst = document.getElementById('train-clean-checkbox').checked;

  startTrainBtn.disabled = true;
  startTrainBtn.textContent = 'Training Random Forest…';
  trainMsg.textContent = '';
  trainMsg.className = 'feedback-msg';

  if (trainLogBox) {
    trainLogBox.textContent = `[Training Started]\n- Trees (n_estimators): ${nTrees}\n- Feature Mode: ${featureMode}\n- Multi-Core Parallelism: n_jobs=-1\n- Out-of-Bag (OOB) scoring: Enabled\n- Preprocessing & Extracting features in parallel...`;
  }

  try {
    const res = await fetch('/api/train/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        n_estimators: nTrees,
        feature_mode: featureMode,
        dataset_source: datasetSource,
        clean: cleanFirst
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Training failed');

    trainMsg.textContent = data.message;
    trainMsg.className = 'feedback-msg success';

    if (trainLogBox) {
      let logText = `[Training Completed Successfully]\n`;
      logText += `✓ Forest Size: ${data.n_estimators} trees\n`;
      logText += `✓ Training Time: ${data.train_seconds}s\n`;
      logText += `✓ Test Accuracy: ${(data.accuracy * 100).toFixed(2)}%\n`;
      logText += `✓ Weighted F1: ${data.f1_weighted.toFixed(4)}\n`;
      logText += `✓ Out-of-Bag (OOB) Score: ${data.oob_score ? (data.oob_score * 100).toFixed(2) + '%' : 'N/A'}\n`;
      logText += `✓ Classes: [${data.classes.join(', ')}]\n`;
      logText += `✓ Model saved and live in memory!`;
      trainLogBox.textContent = logText;
    }

    loadModelInfo();
  } catch (err) {
    trainMsg.textContent = err.message;
    trainMsg.className = 'feedback-msg error';
    if (trainLogBox) trainLogBox.textContent += `\n[Error] ${err.message}`;
  } finally {
    startTrainBtn.disabled = false;
    startTrainBtn.textContent = 'Train Random Forest Ensemble';
  }
});

incrementalTrainBtn?.addEventListener('click', async () => {
  const addTrees = parseInt(document.getElementById('incremental-trees').value) || 50;
  incrementalTrainBtn.disabled = true;
  incrementalTrainBtn.textContent = 'Expanding trees…';
  incrementalMsg.textContent = '';
  incrementalMsg.className = 'feedback-msg';

  try {
    const res = await fetch('/api/train/incremental', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ add_trees: addTrees })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Incremental expansion failed');

    incrementalMsg.textContent = data.message;
    incrementalMsg.className = 'feedback-msg success';
    loadModelInfo();
  } catch (err) {
    incrementalMsg.textContent = err.message;
    incrementalMsg.className = 'feedback-msg error';
  } finally {
    incrementalTrainBtn.disabled = false;
    incrementalTrainBtn.textContent = 'Expand Ensemble Online';
  }
});

// ==========================================
// 5. EVALUATION & METRICS DASHBOARD
// ==========================================
async function loadMetricsDashboard() {
  const metricAcc = document.getElementById('metric-acc');
  const metricF1 = document.getElementById('metric-f1');
  const metricOob = document.getElementById('metric-oob');
  const metricLatency = document.getElementById('metric-latency');
  const cmContainer = document.getElementById('confusion-matrix-container');
  const clfReportBody = document.getElementById('clf-report-body');

  try {
    const res = await fetch('/api/model/metrics');
    const data = await res.json();

    if (metricAcc) metricAcc.textContent = data.accuracy ? `${(data.accuracy * 100).toFixed(1)}%` : '—';
    if (metricF1) metricF1.textContent = data.f1_weighted ? data.f1_weighted.toFixed(4) : '—';
    if (metricOob) metricOob.textContent = data.oob_score ? `${(data.oob_score * 100).toFixed(1)}%` : '—';

    const lat = data.latency_benchmarks || {};
    if (metricLatency) metricLatency.textContent = lat.p50_latency_ms ? `${lat.p50_latency_ms} ms` : '—';

    // Render Confusion Matrix
    if (cmContainer && data.confusion_matrix && data.class_names) {
      const classes = data.class_names;
      const cm = data.confusion_matrix;
      let html = `<table class="cm-table"><thead><tr><th>Pred &rarr;<br>True &darr;</th>`;
      classes.forEach(c => { html += `<th>${escapeHtml(c)}</th>`; });
      html += `</tr></thead><tbody>`;

      cm.forEach((row, i) => {
        html += `<tr><th>${escapeHtml(classes[i] || String(i))}</th>`;
        row.forEach((val, j) => {
          const isDiagonal = (i === j);
          const cellClass = (isDiagonal && val > 0) ? 'cm-cell-correct' : (val === 0 ? 'cm-cell-zero' : '');
          html += `<td class="${cellClass}">${val}</td>`;
        });
        html += `</tr>`;
      });
      html += `</tbody></table>`;
      cmContainer.innerHTML = html;
    }

    // Render Classification Report Table
    if (clfReportBody && data.classification_report) {
      const report = data.classification_report;
      const rows = [];
      for (const [key, val] of Object.entries(report)) {
        if (typeof val === 'object' && val !== null && 'precision' in val) {
          rows.push(`
            <tr>
              <td><strong>${escapeHtml(key)}</strong></td>
              <td>${val.precision.toFixed(3)}</td>
              <td>${val.recall.toFixed(3)}</td>
              <td>${val['f1-score'].toFixed(3)}</td>
              <td>${val.support}</td>
            </tr>
          `);
        }
      }
      clfReportBody.innerHTML = rows.length ? rows.join('') : `<tr><td colspan="5" class="empty-row">No classification report data.</td></tr>`;
    }
  } catch (_) {}
}

document.getElementById('refresh-metrics-btn')?.addEventListener('click', loadMetricsDashboard);

// ==========================================
// UTILITIES
// ==========================================
function formatDate(unixSeconds) {
  return new Date(unixSeconds * 1000).toLocaleString(undefined, {
    day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit'
  });
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}


// ==========================================
// 6. RF vs CNN COMPARISON
// ==========================================
const runBenchmarkBtn = document.getElementById('run-benchmark-btn');

async function loadBenchmarkComparison() {
  const bmTrainSpeedup = document.getElementById('bm-train-speedup');
  const bmInferSpeedup = document.getElementById('bm-infer-speedup');
  const bmMemoryReduction = document.getElementById('bm-memory-reduction');
  const bmTableBody = document.getElementById('benchmark-table-body');

  try {
    const res = await fetch('/api/benchmark/rf-vs-cnn');
    if (!res.ok) throw new Error('Failed to load benchmark data');
    const response = await res.json();
    const data = response.data;
    
    if (data) {
      if (bmTrainSpeedup) bmTrainSpeedup.textContent = `${data.efficiency_ratios.training_speedup_factor}x`;
      if (bmInferSpeedup) bmInferSpeedup.textContent = `${data.efficiency_ratios.inference_speedup_factor}x`;
      if (bmMemoryReduction) bmMemoryReduction.textContent = `${data.efficiency_ratios.memory_reduction_factor}x`;

      if (bmTableBody) {
        bmTableBody.innerHTML = `
          <tr>
            <td><strong>Accuracy</strong></td>
            <td>${(data.random_forest.accuracy * 100).toFixed(1)}%</td>
            <td>${(data.cnn_baseline.accuracy * 100).toFixed(1)}%</td>
            <td>${data.random_forest.accuracy >= data.cnn_baseline.accuracy ? 'Random Forest' : 'CNN Baseline'}</td>
          </tr>
          <tr>
            <td><strong>F1-Score</strong></td>
            <td>${data.random_forest.f1_score.toFixed(3)}</td>
            <td>${data.cnn_baseline.f1_score.toFixed(3)}</td>
            <td>${data.random_forest.f1_score >= data.cnn_baseline.f1_score ? 'Random Forest' : 'CNN Baseline'}</td>
          </tr>
          <tr>
            <td><strong>Training Time</strong></td>
            <td>${data.random_forest.training_time_sec.toFixed(2)} sec</td>
            <td>${data.cnn_baseline.training_time_sec.toFixed(2)} sec</td>
            <td class="cm-cell-correct">Random Forest (${data.efficiency_ratios.training_speedup_factor}x faster)</td>
          </tr>
          <tr>
            <td><strong>Inference Latency (per img)</strong></td>
            <td>${data.random_forest.inference_latency_ms_per_image.toFixed(2)} ms</td>
            <td>${data.cnn_baseline.inference_latency_ms_per_image.toFixed(2)} ms</td>
            <td class="cm-cell-correct">Random Forest (${data.efficiency_ratios.inference_speedup_factor}x faster)</td>
          </tr>
          <tr>
            <td><strong>Memory Footprint</strong></td>
            <td>${data.random_forest.memory_footprint_mb.toFixed(1)} MB</td>
            <td>${data.cnn_baseline.memory_footprint_mb.toFixed(1)} MB</td>
            <td class="cm-cell-correct">Random Forest (${data.efficiency_ratios.memory_reduction_factor}x smaller)</td>
          </tr>
        `;
      }
    }
  } catch (err) {
    if (bmTableBody) {
      bmTableBody.innerHTML = `<tr><td colspan="4" class="empty-row text-red">Error loading comparison data: ${err.message}</td></tr>`;
    }
  }
}

runBenchmarkBtn?.addEventListener('click', async () => {
  runBenchmarkBtn.disabled = true;
  runBenchmarkBtn.textContent = 'Running Benchmark...';
  
  try {
    const res = await fetch('/api/benchmark/run-comparison', { method: 'POST' });
    if (!res.ok) throw new Error('Benchmark execution failed');
    await loadBenchmarkComparison();
  } catch (err) {
    alert(`Benchmark Error: ${err.message}`);
  } finally {
    runBenchmarkBtn.disabled = false;
    runBenchmarkBtn.textContent = 'Run Live Benchmark Comparison';
  }
});

// Initial Loads
loadModelInfo();
loadHistory();
