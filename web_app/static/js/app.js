const fileInput = document.querySelector('input[type="file"]');
if (fileInput) {
  fileInput.addEventListener('change', (event) => {
    const label = event.target.closest('.file-field');
    if (label && event.target.files.length > 0) {
      label.querySelector('span').textContent = event.target.files[0].name;
    }
  });
}

function formatPercent(value) {
  return value === null || value === undefined ? '--' : `${value}%`;
}

function setText(id, value) {
  const element = document.getElementById(id);
  if (element) {
    element.textContent = value;
  }
}

function setStateClass(element, prefix, value) {
  if (!element) {
    return;
  }

  [...element.classList].forEach((className) => {
    if (className.startsWith(prefix)) {
      element.classList.remove(className);
    }
  });
  element.classList.add(`${prefix}${String(value || 'waiting').toLowerCase()}`);
}

async function refreshPrediction() {
  const emotionDisplay = document.getElementById('emotion-display');
  if (!emotionDisplay) {
    return;
  }

  try {
    const response = await fetch('/api/prediction', { cache: 'no-store' });
    if (!response.ok) {
      return;
    }

    const prediction = await response.json();
    const statusPill = document.getElementById('status-pill');

    setText('connection-status', prediction.status || 'Waiting');
    setText('current-emotion', prediction.emotion || 'Waiting');
    setText('final-confidence', formatPercent(prediction.confidence));
    setText('prediction-timestamp', prediction.timestamp || 'Not available');
    setText('relax-confidence', formatPercent(prediction.relax_confidence));
    setText('stress-confidence', formatPercent(prediction.stress_confidence));
    setText('raw-emotion', prediction.raw_emotion || '--');
    setText('channels-used', prediction.channels?.length ? prediction.channels.join(', ') : 'Waiting for realtime.py');
    setText('live-message', prediction.message || '');

    emotionDisplay.textContent = prediction.emotion || 'Waiting';
    if (statusPill) {
      statusPill.textContent = prediction.status || 'Waiting';
      setStateClass(statusPill, 'status-', prediction.status);
    }
    setStateClass(emotionDisplay, 'emotion-', prediction.emotion);
  } catch (_error) {
    setText('live-message', 'Waiting for Flask prediction API.');
  }
}

refreshPrediction();
setInterval(refreshPrediction, 1000);
