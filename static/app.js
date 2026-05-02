(function () {
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const previewWrap = document.getElementById("previewWrap");
  const preview = document.getElementById("preview");
  const errorEl = document.getElementById("error");
  const loadingEl = document.getElementById("loading");
  const resultEl = document.getElementById("result");
  const topLabel = document.getElementById("topLabel");
  const topPct = document.getElementById("topPct");
  const barsEl = document.getElementById("bars");

  function showError(msg) {
    errorEl.textContent = msg;
    errorEl.classList.remove("hidden");
  }

  function clearError() {
    errorEl.classList.add("hidden");
    errorEl.textContent = "";
  }

  function setLoading(on) {
    loadingEl.classList.toggle("hidden", !on);
  }

  function renderResult(data) {
    const t = data.top;
    topLabel.textContent = t.label;
    topPct.textContent = `(${t.percent}%)`;
    barsEl.innerHTML = "";
    data.all.forEach((row) => {
      const li = document.createElement("li");
      li.innerHTML = `
        <div class="bar-row">
          <span>${escapeHtml(row.label)}</span>
          <span>${row.percent}%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width: ${row.percent}%"></div>
        </div>`;
      barsEl.appendChild(li);
    });
    resultEl.classList.remove("hidden");
  }

  function escapeHtml(s) {
    const d = document.createElement("div");
    d.textContent = s;
    return d.innerHTML;
  }

  async function classifyFile(file) {
    clearError();
    resultEl.classList.add("hidden");
    if (!file) return;
    const ok =
      file.type === "image/jpeg" ||
      file.type === "image/jpg" ||
      file.type === "image/png" ||
      /\.(jpe?g|png)$/i.test(file.name);
    if (!ok) {
      showError("Lütfen JPG veya PNG seçin.");
      return;
    }
    if (file.size > 8 * 1024 * 1024) {
      showError("Dosya 8 MB'dan küçük olmalı.");
      return;
    }

    const reader = new FileReader();
    reader.onload = () => {
      preview.src = reader.result;
      previewWrap.classList.remove("hidden");
    };
    reader.readAsDataURL(file);

    const body = new FormData();
    body.append("file", file);
    setLoading(true);
    try {
      const res = await fetch("/predict", { method: "POST", body });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        const d = data.detail;
        const msg = Array.isArray(d)
          ? d.map((x) => x.msg || x).join(" ")
          : d || "Sunucu hatası.";
        showError(msg);
        return;
      }
      renderResult(data);
    } catch {
      showError("Bağlantı hatası. Sunucunun çalıştığından emin olun.");
    } finally {
      setLoading(false);
    }
  }

  dropZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    const f = fileInput.files && fileInput.files[0];
    classifyFile(f);
    fileInput.value = "";
  });

  ["dragenter", "dragover"].forEach((ev) => {
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropZone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
    });
  });
  dropZone.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    classifyFile(f);
  });
})();
