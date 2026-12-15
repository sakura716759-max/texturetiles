const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

const state = {
  config: null,
  material: "gravel",
  seed: 2026,
  mode: "circular",
  seamOpen: false,
  loading: false,
  result: null,
};

const els = {
  form: $("#controlForm"),
  material: $("#materialSelect"),
  materialNote: $("#materialNote"),
  seed: $("#seedInput"),
  randomSeed: $("#randomSeedButton"),
  modes: $$('input[name="mode"]'),
  modeNote: $("#modeNote"),
  generate: $("#generateButton"),
  exportLink: $("#exportLink"),
  modelPill: $("#modelPill"),
  modelPillText: $("#modelPillText"),
  backendBanner: $("#backendBanner"),
  referenceImage: $("#referenceImage"),
  referenceCaption: $("#referenceCaption"),
  referenceCredit: $("#referenceCredit"),
  singleImage: $("#singleImage"),
  tileImage: $("#tileImage"),
  singleCaption: $("#singleCaption"),
  singleMeta: $("#singleMeta"),
  generatedBadge: $("#generatedBadge"),
  shiftedImage: $("#shiftedImage"),
  shiftedTileImage: $("#shiftedTileImage"),
  seamToggle: $("#seamToggle"),
  seamSection: $("#seamSection"),
  toast: $("#toast"),
  sourceText: $("#sourceText"),
};

function showToast(message, duration = 4200) {
  els.toast.textContent = message;
  els.toast.classList.add("is-visible");
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => els.toast.classList.remove("is-visible"), duration);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  let payload;
  try {
    payload = await response.json();
  } catch {
    throw new Error(`服务器返回了无法解析的响应（HTTP ${response.status}）`);
  }
  if (!response.ok || payload.ok === false) {
    throw new Error(payload.error || `请求失败（HTTP ${response.status}）`);
  }
  return payload;
}

function setModelStatus(model) {
  const ready = Boolean(model.available);
  els.modelPill.classList.toggle("is-ready", ready);
  els.modelPill.classList.toggle("is-placeholder", !ready);
  els.modelPillText.textContent = ready ? "A 模型已接入" : "当前使用联调占位";
  els.backendBanner.classList.toggle("is-warning", !ready);
  els.backendBanner.classList.toggle("is-ready", ready);
  els.backendBanner.innerHTML = ready
    ? `<span><strong>${model.label}</strong>。${model.note}</span>`
    : `<span><strong>当前显示的不是 AI 生成结果。</strong>${model.note}</span>`;
}

function renderMaterial(materials) {
  els.material.innerHTML = "";
  for (const material of materials) {
    const option = document.createElement("option");
    option.value = material.id;
    option.textContent = material.status === "ready"
      ? material.name
      : `${material.name}（第二版规划）`;
    option.disabled = material.status !== "ready";
    if (material.id === state.material) option.selected = true;
    els.material.append(option);
  }
  updateMaterialNote();
}

function currentMaterial() {
  return state.config?.materials.find((item) => item.id === state.material);
}

function updateMaterialNote() {
  const material = currentMaterial();
  if (!material) return;
  els.materialNote.textContent = material.description;
}

function updateModeNote() {
  const mode = state.config?.modes.find((item) => item.id === state.mode);
  if (mode) els.modeNote.textContent = `${mode.name}：${mode.description}`;
}

function renderReference() {
  const material = currentMaterial();
  if (!material) return;
  els.referenceImage.src = material.reference_url || "";
  els.referenceImage.alt = `${material.name}参考照片`;
  els.referenceCaption.textContent = `${material.name} · 512 × 512`;
  const credit = state.config.reference_credit;
  els.referenceCredit.textContent = `${credit.source}。${credit.license}。`;
  els.referenceCredit.title = credit.note;
  els.sourceText.textContent = `${credit.source}。${credit.license}。${credit.note}`;
}

function setLoading(isLoading) {
  state.loading = isLoading;
  const panels = $$(".panel");
  panels.forEach((panel) => panel.classList.toggle("is-loading", isLoading));
  els.generate.classList.toggle("is-busy", isLoading);
  els.generate.disabled = isLoading;
  els.exportLink.classList.toggle("is-disabled", isLoading || !state.result);
  els.generate.querySelector(".button-label").textContent = isLoading ? "生成中" : "生成贴图";
}

function applyResult(result) {
  state.result = result;
  const imageVersion = result.single_url;
  els.singleImage.src = imageVersion;
  els.singleImage.alt = `种子 ${result.seed} 生成的${result.material_name}贴图`;
  els.tileImage.src = result.tile_url;
  els.tileImage.alt = `${result.material_name}贴图三乘三平铺预览`;
  els.shiftedImage.src = result.shifted_url;
  els.shiftedTileImage.src = result.shifted_tile_url;
  els.singleCaption.textContent = `种子 ${result.seed} · ${result.mode_name}`;
  els.singleMeta.textContent = `${result.size[0]} × ${result.size[1]} · RGB · ${result.is_model ? "AI 生成" : "联调占位"}`;
  els.generatedBadge.textContent = result.is_model ? "AI 生成" : "联调占位";
  els.generatedBadge.classList.toggle("is-warning", !result.is_model);
  els.generatedBadge.classList.toggle("is-ready", result.is_model);
  els.exportLink.href = result.export_url;
  els.exportLink.setAttribute("download", result.export_name);
  els.exportLink.classList.remove("is-disabled");
  updateModeNote();
}

async function generate() {
  if (state.loading) return;
  const seed = Number(els.seed.value);
  if (!Number.isInteger(seed) || seed < 0 || seed > 4294967295) {
    showToast("随机种子需要是 0 到 4294967295 之间的整数。");
    els.seed.focus();
    return;
  }
  state.seed = seed;
  state.mode = document.querySelector('input[name="mode"]:checked')?.value || "circular";
  setLoading(true);
  try {
    const result = await api("/api/generate", {
      method: "POST",
      body: JSON.stringify({
        material: state.material,
        seed: state.seed,
        mode: state.mode,
      }),
    });
    applyResult(result);
  } catch (error) {
    showToast(error.message || "生成失败，请稍后再试。");
  } finally {
    setLoading(false);
  }
}

function randomSeed() {
  const buffer = new Uint32Array(1);
  if (window.crypto?.getRandomValues) {
    window.crypto.getRandomValues(buffer);
    return buffer[0] % 1000000000;
  }
  return Math.floor(Math.random() * 1000000000);
}

function syncSeam() {
  els.seamSection.classList.toggle("is-open", state.seamOpen);
  els.seamToggle.checked = state.seamOpen;
}

async function init() {
  try {
    const config = await api("/api/config");
    state.config = config;
    const params = new URLSearchParams(window.location.search);
    const querySeed = params.get("seed");
    const queryMode = params.get("mode");
    state.material = params.get("material") || config.defaults.material;
    state.seed = querySeed !== null && /^\d+$/.test(querySeed) ? Number(querySeed) : config.defaults.seed;
    state.mode = queryMode && config.modes.some((mode) => mode.id === queryMode) ? queryMode : config.defaults.mode;
    state.seamOpen = params.get("seam") === "1";

    renderMaterial(config.materials);
    setModelStatus(config.model);
    renderReference();
    els.seed.value = String(state.seed);
    $$('input[name="mode"]').forEach((input) => { input.checked = input.value === state.mode; });
    updateModeNote();
    syncSeam();
    await generate();
  } catch (error) {
    showToast(error.message || "页面初始化失败。");
    els.backendBanner.classList.add("is-warning");
    els.backendBanner.textContent = "无法连接本地服务，请确认 app.py 仍在运行。";
  }
}

els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  generate();
});
els.randomSeed.addEventListener("click", () => {
  els.seed.value = String(randomSeed());
  generate();
});
els.material.addEventListener("change", () => {
  const material = currentMaterial();
  if (material?.status !== "ready") return;
  state.material = els.material.value;
  updateMaterialNote();
  renderReference();
  generate();
});
els.modes.forEach((input) => {
  input.addEventListener("change", () => {
    state.mode = input.value;
    updateModeNote();
    generate();
  });
});
els.seed.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    generate();
  }
});
els.seamToggle.addEventListener("change", () => {
  state.seamOpen = els.seamToggle.checked;
  syncSeam();
});

init();
